#!/usr/bin/env python3
"""
run_pipeline.py — FairML Toolkit Orchestrator
==============================================
Reads config.yml and executes the full three-step fairness pipeline:

  Step 1 — Baseline Measurement : audit raw data with MeasurementModule
  Step 2 — Transform + Train    : debias data, then train a fair model
  Step 3 — Final Validation     : audit the trained model; compare to baseline

All key metrics and artifacts are logged to MLflow.

Usage
-----
    python run_pipeline.py                      # uses default config.yml
    python run_pipeline.py --config my_cfg.yml  # custom config file
"""

import argparse
import sys
import os
import time
import warnings

import numpy as np
import pandas as pd
import yaml
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_openml

# Ensure the package root is on the path when running from any directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from modules.measurement_module import MeasurementModule
from modules.pipeline_module import build_transformer, DisparateImpactRemover, Reweighing
from modules.training_module import build_trainer
from experiment_tracker import (
    save_experiment_report,
    create_comparison_plot
)

warnings.filterwarnings("ignore")


# ============================================================
# Helpers
# ============================================================

def load_config(path: str) -> dict:
    """Parse the YAML configuration file."""
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    print(f"[config] Loaded: {path}")
    return cfg


def _generate_synthetic_adult(random_state: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic dataset that mimics the statistical structure
    of the UCI Adult Income dataset, including a realistic gender pay gap.
    Used as a fallback when OpenML is unreachable.
    """
    rng = np.random.RandomState(random_state)
    n = 5000

    sex = rng.choice([0, 1], size=n, p=[0.33, 0.67])          # 0=female,1=male
    age = rng.normal(38, 13, n).clip(18, 90).astype(int)
    education_num = rng.choice(range(1, 17), size=n,
                               p=[0.01,0.01,0.02,0.03,0.04,0.08,0.07,
                                  0.24,0.04,0.16,0.08,0.06,0.04,0.06,0.04,0.02])
    hours_per_week = rng.normal(40, 12, n).clip(1, 99).astype(int)
    capital_gain = np.where(rng.rand(n) < 0.08, rng.exponential(15000, n), 0)
    capital_loss = np.where(rng.rand(n) < 0.05, rng.exponential(1000, n), 0)

    # Introduce realistic income bias: males more likely >50K
    log_odds = (
        -4.5
        + 0.03 * (age - 38)
        + 0.25 * (education_num - 9)
        + 0.01 * (hours_per_week - 40)
        + 0.00003 * capital_gain
        + 0.8 * sex            # male advantage
        + rng.normal(0, 0.5, n)
    )
    p_income = 1 / (1 + np.exp(-log_odds))
    income = (rng.rand(n) < p_income).astype(int)

    workclass_cats = ["Private", "Self-emp-not-inc", "Self-emp-inc",
                      "Federal-gov", "Local-gov", "State-gov"]
    occupation_cats = ["Tech-support", "Craft-repair", "Other-service",
                       "Sales", "Exec-managerial", "Prof-specialty",
                       "Handlers-cleaners", "Machine-op-inspct",
                       "Adm-clerical", "Farming-fishing"]
    relationship_cats = ["Wife", "Own-child", "Husband", "Not-in-family",
                         "Other-relative", "Unmarried"]

    df = pd.DataFrame({
        "age": age,
        "workclass": rng.choice(workclass_cats, n),
        "education_num": education_num,
        "occupation": rng.choice(occupation_cats, n),
        "relationship": rng.choice(relationship_cats, n),
        "hours_per_week": hours_per_week,
        "capital_gain": capital_gain.astype(int),
        "capital_loss": capital_loss.astype(int),
        "sex": sex,
        "income": income,
    })
    return df


def load_data(cfg: dict):
    """
    Load the dataset specified in the config.

    Returns
    -------
    X : pd.DataFrame
    y : pd.Series
    """
    data_cfg = cfg["data"]
    source = data_cfg.get("source", "adult")
    target_col = data_cfg["target_column"]
    sensitive = data_cfg["sensitive_feature"]

    if source == "adult":
        print("[data] Fetching UCI Adult Income dataset …")
        try:
            adult = fetch_openml("adult", version=2, as_frame=True, parser="auto")
            df = adult.frame.copy()
        except Exception as e:
            print(f"[data] OpenML unavailable ({e}). Generating synthetic adult-like dataset …")
            df = _generate_synthetic_adult(cfg["experiment"].get("random_state", 42))

        # ── Standardize column names ──────────────────────────────
        df.columns = [c.lower().replace("-", "_") for c in df.columns]

        # ── Sensitive feature check ───────────────────────────────
        if sensitive not in df.columns:
            raise ValueError(f"Sensitive feature '{sensitive}' not found. Columns: {list(df.columns)}")

        # ── Handle target column (binarize if string) ────────────
        income_col = "class" if "class" in df.columns else target_col
        if df[income_col].dtype == object:
            df[target_col] = (df[income_col].astype(str).str.strip().str.replace(".", "", regex=False) == ">50K").astype(int)
            if income_col != target_col:
                df = df.drop(columns=[income_col], errors="ignore")
        elif target_col not in df.columns:
            df[target_col] = (df[income_col] == ">50K").astype(int)

        # ── Handle sensitive feature (binarize if string) ─────────
        # ── Handle sensitive feature safely ───────────────────────
        if df[sensitive].dtype == object or str(df[sensitive].dtype) == "category":
            df[sensitive] = (
                df[sensitive]
                .astype(str)
                .str.strip()
                .str.lower()
                .str.replace(".", "", regex=False)
            )

            print("[debug] Sensitive raw values:")
            print(df[sensitive].value_counts(dropna=False))

            mapping = {
                "female": 0,
                "male": 1
            }

            df[sensitive] = df[sensitive].map(mapping)

            if df[sensitive].isna().any():
                raise ValueError(
                    f"Unmapped values in sensitive feature '{sensitive}': "
                    f"{df[sensitive].unique()}"
                )

            df[sensitive] = df[sensitive].astype(int)

        # ── Validate sensitive groups ─────────────────────────────
        groups = sorted(df[sensitive].dropna().unique())

        if len(groups) < 2:
            raise ValueError(
                f"Fairness audit invalid: sensitive feature '{sensitive}' "
                f"has only one group: {groups}"
            )

        print(f"[data] Sensitive groups detected: {groups}")
        print("[data] Sensitive distribution:")
        print(df[sensitive].value_counts())

        # ── Drop irrelevant / high-cardinality columns ────────────
        drop_cols = [c for c in ["fnlwgt", "educational_num", "native_country"] if c in df.columns]
        df = df.drop(columns=drop_cols, errors="ignore")

        # ── One-hot encode remaining categoricals ─────────────────
        cat_cols = [c for c in df.select_dtypes(include="object").columns
                    if c not in [target_col, sensitive]]
        if cat_cols:
            df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

        # ── Drop nulls ────────────────────────────────────────────
        df = df.dropna()

        X = df.drop(columns=[target_col])
        y = df[target_col].astype(int)

        # Ensure all feature columns are numeric
        X = X.apply(pd.to_numeric, errors="coerce").fillna(0)

    else:
        csv_path = data_cfg.get("csv_path", source)
        print(f"[data] Loading CSV: {csv_path}")
        df = pd.read_csv(csv_path)
        X = df.drop(columns=[target_col])
        y = df[target_col]

    print(f"[data] Shape: {X.shape}  |  Positive rate: {y.mean():.3f}")
    return X, y


def split_data(X: pd.DataFrame, y: pd.Series, cfg: dict):
    test_size = cfg["data"].get("test_size", 0.25)
    rs = cfg["experiment"].get("random_state", 42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=rs, stratify=y
    )
    print(f"[data] Train: {len(X_train)}  |  Test: {len(X_test)}")
    return X_train, X_test, y_train, y_test


# ============================================================
# Pipeline Steps
# ============================================================

def step1_baseline_measurement(
    auditor: MeasurementModule,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    sensitive_col: str,
    cfg: dict,
):
    """
    Step 1 — Baseline Measurement.
    Fit a vanilla (unfair) model and audit its predictions.
    """
    print("\n" + "─" * 60)
    print("  STEP 1 — BASELINE MEASUREMENT")
    print("─" * 60)

    # Audit raw dataset label distribution
    auditor.audit_dataset(X_train, y_train, stage="training-set")

    # Fit a vanilla baseline classifier
    from modules.training_module import VanillaClassifier
    vanilla = VanillaClassifier(
        base_estimator=cfg["trainer"]["params"].get("base_estimator", "LogisticRegression"),
        sensitive_feature_name=sensitive_col,
    )
    vanilla.fit(X_train, y_train)
    y_pred_baseline = vanilla.predict(X_test)

    baseline_report = auditor.audit_predictions(
        y_true=y_test,
        y_pred=y_pred_baseline,
        sensitive_features=X_test[sensitive_col],
        stage="baseline (no fairness)",
    )
    baseline_report.print_report()
    return baseline_report


def step2_transform_and_train(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    sensitive_col: str,
    cfg: dict,
):
    """
    Step 2 — Transform Data and Train Fair Model.
    Applies the configured pre-processing transformer, then trains
    the configured fairness-aware classifier.
    """
    print("\n" + "─" * 60)
    print("  STEP 2 — TRANSFORM DATA & TRAIN FAIR MODEL")
    print("─" * 60)

    # ── 2a: Build transformer ─────────────────────────────────────────────
    t_cfg = cfg["transformer"]
    t_params = dict(t_cfg.get("params", {}))
    t_params["sensitive_feature_name"] = sensitive_col

    # DisparateImpactRemover also needs label_name
    if t_cfg["name"] == "DisparateImpactRemover":
        t_params.setdefault("label_name", cfg["data"]["target_column"])

    transformer = build_transformer(t_cfg["name"], t_params)
    print(f"[transform] Applying: {t_cfg['name']}  params={t_params}")

    # ── 2b: Fit-transform ────────────────────────────────────────────────
    if isinstance(transformer, Reweighing):
        transformer.fit(X_train, y_train)
        X_train_fair = transformer.transform(X_train)
        sample_weights = transformer.get_sample_weights()
    else:
        # DisparateImpactRemover / LFRTransformer
        X_train_fair = transformer.fit_transform(X_train, y_train)
        sample_weights = None

    print(f"[transform] Output shape: {X_train_fair.shape}")

    # ── 2c: Build trainer ─────────────────────────────────────────────────
    tr_cfg = cfg["trainer"]
    tr_params = dict(tr_cfg.get("params", {}))
    tr_params["sensitive_feature_name"] = sensitive_col

    trainer = build_trainer(tr_cfg["name"], tr_params)
    print(f"[train] Fitting: {tr_cfg['name']}  params={tr_params}")
    t0 = time.time()
    trainer.fit(X_train_fair, y_train)
    print(f"[train] Done in {time.time() - t0:.1f}s")

    return trainer, X_train_fair


def step3_final_validation(
    auditor: MeasurementModule,
    trainer,
    X_train_fair: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    sensitive_col: str,
    baseline_report,
    cfg: dict,
):
    """
    Step 3 — Final Validation.
    Evaluates the trained fair model and compares to baseline.
    """
    print("\n" + "─" * 60)
    print("  STEP 3 — FINAL VALIDATION")
    print("─" * 60)

    y_pred_final = trainer.predict(X_test)

    final_report = auditor.audit_predictions(
        y_true=y_test,
        y_pred=y_pred_final,
        sensitive_features=X_test[sensitive_col],
        stage="post-intervention (fair model)",
    )
    final_report.print_report()

    val_cfg = cfg["validation"]
    comparison = auditor.compare_reports(
        baseline=baseline_report,
        final=final_report,
        threshold=val_cfg.get("threshold", 0.1),
        metric=val_cfg.get("primary_metric", "demographic_parity_difference"),
    )
    return final_report, comparison


# ============================================================
# MLflow Logging
# ============================================================

def log_to_mlflow(
    cfg: dict,
    config_path: str,
    baseline_report,
    final_report,
    comparison: dict,
    trainer,
    X_train_fair: pd.DataFrame,
    y_train: pd.Series,
):
    """Log all pipeline results and artifacts to MLflow."""
    exp_cfg = cfg["experiment"]
    mlflow_cfg = cfg.get("mlflow", {})

    mlflow.set_tracking_uri(exp_cfg.get("mlflow_tracking_uri", "mlruns"))
    mlflow.set_experiment(exp_cfg["name"])

    with mlflow.start_run(run_name=f"{cfg['trainer']['name']}-{cfg['transformer']['name']}"):
        # ── Tags ──────────────────────────────────────────────────────────
        mlflow.set_tag("transformer", cfg["transformer"]["name"])
        mlflow.set_tag("trainer", cfg["trainer"]["name"])
        mlflow.set_tag("sensitive_feature", cfg["data"]["sensitive_feature"])
        for k, v in mlflow_cfg.get("extra_tags", {}).items():
            mlflow.set_tag(k, v)

        # ── Params ───────────────────────────────────────────────────────
        mlflow.log_params({
            "repair_level": cfg["transformer"]["params"].get("repair_level", "N/A"),
            "constraint": cfg["trainer"]["params"].get("constraint", "N/A"),
            "base_estimator": cfg["trainer"]["params"].get("base_estimator", "N/A"),
            "eps": cfg["trainer"]["params"].get("eps", "N/A"),
            "test_size": cfg["data"].get("test_size", 0.25),
            "fairness_threshold": cfg["validation"].get("threshold", 0.1),
        })

        # ── Baseline metrics ─────────────────────────────────────────────
        mlflow.log_metrics({
            "baseline_accuracy": baseline_report.overall_accuracy,
            "baseline_f1": baseline_report.overall_f1,
            "baseline_demographic_parity_difference": baseline_report.demographic_parity_difference,
            "baseline_equalized_odds_difference": baseline_report.equalized_odds_difference,
        })

        # ── Final metrics (primary performance + fairness) ───────────────
        mlflow.log_metrics({
            "final_accuracy": final_report.overall_accuracy,
            "final_f1": final_report.overall_f1,
            "final_demographic_parity_difference": final_report.demographic_parity_difference,
            "final_equalized_odds_difference": final_report.equalized_odds_difference,
            "accuracy_delta": comparison["accuracy_delta"],
            "fairness_delta": comparison["delta"],
            "validation_passed": int(comparison["passed"]),
        })

        # ── Model artifact ───────────────────────────────────────────────
        if mlflow_cfg.get("log_model", True):
            try:
                mlflow.sklearn.log_model(trainer, artifact_path="fair_model")
                print("[mlflow] Model artifact logged.")
            except Exception as e:
                print(f"[mlflow] Model logging skipped: {e}")

        # ── Config artifact ──────────────────────────────────────────────
        if mlflow_cfg.get("log_config", True):
            mlflow.log_artifact(config_path, artifact_path="config")
            print("[mlflow] Config artifact logged.")

        run_id = mlflow.active_run().info.run_id
        print(f"[mlflow] Run ID: {run_id}")
        return run_id


# ============================================================
# Entry Point
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="FairML Toolkit — Pipeline Orchestrator")
    parser.add_argument(
        "--config",
        default="config.yml",
        help="Path to the pipeline configuration YAML file.",
    )
    args = parser.parse_args()
    config_path = os.path.abspath(args.config)

    print("\n" + "=" * 60)
    print("  FAIRML TOOLKIT — PIPELINE ORCHESTRATOR")
    print("=" * 60)

    # ── Load config ───────────────────────────────────────────────────────
    cfg = load_config(config_path)

    # ── Load & split data ─────────────────────────────────────────────────
    X, y = load_data(cfg)
    X_train, X_test, y_train, y_test = split_data(X, y, cfg)

    sensitive_col = cfg["data"]["sensitive_feature"]
    auditor = MeasurementModule(sensitive_feature_name=sensitive_col)

    # ── Step 1: Baseline ──────────────────────────────────────────────────
    baseline_report = step1_baseline_measurement(
        auditor, X_train, y_train, X_test, y_test, sensitive_col, cfg
    )

    # ── Step 2: Transform + Train ─────────────────────────────────────────
    trainer, X_train_fair = step2_transform_and_train(X_train, y_train, sensitive_col, cfg)

    # ── Step 3: Final Validation ──────────────────────────────────────────
    final_report, comparison = step3_final_validation(
        auditor, trainer, X_train_fair, X_test, y_test, sensitive_col, baseline_report, cfg
    )
    # ── Experiment Tracking ───────────────────────────────────────────────
    repair_level = cfg["transformer"]["params"]["repair_level"]

    save_experiment_report(
        baseline_report,
        final_report,
        repair_level
    )

    create_comparison_plot(
        baseline_report,
        final_report,
        repair_level
    )
    # ── MLflow Logging ────────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("  MLFLOW LOGGING")
    print("─" * 60)
    run_id = log_to_mlflow(
        cfg, config_path, baseline_report, final_report, comparison, trainer, X_train_fair, y_train
    )

    # ── Summary ───────────────────────────────────────────────────────────
    verdict = "✓ PASSED" if comparison["passed"] else "✗ FAILED"
    print(f"\n{'='*60}")
    print(f"  PIPELINE COMPLETE  —  Validation: {verdict}")
    print(f"  MLflow run ID : {run_id}")
    print(f"  View results  : mlflow ui --backend-store-uri {cfg['experiment'].get('mlflow_tracking_uri', 'mlruns')}")
    print(f"{'='*60}\n")

    return 0 if comparison["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
