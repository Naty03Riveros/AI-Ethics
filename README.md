# FairML Fairness Pipeline Development Toolkit

> **Sprint 4B** — Integrated end-to-end fairness orchestration for pre-deployment ML workflows.

A production-ready toolkit that transforms isolated fairness modules into a single, systematic, and reproducible pipeline. Built for FairML Consulting to standardize fairness practices across data science teams at scale.

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Project Structure](#project-structure)
3. [Quick Start](#quick-start)
4. [Configuration Guide (config.yml)](#configuration-guide)
5. [Module Reference](#module-reference)
6. [Experiment Tracking](#experiment-tracking)
7. [MLflow Integration](#mlflow-integration)
8. [Adding Your Own Data](#adding-your-own-data)
9. [Installation](#installation)

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        config.yml                               │
│  (transformer · trainer · metrics · thresholds · data source)  │
└──────────────────────────┬──────────────────────────────────────┘
                           │  parsed by
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                   run_pipeline.py                               │
│         (Pipeline Orchestrator — accepts --config flag)        │
└────┬──────────────────┬────────────────────┬────────────────────┘
     │                  │                    │
     ▼                  ▼                    ▼
┌──────────┐    ┌──────────────┐    ┌──────────────────┐
│  STEP 1  │    │   STEP 2     │    │    STEP 3        │
│          │    │              │    │                  │
│Baseline  │    │ Transform    │    │ Final            │
│Measure-  │    │   Data       │    │ Validation       │
│  ment    │    │    +         │    │   +              │
│          │    │ Train Fair   │    │ Report Card      │
│          │    │   Model      │    │                  │
└────┬─────┘    └──────┬───────┘    └───────┬──────────┘
     │                 │                    │
     ▼                 ▼                    ▼
┌──────────────┐  ┌──────────────────────────────────┐  ┌──────────────┐
│ Measurement  │  │ PipelineModule   TrainingModule   │  │ Measurement  │
│   Module     │  │ ─────────────   ─────────────── │  │   Module     │
│              │  │ DisparateImpact  ReductionsWrapper│  │              │
│ audit_dataset│  │ Remover         (ExponGradient   │  │audit_predict │
│ audit_pred   │  │ Reweighing      + DemographicPar)│  │compare_rep   │
│ compare_rep  │  │ LFRTransformer  GridSearchWrapper │  │              │
└──────────────┘  └──────────────────────────────────┘  └──────────────┘
                                   │
                        ┌──────────┴──────────┐
                        │                     │
                        ▼                     ▼
             ┌──────────────────┐   ┌──────────────────────┐
             │     MLflow       │   │  experiment_tracker  │
             │  ─────────────  │   │  ──────────────────  │
             │  • accuracy      │   │  • CSV report per    │
             │  • dem_parity_   │   │    repair_level      │
             │    difference    │   │  • comparison plots  │
             │  • eq_odds_diff  │   │    (plots/ dir)      │
             │  • model artifact│   │                      │
             │  • config.yml    │   │                      │
             └──────────────────┘   └──────────────────────┘
```

### Data Flow

```
Raw Data (CSV or built-in Adult Income)
    │
    │  ► If OpenML is unavailable, a synthetic Adult-like dataset
    │    is generated automatically as a fallback.
    │
    ├──▶ [Step 1] Audit raw label distribution → print bias report
    │    Fit VanillaClassifier → measure baseline fairness metrics
    │
    ├──▶ [Step 2a] DisparateImpactRemover.fit_transform(X_train, y_train)
    │    → X_train_fair (feature distributions equalized across groups)
    │
    ├──▶ [Step 2b] ReductionsWrapper.fit(X_train_fair, y_train)
    │    → fair_model (constrained by DemographicParity ε=0.01)
    │
    └──▶ [Step 3] fair_model.predict(X_test) → y_pred_final
         MeasurementModule.audit_predictions(y_true, y_pred_final, sensitive)
         MeasurementModule.compare_reports(baseline, final, threshold=0.10)
         experiment_tracker → save CSV report + comparison plot
```

---

## Project Structure

```
fairness_toolkit/
│
├── config.yml                  ← Central configuration (edit this to run your pipeline)
├── run_pipeline.py             ← Pipeline orchestrator (main entry point)
├── run_experiments.py          ← Multi-run sweep across repair_level values
├── experiment_tracker.py       ← Per-run CSV reports and comparison plots
├── demo.ipynb                  ← Interactive walkthrough notebook
├── README.md                   ← This file
│
├── reports/                    ← Auto-created; stores per-run and summary CSVs
├── plots/                      ← Auto-created; stores per-run comparison charts
│
└── modules/
    ├── __init__.py
    ├── measurement_module.py   ← Bias detection & fairness auditing
    ├── pipeline_module.py      ← Pre-processing transformers (debiasing)
    └── training_module.py      ← Fairness-aware model training
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install fairlearn mlflow scikit-learn pandas numpy pyyaml aif360 \
            BlackBoxAuditing jupyter nbformat
```

### 2. Run the pipeline (default config)

```bash
python run_pipeline.py
```

### 3. Run with a custom config file

The orchestrator now accepts a `--config` flag so you can maintain multiple config files without editing the default one:

```bash
python run_pipeline.py --config my_cfg.yml
```

### 4. Run a repair-level sweep

To compare multiple `repair_level` values in a single command (results saved to `reports/multi_experiment_comparison.csv`):

```bash
python run_experiments.py
```

### 5. View results in MLflow UI

```bash
mlflow ui --backend-store-uri mlruns
# → open http://localhost:5000
```

### 6. Explore interactively

```bash
jupyter notebook demo.ipynb
```

---

## Configuration Guide

The `config.yml` file is the **single source of truth** for the entire pipeline.
A new user can define a complete fairness workflow without writing any Python.

### Full Annotated Example

```yaml
# ── Experiment metadata ─────────────────────────────────────
experiment:
  name: "adult-income-fairness-pipeline"   # MLflow experiment name
  description: "End-to-end fairness on Adult Income"
  mlflow_tracking_uri: "mlruns"            # or a remote URI
  random_state: 42

# ── Data ────────────────────────────────────────────────────
data:
  source: "adult"              # "adult" = built-in dataset (OpenML or synthetic fallback)
                               # OR: a file path ending in .csv
  target_column: "income"      # binary label column
  sensitive_feature: "sex"     # protected attribute column
  test_size: 0.25              # fraction held out for evaluation
  # csv_path: "data/my_data.csv"  ← for custom CSV

# ── Step 2a: Pre-processing transformer ─────────────────────
transformer:
  name: "DisparateImpactRemover"    # Options:
                                    #   DisparateImpactRemover
                                    #   Reweighing
                                    #   LFRTransformer
  params:
    repair_level: 0.8               # Only for DisparateImpactRemover
                                    # 0.0 = no repair, 1.0 = full repair

# ── Step 2b: Fair training method ───────────────────────────
trainer:
  name: "ReductionsWrapper"         # Options:
                                    #   ReductionsWrapper  (ExponentiatedGradient)
                                    #   GridSearchWrapper
                                    #   VanillaClassifier  (no fairness, for testing)
  params:
    base_estimator: "LogisticRegression"   # LogisticRegression | RandomForest | GradientBoosting
    constraint: "DemographicParity"        # DemographicParity | EqualizedOdds |
                                           # ErrorRateParity | TruePositiveRateParity
    eps: 0.01          # fairness violation tolerance
    max_iter: 50       # maximum reduction iterations
    scale_features: true

# ── Step 3: Final Validation ────────────────────────────────
validation:
  primary_metric: "demographic_parity_difference"   # metric to check against threshold
                                                    # also: equalized_odds_difference
  threshold: 0.10    # pipeline PASSES if final metric ≤ threshold

# ── MLflow Logging ──────────────────────────────────────────
mlflow:
  log_model: true       # save the trained model as an artifact
  log_config: true      # save config.yml as an artifact
  extra_tags:
    team: "FairML Consulting"
    sprint: "4B"
```

### Transformer Options

| Name | Key Parameter | Description |
|------|--------------|-------------|
| `DisparateImpactRemover` | `repair_level` ∈ [0,1] | Repairs feature distributions across groups |
| `Reweighing` | — | Assigns instance weights to equalize (group, label) contributions |
| `LFRTransformer` | `n_prototypes`, `alpha` | Projects into a group-independent latent space |

### Trainer Options

| Name | Constraint Options | Description |
|------|-------------------|-------------|
| `ReductionsWrapper` | DemographicParity, EqualizedOdds, ErrorRateParity, TruePositiveRateParity | Exponentiated Gradient reduction |
| `GridSearchWrapper` | Same as above | Grid search over Lagrange multipliers |
| `VanillaClassifier` | None | Standard sklearn classifier (for baseline/testing) |

---

## Module Reference

### MeasurementModule

```python
from modules.measurement_module import MeasurementModule

auditor = MeasurementModule(sensitive_feature_name="sex")

# Audit raw dataset label distribution
report = auditor.audit_dataset(X, y, stage="my-stage")

# Audit model predictions
fairness_report = auditor.audit_predictions(y_true, y_pred, sensitive_features, stage="post-train")

# Compare two reports
comparison = auditor.compare_reports(
    baseline=baseline_report,
    final=final_report,
    threshold=0.1,
    metric="demographic_parity_difference"
)
```

### PipelineModule

```python
from modules.pipeline_module import DisparateImpactRemover, Reweighing, build_transformer

# Using the registry (config-driven)
transformer = build_transformer("DisparateImpactRemover", {
    "sensitive_feature_name": "sex",
    "repair_level": 0.8,
})
X_fair = transformer.fit_transform(X_train, y_train)

# Reweighing provides sample weights (not a transformed X)
rw = Reweighing(sensitive_feature_name="sex")
rw.fit(X_train, y_train)
weights = rw.get_sample_weights()
```

### TrainingModule

```python
from modules.training_module import ReductionsWrapper, build_trainer

# Using the registry (config-driven)
model = build_trainer("ReductionsWrapper", {
    "base_estimator": "LogisticRegression",
    "constraint": "DemographicParity",
    "sensitive_feature_name": "sex",
    "eps": 0.01,
})
model.fit(X_train_fair, y_train)
y_pred = model.predict(X_test)
```

---

## Experiment Tracking

`experiment_tracker.py` is called automatically at the end of every `run_pipeline.py` run and provides lightweight local tracking independent of MLflow.

### What gets saved

After each run a CSV report and a comparison plot are written to disk:

```
reports/experiment_<repair_level>.csv   ← per-run metrics table
plots/comparison_<repair_level>.png     ← baseline vs. fair-model line chart
```

### Multi-experiment sweep

`run_experiments.py` loops over a predefined list of `repair_level` values (`[0.0, 0.1, 0.3, 0.5, 0.8]`) and aggregates results into a single file:

```
reports/multi_experiment_comparison.csv
```

```python
# Programmatic usage
from experiment_tracker import save_experiment_report, create_comparison_plot

save_experiment_report(baseline_report, final_report, repair_level=0.5)
create_comparison_plot(baseline_report, final_report, repair_level=0.5)
```

### CSV schema

| Column | Description |
|--------|-------------|
| `repair_level` | DisparateImpactRemover repair level used |
| `accuracy_baseline` / `accuracy_final` | Accuracy before and after intervention |
| `f1_baseline` / `f1_final` | F1 score before and after intervention |
| `dpd_baseline` / `dpd_final` | Demographic parity difference |
| `eod_baseline` / `eod_final` | Equalized odds difference |

---

## MLflow Integration

Every `run_pipeline.py` invocation creates an MLflow run with:

**Metrics logged:**
- `baseline_accuracy`, `baseline_f1`
- `baseline_demographic_parity_difference`, `baseline_equalized_odds_difference`
- `final_accuracy`, `final_f1`
- `final_demographic_parity_difference`, `final_equalized_odds_difference`
- `accuracy_delta`, `fairness_delta`
- `validation_passed` (1 = pass, 0 = fail)

**Parameters logged:**
- `repair_level`, `constraint`, `base_estimator`, `eps`, `test_size`, `fairness_threshold`

**Artifacts logged:**
- `fair_model/` — the trained sklearn-compatible model
- `config/config.yml` — exact config used for this run

**Run naming:** each run is automatically named `<trainer>-<transformer>` for easy identification in the UI.

**View the UI:**
```bash
mlflow ui --backend-store-uri mlruns
```

**Compare runs programmatically:**
```python
import mlflow
client = mlflow.tracking.MlflowClient()
runs = client.search_runs(
    experiment_ids=["<id>"],
    order_by=["metrics.final_demographic_parity_difference ASC"]
)
```

---

## Adding Your Own Data

1. Place your CSV at `data/my_dataset.csv`
2. Ensure it has:
   - A binary target column (0/1 or True/False)
   - A binary or categorical protected attribute column
3. Update `config.yml`:

```yaml
data:
  source: "csv"
  csv_path: "data/my_dataset.csv"
  target_column: "approved"       # your label column
  sensitive_feature: "race"       # your protected attribute
```

4. Run: `python run_pipeline.py`

> **Note on the built-in Adult dataset:** when `source: "adult"` is set, the pipeline fetches the UCI Adult Income dataset from OpenML. If OpenML is unreachable, a synthetic dataset that mirrors the statistical structure of the original (including a realistic gender pay gap) is generated automatically as a fallback — no manual intervention required.

---

## Fairness Metrics Reference

| Metric | Ideal Value | Interpretation |
|--------|------------|----------------|
| `demographic_parity_difference` | 0.0 | Max difference in selection rates across groups |
| `demographic_parity_ratio` | 1.0 | Ratio of min/max selection rates (80% rule: ≥0.8) |
| `equalized_odds_difference` | 0.0 | Max difference in TPR and FPR across groups |
| `equalized_odds_ratio` | 1.0 | Ratio version of equalized odds |

**Disparate Impact (dataset audit):** ratio of positive rates between least and most advantaged group. A score below 0.8 signals significant bias.

---

## Team

Built by **FairML Consulting** for Sprint 4B of the Fairness ML Lifecycle project.  
Modules: MeasurementModule · PipelineModule · TrainingModule  
Orchestration: `run_pipeline.py` · `run_experiments.py` · `experiment_tracker.py` · `config.yml`
