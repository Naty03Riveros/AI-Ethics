import copy
import pandas as pd
import os

from run_pipeline import (
    load_config,
    load_data,
    split_data,
    step1_baseline_measurement,
    step2_transform_and_train,
    step3_final_validation,
)

from modules.measurement_module import MeasurementModule


def run_single_experiment(cfg, repair_level):
    cfg = copy.deepcopy(cfg)
    cfg["transformer"]["params"]["repair_level"] = repair_level

    X, y = load_data(cfg)
    X_train, X_test, y_train, y_test = split_data(X, y, cfg)

    sensitive_col = cfg["data"]["sensitive_feature"]
    auditor = MeasurementModule(sensitive_feature_name=sensitive_col)

    baseline_report = step1_baseline_measurement(
        auditor, X_train, y_train, X_test, y_test, sensitive_col, cfg
    )

    trainer, X_train_fair = step2_transform_and_train(
        X_train, y_train, sensitive_col, cfg
    )

    final_report, comparison = step3_final_validation(
        auditor,
        trainer,
        X_train_fair,
        X_test,
        y_test,
        sensitive_col,
        baseline_report,
        cfg,
    )

    return {
        "repair_level": repair_level,
        "baseline_accuracy": baseline_report.overall_accuracy,
        "final_accuracy": final_report.overall_accuracy,
        "baseline_f1": baseline_report.overall_f1,
        "final_f1": final_report.overall_f1,
        "baseline_dpd": baseline_report.demographic_parity_difference,
        "final_dpd": final_report.demographic_parity_difference,
        "baseline_eod": baseline_report.equalized_odds_difference,
        "final_eod": final_report.equalized_odds_difference,
        "passed": comparison["passed"],
    }


def main():
    cfg = load_config("config.yml")

    repair_levels = [0.0, 0.1, 0.3, 0.5, 0.8]

    results = []

    for repair_level in repair_levels:
        print("\n" + "=" * 70)
        print(f"RUNNING EXPERIMENT — repair_level={repair_level}")
        print("=" * 70)

        result = run_single_experiment(cfg, repair_level)
        results.append(result)

    df = pd.DataFrame(results)
    
    os.makedirs("reports", exist_ok=True)
    df.to_csv("reports/multi_experiment_comparison.csv", index=False)

    print("\nMULTI-EXPERIMENT SUMMARY")
    print(df)

    print("\nSaved: reports/multi_experiment_comparison.csv")


if __name__ == "__main__":
    main()