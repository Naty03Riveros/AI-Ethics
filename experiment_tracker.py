import pandas as pd
import matplotlib.pyplot as plt
import os

os.makedirs("reports", exist_ok=True)
os.makedirs("plots", exist_ok=True)


def save_experiment_report(
    baseline_report,
    final_report,
    repair_level
):

    df = pd.DataFrame([{
        "repair_level": repair_level,

        "accuracy_baseline": baseline_report.overall_accuracy,
        "accuracy_final": final_report.overall_accuracy,

        "f1_baseline": baseline_report.overall_f1,
        "f1_final": final_report.overall_f1,

        "dpd_baseline": baseline_report.demographic_parity_difference,
        "dpd_final": final_report.demographic_parity_difference,

        "eod_baseline": baseline_report.equalized_odds_difference,
        "eod_final": final_report.equalized_odds_difference,
    }])

    csv_path = f"reports/experiment_{repair_level}.csv"

    df.to_csv(csv_path, index=False)

    print(f"[report] Saved: {csv_path}")

    return df


def create_comparison_plot(
    baseline_report,
    final_report,
    repair_level
):

    metrics = ["Accuracy", "F1", "DPD", "EOD"]

    baseline_vals = [
        baseline_report.overall_accuracy,
        baseline_report.overall_f1,
        baseline_report.demographic_parity_difference,
        baseline_report.equalized_odds_difference,
    ]

    final_vals = [
        final_report.overall_accuracy,
        final_report.overall_f1,
        final_report.demographic_parity_difference,
        final_report.equalized_odds_difference,
    ]

    plt.figure(figsize=(8,5))

    x = range(len(metrics))

    plt.plot(x, baseline_vals, marker="o", label="Baseline")
    plt.plot(x, final_vals, marker="o", label="Fair Model")

    plt.xticks(x, metrics)

    plt.title(f"Fairness Comparison (repair={repair_level})")

    plt.legend()

    plot_path = f"plots/comparison_{repair_level}.png"

    plt.savefig(plot_path)

    print(f"[plot] Saved: {plot_path}")