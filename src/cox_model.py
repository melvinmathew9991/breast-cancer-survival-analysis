"""
cox_model.py

Multivariable Cox Proportional Hazards modeling: fits the model, reports hazard
ratios, evaluates discrimination (concordance index), and formally tests the
proportional hazards assumption via scaled Schoenfeld residuals.
"""

import matplotlib.pyplot as plt
import pandas as pd
from lifelines import CoxPHFitter

from data_preprocessing import DURATION_COL, EVENT_COL
from feature_engineering import prepare_model_data, COVARIATES  # noqa: F401 (re-exported for convenience)


def fit_cox_model(model_df: pd.DataFrame) -> CoxPHFitter:
    """Fit the multivariable Cox Proportional Hazards model."""
    cph = CoxPHFitter()
    cph.fit(model_df, duration_col=DURATION_COL, event_col=EVENT_COL)

    print("\n[Cox PH] Model summary:")
    cph.print_summary(decimals=3)

    c_index = cph.concordance_index_
    print(f"\n[Cox PH] Concordance index (discrimination): {c_index:.3f}")
    print("  (0.5 = no better than chance, 1.0 = perfect discrimination; "
          "0.65-0.75 is typical for clinical survival models)")

    return cph


def check_ph_assumption(cph: CoxPHFitter, model_df: pd.DataFrame, save_dir="outputs"):
    """
    Formally test the proportional hazards assumption using scaled Schoenfeld
    residuals. Variables that fail this test violate a core Cox model assumption
    and may need a time-varying treatment.
    """
    print("\n[Cox PH] Checking proportional hazards assumption "
          "(scaled Schoenfeld residuals)...")
    results = cph.check_assumptions(model_df, p_value_threshold=0.05, show_plots=False)
    return results


def plot_forest(cph: CoxPHFitter, save_path="outputs/forest_plot.png"):
    """Plot a forest plot of hazard ratios with 95% confidence intervals."""
    summary = cph.summary.copy()
    summary["hr"] = summary["exp(coef)"]
    summary["hr_lower"] = summary["exp(coef) lower 95%"]
    summary["hr_upper"] = summary["exp(coef) upper 95%"]
    summary = summary.sort_values("hr")

    fig, ax = plt.subplots(figsize=(8, max(4, len(summary) * 0.4)))
    y_pos = range(len(summary))

    ax.errorbar(
        summary["hr"], y_pos,
        xerr=[summary["hr"] - summary["hr_lower"], summary["hr_upper"] - summary["hr"]],
        fmt="o", color="steelblue", ecolor="gray", capsize=3,
    )
    ax.axvline(x=1, color="red", linestyle="--", linewidth=1, label="HR = 1 (no effect)")
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(summary.index)
    ax.set_xlabel("Hazard Ratio (95% CI)")
    ax.set_title("Cox Proportional Hazards — Forest Plot")
    ax.legend()
    ax.grid(alpha=0.3, axis="x")

    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[Cox PH] saved forest plot to {save_path}")
    plt.close(fig)


if __name__ == "__main__":
    import sys
    from data_preprocessing import load_and_clean

    path = sys.argv[1] if len(sys.argv) > 1 else "data/Breast Cancer METABRIC.csv"
    df = load_and_clean(path)

    model_df = prepare_model_data(df)
    cph = fit_cox_model(model_df)
    check_ph_assumption(cph, model_df)
    plot_forest(cph)
