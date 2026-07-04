"""
survival_analysis.py

Kaplan-Meier survival curve estimation and log-rank testing for group comparisons.
"""

import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test

from data_preprocessing import DURATION_COL, EVENT_COL


def fit_overall_km(df, save_path=None):
    """Fit and plot the overall Kaplan-Meier survival curve for the whole cohort."""
    kmf = KaplanMeierFitter()
    kmf.fit(durations=df[DURATION_COL], event_observed=df[EVENT_COL], label="Overall cohort")

    fig, ax = plt.subplots(figsize=(8, 5))
    kmf.plot_survival_function(ax=ax)
    ax.set_title("Overall Survival — Kaplan-Meier Estimate")
    ax.set_xlabel("Months since diagnosis")
    ax.set_ylabel("Survival probability")
    ax.grid(alpha=0.3)

    median_survival = kmf.median_survival_time_
    print(f"[KM] Median survival time (overall cohort): {median_survival:.1f} months")

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[KM] saved overall survival curve to {save_path}")
    plt.close(fig)
    return kmf


def compare_groups_km(df, group_col, save_path=None):
    """
    Fit separate Kaplan-Meier curves for each level of `group_col` and run a
    log-rank test to check whether survival differs significantly between groups.
    """
    groups = df[group_col].dropna().unique()
    if len(groups) < 2:
        print(f"[KM] skipping {group_col}: fewer than 2 groups present")
        return None

    fig, ax = plt.subplots(figsize=(8, 5))
    fitted = {}
    for g in sorted(groups, key=str):
        mask = df[group_col] == g
        kmf = KaplanMeierFitter()
        kmf.fit(
            durations=df.loc[mask, DURATION_COL],
            event_observed=df.loc[mask, EVENT_COL],
            label=f"{group_col}={g} (n={mask.sum()})",
        )
        kmf.plot_survival_function(ax=ax)
        fitted[g] = kmf

    ax.set_title(f"Survival by {group_col}")
    ax.set_xlabel("Months since diagnosis")
    ax.set_ylabel("Survival probability")
    ax.grid(alpha=0.3)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[KM] saved {group_col} comparison curve to {save_path}")
    plt.close(fig)

    # Log-rank test: pairwise if 2 groups, multivariate if more than 2.
    if len(groups) == 2:
        g1, g2 = groups
        mask1, mask2 = df[group_col] == g1, df[group_col] == g2
        result = logrank_test(
            df.loc[mask1, DURATION_COL], df.loc[mask2, DURATION_COL],
            event_observed_A=df.loc[mask1, EVENT_COL],
            event_observed_B=df.loc[mask2, EVENT_COL],
        )
        print(f"[log-rank] {group_col} ({g1} vs {g2}): "
              f"test statistic={result.test_statistic:.3f}, p-value={result.p_value:.4f}")
    else:
        result = multivariate_logrank_test(
            df[DURATION_COL], df[group_col], df[EVENT_COL]
        )
        print(f"[log-rank] {group_col} (all groups): "
              f"test statistic={result.test_statistic:.3f}, p-value={result.p_value:.4f}")

    return fitted, result


if __name__ == "__main__":
    import sys
    from data_preprocessing import load_and_clean

    path = sys.argv[1] if len(sys.argv) > 1 else "data/Breast Cancer METABRIC.csv"
    df = load_and_clean(path)

    fit_overall_km(df, save_path="outputs/km_overall.png")
    compare_groups_km(df, "hormone_therapy", save_path="outputs/km_hormone_therapy.png")
    compare_groups_km(df, "tumor_stage", save_path="outputs/km_tumor_stage.png")
