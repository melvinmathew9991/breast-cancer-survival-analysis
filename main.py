"""
main.py

Runs the full survival analysis pipeline end to end:
  1. Load and clean the data
  2. Kaplan-Meier overall + group comparisons with log-rank tests
  3. Multivariable Cox Proportional Hazards model with diagnostics
  4. Save all plots to outputs/

Usage:
    python main.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from data_preprocessing import load_and_clean
from survival_analysis import fit_overall_km, compare_groups_km
from cox_model import prepare_model_data, fit_cox_model, check_ph_assumption, plot_forest

# -----------------------------------------------------------------------
# CONFIG — data source:
# https://www.kaggle.com/datasets/raghadalharbi/breast-cancer-gene-expression-profiles-metabric
# -----------------------------------------------------------------------
DATA_PATH = "data/Breast Cancer METABRIC.csv"
OUTPUT_DIR = "outputs"


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = load_and_clean(DATA_PATH)

    print("\n" + "=" * 70)
    print("STEP 1: Kaplan-Meier Survival Analysis")
    print("=" * 70)
    fit_overall_km(df, save_path=f"{OUTPUT_DIR}/km_overall.png")
    compare_groups_km(df, "hormone_therapy", save_path=f"{OUTPUT_DIR}/km_hormone_therapy.png")
    compare_groups_km(df, "tumor_stage", save_path=f"{OUTPUT_DIR}/km_tumor_stage.png")
    compare_groups_km(df, "chemotherapy", save_path=f"{OUTPUT_DIR}/km_chemotherapy.png")

    print("\n" + "=" * 70)
    print("STEP 2: Cox Proportional Hazards Model")
    print("=" * 70)
    model_df = prepare_model_data(df)
    cph = fit_cox_model(model_df)
    check_ph_assumption(cph, model_df)
    plot_forest(cph, save_path=f"{OUTPUT_DIR}/forest_plot.png")

    print("\n" + "=" * 70)
    print(f"Done. Plots saved to {OUTPUT_DIR}/")
    print("=" * 70)


if __name__ == "__main__":
    main()
