"""
data_preprocessing.py

Loads and cleans the METABRIC breast cancer clinical dataset for survival analysis.

Real dataset source: https://www.kaggle.com/datasets/raghadalharbi/breast-cancer-gene-expression-profiles-metabric
Expected raw file: Breast Cancer METABRIC.csv
"""

import pandas as pd
import numpy as np

# Clinical columns we care about for survival modeling.
# (The raw file also contains ~500 gene expression + mutation columns, which we
# drop for this clinical-only analysis, but keep the column list here so it's
# easy to extend later.)
CLINICAL_COLUMNS = [
    "patient_id",
    "age_at_diagnosis",
    "type_of_breast_surgery",
    "chemotherapy",
    "er_status",
    "her2_status",
    "hormone_therapy",
    "radio_therapy",
    "neoplasm_histologic_grade",
    "lymph_nodes_examined_positive",
    "nottingham_prognostic_index",
    "tumor_size",
    "tumor_stage",
    "overall_survival_months",
    "overall_survival",
]

DURATION_COL = "overall_survival_months"
EVENT_COL = "overall_survival"  # 1 = death observed, 0 = censored (still alive / lost to follow-up)


def load_raw_data(path: str) -> pd.DataFrame:
    """Load the raw METABRIC CSV file."""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # Some Kaggle mirrors of METABRIC name the duration column
    # "Overall Survival (Months)" and don't provide a ready-made binary event
    # column, only "Overall Survival Status" ("Deceased" / "Living"). Normalize
    # both onto the column names/encoding the rest of the pipeline expects.
    if "overall_survival_(months)" in df.columns and DURATION_COL not in df.columns:
        df = df.rename(columns={"overall_survival_(months)": DURATION_COL})

    if EVENT_COL not in df.columns and "overall_survival_status" in df.columns:
        df[EVENT_COL] = df["overall_survival_status"].map({"Deceased": 1, "Living": 0})

    return df


def select_clinical_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the clinical columns relevant to this analysis."""
    available = [c for c in CLINICAL_COLUMNS if c in df.columns]
    missing = set(CLINICAL_COLUMNS) - set(available)
    if missing:
        print(f"[warning] expected columns not found in file, skipping: {missing}")
    return df[available].copy()


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the clinical dataframe:
      - drop rows with missing duration/event (can't model without these)
      - drop rows with non-positive survival duration (invalid for survival models)
      - impute or drop remaining missing values in covariates
      - standardize categorical value formatting
    """
    df = df.copy()

    # Duration and event are required for any survival model.
    df = df.dropna(subset=[DURATION_COL, EVENT_COL])
    df = df[df[DURATION_COL] > 0]

    # Event column should be binary 0/1.
    df[EVENT_COL] = df[EVENT_COL].astype(int)

    # Numeric covariates: impute missing values with the median.
    numeric_cols = [
        "age_at_diagnosis",
        "lymph_nodes_examined_positive",
        "nottingham_prognostic_index",
        "tumor_size",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].fillna(df[col].median())

    # Categorical covariates: fill missing with an explicit "Unknown" category
    # rather than silently dropping rows, so we don't waste data.
    categorical_cols = [
        "type_of_breast_surgery",
        "chemotherapy",
        "er_status",
        "her2_status",
        "hormone_therapy",
        "radio_therapy",
        "neoplasm_histologic_grade",
        "tumor_stage",
    ]
    for col in categorical_cols:
        if col in df.columns:
            is_missing = df[col].isna()
            # Some sources store these as floats (e.g. tumor_stage=2.0); convert
            # via nullable Int64 first so labels read "2" instead of "2.0".
            numeric = pd.to_numeric(df[col], errors="coerce")
            if numeric.notna().sum() == df[col].notna().sum():
                df[col] = numeric.astype("Int64").astype(str)
            else:
                df[col] = df[col].astype(str).str.strip()
            df.loc[is_missing, col] = "Unknown"
            df[col] = df[col].replace({"": "Unknown"})

    df = df.reset_index(drop=True)
    return df


def load_and_clean(path: str) -> pd.DataFrame:
    """Convenience wrapper: load raw file and return cleaned clinical dataframe."""
    raw = load_raw_data(path)
    clinical = select_clinical_columns(raw)
    cleaned = clean_data(clinical)
    print(f"[data_preprocessing] loaded {len(raw)} rows, "
          f"{len(cleaned)} rows remain after cleaning "
          f"({cleaned[EVENT_COL].sum()} events / {len(cleaned)} total, "
          f"{cleaned[EVENT_COL].mean():.1%} event rate)")
    return cleaned


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "data/Breast Cancer METABRIC.csv"
    df = load_and_clean(path)
    print(df.head())
    print(df.describe(include="all").T)
