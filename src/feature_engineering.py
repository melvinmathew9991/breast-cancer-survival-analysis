"""
feature_engineering.py

Builds the design matrix for the Cox model (one-hot encoding, etc.).
Kept separate from cox_model.py so it has no dependency on lifelines and can
be unit-tested independently of that library being installed.
"""

import pandas as pd

from data_preprocessing import DURATION_COL, EVENT_COL

COVARIATES = [
    "age_at_diagnosis",
    "tumor_size",
    "lymph_nodes_examined_positive",
    "nottingham_prognostic_index",
    "chemotherapy",
    "hormone_therapy",
    "radio_therapy",
    "er_status",
    "her2_status",
]


def prepare_model_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the design matrix for the Cox model: numeric covariates pass through,
    categorical covariates are one-hot encoded (dropping first level to avoid
    the dummy variable trap).
    """
    cols = [c for c in COVARIATES if c in df.columns] + [DURATION_COL, EVENT_COL]
    model_df = df[cols].copy()

    categorical_cols = model_df.select_dtypes(include=["object"]).columns.tolist()

    # A category with only 1 observation can't get an estimable dummy
    # coefficient and will make the Cox model's Hessian singular (or, worse,
    # silently masquerade as "complete separation"). Drop such rows rather
    # than let a single patient crash the whole model fit.
    for col in categorical_cols:
        counts = model_df[col].value_counts()
        rare = counts[counts < 2].index
        if len(rare):
            print(f"[feature_engineering] dropping {(model_df[col].isin(rare)).sum()} "
                  f"row(s) with singleton category in '{col}': {list(rare)}")
            model_df = model_df[~model_df[col].isin(rare)]

    model_df = pd.get_dummies(model_df, columns=categorical_cols, drop_first=True)

    # lifelines expects numeric/boolean dtypes; make sure dummies are int, not bool.
    for col in model_df.columns:
        if model_df[col].dtype == bool:
            model_df[col] = model_df[col].astype(int)

    return model_df


if __name__ == "__main__":
    import sys
    from data_preprocessing import load_and_clean

    path = sys.argv[1] if len(sys.argv) > 1 else "data/synthetic_test_data.csv"
    df = load_and_clean(path)
    model_df = prepare_model_data(df)
    print(model_df.dtypes)
    print(model_df.shape)
    print(f"{model_df.isna().sum().sum()} NaNs in model matrix")
