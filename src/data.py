"""Loading, cleaning and splitting the Telco churn data."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


def load_raw(path=None) -> pd.DataFrame:
    path = Path(path) if path else config.DATA_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}.\n"
            "Download 'Telco Customer Churn' from "
            "https://www.kaggle.com/datasets/blastchar/telco-customer-churn and put "
            "the CSV in the data/ folder (see data/README.md)."
        )
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix types and blanks. Keeps customerID so scored tables stay readable."""
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    # TotalCharges is text with blanks for brand-new customers (tenure == 0).
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip(),
                                       errors="coerce")
    df.loc[df["TotalCharges"].isna() & (df["tenure"] == 0), "TotalCharges"] = 0.0
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"] * df["tenure"])

    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
    df[config.TARGET] = (df[config.TARGET].astype(str).str.strip() == "Yes").astype(int)

    for col in df.select_dtypes(include=["object", "string"]).columns:
        if col != config.ID_COLUMN:
            df[col] = df[col].str.strip()
    return df.drop_duplicates().reset_index(drop=True)


def feature_columns(df: pd.DataFrame):
    cols = [c for c in df.columns if c not in (config.TARGET, config.ID_COLUMN)]
    numeric = [c for c in config.NUMERIC_FEATURES if c in cols]
    categorical = [c for c in cols if c not in numeric]
    return numeric, categorical


def split(df: pd.DataFrame):
    """Stratified 80/20 split. Do this BEFORE fitting any preprocessing."""
    X = df.drop(columns=[config.TARGET, config.ID_COLUMN], errors="ignore")
    y = df[config.TARGET]
    return train_test_split(X, y, test_size=config.TEST_SIZE, stratify=y,
                            random_state=config.RANDOM_STATE)


def load_clean(path=None) -> pd.DataFrame:
    return clean(load_raw(path))
