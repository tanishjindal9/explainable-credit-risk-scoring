import pandas as pd
from config import TARGET


def load_data(path: str) -> pd.DataFrame:
    """
    Load credit risk dataset from CSV.
    """
    return pd.read_csv(path)


def validate_columns(df: pd.DataFrame, required_columns: list) -> None:
    """
    Check whether all required columns exist.
    """
    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the credit risk dataset.

    Cleaning steps:
    - Remove duplicates
    - Remove unrealistic ages
    - Remove unrealistic employment length values
    - Keep missing values for pipeline imputation
    """
    df = df.copy()

    df = df.drop_duplicates()

    if "person_age" in df.columns:
        df = df[(df["person_age"] >= 18) & (df["person_age"] <= 100)]

    if "person_emp_length" in df.columns:
        df = df[(df["person_emp_length"].isna()) | (df["person_emp_length"] <= 60)]

    if "person_income" in df.columns:
        df = df[df["person_income"] > 0]

    if "loan_amnt" in df.columns:
        df = df[df["loan_amnt"] > 0]

    if TARGET in df.columns:
        df[TARGET] = df[TARGET].astype(int)

    return df


def split_features_target(df: pd.DataFrame, feature_columns: list):
    """
    Split data into X and y.
    """
    X = df[feature_columns].copy()
    y = df[TARGET].copy()

    return X, y