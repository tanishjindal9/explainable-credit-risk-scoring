import pandas as pd
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from data_processing import clean_data, split_features_target


def test_clean_data_removes_duplicates():
    df = pd.DataFrame({
        "person_age": [25, 25],
        "person_income": [50000, 50000],
        "person_emp_length": [3, 3],
        "loan_amnt": [8000, 8000],
        "loan_status": [0, 0]
    })

    cleaned = clean_data(df)

    assert len(cleaned) == 1


def test_split_features_target():
    df = pd.DataFrame({
        "person_age": [25, 30],
        "person_income": [50000, 60000],
        "loan_status": [0, 1]
    })

    X, y = split_features_target(df, ["person_age", "person_income"])

    assert "loan_status" not in X.columns
    assert len(y) == 2