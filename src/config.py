from pathlib import Path

# Paths
DATA_PATH = Path("data/raw/credit_risk_dataset.csv")
PROCESSED_DATA_PATH = Path("data/processed/credit_risk_clean.csv")

MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
FIGURES_DIR = Path("reports/figures")
TABLES_DIR = Path("reports/tables")

MODEL_WITH_GRADE_PATH = MODELS_DIR / "model_with_grade.pkl"
MODEL_WITHOUT_GRADE_PATH = MODELS_DIR / "model_without_grade.pkl"
CALIBRATED_MODEL_PATH = MODELS_DIR / "calibrated_model.pkl"

THRESHOLD_PATH = MODELS_DIR / "selected_threshold.json"

TARGET = "loan_status"

FEATURES_WITH_GRADE = [
    "person_age",
    "person_income",
    "person_home_ownership",
    "person_emp_length",
    "loan_intent",
    "loan_grade",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_default_on_file",
    "cb_person_cred_hist_length",
]

FEATURES_WITHOUT_GRADE = [
    "person_age",
    "person_income",
    "person_home_ownership",
    "person_emp_length",
    "loan_intent",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_default_on_file",
    "cb_person_cred_hist_length",
]

NUMERIC_FEATURES_WITH_GRADE = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]

CATEGORICAL_FEATURES_WITH_GRADE = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file",
]

NUMERIC_FEATURES_WITHOUT_GRADE = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]

CATEGORICAL_FEATURES_WITHOUT_GRADE = [
    "person_home_ownership",
    "loan_intent",
    "cb_person_default_on_file",
]

RANDOM_STATE = 42