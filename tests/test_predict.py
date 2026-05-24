import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.predict import predict_credit_risk


def test_predict_credit_risk_output_format():
    sample_applicant = {
        "person_age": 28,
        "person_income": 45000,
        "person_home_ownership": "RENT",
        "person_emp_length": 3.0,
        "loan_intent": "PERSONAL",
        "loan_amnt": 8000,
        "loan_int_rate": 11.5,
        "loan_percent_income": 0.18,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 4
    }

    result = predict_credit_risk(sample_applicant)

    assert "risk_label" in result
    assert "default_probability" in result
    assert 0 <= result["default_probability"] <= 1
    assert result["risk_label"] in ["Low Risk", "High Risk"]