import json
import joblib
import pandas as pd

from config import CALIBRATED_MODEL_PATH, THRESHOLD_PATH


def load_model():
    return joblib.load(CALIBRATED_MODEL_PATH)


def load_threshold():
    with open(THRESHOLD_PATH, "r") as f:
        threshold_data = json.load(f)

    return threshold_data["selected_threshold"]


def predict_credit_risk(input_data: dict) -> dict:
    """
    Predict credit default risk for one applicant.
    """
    model = load_model()
    threshold = load_threshold()

    input_df = pd.DataFrame([input_data])

    probability = model.predict_proba(input_df)[0][1]
    prediction = int(probability >= threshold)

    label = "High Risk" if prediction == 1 else "Low Risk"

    return {
        "risk_label": label,
        "default_probability": round(float(probability), 4),
        "threshold_used": threshold
    }