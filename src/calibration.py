import pandas as pd

from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss


def build_calibrated_model(base_model, method: str = "sigmoid", cv: int = 5):
    """
    Build calibrated model.

    method:
    - sigmoid: Platt scaling, more stable for smaller datasets
    - isotonic: more flexible but can overfit if data is limited
    """
    try:
        return CalibratedClassifierCV(estimator=base_model, method=method, cv=cv)
    except TypeError:
        return CalibratedClassifierCV(base_estimator=base_model, method=method, cv=cv)


def calibration_metrics(y_true, y_proba_uncalibrated, y_proba_calibrated) -> pd.DataFrame:
    """
    Compare Brier score before and after calibration.
    Lower Brier score is better.
    """
    return pd.DataFrame([
        {
            "Model": "Uncalibrated",
            "Brier_Score": brier_score_loss(y_true, y_proba_uncalibrated)
        },
        {
            "Model": "Calibrated",
            "Brier_Score": brier_score_loss(y_true, y_proba_calibrated)
        }
    ])


def get_calibration_curve(y_true, y_proba, n_bins: int = 10) -> pd.DataFrame:
    """
    Return calibration curve points.
    """
    prob_true, prob_pred = calibration_curve(y_true, y_proba, n_bins=n_bins)

    return pd.DataFrame({
        "Mean_Predicted_Probability": prob_pred,
        "Observed_Default_Rate": prob_true
    })