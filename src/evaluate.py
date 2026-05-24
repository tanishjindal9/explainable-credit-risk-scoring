import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)


def evaluate_predictions(y_true, y_proba, threshold: float = 0.5, model_name: str = "Model") -> dict:
    """
    Evaluate predicted probabilities using a selected threshold.
    """
    y_pred = (y_proba >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0
    false_negative_rate = fn / (fn + tp) if (fn + tp) > 0 else 0

    return {
        "Model": model_name,
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, y_proba),
        "PR_AUC": average_precision_score(y_true, y_proba),
        "False_Positive_Rate": false_positive_rate,
        "False_Negative_Rate": false_negative_rate,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
    }


def evaluate_model(model, X, y, model_name: str, threshold: float = 0.5) -> dict:
    """
    Evaluate a fitted model.
    """
    y_proba = model.predict_proba(X)[:, 1]
    return evaluate_predictions(y, y_proba, threshold, model_name)


def save_results(results: list, output_path: str) -> pd.DataFrame:
    """
    Save evaluation results to CSV.
    """
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_path, index=False)
    return results_df