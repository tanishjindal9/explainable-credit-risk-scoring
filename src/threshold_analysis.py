import numpy as np
import pandas as pd

from evaluate import evaluate_predictions


def evaluate_thresholds(y_true, y_proba, model_name: str, thresholds=None) -> pd.DataFrame:
    """
    Evaluate model performance across multiple probability thresholds.
    """
    if thresholds is None:
        thresholds = np.arange(0.10, 0.91, 0.05)

    rows = []

    for threshold in thresholds:
        metrics = evaluate_predictions(
            y_true=y_true,
            y_proba=y_proba,
            threshold=float(threshold),
            model_name=model_name
        )
        rows.append(metrics)

    return pd.DataFrame(rows)


def select_threshold(threshold_df: pd.DataFrame, min_recall: float = 0.75) -> float:
    """
    Select threshold using a recall constraint.

    If multiple thresholds satisfy minimum recall, choose the one with best F1.
    If none satisfy minimum recall, choose threshold with best F1 overall.
    """
    candidates = threshold_df[threshold_df["Recall"] >= min_recall].copy()

    if len(candidates) > 0:
        best_row = candidates.sort_values("F1", ascending=False).iloc[0]
    else:
        best_row = threshold_df.sort_values("F1", ascending=False).iloc[0]

    return float(best_row["Threshold"])