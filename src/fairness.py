import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score


def group_fairness_metrics(
    data: pd.DataFrame,
    group_col: str,
    y_true_col: str = "y_true",
    y_pred_col: str = "y_pred"
) -> pd.DataFrame:
    """
    Compute group-level metrics:
    - Actual default rate
    - Predicted high-risk rate
    - Precision
    - Recall
    - False positive rate
    - False negative rate
    """

    rows = []

    for group_value, group_df in data.groupby(group_col):
        y_true = group_df[y_true_col]
        y_pred = group_df[y_pred_col]

        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

        actual_default_rate = y_true.mean()
        predicted_high_risk_rate = y_pred.mean()

        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)

        false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0
        false_negative_rate = fn / (fn + tp) if (fn + tp) > 0 else 0

        rows.append({
            "Group_Column": group_col,
            "Group": group_value,
            "Count": len(group_df),
            "Actual_Default_Rate": actual_default_rate,
            "Predicted_High_Risk_Rate": predicted_high_risk_rate,
            "Precision": precision,
            "Recall": recall,
            "False_Positive_Rate": false_positive_rate,
            "False_Negative_Rate": false_negative_rate,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
        })

    return pd.DataFrame(rows)