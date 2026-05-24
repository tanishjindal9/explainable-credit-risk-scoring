# Model Card

## Model Name

Calibrated XGBoost Credit Risk Classifier

## Model Type

Binary classification model.

## Intended Use

Educational decision-support prototype for predicting loan default risk.

## Not Intended Use

This model must not be used for real lending, automated credit approval, automated rejection, or production credit scoring.

## Training Data

Kaggle Credit Risk Dataset.

## Target Variable

`loan_status`

- `0`: non-default
- `1`: default

## Input Features

The final model excludes `loan_grade` to reduce leakage risk.

Final input features:

- person_age
- person_income
- person_home_ownership
- person_emp_length
- loan_intent
- loan_amnt
- loan_int_rate
- loan_percent_income
- cb_person_default_on_file
- cb_person_cred_hist_length

## Models Compared

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost with loan_grade
- XGBoost without loan_grade
- Calibrated XGBoost without loan_grade

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC
- False positive rate
- False negative rate
- Brier score

## Threshold Strategy

A custom threshold was selected using validation-set performance, prioritising recall while maintaining reasonable F1-score.

## Calibration

Probability calibration was applied using sigmoid calibration. Brier score was used to compare calibrated and uncalibrated probabilities.

## Explainability

SHAP was used for:

- Global feature importance
- Local applicant-level explanations

## Fairness Considerations

Group-level analysis was performed across:

- home ownership
- loan intent
- previous default flag
- age bands
- income bands

Because protected attributes are unavailable, this is a limited proxy fairness analysis rather than a complete fairness audit.

## Limitations

- Public dataset may not represent real lending populations.
- Protected characteristics are unavailable.
- Historical bias may exist in the data.
- Some features may proxy for socioeconomic status.
- This model should not be used for real financial decisions.