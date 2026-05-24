# Explainable and Fair Credit Risk Scoring System with Calibrated Machine Learning

## Project Overview

This project builds a responsible AI credit-risk scoring prototype that predicts loan default risk using borrower, loan and credit-history features.

The project goes beyond basic classification by including:

- model comparison
- leakage analysis with and without `loan_grade`
- class imbalance handling
- threshold optimisation
- probability calibration
- SHAP explainability
- fairness/group analysis
- false positive and false negative analysis
- Streamlit dashboard
- model card and data card

## Dataset

Dataset: Credit Risk Dataset from Kaggle  
https://www.kaggle.com/datasets/laotse/credit-risk-dataset

Target variable:

- `loan_status`
- `0`: non-default / low risk
- `1`: default / high risk

## Research Question

Can a machine learning model predict loan default risk while remaining explainable, reasonably calibrated and transparent about fairness limitations across borrower groups?

## Models Compared

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost with loan_grade
- XGBoost without loan_grade
- Calibrated XGBoost without loan_grade

## Why Remove loan_grade?

`loan_grade` may introduce target leakage because it can represent lender-created risk assessment. Therefore, the final model excludes `loan_grade` and uses it only for leakage comparison.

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

## Explainability

SHAP is used to explain:

- global feature importance
- local applicant-level predictions

## Fairness and Error Analysis

The project analyses model behaviour across:

- home ownership
- loan intent
- previous default flag
- age bands
- income bands

False positives and false negatives are also saved and analysed.

## How to Run Locally

```bash
pip install -r requirements.txt
python src/train.py
python src/explain.py
streamlit run app/streamlit_app.py