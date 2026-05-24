# Final Report: Explainable and Fair Credit Risk Scoring System


---

## 1. Problem Statement

Credit risk scoring is the process of estimating whether a borrower is likely to repay a loan or default. This project builds a machine learning decision-support prototype for predicting loan default risk using borrower, loan and credit-history features.

The research question for this project is:

> Can a machine learning model predict loan default risk while remaining explainable, reasonably calibrated and transparent about fairness limitations across borrower groups?

This project is not designed for real lending decisions. It is an educational and portfolio-focused prototype demonstrating responsible machine learning practice in a financial-risk context.


---

## 2. Dataset Overview

The project uses the Kaggle Credit Risk Dataset.

The target variable is `loan_status`:

- `0`: non-default / low risk
- `1`: default / high risk

The dataset includes borrower, loan and credit-history features such as:

- `person_age`
- `person_income`
- `person_home_ownership`
- `person_emp_length`
- `loan_intent`
- `loan_grade`
- `loan_amnt`
- `loan_int_rate`
- `loan_percent_income`
- `cb_person_default_on_file`
- `cb_person_cred_hist_length`

A data card is provided in `reports/data_card.md`.


---

## 3. Data Cleaning

The cleaning pipeline applies the following steps:

1. Removes duplicate records.
2. Removes unrealistic age values.
3. Removes unrealistic employment-length values.
4. Removes invalid income and loan-amount records.
5. Preserves missing values for model-pipeline imputation.
6. Converts the target variable to integer format.

The preprocessing pipeline applies median imputation and standard scaling to numerical variables, and most-frequent imputation plus one-hot encoding to categorical variables.


---

## 4. Exploratory Data Analysis

The EDA stage investigates dataset shape, feature types, missing-value patterns, target imbalance, default rates across borrower groups, and differences in financial variables between default and non-default applicants.

Important questions include whether defaults are more common for applicants with high loan-to-income ratios, previous default history, certain loan intents, or specific home ownership groups.


---

## 5. Class Imbalance

Credit default data is usually imbalanced because non-default cases often outnumber default cases. Therefore, accuracy alone is not enough.

This project evaluates models using accuracy, precision, recall, F1-score, ROC-AUC, PR-AUC, false positive rate and false negative rate.

Recall, PR-AUC and false negative rate are especially important because false negatives represent defaulting borrowers incorrectly classified as low risk.


---

## 6. Feature Leakage Analysis

The feature `loan_grade` may introduce leakage because it can represent a lender-created assessment of borrower risk. If a model relies heavily on this feature, it may appear strong without truly learning risk from raw borrower and loan characteristics.

To address this, two modelling pipelines were created:

1. Model with `loan_grade`.
2. Model without `loan_grade`.

The final model is selected from the pipeline without `loan_grade` to reduce leakage risk and make the model more defensible.


---

## 7. Model Development

The following models were compared:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost with `loan_grade`
- XGBoost without `loan_grade`
- Calibrated XGBoost without `loan_grade`

Logistic Regression provides a transparent baseline. Tree-based models capture non-linear relationships and interactions. XGBoost is used as the strongest ensemble model.


---

## 8. Model Comparison

Validation-set model comparison:

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC_AUC | PR_AUC | False_Positive_Rate | False_Negative_Rate | TN | FP | FN | TP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost_with_grade | 0.5000 | 0.9065 | 0.7904 | 0.7793 | 0.7848 | 0.9423 | 0.8903 | 0.0579 | 0.2207 | 4771 | 293 | 313 | 1105 |
| Random Forest_with_grade | 0.5000 | 0.9273 | 0.9638 | 0.6939 | 0.8069 | 0.9316 | 0.8785 | 0.0073 | 0.3061 | 5027 | 37 | 434 | 984 |
| XGBoost_without_grade | 0.5000 | 0.8874 | 0.7278 | 0.7750 | 0.7507 | 0.9346 | 0.8728 | 0.0812 | 0.2250 | 4653 | 411 | 319 | 1099 |
| Random Forest_without_grade | 0.5000 | 0.9145 | 0.9435 | 0.6481 | 0.7684 | 0.9210 | 0.8550 | 0.0109 | 0.3519 | 5009 | 55 | 499 | 919 |
| Decision Tree_with_grade | 0.5000 | 0.8898 | 0.7518 | 0.7412 | 0.7464 | 0.8953 | 0.8095 | 0.0685 | 0.2588 | 4717 | 347 | 367 | 1051 |
| Decision Tree_without_grade | 0.5000 | 0.8939 | 0.8141 | 0.6671 | 0.7333 | 0.8927 | 0.7983 | 0.0427 | 0.3329 | 4848 | 216 | 472 | 946 |
| Logistic Regression_with_grade | 0.5000 | 0.8195 | 0.5643 | 0.7673 | 0.6503 | 0.8691 | 0.7162 | 0.1659 | 0.2327 | 4224 | 840 | 330 | 1088 |
| Logistic Regression_without_grade | 0.5000 | 0.7800 | 0.4981 | 0.7461 | 0.5974 | 0.8494 | 0.6720 | 0.2105 | 0.2539 | 3998 | 1066 | 360 | 1058 |

The comparison focuses on both ranking performance and classification quality. PR-AUC is especially important when the positive class is less frequent.


---

## 9. Threshold Optimisation

The default classification threshold of 0.5 is not always suitable for credit risk. A lower threshold catches more risky borrowers but may reject more good borrowers. A higher threshold reduces false positives but may miss risky borrowers.

Selected threshold: `0.3500000000000001`

Threshold optimisation results:

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC_AUC | PR_AUC | False_Positive_Rate | False_Negative_Rate | TN | FP | FN | TP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Calibrated_XGBoost_without_grade | 0.1000 | 0.8122 | 0.5432 | 0.8914 | 0.6750 | 0.9355 | 0.8746 | 0.2099 | 0.1086 | 4001 | 1063 | 154 | 1264 |
| Calibrated_XGBoost_without_grade | 0.1500 | 0.8497 | 0.6138 | 0.8441 | 0.7108 | 0.9355 | 0.8746 | 0.1487 | 0.1559 | 4311 | 753 | 221 | 1197 |
| Calibrated_XGBoost_without_grade | 0.2000 | 0.8689 | 0.6638 | 0.8117 | 0.7303 | 0.9355 | 0.8746 | 0.1151 | 0.1883 | 4481 | 583 | 267 | 1151 |
| Calibrated_XGBoost_without_grade | 0.2500 | 0.8831 | 0.7110 | 0.7842 | 0.7458 | 0.9355 | 0.8746 | 0.0893 | 0.2158 | 4612 | 452 | 306 | 1112 |
| Calibrated_XGBoost_without_grade | 0.3000 | 0.8963 | 0.7612 | 0.7666 | 0.7639 | 0.9355 | 0.8746 | 0.0673 | 0.2334 | 4723 | 341 | 331 | 1087 |
| Calibrated_XGBoost_without_grade | 0.3500 | 0.9036 | 0.7944 | 0.7546 | 0.7740 | 0.9355 | 0.8746 | 0.0547 | 0.2454 | 4787 | 277 | 348 | 1070 |
| Calibrated_XGBoost_without_grade | 0.4000 | 0.9076 | 0.8232 | 0.7355 | 0.7769 | 0.9355 | 0.8746 | 0.0442 | 0.2645 | 4840 | 224 | 375 | 1043 |
| Calibrated_XGBoost_without_grade | 0.4500 | 0.9121 | 0.8516 | 0.7243 | 0.7828 | 0.9355 | 0.8746 | 0.0353 | 0.2757 | 4885 | 179 | 391 | 1027 |
| Calibrated_XGBoost_without_grade | 0.5000 | 0.9144 | 0.8782 | 0.7066 | 0.7831 | 0.9355 | 0.8746 | 0.0274 | 0.2934 | 4925 | 139 | 416 | 1002 |
| Calibrated_XGBoost_without_grade | 0.5500 | 0.9161 | 0.9039 | 0.6897 | 0.7824 | 0.9355 | 0.8746 | 0.0205 | 0.3103 | 4960 | 104 | 440 | 978 |
| Calibrated_XGBoost_without_grade | 0.6000 | 0.9182 | 0.9253 | 0.6812 | 0.7847 | 0.9355 | 0.8746 | 0.0154 | 0.3188 | 4986 | 78 | 452 | 966 |
| Calibrated_XGBoost_without_grade | 0.6500 | 0.9175 | 0.9402 | 0.6650 | 0.7790 | 0.9355 | 0.8746 | 0.0118 | 0.3350 | 5004 | 60 | 475 | 943 |
| Calibrated_XGBoost_without_grade | 0.7000 | 0.9178 | 0.9585 | 0.6523 | 0.7763 | 0.9355 | 0.8746 | 0.0079 | 0.3477 | 5024 | 40 | 493 | 925 |
| Calibrated_XGBoost_without_grade | 0.7500 | 0.9158 | 0.9678 | 0.6361 | 0.7677 | 0.9355 | 0.8746 | 0.0059 | 0.3639 | 5034 | 30 | 516 | 902 |
| Calibrated_XGBoost_without_grade | 0.8000 | 0.9119 | 0.9764 | 0.6121 | 0.7525 | 0.9355 | 0.8746 | 0.0041 | 0.3879 | 5043 | 21 | 550 | 868 |

The selected threshold balances recall for high-risk applicants with F1-score and false positive impact.


---

## 10. Probability Calibration

Credit-risk models should provide meaningful probability estimates, not only class labels. A model that predicts a 70% default probability should ideally correspond to approximately 70 defaults out of 100 similar applicants.

Probability calibration was applied using sigmoid calibration.

Calibration results:

| Model | Brier_Score |
| --- | --- |
| Uncalibrated | 0.0860 |
| Calibrated | 0.0668 |

Lower Brier score indicates better probability calibration.


---

## 11. Final Test Results

Final test-set performance:

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC_AUC | PR_AUC | False_Positive_Rate | False_Negative_Rate | TN | FP | FN | TP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Final_Calibrated_XGBoost_without_grade | 0.3500 | 0.9068 | 0.7971 | 0.7701 | 0.7834 | 0.9360 | 0.8810 | 0.0549 | 0.2299 | 4786 | 278 | 326 | 1092 |

These results represent the final evaluation of the calibrated model using the selected threshold.


---

## 12. SHAP Explainability

SHAP was used to explain the final model through global feature importance and local applicant-level explanations.

Top global SHAP features:

| Feature | Mean_Abs_SHAP |
| --- | --- |
| num__loan_int_rate | 0.8153 |
| num__loan_percent_income | 0.7625 |
| num__person_income | 0.6685 |
| cat__person_home_ownership_OWN | 0.3405 |
| cat__person_home_ownership_RENT | 0.3093 |
| cat__loan_intent_VENTURE | 0.2480 |
| cat__loan_intent_HOMEIMPROVEMENT | 0.1413 |
| cat__loan_intent_DEBTCONSOLIDATION | 0.1151 |
| num__loan_amnt | 0.1077 |
| num__person_emp_length | 0.0954 |

![SHAP global feature importance bar plot](figures/shap_summary_bar.png)

*SHAP global feature importance bar plot.*

![SHAP global beeswarm plot](figures/shap_summary_beeswarm.png)

*SHAP global beeswarm plot.*

![SHAP local waterfall explanation](figures/shap_local_waterfall.png)

*SHAP local waterfall explanation.*

The SHAP analysis helps identify which borrower and loan features increase or reduce predicted default risk.


---

## 13. Fairness and Group Analysis

Because protected characteristics such as race are not available, this project performs a limited proxy/group analysis rather than a complete fairness audit.

Groups analysed include home ownership, loan intent, previous default flag, age bands and income bands.

Fairness summary:

| Group_Column | Group | Count | Actual_Default_Rate | Predicted_High_Risk_Rate | Precision | Recall | False_Positive_Rate | False_Negative_Rate | TN | FP | FN | TP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| person_home_ownership | MORTGAGE | 2651 | 0.1294 | 0.1068 | 0.6290 | 0.5190 | 0.0455 | 0.4810 | 2203 | 105 | 165 | 178 |
| income_band | (80000.0, 1900000.0] | 1564 | 0.0946 | 0.0857 | 0.6567 | 0.5946 | 0.0325 | 0.4054 | 1370 | 46 | 60 | 88 |
| income_band | (55200.0, 80000.0] | 1676 | 0.1766 | 0.1474 | 0.7895 | 0.6588 | 0.0377 | 0.3412 | 1328 | 52 | 101 | 195 |
| loan_intent | EDUCATION | 1239 | 0.1743 | 0.1614 | 0.7750 | 0.7176 | 0.0440 | 0.2824 | 978 | 45 | 61 | 155 |
| cb_person_default_on_file | N | 5376 | 0.1782 | 0.1562 | 0.8357 | 0.7328 | 0.0312 | 0.2672 | 4280 | 138 | 256 | 702 |
| loan_intent | PERSONAL | 1085 | 0.2074 | 0.2009 | 0.7569 | 0.7333 | 0.0616 | 0.2667 | 807 | 53 | 60 | 165 |
| income_band | (38400.0, 55200.0] | 1606 | 0.2080 | 0.1949 | 0.7891 | 0.7395 | 0.0519 | 0.2605 | 1206 | 66 | 87 | 247 |
| age_band | 26-35 | 2726 | 0.2179 | 0.2095 | 0.7758 | 0.7458 | 0.0600 | 0.2542 | 2004 | 128 | 151 | 443 |
| age_band | 50+ | 65 | 0.2462 | 0.2308 | 0.8000 | 0.7500 | 0.0612 | 0.2500 | 46 | 3 | 4 | 12 |
| loan_intent | MEDICAL | 1241 | 0.2788 | 0.2482 | 0.8539 | 0.7601 | 0.0503 | 0.2399 | 850 | 45 | 83 | 263 |
| age_band | 18-25 | 3025 | 0.2271 | 0.2152 | 0.8295 | 0.7860 | 0.0475 | 0.2140 | 2227 | 111 | 147 | 540 |
| loan_intent | HOMEIMPROVEMENT | 733 | 0.2469 | 0.2701 | 0.7273 | 0.7956 | 0.0978 | 0.2044 | 498 | 54 | 37 | 144 |
| loan_intent | DEBTCONSOLIDATION | 1010 | 0.2931 | 0.2871 | 0.8138 | 0.7973 | 0.0756 | 0.2027 | 660 | 54 | 60 | 236 |
| person_home_ownership | OTHER | 23 | 0.2174 | 0.1739 | 1.0000 | 0.8000 | 0.0000 | 0.2000 | 18 | 0 | 1 | 4 |
| age_band | 36-50 | 666 | 0.1817 | 0.1997 | 0.7293 | 0.8017 | 0.0661 | 0.1983 | 509 | 36 | 24 | 97 |

This analysis helps identify whether model errors are concentrated in specific borrower segments.


---

## 14. Error Analysis

The project saves false positive and false negative cases for inspection.

False positives: `278`

False negatives: `326`

Saved files:

- `reports/tables/false_positives.csv`
- `reports/tables/false_negatives.csv`

False positives represent applicants predicted as high risk even though they did not default. False negatives represent applicants predicted as low risk even though they defaulted.


---

## 15. Streamlit Dashboard

A Streamlit dashboard was built to allow user-level prediction.

The dashboard provides:

- Applicant input form
- Calibrated default probability
- Low-risk / high-risk classification
- Selected decision threshold
- Top SHAP explanation factors
- Responsible AI warning

Run the dashboard using:

`streamlit run app/streamlit_app.py`


---

## 16. Limitations

This project has several important limitations:

1. The dataset is public and may not represent real lending populations.
2. Protected attributes are unavailable, so a full fairness audit is not possible.
3. Some available features may proxy for socioeconomic status.
4. `loan_grade` may introduce leakage and is excluded from the final model.
5. Historical bias may exist in the data.
6. The model should not be used for real lending decisions.
7. The system is an educational decision-support prototype, not a production credit-scoring system.


---

## 17. Future Improvements

Future work could include:

- Testing additional models such as LightGBM or CatBoost.
- Adding stronger hyperparameter tuning.
- Building a FastAPI prediction service.
- Adding Docker-based deployment.
- Adding GitHub Actions for automated testing.
- Running more detailed fairness analysis if protected attributes become available.
- Adding reject inference and expected-loss modelling.
- Comparing models using cost-sensitive evaluation.
- Adding monitoring for model drift and calibration drift.


---

## 18. Conclusion

This project demonstrates a responsible machine learning workflow for credit risk scoring. It combines predictive modelling, leakage analysis, class imbalance handling, threshold optimisation, probability calibration, explainability and fairness-aware evaluation.

The final system is positioned as an educational decision-support prototype rather than a real lending system. The project shows how machine learning can be used in financial-risk modelling while also documenting limitations, interpretability and responsible AI considerations.
