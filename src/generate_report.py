from pathlib import Path
import json
import pandas as pd


TABLES_DIR = Path("reports/tables")
FIGURES_DIR = Path("reports/figures")
MODELS_DIR = Path("models")
REPORT_PATH = Path("reports/final_report.md")


def read_csv_if_exists(path: Path):
    if path.exists():
        return pd.read_csv(path)
    return None


def read_threshold():
    threshold_path = MODELS_DIR / "selected_threshold.json"

    if not threshold_path.exists():
        return "[RUN TRAINING SCRIPT FIRST]"

    with open(threshold_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data.get("selected_threshold", "[MISSING THRESHOLD]")


def clean_value(value):
    if pd.isna(value):
        return ""

    if isinstance(value, float):
        return f"{value:.4f}"

    return str(value).replace("|", "\\|")


def df_to_markdown(df, max_rows=None):
    if df is None or df.empty:
        return "_No table available. Run the relevant script first._"

    if max_rows is not None:
        df = df.head(max_rows)

    df = df.copy()

    headers = list(df.columns)
    header_row = "| " + " | ".join(headers) + " |"
    separator_row = "| " + " | ".join(["---"] * len(headers)) + " |"

    rows = []

    for _, row in df.iterrows():
        row_values = [clean_value(row[col]) for col in headers]
        rows.append("| " + " | ".join(row_values) + " |")

    return "\n".join([header_row, separator_row] + rows)


def image_if_exists(image_name, caption):
    image_path = FIGURES_DIR / image_name

    if image_path.exists():
        return f"![{caption}](figures/{image_name})\n\n*{caption}.*"

    return f"_[Figure missing: {image_name}. Run the relevant script first.]_"


def main():
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    model_comparison = read_csv_if_exists(TABLES_DIR / "model_comparison_validation.csv")
    calibration_results = read_csv_if_exists(TABLES_DIR / "calibration_results_validation.csv")
    threshold_results = read_csv_if_exists(TABLES_DIR / "threshold_optimisation_validation.csv")
    final_test_results = read_csv_if_exists(TABLES_DIR / "final_test_results.csv")
    shap_importance = read_csv_if_exists(TABLES_DIR / "shap_global_importance.csv")
    fairness_results = read_csv_if_exists(TABLES_DIR / "fairness_all_groups.csv")
    false_positives = read_csv_if_exists(TABLES_DIR / "false_positives.csv")
    false_negatives = read_csv_if_exists(TABLES_DIR / "false_negatives.csv")

    selected_threshold = read_threshold()

    if model_comparison is not None and "PR_AUC" in model_comparison.columns:
        model_comparison_sorted = model_comparison.sort_values("PR_AUC", ascending=False)
    else:
        model_comparison_sorted = model_comparison

    if shap_importance is not None:
        shap_top = shap_importance.head(10)
    else:
        shap_top = None

    if fairness_results is not None and not fairness_results.empty:
        fairness_summary = fairness_results.sort_values(
            ["False_Negative_Rate", "False_Positive_Rate"],
            ascending=False
        ).head(15)
    else:
        fairness_summary = None

    fp_count = len(false_positives) if false_positives is not None else "[RUN TRAINING SCRIPT FIRST]"
    fn_count = len(false_negatives) if false_negatives is not None else "[RUN TRAINING SCRIPT FIRST]"

    sections = []

    sections.append("# Final Report: Explainable and Fair Credit Risk Scoring System\n")

    sections.append(
        "## 1. Problem Statement\n\n"
        "Credit risk scoring is the process of estimating whether a borrower is likely to repay a loan or default. "
        "This project builds a machine learning decision-support prototype for predicting loan default risk using borrower, "
        "loan and credit-history features.\n\n"
        "The research question for this project is:\n\n"
        "> Can a machine learning model predict loan default risk while remaining explainable, reasonably calibrated "
        "and transparent about fairness limitations across borrower groups?\n\n"
        "This project is not designed for real lending decisions. It is an educational and portfolio-focused prototype "
        "demonstrating responsible machine learning practice in a financial-risk context.\n"
    )

    sections.append(
        "## 2. Dataset Overview\n\n"
        "The project uses the Kaggle Credit Risk Dataset.\n\n"
        "The target variable is `loan_status`:\n\n"
        "- `0`: non-default / low risk\n"
        "- `1`: default / high risk\n\n"
        "The dataset includes borrower, loan and credit-history features such as:\n\n"
        "- `person_age`\n"
        "- `person_income`\n"
        "- `person_home_ownership`\n"
        "- `person_emp_length`\n"
        "- `loan_intent`\n"
        "- `loan_grade`\n"
        "- `loan_amnt`\n"
        "- `loan_int_rate`\n"
        "- `loan_percent_income`\n"
        "- `cb_person_default_on_file`\n"
        "- `cb_person_cred_hist_length`\n\n"
        "A data card is provided in `reports/data_card.md`.\n"
    )

    sections.append(
        "## 3. Data Cleaning\n\n"
        "The cleaning pipeline applies the following steps:\n\n"
        "1. Removes duplicate records.\n"
        "2. Removes unrealistic age values.\n"
        "3. Removes unrealistic employment-length values.\n"
        "4. Removes invalid income and loan-amount records.\n"
        "5. Preserves missing values for model-pipeline imputation.\n"
        "6. Converts the target variable to integer format.\n\n"
        "The preprocessing pipeline applies median imputation and standard scaling to numerical variables, "
        "and most-frequent imputation plus one-hot encoding to categorical variables.\n"
    )

    sections.append(
        "## 4. Exploratory Data Analysis\n\n"
        "The EDA stage investigates dataset shape, feature types, missing-value patterns, target imbalance, "
        "default rates across borrower groups, and differences in financial variables between default and non-default applicants.\n\n"
        "Important questions include whether defaults are more common for applicants with high loan-to-income ratios, "
        "previous default history, certain loan intents, or specific home ownership groups.\n"
    )

    sections.append(
        "## 5. Class Imbalance\n\n"
        "Credit default data is usually imbalanced because non-default cases often outnumber default cases. "
        "Therefore, accuracy alone is not enough.\n\n"
        "This project evaluates models using accuracy, precision, recall, F1-score, ROC-AUC, PR-AUC, "
        "false positive rate and false negative rate.\n\n"
        "Recall, PR-AUC and false negative rate are especially important because false negatives represent "
        "defaulting borrowers incorrectly classified as low risk.\n"
    )

    sections.append(
        "## 6. Feature Leakage Analysis\n\n"
        "The feature `loan_grade` may introduce leakage because it can represent a lender-created assessment of borrower risk. "
        "If a model relies heavily on this feature, it may appear strong without truly learning risk from raw borrower "
        "and loan characteristics.\n\n"
        "To address this, two modelling pipelines were created:\n\n"
        "1. Model with `loan_grade`.\n"
        "2. Model without `loan_grade`.\n\n"
        "The final model is selected from the pipeline without `loan_grade` to reduce leakage risk and make the model more defensible.\n"
    )

    sections.append(
        "## 7. Model Development\n\n"
        "The following models were compared:\n\n"
        "- Logistic Regression\n"
        "- Decision Tree\n"
        "- Random Forest\n"
        "- XGBoost with `loan_grade`\n"
        "- XGBoost without `loan_grade`\n"
        "- Calibrated XGBoost without `loan_grade`\n\n"
        "Logistic Regression provides a transparent baseline. Tree-based models capture non-linear relationships and interactions. "
        "XGBoost is used as the strongest ensemble model.\n"
    )

    sections.append(
        "## 8. Model Comparison\n\n"
        "Validation-set model comparison:\n\n"
        f"{df_to_markdown(model_comparison_sorted)}\n\n"
        "The comparison focuses on both ranking performance and classification quality. "
        "PR-AUC is especially important when the positive class is less frequent.\n"
    )

    sections.append(
        "## 9. Threshold Optimisation\n\n"
        "The default classification threshold of 0.5 is not always suitable for credit risk. "
        "A lower threshold catches more risky borrowers but may reject more good borrowers. "
        "A higher threshold reduces false positives but may miss risky borrowers.\n\n"
        f"Selected threshold: `{selected_threshold}`\n\n"
        "Threshold optimisation results:\n\n"
        f"{df_to_markdown(threshold_results, max_rows=15)}\n\n"
        "The selected threshold balances recall for high-risk applicants with F1-score and false positive impact.\n"
    )

    sections.append(
        "## 10. Probability Calibration\n\n"
        "Credit-risk models should provide meaningful probability estimates, not only class labels. "
        "A model that predicts a 70% default probability should ideally correspond to approximately 70 defaults "
        "out of 100 similar applicants.\n\n"
        "Probability calibration was applied using sigmoid calibration.\n\n"
        "Calibration results:\n\n"
        f"{df_to_markdown(calibration_results)}\n\n"
        "Lower Brier score indicates better probability calibration.\n"
    )

    sections.append(
        "## 11. Final Test Results\n\n"
        "Final test-set performance:\n\n"
        f"{df_to_markdown(final_test_results)}\n\n"
        "These results represent the final evaluation of the calibrated model using the selected threshold.\n"
    )

    sections.append(
        "## 12. SHAP Explainability\n\n"
        "SHAP was used to explain the final model through global feature importance and local applicant-level explanations.\n\n"
        "Top global SHAP features:\n\n"
        f"{df_to_markdown(shap_top)}\n\n"
        f"{image_if_exists('shap_summary_bar.png', 'SHAP global feature importance bar plot')}\n\n"
        f"{image_if_exists('shap_summary_beeswarm.png', 'SHAP global beeswarm plot')}\n\n"
        f"{image_if_exists('shap_local_waterfall.png', 'SHAP local waterfall explanation')}\n\n"
        "The SHAP analysis helps identify which borrower and loan features increase or reduce predicted default risk.\n"
    )

    sections.append(
        "## 13. Fairness and Group Analysis\n\n"
        "Because protected characteristics such as race are not available, this project performs a limited proxy/group analysis "
        "rather than a complete fairness audit.\n\n"
        "Groups analysed include home ownership, loan intent, previous default flag, age bands and income bands.\n\n"
        "Fairness summary:\n\n"
        f"{df_to_markdown(fairness_summary)}\n\n"
        "This analysis helps identify whether model errors are concentrated in specific borrower segments.\n"
    )

    sections.append(
        "## 14. Error Analysis\n\n"
        "The project saves false positive and false negative cases for inspection.\n\n"
        f"False positives: `{fp_count}`\n\n"
        f"False negatives: `{fn_count}`\n\n"
        "Saved files:\n\n"
        "- `reports/tables/false_positives.csv`\n"
        "- `reports/tables/false_negatives.csv`\n\n"
        "False positives represent applicants predicted as high risk even though they did not default. "
        "False negatives represent applicants predicted as low risk even though they defaulted.\n"
    )

    sections.append(
        "## 15. Streamlit Dashboard\n\n"
        "A Streamlit dashboard was built to allow user-level prediction.\n\n"
        "The dashboard provides:\n\n"
        "- Applicant input form\n"
        "- Calibrated default probability\n"
        "- Low-risk / high-risk classification\n"
        "- Selected decision threshold\n"
        "- Top SHAP explanation factors\n"
        "- Responsible AI warning\n\n"
        "Run the dashboard using:\n\n"
        "`streamlit run app/streamlit_app.py`\n"
    )

    sections.append(
        "## 16. Limitations\n\n"
        "This project has several important limitations:\n\n"
        "1. The dataset is public and may not represent real lending populations.\n"
        "2. Protected attributes are unavailable, so a full fairness audit is not possible.\n"
        "3. Some available features may proxy for socioeconomic status.\n"
        "4. `loan_grade` may introduce leakage and is excluded from the final model.\n"
        "5. Historical bias may exist in the data.\n"
        "6. The model should not be used for real lending decisions.\n"
        "7. The system is an educational decision-support prototype, not a production credit-scoring system.\n"
    )

    sections.append(
        "## 17. Future Improvements\n\n"
        "Future work could include:\n\n"
        "- Testing additional models such as LightGBM or CatBoost.\n"
        "- Adding stronger hyperparameter tuning.\n"
        "- Building a FastAPI prediction service.\n"
        "- Adding Docker-based deployment.\n"
        "- Adding GitHub Actions for automated testing.\n"
        "- Running more detailed fairness analysis if protected attributes become available.\n"
        "- Adding reject inference and expected-loss modelling.\n"
        "- Comparing models using cost-sensitive evaluation.\n"
        "- Adding monitoring for model drift and calibration drift.\n"
    )

    sections.append(
        "## 18. Conclusion\n\n"
        "This project demonstrates a responsible machine learning workflow for credit risk scoring. "
        "It combines predictive modelling, leakage analysis, class imbalance handling, threshold optimisation, "
        "probability calibration, explainability and fairness-aware evaluation.\n\n"
        "The final system is positioned as an educational decision-support prototype rather than a real lending system. "
        "The project shows how machine learning can be used in financial-risk modelling while also documenting limitations, "
        "interpretability and responsible AI considerations.\n"
    )

    report = "\n\n---\n\n".join(sections)

    REPORT_PATH.write_text(report, encoding="utf-8")

    print(f"Final report generated successfully: {REPORT_PATH}")


if __name__ == "__main__":
    main()