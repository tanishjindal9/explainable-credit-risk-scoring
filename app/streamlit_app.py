import json
import os
import sys

import joblib
import pandas as pd
import shap
import streamlit as st

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import CALIBRATED_MODEL_PATH, MODEL_WITHOUT_GRADE_PATH, THRESHOLD_PATH


def load_threshold():
    with open(THRESHOLD_PATH, "r") as f:
        threshold_data = json.load(f)

    return threshold_data["selected_threshold"]


def make_local_shap_table(base_model, input_data: pd.DataFrame) -> pd.DataFrame:
    """
    Generate local SHAP table for one applicant using uncalibrated XGBoost model.
    """
    preprocessor = base_model.named_steps["preprocessor"]
    classifier = base_model.named_steps["classifier"]

    transformed_input = preprocessor.transform(input_data)

    if hasattr(transformed_input, "toarray"):
        transformed_input = transformed_input.toarray()

    feature_names = preprocessor.get_feature_names_out()

    transformed_df = pd.DataFrame(
        transformed_input,
        columns=feature_names
    )

    explainer = shap.TreeExplainer(classifier)
    shap_values = explainer.shap_values(transformed_df)

    if isinstance(shap_values, list):
        shap_values_to_use = shap_values[1][0]
    else:
        shap_values_to_use = shap_values[0]

    shap_df = pd.DataFrame({
        "Feature": feature_names,
        "SHAP_Value": shap_values_to_use
    })

    shap_df["Abs_SHAP"] = shap_df["SHAP_Value"].abs()

    return shap_df.sort_values("Abs_SHAP", ascending=False).head(10)


st.set_page_config(
    page_title="Credit Risk Scoring System",
    layout="centered"
)

st.title("Explainable Credit Risk Scoring System")
st.write(
    "This app predicts loan default risk using a calibrated machine learning model "
    "and explains the main factors influencing the prediction."
)

calibrated_model = joblib.load(CALIBRATED_MODEL_PATH)
base_model = joblib.load(MODEL_WITHOUT_GRADE_PATH)
threshold = load_threshold()

st.sidebar.header("Model Settings")
st.sidebar.write(f"Selected threshold: `{threshold:.2f}`")
st.sidebar.write("Final model: Calibrated XGBoost without loan_grade")

st.header("Applicant Information")

person_age = st.slider("Applicant Age", 18, 100, 30)

person_income = st.number_input(
    "Annual Income",
    min_value=1,
    value=45000,
    step=1000
)

person_home_ownership = st.selectbox(
    "Home Ownership",
    ["RENT", "OWN", "MORTGAGE", "OTHER"]
)

person_emp_length = st.number_input(
    "Employment Length in Years",
    min_value=0.0,
    max_value=60.0,
    value=3.0,
    step=0.5
)

loan_intent = st.selectbox(
    "Loan Intent",
    [
        "PERSONAL",
        "EDUCATION",
        "MEDICAL",
        "VENTURE",
        "HOMEIMPROVEMENT",
        "DEBTCONSOLIDATION"
    ]
)

loan_amnt = st.number_input(
    "Loan Amount",
    min_value=1,
    value=8000,
    step=500
)

loan_int_rate = st.number_input(
    "Loan Interest Rate",
    min_value=0.0,
    max_value=50.0,
    value=11.5,
    step=0.1
)

loan_percent_income = st.number_input(
    "Loan Percent Income",
    min_value=0.0,
    max_value=1.0,
    value=0.18,
    step=0.01
)

cb_person_default_on_file = st.selectbox(
    "Previous Default on File",
    ["N", "Y"]
)

cb_person_cred_hist_length = st.slider(
    "Credit History Length",
    1,
    50,
    4
)

input_df = pd.DataFrame([{
    "person_age": person_age,
    "person_income": person_income,
    "person_home_ownership": person_home_ownership,
    "person_emp_length": person_emp_length,
    "loan_intent": loan_intent,
    "loan_amnt": loan_amnt,
    "loan_int_rate": loan_int_rate,
    "loan_percent_income": loan_percent_income,
    "cb_person_default_on_file": cb_person_default_on_file,
    "cb_person_cred_hist_length": cb_person_cred_hist_length
}])

if st.button("Predict Credit Risk"):
    probability = calibrated_model.predict_proba(input_df)[0][1]
    prediction = int(probability >= threshold)

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error(f"High Risk — Calibrated Default Probability: {probability:.2%}")
    else:
        st.success(f"Low Risk — Calibrated Default Probability: {probability:.2%}")

    st.write(f"Decision threshold used: `{threshold:.2f}`")

    st.subheader("Top Factors Influencing Prediction")
    shap_table = make_local_shap_table(base_model, input_df)
    st.dataframe(shap_table[["Feature", "SHAP_Value"]])

    st.subheader("Applicant Input")
    st.dataframe(input_df)

st.warning(
    "This is an educational decision-support prototype. "
    "It must not be used for real lending, loan approval, automated rejection, "
    "or financial decision-making."
)