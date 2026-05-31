import streamlit as st
import joblib
import pandas as pd

# Load trained model
model = joblib.load(
    r"C:\Users\arifa\loan-risk-platform\notebooks\loan_model.pkl"
)

st.set_page_config(page_title="Loan Approval Predictor")

st.title("🏦 AI-Powered Loan Approval Predictor")

st.write("Enter applicant details below")

gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

married = st.selectbox(
    "Married",
    ["No", "Yes"]
)

dependents = st.selectbox(
    "Dependents",
    ["0", "1", "2", "3+"]
)

education = st.selectbox(
    "Education",
    ["Graduate", "Not Graduate"]
)

self_employed = st.selectbox(
    "Self Employed",
    ["No", "Yes"]
)

income = st.number_input(
    "Applicant Income",
    min_value=0
)

co_income = st.number_input(
    "Coapplicant Income",
    min_value=0
)

loan_amount = st.number_input(
    "Loan Amount",
    min_value=0
)

loan_term = st.number_input(
    "Loan Amount Term",
    min_value=0,
    value=360
)

credit_history = st.selectbox(
    "Credit History",
    [0, 1]
)

property_area = st.selectbox(
    "Property Area",
    ["Rural", "Semiurban", "Urban"]
)

if st.button("Predict Loan Status"):

    total_income = income + co_income

    loan_income_ratio = (
        loan_amount / total_income
        if total_income > 0 else 0
    )

    gender_encoded = 1 if gender == "Male" else 0
    married_encoded = 1 if married == "Yes" else 0

    dep_map = {
        "0": 0,
        "1": 1,
        "2": 2,
        "3+": 3
    }

    dependents_encoded = dep_map[dependents]

    education_encoded = (
        0 if education == "Graduate" else 1
    )

    self_employed_encoded = (
        1 if self_employed == "Yes" else 0
    )

    area_map = {
        "Rural": 0,
        "Semiurban": 1,
        "Urban": 2
    }

    property_area_encoded = area_map[property_area]

    input_df = pd.DataFrame([[
        gender_encoded,
        married_encoded,
        dependents_encoded,
        education_encoded,
        self_employed_encoded,
        income,
        co_income,
        loan_amount,
        loan_term,
        credit_history,
        property_area_encoded,
        total_income,
        loan_income_ratio
    ]], columns=[
        "Gender",
        "Married",
        "Dependents",
        "Education",
        "Self_Employed",
        "ApplicantIncome",
        "CoapplicantIncome",
        "LoanAmount",
        "Loan_Amount_Term",
        "Credit_History",
        "Property_Area",
        "TotalIncome",
        "LoanIncomeRatio"
    ])

    prediction = model.predict(input_df)

    probability = model.predict_proba(input_df)[0][1]

    st.write(
        f"### Approval Probability: {probability*100:.2f}%"
    )

    if probability >= 0.80:
        risk = "🟢 Low Risk"
    elif probability >= 0.50:
        risk = "🟡 Medium Risk"
    else:
        risk = "🔴 High Risk"

    st.subheader(
        f"Risk Category: {risk}"
    )

    recommendations = []

    if credit_history == 0:
        recommendations.append(
            "Improve credit history before applying."
        )

    if loan_income_ratio > 0.03:
        recommendations.append(
            "Consider reducing the requested loan amount."
        )

    if len(recommendations) == 0:
        recommendations.append(
            "Eligible for standard loan processing."
        )

    st.subheader("📌 Recommendations")

    for item in recommendations:
        st.write("•", item)

    if prediction[0] == 1:
        st.success("✅ Loan Likely Approved")
    else:
        st.error("❌ Loan Likely Rejected")