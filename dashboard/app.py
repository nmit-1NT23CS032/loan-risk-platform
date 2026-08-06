import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import shap


# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="AI Loan Approval Predictor",
    page_icon="🏦",
    layout="wide"
)

# ==========================================
# LOAD MODEL
# ==========================================

MODEL_PATH = r"C:\Users\arifa\loan-risk-platform\notebooks\loan_model.pkl"

model = joblib.load(MODEL_PATH)

classifier = model.named_steps["classifier"]
preprocessor = model.named_steps["preprocessor"]

feature_names = preprocessor.get_feature_names_out()

feature_importance = pd.DataFrame(
    {
        "Feature": feature_names,
        "Importance": classifier.feature_importances_
    }
).sort_values(
    by="Importance",
    ascending=False
)

explainer = shap.TreeExplainer(classifier)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.main{
    background-color:#f5f7fa;
}

h1{
    color:#0b5394;
}

.stButton>button{
    width:100%;
    height:55px;
    border-radius:12px;
    font-size:18px;
}

.metric-card{
    padding:15px;
    border-radius:10px;
    background:white;
    box-shadow:0px 2px 8px rgba(0,0,0,0.15);
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# TITLE
# ==========================================

st.title("🏦 AI Powered Loan Approval Prediction System")

st.write(
"""
This dashboard predicts whether a customer is likely
to receive a loan using a trained Random Forest model.

The application provides:

- Loan Approval Prediction
- Approval Probability
- Risk Category
- Recommendations
- Feature Importance
- SHAP Explainability
"""
)

st.divider()

# ==========================================
# INPUT FORM
# ==========================================

st.header("📋 Applicant Details")

left, right = st.columns(2)

with left:

    gender = st.selectbox(
        "Gender",
        ["Male","Female"]
    )

    married = st.selectbox(
        "Married",
        ["No","Yes"]
    )

    dependents = st.selectbox(
        "Dependents",
        ["0","1","2","3+"]
    )

    education = st.selectbox(
        "Education",
        ["Graduate","Not Graduate"]
    )

    self_employed = st.selectbox(
        "Self Employed",
        ["No","Yes"]
    )

with right:

    income = st.number_input(
        "Applicant Income",
        value=5000.0,
        min_value=0.0
    )

    co_income = st.number_input(
        "Coapplicant Income",
        value=0.0,
        min_value=0.0
    )

    loan_amount = st.number_input(
        "Loan Amount",
        value=150.0,
        min_value=0.0
    )

    loan_term = st.number_input(
        "Loan Term (Months)",
        value=360.0,
        min_value=0.0
    )

    credit_history = st.selectbox(
        "Credit History",
        [0,1]
    )

    property_area = st.selectbox(
        "Property Area",
        ["Rural","Semiurban","Urban"]
    )

st.divider()
# ==========================================
# PREDICTION
# ==========================================

if st.button("🔍 Predict Loan Approval", use_container_width=True):

    # -----------------------------
    # Feature Engineering
    # -----------------------------

    total_income = income + co_income

    loan_income_ratio = (
        loan_amount / total_income
        if total_income > 0 else 0
    )

    # -----------------------------
    # Create Input DataFrame
    # -----------------------------

    input_df = pd.DataFrame([{
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": income,
        "CoapplicantIncome": co_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term,
        "Credit_History": credit_history,
        "Property_Area": property_area,
        "TotalIncome": total_income,
        "LoanIncomeRatio": loan_income_ratio
    }])

    # -----------------------------
    # Model Prediction
    # -----------------------------

    prediction = model.predict(input_df)[0]

    probabilities = model.predict_proba(input_df)[0]

    approval_index = list(model.classes_).index("Y")

    approval_probability = probabilities[approval_index]

    # -----------------------------
    # SHAP PREPARATION
    # -----------------------------

    input_transformed = preprocessor.transform(input_df)

    shap_values = explainer(input_transformed)

    # -----------------------------
    # Results Header
    # -----------------------------

    st.divider()

    st.header("📊 Loan Assessment Result")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Approval Probability",
            f"{approval_probability*100:.2f}%"
        )

    with col2:
        st.metric(
            "Total Income",
            f"₹ {total_income:,.0f}"
        )

    with col3:
        st.metric(
            "Loan Amount",
            f"₹ {loan_amount:,.0f}"
        )

    st.write("### Approval Probability")

    st.progress(float(approval_probability))

    # -----------------------------
    # Risk Category
    # -----------------------------

    if approval_probability >= 0.80:
        risk = "🟢 LOW RISK"

    elif approval_probability >= 0.50:
        risk = "🟡 MEDIUM RISK"

    else:
        risk = "🔴 HIGH RISK"

    st.subheader(risk)

    # -----------------------------
    # Final Decision
    # -----------------------------

    if prediction == "Y":
        st.success("✅ Loan Likely Approved")
    else:
        st.error("❌ Loan Likely Rejected")

    # ==========================================
    # APPLICANT SUMMARY
    # ==========================================

    st.divider()

    st.header("👤 Applicant Summary")

    col_left, col_right = st.columns(2)

    with col_left:

        st.info(f"""
**Gender:** {gender}

**Married:** {married}

**Education:** {education}

**Dependents:** {dependents}

**Self Employed:** {self_employed}
""")

    with col_right:

        st.info(f"""
**Applicant Income:** ₹ {income:,.0f}

**Coapplicant Income:** ₹ {co_income:,.0f}

**Total Income:** ₹ {total_income:,.0f}

**Loan Amount:** ₹ {loan_amount:,.0f}

**Loan Term:** {loan_term:.0f} Months
""")
    # ==========================================
    # RECOMMENDATIONS
    # ==========================================

    st.divider()

    st.header("💡 Recommendations")

    recommendations = []

    if credit_history == 0:
        recommendations.append(
            "Improve your credit history before applying."
        )

    if loan_income_ratio > 0.03:
        recommendations.append(
            "Consider requesting a lower loan amount."
        )

    if total_income < 3000:
        recommendations.append(
            "Increasing household income may improve approval chances."
        )

    if dependents == "3+":
        recommendations.append(
            "Higher number of dependents may affect repayment capacity."
        )

    if not recommendations:
        recommendations.append(
            "Excellent applicant profile. Eligible for standard loan processing."
        )

    for rec in recommendations:
        st.success(rec)

    # ==========================================
    # FEATURE IMPORTANCE
    # ==========================================

    st.divider()

    st.header("📈 Top 10 Important Features")

    top10 = feature_importance.head(10)

    fig, ax = plt.subplots(figsize=(9,5))

    ax.barh(
        top10["Feature"],
        top10["Importance"],
        color="steelblue"
    )

    ax.invert_yaxis()

    ax.set_xlabel("Importance")

    ax.set_title("Random Forest Feature Importance")

    st.pyplot(fig)
    # ==========================================
    # SHAP EXPLANATION
    # ==========================================

    st.divider()

    st.header("🧠 AI Decision Explanation")

    st.write(
        "This chart explains which features increased or decreased the loan approval prediction."
    )

    try:

        # Create SHAP explanation for the first (and only) prediction
        explanation = shap.Explanation(
            values=shap_values.values[0, :, 1],
            base_values=shap_values.base_values[0, 1],
            data=input_transformed[0],
            feature_names=feature_names
        )

        fig2 = plt.figure(figsize=(12, 6))

        shap.plots.waterfall(
            explanation,
            show=False
        )

        st.pyplot(fig2)

    except Exception as e:

        st.warning("SHAP explanation could not be generated.")

        st.code(str(e))