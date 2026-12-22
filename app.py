
import streamlit as st
import pandas as pd
import joblib

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="CreditGuard | Default Risk",
    page_icon="💳",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "credit_card_default_model.pkl"

saved_artifact = joblib.load(MODEL_PATH)

model = saved_artifact["model"]
threshold = saved_artifact["threshold"]

# ---------------- CUSTOM CSS ----------------



st.markdown("""
<style>

/* MAIN BACKGROUND */
.stApp {
    background: linear-gradient(135deg, #0b1220, #152944);
    color: #f1f5f9;
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #172b46, #0d1b30);
    border-right: 1px solid #294866;
}

/* SIDEBAR TEXT */
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {
    color: #e2e8f0 !important;
}

/* SIDEBAR HEADINGS */
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #38d9c0 !important;
}

/* NAVIGATION OPTIONS */
[data-testid="stSidebar"] [role="radiogroup"] label {
    background: #263d5b;
    border: 1px solid #3b5879;
    border-radius: 10px;
    padding: 10px;
    margin-bottom: 8px;
    color: #ffffff !important;
}

/* SELECTED NAVIGATION */
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: #087f8c;
    border: 1px solid #35d0ba;
    color: #ffffff !important;
}

/* MAIN TITLE */
.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #ffffff;
}

/* SUBTITLE */
.subtitle {
    color: #b8c9df;
    font-size: 16px;
}

/* SECTION HEADINGS */
.section-title {
    color: #38d9c0 !important;
    font-size: 22px;
    font-weight: 700;
    margin-top: 15px;
    padding: 10px 0;
    border-bottom: 1px solid #365675;
}

/* ALL INPUT LABELS */
.stApp label {
    color: #e2e8f0 !important;
    font-weight: 600 !important;
}

/* NUMBER INPUT BOX */
.stNumberInput input {
    background-color: #263b56 !important;
    color: #ffffff !important;
    border: 1px solid #4b7095 !important;
    border-radius: 8px;
}

/* NUMBER INPUT BUTTONS */
.stNumberInput button {
    background-color: #34516f !important;
    color: #ffffff !important;
}

/* SELECTBOX MAIN CONTAINER */
.stSelectbox div[data-baseweb="select"] {
    background-color: #263b56 !important;
    border: 1px solid #4b7095 !important;
    border-radius: 8px;
}

/* SELECTBOX INNER CONTAINER */
.stSelectbox div[data-baseweb="select"] > div {
    background-color: #263b56 !important;
}

/* SELECTED DROPDOWN VALUE */
.stSelectbox div[data-baseweb="select"] span,
.stSelectbox div[data-baseweb="select"] input {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

/* DROPDOWN ARROW */
.stSelectbox div[data-baseweb="select"] svg {
    fill: #ffffff !important;
    color: #ffffff !important;
}

/* DROPDOWN MENU */
div[data-baseweb="popover"],
div[data-baseweb="menu"] {
    background-color: #263b56 !important;
}

/* DROPDOWN OPTIONS */
div[data-baseweb="menu"] li {
    background-color: #263b56 !important;
    color: #ffffff !important;
}

/* DROPDOWN OPTION TEXT */
div[data-baseweb="menu"] li span {
    color: #ffffff !important;
}

/* DROPDOWN HOVER */
div[data-baseweb="menu"] li:hover {
    background-color: #087f8c !important;
}

/* METRIC CARDS */
div[data-testid="stMetric"] {
    background: linear-gradient(135deg, #172d49, #203c5b);
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #3b5879;
}

/* METRIC LABEL */
div[data-testid="stMetricLabel"] {
    color: #c1d2e5 !important;
}

/* METRIC VALUE */
div[data-testid="stMetricValue"] {
    color: #38d9c0 !important;
}

/* BUTTON */
.stButton button,
.stFormSubmitButton button {
    background: linear-gradient(90deg, #087f8c, #14b8a6);
    color: #ffffff !important;
    border: none;
    border-radius: 10px;
    padding: 12px;
    font-weight: bold;
}

/* BUTTON HOVER */
.stButton button:hover,
.stFormSubmitButton button:hover {
    background: linear-gradient(90deg, #0f766e, #0d9488);
    color: #ffffff !important;
    border: 1px solid #5eead4;
}

/* FORM CONTAINER */
div[data-testid="stForm"] {
    background: #142943;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #365675;
}

/* DIVIDERS */
hr {
    border-color: #365675 !important;
}

/* CAPTIONS */
.stCaption {
    color: #b8c9df !important;
}

/* PROGRESS BAR */
.stProgress > div > div > div {
    background-color: #35d0ba;
}

</style>
""", unsafe_allow_html=True)


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("## 💳 CreditGuard")

    st.caption("AI-Powered Credit Risk Analysis")

    st.divider()

    page = st.radio(
        "Navigation",
        ["🏠 Dashboard", "🔍 Default Prediction", "ℹ️ About Project"]
    )

    st.divider()

    st.markdown("### Model Information")

    st.write("**Algorithm:** XGBoost")
    st.write("**Threshold:**", threshold)
    st.write("**ROC-AUC:** 0.7761")
    st.write("**Default F1:** 0.54")

    st.divider()

    st.caption("Credit Card Default Risk Prediction")

# ---------------- DASHBOARD ----------------

if page == "🏠 Dashboard":

    st.markdown(
        '<div class="main-title">Credit Risk Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Predict customer repayment risk using Machine Learning.</div>',
        unsafe_allow_html=True
    )

    st.write("")

    c1, c2, c3 = st.columns(3)

    c1.metric("Model Accuracy", "77%")
    c2.metric("Default Recall", "61%")
    c3.metric("ROC-AUC Score", "0.7761")

    st.divider()

    st.markdown("### Welcome to CreditGuard")

    st.markdown("""
    This application uses a trained XGBoost model to estimate
    the probability of credit card default.

    **What can you do here?**

    - Enter customer financial information.
    - Analyse repayment history.
    - Predict the probability of default.
    - View the model's prediction.
    """)

    st.info("Go to Default Prediction from the sidebar to analyse a customer.")

# ---------------- PREDICTION PAGE ----------------

elif page == "🔍 Default Prediction":

    st.markdown(
        '<div class="main-title">Customer Risk Analysis</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Enter customer information to generate a prediction.</div>',
        unsafe_allow_html=True
    )

    st.write("")

    with st.form("customer_form"):

        # CUSTOMER PROFILE

        st.markdown(
            '<div class="section-title">👤 Customer Profile</div>',
            unsafe_allow_html=True
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            limit_bal = st.number_input(
                "Credit Limit",
                min_value=10000,
                max_value=1000000,
                value=50000,
                step=10000
            )

        with col2:
            sex = st.selectbox("Gender", ["F", "M"])

        with col3:
            age = st.number_input(
                "Age",
                min_value=21,
                max_value=79,
                value=30
            )

        col1, col2 = st.columns(2)

        with col1:
            education = st.selectbox(
                "Education",
                [
                    "Graduate school",
                    "University",
                    "High School",
                    "Unknown",
                    "Others"
                ]
            )

        with col2:
            marriage = st.selectbox(
                "Marital Status",
                ["Single", "Married", "Other"]
            )

        st.divider()

        # REPAYMENT STATUS

        st.markdown(
            '<div class="section-title">📊 Repayment History</div>',
            unsafe_allow_html=True
        )

        st.caption("Enter the repayment status for each month.")

        pay_values = {}

        cols = st.columns(3)

        for i, col in enumerate(cols):
            with col:
                for month in [0, 2, 3, 4, 5, 6][i::3]:
                    pay_values[f"PAY_{month}"] = st.number_input(
                        f"PAY_{month}",
                        min_value=-2,
                        max_value=8,
                        value=0,
                        step=1
                    )

        st.divider()

        # BILL AMOUNTS

        st.markdown(
            '<div class="section-title">💰 Monthly Bill Amounts</div>',
            unsafe_allow_html=True
        )

        bill_values = {}

        cols = st.columns(3)

        for i in range(1, 7):
            with cols[(i - 1) % 3]:
                bill_values[f"BILL_AMT{i}"] = st.number_input(
                    f"Bill Amount {i}",
                    value=0,
                    step=1000
                )

        st.divider()

        # PAYMENT AMOUNTS

        st.markdown(
            '<div class="section-title">💵 Previous Payment Amounts</div>',
            unsafe_allow_html=True
        )

        payment_values = {}

        cols = st.columns(3)

        for i in range(1, 7):
            with cols[(i - 1) % 3]:
                payment_values[f"PAY_AMT{i}"] = st.number_input(
                    f"Payment Amount {i}",
                    min_value=0,
                    value=0,
                    step=1000
                )

        st.divider()

        submitted = st.form_submit_button(
            "🚀 Analyse Customer Risk",
            use_container_width=True
        )

    # ---------------- PREDICTION RESULT ----------------

    if submitted:

        input_data = {
            "LIMIT_BAL": limit_bal,
            "SEX": sex,
            "EDUCATION": education,
            "MARRIAGE": marriage,
            "AGE": age,
            **pay_values,
            **bill_values,
            **payment_values
        }

        input_df = pd.DataFrame([input_data])

        probability = model.predict_proba(input_df)[0, 1]

        prediction = int(probability >= threshold)

        st.divider()

        st.markdown("## 📈 Prediction Result")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Default Probability",
                f"{probability * 100:.2f}%"
            )

        with col2:
            st.metric(
                "Decision Threshold",
                f"{threshold * 100:.0f}%"
            )

        st.markdown("### Probability Indicator")

        st.progress(float(probability))

        st.caption(
            f"Estimated default probability: {probability * 100:.2f}%"
        )

        if prediction == 1:

            st.error(
                "⚠️ Predicted Default"
            )

            st.write(
                "The model predicts that this customer may default."
            )

        else:

            st.success(
                "✅ Predicted Not Default"
            )

            st.write(
                "The model predicts that this customer may not default."
            )

        st.info(
            "This is a machine learning estimate, not a guarantee "
            "of the customer's future repayment behaviour."
        )

# ---------------- ABOUT PAGE ----------------

elif page == "ℹ️ About Project":

    st.markdown(
        '<div class="main-title">About This Project</div>',
        unsafe_allow_html=True
    )

    st.write("""
    ### Credit Card Default Risk Prediction

    **Business Problem**

    Financial institutions want to identify customers who may fail
    to repay their credit card bills on time.

    **Machine Learning Approach**

    - Problem Type: Binary Classification
    - Algorithm: XGBoost Classifier
    - Imbalance Handling: Class Weight
    - Hyperparameter Tuning: GridSearchCV
    - Evaluation: Precision, Recall, F1-score and ROC-AUC

    **Dataset**

    - 30,000 customer records
    - 23 input features
    - Target: Default (Y/N)

    **Model Performance**

    - Accuracy: 77%
    - Default Precision: 48%
    - Default Recall: 61%
    - Default F1-score: 54%
    - ROC-AUC: 0.7761
    """)

    st.caption("Developed as a Machine Learning portfolio project.")
