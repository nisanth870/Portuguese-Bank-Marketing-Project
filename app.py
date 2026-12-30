
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Bank Marketing Prediction",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. PROFESSIONAL LIGHT THEME
# =====================================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F1F5F9 !important;
    color: #172033 !important;
}

/* Main content area */
[data-testid="stMain"] {
    background-color: #F1F5F9 !important;
}

/* Main headings */
h1, h2, h3, h4, h5, h6 {
    color: #14213D !important;
    font-weight: 700 !important;
}

/* Normal text */
.stMarkdown p,
.stMarkdown li,
.stMarkdown label,
.stCaption,
[data-testid="stMarkdownContainer"] {
    color: #334155 !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #14213D !important;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

/* Sidebar radio options */
[data-testid="stSidebar"] [role="radiogroup"] label {
    background-color: transparent !important;
    color: #FFFFFF !important;
}

/* Input labels */
[data-testid="stWidgetLabel"] p {
    color: #172033 !important;
    font-weight: 600 !important;
}

/* Text and number input */
.stTextInput input,
.stNumberInput input,
.stDateInput input {
    background-color: #FFFFFF !important;
    color: #172033 !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 8px !important;
}

/* Selectbox */
[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    border-color: #CBD5E1 !important;
}

[data-baseweb="select"] * {
    color: #172033 !important;
}

/* Dropdown menu */
[data-baseweb="popover"],
[data-baseweb="menu"] {
    background-color: #FFFFFF !important;
}

[data-baseweb="menu"] * {
    color: #172033 !important;
}

/* Radio buttons */
.stRadio label,
.stCheckbox label {
    color: #172033 !important;
}

/* Cards */
.info-card {
    background-color: #FFFFFF;
    padding: 23px;
    border-radius: 14px;
    border: 1px solid #DCE4EF;
    box-shadow: 0 3px 12px rgba(15, 23, 42, 0.06);
    min-height: 130px;
}

/* Result card */
.result-card {
    background-color: #FFFFFF;
    padding: 30px;
    border-radius: 16px;
    border: 1px solid #DCE4EF;
    text-align: center;
    box-shadow: 0 4px 15px rgba(15, 23, 42, 0.06);
}

/* Result text */
.success-text {
    color: #15803D !important;
    font-size: 27px;
    font-weight: 800;
}

.warning-text {
    color: #DC2626 !important;
    font-size: 27px;
    font-weight: 800;
}

/* Buttons */
.stButton > button,
.stFormSubmitButton > button {
    background-color: #2563EB !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 9px !important;
    font-weight: 700 !important;
    min-height: 45px;
}

.stButton > button p,
.stFormSubmitButton > button p {
    color: #FFFFFF !important;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #1D4ED8 !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: #FFFFFF !important;
    border: 1px solid #DCE4EF !important;
    border-radius: 12px !important;
    padding: 18px !important;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricValue"] {
    color: #14213D !important;
}

/* Expander */
[data-testid="stExpander"] {
    background-color: #FFFFFF !important;
    border: 1px solid #DCE4EF !important;
    border-radius: 10px !important;
}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {
    color: #14213D !important;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    background-color: #FFFFFF !important;
}

/* Footer */
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. LOAD TRAINED MODEL
# =====================================================

MODEL_PATH = "portuguese_bank_marketing_pipeline.pkl"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


if not os.path.exists(MODEL_PATH):
    st.error(
        "Model file not found! "
        "Please run Cell 96 in your Jupyter Notebook "
        "and copy the saved model into this project folder."
    )
    st.stop()

try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()


# =====================================================
# 4. SIDEBAR NAVIGATION
# =====================================================

with st.sidebar:

    st.markdown("# 🏦 BANK AI")

    st.markdown("---")

    st.markdown("### Navigation")

    page = st.radio(
        "Select Page",
        [
            "Dashboard",
            "Customer Prediction",
            "About Project"
        ]
    )

    st.markdown("---")

    st.markdown("### Project Information")

    st.write("Project: Bank Marketing")
    st.write("Domain: Banking")
    st.write("ML Type: Classification")
    st.write("Best Model: Gradient Boosting")

    st.markdown("---")

    st.caption("Developed using Python and Streamlit")


# =====================================================
# 5. DASHBOARD PAGE
# =====================================================

if page == "Dashboard":

    st.markdown(
        "<h1>🏦 Bank Marketing Dashboard</h1>",
        unsafe_allow_html=True
    )

    st.markdown(
        "AI-powered customer term deposit subscription prediction system."
    )

    st.write("")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="info-card">
            <h4>📊 Dataset Records</h4>
            <h1>4,521</h1>
            <p>Customer records</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <h4>🧠 ML Algorithms</h4>
            <h1>5</h1>
            <p>Classification algorithms</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="info-card">
            <h4>🎯 Prediction Type</h4>
            <h1>Yes / No</h1>
            <p>Term deposit subscription</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    st.markdown("## Project Overview")

    st.info(
        "This machine learning application predicts whether "
        "a bank customer is likely to subscribe to a term deposit "
        "based on personal, financial and campaign information."
    )

    st.markdown("## Algorithms Used")

    algorithms = [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting",
        "Extra Trees"
    ]

    for algorithm in algorithms:
        st.write("✅", algorithm)

    st.markdown("## Selected Model")

    st.success(
        "Gradient Boosting was selected as the top-ranked "
        "model in the notebook's model comparison."
    )


# =====================================================
# 6. CUSTOMER PREDICTION PAGE
# =====================================================

elif page == "Customer Prediction":

    st.markdown(
        "<h1>🔮 Customer Subscription Prediction</h1>",
        unsafe_allow_html=True
    )

    st.markdown(
        "Enter customer details below to predict term deposit subscription."
    )

    st.write("")

    with st.form("customer_prediction_form"):

        # ---------------------------------------------
        # PERSONAL DETAILS
        # ---------------------------------------------

        st.markdown("## 👤 Personal Information")

        c1, c2, c3 = st.columns(3)

        with c1:
            age = st.number_input(
                "Customer Age",
                min_value=18,
                max_value=100,
                value=35
            )

        with c2:
            job = st.selectbox(
                "Job",
                [
                    "admin.",
                    "blue-collar",
                    "entrepreneur",
                    "housemaid",
                    "management",
                    "retired",
                    "self-employed",
                    "services",
                    "student",
                    "technician",
                    "unemployed",
                    "unknown"
                ]
            )

        with c3:
            marital = st.selectbox(
                "Marital Status",
                ["married", "single", "divorced"]
            )

        c1, c2 = st.columns(2)

        with c1:
            education = st.selectbox(
                "Education",
                ["primary", "secondary", "tertiary", "unknown"]
            )

        with c2:
            default = st.selectbox(
                "Credit in Default?",
                ["no", "yes"]
            )

        st.markdown("---")

        # ---------------------------------------------
        # FINANCIAL DETAILS
        # ---------------------------------------------

        st.markdown("## 💰 Financial Information")

        c1, c2, c3 = st.columns(3)

        with c1:
            balance = st.number_input(
                "Account Balance",
                min_value=-10000,
                max_value=100000,
                value=1500
            )

        with c2:
            housing = st.selectbox(
                "Housing Loan",
                ["yes", "no"]
            )

        with c3:
            loan = st.selectbox(
                "Personal Loan",
                ["yes", "no"]
            )

        st.markdown("---")

        # ---------------------------------------------
        # CAMPAIGN DETAILS
        # ---------------------------------------------

        st.markdown("## 📞 Campaign Information")

        c1, c2, c3 = st.columns(3)

        with c1:
            contact = st.selectbox(
                "Contact Type",
                ["cellular", "telephone", "unknown"]
            )

        with c2:
            day = st.number_input(
                "Last Contact Day",
                min_value=1,
                max_value=31,
                value=15
            )

        with c3:
            month = st.selectbox(
                "Last Contact Month",
                [
                    "jan", "feb", "mar", "apr",
                    "may", "jun", "jul", "aug",
                    "sep", "oct", "nov", "dec"
                ]
            )

        c1, c2, c3 = st.columns(3)

        with c1:
            campaign = st.number_input(
                "Current Campaign Contacts",
                min_value=1,
                max_value=50,
                value=2
            )

        with c2:
            previous = st.number_input(
                "Previous Campaign Contacts",
                min_value=0,
                max_value=25,
                value=0
            )

        with c3:
            poutcome = st.selectbox(
                "Previous Campaign Outcome",
                ["unknown", "failure", "other", "success"]
            )

        st.markdown("### Previous Contact Details")

        contacted_before = st.radio(
            "Was the customer contacted in a previous campaign?",
            ["No", "Yes"],
            horizontal=True
        )

        if contacted_before == "Yes":

            pdays = st.number_input(
                "Days Since Previous Contact",
                min_value=0,
                max_value=871,
                value=100
            )

        else:
            pdays = -1

        st.write("")

        submit = st.form_submit_button(
            "🔮 Predict Subscription",
            use_container_width=True
        )

    # =================================================
    # 7. PREDICTION RESULT
    # =================================================

    if submit:

        # Feature engineering must match notebook
        previously_contacted = int(pdays != -1)

        if pdays == -1:
            pdays = np.nan

        # Create input in the same feature order
        # as the notebook's X dataframe.

        input_data = pd.DataFrame([{
            "age": age,
            "job": job,
            "marital": marital,
            "education": education,
            "default": default,
            "balance": balance,
            "housing": housing,
            "loan": loan,
            "contact": contact,
            "day": day,
            "month": month,
            "campaign": campaign,
            "pdays": pdays,
            "previous": previous,
            "poutcome": poutcome,
            "previously_contacted": previously_contacted
        }])

        expected_features = [
            "age",
            "job",
            "marital",
            "education",
            "default",
            "balance",
            "housing",
            "loan",
            "contact",
            "day",
            "month",
            "campaign",
            "pdays",
            "previous",
            "poutcome",
            "previously_contacted"
        ]

        input_data = input_data[expected_features]

        try:

            prediction = model.predict(input_data)[0]

            probability_values = model.predict_proba(input_data)[0]

            positive_index = list(model.classes_).index(1)

            probability = (
                probability_values[positive_index] * 100
            )

            st.markdown("---")

            st.markdown("## 🎯 Prediction Result")

            if prediction == 1:

                st.markdown("""
                <div class="result-card">
                    <div class="success-text">
                        ✅ Likely to Subscribe
                    </div>
                    <p>Model predicts a positive subscription.</p>
                </div>
                """, unsafe_allow_html=True)

            else:

                st.markdown("""
                <div class="result-card">
                    <div class="warning-text">
                        ❌ Unlikely to Subscribe
                    </div>
                    <p>Model predicts no subscription.</p>
                </div>
                """, unsafe_allow_html=True)

            st.write("")

            st.markdown("### Subscription Probability")

            st.progress(
                min(100, max(0, int(round(probability))))
            )

            st.metric(
                "Estimated Subscription Probability",
                f"{probability:.2f}%"
            )

            st.caption(
                "This is a machine learning estimate, "
                "not a guarantee of customer behaviour."
            )

            with st.expander("View Customer Input Details"):

                st.dataframe(
                    input_data,
                    use_container_width=True
                )

        except Exception as e:

            st.error("Prediction could not be completed.")
            st.exception(e)


# =====================================================
# 8. ABOUT PROJECT PAGE
# =====================================================

elif page == "About Project":

    st.markdown(
        "<h1>📘 About the Project</h1>",
        unsafe_allow_html=True
    )

    st.markdown(
        "Portuguese Bank Marketing Prediction"
    )

    st.write("")

    st.markdown("## Problem Statement")

    st.write(
        "The main aim of this project is to predict whether "
        "a bank customer will subscribe to a term deposit "
        "based on customer information and previous marketing "
        "campaign details."
    )

    st.markdown("## Objectives")

    st.write("""
    - Analyze the bank marketing dataset.
    - Perform data cleaning and preprocessing.
    - Perform exploratory data analysis.
    - Apply feature engineering.
    - Train multiple machine learning algorithms.
    - Compare model performance.
    - Select the top-ranked model.
    - Predict customer subscription.
    """)

    st.markdown("## Machine Learning Algorithms")

    st.write("""
    1. Logistic Regression
    2. Decision Tree
    3. Random Forest
    4. Gradient Boosting
    5. Extra Trees
    """)

    st.markdown("## Best Selected Model")

    st.success("Gradient Boosting")

    st.markdown("## Technologies Used")

    st.write("""
    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Matplotlib
    - Seaborn
    - Streamlit
    - Joblib
    """)

    st.markdown("## Dataset Information")

    st.write("Total Records: 4,521")
    st.write("Total Original Columns: 17")
    st.write("Model Input Features: 16")
    st.write("Target Column: y")
    st.write("Problem Type: Binary Classification")


# =====================================================
# 9. FOOTER
# =====================================================

st.markdown("---")

st.markdown(
    """
    <div style="
        text-align:center;
        color:#64748B;
        padding:15px;
        font-size:14px;">
        🏦 Portuguese Bank Marketing Prediction
        <br>
        Machine Learning Project | Python & Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
