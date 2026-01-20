import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Get the directory where the script is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load the model and feature importance using absolute paths
model_path = os.path.join(BASE_DIR, 'loan_model.pkl')
importance_path = os.path.join(BASE_DIR, 'feature_importance.pkl')

model = joblib.load(model_path)
try:
    importance_df = joblib.load(importance_path)
except:
    importance_df = None

# Set page config
st.set_page_config(page_title="Loan Approval Predictor", layout="wide")

st.title("🏦 Advanced Loan Approval Prediction System")
st.markdown("This system uses a Random Forest model (97.7% Accuracy) to predict loan eligibility.")

# Sidebar for analysis
st.sidebar.header("Model Insights")
if importance_df is not None:
    st.sidebar.subheader("General Feature Importance")
    fig, ax = plt.subplots()
    sns.barplot(x='Importance', y='Feature', data=importance_df, ax=ax, hue='Feature', palette='viridis', legend=False)
    st.sidebar.pyplot(fig)
    st.sidebar.info("CIBIL Score and Loan Term are typically the most influential factors.")

# Main input form
st.subheader("Applicant Details")
col1, col2 = st.columns(2)

with col1:
    no_of_dependents = st.number_input("Number of Dependents", min_value=0, max_value=10, value=0)
    education = st.selectbox("Education", ["Graduate", "Not Graduate"])
    self_employed = st.selectbox("Self Employed", ["Yes", "No"])
    income_annum = st.number_input("Annual Income ($)", min_value=0, value=500000)
    loan_amount = st.number_input("Loan Amount ($)", min_value=0, value=1000000)

with col2:
    loan_term = st.number_input("Loan Term (Months)", min_value=0, value=36)
    cibil_score = st.slider("CIBIL Score", 300, 900, 600)
    res_assets = st.number_input("Residential Assets Value ($)", min_value=0, value=100000)
    comm_assets = st.number_input("Commercial Assets Value ($)", min_value=0, value=50000)
    lux_assets = st.number_input("Luxury Assets Value ($)", min_value=0, value=10000)
    bank_assets = st.number_input("Bank Asset Value ($)", min_value=0, value=20000)

# Prediction Logic
if st.button("Predict Loan Status"):
    data = {
        'no_of_dependents': no_of_dependents,
        'education': 0 if education == 'Graduate' else 1,
        'self_employed': 1 if self_employed == 'Yes' else 0,
        'income_annum': income_annum,
        'loan_amount': loan_amount,
        'loan_term': loan_term,
        'cibil_score': cibil_score,
        'residential_assets_value': res_assets,
        'commercial_assets_value': comm_assets,
        'luxury_assets_value': lux_assets,
        'bank_asset_value': bank_assets
    }
    
    query_df = pd.DataFrame([data])
    prediction = model.predict(query_df)
    
    st.divider()
    if prediction[0] == 0:
        st.success("✅ Congratulations! The Loan is likely to be **APPROVED**.")
        st.balloons()
    else:
        st.error("❌ Sorry, the Loan is likely to be **REJECTED**.")
        st.warning("Tip: A higher CIBIL score significantly improves approval chances.")