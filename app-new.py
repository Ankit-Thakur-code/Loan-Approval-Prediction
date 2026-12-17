import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Load model & scaler
model = pickle.load(open('loan_model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

# Page config
st.set_page_config(page_title="Loan Predictor", page_icon="🏦", layout="centered")

# ----------- PREMIUM CSS -----------
st.markdown("""
<style>

/* 🌈 Animated Gradient Background */
.stApp {
    background: linear-gradient(-45deg, #1a2a6c, #b21f1f, #fdbb2d, #0f2027);
    background-size: 400% 400%;
    animation: gradientMove 12s ease infinite;
}

/* Animation */
@keyframes gradientMove {
    0% {background-position: 0% 50%;}
    50% {background-position: 100% 50%;}
    100% {background-position: 0% 50%;}
}

/* 🧊 Glass Card */
.card {
    backdrop-filter: blur(15px);
    background: rgba(255, 255, 255, 0.15);
    padding: 25px;
    border-radius: 18px;
    border: 1px solid rgba(255,255,255,0.3);
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
    margin-bottom: 20px;
    color: white;
}

/* 🎯 Title */
.title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    color: white;
}

/* Subtitle */
.subtitle {
    text-align: center;
    color: #eeeeee;
    margin-bottom: 25px;
}

/* 🚀 Button Glow */
div.stButton > button {
    background: linear-gradient(45deg, #ff512f, #dd2476);
    color: white;
    border-radius: 12px;
    height: 50px;
    font-size: 18px;
    font-weight: bold;
    border: none;
    transition: 0.3s;
}

div.stButton > button:hover {
    transform: scale(1.05);
    box-shadow: 0 0 20px rgba(255, 80, 80, 0.7);
}

/* Input labels white */
label {
    color: white !important;
}

</style>
""", unsafe_allow_html=True)

# ----------- HEADER -----------
st.markdown('<div class="title">🏦 Loan Approval Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-powered loan eligibility system</div>', unsafe_allow_html=True)

# ----------- INPUT CARD -----------
st.markdown('<div class="card">', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    married = st.selectbox("Married", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
    education = st.selectbox("Education", ["Graduate", "Not Graduate"])
    self_employed = st.selectbox("Self Employed", ["Yes", "No"])
    property_area = st.selectbox("Property Area", ["Rural", "Semiurban", "Urban"])

with col2:
    applicant_income = st.number_input("Applicant Monthly Income ($)", min_value=0, value=5000)
    coapplicant_income = st.number_input("Co-applicant Monthly Income ($)", min_value=0, value=0)
    loan_amount = st.number_input("Loan Amount (in thousands)", min_value=0, value=150)
    loan_term = st.selectbox("Loan Term (Days)", [12, 36, 60, 84, 120, 180, 240, 300, 360, 480], index=8)
    credit_history = st.selectbox("Credit History", ["Clear (1.0)", "Uncleared (0.0)"])

st.markdown('</div>', unsafe_allow_html=True)

# ----------- PREPROCESS FUNCTION -----------
def preprocess_input():
    dep_val = 3 if dependents == "3+" else int(dependents)
    ch_val = 1.0 if "Clear" in credit_history else 0.0

    data = {
        'Dependents': dep_val,
        'ApplicantIncome': applicant_income,
        'CoapplicantIncome': coapplicant_income,
        'LoanAmount': loan_amount,
        'Loan_Amount_Term': float(loan_term),
        'Credit_History': ch_val,
        'Gender_Male': 1 if gender == "Male" else 0,
        'Married_Yes': 1 if married == "Yes" else 0,
        'Education_Not Graduate': 1 if education == "Not Graduate" else 0,
        'Self_Employed_Yes': 1 if self_employed == "Yes" else 0,
        'Property_Area_Semiurban': 1 if property_area == "Semiurban" else 0,
        'Property_Area_Urban': 1 if property_area == "Urban" else 0
    }

    return pd.DataFrame([data])

# ----------- BUTTON -----------
if st.button("🚀 Predict Loan Status"):

    input_df = preprocess_input()
    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)
    probability = model.predict_proba(input_scaled)

    st.markdown('<div class="card">', unsafe_allow_html=True)

    if prediction[0] == 1:
        st.success("🎉 Loan Approved")
        confidence = probability[0][1]
    else:
        st.error("❌ Loan Rejected")
        confidence = probability[0][0]

    st.markdown("### 🔍 Confidence")
    st.progress(float(confidence))
    st.write(f"**Confidence:** {confidence*100:.2f}%")

    st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown("<p style='text-align:center; color:white;'>Made with ❤️ using Streamlit</p>", unsafe_allow_html=True)