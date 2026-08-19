import streamlit as st
import joblib
import pandas as pd
import os

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="centered")

MODEL_DIR = "."

@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(MODEL_DIR, "churn_model.pkl"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    encoders = joblib.load(os.path.join(MODEL_DIR, "encoders.pkl"))
    feature_cols = joblib.load(os.path.join(MODEL_DIR, "feature_cols.pkl"))
    return model, scaler, encoders, feature_cols

model, scaler, encoders, feature_cols = load_artifacts()

st.title("📉 Customer Churn Predictor")
st.write(
    "Fill in a customer's demographic and account details to predict "
    "whether they are likely to churn."
)

with st.form("churn_form"):
    st.subheader("Demographics")
    col1, col2 = st.columns(2)
    with col1:
        gender = st.selectbox("Gender", encoders["gender"].classes_)
        senior_citizen = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
    with col2:
        partner = st.selectbox("Has Partner", encoders["Partner"].classes_)
        dependents = st.selectbox("Has Dependents", encoders["Dependents"].classes_)

    st.subheader("Account Info")
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    contract = st.selectbox("Contract Type", encoders["Contract"].classes_)
    paperless_billing = st.selectbox("Paperless Billing", encoders["PaperlessBilling"].classes_)
    payment_method = st.selectbox("Payment Method", encoders["PaymentMethod"].classes_)
    monthly_charges = st.number_input("Monthly Charges ($)", 0.0, 200.0, 70.0)
    total_charges = st.number_input("Total Charges ($)", 0.0, 10000.0, float(tenure) * monthly_charges)

    st.subheader("Services")
    col3, col4 = st.columns(2)
    with col3:
        phone_service = st.selectbox("Phone Service", encoders["PhoneService"].classes_)
        multiple_lines = st.selectbox("Multiple Lines", encoders["MultipleLines"].classes_)
        internet_service = st.selectbox("Internet Service", encoders["InternetService"].classes_)
        online_security = st.selectbox("Online Security", encoders["OnlineSecurity"].classes_)
    with col4:
        online_backup = st.selectbox("Online Backup", encoders["OnlineBackup"].classes_)
        device_protection = st.selectbox("Device Protection", encoders["DeviceProtection"].classes_)
        tech_support = st.selectbox("Tech Support", encoders["TechSupport"].classes_)
        streaming_tv = st.selectbox("Streaming TV", encoders["StreamingTV"].classes_)
    streaming_movies = st.selectbox("Streaming Movies", encoders["StreamingMovies"].classes_)

    submitted = st.form_submit_button("Predict Churn")

if submitted:
    raw_input = {
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }

    encoded_input = {}
    for key, value in raw_input.items():
        if key in encoders:
            encoded_input[key] = encoders[key].transform([value])[0]
        else:
            encoded_input[key] = value

    input_df = pd.DataFrame([encoded_input])[feature_cols]
    scaled_input = scaler.transform(input_df)

    prediction = model.predict(scaled_input)[0]
    probability = model.predict_proba(scaled_input)[0][1]

    st.divider()
    if prediction == 1:
        st.error(f"⚠️ This customer is **likely to churn** — probability: {probability:.1%}")
    else:
        st.success(f"✅ This customer is **likely to stay** — churn probability: {probability:.1%}")

    st.progress(min(probability, 1.0))

st.divider()
st.caption("Model: Logistic Regression trained on the Telco Customer Churn dataset (Week 4 project).")
