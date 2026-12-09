import streamlit as st
import requests

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# Application title
st.title("📊 Customer Churn Prediction System")
st.write("Predict whether a customer is likely to leave the service.")

API_URL = "http://127.0.0.1:8000/predict"

# Customer details
st.header("Enter Customer Details")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior Citizen", [0, 1])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])
    tenure = st.number_input("Tenure (months)", 0, 72, 12)
    phone = st.selectbox("Phone Service", ["Yes", "No"])
    multiple = st.selectbox(
        "Multiple Lines",
        ["Yes", "No", "No phone service"]
    )
    internet = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )
    security = st.selectbox(
        "Online Security",
        ["Yes", "No", "No internet service"]
    )
    backup = st.selectbox(
        "Online Backup",
        ["Yes", "No", "No internet service"]
    )

with col2:
    device = st.selectbox(
        "Device Protection",
        ["Yes", "No", "No internet service"]
    )
    tech = st.selectbox(
        "Tech Support",
        ["Yes", "No", "No internet service"]
    )
    tv = st.selectbox(
        "Streaming TV",
        ["Yes", "No", "No internet service"]
    )
    movies = st.selectbox(
        "Streaming Movies",
        ["Yes", "No", "No internet service"]
    )
    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )
    paperless = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"]
    )
    payment = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )
    monthly = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=85.5
    )
    total = st.number_input(
        "Total Charges",
        min_value=0.0,
        value=1026.0
    )

# Prediction button
if st.button("🚀 Predict Churn", use_container_width=True):

    customer = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": device,
        "TechSupport": tech,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total
    }

    try:
        response = requests.post(
            API_URL,
            json=customer,
            timeout=30
        )

        if response.status_code == 200:
            result = response.json()

            st.subheader("Prediction Result")

            st.metric(
                "Churn Probability",
                f"{result['churn_probability'] * 100:.2f}%"
            )
            st.progress(result["churn_probability"])
            
            st.caption("0% = Low probability | 100% = High probability")

            if result["churn_prediction"] == "Yes":
                st.error("⚠️ Customer is likely to churn")
            else:
                st.success("✅ Customer is unlikely to churn")

            st.info(f"Risk Level: {result['risk_level']}")

        else:
            st.error(f"API Error: {response.text}")

    except requests.exceptions.RequestException:
        st.error("Cannot connect to FastAPI. Please check whether the API server is running.")