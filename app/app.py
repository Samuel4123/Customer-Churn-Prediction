import streamlit as st
import requests
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from pathlib import Path

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Churn Prediction System")
st.write("Predict whether a customer is likely to leave the service.")

API_URL = "http://127.0.0.1:8000"

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "churn_model.joblib"

# --------------------------------------------------
# Individual Customer Prediction
# --------------------------------------------------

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

    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])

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

# --------------------------------------------------
# Individual Prediction Button
# --------------------------------------------------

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
            f"{API_URL}/predict",
            json=customer,
            timeout=30
        )

        response.raise_for_status()

        result = response.json()

        st.subheader("Prediction Result")

        st.metric(
            "Churn Probability",
            f"{result['churn_probability'] * 100:.2f}%"
        )

        st.progress(result["churn_probability"])

        st.caption(
            "0% = Low probability | 100% = High probability"
        )

        if result["churn_prediction"] == "Yes":
            st.error("⚠️ Customer is likely to churn")
        else:
            st.success("✅ Customer is unlikely to churn")

        st.info(f"Risk Level: {result['risk_level']}")

    except requests.exceptions.RequestException as e:
        st.error(f"Cannot connect to FastAPI: {e}")

# --------------------------------------------------
# CSV Batch Prediction
# --------------------------------------------------

st.divider()
st.header("📁 Batch Customer Prediction")

uploaded_file = st.file_uploader(
    "Upload Customer CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

        st.write("Uploaded Customer Data")
        st.dataframe(df.head())

        # Required API input columns
        required_columns = [
            "gender",
            "SeniorCitizen",
            "Partner",
            "Dependents",
            "tenure",
            "PhoneService",
            "MultipleLines",
            "InternetService",
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
            "Contract",
            "PaperlessBilling",
            "PaymentMethod",
            "MonthlyCharges",
            "TotalCharges"
        ]

        missing_columns = [
            column for column in required_columns
            if column not in df.columns
        ]

        if missing_columns:

            st.error(
                "Missing required columns: "
                + ", ".join(missing_columns)
            )

        elif len(df) == 0:

            st.warning("The uploaded CSV file is empty.")

        elif st.button("🚀 Predict All Customers"):

            customers = df[required_columns].to_dict(
                orient="records"
            )

            results = []

            progress = st.progress(0)
            status = st.empty()

            batch_size = 100
            total_customers = len(customers)

            try:
                for start in range(
                    0,
                    total_customers,
                    batch_size
                ):

                    batch = customers[
                        start:start + batch_size
                    ]

                    response = requests.post(
                        f"{API_URL}/predict/batch",
                        json=batch,
                        timeout=120
                    )

                    response.raise_for_status()

                    batch_results = response.json()[
                        "predictions"
                    ]

                    results.extend(batch_results)

                    completed = min(
                        start + len(batch),
                        total_customers
                    )

                    progress.progress(
                        completed / total_customers
                    )

                    status.text(
                        f"Processed {completed} "
                        f"of {total_customers} customers"
                    )

                # Combine original data and predictions
                result_df = pd.concat(
                    [
                        df.reset_index(drop=True),
                        pd.DataFrame(results)
                    ],
                    axis=1
                )

                st.success(
                    f"Successfully predicted "
                    f"{len(results)} customers!"
                )

                status.empty()

                st.subheader("Batch Prediction Results")

                st.dataframe(result_df)

                # Summary
                churn_count = (
                    result_df["churn_prediction"] == "Yes"
                ).sum()

                st.subheader("Prediction Summary")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Total Customers",
                    len(result_df)
                )

                col2.metric(
                    "Likely to Churn",
                    int(churn_count)
                )

                col3.metric(
                    "Unlikely to Churn",
                    len(result_df) - int(churn_count)
                )

                # Download results
                csv_data = result_df.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="⬇️ Download Prediction Results",
                    data=csv_data,
                    file_name="churn_predictions.csv",
                    mime="text/csv"
                )

            except requests.exceptions.RequestException as e:

                st.error(
                    f"Batch prediction API error: {e}"
                )

            except (KeyError, ValueError) as e:

                st.error(
                    f"Unexpected API response: {e}"
                )

    except Exception as e:

        st.error(f"Unable to read CSV file: {e}")

# --------------------------------------------------
# Top 10 Churn Drivers
# --------------------------------------------------

st.divider()
st.header("📊 Top 10 Churn Drivers")

try:
    model = joblib.load(MODEL_PATH)

    classifier = model.named_steps["classifier"]

    preprocessor = model.named_steps["preprocessor"]

    feature_names = preprocessor.get_feature_names_out()

    coefficients = classifier.coef_[0]

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": coefficients
    })

    # Select positive churn-associated features
    importance_df = importance_df[
        importance_df["Importance"] > 0
    ]

    importance_df = importance_df.nlargest(
        10,
        "Importance"
    )

    importance_df = importance_df.sort_values(
        "Importance"
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        importance_df["Feature"],
        importance_df["Importance"]
    )

    ax.set_xlabel("Model Coefficient")

    ax.set_title(
        "Top 10 Churn-Associated Features"
    )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.caption(
        "These features are model associations, "
        "not proof of causation."
    )

except Exception as e:

    st.warning(
        f"Unable to display churn drivers: {e}"
    )