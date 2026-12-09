import joblib
import pandas as pd
import numpy as np
import json

from datetime import datetime
from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Literal

# Create FastAPI application
app = FastAPI(
    title="Customer Churn Prediction API",
    description="API for predicting customer churn",
    version="1.0"
)


# Load trained machine learning model
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "churn_model.joblib"
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)

LOG_FILE = LOG_DIR / "predictions.jsonl"


def log_prediction(result):
    log_data = {
        "timestamp": datetime.now().isoformat(),
        "churn_prediction": result["churn_prediction"],
        "churn_probability": result["churn_probability"],
        "risk_level": result["risk_level"]
    }

    with open(LOG_FILE, "a") as file:
        file.write(json.dumps(log_data) + "\n")

model = joblib.load(MODEL_PATH)

print("Churn prediction model loaded successfully!")


# Customer input validation
class CustomerData(BaseModel):
    gender: Literal["Female", "Male"]
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(ge=0, le=72)

    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]

    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]

    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]

    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]

    MonthlyCharges: float = Field(ge=0) 
    TotalCharges: float = Field(ge=0)


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Customer Churn Prediction API is running!"
    }


# Health endpoint
@app.get("/health")
def health_check():
    return {"status": "healthy"}


# Prediction endpoint
@app.post("/predict")
def predict_churn(customer: CustomerData):

    # Convert customer data into DataFrame
    df = pd.DataFrame([customer.model_dump()])

    # Feature Engineering
    df['TenureGroup'] = pd.cut(
        df['tenure'],
        bins=[-1, 12, 48, 72],
        labels=['New', 'Medium', 'Long-term']
    )

    service_columns = [
        'PhoneService',
        'MultipleLines',
        'OnlineSecurity',
        'OnlineBackup',
        'DeviceProtection',
        'TechSupport',
        'StreamingTV',
        'StreamingMovies'
    ]

    df['NumServices'] = (df[service_columns] == 'Yes').sum(axis=1)

    df['NumServices'] += (
        df['InternetService'] != 'No'
    ).astype(int)

    df['AverageMonthlySpend'] = np.where(
        df['tenure'] > 0,
        df['TotalCharges'] / df['tenure'],
        df['MonthlyCharges']
    )

    # Predict churn probability
    probability = model.predict_proba(df)[0][1]

    # Apply selected threshold
    threshold = 0.50

    prediction = int(probability >= threshold)

    # Assign risk level
    if probability >= 0.50:
        risk = "High"
    elif probability >= 0.30:
        risk = "Medium"
    else:
        risk = "Low"

    result = {
    "churn_prediction": "Yes" if prediction == 1 else "No",
    "churn_probability": round(float(probability), 4),
    "risk_level": risk
    }
    
    log_prediction(result)
    
    return result

# Batch prediction endpoint
@app.post("/predict/batch")
def predict_batch(customers: list[CustomerData]):

    results = []

    for customer in customers:
        result = predict_churn(customer)
        results.append(result)

    return {
        "total_customers": len(customers),
        "predictions": results
    }