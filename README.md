# Customer Churn Prediction System

## Project Overview

The Customer Churn Prediction System is a Machine Learning project that predicts whether a customer is likely to leave a telecom service.

It uses customer information, service details, contract type, payment method, and usage details to predict churn probability and classify customers into risk levels.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- Matplotlib and Seaborn
- MLflow
- FastAPI
- Streamlit
- Docker
- Joblib

## Project Structure

```text
Customer churn Prediction/
│
├── api/
│   ├── __init__.py
│   └── main.py
│
├── app/
│   └── app.py
│
├── data/
├── logs/
├── models/
│   └── churn_model.joblib
│
├── notebooks/
├── reports/
├── src/
├── tests/
├── Dockerfile
├── .dockerignore
├── requirements.txt
└── README.md
```

## Machine Learning Workflow

1. Data collection and cleaning
2. Exploratory Data Analysis (EDA)
3. Feature engineering
4. Data preprocessing
5. Model training
6. Model comparison and hyperparameter tuning
7. MLflow experiment tracking
8. Model evaluation
9. Model deployment using FastAPI
10. User interface using Streamlit
11. Docker containerization
12. Prediction logging

## Models Trained

- Logistic Regression
- Random Forest
- XGBoost

Logistic Regression was selected as the final model because of its churn detection recall and interpretability.

## Model Performance

Final model test results:

| Metric | Score |
|---|---:|
| Accuracy | 74.27% |
| Precision | 51.08% |
| Recall | 75.44% |
| F1 Score | 60.92% |
| ROC-AUC | 84.12% |
| PR-AUC | 64.89% |

## Risk Classification

Customers are classified into three risk levels:

- **High Risk:** Churn probability >= 50%
- **Medium Risk:** Churn probability >= 30% and < 50%
- **Low Risk:** Churn probability < 30%

## API Endpoints

The FastAPI application provides:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Home |
| GET | `/health` | API health check |
| POST | `/predict` | Predict churn for one customer |
| POST | `/predict/batch` | Predict churn for multiple customers |

API documentation:

`http://127.0.0.1:8000/docs`

## Running the Project Locally

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd "Customer churn Prediction"
```

### 3. Create and activate a virtual environment

```bash
python -m venv venv
```

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Start FastAPI

```bash
python -m uvicorn api.main:app --reload
```

### 6. Start Streamlit

Open another terminal and run:

```bash
python -m streamlit run app/app.py
```

## Running with Docker

Build the Docker image:

```bash
docker build -t customer-churn-app .
```

Run the container:

```bash
docker run -p 8000:8000 -p 8501:8501 customer-churn-app
```

Access the applications:

- FastAPI: `http://localhost:8000/docs`
- Streamlit: `http://localhost:8501`

## Prediction Logging

The system records prediction metadata, including:

- Prediction timestamp
- Churn prediction
- Churn probability
- Risk level

Log file:

```text
logs/predictions.jsonl
```

## Future Improvements

- Improve prediction accuracy.
- Add batch CSV upload and download to the Streamlit interface.
- Add feature importance visualizations.
- Implement automated testing.
- Add CI/CD using GitHub Actions.
- Improve monitoring and model performance tracking.

## Author

Customer Churn Prediction – Machine Learning Project