# Customer Churn Prediction System

An end-to-end Machine Learning project that predicts customer churn using Python, Scikit-learn, FastAPI, Streamlit, Docker, and MLflow.

## Project Overview

The Customer Churn Prediction System predicts whether a telecom customer is likely to leave a service.

The application uses customer demographics, service subscriptions, contract details, payment methods, and usage information to calculate churn probability and classify customers into High, Medium, and Low risk categories.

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
- Pytest
- GitHub Actions

## Project Structure

```text
Customer-Churn-Prediction/
│
├── .github/
│   └── workflows/
│       └── python-tests.yml
│
├── api/
│   ├── __init__.py
│   └── main.py
│
├── app/
│   └── app.py
│
├── data/
│   ├── Churn.csv
│   ├── Churn_Cleaned.csv
│   ├── Churn_EDA_Completed.csv
│   └── Churn_Feature_Engineered.csv
│
├── models/
│   └── churn_model.joblib
│
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Feature_Engineering.ipynb
│   └── 03_Model_Building.ipynb
│
├── tests/
│   └── test_api.py
│
├── architecture.md
├── architecture.png
├── case_study.md
├── Dockerfile
├── .dockerignore
├── .gitignore
├── requirements.txt
└── README.md
```

## Machine Learning Workflow

1. Data collection and cleaning
2. Exploratory Data Analysis (EDA)
3. Feature engineering
4. Data preprocessing
5. Model training
6. Model comparison
7. Stratified cross-validation
8. Hyperparameter tuning
9. MLflow experiment tracking
10. Model evaluation and selection
11. FastAPI deployment
12. Streamlit frontend development
13. Docker containerization
14. Prediction logging
15. Automated testing and GitHub Actions

## Models Trained

Three machine learning algorithms were evaluated:

- Logistic Regression
- Random Forest
- XGBoost

**Final Model: Logistic Regression**

Logistic Regression was selected because of its strong churn detection recall and interpretability.

## Model Performance

Final model performance on the test dataset:

| Metric | Score |
|---|---:|
| Accuracy | 74.27% |
| Precision | 51.08% |
| Recall | 75.44% |
| F1 Score | 60.92% |
| ROC-AUC | 84.12% |
| PR-AUC | 64.89% |

## Customer Risk Classification

The system classifies customers based on their predicted churn probability.

| Risk Level | Churn Probability |
|---|---|
| High | >= 50% |
| Medium | >= 30% and < 50% |
| Low | < 30% |

## Application Features

### 1. Individual Customer Prediction
- Enter customer details.
- Predict churn probability.
- Display churn prediction.
- Display customer risk level.

### 2. Batch Customer Prediction
- Upload customer data using CSV.
- Predict churn for multiple customers.
- View prediction summaries.
- Download the results as a CSV file.

### 3. Churn Drivers Visualization
- Display the top 10 positive Logistic Regression coefficients.
- Visualize important churn-associated features.

### 4. Prediction Logging
- Record prediction timestamps.
- Store churn predictions.
- Store churn probabilities.
- Record customer risk levels.

## FastAPI Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Home |
| GET | `/health` | API health check |
| POST | `/predict` | Individual customer prediction |
| POST | `/predict/batch` | Batch customer prediction |

API documentation:

`http://127.0.0.1:8000/docs`

## Running the Project Locally

### 1. Clone the Repository

```bash
git clone https://github.com/Samuel4123/Customer-Churn-Prediction.git
```

### 2. Navigate to the Project

```bash
cd Customer-Churn-Prediction
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it in Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Start FastAPI

```bash
python -m uvicorn api.main:app --reload
```

Open another terminal and activate the virtual environment.

### 6. Start Streamlit

```bash
python -m streamlit run app/app.py
```

### 7. Access the Applications

- Streamlit: `http://localhost:8501`
- FastAPI: `http://localhost:8000`
- API Documentation: `http://localhost:8000/docs`

## Running with Docker

### Build Docker Image

```bash
docker build -t customer-churn-app .
```

### Run Docker Container

```bash
docker run -p 8000:8000 -p 8501:8501 customer-churn-app
```

Access the applications:

- Streamlit: `http://localhost:8501`
- FastAPI: `http://localhost:8000/docs`

## MLflow Experiment Tracking

MLflow was used to track model experiments, including:

- Model parameters
- Evaluation metrics
- Baseline model runs
- Tuned model runs

Six experiment runs were recorded across the three algorithms.

## Automated Testing

Pytest was used to test the FastAPI application.

Tests include:

- API health check
- Home endpoint
- Customer churn prediction

Run tests using:

```bash
python -m pytest tests/ -v
```

All three tests passed successfully.

## GitHub Actions

GitHub Actions automates the testing process whenever changes are pushed to the main branch or a pull request is created.

Workflow file:

`.github/workflows/python-tests.yml`

**Current Status:** Automated workflow completed successfully.

## Documentation

- [Architecture Diagram](architecture.png)
- [Architecture Documentation](architecture.md)
- [Project Case Study](case_study.md)

## Future Improvements

- Improve model performance through additional feature engineering.
- Explore advanced ensemble models.
- Add enhanced monitoring and model drift detection.
- Deploy the application to a cloud platform.
- Implement continuous model retraining.

## Author

**Jaison Samuel Raj**

Computer Science | Python | Machine Learning | Data Analytics

GitHub: https://github.com/Samuel4123
