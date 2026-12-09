# Customer Churn Prediction – Case Study

## 1. Business Problem

Customer churn occurs when customers stop using a company's services. Losing customers can reduce revenue and increase customer acquisition costs.

The objective of this project is to predict which customers are likely to leave a telecommunications company so that the company can take early retention actions.

## 2. Dataset

- Dataset: Telco Customer Churn
- Total records: 7,043
- Total features: 20 input features
- Target variable: Churn
- Churn rate: 26.54%

## 3. Data Preprocessing

The dataset was cleaned by:
- Removing duplicate records.
- Converting TotalCharges into numeric format.
- Handling missing values using median imputation.
- Performing exploratory data analysis.
- Splitting the dataset into training, validation, and testing sets using stratified sampling.

## 4. Feature Engineering

Three new features were created:

- **TenureGroup:** Groups customers based on their tenure.
- **NumServices:** Counts the services used by each customer.
- **AverageMonthlySpend:** Calculates average monthly spending.

A Scikit-learn preprocessing pipeline was used for missing-value handling, scaling, and categorical encoding.

## 5. Model Development

Three machine learning algorithms were evaluated:

- Logistic Regression
- Random Forest
- XGBoost

Stratified 5-fold cross-validation and RandomizedSearchCV were used for model evaluation and hyperparameter tuning.

MLflow was used to track six model experiments.

## 6. Final Model and Results

Logistic Regression was selected as the final model because of its strong churn detection recall and interpretability.

Test dataset performance:

| Metric | Score |
|---|---:|
| Accuracy | 74.27% |
| Precision | 51.08% |
| Recall | 75.44% |
| F1 Score | 60.92% |
| ROC-AUC | 84.12% |
| PR-AUC | 64.89% |

The model detected 212 out of 281 actual churn customers in the test dataset.

## 7. Deployment

The model was deployed using:

- **FastAPI:** Provides prediction endpoints.
- **Streamlit:** Provides a user interface.
- **Docker:** Packages the application.
- **JSONL Logging:** Records prediction results with timestamps.

API endpoints:
- `/health`
- `/predict`
- `/predict/batch`

## 8. Business Recommendations

Based on the analysis, the company should:

- Focus on customers with month-to-month contracts.
- Monitor customers with short tenure.
- Review customer concerns related to fiber-optic services.
- Consider retention offers for customers using electronic check payments.
- Improve online security and technical support services.

These are areas for further investigation, not proof of the causes of churn.

## 9. Conclusion

This project demonstrates an end-to-end machine learning workflow, from data preprocessing and model development to API deployment and prediction logging.

The system can help telecommunications companies identify customers at risk of leaving and support data-driven customer retention strategies.