flowchart TD
    A["Telco Customer Dataset"] --> B["Data Cleaning and EDA"]
    B --> C["Feature Engineering"]
    C --> D["Data Preprocessing"]
    D --> E["Model Training"]
    E --> F["Model Evaluation and Selection"]
    F --> G["Saved ML Model"]

    G --> H["FastAPI Backend"]
    I["Customer Input"] --> J["Streamlit Frontend"]
    J --> H

    H --> K["Churn Prediction"]
    K --> L["Churn Probability"]
    L --> M["Risk Classification"]

    M --> N["Prediction Result"]
    M --> O["Prediction Logging"]
    N --> J
    O --> P["predictions.jsonl"]