
# AI Risk & Anomaly Detection Platform

An end-to-end financial transaction risk and anomaly detection platform built with Python, Isolation Forest, FastAPI, Kafka, SQLAlchemy, SHAP, and Streamlit.

The project combines machine learning, transaction risk scoring, REST API development, event streaming, database persistence, and model explainability in one application.

## Project Overview

The platform analyzes financial transactions and generates anomaly scores to help identify potentially unusual transaction activity.

### Key Features

- **Machine Learning:** Isolation Forest-based anomaly detection.
- **Feature Engineering:** Transaction amount transformation and timestamp-based feature extraction.
- **REST API:** FastAPI endpoints for transaction prediction and health monitoring.
- **Event Streaming:** Kafka producer and consumer integration.
- **Database Persistence:** SQLAlchemy with SQLite/PostgreSQL support.
- **Explainable AI:** SHAP-based feature contribution explanations.
- **Dashboard:** Streamlit interface for transaction monitoring and analytics.
- **Testing:** Automated pytest suite covering model, API, database, and integration workflows.

## System Architecture

The platform follows a modular architecture connecting data preprocessing, model inference, transaction processing, and monitoring.

**Architecture Flow:**

PaySim Dataset → Data Preprocessing → Feature Engineering → Isolation Forest → FastAPI → Database → Streamlit Dashboard

Kafka supports the transaction event-streaming workflow, while SHAP provides explanations for model predictions.

**System Architecture Diagram** <img width="1800" height="1000" alt="system-architecture" src="https://github.com/user-attachments/assets/bb125ebe-6001-4228-ab03-fdecdad9a052" />


## Technology Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Machine Learning | Scikit-learn, Isolation Forest |
| Explainable AI | SHAP |
| API Development | FastAPI, Pydantic |
| Data Processing | Pandas, NumPy |
| Event Streaming | Apache Kafka |
| Database | SQLAlchemy, SQLite, PostgreSQL |
| Dashboard | Streamlit |
| Testing | Pytest |
| Deployment | Render |
| Version Control | Git, GitHub |

## Machine Learning Workflow

The project uses the PaySim financial transaction dataset.

### Dataset Processing

- Source dataset: PaySim.
- Original records: 6,362,620.
- Valid processed records: 6,362,604.
- Excluded records: 16 non-positive transaction records.
- Data is divided chronologically into training, validation, and test partitions.
- Deterministic sampling is used for model training.

### Feature Engineering

The current API model uses two features:

1. `amount_log` – Log-transformed transaction amount.
2. `transaction_hour` – Hour extracted from the transaction timestamp.

### Anomaly Detection

The platform uses the Isolation Forest algorithm to calculate anomaly scores and classify transactions based on the configured decision threshold.

The model is designed as an anomaly detection component, not as a guarantee of fraud identification.

## Model Explainability

SHAP is integrated to explain the contribution of input features to individual model predictions.

The API provides feature contribution values when an explanation is available.

**SHAP Model Explainability** <img width="1600" height="1000" alt="shap-explanation" src="https://github.com/user-attachments/assets/6a1468e2-48f5-4c38-922b-c9b045a8d862" />

## Application Dashboard

The Streamlit dashboard provides a visual interface for monitoring transaction activity and reviewing anomaly detection results.

### Dashboard Overview

**Dashboard Overview** <img width="1920" height="1080" alt="Screenshot (509)" src="https://github.com/user-attachments/assets/feaa9bd3-c847-4bb9-9011-1b79e6fc409e" />

### Analytics and Monitoring

**Dashboard Analytics** <img width="1920" height="1080" alt="Screenshot (512)" src="https://github.com/user-attachments/assets/bc0d43a3-2c78-456d-8062-f2a056cc78e5" />

## REST API

The application exposes REST endpoints through FastAPI.

### Live Deployment

- **API Base URL:** https://ai-risk-anomaly-detection-platform-for.onrender.com
- **Swagger Documentation:** https://ai-risk-anomaly-detection-platform-for.onrender.com/docs
- **Health Check:** https://ai-risk-anomaly-detection-platform-for.onrender.com/health

### Health Check

**Endpoint:** `GET /health`

Successful response:

```json
{
  "status": "healthy"
}
```

### Transaction Prediction

**Endpoint:** `POST /predict`

Example request:

```json
{
  "event_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
  "user_id": 101,
  "amount": 98000,
  "merchant": "Amazon",
  "country": "IN",
  "timestamp": "2026-12-17T12:12:41Z"
}
```

Example response from a successful live API request:

```json
{
  "transaction_id": 1,
  "event_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
  "anomaly_score": 0.0651628496228413,
  "risk_score": 0.0651628496228413,
  "anomaly": false,
  "explanation": {
    "amount_log": 0.5917636522198904,
    "transaction_hour": 0.47758624831263297
  },
  "explanation_status": "available",
  "duplicate": false
}
```

This is an example of an actual successful API response. The prediction is transaction-specific and does not represent a general model accuracy result.

## Automated Testing

The project includes automated tests for:

- Model training and prediction.
- SHAP explanation handling.
- Model artifact validation.
- API endpoints and input validation.
- Database operations and transaction persistence.
- Duplicate event handling.
- Feature engineering.
- Training and validation workflows.

### Test Results

| Metric | Result |
|---|---:|
| Total Tests | 102 |
| Passed | 102 |
| Failed | 0 |
| Warnings | 3 |
| Execution Time | 24.47 seconds |

**Test execution result: 102 passed, 3 warnings in 24.47s.**

The three warnings are SHAP-related deprecation warnings.

**Pytest Results** <img width="1920" height="1080" alt="Screenshot (513)" src="https://github.com/user-attachments/assets/c3743c0b-9bc3-4869-93e7-6adc825bea91" />

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/aditi-nayak-ai/AI-Risk-Anomaly-Detection-Platform-for-Financial-Transactions.git

cd AI-Risk-Anomaly-Detection-Platform-for-Financial-Transactions
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run Automated Tests

```bash
python -m pytest -v
```

### 6. Start the API

```bash
uvicorn api.main:app --reload
```

Open the API documentation:

```text
http://127.0.0.1:8000/docs
```

## Project Structure

```text
AI-Risk-Anomaly-Detection-Platform/
│
├── api/
│   ├── main.py
│   ├── predict.py
│   └── schemas.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── ml/
│   ├── anomaly_model.py
│   ├── train_model.py
│   └── model.joblib
│
├── tests/
│   ├── test_anomaly_model.py
│   ├── test_api.py
│   ├── test_api_integration.py
│   ├── test_database.py
│   ├── test_feature_engineering.py
│   ├── test_predict.py
│   └── test_train_model.py
│
├── docs/
│   └── images/
│
├── requirements.txt
└── README.md
```

## Limitations

- Anomaly detection results depend on the training data and selected decision threshold.
- The current model uses two engineered features and should not be treated as a production-grade fraud prevention system.
- Anomaly scores indicate unusual patterns, not confirmed fraudulent activity.
- The API derives transaction features from timestamps; dataset and API feature semantics may differ.
- Deployment availability and response time may vary depending on hosting resources.

## Future Improvements

- Evaluate additional transaction behavior features.
- Improve anomaly detection recall and precision.
- Expand model evaluation across different thresholds.
- Improve monitoring and explainability visualizations.
- Extend streaming and transaction monitoring capabilities.

## Author

**Aditi Nayak**

- GitHub: https://github.com/aditi-nayak-ai
- LinkedIn: https://linkedin.com/in/aditinayak
- Portfolio: https://aditi-nayak-ai.github.io/Portfolio

---

If you find this project useful, consider giving the repository a star.
