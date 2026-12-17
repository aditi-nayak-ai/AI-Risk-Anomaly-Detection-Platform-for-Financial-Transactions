# AI Risk & Anomaly Detection Platform

An end-to-end financial anomaly detection project combining machine learning experiments, transaction risk scoring, REST API development, database persistence, streaming components, and explainable AI.

The project contains two independent machine learning workflows:

1. **Credit Card Fraud Research:** Isolation Forest experiments on an imbalanced credit card dataset.
2. **Transaction Anomaly Detection API:** A FastAPI application using a trained Isolation Forest model, transaction feature engineering, SHAP explanations, and database-backed audit logging.

These workflows use separate datasets, feature pipelines, and model configurations.

---

## Project Architecture

### 1. Credit Card Fraud Research

A research pipeline for evaluating unsupervised anomaly detection on historical credit card transactions.

**Dataset characteristics:**

- Original records: 284,807
- Features: Time, V1–V28, Amount
- Target: Class
- Fraud cases: 492
- Cleaned records: 283,726
- Training records: 226,980
- Test records: 56,746

**Selected model configuration:**

- Algorithm: Isolation Forest
- Estimators: 300
- Max samples: 0.5
- Max features: 1.0
- Contamination: auto
- Random state: 42

**Research results:**

| Metric | Result |
|---|---:|
| PR-AUC | 0.051956 |
| ROC-AUC | 0.944237 |
| Precision | 8.97% |
| Recall | 51.92% |
| F1-score | 0.152975 |

The previously evaluated test results are retrospective because the test dataset had already been inspected. They are not presented as an independent final generalization estimate.

### 2. PaySim Transaction Anomaly Detection

A separate anomaly detection workflow using the synthetic PaySim mobile money transaction dataset.

**Dataset preparation:**

- Source records: 6,362,620
- Valid records: 6,362,604
- Training sample: 100,000
- Validation records: 973,173
- Test records: 955,731
- Training fraud cases in sampled data: 73
- Validation fraud cases: 570
- Test fraud cases: 3,997

The data is divided chronologically using simulation steps.

**Model features:**

- `amount_log`: Log-transformed transaction amount.
- `transaction_hour`: Hour derived from the PaySim simulation step.

**Model configuration:**

- Algorithm: Isolation Forest
- Estimators: 200
- Contamination: auto
- Random state: 42
- Threshold selection: Validation F1-score maximization

Training labels are excluded from model fitting. Validation labels are used for threshold calibration, and the test partition is evaluated separately.

**Final test results:**

| Metric | Result |
|---|---:|
| PR-AUC | 0.054354 |
| ROC-AUC | 0.795845 |
| Precision | 19.89% |
| Recall | 6.25% |
| F1-score | 0.095166 |
| True positives | 250 |
| False positives | 1,007 |
| True negatives | 950,727 |
| False negatives | 3,747 |

**Calibrated anomaly threshold:** `0.2304691048`

The model identifies some anomalous patterns but has low fraud recall. These results should be interpreted as a prototype evaluation, not evidence of production-level fraud detection performance.

### 3. Transaction Anomaly Detection API

A FastAPI application that accepts transaction information, generates model features, predicts anomalies, and stores prediction results.

**Technology stack:**

- Python
- FastAPI
- Scikit-learn
- Isolation Forest
- Pandas and NumPy
- SHAP
- SQLAlchemy
- SQLite / configured database backend

**Transaction input fields:**

- `user_id`
- `amount`
- `merchant`
- `country`
- `timestamp`

**Engineered features:**

- `amount_log`
- `transaction_hour`

The API uses the trained model artifact at `ml/model.joblib`. The calibrated threshold is stored with the model and applied during prediction.

---

## API Endpoints

| Endpoint | Purpose |
|---|---|
| `GET /` | Application information |
| `GET /health` | Health check |
| `POST /predict` | Transaction anomaly prediction |
| `/docs` | Interactive Swagger documentation |

### Example Request

```json
{
  "user_id": 101,
  "amount": 98000,
  "merchant": "CryptoX",
  "country": "SG",
  "timestamp": "2026-12-15T10:16:30Z"
}
```

The prediction workflow generates engineered features, obtains an anomaly prediction, optionally generates SHAP explanations, and persists transaction information.

---

## Streaming Components

The project includes Kafka-based transaction ingestion components under `streaming/`.

**Workflow:**

Kafka Producer → Kafka Topic → Kafka Consumer → Feature Engineering → Anomaly Detection → Database

These components demonstrate an asynchronous transaction-processing architecture.

---

## Database and Audit Logging

SQLAlchemy manages database interaction and transaction persistence.

The application supports:

- Transaction record persistence
- Prediction score storage
- Anomaly classification storage
- Duplicate event handling
- Database transaction rollback and error handling

---

## Project Structure

```text
AI-Risk-Anomaly-Detection-Platform/
├── api/
├── dashboard/
├── data/
│   ├── raw/
│   └── processed/
├── db/
├── ml/
│   ├── anomaly_model.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   ├── prepare_paysim.py
│   └── creditcard_experiment.py
├── streaming/
├── tests/
├── requirements.txt
├── runtime.txt
├── .gitignore
└── README.md
```

---

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/aditi-nayak-ai/AI-Risk-Anomaly-Detection-Platform-for-Financial-Transactions.git

cd AI-Risk-Anomaly-Detection-Platform-for-Financial-Transactions
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the API

```bash
uvicorn api.main:app --reload
```

Open Swagger documentation:

```text
http://localhost:8000/docs
```

---

## PaySim Model Training

The PaySim source dataset is not included in the repository.

Place the dataset at:

```text
data/raw/PS_20174392719_1491204439457_log.csv
```

Prepare the datasets:

```bash
python -m data.processed.prepare_paysim
```

Train, calibrate, and evaluate the model:

```bash
python -m ml.train_model
```

The training script generates:

```text
ml/model.joblib
```

The model artifact contains the fitted Isolation Forest, feature names, and calibrated anomaly threshold.

---

## Credit Card Research Setup

Place the credit card dataset at:

```text
data/raw/creditcard.csv
```

Run the research experiments using the relevant modules:

```bash
python -m ml.creditcard_experiment
python -m ml.feature_ablation
python -m ml.hyperparameter_experiment
python -m ml.threshold_analysis
```

The selected-model evaluation is retrospective because the test dataset has already been inspected.

---

## Testing

Run the complete test suite:

```bash
python -m pytest tests/ -q
```

**Latest verified result:**

- 102 tests passed
- 0 test failures
- 3 dependency deprecation warnings from SHAP

---

## Key Engineering Concepts

- Unsupervised anomaly detection
- Imbalanced dataset evaluation
- Chronological dataset splitting
- Feature engineering
- Hyperparameter experimentation
- Validation-based threshold calibration
- REST API development
- Input validation and error handling
- SHAP-based explainability
- SQLAlchemy database integration
- Duplicate transaction handling
- Kafka producer-consumer architecture
- Automated testing

---

## Limitations

- PaySim is a synthetic transaction dataset and does not represent actual bank transaction distributions.
- The API model uses only transaction amount and hour features.
- PaySim simulation steps are converted into hour-of-day values using `(step - 1) % 24`. API inference derives the hour from UTC timestamps. These features have matching numerical ranges but different underlying semantics.
- The model's low test recall limits its usefulness for practical fraud detection.
- Real-world validation, broader feature engineering, threshold stability analysis, and additional performance testing are required before production use.
- The previously inspected credit card research test results are retrospective.

---

## Author

**Aditi Nayak**

Software Engineering | Python Backend Development | Machine Learning

GitHub: https://github.com/aditi-nayak-ai

LinkedIn: https://linkedin.com/in/aditinayak

Portfolio: https://aditi-nayak-ai.github.io/Portfolio
