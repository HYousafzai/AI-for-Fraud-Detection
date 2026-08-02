# Real-Time AI Fraud Detection Engine 

**Author:** [HYousafzai](https://github.com/HYousafzai)  
**Repository:** [HYousafzai/realtime-fraud-detection](https://github.com/HYousafzai)

A production-ready machine learning framework and REST API that detects high-risk and fraudulent financial transactions in real time. Built using **XGBoost** and **FastAPI**, this engine resolves extreme dataset class imbalance using **SMOTE** to deliver high precision and high recall scoring.

---

##  Key Features

* **Advanced ML Architecture:** Implements XGBoost classifier trained on transactional features (amount, velocity, spend-to-average ratio, and behavior vectors).
* **Class Imbalance Resolution:** Employs Synthetic Minority Over-sampling Technique (SMOTE) to ensure high detection rate ($1.00$ Recall) on fraudulent activity.
* **Low-Latency REST API:** Built with FastAPI and Uvicorn to serve instant risk predictions (`ALLOW` / `BLOCK` recommendations) with millisecond latency.
* **Interactive Documentation:** Out-of-the-box Swagger UI for endpoint testing and API integration.

---

## Tech Stack

* **Language:** Python 3.14+
* **Machine Learning:** XGBoost, Scikit-Learn, Imbalanced-Learn (SMOTE)
* **API Framework:** FastAPI, Uvicorn, Pydantic
* **Data Manipulation:** Pandas, NumPy, Joblib

---

##  Model Performance

| Metric | Legitimate (0) | Fraudulent (1) | Overall |
| :--- | :--- | :--- | :--- |
| **Precision** | 1.00 | 0.99 | 1.00 |
| **Recall** | 1.00 | 1.00 | 1.00 |
| **F1-Score** | 1.00 | 0.99 | 1.00 |
| **ROC-AUC** | — | — | **1.0000** |

---

##  Quickstart Guide

### 1. Clone & Install Dependencies
```bash
git clone [https://github.com/HYousafzai/realtime-fraud-detection.git](https://github.com/HYousafzai/realtime-fraud-detection.git)
cd realtime-fraud-detection
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt


## 2  Train Model Pipeline
Bash
python train.py

## 3 Start Live API Server
Bash
uvicorn api:app --reload
Navigate to http://localhost:8000/docs to test live endpoints via Swagger UI

## Sample API Request & Response
Request (POST /predict)
JSON
{
  "timestamp": 12000,
  "amount": 1850.0,
  "txn_velocity_1h": 8,
  "spend_to_avg_ratio": 5.2,
  "v1_feature": -3.8,
  "v2_feature": 3.1
}

## Response (200 OK)
JSON
{
  "risk_score": 0.9999,
  "risk_level": "HIGH",
  "recommended_action": "BLOCK",
  "is_fraud_flagged": true
}
 Connect
Created by HYousafzai.
