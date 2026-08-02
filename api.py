import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(
    title="Real-Time Fraud Detection Engine",
    description="Machine learning API scoring transaction risk.",
    version="1.0"
)

# Load model pipeline on startup
MODEL_PATH = "models/fraud_pipeline.joblib"

try:
    saved_artifacts = joblib.load(MODEL_PATH)
    model = saved_artifacts['model']
    scaler = saved_artifacts['scaler']
    feature_names = saved_artifacts['feature_names']
    print("[*] Model pipeline loaded successfully.")
except Exception as e:
    print(f"[-] Warning: Failed to load model ({e}). Run train.py first.")
    model, scaler, feature_names = None, None, None


class TransactionRequest(BaseModel):
    timestamp: float = Field(..., description="Seconds into observation window", example=14500.0)
    amount: float = Field(..., description="Transaction dollar amount", example=450.00)
    txn_velocity_1h: int = Field(..., description="Number of transactions in past hour", example=5)
    spend_to_avg_ratio: float = Field(..., description="Ratio vs 30-day user mean", example=3.2)
    v1_feature: float = Field(..., description="Behavioral principal component 1", example=-2.8)
    v2_feature: float = Field(..., description="Behavioral principal component 2", example=2.1)


@app.get("/")
def index():
    return {
        "service": "Fraud Detection API",
        "status": "ready" if model is not None else "model_missing"
    }


@app.post("/predict")
def score_transaction(data: TransactionRequest):
    if model is None or scaler is None:
        raise HTTPException(status_code=500, detail="Model pipeline missing. Train the model before serving.")

    # Convert payload to dataframe matching feature ordering
    raw_input = pd.DataFrame([[
        data.timestamp,
        data.amount,
        data.txn_velocity_1h,
        data.spend_to_avg_ratio,
        data.v1_feature,
        data.v2_feature
    ]], columns=feature_names)

    # Preprocess and predict score
    scaled_input = scaler.transform(raw_input)
    fraud_prob = float(model.predict_proba(scaled_input)[0, 1])

    
    if fraud_prob > 0.70:
        action = "BLOCK"
        risk_level = "HIGH"
    elif fraud_prob > 0.40:
        action = "REVIEW"
        risk_level = "MEDIUM"
    else:
        action = "ALLOW"
        risk_level = "LOW"

    return {
        "risk_score": round(fraud_prob, 4),
        "risk_level": risk_level,
        "recommended_action": action,
        "is_fraud_flagged": bool(fraud_prob >= 0.50)
    }