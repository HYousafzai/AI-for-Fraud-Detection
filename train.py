import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

def run_training_pipeline():
    data_path = "data/raw_transactions.csv"
    if not os.path.exists(data_path):
        print("[-] Data file missing. Running data generation script first...")
        from generate_dataset import make_dataset
        make_dataset()

    print("[*] Loading transaction dataset...")
    df = pd.read_csv(data_path)

    X = df.drop(columns=['is_fraud'])
    y = df['is_fraud']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("[*] Applying SMOTE for class imbalance...")
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)

    
    print("[*] Training XGBoost model...")
    clf = XGBClassifier(
        n_estimators=120,
        max_depth=4,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric="logloss"
    )
    clf.fit(X_train_res, y_train_res)

    y_probs = clf.predict_proba(X_test_scaled)[:, 1]
    y_preds = (y_probs >= 0.50).astype(int)

  
    roc_score = roc_auc_score(y_test, y_probs)
    pr_auc = average_precision_score(y_test, y_probs)

    print("\n" + "="*50)
    print(" MODEL PERFORMANCE ")
    print("="*50)
    print(f"ROC-AUC Score: {roc_score:.4f}")
    print(f"PR-AUC Score:  {pr_auc:.4f}\n")
    print(classification_report(y_test, y_preds, target_names=['Legit', 'Fraud']))

    os.makedirs("models", exist_ok=True)
    model_path = "models/fraud_pipeline.joblib"
    joblib.dump({
        'model': clf,
        'scaler': scaler,
        'feature_names': list(X.columns)
    }, model_path)
    
    print(f"[*] Pipeline saved successfully at '{model_path}'")

if __name__ == "__main__":
    run_training_pipeline()