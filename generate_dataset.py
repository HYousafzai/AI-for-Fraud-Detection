import os
import numpy as np
import pandas as pd

def make_dataset(n_samples=40000, fraud_pct=0.012, save_path="data/raw_transactions.csv"):
    np.random.seed(42)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    n_fraud = int(n_samples * fraud_pct)
    n_clean = n_samples - n_fraud
    
    # Clean/Legit transaction patterns
    clean_amounts = np.random.exponential(scale=45.0, size=n_clean) + 2.50
    clean_time = np.sort(np.random.uniform(0, 86400, size=n_clean))  # 24hr span
    clean_velocity = np.random.poisson(lam=1.2, size=n_clean)      # 1-2 txns/hr normal
    clean_dev = np.random.normal(loc=1.0, scale=0.3, size=n_clean)  # normal spend ratio
    v1_clean = np.random.normal(0, 1.0, size=n_clean)
    v2_clean = np.random.normal(0, 1.0, size=n_clean)

    # Fraudulent transaction patterns (anomalous behavior)
    fraud_amounts = np.random.uniform(150.0, 2800.0, size=n_fraud)
    fraud_time = np.random.choice(clean_time, size=n_fraud) + np.random.uniform(-30, 30, size=n_fraud)
    fraud_velocity = np.random.poisson(lam=6.5, size=n_fraud)       # card testing / rapid purchases
    fraud_dev = np.random.normal(loc=4.5, scale=1.5, size=n_fraud)   # 4x higher than usual spend
    v1_fraud = np.random.normal(-3.2, 1.2, size=n_fraud)
    v2_fraud = np.random.normal(2.8, 1.1, size=n_fraud)

    # Combine into dataframes
    df_clean = pd.DataFrame({
        'timestamp': clean_time,
        'amount': clean_amounts,
        'txn_velocity_1h': clean_velocity,
        'spend_to_avg_ratio': clean_dev,
        'v1_feature': v1_clean,
        'v2_feature': v2_clean,
        'is_fraud': 0
    })

    df_fraud = pd.DataFrame({
        'timestamp': fraud_time,
        'amount': fraud_amounts,
        'txn_velocity_1h': fraud_velocity,
        'spend_to_avg_ratio': fraud_dev,
        'v1_feature': v1_fraud,
        'v2_feature': v2_fraud,
        'is_fraud': 1
    })

    # Shuffle dataset
    df = pd.concat([df_clean, df_fraud], axis=0).sample(frac=1.0, random_state=42).reset_index(drop=True)
    df.to_csv(save_path, index=False)
    
    print(f"[*] Generated dataset with {len(df)} rows.")
    print(f"[*] Fraud count: {n_fraud} ({fraud_pct*100:.2f}% of total dataset)")
    print(f"[*] File saved to: {save_path}")

if __name__ == "__main__":
    make_dataset()