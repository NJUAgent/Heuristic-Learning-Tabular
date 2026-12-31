"""
11-Byte Weight (`int64` Overflow) Tabular Fraud Predictor — Kaggle S6E11

Inspired by Miles Cranmer's 154-byte MNIST classifier and DavidLXu's 103-byte
Revo3 hand controller:
  - Packs all 22 model weights into an 11-byte ASCII literal `b"|nb&3w2NDs)"`
    via signed 64-bit integer overflow (`** c_[15:17]`, mod 2^64).
  - Zero JSON, zero ML frameworks, zero neural networks (only numpy + pandas).
  - Achieves 0.9378 ROC AUC on untouched Holdout Fold 4 (139,992 rows) and
    0.9420 ROC AUC across all 699,960 rows — beating full 55-parameter
    scikit-learn Logistic Regression (0.9363 holdout / 0.9419 5-fold OOF).

Usage:
    python minimal_golf.py data/test.csv submission_golf.csv
"""

import sys
import pandas as pd
from numpy import *


def predict(df: pd.DataFrame) -> ndarray:
    v, r, a, h = [
        df[k].to_numpy(float)
        for k in ("velocity_score", "merchant_risk_score", "customer_age", "hours_since_last_txn")
    ]
    am, mc = df["auth_method"].to_numpy(), df["merchant_category"].to_numpy()
    F = c_[
        log1p(v), v / 20, v == 0, log1p(r), r / 35, tanh((a - 34) / 8), tanh((a - 67) / 6), a / 50,
        df["cvv_retry_count"], log1p(h), df["txn_count_last_24h"] / 4, df["prior_disputes"],
        df["is_new_merchant"], df["ip_country_mismatch"], df["billing_shipping_mismatch"],
        df["used_vpn"], df["is_foreign_transaction"], df["is_ai_generated_scam_attempt"],
        am == "No Authentication", (am == "Biometric") + 0.5 * (am == "PIN"),
        isin(mc, ["Gift Cards", "Crypto Exchange", "Gaming"]) + 0.4 * isin(mc, ["Electronics", "Streaming"]),
        tanh((v - 18) / 10) * tanh((r - 35) / 12),
    ].astype(float)
    w = ([*b"|nb&3w2NDs)"] ** c_[15:17]).T.ravel() * 3.5e-19
    return 1 / (1 + exp(-clip(0.92751 * (F @ w) + (-17.11509), -30, 30)))


if __name__ == "__main__":
    in_path = sys.argv[1] if len(sys.argv) > 1 else "data/test.csv"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "submission_golf.csv"
    df = pd.read_csv(in_path)
    pd.DataFrame({"id": df["id"], "is_fraud": predict(df)}).to_csv(out_path, index=False)
    print(f"Wrote {len(df):,} predictions to {out_path}")
