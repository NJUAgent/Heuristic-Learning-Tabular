"""
Step 5: TabPFN-4 (`v4_default`) Benchmark on Kaggle S6E11 via Prior Labs API.

Requires:
    pip install tabpfn-client>=0.11.2
    export TABPFN_TOKEN="<your-prior-labs-api-key>"

Usage:
    python src/05_tabpfn4_benchmark.py
"""

import json
import os
import time
from pathlib import Path

os.environ.setdefault("TABPFN_CLIENT_ASYNC_POLL_TIMEOUT", "1800")

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score, roc_curve
from tabpfn_client import TabPFNClassifier, set_access_token

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ART_DIR = ROOT / "artifacts"
RES_DIR = ROOT / "results"


def eval_metrics(y_true, p):
    fpr, tpr, _ = roc_curve(y_true, p)
    return {
        "roc_auc": float(roc_auc_score(y_true, p)),
        "pr_auc": float(average_precision_score(y_true, p)),
        "logloss": float(log_loss(y_true, np.clip(p, 1e-7, 1 - 1e-7))),
        "brier": float(brier_score_loss(y_true, p)),
        "ks": float(np.max(tpr - fpr)),
    }


def main():
    token = os.environ.get("TABPFN_TOKEN")
    if not token:
        raise RuntimeError("Please set TABPFN_TOKEN environment variable (from https://platform.priorlabs.ai/account/api-keys).")
    set_access_token(token)

    t0 = time.time()
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
    folds = np.load(ART_DIR / "folds.npy")

    feature_cols = [c for c in train.columns if c not in ("id", "is_fraud")]
    y = train["is_fraud"].astype(int).values
    cat_cols = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]

    X_train = train[feature_cols].copy()
    X_test = test[feature_cols].copy()
    for c in feature_cols:
        if pd.api.types.is_bool_dtype(X_train[c]):
            X_train[c] = X_train[c].astype(np.int8)
            X_test[c] = X_test[c].astype(np.int8)
    for c in cat_cols:
        X_train[c] = X_train[c].astype(str)
        X_test[c] = X_test[c].astype(str)
    cat_indices = [feature_cols.index(c) for c in cat_cols]

    # 1. Holdout Fold 4 evaluation (559,968 train -> 139,992 val)
    dev_mask, hold_mask = folds != 4, folds == 4
    clf_val = TabPFNClassifier(model_path="v4_default", categorical_features_indices=cat_indices, random_state=42)
    clf_val.fit(X_train.iloc[dev_mask], y[dev_mask])
    hold_proba = clf_val.predict_proba(X_train.iloc[hold_mask])[:, 1]
    m_pfn4 = eval_metrics(y[hold_mask], hold_proba)
    print(f"TabPFN-4 Holdout Fold 4: AUC={m_pfn4['roc_auc']:.6f} | PR-AUC={m_pfn4['pr_auc']:.5f} | LogLoss={m_pfn4['logloss']:.6f} | KS={m_pfn4['ks']:.4f}")

    # 2. Full-data fit (699,960 train) -> test prediction (299,984 test)
    clf_full = TabPFNClassifier(model_path="v4_default", categorical_features_indices=cat_indices, random_state=42)
    clf_full.fit(X_train, y)
    test_proba = clf_full.predict_proba(X_test)[:, 1]

    sub = sample_sub.copy()
    sub["is_fraud"] = test_proba
    out_path = ROOT / "submission_tabpfn4.csv"
    sub.to_csv(out_path, index=False)
    print(f"Saved {out_path} ({len(sub):,} rows, mean={test_proba.mean():.6f}) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
