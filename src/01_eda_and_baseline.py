"""Step 1: Stratified 5-Fold Split + Logistic Regression & LightGBM Baselines."""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ART_DIR = ROOT / "artifacts"
RES_DIR = ROOT / "results"
ART_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)


def main():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    y = train["is_fraud"].astype(int).values

    feature_cols = [c for c in train.columns if c not in ("id", "is_fraud")]
    num_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(train[c]) and not pd.api.types.is_bool_dtype(train[c])]
    bool_cols = [c for c in feature_cols if pd.api.types.is_bool_dtype(train[c])]
    cat_cols = [c for c in feature_cols if c not in num_cols and c not in bool_cols]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = np.zeros(len(train), dtype=int)
    for fold, (_, val_idx) in enumerate(skf.split(train, y)):
        folds[val_idx] = fold
    np.save(ART_DIR / "folds.npy", folds)

    # 1. Logistic Regression Baseline
    X_lr = train[feature_cols].copy()
    for c in bool_cols:
        X_lr[c] = X_lr[c].astype(float)
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols + bool_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    oof_lr = np.zeros(len(train))
    for fold in range(5):
        tr_idx, va_idx = folds != fold, folds == fold
        pipe = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=500, C=1.0))])
        pipe.fit(X_lr.iloc[tr_idx], y[tr_idx])
        oof_lr[va_idx] = pipe.predict_proba(X_lr.iloc[va_idx])[:, 1]
    lr_auc = float(roc_auc_score(y, oof_lr))
    print(f"5-Fold OOF Logistic Regression : AUC={lr_auc:.6f}, LogLoss={log_loss(y, oof_lr):.6f}")

    # 2. Default 31-Leaf LightGBM Baseline
    X_lgb = train[feature_cols].copy()
    X_test_lgb = test[feature_cols].copy()
    for c in bool_cols:
        X_lgb[c] = X_lgb[c].astype(np.int8)
        X_test_lgb[c] = X_test_lgb[c].astype(np.int8)
    for c in cat_cols:
        X_lgb[c] = X_lgb[c].astype("category")
        X_test_lgb[c] = X_test_lgb[c].astype("category")

    oof_lgb = np.zeros(len(train))
    test_lgb = np.zeros(len(test))
    for fold in range(5):
        tr_idx, va_idx = folds != fold, folds == fold
        model = lgb.LGBMClassifier(
            n_estimators=1500, learning_rate=0.05, num_leaves=31,
            subsample_for_bin=200000, colsample_bytree=0.8, subsample=0.8,
            subsample_freq=1, min_child_samples=50,
            random_state=42 + fold, n_jobs=-1, verbose=-1,
        )
        model.fit(
            X_lgb.iloc[tr_idx], y[tr_idx],
            eval_set=[(X_lgb.iloc[va_idx], y[va_idx])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        oof_lgb[va_idx] = model.predict_proba(X_lgb.iloc[va_idx])[:, 1]
        test_lgb += model.predict_proba(X_test_lgb)[:, 1] / 5.0
    lgb_auc = float(roc_auc_score(y, oof_lgb))
    print(f"5-Fold OOF LightGBM (31 leaves): AUC={lgb_auc:.6f}, LogLoss={log_loss(y, oof_lgb):.6f}")

    np.save(ART_DIR / "oof_lr.npy", oof_lr)
    np.save(ART_DIR / "oof_lgb.npy", oof_lgb)
    np.save(ART_DIR / "test_lgb.npy", test_lgb)
    with open(RES_DIR / "baseline_metrics.json", "w") as f:
        json.dump({"lr_oof_auc": lr_auc, "lgb_oof_auc": lgb_auc}, f, indent=2)


if __name__ == "__main__":
    main()
