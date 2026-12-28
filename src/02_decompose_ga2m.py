"""Step 2: Decompose 1D Nonlinear (GAM) vs 2D Interaction (GA2M) Signal on Leak-Free Dev Folds 0..3."""

import json
from collections import defaultdict
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ART_DIR = ROOT / "artifacts"


def main():
    train = pd.read_csv(DATA_DIR / "train.csv")
    y = train["is_fraud"].astype(int).values
    folds = np.load(ART_DIR / "folds.npy")

    feature_cols = [c for c in train.columns if c not in ("id", "is_fraud")]
    num_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(train[c]) and not pd.api.types.is_bool_dtype(train[c])]
    bool_cols = [c for c in feature_cols if pd.api.types.is_bool_dtype(train[c])]
    cat_cols = [c for c in feature_cols if c not in num_cols and c not in bool_cols]

    X_lgb = train[feature_cols].copy()
    for c in bool_cols:
        X_lgb[c] = X_lgb[c].astype(np.int8)
    for c in cat_cols:
        X_lgb[c] = X_lgb[c].astype("category")

    # Compare depth=1 (1D additive) vs depth=2 (pairwise GA2M) on 5-fold CV
    oof_gam = np.zeros(len(train))
    oof_d2 = np.zeros(len(train))
    for fold in range(5):
        tr_idx, va_idx = folds != fold, folds == fold
        for depth, leaves, oof_arr in [(1, 2, oof_gam), (2, 4, oof_d2)]:
            m = lgb.LGBMClassifier(
                n_estimators=2000, learning_rate=0.05, max_depth=depth, num_leaves=leaves,
                colsample_bytree=0.8, subsample=0.8, subsample_freq=1, min_child_samples=50,
                reg_lambda=1.0, random_state=42 + fold, n_jobs=-1, verbose=-1,
            )
            m.fit(
                X_lgb.iloc[tr_idx], y[tr_idx],
                eval_set=[(X_lgb.iloc[va_idx], y[va_idx])],
                callbacks=[lgb.early_stopping(60, verbose=False)],
            )
            oof_arr[va_idx] = m.predict_proba(X_lgb.iloc[va_idx])[:, 1]

    print(f"5-Fold OOF Depth=1 GAM  AUC: {roc_auc_score(y, oof_gam):.6f}")
    print(f"5-Fold OOF Depth=2 GA2M AUC: {roc_auc_score(y, oof_d2):.6f}")

    # Strictly leak-free 1D shape extraction using ONLY dev folds 0..3 (Fold 4 untouched!)
    dev_mask = folds != 4
    hold_mask = folds == 4
    m_gam = lgb.LGBMClassifier(
        n_estimators=2500, learning_rate=0.05, max_depth=1, num_leaves=2,
        colsample_bytree=0.8, subsample=0.8, subsample_freq=1, min_child_samples=50,
        reg_lambda=1.0, random_state=42, n_jobs=-1, verbose=-1,
    )
    m_gam.fit(
        X_lgb.iloc[folds < 3], y[folds < 3],
        eval_set=[(X_lgb.iloc[folds == 3], y[folds == 3])],
        callbacks=[lgb.early_stopping(80, verbose=False)],
    )
    print(f"Leak-free Dev GAM Holdout Fold-4 AUC: {roc_auc_score(y[hold_mask], m_gam.predict_proba(X_lgb.iloc[hold_mask])[:, 1]):.6f}")

    dump_gam = m_gam.booster_.dump_model()
    feat_trees = defaultdict(list)
    for t in dump_gam["tree_info"]:
        s = t["tree_structure"]
        if "split_feature" in s:
            feat_trees[feature_cols[s["split_feature"]]].append(s)

    shape_data = {}
    for col in num_cols:
        trees = feat_trees.get(col, [])
        if not trees:
            continue
        dev_vals = train.loc[dev_mask, col].values
        grid = np.sort(np.unique(dev_vals)).astype(float) if len(np.unique(dev_vals)) <= 50 else np.unique(np.quantile(dev_vals, np.linspace(0.001, 0.999, 400)))
        fx = np.zeros_like(grid, dtype=float)
        for s in trees:
            fx += np.where(grid <= s["threshold"], s["left_child"]["leaf_value"], s["right_child"]["leaf_value"])
        fx -= fx.mean()
        emp = np.interp(dev_vals, grid, fx)
        slope, intercept = np.polyfit(dev_vals, emp, 1)
        shape_data[col] = {
            "grid": grid.tolist(),
            "fx": fx.tolist(),
            "std": float(np.std(emp)),
            "nonlin_std": float(np.std(emp - (slope * dev_vals + intercept))),
        }

    with open(ART_DIR / "gam_1d_shapes.json", "w") as f:
        json.dump(shape_data, f)
    print(f"Saved leak-free 1D shapes to {ART_DIR / 'gam_1d_shapes.json'}")


if __name__ == "__main__":
    main()
