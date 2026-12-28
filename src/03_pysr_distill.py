"""Step 3: Pole-Free Two-Pass 1D PySR + Exact Branch-Level 2D GA2M PySR Distillation."""

import json
import os
import time
import warnings
from collections import defaultdict
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("PYTHON_JULIACALL_THREADS", "8")

import lightgbm as lgb
import numpy as np
import pandas as pd
import sympy as sp
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from pysr import PySRRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ART_DIR = ROOT / "artifacts"
RES_DIR = ROOT / "results"

SYMPY_UNARY_MAP = {
    "log1p_abs": lambda x: sp.log(1 + sp.Abs(x)),
    "sqrt_abs": lambda x: sp.sqrt(sp.Abs(x)),
    "relu": lambda x: sp.Max(0, x),
    "square": lambda x: x ** 2,
}

NP_FUNCS = {
    "tanh": np.tanh,
    "log": lambda x: np.log(np.maximum(np.abs(x), 1e-8)),
    "sqrt": lambda x: np.sqrt(np.maximum(x, 0.0)),
    "abs": np.abs,
    "Abs": np.abs,
    "Max": np.maximum,
    "Min": np.minimum,
    "sin": np.sin,
    "cos": np.cos,
}


def compute_oof_woe(tr_df, y_tr, folds_arr, te_df, cols, smoothing=10.0):
    prior = float(np.mean(y_tr))
    prior_logit = logit(prior)
    oof_woe = pd.DataFrame(index=tr_df.index)
    te_woe = pd.DataFrame(index=te_df.index)
    full_maps = {}
    for col in cols:
        oof_vals = np.zeros(len(tr_df), dtype=np.float64)
        for f_id in np.unique(folds_arr):
            m_tr, m_va = folds_arr != f_id, folds_arr == f_id
            stats = pd.DataFrame({"k": tr_df.loc[m_tr, col], "y": y_tr[m_tr]}).groupby("k")["y"].agg(["count", "sum"])
            p_s = (stats["sum"] + smoothing * prior) / (stats["count"] + smoothing)
            mp = (logit(np.clip(p_s, 1e-6, 1 - 1e-6)) - prior_logit).to_dict()
            oof_vals[m_va] = tr_df.loc[m_va, col].map(mp).fillna(0.0).values
        oof_woe[f"{col}_woe"] = oof_vals

        stats_f = pd.DataFrame({"k": tr_df[col], "y": y_tr}).groupby("k")["y"].agg(["count", "sum"])
        p_f = (stats_f["sum"] + smoothing * prior) / (stats_f["count"] + smoothing)
        mp_f = (logit(np.clip(p_f, 1e-6, 1 - 1e-6)) - prior_logit).to_dict()
        te_woe[f"{col}_woe"] = te_df[col].map(mp_f).fillna(0.0).values
        full_maps[col] = {str(k): float(v) for k, v in mp_f.items()}
    return oof_woe, te_woe, full_maps


def compile_sympy_expr(expr_sympy, var_names):
    syms = [sp.Symbol(v) for v in var_names]
    fn = sp.lambdify(syms, expr_sympy, modules=[NP_FUNCS, "numpy"])

    def _eval(df):
        args = [df[v].values.astype(np.float64) for v in var_names]
        with np.errstate(all="ignore"):
            res = fn(*args)
        if np.ndim(res) == 0:
            res = np.full(len(df), float(res), dtype=np.float64)
        return np.nan_to_num(np.asarray(res, dtype=np.float64), nan=0.0, posinf=1e3, neginf=-1e3)

    return _eval


def pick_best(model, max_complexity=26, min_complexity=3):
    eqs = model.equations_
    valid = eqs[(eqs["complexity"] >= min_complexity) & (eqs["complexity"] <= max_complexity)]
    return (valid if len(valid) > 0 else eqs).sort_values("loss").iloc[0]


def main():
    t0 = time.time()
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
    y = train["is_fraud"].astype(int).values
    folds = np.load(ART_DIR / "folds.npy")
    with open(ART_DIR / "gam_1d_shapes.json") as f:
        gam_shapes = json.load(f)

    dev_mask, hold_mask = folds != 4, folds == 4
    feature_cols = [c for c in train.columns if c not in ("id", "is_fraud")]
    num_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(train[c]) and not pd.api.types.is_bool_dtype(train[c])]
    bool_cols = [c for c in feature_cols if pd.api.types.is_bool_dtype(train[c])]
    cat_cols = [c for c in feature_cols if c not in num_cols and c not in bool_cols]

    dev_woe_tr, hold_woe_va, _ = compute_oof_woe(train.loc[dev_mask], y[dev_mask], folds[dev_mask], train.loc[hold_mask], cat_cols)
    oof_woe_5f, test_woe_5f, full_woe_maps = compute_oof_woe(train, y, folds, test, cat_cols)

    ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit(train[cat_cols])
    ohe_names = [f"cat_{n}" for n in ohe.get_feature_names_out(cat_cols)]

    def build_base(df, woe_df):
        out = pd.DataFrame(index=df.index)
        for c in num_cols + bool_cols:
            out[c] = df[c].astype(np.float64)
        for c in cat_cols:
            out[f"{c}_woe"] = woe_df[f"{c}_woe"].values
        mat = ohe.transform(df[cat_cols])
        for i, name in enumerate(ohe_names):
            out[name] = mat[:, i]
        return out

    X_dev_df = build_base(train.loc[dev_mask], dev_woe_tr)
    X_hold_df = build_base(train.loc[hold_mask], hold_woe_va)
    X_all_df = build_base(train, oof_woe_5f)
    X_test_df = build_base(test, test_woe_5f)

    # --- Stage 1: Pole-Free Two-Pass PySR 1D Distillation ---
    nonlinear_1d_cols = [
        "velocity_score", "merchant_risk_score", "customer_age",
        "hours_since_last_txn", "txn_count_last_24h", "amount_usd",
        "account_balance_usd", "card_age_months", "distance_from_home_km",
    ]
    pysr_1d_terms = []
    for col in nonlinear_1d_cols:
        grid_raw = np.array(gam_shapes[col]["grid"], dtype=np.float64)
        fx = np.array(gam_shapes[col]["fx"], dtype=np.float64)
        mu, sd = float(np.mean(X_dev_df[col].values)), float(np.std(X_dev_df[col].values)) + 1e-8
        grid_z = ((grid_raw - mu) / sd).reshape(-1, 1)
        z_sym, z_to_x = sp.Symbol("z"), (sp.Symbol(col) - mu) / sd

        sr1 = PySRRegressor(
            niterations=70, populations=20, population_size=45, maxsize=26,
            binary_operators=["+", "-", "*"],
            unary_operators=["relu(x) = max(x, zero(x))", "tanh", "log1p_abs(x) = log(1 + abs(x))", "sqrt_abs(x) = sqrt(abs(x))", "square"],
            extra_sympy_mappings=SYMPY_UNARY_MAP,
            nested_constraints={"tanh": {"tanh": 0, "square": 0}, "relu": {"relu": 1}, "log1p_abs": {"log1p_abs": 0, "square": 0}, "sqrt_abs": {"sqrt_abs": 0, "square": 0}, "square": {"square": 0, "tanh": 0}},
            parsimony=0.0002, parallelism="multithreading", random_state=42,
            progress=False, verbosity=0, temp_equation_file=True,
        )
        sr1.fit(grid_z, fx, variable_names=["z"])
        expr1_x = pick_best(sr1, 26)["sympy_format"].subs(z_sym, z_to_x)
        fn1 = compile_sympy_expr(expr1_x, [col])
        pred1 = fn1(pd.DataFrame({col: grid_raw}))
        r2_1 = 1.0 - np.mean((fx - pred1) ** 2) / max(np.var(fx), 1e-12)
        pysr_1d_terms.append((col, f"p1_{col}", expr1_x, fn1, r2_1))

        if col in nonlinear_1d_cols[:6] and r2_1 < 0.996:
            sr2 = PySRRegressor(
                niterations=60, populations=20, population_size=45, maxsize=24,
                binary_operators=["+", "-", "*"],
                unary_operators=["relu(x) = max(x, zero(x))", "tanh", "sin", "cos"],
                extra_sympy_mappings=SYMPY_UNARY_MAP,
                nested_constraints={"tanh": {"tanh": 0}, "sin": {"sin": 0, "cos": 0}, "cos": {"sin": 0, "cos": 0}},
                parsimony=0.0002, parallelism="multithreading", random_state=99,
                progress=False, verbosity=0, temp_equation_file=True,
            )
            sr2.fit(grid_z, fx - pred1, variable_names=["z"])
            expr2_x = pick_best(sr2, 24)["sympy_format"].subs(z_sym, z_to_x)
            fn2 = compile_sympy_expr(expr2_x, [col])
            pred2 = fn2(pd.DataFrame({col: grid_raw}))
            r2_2 = 1.0 - np.mean((fx - (pred1 + pred2)) ** 2) / max(np.var(fx), 1e-12)
            if r2_2 > r2_1 + 0.002:
                pysr_1d_terms.append((col, f"p2_{col}", expr2_x, fn2, r2_2))
        print(f"  1D PySR {col:<22} R2={pysr_1d_terms[-1][4]:.4f}")

    # --- Stage 2 & 3: Exact Branch-Level 2D GA2M Extraction + Pole-Free 2D PySR ---
    X_lgb = train[feature_cols].copy()
    for c in bool_cols:
        X_lgb[c] = X_lgb[c].astype(np.int8)
    for c in cat_cols:
        X_lgb[c] = X_lgb[c].astype("category")

    d2_models = []
    for f_id in range(4):
        tr_idx, va_idx = (folds != f_id) & dev_mask, folds == f_id
        m = lgb.LGBMClassifier(
            n_estimators=2500, learning_rate=0.05, max_depth=2, num_leaves=4,
            colsample_bytree=0.8, subsample=0.8, subsample_freq=1, min_child_samples=50,
            reg_lambda=1.0, random_state=300 + f_id, n_jobs=-1, verbose=-1,
        )
        m.fit(X_lgb.iloc[tr_idx], y[tr_idx], eval_set=[(X_lgb.iloc[va_idx], y[va_idx])], callbacks=[lgb.early_stopping(80, verbose=False)])
        d2_models.append(m)

    rng = np.random.RandomState(42)
    dev_df_raw = train.loc[dev_mask].reset_index(drop=True)
    dev_X_num = X_dev_df.reset_index(drop=True)
    y_dev = y[dev_mask]
    sub_idx = np.concatenate([np.where(y_dev == 1)[0], rng.choice(np.where(y_dev == 0)[0], 15000, replace=False)])
    rng.shuffle(sub_idx)
    sub_raw = dev_df_raw.iloc[sub_idx].reset_index(drop=True)
    sub_num = dev_X_num.iloc[sub_idx].reset_index(drop=True)

    raw_vals = {c: sub_raw[c].values.astype(np.float64) for c in feature_cols if c not in cat_cols}
    cat_codes = {c: pd.Categorical(sub_raw[c], categories=X_lgb[c].cat.categories).codes for c in cat_cols}

    def split_mask(node):
        feat = feature_cols[node["split_feature"]]
        if node.get("decision_type") == "==":
            return np.isin(cat_codes[feat], [int(x) for x in str(node["threshold"]).split("||")])
        return raw_vals[feat] <= float(node["threshold"])

    pair_surf_sum = defaultdict(lambda: np.zeros(len(sub_raw), dtype=np.float64))
    pair_cnt = defaultdict(int)
    for m in d2_models:
        for t_info in m.booster_.dump_model()["tree_info"]:
            root = t_info["tree_structure"]
            if "split_feature" not in root:
                continue
            f0, m0 = feature_cols[root["split_feature"]], split_mask(root)
            for is_left, child in [(True, root["left_child"]), (False, root["right_child"])]:
                if "split_feature" not in child:
                    continue
                f1 = feature_cols[child["split_feature"]]
                if f1 == f0:
                    continue
                bm, m1 = (m0 if is_left else ~m0), split_mask(child)
                contrib = np.where(bm, np.where(m1, child["left_child"]["leaf_value"], child["right_child"]["leaf_value"]), 0.0) / len(d2_models)
                pair = tuple(sorted((f0, f1)))
                pair_surf_sum[pair] += contrib
                pair_cnt[pair] += 1

    pair_surfaces = []
    for (f1, f2), surf in pair_surf_sum.items():
        if pair_cnt[(f1, f2)] < 15:
            continue
        v1_key, v2_key = (f"{f1}_woe" if f1 in cat_cols else f1), (f"{f2}_woe" if f2 in cat_cols else f2)
        b1 = sub_raw[f1] if (f1 in cat_cols or sub_raw[f1].nunique() <= 15) else pd.qcut(sub_raw[f1], 14, duplicates="drop")
        b2 = sub_raw[f2] if (f2 in cat_cols or sub_raw[f2].nunique() <= 15) else pd.qcut(sub_raw[f2], 14, duplicates="drop")
        inter = surf - surf.mean()
        for _ in range(4):
            inter -= pd.Series(inter).groupby(b1, observed=False).transform("mean").values
            inter -= pd.Series(inter).groupby(b2, observed=False).transform("mean").values
        pair_surfaces.append((float(np.std(inter)), f1, f2, v1_key, v2_key, inter))
    pair_surfaces.sort(reverse=True)

    pysr_2d_terms = []
    for rank, (_, f1, f2, v1_key, v2_key, inter_y) in enumerate(pair_surfaces[:25]):
        mu1, sd1 = float(np.mean(X_dev_df[v1_key].values)), float(np.std(X_dev_df[v1_key].values)) + 1e-8
        mu2, sd2 = float(np.mean(X_dev_df[v2_key].values)), float(np.std(X_dev_df[v2_key].values)) + 1e-8
        g_df = pd.DataFrame({"x1": sub_num[v1_key].values, "x2": sub_num[v2_key].values, "y": inter_y})
        b1 = g_df["x1"] if g_df["x1"].nunique() <= 20 else pd.qcut(g_df["x1"], 20, duplicates="drop")
        b2 = g_df["x2"] if g_df["x2"].nunique() <= 20 else pd.qcut(g_df["x2"], 20, duplicates="drop")
        agg = g_df.groupby([b1, b2], observed=False).agg(x1=("x1", "mean"), x2=("x2", "mean"), y=("y", "mean"), w=("y", "size")).dropna()
        Z_grid = np.column_stack([(agg["x1"].values - mu1) / sd1, (agg["x2"].values - mu2) / sd2]).astype(np.float64)
        w_grid = agg["w"].values.astype(np.float64) / np.mean(agg["w"].values)

        sr2d = PySRRegressor(
            niterations=55, populations=18, population_size=40, maxsize=22,
            binary_operators=["+", "-", "*"],
            unary_operators=["relu(x) = max(x, zero(x))", "tanh", "log1p_abs(x) = log(1 + abs(x))", "square"],
            extra_sympy_mappings=SYMPY_UNARY_MAP,
            nested_constraints={"tanh": {"tanh": 0, "square": 0}, "log1p_abs": {"log1p_abs": 0, "square": 0}, "square": {"square": 0, "tanh": 0}, "relu": {"relu": 1}},
            parsimony=0.0002, parallelism="multithreading", random_state=42 + rank,
            progress=False, verbosity=0, temp_equation_file=True,
        )
        sr2d.fit(Z_grid, agg["y"].values.astype(np.float64), weights=w_grid, variable_names=["z1", "z2"])
        expr_z = pick_best(sr2d, 22)["sympy_format"]
        expr_named = expr_z.subs({sp.Symbol("z1"): (sp.Symbol(v1_key) - mu1) / sd1, sp.Symbol("z2"): (sp.Symbol(v2_key) - mu2) / sd2})
        fn2d = compile_sympy_expr(expr_named, [v1_key, v2_key])
        r2_i = 1.0 - np.mean((inter_y - fn2d(sub_num)) ** 2) / max(np.var(inter_y), 1e-12)
        if r2_i > 0.15:
            pysr_2d_terms.append((f"pysr2d_{v1_key}__x__{v2_key}", v1_key, v2_key, expr_named, fn2d, r2_i, str(expr_z)))
        print(f"  2D PySR [{rank+1:2d}/25] {v1_key:<24} x {v2_key:<24} R2={r2_i:+.4f}")

    # --- Stage 4: Assemble Pure Symbolic Matrix & 5-Fold Stratified CV ---
    def build_sym(base_df):
        cols = {c: base_df[c].values for c in base_df.columns}
        for _, tag, _, fn, _ in pysr_1d_terms:
            cols[f"pysr1d_{tag}"] = fn(base_df)
        for name, _, _, _, fn2d, _, _ in pysr_2d_terms:
            cols[name] = fn2d(base_df)
        return pd.DataFrame(cols, index=base_df.index)

    Xsym_all, Xsym_test = build_sym(X_all_df), build_sym(X_test_df)
    oof_sym, test_sym = np.zeros(len(train)), np.zeros(len(test))
    for f_id in range(5):
        m_tr, m_va = folds != f_id, folds == f_id
        sc = StandardScaler()
        clf = LogisticRegression(C=0.1, max_iter=1000)
        clf.fit(sc.fit_transform(Xsym_all.iloc[m_tr]), y[m_tr])
        oof_sym[m_va] = clf.predict_proba(sc.transform(Xsym_all.iloc[m_va]))[:, 1]
        test_sym += clf.predict_proba(sc.transform(Xsym_test))[:, 1] / 5.0

    print(f"\n>>> Pure PySR V3 5-Fold OOF AUC={roc_auc_score(y, oof_sym):.6f}, LogLoss={log_loss(y, oof_sym):.6f} ({time.time()-t0:.1f}s)")
    sc_f = StandardScaler()
    clf_f = LogisticRegression(C=0.1, max_iter=1000).fit(sc_f.fit_transform(Xsym_all), y)
    w_raw = clf_f.coef_[0] / sc_f.scale_
    b_raw = float(clf_f.intercept_[0] - np.sum(clf_f.coef_[0] * sc_f.mean_ / sc_f.scale_))

    spec = {
        "intercept": b_raw,
        "feature_order": list(Xsym_all.columns),
        "weights_raw": [float(v) for v in w_raw],
        "num_cols": num_cols,
        "bool_cols": bool_cols,
        "cat_cols": cat_cols,
        "woe_maps": full_woe_maps,
        "ohe_categories": {c: list(cats) for c, cats in zip(cat_cols, ohe.categories_)},
        "pysr_1d_equations": [{"col": c, "tag": t, "equation": str(e), "r2": float(r)} for c, t, e, _, r in pysr_1d_terms],
        "pysr_2d_equations": [{"name": n, "v1": v1, "v2": v2, "equation": str(e), "equation_std": ez, "r2": float(r)} for n, v1, v2, e, _, r, ez in pysr_2d_terms],
    }
    with open(RES_DIR / "pysr_v3_spec.json", "w") as f:
        json.dump(spec, f, indent=2)

    sub = sample_sub.copy()
    sub["is_fraud"] = test_sym
    sub.to_csv(ROOT / "submission_pysr.csv", index=False)
    print(f"Saved {RES_DIR / 'pysr_v3_spec.json'} and {ROOT / 'submission_pysr.csv'}")


if __name__ == "__main__":
    main()
