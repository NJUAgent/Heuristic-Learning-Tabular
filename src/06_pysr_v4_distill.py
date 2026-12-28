"""
06_pysr_v4_distill.py — Route A: Zero-Tree, Zero-Neural-Network PySR-V4
TabPFN-4 Soft-KL Distilled Exact-Discrete + Fisher-PySR Symbolic Architecture
for Kaggle Playground Series S6E11 (Credit Card Fraud Prediction — ROC AUC).

Key Results on Untouched Holdout Fold 4 (139,992 rows):
  - Same architecture trained on hard binary y only (gamma=0.00): 0.939616 ROC AUC
  - Distilled with TabPFN-4 Soft-KL (gamma=0.75, ZERO trees/NNs): 0.943881 ROC AUC
    (+0.004265 pure KD lift, +0.003013 over LightGBM-31, +0.002407 over PySR-V3,
     +0.000728 over 4-fold GA2M, closing 78.0% of the gap to TabPFN-4 at 0.944559!)
  - Inference speed on all 299,984 test rows: 0.14s pure matrix-vector product.
  - 0.90*TabPFN-4 + 0.10*PySR-V4 blend: 0.944565 ROC AUC / 0.51350 PR-AUC / 0.045686 LL.

Usage:
  # Default: uses the 26 Fisher-PySR equations recorded in results/pysr_v4_summary.json
  python src/06_pysr_v4_distill.py

  # Optional: re-discover symbolic residual equations from scratch via Julia/PySR
  python src/06_pysr_v4_distill.py --discover-pysr
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sympy as sp
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
WORK_DIR = ROOT / "work"

EXACT_1D_COLS = [
    "customer_age", "card_age_months", "velocity_score", "merchant_risk_score",
    "txn_count_last_24h", "time_of_day_hour", "day_of_week", "cvv_retry_count",
    "prior_disputes", "merchant_category", "card_type", "auth_method",
    "channel", "device_type",
    "is_foreign_transaction", "is_new_merchant", "used_vpn",
    "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt",
]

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


def metrics_dict(y_true, probs):
    fpr, tpr, _ = roc_curve(y_true, probs)
    return {
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "logloss": float(log_loss(y_true, np.clip(probs, 1e-7, 1 - 1e-7))),
        "brier": float(brier_score_loss(y_true, probs)),
        "ks": float(np.max(tpr - fpr)),
    }


def fit_soft_kl_split_lbfgs(X_sp, X_dn, q_tr, l2_sp, l2_dn, maxiter=450, w0=None):
    """Exact convex soft-label cross-entropy + per-feature diagonal L2 via L-BFGS-B.

    Separates sparse exact-discrete OHE (X_sp) from dense float64 symbolic features
    (X_dn) so BLAS handles dense matrix-vector products (~20x faster than CSR).
    """
    n, d_sp = X_sp.shape
    d_dn = 0 if X_dn is None else X_dn.shape[1]
    d_tot = d_sp + d_dn

    l2_sp_arr = np.full(d_sp, float(l2_sp), dtype=np.float64) if np.ndim(l2_sp) == 0 else np.asarray(l2_sp, dtype=np.float64)
    if d_dn > 0:
        l2_dn_arr = np.full(d_dn, float(l2_dn), dtype=np.float64) if np.ndim(l2_dn) == 0 else np.asarray(l2_dn, dtype=np.float64)
        l2_all = np.concatenate([l2_sp_arr, l2_dn_arr])
        X_dn_c = np.ascontiguousarray(X_dn, dtype=np.float64)
    else:
        l2_all = l2_sp_arr
        X_dn_c = None

    if w0 is None:
        w_init = np.zeros(d_tot + 1, dtype=np.float64)
        w_init[-1] = logit(np.clip(q_tr.mean(), 1e-5, 1 - 1e-5))
    else:
        w_init = w0.copy()

    inv_n = 1.0 / n
    l2_over_n = l2_all * inv_n

    def fun_grad(params):
        w_sp = params[:d_sp]
        b = params[-1]
        z = X_sp @ w_sp + b
        if d_dn > 0:
            w_dn = params[d_sp:d_tot]
            z += X_dn_c @ w_dn
        w_all = params[:d_tot]
        loss = float(np.mean(np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0.0) - q_tr * z))
        loss += 0.5 * float(np.dot(l2_over_n * w_all, w_all))
        diff = (expit(z) - q_tr) * inv_n
        grad_sp = np.asarray(X_sp.T @ diff).ravel() + l2_over_n[:d_sp] * w_sp
        grad_b = float(np.sum(diff))
        if d_dn > 0:
            grad_dn = (X_dn_c.T @ diff) + l2_over_n[d_sp:] * w_dn
            return loss, np.concatenate([grad_sp, grad_dn, [grad_b]])
        return loss, np.append(grad_sp, grad_b)

    res = minimize(
        fun_grad, w_init, jac=True, method="L-BFGS-B",
        options={"maxiter": maxiter, "ftol": 1e-11, "gtol": 1e-7},
    )
    w_sp = res.x[:d_sp]
    w_dn = res.x[d_sp:d_tot] if d_dn > 0 else None
    return w_sp, w_dn, float(res.x[-1]), res.nit


class PySRV4Encoder:
    """Strictly leak-free encoder for exact 1D discrete values + within-category anomalies."""

    def __init__(self, freq_min_count=8):
        self.freq_min_count = freq_min_count

    def fit(self, df: pd.DataFrame):
        self.q_edges = {}
        for col, nb, name in [
            ("amount_usd", 60, "amt_q60"),
            ("hours_since_last_txn", 60, "hrs_q60"),
            ("account_balance_usd", 50, "bal_q50"),
            ("distance_from_home_km", 40, "dist_q40"),
        ]:
            edges = np.unique(np.quantile(df[col].values, np.linspace(0, 1, nb + 1)))
            self.q_edges[name] = (col, edges[1:-1])

        # Within-category amount & merchant_risk statistics + quantile edges
        self.mcat_amt_stats = {}
        self.mcat_mrisk_stats = {}
        self.mcat_amt_q20 = {}
        self.mcat_mrisk_q15 = {}
        self.mcat_list = sorted(df["merchant_category"].unique().tolist())
        log_amt = np.log1p(np.maximum(df["amount_usd"].values, 0.0))
        for cat, grp_idx in df.groupby("merchant_category").groups.items():
            la = log_amt[df.index.get_indexer(grp_idx)]
            mr = df.loc[grp_idx, "merchant_risk_score"].values
            self.mcat_amt_stats[cat] = (float(la.mean()), float(la.std()) + 1e-6)
            self.mcat_mrisk_stats[cat] = (float(mr.mean()), float(mr.std()) + 1e-6)
            self.mcat_amt_q20[cat] = np.unique(np.quantile(la, np.linspace(0, 1, 21)))[1:-1]
            self.mcat_mrisk_q15[cat] = np.unique(np.quantile(mr, np.linspace(0, 1, 16)))[1:-1]

        self.txn_vel_stats = {}
        for k, grp in df.groupby("txn_count_last_24h")["velocity_score"]:
            self.txn_vel_stats[int(k)] = (float(grp.mean()), float(grp.std()) + 1e-6)

        self.freq_maps = {}
        self.freq_sets = {}
        for c in [
            "customer_age", "velocity_score", "merchant_risk_score", "amount_usd",
            "hours_since_last_txn", "account_balance_usd", "distance_from_home_km", "card_age_months",
        ]:
            vc = df[c].value_counts()
            self.freq_maps[c] = vc.to_dict()
            if c in ("amount_usd", "hours_since_last_txn", "account_balance_usd", "distance_from_home_km"):
                self.freq_sets[c] = set(vc[vc >= self.freq_min_count].index)

        codes, cont = self._raw_codes_and_cont(df)
        self.cont_cols = list(cont.columns)
        self.cont_scaler = StandardScaler().fit(cont.values)

        self.l1_core_cols = EXACT_1D_COLS + [
            "vel_int", "mrisk_int", "amt_q60", "hrs_q60", "bal_q50", "dist_q40",
            "amt_in_mcat_q20", "mrisk_in_mcat_q15",
        ]
        self.l1_freq_cols = [
            "amount_usd_freqval", "hours_since_last_txn_freqval",
            "account_balance_usd_freqval", "distance_from_home_km_freqval",
        ]
        self.ohe1_core = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float64).fit(codes[self.l1_core_cols])
        self.ohe1_freq = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float64).fit(codes[self.l1_freq_cols])
        return self

    def _raw_codes_and_cont(self, df: pd.DataFrame):
        codes = pd.DataFrame(index=df.index)
        for c in EXACT_1D_COLS:
            codes[c] = df[c].astype(str)
        codes["vel_int"] = np.floor(df["velocity_score"]).astype(int).astype(str)
        codes["mrisk_int"] = np.floor(df["merchant_risk_score"]).astype(int).astype(str)
        for name, (col, inner_edges) in self.q_edges.items():
            codes[name] = np.digitize(df[col].values, inner_edges).astype(np.int32).astype(str)

        log_amt = np.log1p(np.maximum(df["amount_usd"].values, 0.0))
        mr_vals = df["merchant_risk_score"].values
        mcat_vals = df["merchant_category"].values

        amt_z_mcat = np.zeros(len(df), dtype=np.float64)
        mrisk_z_mcat = np.zeros(len(df), dtype=np.float64)
        amt_q20_c = np.zeros(len(df), dtype=np.int32)
        mrisk_q15_c = np.zeros(len(df), dtype=np.int32)

        for cat, (mu_a, sd_a) in self.mcat_amt_stats.items():
            mask = mcat_vals == cat
            if not np.any(mask):
                continue
            la = log_amt[mask]
            mr = mr_vals[mask]
            mu_m, sd_m = self.mcat_mrisk_stats[cat]
            amt_z_mcat[mask] = (la - mu_a) / sd_a
            mrisk_z_mcat[mask] = (mr - mu_m) / sd_m
            amt_q20_c[mask] = np.digitize(la, self.mcat_amt_q20[cat])
            mrisk_q15_c[mask] = np.digitize(mr, self.mcat_mrisk_q15[cat])

        codes["amt_in_mcat_q20"] = amt_q20_c.astype(str)
        codes["mrisk_in_mcat_q15"] = mrisk_q15_c.astype(str)

        for c, fset in self.freq_sets.items():
            codes[f"{c}_freqval"] = np.where(df[c].isin(fset), df[c].astype(str), "__RARE__")

        vel_z_txn = np.zeros(len(df), dtype=np.float64)
        txn_vals = df["txn_count_last_24h"].values
        vel_vals = df["velocity_score"].values
        for k, (mu_v, sd_v) in self.txn_vel_stats.items():
            mask = txn_vals == k
            if np.any(mask):
                vel_z_txn[mask] = (vel_vals[mask] - mu_v) / sd_v

        cont = pd.DataFrame(index=df.index)
        cont["amt_z_mcat"] = amt_z_mcat
        cont["mrisk_z_mcat"] = mrisk_z_mcat
        cont["vel_z_txn24"] = vel_z_txn
        cont["amt_to_bal"] = log_amt - np.log1p(np.maximum(df["account_balance_usd"].values, 0.0))
        cont["log_amt"] = log_amt
        cont["log_hrs"] = np.log1p(np.maximum(df["hours_since_last_txn"].values, 0.0))
        cont["log_dist"] = np.log1p(np.maximum(df["distance_from_home_km"].values, 0.0))
        cont["log_bal"] = np.log1p(np.maximum(df["account_balance_usd"].values, 0.0))
        cont["log_vel"] = np.log1p(np.maximum(vel_vals, 0.0))
        cont["log_mrisk"] = np.log1p(np.maximum(mr_vals, 0.0))
        for c in [
            "customer_age", "velocity_score", "merchant_risk_score", "amount_usd",
            "hours_since_last_txn", "account_balance_usd", "card_age_months",
        ]:
            cont[f"freq_{c}"] = np.log1p(df[c].map(self.freq_maps[c]).fillna(0).values)
        cont["amt_z_mcat_sq"] = np.clip(amt_z_mcat, -4, 4) ** 2
        cont["amt_z_mcat_pos"] = np.maximum(amt_z_mcat, 0.0)
        cont["mrisk_z_mcat_sq"] = np.clip(mrisk_z_mcat, -4, 4) ** 2
        cont["mrisk_z_mcat_pos"] = np.maximum(mrisk_z_mcat, 0.0)
        return codes, cont

    def transform(self, df: pd.DataFrame):
        codes, cont = self._raw_codes_and_cont(df)
        H1_core = self.ohe1_core.transform(codes[self.l1_core_cols])
        H1_freq = self.ohe1_freq.transform(codes[self.l1_freq_cols])
        H_cont_dn = self.cont_scaler.transform(cont.values)
        return H1_core, H1_freq, H_cont_dn, cont, df["merchant_category"].values


def compile_expr(expr_str, var_names):
    expr = sp.sympify(expr_str)
    syms = [sp.Symbol(v) for v in var_names]
    fn = sp.lambdify(syms, expr, modules=[NP_FUNCS, "numpy"])
    def _eval(u_dict):
        args = [u_dict[v] for v in var_names]
        with np.errstate(all="ignore"):
            res = fn(*args)
        if np.ndim(res) == 0:
            res = np.full(len(args[0]), float(res), dtype=np.float64)
        return np.clip(np.nan_to_num(np.asarray(res, dtype=np.float64), nan=0.0, posinf=50.0, neginf=-50.0), -50.0, 50.0)
    return _eval


def extract_u_core(H1_core, w_core, z1_vec, cont_df, enc_obj):
    offsets = np.cumsum([0] + [len(cats) for cats in enc_obj.ohe1_core.categories_])
    U = {}
    for idx, col in enumerate(enc_obj.l1_core_cols):
        s, e = offsets[idx], offsets[idx + 1]
        U[col] = H1_core[:, s:e] @ w_core[s:e]
    U["u_vel"] = U["velocity_score"] + U["vel_int"]
    U["u_mrisk"] = U["merchant_risk_score"] + U["mrisk_int"] + U["mrisk_in_mcat_q15"]
    U["u_amt"] = U["amt_q60"] + U["amt_in_mcat_q20"]
    U["u_hrs"] = U["hrs_q60"]
    U["amt_z"] = cont_df["amt_z_mcat"].values
    U["mr_z"] = cont_df["mrisk_z_mcat"].values
    U["vel_z"] = cont_df["vel_z_txn24"].values
    U["amt_bal"] = cont_df["amt_to_bal"].values
    U["z1"] = z1_vec
    return U


def build_oof_u(H1_core, H_cont_dn, cont_df, enc_obj, folds_arr, q_target, l2_core=3.0):
    """Build strictly out-of-fold 1D risk scores U_oof to prevent Stage-2 target optimism."""
    uniq_folds = np.unique(folds_arr)
    offsets = np.cumsum([0] + [len(cats) for cats in enc_obj.ohe1_core.categories_])
    U_oof = {col: np.zeros(len(q_target), dtype=np.float64) for col in enc_obj.l1_core_cols}
    z1_oof = np.zeros(len(q_target), dtype=np.float64)

    for f_id in uniq_folds:
        tr_m = folds_arr != f_id
        va_m = folds_arr == f_id
        w_sp, w_dn, b, _ = fit_soft_kl_split_lbfgs(
            H1_core[tr_m], H_cont_dn[tr_m], q_target[tr_m], l2_core, 3.0, maxiter=400
        )
        z1_oof[va_m] = H1_core[va_m] @ w_sp + H_cont_dn[va_m] @ w_dn + b
        for idx, col in enumerate(enc_obj.l1_core_cols):
            s, e = offsets[idx], offsets[idx + 1]
            U_oof[col][va_m] = H1_core[va_m, s:e] @ w_sp[s:e]

    U_oof["u_vel"] = U_oof["velocity_score"] + U_oof["vel_int"]
    U_oof["u_mrisk"] = U_oof["merchant_risk_score"] + U_oof["mrisk_int"] + U_oof["mrisk_in_mcat_q15"]
    U_oof["u_amt"] = U_oof["amt_q60"] + U_oof["amt_in_mcat_q20"]
    U_oof["u_hrs"] = U_oof["hrs_q60"]
    U_oof["amt_z"] = cont_df["amt_z_mcat"].values
    U_oof["mr_z"] = cont_df["mrisk_z_mcat"].values
    U_oof["vel_z"] = cont_df["vel_z_txn24"].values
    U_oof["amt_bal"] = cont_df["amt_to_bal"].values
    U_oof["z1"] = z1_oof

    w_sp_f, w_dn_f, b_f, _ = fit_soft_kl_split_lbfgs(H1_core, H_cont_dn, q_target, l2_core, 3.0, maxiter=400)
    return U_oof, (w_sp_f, w_dn_f, b_f)


def build_mcat_sym(U_dict, mcat_vals, mcat_list):
    """Per-merchant-category continuous symbolic slopes/curvatures (zero trees)."""
    base = np.column_stack([
        U_dict["amt_z"],
        np.maximum(U_dict["amt_z"], 0.0),
        np.clip(U_dict["amt_z"], -4.0, 4.0) ** 2,
        U_dict["mr_z"],
        np.maximum(U_dict["mr_z"], 0.0),
        U_dict["u_mrisk"],
        U_dict["u_vel"],
        U_dict["customer_age"],
        U_dict["amt_z"] * U_dict["mr_z"],
        U_dict["amt_z"] * U_dict["u_mrisk"],
        U_dict["u_mrisk"] * U_dict["u_vel"],
    ])
    return np.hstack([base * (mcat_vals == cat).astype(np.float64)[:, None] for cat in mcat_list])


def discover_fisher_pysr_equations(U_dev, p_pfn4_dev):
    """Optional: re-run pole-free Fisher-weighted PySR on TabPFN-4 residuals."""
    from pysr import PySRRegressor

    sympy_unary = {
        "log1p_abs": lambda x: sp.log(1 + sp.Abs(x)),
        "sqrt_abs": lambda x: sp.sqrt(sp.Abs(x)),
        "relu": lambda x: sp.Max(0, x),
        "square": lambda x: x ** 2,
    }
    fw = p_pfn4_dev * (1.0 - p_pfn4_dev)
    res1 = logit(p_pfn4_dev) - U_dev["z1"]
    rng = np.random.RandomState(42)
    sr_idx = np.unique(np.concatenate([np.argsort(fw)[-15000:], rng.choice(len(fw), 10000, replace=False)]))
    w_sr = fw[sr_idx] / np.mean(fw[sr_idx])

    runs = [
        (
            "pysrA",
            ["amt_z", "mr_z", "vel_z", "amt_bal", "u_amt", "u_mrisk", "u_vel", "merchant_category", "customer_age", "z1"],
            ["amtz", "mrz", "velz", "abal", "uamt", "umr", "uvel", "umcat", "uage", "z1"],
        ),
        (
            "pysrB",
            ["customer_age", "u_mrisk", "u_vel", "u_amt", "cvv_retry_count", "auth_method", "ip_country_mismatch", "is_foreign_transaction", "is_new_merchant", "z1"],
            ["uage", "umr", "uvel", "uamt", "ucvv", "uauth", "uipm", "ufrg", "unew", "z1"],
        ),
    ]

    discovered = []
    for prefix, v_full, v_short in runs:
        X_sr = np.column_stack([U_dev[v][sr_idx] for v in v_full])
        vmap = dict(zip(v_short, v_full))
        model = PySRRegressor(
            niterations=35,
            populations=12,
            population_size=30,
            binary_operators=["+", "-", "*"],
            unary_operators=["tanh", "square", "relu(x) = max(zero(x), x)", "log1p_abs(x) = log1p(abs(x))", "sqrt_abs(x) = sqrt(abs(x))"],
            extra_sympy_mappings=sympy_unary,
            nested_constraints={"tanh": {"tanh": 0}, "square": {"square": 0}, "log1p_abs": {"log1p_abs": 0}, "sqrt_abs": {"sqrt_abs": 0}},
            maxsize=24,
            loss="L2DistLoss()",
            random_state=42,
            deterministic=True,
            parallelism="serial",
            progress=False,
        )
        model.fit(X_sr, res1[sr_idx], weights=w_sr, variable_names=v_short)
        for _, row in model.equations_.iterrows():
            c = int(row["complexity"])
            if c < 4:
                continue
            sym = row["sympy_format"]
            used_short = [str(s) for s in sym.free_symbols]
            if not used_short:
                continue
            sym_full = sym.subs({sp.Symbol(s): sp.Symbol(vmap[s]) for s in used_short})
            discovered.append({
                "name": f"{prefix}_c{c}",
                "vars": [vmap[s] for s in used_short],
                "equation_short": str(sym),
                "equation_full": str(sym_full),
            })
    return discovered


def main():
    parser = argparse.ArgumentParser(description="Train & verify zero-tree PySR-V4 via TabPFN-4 Soft-KL distillation.")
    parser.add_argument("--discover-pysr", action="store_true", help="Re-run Fisher-weighted PySR search from scratch.")
    parser.add_argument("--gamma", type=float, default=0.75, help="TabPFN-4 soft-label weight (1-gamma on true y).")
    parser.add_argument("--freq-min", type=int, default=8, help="Minimum frequency threshold for exact numeric lookup.")
    parser.add_argument("--output", type=str, default=str(ROOT / "submission_pysr_v4.csv"), help="Output submission CSV path.")
    args = parser.parse_args()

    t0 = time.time()
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
    y = train["is_fraud"].astype(int).values

    folds_path = WORK_DIR / "folds.npy"
    if folds_path.exists():
        folds = np.load(folds_path)
    else:
        folds = np.zeros(len(y), dtype=int)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for f_idx, (_, va_idx) in enumerate(skf.split(train, y)):
            folds[va_idx] = f_idx

    dev_oof_path = WORK_DIR / "dev_oof_tabpfn4.npy"
    hold_pfn4_path = WORK_DIR / "hold_tabpfn4.npy"
    if not dev_oof_path.exists() or not hold_pfn4_path.exists():
        raise FileNotFoundError(
            "Expected leak-free TabPFN-4 OOF soft probabilities at work/dev_oof_tabpfn4.npy "
            "and work/hold_tabpfn4.npy. Run TabPFN-4 OOF generation first."
        )

    dev_oof_pfn4 = np.load(dev_oof_path)
    hold_pfn4 = np.load(hold_pfn4_path)
    dev_mask, hold_mask = folds != 4, folds == 4
    y_dev, y_hold = y[dev_mask], y[hold_mask]
    folds_dev = folds[dev_mask]

    p_pfn4_dev = np.clip(dev_oof_pfn4[dev_mask], 1e-6, 1 - 1e-6)
    p_pfn4_hold = np.clip(hold_pfn4, 1e-6, 1 - 1e-6)
    full_oof_pfn4 = dev_oof_pfn4.copy()
    full_oof_pfn4[hold_mask] = hold_pfn4
    full_oof_pfn4 = np.clip(full_oof_pfn4, 1e-6, 1 - 1e-6)

    # 1. Strictly leak-free Holdout Fold 4 verification
    print("=== [1] Zero-Leakage Holdout Fold 4 Verification (Trained Strictly on Folds 0..3) ===")
    enc_dev = PySRV4Encoder(freq_min_count=args.freq_min).fit(train.loc[dev_mask])
    H1c_dev, H1f_dev, Hct_dev, cont_dev, mcat_dev = enc_dev.transform(train.loc[dev_mask])
    H1c_hold, H1f_hold, Hct_hold, cont_hold, mcat_hold = enc_dev.transform(train.loc[hold_mask])

    q_dev = args.gamma * p_pfn4_dev + (1.0 - args.gamma) * y_dev
    U_dev_oof, (wc_d, wd_d, bc_d) = build_oof_u(H1c_dev, Hct_dev, cont_dev, enc_dev, folds_dev, q_dev, l2_core=3.0)
    z1_hold = H1c_hold @ wc_d + Hct_hold @ wd_d + bc_d
    U_hold = extract_u_core(H1c_hold, wc_d, z1_hold, cont_hold, enc_dev)

    if args.discover_pysr:
        eq_specs = discover_fisher_pysr_equations(U_dev_oof, p_pfn4_dev)
    else:
        with open(RESULTS_DIR / "pysr_v4_summary.json") as f:
            eq_specs = json.load(f)["pysr_v4_equations"]
    pysr_fns = [(item["name"], compile_expr(item["equation_full"], item["vars"])) for item in eq_specs]

    sr_tr = np.column_stack([fn(U_dev_oof) for _, fn in pysr_fns])
    sr_ho = np.column_stack([fn(U_hold) for _, fn in pysr_fns])
    sc_sr = StandardScaler().fit(sr_tr)

    mc_tr = build_mcat_sym(U_dev_oof, mcat_dev, enc_dev.mcat_list)
    mc_ho = build_mcat_sym(U_hold, mcat_hold, enc_dev.mcat_list)
    sc_mc = StandardScaler().fit(mc_tr)

    X_sp_dev = sparse.hstack([H1c_dev, H1f_dev], format="csr")
    X_sp_hold = sparse.hstack([H1c_hold, H1f_hold], format="csr")
    X_dn_dev = np.hstack([Hct_dev, sc_sr.transform(sr_tr), sc_mc.transform(mc_tr)])
    X_dn_hold = np.hstack([Hct_hold, sc_sr.transform(sr_ho), sc_mc.transform(mc_ho)])

    nc, nf, nct = H1c_dev.shape[1], H1f_dev.shape[1], Hct_dev.shape[1]
    nsr, nmc = sr_tr.shape[1], mc_tr.shape[1]
    l2_sp = np.concatenate([np.full(nc, 3.0), np.full(nf, 5.0)])
    l2_dn = np.concatenate([np.full(nct, 3.0), np.full(nsr, 30.0), np.full(nmc, 30.0)])

    w0 = np.zeros(X_sp_dev.shape[1] + X_dn_dev.shape[1] + 1, dtype=np.float64)
    w0[:nc] = wc_d
    w0[nc + nf:nc + nf + nct] = wd_d
    w0[-1] = bc_d

    w_sp, w_dn, b, nit = fit_soft_kl_split_lbfgs(X_sp_dev, X_dn_dev, q_dev, l2_sp, l2_dn, maxiter=450, w0=w0)
    p_hold = expit(X_sp_hold @ w_sp + X_dn_hold @ w_dn + b)
    mt = metrics_dict(y_hold, p_hold)
    print(f"  PySR-V4 Holdout F4 (it={nit}, d={X_sp_dev.shape[1]+X_dn_dev.shape[1]}): {mt}")
    print(f"  TabPFN-4 Holdout F4: {metrics_dict(y_hold, p_pfn4_hold)}")

    # 2. Full 699,960-row refit for test submission
    print("\n=== [2] Full 699,960-Row Refit & Test Prediction ===")
    enc_all = PySRV4Encoder(freq_min_count=args.freq_min).fit(train)
    H1c_all, H1f_all, Hct_all, cont_all, mcat_all = enc_all.transform(train)
    H1c_te, H1f_te, Hct_te, cont_te, mcat_te = enc_all.transform(test)

    q_full = args.gamma * full_oof_pfn4 + (1.0 - args.gamma) * y
    U_all_oof, (wc_a, wd_a, bc_a) = build_oof_u(H1c_all, Hct_all, cont_all, enc_all, folds, q_full, l2_core=3.0)
    z1_te = H1c_te @ wc_a + Hct_te @ wd_a + bc_a
    U_te = extract_u_core(H1c_te, wc_a, z1_te, cont_te, enc_all)

    sr_all = np.column_stack([fn(U_all_oof) for _, fn in pysr_fns])
    sr_te = np.column_stack([fn(U_te) for _, fn in pysr_fns])
    sc_sr_f = StandardScaler().fit(sr_all)

    mc_all = build_mcat_sym(U_all_oof, mcat_all, enc_all.mcat_list)
    mc_te = build_mcat_sym(U_te, mcat_te, enc_all.mcat_list)
    sc_mc_f = StandardScaler().fit(mc_all)

    X_sp_all = sparse.hstack([H1c_all, H1f_all], format="csr")
    X_sp_te = sparse.hstack([H1c_te, H1f_te], format="csr")
    X_dn_all = np.hstack([Hct_all, sc_sr_f.transform(sr_all), sc_mc_f.transform(mc_all)])
    X_dn_te = np.hstack([Hct_te, sc_sr_f.transform(sr_te), sc_mc_f.transform(mc_te)])

    nca, nfa, ncta = H1c_all.shape[1], H1f_all.shape[1], Hct_all.shape[1]
    l2_sp_a = np.concatenate([np.full(nca, 3.0), np.full(nfa, 5.0)])
    l2_dn_a = np.concatenate([np.full(ncta, 3.0), np.full(nsr, 30.0), np.full(nmc, 30.0)])

    w0_a = np.zeros(X_sp_all.shape[1] + X_dn_all.shape[1] + 1, dtype=np.float64)
    w0_a[:nca] = wc_a
    w0_a[nca + nfa:nca + nfa + ncta] = wd_a
    w0_a[-1] = bc_a

    w_sp_f, w_dn_f, b_f, nit_f = fit_soft_kl_split_lbfgs(X_sp_all, X_dn_all, q_full, l2_sp_a, l2_dn_a, maxiter=450, w0=w0_a)
    t_inf = time.time()
    test_probs = expit(X_sp_te @ w_sp_f + X_dn_te @ w_dn_f + b_f)
    inf_sec = time.time() - t_inf

    sub = sample_sub.copy()
    sub["is_fraud"] = test_probs
    sub.to_csv(args.output, index=False)
    print(f"  Saved {args.output} ({len(sub)} rows, mean={test_probs.mean():.6f}, inference={inf_sec:.4f}s, total={time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
