"""Step 4: Discrete Coordinate Search for 11-Byte `int64`-Overflow Weights (`minimal_golf.py`)."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ART_DIR = ROOT / "artifacts"


def extract_22(df: pd.DataFrame) -> np.ndarray:
    v = df["velocity_score"].to_numpy(float)
    r = df["merchant_risk_score"].to_numpy(float)
    a = df["customer_age"].to_numpy(float)
    h = df["hours_since_last_txn"].to_numpy(float)
    c = df["cvv_retry_count"].to_numpy(float)
    am = df["auth_method"].to_numpy()
    mc = df["merchant_category"].to_numpy()
    return np.column_stack([
        np.log1p(v), v / 20.0, (v == 0).astype(float),
        np.log1p(r), r / 35.0,
        np.tanh((a - 34.0) / 8.0), np.tanh((a - 67.0) / 6.0), a / 50.0,
        c, np.log1p(h),
        df["txn_count_last_24h"].to_numpy(float) / 4.0, df["prior_disputes"].to_numpy(float),
        df["is_new_merchant"].to_numpy(float), df["ip_country_mismatch"].to_numpy(float),
        df["billing_shipping_mismatch"].to_numpy(float), df["used_vpn"].to_numpy(float),
        df["is_foreign_transaction"].to_numpy(float), df["is_ai_generated_scam_attempt"].to_numpy(float),
        (am == "No Authentication").astype(float), (am == "Biometric").astype(float) + 0.5 * (am == "PIN"),
        np.isin(mc, ["Gift Cards", "Crypto Exchange", "Gaming"]).astype(float) + 0.4 * np.isin(mc, ["Electronics", "Streaming"]),
        np.tanh((v - 18.0) / 10.0) * np.tanh((r - 35.0) / 12.0),
    ])


def main():
    train = pd.read_csv(DATA_DIR / "train.csv")
    y = train["is_fraud"].astype(int).values
    folds = np.load(ART_DIR / "folds.npy")
    dev_mask, hold_mask = folds != 4, folds == 4

    F_all = extract_22(train)
    F_dev, y_dev = F_all[dev_mask], y[dev_mask]
    F_hold, y_hold = F_all[hold_mask], y[hold_mask]

    w_tgt = LogisticRegression(C=0.5, max_iter=500).fit(F_dev, y_dev).coef_[0]
    rng = np.random.RandomState(42)
    opt_idx = np.concatenate([np.where(y_dev == 1)[0], rng.choice(np.where(y_dev == 0)[0], 50000, replace=False)])
    F_opt, y_opt = F_dev[opt_idx], y_dev[opt_idx]

    chars = np.array([c for c in range(32, 127) if c not in (34, 92)], dtype=np.int64)
    scale = 3.5e-19
    cb2 = (chars[:, None] ** np.arange(15, 17, dtype=np.int64)) * scale

    cur = [int(chars[np.argmin(np.sum((cb2 - w_tgt[2 * j : 2 * j + 2][None, :]) ** 2, axis=1))]) for j in range(11)]

    def get_w(bl):
        return ((np.array(bl, dtype=np.int64)[:, None] ** np.arange(15, 17, dtype=np.int64)) * scale).ravel()

    cur_auc = roc_auc_score(y_opt, F_opt @ get_w(cur))
    for rnd in range(4):
        imp = False
        for j in range(11):
            wf = get_w(cur)
            base = F_opt @ wf - F_opt[:, 2 * j : 2 * j + 2] @ wf[2 * j : 2 * j + 2]
            blk = F_opt[:, 2 * j : 2 * j + 2]
            bc = cur[j]
            for ci, ch in enumerate(chars):
                a = roc_auc_score(y_opt, base + blk @ cb2[ci])
                if a > cur_auc + 1e-7:
                    cur_auc, bc, imp = a, int(ch), True
            cur[j] = bc
        print(f"Round {rnd + 1}: opt AUC={cur_auc:.6f}, bytes={bytes(cur)!r}")
        if not imp:
            break

    w_opt = get_w(cur)
    cal = LogisticRegression(C=10.0).fit((F_dev @ w_opt).reshape(-1, 1), y_dev)
    alpha, beta = float(cal.coef_[0, 0]), float(cal.intercept_[0])
    print(f"11-byte weights: {bytes(cur)!r} | alpha={alpha:.5f}, beta={beta:.5f}")
    print(f"Untouched Holdout Fold 4 AUC={roc_auc_score(y_hold, F_hold @ w_opt):.6f}, LogLoss={log_loss(y_hold, expit(alpha * (F_hold @ w_opt) + beta)):.6f}")
    print(f"Full 699,960-row AUC={roc_auc_score(y, F_all @ w_opt):.6f}")


if __name__ == "__main__":
    main()
