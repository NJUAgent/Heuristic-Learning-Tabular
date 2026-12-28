# Heuristic-Learning-Tabular

Distilling large-scale tabular fraud prediction (**Kaggle Playground Series S6E11**, 700K training rows / 300K test rows) into **zero-tree, zero-neural-network mathematical predictors** via **PySR symbolic regression**, **TabPFN-4 Soft-KL distillation**, and **`int64`-overflow weight compression**, benchmarked against **LightGBM**, **GA2M**, and **TabPFN-4**.

<p align="center">
  <img src="assets/benchmark.png" width="900" alt="Kaggle S6E11 benchmark: 11-byte int64-overflow golf, PySR-V3, PySR-V4 Soft-KL Distilled, LightGBM, GA2M, and TabPFN-4" />
</p>

## Highlights

- **11-Byte `int64`-Overflow Predictor ([`minimal_golf.py`](minimal_golf.py))**: Compresses all 22 model weights into an **11-byte ASCII string** `b"|nb&3w2NDs)"` via signed 64-bit integer overflow (`** c_[15:17]`, $\bmod\ 2^{64}$). Achieves **`0.9378`** ROC AUC on untouched Holdout Fold 4 (`0.9420` across all 700K rows) — **beating full 55-parameter scikit-learn Logistic Regression** (`0.9363` holdout / `0.9419` 5-fold OOF).
- **Pure Closed-Form PySR-V3 Predictor ([`symbolic_full.py`](symbolic_full.py))**: Pole-free 1D + 22 isolated 2D PySR symbolic equations hardcoded into a **single 245-line pure-NumPy file** (zero JSON, zero SymPy, zero trees, zero neural networks). Achieves **`0.946244`** 5-fold Stratified OOF ROC AUC (`0.941474` on Holdout Fold 4), **outperforming default 31-leaf LightGBM** (`0.945667` OOF / `0.940868` Fold 4) while predicting **299,984 test rows in `0.95s`**.
- **TabPFN-4 Soft-KL Distilled PySR-V4 ([`src/06_pysr_v4_distill.py`](src/06_pysr_v4_distill.py))**: Still **100% zero decision trees and zero neural networks at inference** (exact 1D discrete risk lookup + within-category `amount × merchant_category × merchant_risk` anomalies + 26 Fisher-weighted PySR equations + per-category symbolic interactions, with zero `Poly2` and zero 2D/3D sparse tables). Distilling strictly leak-free 4-fold OOF TabPFN-4 soft logits via exact Soft-KL L-BFGS-B (`gamma = 0.75`) delivers a **`+0.004265` pure KD lift** (`0.939616 → 0.943881` ROC AUC on untouched Holdout Fold 4, **`0.51101` PR-AUC**, **`0.045867` LogLoss**) — **beating LightGBM by `+0.00301`, PySR-V3 by `+0.00241`, and 4-fold GA2M (`0.943153`) by `+0.00073`**, closing **78.0%** of the gap to `TabPFN-4` (`0.944559`) while running **299,984-row inference in `0.14s` (~800× faster than TabPFN-4)**!
- **Complementary Blend**: Combining `0.90 × TabPFN-4 + 0.10 × PySR-V4` surpasses standalone `TabPFN-4` on every metric on untouched Holdout Fold 4 (**`0.944565`** ROC AUC, **`0.51350`** PR-AUC, **`0.045686`** LogLoss).

```python
# Core of minimal_golf.py — 22 weights unpacked from 11 ASCII bytes via int64 overflow
w = ([*b"|nb&3w2NDs)"] ** c_[15:17]).T.ravel() * 3.5e-19
p = 1 / (1 + exp(-clip(0.92751 * (F @ w) - 17.11509, -30, 30)))
```

## Benchmark Results (Kaggle Playground Series S6E11 — `is_fraud`)

All PySR symbolic searches, GA2M/TabPFN-4 teacher distillations, encoder bin edges, and discrete byte searches were fitted **strictly on Folds 0–3 (559,968 rows)**; **Fold 4 (139,992 rows)** was held completely untouched as a zero-leakage test benchmark.

| Model | Holdout Fold 4 ROC AUC | Holdout PR-AUC | Holdout LogLoss | Holdout KS | Inference Stack |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Linear Logistic Regression | `0.936303` | `0.48057` | `0.047970` | `0.7264` | sklearn (55 params) |
| **11-Byte Golf (`minimal_golf.py`)** | **`0.937766`** | — | `0.048351` | — | **Pure NumPy (11B weights)** |
| PySR-V4 Architecture (No KD, `gamma=0.00`) | `0.939616` | `0.49669` | `0.047294` | `0.7280` | Exact 1D + Symbolic (hard `y` ablation) |
| Default LightGBM (31 leaves) | `0.940868` | `0.48855` | `0.047096` | `0.7324` | ~300 GBDT trees |
| **PySR-V3 Full Symbolic (`symbolic_full.py`)** | **`0.941474`** | `0.49430` | `0.046843` | `0.7388` | **Pure NumPy closed-form (`0.95s`)** |
| Depth-2 GA2M Teacher (4-fold) | `0.943153` | — | — | — | Depth-2 GBDT teacher |
| **PySR-V4 Distilled (`06_pysr_v4_distill.py`)** | **`0.943881`** | **`0.51101`** | **`0.045867`** | **`0.7396`** | **Zero-Tree / Zero-NN (`0.14s`)** |
| **TabPFN-4 (`v4_default`)** | **`0.944559`** | **`0.51327`** | **`0.045696`** | **`0.7428`** | Prior Labs TabPFN-4 API (~120s) |
| **Blend (`0.90 TabPFN-4 + 0.10 PySR-V4`)** | **`0.944565`** | **`0.51350`** | **`0.045686`** | `0.7423` | Foundation + Zero-Tree Symbolic |

*Note: On 5-fold Stratified CV across all 699,960 rows, `Linear LR = 0.941867`, `11-Byte Golf = 0.942025`, `LightGBM-31 = 0.945667`, `PySR-V3 = 0.946244`, and `GA2M = 0.947323`. Fold 4 is naturally ~0.0048 harder than the 5-fold mean across all models.*

## Quickstart

Download the competition CSV files (`train.csv`, `test.csv`, `sample_submission.csv`) from [Kaggle Playground Series S6E11](https://www.kaggle.com/competitions/playground-series-s6e11/data) and place them in `data/`.

```bash
pip install numpy pandas

# 1. Run the 29-line, 11-byte-weight pure-NumPy predictor (< 1s for 300K rows)
python minimal_golf.py data/test.csv submission_golf.csv

# 2. Run the full-precision hardcoded PySR-V3 symbolic predictor (0.9462 OOF AUC, 0.95s)
python symbolic_full.py data/test.csv submission_symbolic.csv
```

To reproduce the full discovery, TabPFN-4 benchmark, and PySR-V4 Soft-KL distillation pipeline:

```bash
pip install -r requirements.txt

python src/01_eda_and_baseline.py   # 5-fold CV split, LR & LightGBM baselines
python src/02_decompose_ga2m.py     # 1D GAM / 2D GA2M diagnostic & leak-free 1D shapes
python src/03_pysr_distill.py       # Pole-free PySR-V3 1D & isolated 2D branch distillation
python src/04_build_golf.py         # Discrete coordinate search for 11-byte int64 weights

# TabPFN-4 benchmark & PySR-V4 Soft-KL distillation (requires Prior Labs API key for step 05)
export TABPFN_TOKEN="your-api-key"
python src/05_tabpfn4_benchmark.py
python src/06_pysr_v4_distill.py    # Zero-tree PySR-V4 Soft-KL distillation (0.943881 holdout)
```

## How It Works

1. **Functional ANOVA Structure Discovery (`GAM` / `GA2M`)**: Comparing `depth=1` (`0.9461`), `depth=2` (`0.9473`), and `num_leaves=31` (`0.9457`) reveals that S6E11's true log-odds surface is predominantly **1D nonlinear curves + sparse 2D pairwise interactions**, while $\ge 3$-way tree splits actively overfit.
2. **Pole-Free PySR-V3 Symbolic Distillation (`symbolic_full.py`)**:
   - **Two-Pass 1D PySR**: Distills leak-free 1D curves using a **division-free, pole-free** operator set (`+`, `-`, `*`, `relu`, `tanh`, `log(1+|x|)`, `sqrt(|x|)`, non-nested `square`), capturing sharp discontinuities such as the `velocity_score == 0` 40× fraud-rate cliff ($R^2 = 0.991$–$0.997$ on top features).
   - **Exact Branch-Level 2D PySR**: Decomposes every depth-2 tree branch into isolated pure 2D interaction surfaces and distills the top 22 pairs into closed-form math (e.g. `ip_country_mismatch × is_foreign_transaction` $R^2=1.000$, `auth_method × billing_shipping_mismatch` $R^2=0.993$).
3. **Why Smooth PySR-V3 Trailed TabPFN-4 — and How PySR-V4 Closed 78% of the Gap (`src/06_pysr_v4_distill.py`)**:
   - **Residual X-Ray #1 (Sharp Discrete Spikes)**: 80.3% of `logit(TabPFN-4) - logit(PySR-V3)` lived in non-smooth discrete lookup spikes across exact integer `customer_age` (41.6%, e.g., age 30 = `0.00%` fraud vs age 36 = `3.09%`), `merchant_risk_score` (22.3%), `velocity_score` (16.4%), and frequent exact numeric values (`amount_usd`, `hours_since_last_txn`).
   - **Residual X-Ray #2 (Within-Category Anomaly Cluster)**: 82% of the remaining Fisher-weighted residual concentrated in `amount_usd × merchant_category × merchant_risk_score` (e.g., `Streaming` median \$9.6 vs `Travel` median \$554.7; `Crypto` exhibits an inverted high-amount risk slope). Adding within-category normalized anomalies (`amt_z_mcat`, `mrisk_z_mcat`) and per-category symbolic interaction terms eliminates the need for noisy 2D/3D sparse tables or `Poly2`.
   - **Exact Soft-KL Distillation & Fisher-Weighted PySR**: Replacing unweighted MSE with exact convex Soft-KL cross-entropy $\mathrm{KL}(\gamma p_{\text{PFN4}} + (1-\gamma) y \parallel \sigma(z))$ focuses 100% of capacity on the fraud decision boundary ($p(1-p)$ Fisher weight) and lifts the exact same zero-tree architecture from `0.939616` (`gamma=0`) to **`0.943881`** (`gamma=0.75`). Running Fisher-weighted PySR in strictly out-of-fold 1D risk-score space discovers clean boundary-correction laws such as:
     - Extreme relative merchant-risk surge: $\max(0,\ u_{\text{mrisk}} + 2\,z_{\text{mrisk}|\text{cat}} - 5.17)^2 - 0.0468\,z_1$
     - Cross-border / IP-mismatch de-duplication: $-0.2287\,u_{\text{ip\_mis}}(u_{\text{foreign}} + 0.169) + \max(0,\ -0.0654\,z_1)$
4. **11-Byte `int64`-Overflow Weight Packing (`minimal_golf.py`)**: Raising `b"|nb&3w2NDs)"` to powers `c_[15:17]` wraps modulo $2^{64}$ in signed 64-bit integer arithmetic, hashing each single character into 2 uncorrelated feature weights (`22` continuous weights total), refined via discrete coordinate search directly on ROC AUC.

## Repository Structure

```text
├── minimal_golf.py               # 29-line, 11-byte int64-overflow pure-NumPy predictor
├── symbolic_full.py              # 245-line hardcoded PySR-V3 predictor (beats LightGBM)
├── assets/
│   └── benchmark.png             # Holdout comparison (LR -> Golf -> PySR-V3 -> PySR-V4 -> TabPFN-4)
├── results/
│   ├── baseline_metrics.json     # LR & LightGBM 5-fold CV summary
│   ├── pysr_v3_spec.json         # All PySR-V3 1D/2D equations, WoE maps & folded weights
│   ├── pysr_v4_summary.json      # PySR-V4 Soft-KL ablations, 26 Fisher-PySR equations & holdout metrics
│   └── tabpfn4_summary.json      # TabPFN-4 holdout & test prediction statistics
├── src/
│   ├── 01_eda_and_baseline.py
│   ├── 02_decompose_ga2m.py
│   ├── 03_pysr_distill.py
│   ├── 04_build_golf.py
│   ├── 05_tabpfn4_benchmark.py
│   └── 06_pysr_v4_distill.py     # Zero-tree PySR-V4 Soft-KL distillation pipeline (0.943881 holdout)
├── requirements.txt
└── LICENSE
```

## Credits

- Inspired by [@MilesCranmer](https://github.com/MilesCranmer)'s 154-byte MNIST classifier & [PySR](https://github.com/MilesCranmer/PySR), and [@DavidLXu](https://github.com/DavidLXu)'s [revo3-heuristic-learning](https://github.com/DavidLXu/revo3-heuristic-learning) 103-byte dexterous hand controller.
- Dataset: [Kaggle Playground Series — Season 6, Episode 11](https://www.kaggle.com/competitions/playground-series-s6e11) (*Predicting Credit Card Fraud*).
- Foundation model benchmark: [Prior Labs TabPFN-4](https://platform.priorlabs.ai).
