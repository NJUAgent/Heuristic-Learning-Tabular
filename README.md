# Heuristic-Learning-Tabular

Distilling large-scale tabular fraud prediction (**Kaggle Playground Series S6E11**, 700K training rows / 300K test rows) into **zero-dependency pure-Python mathematical equations** via **PySR symbolic regression** and **`int64`-overflow weight compression**, benchmarked against **LightGBM**, **GA2M**, and **TabPFN-4**.

<p align="center">
  <img src="assets/benchmark.png" width="880" alt="Kaggle S6E11 benchmark: 11-byte int64-overflow golf, PySR-V3 pure symbolic, LightGBM, and TabPFN-4" />
</p>

## Highlights

- **11-Byte `int64`-Overflow Predictor ([`minimal_golf.py`](minimal_golf.py))**: Compresses all 22 model weights into an **11-byte ASCII string** `b"|nb&3w2NDs)"` via signed 64-bit integer overflow (`** c_[15:17]`, $\bmod\ 2^{64}$). Achieves **`0.9378`** ROC AUC on untouched Holdout Fold 4 (`0.9420` across all 700K rows) — **beating full 55-parameter scikit-learn Logistic Regression** (`0.9363` holdout / `0.9419` 5-fold OOF).
- **Pure Closed-Form PySR V3 Predictor ([`symbolic_full.py`](symbolic_full.py))**: Pole-free 1D + 22 isolated 2D PySR symbolic equations hardcoded into a **single 245-line pure-NumPy file** (zero JSON, zero SymPy, zero trees, zero neural networks). Achieves **`0.946244`** 5-fold Stratified OOF ROC AUC (`0.941474` on Holdout Fold 4), **outperforming default 31-leaf LightGBM** (`0.945667` OOF / `0.940868` Fold 4) across ROC AUC, PR-AUC, LogLoss, Brier, and KS — while predicting **299,984 test rows in `0.95s`**.
- **TabPFN-4 Foundation Model Benchmark ([`src/05_tabpfn4_benchmark.py`](src/05_tabpfn4_benchmark.py))**: Zero-tuning single forward pass of Prior Labs **`TabPFN-4` (`v4_default`)** on 560K training rows achieves **`0.944559`** ROC AUC (`0.51327` PR-AUC, `0.045696` LogLoss) on the exact same Holdout Fold 4, and predicts all 300K test rows from 700K training rows in ~2 minutes.

```python
# Core of minimal_golf.py — 22 weights unpacked from 11 ASCII bytes via int64 overflow
w = ([*b"|nb&3w2NDs)"] ** c_[15:17]).T.ravel() * 3.5e-19
p = 1 / (1 + exp(-clip(0.92751 * (F @ w) - 17.11509, -30, 30)))
```

## Benchmark Results (Kaggle Playground Series S6E11 — `is_fraud`)

All PySR symbolic searches, GA2M teacher decompositions, and discrete byte searches were performed **strictly on Folds 0–3 (559,968 rows)**; **Fold 4 (139,992 rows)** was held completely untouched as a zero-leakage test benchmark.

| Model | Holdout Fold 4 ROC AUC | Holdout PR-AUC | Holdout LogLoss | 5-Fold OOF ROC AUC | 5-Fold OOF LogLoss | Inference Stack |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Linear Logistic Regression | `0.936303` | `0.48057` | `0.047970` | `0.941867` | `0.047060` | sklearn (55 params) |
| **11-Byte Golf (`minimal_golf.py`)** | **`0.937766`** | — | `0.048351` | `0.942025`* | — | **Pure NumPy (11B weights)** |
| Default LightGBM (31 leaves) | `0.940868` | `0.48855` | `0.047096` | `0.945667` | `0.046132` | ~300 GBDT trees |
| **PySR-V3 1D Additive Symbolic** | `0.940979` | — | — | `0.945803` | `0.045914` | Pure NumPy closed-form |
| **PySR-V3 Full Symbolic (`symbolic_full.py`)** | **`0.941474`** | **`0.49430`** | **`0.046843`** | **`0.946244`** | **`0.045738`** | **Pure NumPy (0 trees/NNs)** |
| Depth-2 GA2M Teacher (4-fold) | `0.943153` | — | — | `0.947323` | — | Depth-2 GBDT teacher |
| **TabPFN-4 (`v4_default`)** | **`0.944559`** | **`0.51327`** | **`0.045696`** | — | — | Prior Labs TabPFN-4 API |

*\*Full 699,960-row ROC AUC for `minimal_golf.py` (weights searched strictly on Folds 0–3; `0.937766` on untouched Fold 4). Note: Fold 4 is naturally ~0.0048 harder than the 5-fold mean across all models.*

## Quickstart

Download the competition CSV files (`train.csv`, `test.csv`, `sample_submission.csv`) from [Kaggle Playground Series S6E11](https://www.kaggle.com/competitions/playground-series-s6e11/data) and place them in `data/`.

```bash
pip install numpy pandas

# 1. Run the 29-line, 11-byte-weight pure-NumPy predictor (< 1s for 300K rows)
python minimal_golf.py data/test.csv submission_golf.csv

# 2. Run the full-precision hardcoded PySR V3 symbolic predictor (0.9462 OOF AUC, 0.95s)
python symbolic_full.py data/test.csv submission_symbolic.csv
```

To reproduce the full discovery and TabPFN-4 benchmark pipeline from scratch:

```bash
pip install -r requirements.txt

python src/01_eda_and_baseline.py   # 5-fold CV split, LR & LightGBM baselines
python src/02_decompose_ga2m.py     # 1D GAM / 2D GA2M diagnostic & leak-free 1D shapes
python src/03_pysr_distill.py       # Pole-free PySR 1D & isolated 2D branch distillation
python src/04_build_golf.py         # Discrete coordinate search for 11-byte int64 weights

# Optional: TabPFN-4 benchmark (requires Prior Labs API key)
export TABPFN_TOKEN="your-api-key"
python src/05_tabpfn4_benchmark.py
```

## How It Works

1. **Functional ANOVA Structure Discovery (`GAM` / `GA2M`)**: Comparing `depth=1` (`0.9461`), `depth=2` (`0.9473`), and `num_leaves=31` (`0.9457`) reveals that S6E11's true log-odds surface is predominantly **1D nonlinear curves + sparse 2D pairwise interactions**, while $\ge 3$-way tree splits actively overfit.
2. **Pole-Free PySR Symbolic Distillation (`symbolic_full.py`)**:
   - **Two-Pass 1D PySR**: Distills leak-free 1D curves using a **division-free, pole-free** operator set (`+`, `-`, `*`, `relu`, `tanh`, `log(1+|x|)`, `sqrt(|x|)`, non-nested `square`), capturing sharp discontinuities such as the `velocity_score == 0` 40× fraud-rate cliff ($R^2 = 0.991$–$0.997$ on top features).
   - **Exact Branch-Level 2D PySR**: Decomposes every depth-2 tree branch into isolated pure 2D interaction surfaces (via alternating marginal projections) and distills the top 22 pairs into closed-form math (e.g. `ip_country_mismatch × is_foreign_transaction` $R^2=1.000$, `auth_method × billing_shipping_mismatch` $R^2=0.993$, `time_of_day_hour × velocity_score` $R^2=0.658$).
   - **Standalone Compilation**: Folds `StandardScaler` into exact raw linear weights (verified max $|\Delta \text{logit}| < 2\times 10^{-14}$) and compiles all equations directly into pure NumPy.
3. **11-Byte `int64`-Overflow Weight Packing (`minimal_golf.py`)**: Raising the 11-byte ASCII string `b"|nb&3w2NDs)"` to powers `c_[15:17]` wraps modulo $2^{64}$ in signed 64-bit integer arithmetic, hashing each single character into 2 uncorrelated feature weights (`22` continuous weights total), refined via discrete coordinate search directly on ROC AUC.
4. **TabPFN-4 Zero-Tuning Reference**: Evaluating `TabPFN-4` (`v4_default`) on the exact same split demonstrates how frontier sub-quadratic tabular foundation models push holdout ROC AUC even further (`0.944559`) without feature engineering.

## Repository Structure

```text
├── minimal_golf.py               # 29-line, 11-byte int64-overflow pure-NumPy predictor
├── symbolic_full.py              # 245-line hardcoded PySR V3 predictor (beats LightGBM)
├── assets/
│   └── benchmark.png             # Holdout comparison & 11-byte weight unpacking chart
├── results/
│   ├── baseline_metrics.json     # LR & LightGBM 5-fold CV summary
│   ├── pysr_v3_spec.json         # All PySR 1D/2D equations, WoE maps & folded weights
│   └── tabpfn4_summary.json      # TabPFN-4 holdout & test prediction statistics
├── src/
│   ├── 01_eda_and_baseline.py
│   ├── 02_decompose_ga2m.py
│   ├── 03_pysr_distill.py
│   ├── 04_build_golf.py
│   └── 05_tabpfn4_benchmark.py
├── requirements.txt
└── LICENSE
```

## Credits

- Inspired by [@MilesCranmer](https://github.com/MilesCranmer)'s 154-byte MNIST classifier & [PySR](https://github.com/MilesCranmer/PySR), and [@DavidLXu](https://github.com/DavidLXu)'s [revo3-heuristic-learning](https://github.com/DavidLXu/revo3-heuristic-learning) 103-byte dexterous hand controller.
- Dataset: [Kaggle Playground Series — Season 6, Episode 11](https://www.kaggle.com/competitions/playground-series-s6e11) (*Predicting Credit Card Fraud*).
- Foundation model benchmark: [Prior Labs TabPFN-4](https://platform.priorlabs.ai).
