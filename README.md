# SLIME vs LIME Benchmark Experiments

This repository benchmarks **SLIME** (Symbolic Local Interpretable Model-agnostic Explanations) against **LIME** as local surrogate methods for explaining a trained neural network on tabular datasets.

**SLIME** uses symbolic regression (via [SymTorch](https://arxiv.org/abs/2602.21307) / PySR) to fit a compact symbolic expression around a point of interest, rather than the linear model that LIME fits. This allows SLIME to capture non-linear local structure that LIME cannot express.

---

## What this repo does

1. **Trains an MLP** on a tabular dataset and caches it.
2. **Fits SLIME and LIME** around a set of local points drawn from the training data.
3. **Evaluates** both surrogates against the black-box MLP on fresh local evaluation points using kernel-weighted metrics.
4. **Saves results** (metrics, SLIME equations, predictions at x) as JSON for downstream analysis.

Two analysis modes are supported:

- **Benchmark** (`train_slime_lime.py`): sweeps over many local points with fixed J, giving a broad picture of surrogate quality across the input space.
- **In-depth** (`train_slime_lime_indepth.py`): sweeps J for a small number of hand-chosen local points, showing how neighbourhood size affects surrogate quality and the discovered SLIME expression.

---

## Directory structure

```
slime_experiments/
├── scripts/
│   ├── train_model.py               # Step 1: train and cache MLP
│   ├── train_slime_lime.py          # Step 2a: benchmark over many local points
│   └── train_slime_lime_indepth.py  # Step 2b: J-sweep on chosen local points
├── src/
│   ├── get_dataset.py               # Dataset loading and preprocessing
│   ├── nn.py                        # MLP definition, training, evaluation
│   └── slime_lime.py                # fit_SLIME, fit_LIME, eval_LIME_SLIME, helpers
├── datasets/{dataset_name}/         # Cached data (created automatically)
│   ├── X_train.npy, y_train.npy
│   ├── X_test.npy, y_test.npy
│   └── meta.json                    # task, feature_names, n_classes
├── models/{dataset_name}/           # Cached model (created automatically)
│   ├── model.pth
│   ├── model_config.json
│   ├── metrics_train.json
│   ├── metrics_test.json
│   └── sr_outputs/                  # PySR hall-of-fame CSVs per run
│       ├── benchmark/point_{i}/
│       └── indepth/point_{i}_J{J}/
├── results/{dataset_name}/          # Benchmark results
│   └── J{J}_num_syn{N}/
│       ├── results.json
│       └── fitting_meta.json
└── results_detail/{dataset_name}/   # In-depth results
    ├── results.json
    └── fitting_meta.json
```

---

## Supported datasets

| Name | Source | Task |
|------|--------|------|
| `iris` | sklearn | classification |
| `wine` | sklearn | classification |
| `breast_cancer` | sklearn | classification |
| `covertype` | sklearn | classification |
| `diabetes` | sklearn | regression |
| `california` | sklearn | regression |
| `adult` | OpenML | classification |
| `german_credit` | OpenML | classification |
| `pima_diabetes` | OpenML | classification |

---

## Setup

```bash
# From the slime_experiments directory
uv sync           # or: pip install -e . (see pyproject.toml)
```

The project uses [SymTorch](https://arxiv.org/abs/2602.21307) (`torch-symbolic` on PyPI) and [LIME](https://github.com/marcotcr/lime).

---

## Workflow

### Step 1 — Train the MLP

```bash
python scripts/train_model.py --dataset breast_cancer
```

Optional arguments:

| Argument | Default | Description |
|----------|---------|-------------|
| `--hidden_dim` | 64 | Hidden layer width |
| `--epochs` | 200 | Training epochs |
| `--lr` | 1e-3 | Learning rate |
| `--batch_size` | 64 | Mini-batch size |
| `--seed` | 290402 | Random seed |

Data is cached to `datasets/{dataset}/` and the model to `models/{dataset}/`. Re-running will load from cache.

---

### Step 2a — Benchmark (many local points, fixed J)

```bash
python scripts/train_slime_lime.py --dataset breast_cancer --J 28 --num_syn 1000 --num_local_points 10
```

**Recommended J**: `min(100, max(10, int(0.05 * n_train)))` — 5% of training set size, capped between 10 and 100.

| Argument | Default | Description |
|----------|---------|-------------|
| `--dataset` | required | Dataset name |
| `--J` | 10 | Nearest neighbours for SLIME neighbourhood |
| `--num_syn` | 100 | Synthetic samples per local point |
| `--num_local_points` | 20 | Number of local points to evaluate |
| `--num_eval_points` | 200 | Fresh evaluation points per local point |
| `--niterations` | 400 | PySR iterations for SLIME |
| `--seed` | 290402 | Random seed |
| `--save_path` | `results` | Base output directory |

Results saved to `results/{dataset}/J{J}_num_syn{N}/results.json`.

---

### Step 2b — In-depth J-sweep (chosen local points)

Used to analyse how neighbourhood size affects SLIME vs LIME for specific points of interest (e.g. non-degenerate points where the model is confident).

```bash
python scripts/train_slime_lime_indepth.py \
    --dataset breast_cancer \
    --local_point_idx 3 17 40 99 \
    --Js 8 16 32 64 128 \
    --num_syn 1000
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--dataset` | required | Dataset name |
| `--local_point_idx` | required | Row indices into X\_train (space-separated) |
| `--Js` | 8 16 32 64 128 | J values to sweep (space-separated) |
| `--num_syn` | 1000 | Synthetic samples per run |
| `--num_eval_points` | 200 | Fresh evaluation points per local point |
| `--niterations` | 400 | PySR iterations for SLIME |
| `--seed` | 290402 | Random seed |
| `--save_path` | `results_detail` | Base output directory |

Results saved to `results_detail/{dataset}/results.json`.

---

## Output format

### Benchmark results (`results.json`)

```json
[
  {
    "local_point_index": 40,
    "local_point": [...],
    "slime_equations": {
      "0": {"equation": "x0 * sin(x3) + 0.12", "loss": 0.003},
      "1": {"equation": "inv(x1 + x5)", "loss": 0.007}
    },
    "metrics": {
      "LIME": {"wce": 0.12, "wp_mse": 0.04, "agreement": 0.91},
      "SLIME": {"wce": 0.07, "wp_mse": 0.02, "agreement": 0.95},
      "local_variance": 0.18,
      "prediction_at_x": {
        "model": [0.08, 0.92],
        "lime":  [0.11, 0.89],
        "slime": [0.09, 0.91]
      }
    }
  }
]
```

### In-depth results (`results.json`)

```json
[
  {
    "local_point_index": 40,
    "local_point": [...],
    "J_sweep": [
      {
        "J": 8,
        "slime_equations": {"0": {"equation": "...", "loss": 0.001}, ...},
        "metrics": { ... }
      },
      {"J": 16, ...}
    ]
  }
]
```

---

## Metrics

### Classification

| Metric | Description |
|--------|-------------|
| `wce` | Kernel-weighted cross-entropy between surrogate and black-box model probabilities |
| `wp_mse` | Kernel-weighted MSE between surrogate and black-box probability vectors |
| `agreement` | Kernel-weighted fraction of points where surrogate and model agree on the argmax class |

### Regression

| Metric | Description |
|--------|-------------|
| `wr2` | Kernel-weighted R² (1 = perfect surrogate) |
| `wmae` | Kernel-weighted mean absolute error |
| `wmse` | Kernel-weighted mean squared error |
| `model_local_pred_variance` | Weighted variance of the black-box predictions over the local neighbourhood — provides scale for interpreting wmse/wmae |

### Shared

| Metric | Description |
|--------|-------------|
| `local_variance` | Variance of the sampled local evaluation points — larger J gives a wider neighbourhood |
| `prediction_at_x` | Model, LIME, and SLIME predictions at the exact local point of interest |

All kernel weights use a Gaussian kernel: `w = exp(-||z - x||² / var)` where `var` is estimated from the J nearest neighbours of x.

---

## Notes

- The MLP architecture is a two-hidden-layer ReLU network: `in_dim → hidden_dim → hidden_dim → out_dim`.
- SLIME runs PySR with binary operators `{+, *}` and unary operators `{1/x, sin, exp}` by default.
- PySR hall-of-fame CSV outputs (one per output dimension per run) are saved under `models/{dataset}/sr_outputs/` for inspection.
- Categorical features in OpenML datasets are one-hot encoded before training.
