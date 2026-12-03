# readout.py: the linear readout

## What this file is
The **only trained component** in the whole pipeline:

```
512 device states  →  standardise  →  logistic regression  →  class (1 of 10)
```

That is the reservoir-computing contract. The reservoir (the physics) is fixed, and only a linear map from its states to the classes is learned. Training is cheap (seconds), so many device settings can be compared.

## Why each piece is there

| Piece | Why |
|---|---|
| **`StandardScaler`** | Rescales each feature to mean 0, std 1 using **training data only**. Counts run into the hundreds while device states are 0–1. Without scaling, the regulariser would penalise methods unequally, and the comparison would partly measure feature scale rather than information. |
| **Logistic regression (multinomial, L2, `C="auto"`)** | A linear classifier: one weight vector per class over the 512 features. "Linear" is what makes the comparison meaningful. Any nonlinear processing has to come from the reservoir, not the readout. |
| **Stratified k-fold CV (default 5 folds)** | CIFAR10-DVS has no official train/test split. k-fold uses every sample for testing exactly once and gives a **mean ± std**. If two methods differ by less than about one std, don't claim one is better. |
| **Same folds (`seed`) for every method** | A paired comparison: every feature set is tested on exactly the same held-out samples. |

## Output of `evaluate(...)`
```python
{
  "test_acc_mean": 0.41,     # mean test accuracy over the folds
  "test_acc_std": 0.012,     # spread across folds (the error bar)
  "train_acc_mean": 0.55,    # big gap to test means overfitting
  "folds": 5, "n_samples": 10000, "n_features": 512,
  "confusion": ...           # optional, which classes get confused
}
```

## Regularisation: `C="auto"` (new default)
With `C = 1.0` every method scored **100% on its own training clips** and much less on unseen ones: a textbook overfit (512+ features, a few hundred clips). `C="auto"` fixes this with **nested cross-validation**:

```
outer fold k:  train clips ──► inner 3-fold CV over C ∈ {0.001 … 1} ──► best C ──► refit on all train clips
               test clips  ──► scored once, never used to choose C
```

`fit_readout(X, y, C)` does the inner part; `evaluate` reports the median chosen C as `C_median`. Every feature set goes through the same procedure, so the comparison stays fair.

Effect on the synthetic task (150 clips per class, 5 folds):

| method (best τ) | C = 1 | C = auto |
|---|---|---|
| memristor | 78.3% | **89.0%** |
| time since last event | 79.5% | **93.0%** |
| leaky | 76.5% | 77.7% |
| counts (should stay at chance) | 21.8% | 22.8% |

Counts staying at chance is the leakage check: tuning didn't invent information. `--C 1` reproduces the old behaviour.

## Choices you might be asked about
- **Why not ridge regression (as in many RC papers)?** Both are linear. Logistic regression is the standard choice for multi-class classification and outputs probabilities. Switching is a one-line change in `make_readout`.
- **`folds = 1`** gives a single 80/20 split. It is quicker for debugging, but gives no error estimate, so it is not suitable for final results.
