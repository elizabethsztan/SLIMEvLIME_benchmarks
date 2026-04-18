## Dataset benchmark results

Fix `J = min(100, max(10, int(0.05 * n_train)))` — 5% of training set size, capped between 10 and 100.
Fix `num_synthetic = 1000`.
For 10 local points per dataset, record the following metrics:
- wce, wp_mse, agreement (for classification)
- wR2, wmae, wmse (for regression)
- local variance (contextualises neighbourhood width — larger J gives larger variance)
- model_local_pred_variance (regression only): weighted variance of the black-box model's predictions over the local evaluation points — gives the scale of the predictions so wmse/wmae can be interpreted meaningfully
- SLIME equation for each local point (! code not yet implemented to save this)
- prediction error at x: comparison of LIME, SLIME and actual model predicted value at the local point itself

## In-Depth Analysis on Breast Cancer

Use the dataset benchmark results to identify 4 non-degenerate local points (e.g. points where the model is reasonably confident, predicted probability > 0.7).

For each of those 4 points, sweep `J = 8, 16, 32, 64, 128` with `num_synthetic = 1000`.
Compare SLIME with LIME:
- Record wce, wp_mse, agreement at each J
- Record local variance at each J (confirms neighbourhood is widening)
- Record model_local_pred_variance at each J (not applicable for breast_cancer which is classification, but included for completeness if this analysis is repeated on a regression dataset)
- Record the SLIME equation at each J (shows how the expression changes as neighbourhood grows)
- Prediction error at x: comparison of LIME, SLIME and actual model at the local point itself
