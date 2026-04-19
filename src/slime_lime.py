import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from symtorch import SymbolicModel


# ---------------------------------------------------------------------------
# SLIME
# ---------------------------------------------------------------------------

def fit_SLIME(
    model_fn,
    x: np.ndarray,
    data: np.ndarray,
    task: str,
    J: int,
    num_syn: int,
    sr_params: dict | None = None,
    save_path: str | None = None,
) -> SymbolicModel:
    """
    Fit a SLIME (Symbolic Local Interpretable Model-agnostic Explanations)
    surrogate around point x using SymTorch.

    Parameters
    ----------
    model_fn  : callable (n, d) -> (n,) for regression or (n, C) for classification
    x         : point of interest, shape (d,)
    data      : reference training data, shape (n, d)
    task      : 'regression' or 'classification'
    J         : number of nearest neighbours
    num_syn   : number of synthetic perturbation samples
    sr_params : optional PySR parameter overrides
    save_path : directory for PySR output files (e.g. hall-of-fame CSVs); None = no save

    Returns
    -------
    SymbolicModel already switched to symbolic (SLIME) mode
    """
    slime_params = {
        "x": x,
        "J_nn": J,
        "num_synthetic": num_syn,
        "real_weighting": 1.0,
    }
    sym = SymbolicModel(model_fn, block_name="slime_local")
    sym.distill(data, SLIME=True, slime_params=slime_params, sr_params=sr_params, save_path=save_path)
    sym.switch_to_symbolic(SLIME=True)
    return sym


# ---------------------------------------------------------------------------
# LIME
# ---------------------------------------------------------------------------

class LIMEPredictor:
    """
    Thin wrapper around a fitted LIME explanation that exposes a predict()
    method working in the original feature space.

    For regression  : predict() returns shape (n,)
    For classification: predict() returns shape (n, C) probabilities
    """

    def __init__(
        self,
        explainer,
        explanation,
        task: str,
        n_features: int,
        n_classes: int | None = None,
    ):
        self.explainer = explainer
        self.explanation = explanation
        self.task = task
        self.n_features = n_features
        self.n_classes = n_classes

    def predict(self, X: np.ndarray) -> np.ndarray:
        # LIME's internal scaler is StandardScaler(with_mean=False)
        X_scaled = self.explainer.scaler.transform(X.astype(np.float64))

        if self.task == "regression":
            # LIME stores regression results under key 1
            intercept = self.explanation.intercept[1]
            coef_dict = dict(self.explanation.local_exp[1])
            coef = np.array([coef_dict.get(i, 0.0) for i in range(self.n_features)])
            return X_scaled @ coef + intercept

        else:
            # One Ridge per class; reconstruct scores then softmax
            scores = np.zeros((len(X), self.n_classes))
            for label in range(self.n_classes):
                if label in self.explanation.local_exp:
                    intercept = self.explanation.intercept[label]
                    coef_dict = dict(self.explanation.local_exp[label])
                    coef = np.array(
                        [coef_dict.get(i, 0.0) for i in range(self.n_features)]
                    )
                    scores[:, label] = X_scaled @ coef + intercept
            # Simplex projection: clamp to [0,1] then renormalise.
            # Surrogates are trained against softmax probabilities so their raw
            # outputs are already approximately valid probabilities; applying
            # softmax to them would treat them as logits and distort calibrated
            # values (e.g. (0.8, 0.2) → (0.65, 0.35)).
            return _simplex_project(scores)


def fit_LIME(
    model_fn,
    x: np.ndarray,
    data: np.ndarray,
    task: str,
    J: int,
    num_syn: int,
    feature_names: list[str],
    n_classes: int | None = None,
) -> LIMEPredictor:
    """
    Fit a LIME surrogate around point x.

    Parameters
    ----------
    model_fn      : same contract as fit_SLIME
    x             : point of interest, shape (d,)
    data          : reference training data, shape (n, d)
    task          : 'regression' or 'classification'
    J, num_syn    : controls num_samples passed to LIME (J + num_syn)
    feature_names : column names after one-hot encoding
    n_classes     : number of classes (classification only)

    Returns
    -------
    LIMEPredictor wrapper with a predict() method
    """
    from lime.lime_tabular import LimeTabularExplainer

    n_features = data.shape[1]
    num_samples = J + num_syn
    mode = "regression" if task == "regression" else "classification"

    explainer = LimeTabularExplainer(
        training_data=data.astype(np.float64),
        mode=mode,
        feature_names=feature_names,
        discretize_continuous=False,
    )

    if task == "regression":
        explanation = explainer.explain_instance(
            x.astype(np.float64),
            model_fn,
            num_samples=num_samples,
            num_features=n_features,
        )
    else:
        explanation = explainer.explain_instance(
            x.astype(np.float64),
            model_fn,
            num_samples=num_samples,
            num_features=n_features,
            top_labels=n_classes,
        )

    return LIMEPredictor(explainer, explanation, task, n_features, n_classes)


# ---------------------------------------------------------------------------
# Shared local neighbourhood generation
# ---------------------------------------------------------------------------

def generate_local_points(
    data: np.ndarray,
    x: np.ndarray,
    J: int,
    num_points: int,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate evaluation points around x using the same distribution as SLIME.

    Finds J nearest neighbours of x in `data` to estimate per-feature
    variance, then draws `num_points` fresh samples from that Gaussian.
    Kernel weights reflect proximity to x (same formula as SymTorch SLIME).

    Parameters
    ----------
    data       : reference dataset, shape (n, d)
    x          : point of interest, shape (d,)
    J          : number of nearest neighbours used for variance estimation
    num_points : number of evaluation points to sample
    seed       : RNG seed for reproducibility

    Returns
    -------
    X_local : shape (num_points, d)
    w       : kernel weights, shape (num_points,)
    """
    rng = np.random.default_rng(seed)

    # Per-feature variance from J nearest neighbours, halved (matches SymTorch)
    nbrs = NearestNeighbors(n_neighbors=J, metric="euclidean").fit(data)
    _, indices = nbrs.kneighbors(x.reshape(1, -1))
    nn_data = data[indices[0]]
    var = np.var(nn_data, axis=0, ddof=1) / 2
    var = np.maximum(var, 1e-8)

    X_local = rng.normal(loc=x, scale=np.sqrt(var), size=(num_points, len(x)))

    # Gaussian kernel: w = exp(-||z - x||^2 / var), Mahalanobis-like
    dist_sq = np.sum((X_local - x) ** 2 / var, axis=1)
    w = np.exp(-dist_sq)

    return X_local.astype(np.float64), w


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def eval_LIME_SLIME(
    model_fn,
    lime_model: LIMEPredictor,
    slime_model: SymbolicModel,
    x: np.ndarray,
    data: np.ndarray,
    J: int,
    num_points: int,
    task: str,
    seed: int | None = None,
) -> dict:
    """
    Evaluate LIME and SLIME surrogates on a fresh set of local points drawn
    from the same neighbourhood distribution used during fitting.

    Parameters
    ----------
    model_fn   : black-box model callable
    lime_model : fitted LIMEPredictor
    slime_model: fitted SymbolicModel (already in symbolic mode)
    x          : point of interest
    data       : reference dataset (used only for neighbourhood estimation)
    J          : nearest-neighbour count for neighbourhood estimation
    num_points : number of fresh evaluation points
    task       : 'regression' or 'classification'
    seed       : RNG seed

    Returns
    -------
    dict with keys 'LIME', 'SLIME' (each a metrics dict), and 'local_variance'
    """
    X_local, w = generate_local_points(data, x, J, num_points, seed=seed)

    # ---- black-box predictions ----
    y_model = model_fn(X_local)

    # ---- LIME predictions ----
    y_lime = lime_model.predict(X_local)

    # ---- SLIME predictions ----
    with torch.no_grad():
        raw = slime_model(torch.tensor(X_local, dtype=torch.float32))
    y_slime = raw.numpy() if isinstance(raw, torch.Tensor) else np.array(raw)

    metrics = {}

    if task == "regression":
        y_model = np.asarray(y_model).flatten()
        y_slime = y_slime.flatten()

        w_sum = w.sum()
        y_wmean = np.sum(w * y_model) / w_sum

        w_var_y = np.sum(w * (y_model - y_wmean) ** 2) / w_sum
        metrics["model_local_pred_variance"] = float(w_var_y)

        for name, y_sur in [("LIME", y_lime), ("SLIME", y_slime)]:
            residuals = y_model - y_sur
            # wr2 is undefined when the model is locally constant (w_var_y=0);
            # dividing by zero would silently produce NaN in the results JSON.
            wr2 = (
                None if w_var_y < 1e-12
                else float(1.0 - np.sum(w * residuals**2) / (w_var_y * w_sum))
            )
            wmae = np.sum(w * np.abs(residuals)) / w_sum
            wmse = np.sum(w * residuals**2) / w_sum
            metrics[name] = {"wr2": wr2, "wmae": float(wmae), "wmse": float(wmse)}

    else:  # classification
        # Simplex-project surrogate outputs: surrogates are trained against
        # probabilities so their outputs are already approximately valid;
        # softmax would treat them as logits and distort calibrated values.
        y_slime = _simplex_project(y_slime)

        eps = 1e-12
        w_sum = w.sum()

        for name, P_sur in [("LIME", y_lime), ("SLIME", y_slime)]:
            wce = -np.sum(w[:, None] * y_model * np.log(P_sur + eps)) / w_sum
            wp_mse = np.sum(w[:, None] * (y_model - P_sur) ** 2) / w_sum
            agree = np.sum(
                w * (np.argmax(y_model, axis=1) == np.argmax(P_sur, axis=1))
            ) / w_sum
            metrics[name] = {
                "wce": float(wce),
                "wp_mse": float(wp_mse),
                "agreement": float(agree),
            }

    # Mean per-feature variance of the evaluation points — a meaningful measure
    # of neighbourhood size.  (np.var(X_local) with no axis argument would
    # flatten the matrix and mix feature-scale effects with spatial spread.)
    metrics["local_variance"] = float(np.mean(np.var(X_local, axis=0)))

    # ---- prediction at x itself ----
    # Compares how closely LIME and SLIME reproduce the model's output at the
    # exact local point of interest (not averaged over the neighbourhood).
    x_2d = x.reshape(1, -1)
    model_pred_x = np.asarray(model_fn(x_2d))
    lime_pred_x = np.asarray(lime_model.predict(x_2d.astype(np.float64)))
    with torch.no_grad():
        raw_x = slime_model(torch.tensor(x_2d, dtype=torch.float32))
    slime_pred_x = raw_x.numpy() if isinstance(raw_x, torch.Tensor) else np.array(raw_x)

    eps = 1e-12
    if task == "classification":
        slime_pred_x = _simplex_project(slime_pred_x.reshape(1, -1))
        p_model = model_pred_x.flatten()
        p_lime  = lime_pred_x.flatten()
        p_slime = slime_pred_x.flatten()
        point_metrics = {}
        for name, p_sur in [("LIME", p_lime), ("SLIME", p_slime)]:
            point_metrics[name] = {
                "prob_mse":      float(np.sum((p_model - p_sur) ** 2)),
                "cross_entropy": float(-np.sum(p_model * np.log(p_sur + eps))),
                "kl_div":        float(np.sum(p_model * np.log((p_model + eps) / (p_sur + eps)))),
            }
        metrics["prediction_at_x"] = {
            "model": p_model.tolist(),
            "lime":  p_lime.tolist(),
            "slime": p_slime.tolist(),
            "metrics": point_metrics,
        }
    else:
        y_m = float(model_pred_x.flat[0])
        y_l = float(lime_pred_x.flat[0])
        y_s = float(np.asarray(slime_pred_x).flat[0])
        point_metrics = {}
        for name, y_sur in [("LIME", y_l), ("SLIME", y_s)]:
            point_metrics[name] = {
                "mae": float(abs(y_m - y_sur)),
                "mse": float((y_m - y_sur) ** 2),
            }
        metrics["prediction_at_x"] = {
            "model": y_m,
            "lime":  y_l,
            "slime": y_s,
            "metrics": point_metrics,
        }

    return metrics


def get_lime_equations(lime_model: LIMEPredictor, feature_names: list[str]) -> dict[str, dict]:
    """
    Extract LIME linear equations as human-readable strings in original feature space.

    LIME fits a linear model in scaled space (StandardScaler with_mean=False):
        y ≈ intercept + Σ coef_i * (X_i / scale_i)
    so the effective coefficient in original space is coef_i / scale_i.

    For regression : one entry with key "0".
    For classification: one entry per class (keys "0", "1", ..., "C-1").

    Returns
    -------
    dict mapping str(output_index) -> {"equation": str, "n_vars": int}
    """
    scale = lime_model.explainer.scaler.scale_

    # Map external output index -> LIME explanation label key
    if lime_model.task == "regression":
        label_map = {0: 1}  # LIME regression stores results under key 1
    else:
        label_map = {lbl: lbl for lbl in sorted(lime_model.explanation.local_exp.keys())}

    equations = {}
    for ext_idx, lime_label in label_map.items():
        if lime_label not in lime_model.explanation.local_exp:
            equations[str(ext_idx)] = {"equation": "unavailable", "n_vars": 0}
            continue

        intercept = lime_model.explanation.intercept[lime_label]
        coef_dict = dict(lime_model.explanation.local_exp[lime_label])

        terms = []
        n_vars = 0
        for i in range(lime_model.n_features):
            coef = coef_dict.get(i, 0.0)
            if abs(coef) > 1e-10:
                eff = coef / scale[i]
                if eff >= 0:
                    terms.append(f"+ {eff:.6g} * {feature_names[i]}")
                else:
                    terms.append(f"- {abs(eff):.6g} * {feature_names[i]}")
                n_vars += 1

        parts = [f"{intercept:.6g}"] + terms
        equations[str(ext_idx)] = {"equation": " ".join(parts), "n_vars": n_vars}

    return equations


def pick_complexity_by_lime_vars(
    slime_model: SymbolicModel,
    lime_model: LIMEPredictor,
    n_features: int,
) -> list[int]:
    """
    Select per-dimension SLIME equation complexities guided by non-zero LIME variable counts.

    For each output dimension, counts the number of non-zero LIME coefficients k,
    then scans the SLIME Pareto front (ascending complexity) to find the first
    equation whose complexity is strictly greater than k.  Falls back to the
    highest available complexity if no such equation exists.

    Parameters
    ----------
    slime_model : SymbolicModel with SLIME_pysr_regressor populated
    lime_model  : fitted LIMEPredictor
    n_features  : total number of input features

    Returns
    -------
    List of integer complexities, one per output dimension (sorted by dim key).
    """
    complexities = []
    for dim, reg in sorted(slime_model.SLIME_pysr_regressor.items()):
        # Regression: LIME stores its single Ridge under key 1; SLIME dim 0 ↔ LIME label 1.
        # Classification: SLIME dim i ↔ LIME class label i.
        lime_label = 1 if lime_model.task == "regression" else dim

        if lime_label in lime_model.explanation.local_exp:
            coef_dict = dict(lime_model.explanation.local_exp[lime_label])
            k = sum(1 for i in range(n_features) if abs(coef_dict.get(i, 0.0)) > 1e-10)
        else:
            k = n_features  # fallback: treat as if all features used

        eqs = reg.equations_.sort_values("complexity")
        chosen = None
        for _, row in eqs.iterrows():
            if int(row["complexity"]) > k:
                chosen = int(row["complexity"])
                break
        if chosen is None:
            chosen = int(eqs["complexity"].max())

        complexities.append(chosen)

    return complexities


def get_slime_equations_complexity_range(slime_model: SymbolicModel) -> dict[str, dict]:
    """
    Return all equations on the SLIME Pareto front for each output dimension,
    sorted by ascending complexity.

    The result is a nested dict easy to read in JSON:
        {str(dim): {str(complexity): {"equation": str, "loss": float}, ...}, ...}
    """
    result = {}
    for dim, reg in sorted(slime_model.SLIME_pysr_regressor.items()):
        eqs = reg.equations_.sort_values("complexity")
        dim_result = {}
        for _, row in eqs.iterrows():
            c = int(row["complexity"])
            dim_result[str(c)] = {
                "equation": str(row["equation"]),
                "loss": float(row["loss"]),
            }
        result[str(dim)] = dim_result
    return result


def get_slime_equations_at_complexity(
    slime_model: SymbolicModel, complexities: list[int]
) -> dict[str, dict]:
    """
    Extract the SLIME equation string at each specified complexity level.

    Parameters
    ----------
    slime_model  : SymbolicModel with SLIME_pysr_regressor populated
    complexities : per-dimension complexity values (same order as sorted dim keys)

    Returns
    -------
    dict mapping str(dim_index) -> {"equation": str, "complexity": int, "loss": float | None}
    """
    equations = {}
    for (dim, reg), c in zip(sorted(slime_model.SLIME_pysr_regressor.items()), complexities):
        rows = reg.equations_[reg.equations_["complexity"] == c]
        if rows.empty:
            equations[str(dim)] = {"equation": "unavailable", "complexity": c, "loss": None}
        else:
            row = rows.iloc[0]
            equations[str(dim)] = {
                "equation": str(row["equation"]),
                "complexity": c,
                "loss": float(row["loss"]),
            }
    return equations


def get_slime_equations(slime_model: SymbolicModel) -> dict[str, dict]:
    """
    Extract the best symbolic equation string(s) from a fitted SLIME model.

    Uses the same selection logic as show_symbolic_expression(): the Pareto-front
    best equation per output dimension, as returned by regressor.get_best().

    For regression there is one entry (key "0"); for classification there is one
    entry per class (keys "0", "1", ..., "C-1").

    Returns
    -------
    dict mapping str(dim_index) -> {"equation": str, "loss": float}
    """
    equations = {}
    for dim, reg in slime_model.SLIME_pysr_regressor.items():
        try:
            best = reg.get_best()
            equations[str(dim)] = {
                "equation": str(best["equation"]),
                "loss": float(best["loss"]),
            }
        except Exception as e:
            equations[str(dim)] = {"equation": f"unavailable ({e})", "loss": None}
    return equations


def _simplex_project(x: np.ndarray) -> np.ndarray:
    """Project row-wise onto the probability simplex.

    Clamps values to [0, 1] then L1-normalises each row.  This is the correct
    normalisation when the inputs are already approximate probabilities (e.g.
    surrogate outputs trained against softmax targets): it minimally distorts
    calibrated values, unlike softmax which treats them as logits.
    """
    x = np.clip(x, 0.0, 1.0)
    row_sums = x.sum(axis=1, keepdims=True)
    # Fallback to uniform if all classes are clamped to zero
    row_sums = np.where(row_sums < 1e-12, 1.0, row_sums)
    return x / row_sums
