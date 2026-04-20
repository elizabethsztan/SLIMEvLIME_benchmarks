import numpy as np
import pandas as pd
from sklearn import datasets
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

# ── sklearn built-ins (no download required) ──────────────────────────────────
SKLEARN_LOADERS = {
    "iris":          datasets.load_iris,
    "wine":          datasets.load_wine,
    "breast_cancer": datasets.load_breast_cancer,
    "california":    datasets.fetch_california_housing,
    "covertype":     datasets.fetch_covtype,
}

# ── OpenML datasets (fetched via fetch_openml, cached locally) ────────────────
# name → (openml_name, version, task)  OR  (data_id, None, task) to fetch by ID.
# Fetching by data_id is more robust when the name/version is ambiguous.
OPENML_DATASETS = {
    "adult":          ("adult",    2,    "classification"),  # Census Income, mixed types
    "german_credit":  ("credit-g", 1,    "classification"),  # German Credit (Hofmann)
    "pima_diabetes":  ("diabetes", 1,    "classification"),  # Pima Indians Diabetes (binary clf)
    "concrete":       (4353,       None, "regression"),      # Concrete Compressive Strength (Yeh 1998)
}


def load_dataset(name: str) -> tuple[pd.DataFrame, pd.Series, str]:
    """
    Load a tabular dataset by name.

    Returns
    -------
    X : pd.DataFrame
    y : pd.Series
    task : str  — "classification" or "regression"
    """
    name = name.lower().strip()

    # ── sklearn built-ins ────────────────────────────────────────────────────
    if name in SKLEARN_LOADERS:
        bunch = SKLEARN_LOADERS[name]()
        X = pd.DataFrame(bunch.data, columns=bunch.feature_names)
        y = pd.Series(bunch.target, name="target")
        task = "regression" if name in {"california"} else "classification"
        return X, y, task

    # ── OpenML ───────────────────────────────────────────────────────────────
    if name in OPENML_DATASETS:
        oml_id_or_name, version, task = OPENML_DATASETS[name]
        if version is None:
            bunch = fetch_openml(data_id=oml_id_or_name, as_frame=True, parser="pandas")
        else:
            bunch = fetch_openml(name=oml_id_or_name, version=version, as_frame=True, parser="pandas")
        X = bunch.data
        y = bunch.target
        # Some OpenML datasets have no designated target column; fall back to the last column.
        if y is None:
            y = X.iloc[:, -1]
            X = X.iloc[:, :-1]
        return X, y, task

    available = sorted(list(SKLEARN_LOADERS) + list(OPENML_DATASETS))
    raise ValueError(
        f"Unknown dataset '{name}'. Available: {available}"
    )


def preprocess_data(
    X: pd.DataFrame,
    y: pd.Series,
    task: str,
) -> tuple[np.ndarray, np.ndarray, list[str], int | None]:
    """
    One-hot encode categorical columns and return numpy arrays.

    Returns
    -------
    X_np         : float64 array, shape (n, d)
    y_np         : int64 (classification) or float64 (regression) array, shape (n,)
    feature_names: list of column names after encoding
    n_classes    : number of classes for classification, None for regression
    """
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = X.select_dtypes(exclude=["object", "category"]).columns.tolist()

    if cat_cols:
        enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore", dtype=np.float64)
        X_cat = enc.fit_transform(X[cat_cols])
        cat_feature_names = enc.get_feature_names_out(cat_cols).tolist()
        X_num = X[num_cols].to_numpy(dtype=np.float64)
        X_np = np.concatenate([X_num, X_cat], axis=1)
        feature_names = num_cols + cat_feature_names
    else:
        X_np = X.to_numpy(dtype=np.float64)
        feature_names = X.columns.tolist()

    X_np = np.nan_to_num(X_np, nan=0.0)

    if task == "classification":
        codes, _ = pd.factorize(y)
        y_np = codes.astype(np.int64)
        n_classes = int(y_np.max()) + 1
    else:
        y_numeric = pd.to_numeric(y, errors="coerce")
        y_np = np.nan_to_num(np.asarray(y_numeric, dtype=np.float64), nan=0.0)
        n_classes = None

    return X_np, y_np, feature_names, n_classes


def split_data(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split into train/test sets (80/20 by default)."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state)