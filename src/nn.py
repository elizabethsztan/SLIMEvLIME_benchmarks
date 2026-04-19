import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score


class MLP(nn.Module):
    def __init__(self, in_dim: int = 2, hidden_dim: int = 64, out_dim: int = 2):
        super().__init__()
        self.layer1 = nn.Linear(in_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, out_dim)

    def forward(self, x):
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        return self.output(x)


def init_model(in_dim: int, out_dim: int, hidden_dim: int = 64) -> MLP:
    return MLP(in_dim=in_dim, hidden_dim=hidden_dim, out_dim=out_dim)


def train(
    model: MLP,
    X_train: np.ndarray,
    y_train: np.ndarray,
    task: str,
    epochs: int = 200,
    lr: float = 1e-3,
    batch_size: int = 64,
) -> MLP:
    """
    Train model in-place and return it.

    Parameters
    ----------
    task : 'regression' or 'classification'
    """
    X_t = torch.tensor(X_train, dtype=torch.float32)

    if task == "classification":
        criterion = nn.CrossEntropyLoss()
        y_t = torch.tensor(y_train, dtype=torch.long)
    else:
        criterion = nn.MSELoss()
        y_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)

    loader = DataLoader(TensorDataset(X_t, y_t), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    return model


def eval_model(
    model: MLP,
    X: np.ndarray,
    y: np.ndarray,
    task: str,
    y_scaler=None,
) -> dict:
    """
    Evaluate model and return a metrics dict.

    Regression  : mse, r2, data_variance
    Classification: accuracy, data_variance

    If y_scaler is provided (regression only), predictions are inverse-transformed
    before computing metrics so that results are in the original target units.
    """
    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(X, dtype=torch.float32))

    if task == "regression":
        preds_np = preds.numpy().flatten()
        if y_scaler is not None:
            preds_np = y_scaler.inverse_transform(preds_np.reshape(-1, 1)).flatten()
        return {
            "mse": float(mean_squared_error(y, preds_np)),
            "r2": float(r2_score(y, preds_np)),
            "data_variance": float(np.var(y)),
        }
    else:
        probs = torch.softmax(preds, dim=1).numpy()
        preds_class = np.argmax(probs, axis=1)
        return {
            "accuracy": float(accuracy_score(y, preds_class)),
            "data_variance": float(np.var(y)),
        }
