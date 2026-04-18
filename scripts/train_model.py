import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.get_dataset import load_dataset, preprocess_data, split_data
from src.nn import MLP, eval_model, init_model, train


def main():
    parser = argparse.ArgumentParser(description="Train an MLP on a tabular dataset.")
    parser.add_argument("--dataset", required=True, help="Dataset name (see get_dataset.py)")
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=290402)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data_dir = Path("datasets") / args.dataset
    model_dir = Path("models") / args.dataset

    # ------------------------------------------------------------------ data
    if (data_dir / "X_train.npy").exists():
        print(f"Loading cached data from {data_dir}")
        X_train = np.load(data_dir / "X_train.npy")
        y_train = np.load(data_dir / "y_train.npy")
        X_test = np.load(data_dir / "X_test.npy")
        y_test = np.load(data_dir / "y_test.npy")
        meta = json.loads((data_dir / "meta.json").read_text())
        task = meta["task"]
        n_classes = meta.get("n_classes")
    else:
        print(f"Loading and preprocessing {args.dataset}...")
        X_df, y, task = load_dataset(args.dataset)
        X_np, y_np, feature_names, n_classes = preprocess_data(X_df, y, task)
        X_train, X_test, y_train, y_test = split_data(X_np, y_np)

        data_dir.mkdir(parents=True, exist_ok=True)
        np.save(data_dir / "X_train.npy", X_train)
        np.save(data_dir / "y_train.npy", y_train)
        np.save(data_dir / "X_test.npy", X_test)
        np.save(data_dir / "y_test.npy", y_test)
        meta = {"task": task, "feature_names": feature_names, "n_classes": n_classes}
        (data_dir / "meta.json").write_text(json.dumps(meta))
        print(f"Data cached to {data_dir}")

    # ----------------------------------------------------------------- model
    model_path = model_dir / "model.pth"
    config_path = model_dir / "model_config.json"

    if model_path.exists():
        print(f"Loading cached model from {model_path}")
        config = json.loads(config_path.read_text())
        model = MLP(
            in_dim=config["in_dim"],
            hidden_dim=config["hidden_dim"],
            out_dim=config["out_dim"],
        )
        model.load_state_dict(torch.load(model_path, weights_only=True))
    else:
        in_dim = X_train.shape[1]
        out_dim = n_classes if task == "classification" else 1
        model = init_model(in_dim=in_dim, out_dim=out_dim, hidden_dim=args.hidden_dim)

        print(f"Training MLP ({in_dim} -> {args.hidden_dim} -> {args.hidden_dim} -> {out_dim})...")
        model = train(
            model, X_train, y_train, task,
            epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
        )

        model_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), model_path)
        config = {"in_dim": in_dim, "hidden_dim": args.hidden_dim, "out_dim": out_dim, "task": task}
        config_path.write_text(json.dumps(config))
        print(f"Model saved to {model_path}")

    # --------------------------------------------------------------- evaluate
    metrics_train = eval_model(model, X_train, y_train, task)
    metrics_test = eval_model(model, X_test, y_test, task)
    print(f"Train : {metrics_train}")
    print(f"Test  : {metrics_test}")

    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "metrics_train.json").write_text(json.dumps(metrics_train))
    (model_dir / "metrics_test.json").write_text(json.dumps(metrics_test))


if __name__ == "__main__":
    main()
