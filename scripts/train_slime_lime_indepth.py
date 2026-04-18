import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.nn import MLP
from src.slime_lime import eval_LIME_SLIME, fit_LIME, fit_SLIME, get_slime_equations


def make_model_fn(model: MLP, task: str):
    model.eval()

    def fn(X: np.ndarray) -> np.ndarray:
        X_t = torch.tensor(X.astype(np.float32), dtype=torch.float32)
        with torch.no_grad():
            out = model(X_t)
        if task == "classification":
            return torch.softmax(out, dim=1).numpy()
        else:
            return out.numpy().flatten()

    return fn


def main():
    parser = argparse.ArgumentParser(
        description="In-depth SLIME vs LIME analysis: sweep J values for chosen local points."
    )
    parser.add_argument("--dataset", required=True, help="Dataset name")
    parser.add_argument(
        "--Js", nargs="+", type=int, default=[8, 16, 32, 64, 128],
        help="Nearest-neighbour values to sweep (e.g. --Js 8 16 32 64 128)",
    )
    parser.add_argument("--num_syn", type=int, default=1000, help="Synthetic samples per local point")
    parser.add_argument(
        "--local_point_idx", nargs="+", type=int, required=True,
        help="Row indices into X_train to use as local points (e.g. --local_point_idx 3 17 42 99)",
    )
    parser.add_argument("--num_eval_points", type=int, default=200, help="Fresh evaluation points per local point")
    parser.add_argument("--niterations", type=int, default=400, help="PySR iterations for SLIME")
    parser.add_argument("--seed", type=int, default=290402)
    parser.add_argument("--save_path", default="results_detail", help="Base directory for outputs")
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    data_dir = Path("datasets") / args.dataset
    model_dir = Path("models") / args.dataset

    # ------------------------------------------------------------------ load
    assert data_dir.exists(), (
        f"Data not found at {data_dir}. Run train_model.py --dataset {args.dataset} first."
    )
    assert model_dir.exists(), (
        f"Model not found at {model_dir}. Run train_model.py --dataset {args.dataset} first."
    )

    X_train = np.load(data_dir / "X_train.npy")
    meta = json.loads((data_dir / "meta.json").read_text())
    task: str = meta["task"]
    feature_names: list = meta["feature_names"]
    n_classes: int | None = meta.get("n_classes")

    config = json.loads((model_dir / "model_config.json").read_text())
    model = MLP(
        in_dim=config["in_dim"],
        hidden_dim=config["hidden_dim"],
        out_dim=config["out_dim"],
    )
    model.load_state_dict(torch.load(model_dir / "model.pth", weights_only=True))
    model_fn = make_model_fn(model, task)

    # ---------------------------------------------------------------- validate
    n_train = len(X_train)
    for idx in args.local_point_idx:
        assert 0 <= idx < n_train, (
            f"local_point_idx {idx} is out of range for X_train (n={n_train})."
        )

    sr_params = {"niterations": args.niterations}

    # ------------------------------------------------------------ main loop
    results_list = []

    for idx in args.local_point_idx:
        x = X_train[idx]
        print(f"\n=== Local point index {idx} ===")

        j_sweep = []

        for J in args.Js:
            print(f"  J={J} ...")

            sr_save_path = str(
                model_dir / "sr_outputs" / "indepth" / f"point_{idx}_J{J}"
            )

            slime_model = fit_SLIME(
                model_fn, x, X_train, task,
                J=J, num_syn=args.num_syn, sr_params=sr_params,
                save_path=sr_save_path,
            )

            lime_model = fit_LIME(
                model_fn, x, X_train, task,
                J=J, num_syn=args.num_syn,
                feature_names=feature_names, n_classes=n_classes,
            )

            metrics = eval_LIME_SLIME(
                model_fn, lime_model, slime_model,
                x=x, data=X_train, J=J,
                num_points=args.num_eval_points,
                task=task,
                seed=args.seed,
            )

            j_sweep.append({
                "J": J,
                "slime_equations": get_slime_equations(slime_model),
                "metrics": metrics,
            })
            print(f"    {metrics}")

        results_list.append({
            "local_point_index": idx,
            "local_point": x.tolist(),
            "J_sweep": j_sweep,
        })

    # ------------------------------------------------------------- save
    out_dir = Path(args.save_path) / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "results.json").write_text(json.dumps(results_list, indent=2))

    fitting_meta = {
        "dataset": args.dataset,
        "task": task,
        "Js": args.Js,
        "num_syn": args.num_syn,
        "local_point_indices": args.local_point_idx,
        "num_eval_points": args.num_eval_points,
        "niterations": args.niterations,
        "seed": args.seed,
    }
    (out_dir / "fitting_meta.json").write_text(json.dumps(fitting_meta, indent=2))
    print(f"\nResults saved to {out_dir}")


if __name__ == "__main__":
    main()
