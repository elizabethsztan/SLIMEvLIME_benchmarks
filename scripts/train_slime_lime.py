import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from symtorch import SymbolicModel
from src.nn import MLP
from src.slime_lime import (
    eval_LIME_SLIME, fit_LIME, fit_SLIME,
    get_slime_equations, get_slime_equations_complexity_range,
    get_lime_equations,
)


def make_model_fn(model: MLP, task: str, scaler=None):
    """
    Wrap the MLP as a numpy-compatible callable suitable for both SLIME and LIME.

    Regression     : returns shape (n,)
    Classification : returns shape (n, C) softmax probabilities

    If `scaler` is provided (a fitted sklearn scaler), it is applied to X before
    the forward pass so that SLIME/LIME can operate in the original feature space
    while the model still receives correctly-scaled input.
    """
    model.eval()

    def fn(X: np.ndarray) -> np.ndarray:
        if scaler is not None:
            X = scaler.transform(X)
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
        description="Compare SLIME and LIME local surrogates on a pre-trained MLP."
    )
    parser.add_argument("--dataset", required=True, help="Dataset name")
    parser.add_argument("--save_path", default="results", help="Base directory for outputs")
    parser.add_argument("--J", type=int, default=None, help="Nearest neighbours for SLIME neighbourhood (default: min(100, max(10, int(0.05 * n_train))))")
    parser.add_argument("--num_syn", type=int, default=500, help="Synthetic samples per local point")
    parser.add_argument("--num_local_points", type=int, default=5, help="Local points to evaluate")
    parser.add_argument("--num_eval_points", type=int, default=500, help="Fresh evaluation points per local point")
    parser.add_argument("--niterations", type=int, default=600, help="PySR iterations for SLIME")
    parser.add_argument("--seed", type=int, default=290402)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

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

    if args.J is None:
        args.J = min(100, max(10, int(0.05 * len(X_train))))
        print(f"J not specified — using J={args.J} (5% of n_train={len(X_train)})")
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
    scaler = joblib.load(model_dir / "scaler.pkl") if config.get("scaled") else None
    if scaler is not None:
        print("Feature scaler loaded — will be applied inside model_fn.")
    model_fn = make_model_fn(model, task, scaler=scaler)

    # ------------------------------------------------------- local points
    indices = rng.choice(len(X_train), size=args.num_local_points, replace=False)
    local_points = X_train[indices]

    sr_params = {
        "niterations": args.niterations,
        "complexity_of_operators": {"sin": 3, "exp": 3},
        "constraints": {"sin": 1, "exp": 1},
        "nested_constraints": {"sin": {"sin": 0, "exp": 0}, "exp": {"sin": 0, "exp": 0}},
    }

    # --------------------------------------------------------- main loop
    results_list = []
    results_complexity_list = []

    for i, x in enumerate(local_points):
        print(f"\n[{i + 1}/{args.num_local_points}] Local point index {indices[i]}")

        sr_save_path = str(
            model_dir / "sr_outputs" / "benchmark" / f"point_{int(indices[i])}"
        )
        slime_save_file = Path(sr_save_path) / "slime_model.pth"

        if slime_save_file.exists():
            print(f"  Loading cached SLIME model from {slime_save_file}")
            slime_model = SymbolicModel(model_fn, block_name="slime_local")
            slime_model.load_state_dict(torch.load(slime_save_file, weights_only=False))
        else:
            slime_model = fit_SLIME(
                model_fn, x, X_train, task,
                J=args.J, num_syn=args.num_syn, sr_params=sr_params,
                save_path=sr_save_path,
            )
            Path(sr_save_path).mkdir(parents=True, exist_ok=True)
            torch.save(slime_model.state_dict(), slime_save_file)

        # Ensure best-equation mode (idempotent after fresh fit; required after load)
        slime_model.switch_to_symbolic(SLIME=True)

        lime_model = fit_LIME(
            model_fn, x, X_train, task,
            J=args.J, num_syn=args.num_syn,
            feature_names=feature_names, n_classes=n_classes,
        )

        # --- Original metrics (best equation) ---
        metrics = eval_LIME_SLIME(
            model_fn, lime_model, slime_model,
            x=x, data=X_train, J=args.J,
            num_points=args.num_eval_points,
            task=task,
            seed=args.seed + i,
        )

        lime_equations = get_lime_equations(lime_model, feature_names)

        results_list.append({
            "local_point_index": int(indices[i]),
            "local_point": x.tolist(),
            "slime_equations": get_slime_equations(slime_model),
            "lime_equations": lime_equations,
            "metrics": metrics,
        })
        print(f"  {metrics}")

        # --- Complexity-guided evaluations (k, k+1, k+2, k+3 Pareto levels) ---
        complexity_range = get_slime_equations_complexity_range(slime_model)
        dims = sorted(slime_model.SLIME_pysr_regressor.keys())
        dim_complexity_lists = {
            dim: sorted(int(c) for c in complexity_range[str(dim)])
            for dim in dims
        }
        n_evals = max(len(lst) for lst in dim_complexity_lists.values())

        evaluations = []
        for eval_idx in range(n_evals):
            complexities_used = [
                dim_complexity_lists[dim][min(eval_idx, len(dim_complexity_lists[dim]) - 1)]
                for dim in dims
            ]
            slime_model.switch_to_symbolic(complexity=complexities_used, SLIME=True)
            metrics_c = eval_LIME_SLIME(
                model_fn, lime_model, slime_model,
                x=x, data=X_train, J=args.J,
                num_points=args.num_eval_points,
                task=task,
                seed=args.seed + i,
            )
            evaluations.append({
                "complexities_used": {str(dim): c for dim, c in zip(dims, complexities_used)},
                "slime_equations": {
                    str(dim): complexity_range[str(dim)].get(str(c), {"equation": "unavailable", "loss": None})
                    for dim, c in zip(dims, complexities_used)
                },
                "metrics": metrics_c,
            })
            print(f"  (eval {eval_idx}, complexities={complexities_used}) {metrics_c}")

        results_complexity_list.append({
            "local_point_index": int(indices[i]),
            "local_point": x.tolist(),
            "lime_equations": lime_equations,
            "evaluations": evaluations,
        })

    # ------------------------------------------------------------ save
    out_dir = Path(args.save_path) / args.dataset / f"J{args.J}_num_syn{args.num_syn}"
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "results.json").write_text(json.dumps(results_list, indent=2))
    (out_dir / "results_complexity.json").write_text(json.dumps(results_complexity_list, indent=2))

    fitting_meta = {
        "dataset": args.dataset,
        "task": task,
        "J": args.J,
        "num_syn": args.num_syn,
        "num_local_points": args.num_local_points,
        "num_eval_points": args.num_eval_points,
        "niterations": args.niterations,
        "seed": args.seed,
    }
    (out_dir / "fitting_meta.json").write_text(json.dumps(fitting_meta, indent=2))
    print(f"\nResults saved to {out_dir}")


if __name__ == "__main__":
    main()
