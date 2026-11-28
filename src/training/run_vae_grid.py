"""Run a Cartesian grid of VAE latent sizes, beta values, and reconstruction objectives.

Example from the repository root::

    python -m src.training.run_vae_grid \
        --data data/processed/imagenet10_64_rgb.npz \
        --runs-dir results/local_vae/runs \
        --checkpoints-dir results/local_vae/checkpoints
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import subprocess
import sys
import tempfile
from itertools import product
from pathlib import Path

import yaml

METHODS = ("gaussian", "laplace", "mse")


def _parse_latent_dims(value: str) -> list[int]:
    try:
        dimensions = [int(item.strip()) for item in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "latent dimensions must be comma-separated integers"
        ) from exc
    if not dimensions or any(dimension <= 0 for dimension in dimensions):
        raise argparse.ArgumentTypeError("latent dimensions must all be positive")
    if len(set(dimensions)) != len(dimensions):
        raise argparse.ArgumentTypeError("latent dimensions must not contain duplicates")
    return dimensions


def _parse_betas(value: str) -> list[float]:
    try:
        betas = [float(item.strip()) for item in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "beta values must be comma-separated numbers"
        ) from exc
    if not betas or any(not math.isfinite(beta) or beta < 0 for beta in betas):
        raise argparse.ArgumentTypeError("beta values must be finite and non-negative")
    if len(set(betas)) != len(betas):
        raise argparse.ArgumentTypeError("beta values must not contain duplicates")
    return betas


def _parse_methods(value: str) -> list[str]:
    methods = [item.strip().lower() for item in value.split(",")]
    if not methods or any(method not in METHODS for method in methods):
        raise argparse.ArgumentTypeError(
            f"methods must be selected from: {', '.join(METHODS)}"
        )
    if len(set(methods)) != len(methods):
        raise argparse.ArgumentTypeError("methods must not contain duplicates")
    return methods


def _beta_slug(beta: float) -> str:
    return format(beta, "g").replace("-", "m").replace(".", "p")


def _run_id(prefix: str, method: str, latent_dim: int, beta: float) -> str:
    return f"{prefix}_{method}_z{latent_dim}_b{_beta_slug(beta)}"


def _write_comparison(run_dir: Path, run_ids: list[str], output_path: Path) -> None:
    columns = (
        "run_id", "status", "reconstruction_method", "latent_dim", "beta",
        "val_mse_per_pixel", "val_reconstruction", "val_kl",
        "val_objective_beta1", "active_units", "training_time_s",
    )
    rows = []
    for run_id in run_ids:
        path = run_dir / f"{run_id}.json"
        if not path.is_file():
            raise FileNotFoundError(f"Expected run record was not created: {path}")
        run = json.loads(path.read_text(encoding="utf-8"))
        if run.get("status") != "finished":
            raise RuntimeError(
                f"Run {run_id} did not finish successfully: {run.get('status')}"
            )
        config = run["config"]
        metrics = run.get("metrics", {})
        rows.append({
            "run_id": run_id,
            "status": run.get("status"),
            "reconstruction_method": config["objective"]["reconstruction_likelihood"],
            "latent_dim": config["model"]["latent_dim"],
            "beta": config["objective"]["beta"],
            "val_mse_per_pixel": metrics.get("mse_per_pixel"),
            "val_reconstruction": metrics.get("recon"),
            "val_kl": metrics.get("kl"),
            "val_objective_beta1": metrics.get("neg_elbo"),
            "active_units": metrics.get("active_units"),
            "training_time_s": run.get("train_time_s"),
        })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/vae.yaml")
    parser.add_argument(
        "--latent-dims", type=_parse_latent_dims,
        default=_parse_latent_dims("32,64,128,256"),
    )
    parser.add_argument(
        "--betas", type=_parse_betas, default=_parse_betas("0.25,0.5,1,4"),
    )
    parser.add_argument(
        "--methods", type=_parse_methods, default=_parse_methods(",".join(METHODS)),
    )
    parser.add_argument("--run-prefix", default="grid")
    parser.add_argument(
        "--data",
        help="Override data_file, for example data/processed/imagenet10_64_rgb.npz",
    )
    parser.add_argument("--runs-dir", help="Override output.run_record_dir")
    parser.add_argument("--checkpoints-dir", help="Override output.checkpoint_dir")
    parser.add_argument("--comparison-csv", help="Where to write the final metrics table")
    parser.add_argument("--laplace-scale", type=float, default=1.0)
    parser.add_argument(
        "--yes", action="store_true",
        help="Run without the interactive 48-run confirmation",
    )
    args = parser.parse_args()

    if args.laplace_scale <= 0 or not math.isfinite(args.laplace_scale):
        parser.error("--laplace-scale must be finite and positive")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_prefix):
        parser.error("--run-prefix may contain only letters, numbers, underscores, and hyphens")

    project_root = Path(__file__).resolve().parents[2]
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = project_root / config_path
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    if args.data:
        data_path = Path(args.data)
        config["data_file"] = str(
            data_path if data_path.is_absolute() else (project_root / data_path).resolve()
        )
    if args.runs_dir:
        config["output"]["run_record_dir"] = str(
            (project_root / args.runs_dir).resolve()
            if not Path(args.runs_dir).is_absolute() else Path(args.runs_dir)
        )
    if args.checkpoints_dir:
        config["output"]["checkpoint_dir"] = str(
            (project_root / args.checkpoints_dir).resolve()
            if not Path(args.checkpoints_dir).is_absolute() else Path(args.checkpoints_dir)
        )

    runs = list(product(args.methods, args.latent_dims, args.betas))
    print(
        f"Experiment grid: {len(args.methods)} methods x {len(args.latent_dims)} latent sizes "
        f"x {len(args.betas)} beta values = {len(runs)} runs",
        flush=True,
    )
    if not args.yes:
        try:
            answer = input("This may take a long time. Continue? [y/N] ").strip().lower()
        except EOFError:
            parser.error("non-interactive execution requires --yes")
        if answer not in {"y", "yes"}:
            print("Cancelled; no training was started.")
            return

    run_dir = Path(config["output"]["run_record_dir"])
    run_ids = []
    with tempfile.TemporaryDirectory(prefix="vae-grid-") as temp_dir:
        runtime_config = Path(temp_dir) / "vae_grid.yaml"
        for index, (method, latent_dim, beta) in enumerate(runs, start=1):
            run_id = _run_id(args.run_prefix, method, latent_dim, beta)
            run_ids.append(run_id)
            run_config = json.loads(json.dumps(config))
            run_config["run_name"] = run_id
            run_config["model"]["latent_dim"] = latent_dim
            run_config["objective"]["beta"] = beta
            run_config["objective"]["reconstruction_likelihood"] = method
            run_config["objective"]["laplace_scale"] = args.laplace_scale
            record_path = run_dir / f"{run_id}.json"
            if record_path.exists():
                previous = json.loads(record_path.read_text(encoding="utf-8"))["config"]
                if previous != run_config:
                    raise ValueError(
                        f"Existing run {run_id} has a different configuration; "
                        "choose a new --run-prefix to start a fresh experiment."
                    )
            runtime_config.write_text(
                yaml.safe_dump(run_config, sort_keys=False), encoding="utf-8"
            )
            command = [
                sys.executable, "-m", "src.training.train_vae",
                "--config", str(runtime_config),
                "--run-name", run_id,
                "--latent-dim", str(latent_dim),
                "--beta", str(beta),
                "--reconstruction-likelihood", method,
            ]
            if method == "laplace":
                command.extend(["--laplace-scale", str(args.laplace_scale)])
            print(f"\n[{index}/{len(runs)}] {run_id}", flush=True)
            subprocess.run(command, cwd=project_root, check=True)

    comparison_path = (
        (project_root / args.comparison_csv).resolve()
        if args.comparison_csv
        else run_dir / f"{args.run_prefix}_comparison.csv"
    )
    _write_comparison(run_dir, run_ids, comparison_path)
    print(f"\nCompleted {len(run_ids)} runs. Comparison table: {comparison_path}")


if __name__ == "__main__":
    main()
