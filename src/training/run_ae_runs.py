"""Run the four autoencoder runs of Milestone 1, step 2, and build Table 1.2.

    python -m src.training.run_ae_runs --data data/processed/imagenet10_64_rgb.npz

The four runs start from configs/autoencoder.yaml. Run 1 is the default; runs 2 to 4 copy
it and change ONE setting each. The number of epochs, the learning rate, the batch size
and the seed are the same in all four, so each difference has only one possible cause.

    run 1  ae_z64          default (latent size 64)
    run 2  ae_z16          latent size 16
    run 3  ae_z256         latent size 256
    run 4  ae_z64_denoise  denoising on (latent size 64)

After the runs it writes (under results/ae/):
    tables/table_1_2_autoencoder.csv      VAL error, training time, peak GPU memory
    selection.json                        the chosen run and the VAL result behind it
    figures/ae_training_curves_<run>.png  TRAIN and VAL reconstruction error of each run, same plot
    figures/ae_val_reconstructions_<run>.png   rebuilds of VAL pictures, every class

To rebuild only the table and figures from finished runs, add --report-only.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import torch
import yaml

from src.data.dataset import load_npz, to_tensor
from src.models.autoencoder import Autoencoder
from src.training.train_autoencoder import PREDICTION_SECTION, train
from src.utils.predictions import require_filled_predictions

# (run name, what changes compared with run 1, setting overrides)
RUNS = (
    ("ae_z64", "default", {}),
    ("ae_z16", "latent size 16", {"latent_dim": 16}),
    ("ae_z256", "latent size 256", {"latent_dim": 256}),
    ("ae_z64_denoise", "denoising on", {"denoising": True}),
)
SELECTION_CRITERION = "lowest reconstruction error (MSE per pixel) on VAL"


def run_config(base: dict, name: str, overrides: dict) -> dict:
    cfg = copy.deepcopy(base)
    cfg["run_name"] = name
    if "latent_dim" in overrides:
        cfg["model"]["latent_dim"] = overrides["latent_dim"]
    if "denoising" in overrides:
        cfg["denoising"]["enabled"] = overrides["denoising"]
    return cfg


def load_records(cfg: dict) -> list[dict]:
    records = []
    for name, change, _ in RUNS:
        path = Path(cfg["output"]["run_record_dir"]) / f"{name}.json"
        if not path.exists():
            raise FileNotFoundError(f"missing run record: {path}. Train the run first.")
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("status") != "finished":
            raise RuntimeError(f"run {name} is not finished (status: {record.get('status')})")
        record["change"] = change
        records.append(record)
    return records


def write_table(records: list[dict], chosen: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ("run", "what_changed", "latent_dim", "denoising", "epochs",
               "val_mse_per_pixel", "training_time_s", "peak_gpu_mem_mb", "parameters", "chosen")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for record in records:
            config, metrics = record["config"], record["metrics"]
            writer.writerow({
                "run": record["run_id"],
                "what_changed": record["change"],
                "latent_dim": config["model"]["latent_dim"],
                "denoising": config["denoising"]["enabled"],
                "epochs": config["training"]["epochs"],
                "val_mse_per_pixel": f"{metrics['val_mse_per_pixel']:.6f}",
                "training_time_s": round(record["train_time_s"], 1),
                "peak_gpu_mem_mb": round(record["peak_gpu_mem_mb"], 1),
                "parameters": metrics["parameters"],
                "chosen": record["run_id"] == chosen["run_id"],
            })


def plot_run_curves(record: dict, path: Path) -> None:
    """One picture per run: TRAIN and VAL reconstruction error on the SAME axes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    history = record["history"]
    epochs = [point["epoch"] for point in history]
    train = [point["train_mse"] for point in history]
    val = [point["val_mse_per_pixel"] for point in history]
    config = record["config"]
    denoising = config["denoising"]["enabled"]

    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.plot(epochs, train, color="tab:blue", linewidth=1.8, label=f"TRAIN (final {train[-1]:.5f})")
    ax.plot(epochs, val, color="tab:orange", linewidth=1.8, label=f"VAL (final {val[-1]:.5f})")
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("Reconstruction error (MSE per pixel)")
    ax.grid(alpha=0.25, which="both")
    ax.legend()
    title = f"{record['run_id']}: latent size {config['model']['latent_dim']}"
    ax.set_title(title + (", denoising on" if denoising else ""))
    if denoising:
        ax.text(0.5, -0.2, "TRAIN: noisy input, clean target.   VAL: clean input, clean target.",
                transform=ax.transAxes, ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def plot_reconstructions(record: dict, cfg: dict, data, class_names: list[str], path: Path,
                         device: torch.device) -> None:
    """One VAL picture of every class (top row) and its rebuild (bottom row)."""
    model = Autoencoder(int(record["config"]["model"]["latent_dim"])).to(device)
    checkpoint = Path(cfg["output"]["checkpoint_dir"]) / f"{record['run_id']}_last.pt"
    if not checkpoint.exists():
        print(f"skip rebuild figure for {record['run_id']}: checkpoint not found at {checkpoint}")
        return
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()
    x_val, y_val = data.split("val")
    picks = [int(np.flatnonzero(y_val == label)[0]) for label in range(len(class_names))]
    originals = to_tensor(x_val[picks], device)
    rebuilt = model(originals).cpu().numpy().transpose(0, 2, 3, 1)
    originals = originals.cpu().numpy().transpose(0, 2, 3, 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, len(class_names), figsize=(2.0 * len(class_names), 4.6))
    for column, name in enumerate(class_names):
        axes[0, column].imshow(originals[column])
        axes[1, column].imshow(np.clip(rebuilt[column], 0, 1))
        axes[0, column].set_title(name.split(" / ")[0], fontsize=7)
        axes[0, column].axis("off")
        axes[1, column].axis("off")
    axes[0, 0].text(-0.1, 0.5, "VAL", transform=axes[0, 0].transAxes, ha="right", va="center", fontsize=8)
    axes[1, 0].text(-0.1, 0.5, "rebuilt", transform=axes[1, 0].transAxes, ha="right", va="center", fontsize=8)
    fig.suptitle(f"{record['run_id']}: VAL pictures and their rebuilds")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def build_report(cfg: dict, data) -> dict:
    records = load_records(cfg)
    chosen = min(records, key=lambda record: record["metrics"]["val_mse_per_pixel"])
    results = Path("results/ae")
    write_table(records, chosen, results / "tables" / "table_1_2_autoencoder.csv")
    dataset_cfg = yaml.safe_load(Path(cfg["data_config"]).read_text(encoding="utf-8"))
    class_names = [item["name"] for item in dataset_cfg["classes"]]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for record in records:
        plot_run_curves(record, results / "figures" / f"ae_training_curves_{record['run_id']}.png")
        plot_reconstructions(record, cfg, data, class_names,
                             results / "figures" / f"ae_val_reconstructions_{record['run_id']}.png", device)
    selection = {
        "chosen_run": chosen["run_id"],
        "selection_criterion": SELECTION_CRITERION,
        "chosen_val_mse_per_pixel": chosen["metrics"]["val_mse_per_pixel"],
        "all_runs_val_mse_per_pixel": {r["run_id"]: r["metrics"]["val_mse_per_pixel"] for r in records},
        "note": "chosen by its VAL result only; TEST was not used",
    }
    (results / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    return selection


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/autoencoder.yaml")
    parser.add_argument("--data", help="path of the .npz dataset (overrides data_file)")
    parser.add_argument("--epochs", type=int, help="override the shared epoch budget (use for quick tests only)")
    parser.add_argument("--report-only", action="store_true", help="skip training, rebuild table and figures")
    args = parser.parse_args()

    base = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.data is not None:
        base["data_file"] = args.data
    if args.epochs is not None:
        base["training"]["epochs"] = args.epochs

    data = load_npz(base["data_file"])
    if not args.report_only:
        require_filled_predictions(base["output"]["predictions_file"], (PREDICTION_SECTION,))
        for name, change, overrides in RUNS:
            print(f"\n=== {name}: {change} ===", flush=True)
            train(run_config(base, name, overrides), data=data)
    selection = build_report(base, data)
    print("\nDone. Chosen run:", selection["chosen_run"])
    print(json.dumps(selection["all_runs_val_mse_per_pixel"], indent=2))


if __name__ == "__main__":
    main()
