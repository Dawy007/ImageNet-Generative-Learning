"""Train ONE autoencoder run (Milestone 1, step 2). No labels are used.

Run from the project root, for example the default run 1:

    python -m src.training.train_autoencoder --config configs/autoencoder.yaml \
        --data data/processed/imagenet10_64_rgb.npz

Or change ONE setting for another run:

    python -m src.training.train_autoencoder --run-name ae_z16 --latent-dim 16
    python -m src.training.train_autoencoder --run-name ae_z64_denoise --denoising true

What one run does
  * trains on TRAIN only, from random weights, for a fixed number of epochs;
  * after every epoch measures the reconstruction error (MSE per pixel) on VAL, always
    with CLEAN input, so all four runs are measured in exactly the same way;
  * with denoising on, noise is added to the INPUT only and the target stays the clean
    picture;
  * writes one JSON record (training time, peak GPU memory, VAL error) and a curve CSV;
  * saves a checkpoint after every epoch and resumes from it if the run was stopped.

TEST is never touched here.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src.data.dataset import load_npz, to_tensor
from src.models.autoencoder import (
    Autoencoder,
    add_noise,
    count_parameters,
    reconstruction_error,
)
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.predictions import require_filled_predictions
from src.utils.run_record import RunRecord

PREDICTION_SECTION = "Autoencoder settings"
# Parts of the config that define a run. A run name must never be reused with a
# different version of these.
IDENTITY_KEYS = ("seed", "model", "loss", "denoising", "training")


def epoch_order(n: int, seed: int, epoch: int) -> torch.Tensor:
    """Shuffled order of the TRAIN pictures, the same every time for a given epoch."""
    g = torch.Generator().manual_seed(seed * 100003 + epoch)
    return torch.randperm(n, generator=g)


@torch.no_grad()
def evaluate_ae(model: Autoencoder, x: torch.Tensor, batch_size: int = 256) -> dict:
    """Reconstruction error on x (clean pictures in [0, 1]): MSE per pixel."""
    was_training = model.training
    model.eval()
    squared_error, count = 0.0, 0
    for start in range(0, x.shape[0], batch_size):
        batch = x[start:start + batch_size]
        squared_error += (model(batch) - batch).pow(2).sum().item()
        count += batch.numel()
    if was_training:
        model.train()
    return {"val_mse_per_pixel": squared_error / count}


def write_curves(curves_dir: str, run_name: str, history: list[dict]) -> None:
    if not history:
        return
    out = Path(curves_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{run_name}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def _identity(cfg: dict) -> dict:
    return {key: cfg[key] for key in IDENTITY_KEYS}


def _check_same_run(record_path: Path, cfg: dict) -> None:
    """Refuse to mix a different configuration into an existing run's files."""
    if not record_path.exists():
        return
    previous = json.loads(record_path.read_text(encoding="utf-8")).get("config", {})
    if _identity(previous) != _identity(cfg):
        raise ValueError(
            f"Run '{cfg['run_name']}' already exists with different settings. "
            "Use a new --run-name for a new experiment."
        )


def train(cfg: dict, data=None, device: str | None = None, quiet: bool = False) -> dict:
    """Train one run and return its final VAL metrics."""
    run_name = cfg["run_name"]
    seed = int(cfg["seed"])
    train_cfg, den_cfg, out_cfg = cfg["training"], cfg["denoising"], cfg["output"]
    if cfg.get("loss", "mse") != "mse":
        raise ValueError("this trainer implements the 'mse' reconstruction error")
    if str(train_cfg.get("optimizer", "adam")).lower() != "adam":
        raise ValueError("this trainer implements the Adam optimizer")

    chosen_device = device or train_cfg.get("device", "auto")
    if chosen_device == "auto":
        chosen_device = "cuda" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    record_path = Path(out_cfg["run_record_dir"]) / f"{run_name}.json"
    checkpoint_path = Path(out_cfg["checkpoint_dir"]) / f"{run_name}_last.pt"
    _check_same_run(record_path, cfg)

    # A finished run with its final checkpoint is left alone.
    if record_path.exists() and checkpoint_path.exists():
        previous = json.loads(record_path.read_text(encoding="utf-8"))
        if previous.get("status") == "finished" and previous.get("metrics"):
            if not quiet:
                print(f"{run_name}: already finished, nothing to do")
            return previous["metrics"]

    data = data or load_npz(cfg["data_file"])
    x_train = to_tensor(data.split("train")[0], chosen_device)  # TRAIN only; no labels used
    x_val = to_tensor(data.split("val")[0], chosen_device)

    epochs = int(train_cfg["epochs"])
    batch_size = int(train_cfg["batch_size"])
    n = x_train.shape[0]
    steps_per_epoch = (n + batch_size - 1) // batch_size
    total_steps = epochs * steps_per_epoch

    model = Autoencoder(int(cfg["model"]["latent_dim"]), int(cfg["model"]["input_channels"])).to(chosen_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(train_cfg["learning_rate"]))
    parameters = count_parameters(model)

    record = RunRecord(out_cfg["run_record_dir"], run_name, config=cfg, seed=seed, kind="autoencoder")

    step, history = 0, []
    if checkpoint_path.exists():
        info = load_checkpoint(checkpoint_path, model, optimizer, map_location=chosen_device)
        step, history = info["step"], info["extra"].get("history", [])
        if not quiet:
            print(f"resumed {run_name} from step {step}")

    if chosen_device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    noise_generator = torch.Generator(device=chosen_device) if den_cfg["enabled"] else None

    if not quiet:
        mode = f"denoising (noise std {den_cfg['noise_std']})" if den_cfg["enabled"] else "plain"
        print(f"{run_name}: latent {cfg['model']['latent_dim']}, {mode}, {parameters:,} parameters, "
              f"{epochs} epochs x {steps_per_epoch} steps on {chosen_device}")

    model.train()
    since_save = time.time()
    running_loss, running_batches = 0.0, 0
    try:
        while step < total_steps:
            epoch, batch_number = divmod(step, steps_per_epoch)
            order = epoch_order(n, seed, epoch)
            start = batch_number * batch_size
            idx = order[start:min(start + batch_size, n)].to(chosen_device)
            clean = x_train[idx]
            if den_cfg["enabled"]:
                noise_generator.manual_seed(seed * 1000003 + step)  # same noise after a resume
                network_input = add_noise(clean, float(den_cfg["noise_std"]), noise_generator)
            else:
                network_input = clean
            rebuilt = model(network_input)
            loss = reconstruction_error(rebuilt, clean)  # the target is ALWAYS the clean picture
            if not torch.isfinite(loss):
                record.finish("failed_nan")
                raise RuntimeError(f"non-finite loss at step {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            step += 1
            running_loss += loss.item()
            running_batches += 1

            if step % steps_per_epoch == 0 or step == total_steps:  # end of an epoch
                metrics = evaluate_ae(model, x_val)
                history.append({
                    "epoch": step // steps_per_epoch,
                    "step": step,
                    "train_mse": running_loss / max(1, running_batches),
                    "val_mse_per_pixel": metrics["val_mse_per_pixel"],
                })
                running_loss, running_batches = 0.0, 0
                record.data["history"] = history
                record.save()
                write_curves(out_cfg["curves_dir"], run_name, history)
                save_checkpoint(checkpoint_path, model, optimizer, step,
                                extra={"history": history}, epoch=step // steps_per_epoch)
                record.add_time(time.time() - since_save)
                since_save = time.time()
                if chosen_device == "cuda":
                    record.set_peak_mem(torch.cuda.max_memory_allocated() / 2**20)
                if not quiet:
                    print(f"epoch {history[-1]['epoch']:3d}/{epochs}  "
                          f"train_mse={history[-1]['train_mse']:.5f}  "
                          f"val_mse={history[-1]['val_mse_per_pixel']:.5f}")
    except KeyboardInterrupt:
        record.finish("interrupted")
        raise
    except Exception as error:
        if record.data.get("status") == "running":
            record.data["error"] = repr(error)
            record.finish("failed")
        raise

    final = evaluate_ae(model, x_val)
    final["parameters"] = parameters
    record.update_metrics(final)
    record.data["history"] = history
    record.finish("finished")
    return final


def _str2bool(value: str) -> bool:
    return value.lower() in ("1", "true", "yes", "on")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one autoencoder run.")
    parser.add_argument("--config", default="configs/autoencoder.yaml")
    parser.add_argument("--data", help="path of the .npz dataset (overrides data_file)")
    parser.add_argument("--run-name", dest="run_name")
    parser.add_argument("--latent-dim", dest="latent_dim", type=int)
    parser.add_argument("--denoising", type=_str2bool, help="true or false")
    parser.add_argument("--noise-std", dest="noise_std", type=float)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.data is not None:
        cfg["data_file"] = args.data
    if args.run_name is not None:
        cfg["run_name"] = args.run_name
    if args.latent_dim is not None:
        cfg["model"]["latent_dim"] = args.latent_dim
    if args.denoising is not None:
        cfg["denoising"]["enabled"] = args.denoising
    if args.noise_std is not None:
        cfg["denoising"]["noise_std"] = args.noise_std
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.seed is not None:
        cfg["seed"] = args.seed

    # The predictions must be written (and committed) before the runs start.
    require_filled_predictions(cfg["output"]["predictions_file"], (PREDICTION_SECTION,))
    train(cfg)


if __name__ == "__main__":
    main()
