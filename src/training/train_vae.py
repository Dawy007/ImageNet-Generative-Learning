"""Train one VAE run with resumable checkpoints and VAL-only selection metrics.

Run from the project root with::

    python -m src.training.train_vae --config configs/vae.yaml

Set either a shared epoch budget or a shared step budget in the config. Command-line
overrides make the planned VAE comparisons easy to express while keeping the rest of
the configuration identical. A matching checkpoint resumes training with its model,
optimizer, data order, and random-number state restored.
"""
from __future__ import annotations

import argparse
import csv
import random
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from src.data.dataset import load_npz, to_tensor
from src.models.metrics import evaluate_vae
from src.models.vae import VAE, beta_at_step, vae_loss
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.predictions import require_filled_predictions
from src.utils.run_record import RunRecord


def epoch_order(n: int, seed: int, epoch: int) -> torch.Tensor:
    """Make each epoch's shuffled order deterministic, including after resume."""
    g = torch.Generator().manual_seed(seed * 100003 + epoch)
    return torch.randperm(n, generator=g)


def _flatten_config(cfg: dict) -> dict:
    """Adapt the shared project YAML sections to the trainer's compact settings."""
    model, objective = cfg["model"], cfg["objective"]
    training, output = cfg["training"], cfg["output"]
    reconstruction_likelihood = objective.get("reconstruction_likelihood", "gaussian")
    if reconstruction_likelihood not in {"gaussian", "laplace", "mse"}:
        raise ValueError(
            "objective.reconstruction_likelihood must be 'gaussian', 'laplace', or 'mse'"
        )
    if training.get("optimizer", "adam").lower() != "adam":
        raise ValueError("the current VAE trainer implements the Adam optimizer")
    return {
        "run_name": cfg["run_name"],
        "seed": cfg["seed"],
        "data_file": cfg["data_file"],
        "latent_dim": model["latent_dim"],
        "beta": objective["beta"],
        "kl_warmup": objective["kl_warmup"],
        "warmup_steps": objective["kl_warmup_steps"],
        "sigma2": objective["sigma2"],
        "reconstruction_likelihood": reconstruction_likelihood,
        "laplace_scale": objective.get("laplace_scale", 1.0),
        "epochs": training.get("epochs"),
        "max_steps": training.get("max_steps"),
        "batch_size": training["batch_size"],
        "lr": training["learning_rate"],
        "val_every": training["validation_every_steps"],
        "ckpt_every": training["checkpoint_every_steps"],
        "device": training.get("device", "auto"),
        "ckpt_dir": output["checkpoint_dir"],
        "runs_dir": output["run_record_dir"],
    }


def _resolve_step_budget(cfg: dict, steps_per_epoch: int) -> int:
    epochs, max_steps = cfg["epochs"], cfg["max_steps"]
    if epochs is not None and max_steps is not None:
        raise ValueError("choose one of training.epochs or training.max_steps, not both")
    if epochs is not None:
        if epochs <= 0:
            raise ValueError("training.epochs must be positive")
        return int(epochs) * steps_per_epoch
    if max_steps is not None and max_steps > 0:
        return int(max_steps)
    raise ValueError("set a shared positive training.epochs or training.max_steps budget before training")


def train(
    cfg: dict,
    data=None,
    device: str | None = None,
    quiet: bool = False,
    live_plot: bool = True,
) -> dict:
    settings = _flatten_config(cfg)
    chosen_device = device or settings["device"]
    if chosen_device == "auto":
        chosen_device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(settings["seed"])
    np.random.seed(settings["seed"])
    random.seed(settings["seed"])
    data = data or load_npz(settings["data_file"])
    x_train = to_tensor(data.split("train")[0], chosen_device)  # VAE uses all TRAIN images.
    x_val = to_tensor(data.split("val")[0], chosen_device)

    model = VAE(settings["latent_dim"]).to(chosen_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["lr"])
    checkpoint_path = Path(settings["ckpt_dir"]) / f"{settings['run_name']}_last.pt"
    run_kind = {
        "gaussian": "vae",
        "laplace": "vae_laplace_experiment",
        "mse": "vae_mse_experiment",
    }[settings["reconstruction_likelihood"]]
    record = RunRecord(settings["runs_dir"], settings["run_name"], config=cfg,
                       seed=settings["seed"], kind=run_kind)

    batch_size, n = settings["batch_size"], x_train.shape[0]
    steps_per_epoch = (n + batch_size - 1) // batch_size
    total_steps = _resolve_step_budget(settings, steps_per_epoch)
    step, history = 0, []
    running_recon, running_kl, running_batches = 0.0, 0.0, 0
    if checkpoint_path.exists():
        info = load_checkpoint(checkpoint_path, model, optimizer, map_location=chosen_device)
        step, history = info["step"], info["extra"].get("history", [])
        running_recon = info["extra"].get("running_recon", 0.0)
        running_kl = info["extra"].get("running_kl", 0.0)
        running_batches = info["extra"].get("running_batches", 0)
        if not quiet:
            print(f"resumed {settings['run_name']} from step {step}")

    if chosen_device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.train()
    time_since_save = time.time()
    plot_state = {}
    try:
        while step < total_steps:
            epoch, batch_number = divmod(step, steps_per_epoch)
            order = epoch_order(n, settings["seed"], epoch)
            start = batch_number * batch_size
            idx = order[start:min(start + batch_size, n)].to(chosen_device)
            xb = x_train[idx]
            beta_t = beta_at_step(step, settings["beta"], settings["kl_warmup"], settings["warmup_steps"])
            x_hat, mu, logvar = model(xb)
            loss, recon, kl = vae_loss(
                x_hat, xb, mu, logvar, beta_t, settings["sigma2"],
                settings["reconstruction_likelihood"], settings["laplace_scale"],
            )
            if not torch.isfinite(loss):
                record.finish("failed_nan")
                raise RuntimeError(f"non-finite loss at step {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            step += 1
            running_recon += recon.item()
            running_kl += kl.item()
            running_batches += 1

            if step % settings["val_every"] == 0 or step == total_steps:
                metrics = evaluate_vae(
                    model, x_val, settings["sigma2"], seed=settings["seed"],
                    reconstruction_likelihood=settings["reconstruction_likelihood"],
                    laplace_scale=settings["laplace_scale"],
                )
                history.append({
                    "step": step, "beta_t": beta_t,
                    "train_recon": running_recon / max(1, running_batches),
                    "train_kl": running_kl / max(1, running_batches),
                    "val_recon": metrics["recon"], "val_mse_per_pixel": metrics["mse_per_pixel"],
                    "val_kl": metrics["kl"],
                    "val_neg_elbo": metrics["neg_elbo"], "val_active_units": metrics["active_units"],
                })
                record.data["history"] = history
                record.save()
                write_curves(settings, history)
                if live_plot and not quiet:
                    plot_path = _update_live_plot(history, settings["run_name"], plot_state)
                    if not plot_state.get("announced"):
                        if not plot_state["interactive"]:
                            print(f"Live graph is updating at {plot_path}")
                        plot_state["announced"] = True
                running_recon, running_kl, running_batches = 0.0, 0.0, 0
                if not quiet:
                    print(f"step {step:6d} beta_t={beta_t:.3f} recon={recon.item():9.1f} "
                          f"kl={kl.item():7.2f} val_mse={metrics['mse_per_pixel']:.5f} "
                          f"active={metrics['active_units']}")
            if step % settings["ckpt_every"] == 0 or step == total_steps:
                save_checkpoint(checkpoint_path, model, optimizer, step, extra={
                    "history": history, "running_recon": running_recon,
                    "running_kl": running_kl, "running_batches": running_batches,
                }, epoch=step // steps_per_epoch)
                record.add_time(time.time() - time_since_save)
                time_since_save = time.time()
                if chosen_device == "cuda":
                    record.set_peak_mem(torch.cuda.max_memory_allocated() / 2**20)
    except KeyboardInterrupt:
        save_checkpoint(checkpoint_path, model, optimizer, step, extra={
            "history": history, "running_recon": running_recon,
            "running_kl": running_kl, "running_batches": running_batches,
        }, epoch=step // steps_per_epoch)
        record.finish("interrupted")
        raise
    except Exception as error:
        if record.data.get("status") == "running":
            record.data["error"] = repr(error)
            record.finish("failed")
        raise

    final = evaluate_vae(
        model, x_val, settings["sigma2"], seed=settings["seed"],
        reconstruction_likelihood=settings["reconstruction_likelihood"],
        laplace_scale=settings["laplace_scale"],
    )
    record.update_metrics(final)
    record.data["history"] = history
    record.finish("finished")
    write_curves(settings, history)
    if live_plot and not quiet and "figure" not in plot_state:
        plot_path = _update_live_plot(history, settings["run_name"], plot_state)
        if not plot_state["interactive"]:
            print(f"Live graph is available at {plot_path}")
    if plot_state.get("figure") is not None:
        plt.close(plot_state["figure"])
    return final


def write_curves(cfg: dict, history: list[dict]) -> None:
    out = Path("results/tables/curves")
    out.mkdir(parents=True, exist_ok=True)
    if not history:
        return
    with (out / f"{cfg['run_name']}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


def _update_live_plot(history: list[dict], run_name: str, state: dict) -> Path:
    """Refresh and save the current VAE metrics; show a window when a GUI backend exists."""
    if "figure" not in state:
        state["figure"], state["axes"] = plt.subplots(3, 2, figsize=(13, 12))
        backend = matplotlib.get_backend().lower()
        state["interactive"] = any(
            name in backend for name in ("qtagg", "qt5agg", "tkagg", "wxagg", "gtk", "macosx")
        )
        if state["interactive"]:
            plt.ion()
            state["figure"].show()
        state["announced"] = False

    axes = state["axes"].ravel()
    steps = [point["step"] for point in history]
    metrics = (
        ("train_recon", "val_recon", "Reconstruction term"),
        (None, "val_mse_per_pixel", "Validation MSE per pixel"),
        ("train_kl", "val_kl", "KL divergence"),
        (None, "val_neg_elbo", "Validation negative ELBO (beta=1)"),
        (None, "val_active_units", "Active latent units"),
    )
    for axis, (train_key, val_key, title) in zip(axes, metrics):
        axis.clear()
        if train_key:
            axis.plot(steps, [point[train_key] for point in history], label="TRAIN")
        axis.plot(steps, [point[val_key] for point in history], label="VAL")
        axis.set_title(title)
        axis.set_xlabel("Training step")
        axis.grid(alpha=0.25)
        axis.legend()
    axes[-1].axis("off")
    state["figure"].suptitle(f"VAE training progress: {run_name}")
    state["figure"].tight_layout()

    output = Path("results/figures")
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{run_name}_live.png"
    state["figure"].savefig(path, dpi=140, bbox_inches="tight")
    if state["interactive"]:
        plt.pause(0.001)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/vae.yaml")
    parser.add_argument("--run-name", "--run_name", dest="run_name")
    parser.add_argument("--latent-dim", "--latent_dim", dest="latent_dim", type=int)
    parser.add_argument("--beta", type=float)
    parser.add_argument(
        "--reconstruction-likelihood", choices=("gaussian", "laplace", "mse")
    )
    parser.add_argument("--laplace-scale", type=float)
    parser.add_argument("--kl-warmup", "--kl_warmup", dest="kl_warmup",
                        type=lambda s: s.lower() in ("1", "true", "yes"))
    parser.add_argument("--max-steps", "--max_steps", dest="max_steps", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--no-live-plot", action="store_true",
        help="Disable the live graph window (the CSV curve history is still written).",
    )
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.run_name is not None:
        config["run_name"] = args.run_name
    if args.latent_dim is not None:
        config["model"]["latent_dim"] = args.latent_dim
    if args.beta is not None:
        config["objective"]["beta"] = args.beta
    if args.reconstruction_likelihood is not None:
        config["objective"]["reconstruction_likelihood"] = args.reconstruction_likelihood
    if args.laplace_scale is not None:
        config["objective"]["laplace_scale"] = args.laplace_scale
    if args.kl_warmup is not None:
        config["objective"]["kl_warmup"] = args.kl_warmup
    if args.max_steps is not None or args.epochs is not None:
        config["training"]["max_steps"] = args.max_steps
        config["training"]["epochs"] = args.epochs
    if args.seed is not None:
        config["seed"] = args.seed
    require_filled_predictions("docs/predictions.md", ("VAE settings",))
    train(config, live_plot=not args.no_live_plot)


if __name__ == "__main__":
    main()
