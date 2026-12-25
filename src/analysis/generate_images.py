"""Milestone 2, step 3: new images from the decoder of the selected VAE.

Run from the project root:

    python -m src.analysis.generate_images --config configs/generation.yaml \
        --data data/processed/imagenet10_64_rgb.npz

The latent code of an image is its posterior mean, as the slides ask.

What it does (no network is trained)
  * encodes every TRAIN image once, without augmentation;
  * fits one Gaussian to all codes and one Gaussian to the codes of each class;
  * decodes codes from N(0, I), from the fitted Gaussian and from every class Gaussian;
  * measures FID against TRAIN, classifier agreement and the distance to the nearest
    TRAIN image;
  * writes one JSON run record, the tables (Table 2.3 is rebuilt from the run records)
    and the figures.

VAL is used only for the reconstruction error and as a reference for the measures.
TEST is never touched here.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from src.data.dataset import load_npz, to_tensor
from src.evaluation.generation import agreement, fid_against_reference, nearest_images, predict, rmse
from src.models.latent_gaussian import fit_class_gaussians, fit_gaussian
from src.models.metrics import evaluate_vae
from src.models.vae import VAE
from src.models.vaegan import build_vae
from src.utils.run_record import RunRecord, git_commit, load_all_runs
from src.utils.test_gate import sha256_file
from src.visualization.generation import (
    plot_class_samples,
    plot_copy_check,
    plot_latent_mismatch,
    plot_standard_vs_fitted,
)

TABLE_COLUMNS = (
    "generator", "fid_fitted_gaussian", "fid_class_conditional", "fid_standard_normal",
    "classifier_agreement", "judge", "val_mse_per_pixel", "training_time_s", "generated_images",
)


def vae_checkpoint(run: dict, checkpoint_dir: str) -> Path:
    """Step 4 keeps the checkpoint with the lowest FID; Milestone 1 keeps the last one."""
    suffix = "best" if run["kind"] in ("vae_gan", "vae_control") else "last"
    return Path(checkpoint_dir) / f"{run['run_id']}_{suffix}.pt"


def load_vae(run: dict, checkpoint_dir: str, device) -> VAE:
    """The trained VAE of a run record (Milestone 1), or the VAE part of a VAE-GAN (step 4)."""
    if not run["kind"].startswith("vae"):  # Laplace and MSE runs are "vae_..._experiment"
        raise ValueError(f"{run['run_id']} is a '{run['kind']}' run, not a VAE")
    path = vae_checkpoint(run, checkpoint_dir)
    if not path.exists():
        raise FileNotFoundError(f"VAE checkpoint not found: {path}")
    vae = build_vae(run["config"]["model"])
    vae.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"])
    return vae.to(device).eval()


def check_against_record(vae: VAE, run: dict, val: torch.Tensor) -> None:
    """Repeat the Milestone 1 VAL measurement (sampled codes), to catch wrong weights or data."""
    measured = evaluate_vae(vae, val, float(run["config"]["objective"]["sigma2"]),
                            seed=int(run["seed"]))["mse_per_pixel"]
    recorded = run["metrics"]["mse_per_pixel"]
    if abs(measured - recorded) > 1e-4:
        raise ValueError(f"VAL MSE is {measured:.5f} but the record of {run['run_id']} says {recorded:.5f}: "
                         "the checkpoint or the dataset is not the one used in that run")


@torch.no_grad()
def encode(vae: VAE, images: np.ndarray, device, batch_size: int = 256) -> torch.Tensor:
    """uint8 images (N, 64, 64, 3) -> latent codes (N, D): the posterior means."""
    return torch.cat([vae.encode(to_tensor(images[i:i + batch_size], device))[0].cpu()
                      for i in range(0, len(images), batch_size)])


@torch.no_grad()
def mean_code_mse(vae: VAE, x: torch.Tensor, batch_size: int = 256) -> float:
    """Reconstruction error per pixel when every image is rebuilt from its mean code."""
    total = sum((vae.decode(vae.encode(b)[0]) - b).square().sum().item() for b in x.split(batch_size))
    return total / x.numel()


def load_classifier(cfg: dict, device) -> torch.nn.Module:
    """Build the judge named in the config and load its checkpoint."""
    path = Path(cfg["checkpoint"])
    if not path.exists():
        raise FileNotFoundError(f"Classifier checkpoint not found: {path} (or use --skip-agreement)")
    if cfg.get("sha256") and sha256_file(path) != cfg["sha256"]:
        raise ValueError(f"{path} is not the checkpoint recorded for {cfg['run_id']} (SHA-256 differs)")
    module, name = cfg["builder"].split(":")
    model = getattr(importlib.import_module(module), name)(**cfg.get("kwargs", {}))
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"])
    return model.to(device).eval()


@torch.no_grad()
def decode(model, codes: torch.Tensor, device, batch_size: int = 256) -> np.ndarray:
    """Codes (N, D) -> uint8 images (N, 64, 64, 3)."""
    out = [model.decode(codes[i:i + batch_size].to(device)).mul(255).round().byte().permute(0, 2, 3, 1).cpu()
           for i in range(0, len(codes), batch_size)]
    return torch.cat(out).numpy()


def _write_csv(path: Path, rows: list[dict], columns=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns or list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_generation_table(runs_dir, tables_dir) -> list[dict]:
    """Table 2.3: one row for every finished generation run record."""
    rows = [{"generator": run["config"]["vae"]["run_id"], **run["metrics"]}
            for run in load_all_runs(runs_dir)
            if run.get("kind") == "generation" and run.get("status") == "finished"]
    _write_csv(Path(tables_dir) / "table_2_3_generation.csv", rows, TABLE_COLUMNS)
    return rows


def _generate(cfg: dict, data, class_names: list[str], vae_run: dict, device, metrics: dict,
              skip_fid: bool, skip_agreement: bool) -> None:
    """Do all the work and fill `metrics`."""
    out, seed, n_classes = cfg["output"], int(cfg["seed"]), len(class_names)
    figures, tables = Path(out["figures_dir"]), Path(out["tables_dir"])
    run_id = vae_run["run_id"]
    n = int(cfg["quality_metrics"]["generated_images_per_model"])
    if n % n_classes:
        raise ValueError(f"generated_images_per_model must be a multiple of {n_classes} classes")

    # Load both networks first, so that a missing file is reported before the long part.
    model = load_vae(vae_run, cfg["vae"]["checkpoint_dir"], device)
    judge = None if skip_agreement else load_classifier(cfg["classifier"], device)

    x_train, y_train = data.split("train")
    x_val, y_val = data.split("val")
    val_tensor = to_tensor(x_val, device)
    check_against_record(model, vae_run, val_tensor)
    val_mse = mean_code_mse(model, val_tensor)
    metrics.update(val_mse_per_pixel=val_mse, training_time_s=vae_run["train_time_s"], generated_images=n)

    # 1. Codes of all TRAIN images, and the Gaussians fitted to them.
    codes = encode(model, x_train, device).numpy()
    overall = fit_gaussian(codes, cfg["latent_gaussian"]["overall_covariance"])
    per_class = fit_class_gaussians(codes, y_train, n_classes, cfg["latent_gaussian"]["class_covariance"])
    fits = [{"gaussian": name, "covariance": g.kind, "train_codes": g.n_codes, "latent_dim": len(g.mean),
             "shrinkage": g.shrinkage, "jitter": g.jitter}
            for name, g in zip(["all classes", *class_names], [overall, *per_class])]
    _write_csv(tables / f"generation_latent_gaussians_{run_id}.csv", fits)

    # 2. New codes and images. Every source has its own fixed random stream.
    def generator(stream: int) -> torch.Generator:
        return torch.Generator().manual_seed(seed * 1000 + stream)

    normal_codes = torch.randn(n, codes.shape[1], generator=generator(0))
    fitted_codes = overall.sample(n, generator(1))
    class_codes = torch.cat([g.sample(n // n_classes, generator(2 + c)) for c, g in enumerate(per_class)])
    requested = np.repeat(np.arange(n_classes), n // n_classes)
    images = {"standard_normal": decode(model, normal_codes, device),
              "fitted_gaussian": decode(model, fitted_codes, device),
              "class_conditional": decode(model, class_codes, device)}
    conditional = images["class_conditional"]

    plot_latent_mismatch(codes, fitted_codes.numpy(), figures / f"generation_latent_mismatch_{run_id}.png")
    k = int(cfg["figures"]["grid_samples"])
    plot_standard_vs_fitted(images["standard_normal"][:k], images["fitted_gaussian"][:k],
                            figures / f"generation_normal_vs_fitted_{run_id}.png")
    k = int(cfg["figures"]["samples_per_class"])
    plot_class_samples([conditional[requested == c][:k] for c in range(n_classes)], class_names,
                       figures / f"generation_class_samples_{run_id}.png")

    # 3. Copy check. Rebuilds give the scale: a memorised image would be about as
    # far from its source as a TRAIN rebuild is, and VAL rebuilds show the distance of images that are
    # certainly not copies.
    train_rebuilds = decode(model, torch.from_numpy(codes), device)
    val_rebuilds = decode(model, encode(model, x_val, device), device)
    own = float(np.median(rmse(train_rebuilds, x_train)))
    index, distance = nearest_images(conditional, x_train, device)
    _, val_distance = nearest_images(val_rebuilds, x_train, device)
    closest = [int(np.flatnonzero(requested == c)[distance[requested == c].argmin()]) for c in range(n_classes)]
    plot_copy_check([{"generated": conditional[i], "nearest": x_train[index[i]], "distance": distance[i],
                      "name": class_names[requested[i]]} for i in closest],
                    own, figures / f"generation_copy_check_{run_id}.png")
    metrics.update(
        copy_train_rebuild_rmse_median=own,
        copy_nearest_train_rmse_min=float(distance.min()),
        copy_nearest_train_rmse_median=float(np.median(distance)),
        copy_val_rebuild_nearest_train_rmse_median=float(np.median(val_distance)),
        copy_share_closer_than_rebuild=float((distance < own).mean()),
        copy_val_rebuild_share_closer_than_rebuild=float((val_distance < own).mean()),
    )

    # 4. Classifier agreement, with real and rebuilt VAL images as the reference.
    by_class = [{"class": name, "closest_train_rmse": float(distance[i])} for name, i in zip(class_names, closest)]
    if judge is not None:
        total, shares = agreement(predict(judge, conditional, device), requested, n_classes)
        rebuilt, _ = agreement(predict(judge, val_rebuilds, device), y_val, n_classes)
        real, _ = agreement(predict(judge, x_val, device), y_val, n_classes)
        metrics.update(classifier_agreement=total, judge=cfg["classifier"]["run_id"],
                       judge_accuracy_val_real=real, judge_accuracy_val_rebuilds=rebuilt)
        for row, share in zip(by_class, shares):
            row["classifier_agreement"] = share
    _write_csv(tables / f"generation_by_class_{run_id}.csv", by_class)

    # 5. FID against all TRAIN images.
    if not skip_fid:
        fids = fid_against_reference(images, x_train, int(cfg["quality_metrics"]["batch_size"]),
                                     cuda=torch.device(device).type == "cuda")
        metrics.update({f"fid_{name}": value for name, value in fids.items()})


def run(cfg: dict, data=None, device: str | None = None, skip_fid: bool = False,
        skip_agreement: bool = False) -> dict:
    """Generate, measure, and return the metrics saved in the run record."""
    if cfg["quality_metrics"]["implementation"] != "torch-fidelity":
        raise ValueError("FID is implemented with torch-fidelity only")
    if cfg["class_conditional_method"] != "one_gaussian_per_class":
        raise ValueError("only one_gaussian_per_class is implemented")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    vae_cfg = cfg["vae"]
    vae_run = json.loads((Path(vae_cfg["run_record_dir"]) / f"{vae_cfg['run_id']}.json").read_text(encoding="utf-8"))
    vae_path = vae_checkpoint(vae_run, vae_cfg["checkpoint_dir"])
    classes = yaml.safe_load(Path(cfg["data_config"]).read_text(encoding="utf-8"))["classes"]
    class_names = [entry["name"] for entry in sorted(classes, key=lambda entry: entry["assigned_label"])]

    record = RunRecord(cfg["output"]["run_record_dir"], f"generation_{vae_cfg['run_id']}",
                       config=cfg, seed=int(cfg["seed"]), kind="generation")
    # A rerun replaces the old settings and results instead of mixing with them.
    record.data.pop("error", None)
    record.data.update(config=cfg, commit=git_commit(), seed=int(cfg["seed"]), metrics={}, train_time_s=0.0)
    metrics: dict = {}
    try:
        _generate(cfg, data or load_npz(cfg["data_file"]), class_names, vae_run, device, metrics,
                  skip_fid, skip_agreement)
        record.data["checkpoint_sha256"] = {vae_cfg["run_id"]: sha256_file(vae_path)}
        if not skip_agreement:
            record.data["checkpoint_sha256"][cfg["classifier"]["run_id"]] = sha256_file(cfg["classifier"]["checkpoint"])
        if device.type == "cuda":
            record.set_peak_mem(torch.cuda.max_memory_allocated() / 2**20)
    except BaseException as error:
        record.data["error"] = repr(error)
        record.update_metrics(metrics)
        record.finish("interrupted" if isinstance(error, KeyboardInterrupt) else "failed")
        raise
    record.update_metrics(metrics)
    record.finish("finished")
    write_generation_table(cfg["output"]["run_record_dir"], cfg["output"]["tables_dir"])
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and evaluate new images (Milestone 2, step 3).")
    parser.add_argument("--config", default="configs/generation.yaml")
    parser.add_argument("--data", help="path of the .npz dataset (overrides data_file)")
    parser.add_argument("--vae-checkpoints-dir", help="directory with <run_id>_last.pt of the VAE")
    parser.add_argument("--classifier-checkpoint", help="checkpoint of the judging classifier")
    parser.add_argument("--device", help="cuda or cpu; default: cuda when available")
    parser.add_argument("--skip-fid", action="store_true")
    parser.add_argument("--skip-agreement", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.data:
        cfg["data_file"] = args.data
    if args.vae_checkpoints_dir:
        cfg["vae"]["checkpoint_dir"] = args.vae_checkpoints_dir
    if args.classifier_checkpoint:
        cfg["classifier"]["checkpoint"] = args.classifier_checkpoint
    metrics = run(cfg, device=args.device, skip_fid=args.skip_fid, skip_agreement=args.skip_agreement)
    for name, value in metrics.items():
        print(f"{name}: {value:.5g}" if isinstance(value, float) else f"{name}: {value}")


if __name__ == "__main__":
    main()
