"""Extra: can the plain autoencoder of Milestone 1 make new images, and what does the VAE change?

    python -m src.training.train_autoencoder --run-name ae_z256_rerun --latent-dim 256
    python -m src.analysis.autoencoder_generation

After training, move the record from results/ae/runs to results/ae/reruns: the classifier trainer
chooses the autoencoder from every record in results/ae/runs. The weights of the chosen run `ae_z256` are not in Git, so the same configuration and seed are trained
again. The script stops when the VAL error of the rerun is more than 3 % away from the recorded one.
Both models then go through the steps of Milestone 2, step 3: encode TRAIN, fit Gaussians to the codes,
decode new codes, and measure FID (5,000 images, against TRAIN) and classifier agreement.
One stored FID of the VAE is measured again as a check. TEST is not loaded.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from src.analysis.generate_images import _write_csv, decode, encode, load_classifier, load_vae
from src.data.dataset import load_npz, to_tensor
from src.evaluation.generation import agreement, predict
from src.models.autoencoder import Autoencoder
from src.models.latent_gaussian import fit_class_gaussians, fit_gaussian
from src.visualization.generation import BLUE, INK, MUTED, ORANGE, _save, _tile

NORMAL, FITTED, CONDITIONAL = "fid_standard_normal", "fid_fitted_gaussian", "fid_class_conditional"


def load_autoencoder(run_id: str, folder: Path) -> Autoencoder:
    state = torch.load(folder / f"{run_id}_last.pt", map_location="cpu", weights_only=False)["model"]
    model = Autoencoder(state["encoder.fc.weight"].shape[0])
    model.load_state_dict(state)
    return model.eval()


@torch.no_grad()
def encode_ae(model: Autoencoder, images: np.ndarray, batch: int = 256) -> torch.Tensor:
    return torch.cat([model.encode(to_tensor(images[i:i + batch], "cpu")) for i in range(0, len(images), batch)])


def measure_fid(job: tuple) -> tuple[str, str, float]:
    from src.training.train_vaegan import TrainFid
    model, kind, images, x_train, threads = job
    torch.set_num_threads(threads)
    return model, kind, TrainFid(x_train, cuda=False)(images)["fid"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ae-run", default="ae_z256_rerun")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/generation.yaml").read_text(encoding="utf-8"))
    names = [c["name"] for c in sorted(yaml.safe_load(Path(cfg["data_config"]).read_text(encoding="utf-8"))["classes"],
                                       key=lambda c: c["assigned_label"])]
    data = load_npz(cfg["data_file"])
    (x_train, y_train), (x_val, _) = data.split("train"), data.split("val")
    n, k, seed = int(cfg["quality_metrics"]["generated_images_per_model"]), len(names), int(cfg["seed"])

    ae = load_autoencoder(args.ae_run, Path("results/ae/checkpoints"))
    vae_run = json.loads((Path(cfg["vae"]["run_record_dir"]) / f"{cfg['vae']['run_id']}.json").read_text(encoding="utf-8"))
    vae = load_vae(vae_run, cfg["vae"]["checkpoint_dir"], "cpu")
    stored = json.loads(Path(f"results/runs/generation_{cfg['vae']['run_id']}.json").read_text(encoding="utf-8"))["metrics"]
    judge = load_classifier(cfg["classifier"], "cpu")
    models = {"ae": (ae, lambda x: encode_ae(ae, x)), "vae": (vae, lambda x: encode(vae, x, "cpu"))}

    codes, images, rebuilds, rows = {}, {}, {}, {}
    for name, (model, encoder) in models.items():
        z = encoder(x_train).numpy()
        codes[name] = z
        stream = lambda s: torch.Generator().manual_seed(seed * 1000 + s)  # noqa: E731  same streams as step 3
        classes = fit_class_gaussians(z, y_train, k, cfg["latent_gaussian"]["class_covariance"])
        images[name] = {
            NORMAL: decode(model, torch.randn(n, z.shape[1], generator=stream(0)), "cpu"),
            FITTED: decode(model, fit_gaussian(z, "full").sample(n, stream(1)), "cpu"),
            CONDITIONAL: decode(model, torch.cat([g.sample(n // k, stream(2 + c)) for c, g in enumerate(classes)]), "cpu")}
        x = to_tensor(x_val, "cpu")
        with torch.no_grad():
            val_codes = encoder(x_val)
            mse = sum((model.decode(c) - b).square().sum().item() for c, b in zip(val_codes.split(256), x.split(256))) / x.numel()
        rebuilds[name] = decode(model, val_codes, "cpu")
        share, _ = agreement(predict(judge, images[name][CONDITIONAL], "cpu"), np.repeat(np.arange(k), n // k), k)
        spread = z.std(0)
        rows[name] = {"model": name, "val_mse_per_pixel": mse, "code_std_median": float(np.median(spread)), "code_std_min": float(spread.min()),
                      "code_std_max": float(spread.max()), "code_mean_abs_max": float(np.abs(z.mean(0)).max()), "classifier_agreement": share}
    recorded = json.loads(Path("results/ae/runs/ae_z256.json").read_text(encoding="utf-8"))["metrics"]["val_mse_per_pixel"]
    if abs(rows["ae"]["val_mse_per_pixel"] / recorded - 1) > 0.03:
        raise ValueError(f"the rerun has a VAL error of {rows['ae']['val_mse_per_pixel']:.5f}, the record says {recorded:.5f}")

    figures(codes, images, rebuilds, x_val, data.split("val")[1], k)
    jobs = [("ae", kind, images["ae"][kind], x_train, 5) for kind in (NORMAL, FITTED, CONDITIONAL)] + [("vae", FITTED, images["vae"][FITTED], x_train, 5)]
    rows["vae"].update({kind: stored[kind] for kind in (NORMAL, FITTED, CONDITIONAL)})
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        for model, kind, value in pool.map(measure_fid, jobs):
            if model == "ae":
                rows["ae"][kind] = value
            else:
                print(f"check: VAE, fitted Gaussian: {value:.2f} now, {stored[FITTED]:.2f} in the record")
                if abs(value - stored[FITTED]) > 1:
                    raise ValueError("the stored FID of the VAE could not be reproduced")
    _write_csv(Path("results/tables/autoencoder_vs_vae.csv"), list(rows.values()))
    print(json.dumps(rows, indent=1))


def figures(codes, images, rebuilds, x_val, y_val, k) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.2))
    for row, (name, title) in zip(axes, (("ae", "Plain autoencoder"), ("vae", "VAE"))):
        for ax, kind, source in zip(row, (NORMAL, FITTED), ("codes from N(0, I)", "codes from the fitted Gaussian")):
            ax.imshow(_tile(images[name][kind][:32], 8))
            ax.set_title(f"{title}: {source}", fontsize=10.5, color=INK)
            ax.axis("off")
    fig.tight_layout()
    _save(fig, "results/figures/ae_vs_vae_new_images.png")

    fig, ax = plt.subplots(figsize=(8, 3.2))
    for name, colour, label in (("ae", ORANGE, "plain autoencoder"), ("vae", BLUE, "VAE (mean codes)")):
        ax.plot(np.arange(1, 257), np.sort(codes[name].std(0))[::-1], color=colour, lw=2, label=label)
    ax.axhline(1, color=MUTED, ls="--", lw=1.2, label="N(0, I)")
    ax.set_yscale("log")
    ax.set_xlabel("latent number, sorted by spread", color=MUTED)
    ax.set_ylabel("standard deviation over TRAIN", color=MUTED)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    _save(fig, "results/figures/ae_vs_vae_code_spread.png")

    first = [int(np.flatnonzero(y_val == c)[0]) for c in range(k)]
    fig, axes = plt.subplots(3, 1, figsize=(11, 3.7))
    for ax, picture, label in zip(axes, (x_val, rebuilds["ae"], rebuilds["vae"]), ("VAL image", "autoencoder", "VAE")):
        ax.imshow(_tile(picture[first], k))
        ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=10, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
    fig.subplots_adjust(hspace=0.03)
    _save(fig, "results/figures/ae_vs_vae_rebuilds.png")


if __name__ == "__main__":
    main()
