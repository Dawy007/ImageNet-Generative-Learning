"""Extra figures of the long report. Nothing is trained and TEST is not used.

    python -m src.analysis.report_details             # from the stored records
    python -m src.analysis.report_details --networks  # also the confusion matrices (needs weights and dataset)
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.analysis.project_figures import FIGURES, NAMES, SIZE_BLUES, TABLES, plt, rows, style
from src.visualization.generation import BLUE, INK, MUTED, ORANGE, _save

RUNS = Path("results/runs")


def record(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def autoencoder_gap() -> None:
    fig, axes = plt.subplots(1, 4, figsize=(12, 3), sharey=True)
    for ax, (run, title) in zip(axes, (("ae_z16", "16 numbers"), ("ae_z64", "64 numbers"), ("ae_z64_denoise", "64 numbers, denoising"), ("ae_z256", "256 numbers"))):
        curve = rows(f"results/ae/tables/curves/{run}.csv")
        for key, colour, label in (("train_mse", ORANGE, "TRAIN"), ("val_mse_per_pixel", BLUE, "VAL")):
            ax.plot([int(r["epoch"]) for r in curve], [float(r[key]) for r in curve], color=colour, lw=2, label=label)
        style(ax, title, "epoch", "MSE per pixel" if ax is axes[0] else "")
        ax.set_ylim(0, 0.06)
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    _save(fig, FIGURES / "m1_autoencoder_train_val.png")


def vae_losses() -> None:
    grid = rows("results/local_vae/runs/grid_comparison.csv")
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True)
    for j, (method, title) in enumerate((("gaussian", "Gaussian, σ² = 0.1"), ("laplace", "Laplace"), ("mse", "squared error (σ² = 0.5)"))):
        for size, colour in SIZE_BLUES.items():
            line = sorted((float(r["beta"]), float(r["val_mse_per_pixel"]), int(r["active_units"]) / size) for r in grid if r["reconstruction_method"] == method and int(r["latent_dim"]) == size)
            axes[0, j].plot(range(4), [v[1] for v in line], "o-", color=colour, lw=2, label=f"{size} latent numbers")
            axes[1, j].plot(range(4), [100 * v[2] for v in line], "o-", color=colour, lw=2)
        style(axes[0, j], title, "", "MSE per pixel" if j == 0 else "")
        style(axes[1, j], "", "β", "active latent numbers %" if j == 0 else "")
        axes[0, j].set_ylim(0, 0.028)
        axes[1, j].set_ylim(80, 101)
        axes[1, j].set_xticks(range(4), ["0.25", "0.5", "1", "4"])
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    _save(fig, FIGURES / "vae_grid_all_losses.png")


def kl_numbers() -> None:
    fig, ax = plt.subplots(figsize=(8.5, 3.3))
    for run, colour, label in (("grid_gaussian_z256_b0p25", "#9ec5f4", "β = 0.25"), ("grid_gaussian_z256_b1", BLUE, "β = 1 (chosen)"), ("grid_gaussian_z256_b4", "#123a6b", "β = 4")):
        ax.plot(range(1, 257), sorted(record(f"results/local_vae/runs/{run}.json")["metrics"]["kl_per_dim"], reverse=True), color=colour, lw=2, label=label)
    style(ax, "KL of every latent number on VAL", "latent number, sorted", "KL")
    ax.set_ylim(0)
    ax.legend(frameon=False, fontsize=8.5)
    _save(fig, FIGURES / "vae_kl_per_number.png")


def size_against_quality() -> None:
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for run, label, colour in (("resnet", "ResNet64", BLUE), ("efficientnet", "EfficientNet64", BLUE), ("vit", "ViT64", BLUE), ("fine_tuned_encoder", "Fine-tuned encoder", ORANGE), ("supervised_encoder", "Supervised baseline", ORANGE)):
        m = record(RUNS / f"{run}.json")["metrics"]
        x, y = m["parameters"] / 1e6, 100 * m["val_macro_f1"]
        ax.scatter(x, y, s=70, color=colour, zorder=3)
        ax.annotate(label, (x, y), {"fine_tuned_encoder": (8, -12), "supervised_encoder": (-8, 5)}.get(run, (7, 7)), textcoords="offset points", fontsize=9, color=INK, ha="right" if run == "supervised_encoder" else "left")
    ax.scatter([], [], s=70, color=BLUE, label="Milestone 2")
    ax.scatter([], [], s=70, color=ORANGE, label="Milestone 1")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    style(ax, "", "weights (millions)", "VAL macro-F1 %")
    ax.set_xlim(0, 3.4)
    ax.set_ylim(50, 82)
    _save(fig, FIGURES / "m2_size_against_quality.png")


def optimiser_runs() -> None:
    names = (("sgd_nesterov", "SGD + Nesterov"), ("rmsprop", "RMSprop"), ("adam", "Adam"), ("nadam", "NAdam"), ("adamw", "AdamW"))
    fig, axes = plt.subplots(1, 5, figsize=(13, 3.2), sharey=True)
    for ax, (key, title) in zip(axes, names):
        runs = [record(p) for p in (RUNS / "m2_optimizers").glob(f"m2opt_resnet__{key}__*__seed473.json")]
        runs.sort(key=lambda r: r["config"]["learning_rate"])
        for run, colour in zip(runs, ("#9ec5f4", BLUE, "#123a6b")):
            ax.plot([h["step"] for h in run["history"]], [100 * h["val_macro_f1"] for h in run["history"]], color=colour, lw=1.8, label=f"{run['config']['learning_rate']:g}")
        style(ax, title, "training step", "VAL macro-F1 %" if ax is axes[0] else "")
        ax.legend(frameon=False, fontsize=8, title="learning rate", title_fontsize=8, loc="lower right")
    fig.tight_layout()
    _save(fig, FIGURES / "m2_optimiser_curves_all.png")


def fid_of_trials() -> None:
    runs = [(p.stem.replace("vaegan_", "").replace("_", " "), record(p)) for p in RUNS.glob("vaegan_t*.json")]
    runs.sort(key=lambda r: int(r[0].split()[0][1:]))
    runs.append(("final run", record(RUNS / "vaegan_final.json")))
    fig, axes = plt.subplots(3, 4, figsize=(12, 7), sharey=True)
    for ax, (name, run) in zip(axes.flat, runs):
        for _, other in runs:
            ax.plot([h["step"] / 1000 for h in other["history"]], [h["fid_fitted_gaussian"] for h in other["history"]], color="#dddcd6", lw=1)
        x, y = [h["step"] / 1000 for h in run["history"]], [h["fid_fitted_gaussian"] for h in run["history"]]
        ax.plot(x, y, "o-", color=BLUE, lw=2, ms=4)
        ax.axhline(200.8, color=MUTED, ls="--", lw=1)
        style(ax, f"{name}: best {min(y):.0f}", "steps (thousands)", "FID" if ax in axes[:, 0] else "")
        ax.set_ylim(80, 345)
    fig.tight_layout()
    _save(fig, FIGURES / "m2_fid_of_all_trials.png")


def agreement_by_class() -> None:
    a, b = (rows(TABLES / f"generation_by_class_{g}.csv") for g in ("grid_gaussian_z256_b1", "vaegan_final"))
    fig, ax = plt.subplots(figsize=(11, 3.4))
    x = np.arange(10)
    for shift, data, colour, label in ((-0.2, a, ORANGE, "VAE"), (0.2, b, BLUE, "VAE-GAN")):
        v = [100 * float(r["classifier_agreement"]) for r in data]
        ax.bar(x + shift, v, 0.37, color=colour, label=label)
        for i, value in zip(x + shift, v):
            ax.text(i, value + 1.5, f"{value:.0f}", ha="center", fontsize=8.5, color=INK)
    ax.axhline(10, color=MUTED, ls="--", lw=1)
    ax.text(-0.62, 11.5, "guess", fontsize=8, color=MUTED, ha="left")
    ax.set_xticks(x, [n.replace(" ", "\n", 1) for n in NAMES], fontsize=8.5)
    ax.set_ylim(0, 108)
    ax.legend(frameon=False, fontsize=9)
    style(ax, "", "", "recognised as the requested class %")
    _save(fig, FIGURES / "m2_agreement_by_class.png")


def step5_curves() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    for ratio, colour, label in (("0", BLUE, "only real images"), ("1", ORANGE, "real + generated")):
        for i, seed in enumerate((473, 474, 475)):
            h = record(RUNS / f"m2_usefulness/step5_resnet_label10_ratio{ratio}_seed{seed}.json")["history"]
            for ax, key, scale in ((axes[0], "train_loss", 1), (axes[1], "val_macro_f1", 100)):
                ax.plot([p["step"] for p in h], [scale * p[key] for p in h], color=colour, lw=1.6, label=label if i == 0 else None)
    style(axes[0], "Training loss", "training step", "cross-entropy")
    style(axes[1], "VAL macro-F1", "training step", "%")
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    _save(fig, FIGURES / "m2_step5_curves.png")


def heat(ax, matrix, title, y) -> None:
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=100)
    for (i, j), v in np.ndenumerate(matrix):
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5, color="white" if v > 55 else INK)
    ax.set_xticks(range(10), NAMES, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(10), NAMES if y else [], fontsize=8)
    ax.set_title(title, fontsize=10, color=INK)
    ax.set_xlabel("answer of the ResNet", fontsize=8.5, color=MUTED)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)


def network_matrices() -> None:
    import torch
    import yaml

    from src.analysis.compare_generators import find_run
    from src.analysis.generate_images import decode, encode, load_classifier, load_vae
    from src.data.dataset import load_npz
    from src.evaluation.generation import predict
    from src.models.latent_gaussian import fit_class_gaussians

    cfg = yaml.safe_load(Path("configs/generation.yaml").read_text(encoding="utf-8"))
    data, judge = load_npz(cfg["data_file"]), load_classifier(cfg["classifier"], "cpu")
    (x_train, y_train), (x_val, y_val) = data.split("train"), data.split("val")
    n = 100  # per class: the figure shows percentages of these

    def matrix(images, labels):
        counts = np.zeros((10, 10))
        np.add.at(counts, (labels, predict(judge, images, "cpu")), 1)
        return 100 * counts / counts.sum(1, keepdims=True)

    result = {"real VAL images": matrix(x_val, y_val)}
    for run_id, label in (("grid_gaussian_z256_b1", "VAE images"), ("vaegan_final", "VAE-GAN images")):
        run, weights = find_run(run_id)
        vae = load_vae(run, weights, "cpu")
        gaussians = fit_class_gaussians(encode(vae, x_train, "cpu").numpy(), y_train, 10, cfg["latent_gaussian"]["class_covariance"])
        codes = torch.cat([g.sample(n, torch.Generator().manual_seed(int(cfg["seed"]) * 1000 + 2 + c)) for c, g in enumerate(gaussians)])
        result[label] = matrix(decode(vae, codes, "cpu"), np.repeat(np.arange(10), n))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    heat(axes[0], result["VAE images"], "VAE images (requested class in rows)", True)
    heat(axes[1], result["VAE-GAN images"], "VAE-GAN images", False)
    fig.tight_layout()
    _save(fig, FIGURES / "m2_requested_against_recognised.png")
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    heat(ax, result["real VAL images"], "", True)
    ax.set_ylabel("true class", color=MUTED, fontsize=8.5)
    _save(fig, FIGURES / "m2_resnet_val_confusion.png")
    with (TABLES / "resnet_answers_percent.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["images", "class", *NAMES])
        for source, m in result.items():
            writer.writerows([source, name, *(f"{v:.2f}" for v in line)] for name, line in zip(NAMES, m))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--networks", action="store_true")
    args = parser.parse_args()
    for draw in (autoencoder_gap, vae_losses, kl_numbers, size_against_quality, optimiser_runs, fid_of_trials, agreement_by_class, step5_curves):
        draw()
    if args.networks:
        network_matrices()


if __name__ == "__main__":
    main()
