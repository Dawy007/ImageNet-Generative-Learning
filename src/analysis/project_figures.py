"""Figures of the Milestone 1 autoencoder and of the VAE for the report, from the stored records only.

    python -m src.analysis.project_figures

Nothing is trained and no image is loaded, so every figure can be rebuilt from the files in Git.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.models.autoencoder import Autoencoder
from src.models.vae import VAE
from src.visualization.architectures import chain, count
from src.visualization.generation import BLUE, GRID, INK, MUTED, ORANGE, _save

GREEN, PURPLE = "#1f9d6b", "#8a5cc2"
FIGURES, TABLES = Path("results/figures"), Path("results/tables")
NAMES = ["Acorn squash", "Stone wall", "Pop bottle", "Eft", "Forklift", "Clog", "Swiss Mountain dog", "Min. pinscher", "Slug", "King snake"]
SIZE_BLUES = {32: "#9ec5f4", 64: "#5a9fe8", 128: "#2468b8", 256: "#123a6b"}  # one hue: the latent size has an order


def rows(path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def style(ax, title, x="", y="") -> None:
    ax.set_title(title, color=INK, fontsize=10.5)
    ax.set_xlabel(x, color=MUTED, fontsize=9)
    ax.set_ylabel(y, color=MUTED, fontsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8.5)


def autoencoder_runs() -> None:
    table = {r["run"]: r for r in rows("results/ae/tables/table_1_2_autoencoder.csv")}
    look = (("ae_z16", "16 numbers", ORANGE), ("ae_z64", "64 numbers", BLUE), ("ae_z64_denoise", "64, denoising", GREEN), ("ae_z256", "256 numbers", PURPLE))
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.7), width_ratios=(1.5, 1))
    for run, label, colour in look:
        curve = rows(f"results/ae/tables/curves/{run}.csv")
        left.plot([int(r["epoch"]) for r in curve], [float(r["val_mse_per_pixel"]) for r in curve], color=colour, lw=2, label=label,
                  ls="--" if "denoise" in run else "-")
    left.set_ylim(0, 0.047)
    left.legend(frameon=False, fontsize=8.5)
    style(left, "VAL error during training", "epoch", "MSE per pixel")
    values = [float(table[r]["val_mse_per_pixel"]) for r, _, _ in look]
    right.barh([l for _, l, _ in look][::-1], values[::-1], color=[c for *_, c in look][::-1], height=0.55)
    for i, v in enumerate(values[::-1]):
        right.text(v + 0.0004, i, f"{v:.4f}", va="center", fontsize=8.5, color=INK)
    style(right, "Final VAL error (lower is better)", "MSE per pixel")
    right.grid(False)
    right.set_xlim(0, 0.031)
    fig.tight_layout()
    _save(fig, FIGURES / "m1_autoencoder_runs.png")


def latent_map() -> None:
    points = rows("results/ae/latent_analysis/tsne_coordinates.csv")
    xy = np.array([[float(p["TSNE_1"]), float(p["TSNE_2"])] for p in points])
    y = np.array([int(float(p["Class_Label"])) for p in points])
    fig, axes = plt.subplots(2, 5, figsize=(11, 4.9), sharex=True, sharey=True)
    distance = ((xy[:, None] - xy[None]) ** 2).sum(-1)
    np.fill_diagonal(distance, np.inf)
    near = y[np.argsort(distance, 1)[:, :10]]
    share = np.array([[(near[y == a] == b).mean() for b in range(10)] for a in range(10)])
    for c, ax in enumerate(axes.flat):
        ax.scatter(*xy[y != c].T, s=4, color="#dddcd6", lw=0)
        ax.scatter(*xy[y == c].T, s=9, color=BLUE, lw=0)
        ax.set_title(f"{NAMES[c]}: {100 * share[c, c]:.0f} %", fontsize=9.5, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_color(GRID)
    fig.tight_layout()
    _save(fig, FIGURES / "m1_latent_map_by_class.png")
    with (TABLES / "autoencoder_latent_neighbours.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["class", *NAMES])
        writer.writerows([name, *(f"{v:.4f}" for v in line)] for name, line in zip(NAMES, share))


def classifiers() -> None:
    full = {r["run_id"]: r for r in rows(TABLES / "table_1_3_classifiers.csv")}
    small = {r["model"]: r for r in rows(TABLES / "table_1_4_label_efficiency.csv")}
    look = (("linear_probe", "Linear probe"), ("mlp_probe", "MLP probe"), ("fine_tuned_encoder", "Fine-tuned encoder"), ("supervised_encoder", "Supervised baseline"))
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.6))
    x = np.arange(len(look))
    for shift, split, colour in ((-0.19, "val", BLUE), (0.19, "test", ORANGE)):
        v = [100 * float(full[r][f"{split}_macro_f1"]) for r, _ in look]
        left.bar(x + shift, v, 0.35, color=colour, label=split.upper())
        for a, b in zip(x + shift, v):
            left.text(a, b + 1, f"{b:.1f}", ha="center", fontsize=8.5, color=INK)
    left.set_xticks(x, [n.replace(" ", "\n", 1) for _, n in look])
    left.set_ylim(0, 72)
    left.legend(frameon=False, fontsize=8.5, loc="upper left")
    style(left, "All labels", y="macro-F1 %")
    look = [r for r in look if r[0] in small]
    x = np.arange(len(look))
    for shift, values, errors, colour, label in (
            (-0.19, [100 * float(small[r]["label10_val_macro_f1_mean"]) for r, _ in look], [100 * float(small[r]["label10_val_macro_f1_std"]) for r, _ in look], "#9ec5f4", "10 % of the labels"),
            (0.19, [100 * float(small[r]["full_val_macro_f1"]) for r, _ in look], None, BLUE, "all labels")):
        right.bar(x + shift, values, 0.35, color=colour, yerr=errors, ecolor=INK, capsize=3, label=label)
        for i, (a, b) in enumerate(zip(x + shift, values)):
            right.text(a, b + 1 + (errors[i] if errors else 0), f"{b:.1f}", ha="center", fontsize=8.5, color=INK)
    right.set_xticks(x, [n.replace(" ", "\n", 1) for _, n in look])
    right.set_ylim(0, 72)
    right.legend(frameon=False, fontsize=8.5, loc="upper left")
    style(right, "VAL with 10 % and with all labels (bars: spread of 3 seeds)", y="macro-F1 %")
    fig.tight_layout()
    _save(fig, FIGURES / "m1_classifiers.png")


def confusion() -> None:
    with (TABLES / "table_1_3_test_confusion_matrix.csv").open() as stream:
        matrix = np.array([[int(float(v)) for v in line] for line in csv.reader(stream)])
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=50)
    for (i, j), v in np.ndenumerate(matrix):
        ax.text(j, i, v, ha="center", va="center", fontsize=8.5, color="white" if v > 25 else INK)
    ax.set_xticks(range(10), NAMES, rotation=40, ha="right", fontsize=8.5)
    ax.set_yticks(range(10), NAMES, fontsize=8.5)
    ax.set_xlabel("predicted class", color=MUTED)
    ax.set_ylabel("true class", color=MUTED)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    _save(fig, FIGURES / "m1_confusion_matrix.png")


def vae_grid() -> None:
    grid = [r for r in rows("results/local_vae/runs/grid_comparison.csv") if r["reconstruction_method"] == "gaussian"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7))
    for ax, key, title in zip(axes, ("val_mse_per_pixel", "val_kl", "val_objective_beta1"),
                              ("Reconstruction error (MSE per pixel)", "KL term", "Negative ELBO with β = 1")):
        for size, colour in SIZE_BLUES.items():
            line = sorted((float(r["beta"]), float(r[key])) for r in grid if int(r["latent_dim"]) == size)
            ax.plot(range(4), [v for _, v in line], "o-", color=colour, lw=2, ms=6, label=f"{size} latent numbers")
        ax.set_xticks(range(4), ["0.25", "0.5", "1", "4"])
        style(ax, title, "β")
        ax.set_ylim(bottom=0)
    best = min(grid, key=lambda r: float(r["val_objective_beta1"]))
    axes[2].annotate(f"chosen: {float(best['val_objective_beta1']):.0f}", (2, float(best["val_objective_beta1"])), (1.55, 560), fontsize=9, color=INK,
                     arrowprops=dict(arrowstyle="->", color=INK))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _save(fig, FIGURES / "vae_grid.png")


def vae_curves() -> None:
    history = json.loads(Path("results/local_vae/runs/grid_gaussian_z256_b1.json").read_text())["history"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
    for ax, train, val, title in ((axes[0], "train_recon", "val_recon", "Reconstruction term"), (axes[1], "train_kl", "val_kl", "KL term"), (axes[2], None, "val_neg_elbo", "Negative ELBO")):
        for key, colour, label in ((train, ORANGE, "TRAIN"), (val, BLUE, "VAL")):
            if key:
                ax.plot([h["step"] for h in history], [h[key] for h in history], color=colour, lw=2, label=label)
        style(ax, title, "training step", "per image")
        ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    _save(fig, FIGURES / "vae_training_curves.png")


def diagram() -> None:
    m = Autoencoder(256)
    n = lambda part: f"{count(part):,}"  # noqa: E731
    e, d = m.encoder, m.decoder
    chain([(64, "image\n64x64x3", "in")] + [(s, f"conv 3x3\nstride 2\nReLU\n{s} x {s} x {c}", n(e.conv[2 * i])) for i, (s, c) in enumerate(zip((32, 16, 8), (32, 64, 128)))]
          + [(4, "linear\ncode z\n256", n(e.fc)), (8, "linear\nReLU\n8 x 8 x 128", n(d.fc))]
          + [(s, f"transposed\nconv 3x3\n{s} x {s} x {c}", n(d.deconv[i])) for s, c, i in ((16, 64, 1), (32, 32, 3), (64, 3, 5))],
          f"Plain autoencoder of Milestone 1 (ae_z256): {count(m):,} weights", FIGURES / "m1_autoencoder_block_diagram.png")


def main() -> None:
    for draw in (autoencoder_runs, latent_map, classifiers, confusion, vae_grid, vae_curves, diagram):
        draw()


if __name__ == "__main__":
    main()
