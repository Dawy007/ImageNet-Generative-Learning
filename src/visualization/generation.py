"""Figures for Milestone 2, step 3."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#eb6834", "#0b0b0b", "#52514e", "#e1e0d9"


def _save(fig, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _tile(images: np.ndarray, columns: int, gap: int = 2) -> np.ndarray:
    """Join images (N, H, W, 3) into one picture with white gaps."""
    n, h, w, _ = images.shape
    rows = (n + columns - 1) // columns
    canvas = np.full((rows * (h + gap) - gap, columns * (w + gap) - gap, 3), 255, np.uint8)
    for i, image in enumerate(images):
        y, x = (i // columns) * (h + gap), (i % columns) * (w + gap)
        canvas[y:y + h, x:x + w] = image
    return canvas


def plot_standard_vs_fitted(standard: np.ndarray, fitted: np.ndarray, path) -> None:
    """Required figure 3: decoded N(0, I) samples next to samples of the fitted Gaussian."""
    columns = int(np.ceil(np.sqrt(len(standard))))
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.9))
    for ax, images, title in ((axes[0], standard, "Codes from N(0, I)"),
                              (axes[1], fitted, "Codes from the Gaussian fitted to TRAIN codes")):
        ax.imshow(_tile(images, columns))
        ax.set_title(f"{title} ({len(images)} samples)", color=INK)
        ax.axis("off")
    fig.tight_layout()
    _save(fig, path)


def plot_class_samples(samples: list[np.ndarray], class_names: list[str], path) -> None:
    """Required figure 4 (autoencoder half): one row of samples for every class."""
    fig, axes = plt.subplots(len(samples), 1, figsize=(len(samples[0]) * 1.05 + 2.6, len(samples) * 1.08),
                             squeeze=False)
    for ax, images, name in zip(axes[:, 0], samples, class_names):
        ax.imshow(_tile(images, len(images)))
        ax.set_ylabel(name, rotation=0, ha="right", va="center", color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
    fig.tight_layout(h_pad=0.3)
    _save(fig, path)


def plot_copy_check(pairs: list[dict], rebuild_rmse: float, path) -> None:
    """Required figure 6. Each pair has generated, nearest, name and distance."""
    columns = (len(pairs) + 1) // 2
    fig, axes = plt.subplots(2, columns, figsize=(columns * 2.5, 4.2), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, pair in zip(axes.flat, pairs):
        ax.imshow(_tile(np.stack([pair["generated"], pair["nearest"]]), 2))
        ax.set_title(f"{pair['name']}\nRMSE {pair['distance']:.3f}", fontsize=9, color=INK)
    fig.suptitle("Closest sample of every class (left) and its nearest TRAIN image (right)", color=INK)
    fig.text(0.5, 0.01, f"For scale: a TRAIN image and its own rebuild differ by RMSE {rebuild_rmse:.3f} (median)",
             ha="center", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.98))
    _save(fig, path)


def plot_latent_mismatch(train_codes: np.ndarray, fitted_codes: np.ndarray, path) -> None:
    """Why N(0, I) misses: the mean and the spread of every latent number."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    order = np.arange(train_codes.shape[1])
    for ax, stat, target, title in ((axes[0], np.mean, 0, "Mean of each latent number"),
                                    (axes[1], np.std, 1, "Standard deviation of each latent number")):
        ax.plot(order, np.sort(stat(train_codes, axis=0)), color=BLUE, lw=2, label="TRAIN codes")
        ax.plot(order, np.sort(stat(fitted_codes, axis=0)), color=ORANGE, lw=2, ls="--",
                label="samples of the fitted Gaussian")
        ax.axhline(target, color=MUTED, lw=1.5, ls=":", label=f"N(0, I): {target}")
        ax.set_title(title, color=INK)
        ax.set_xlabel("latent numbers, sorted by value", color=MUTED)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    _save(fig, path)
