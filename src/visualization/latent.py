"""Figures of the latent-space analysis (Milestone 2, step 3)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from src.visualization.generation import BLUE, GRID, INK, MUTED, ORANGE, _save

GREY = "#a3a29c"


def _clean(ax, grid: str | None = "y") -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.8)


def plot_code_cloud(planes: dict[str, np.ndarray], distances: dict[str, np.ndarray], path) -> None:
    """Where real codes, fitted samples and plain noise lie."""
    colours = dict(zip(planes, (BLUE, ORANGE, GREY)))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for name in planes:
        axes[0].scatter(*planes[name].T, s=9, alpha=0.6, lw=0, color=colours[name], label=name)
    axes[0].set_title("The two main directions of the real codes", color=INK)
    axes[0].set_xlabel("first main direction", color=MUTED)
    axes[0].set_ylabel("second main direction", color=MUTED)
    bins = np.linspace(min(d.min() for d in distances.values()), max(d.max() for d in distances.values()), 50)
    for name, d in distances.items():
        axes[1].hist(d, bins=bins, histtype="step", lw=2, color=colours[name], label=name)
    axes[1].set_title("Distance from the mean code", color=INK)
    axes[1].set_xlabel("distance in the 256 latent numbers", color=MUTED)
    axes[1].set_ylabel("codes", color=MUTED)
    for ax in axes:
        _clean(ax)
        ax.legend(frameon=False, fontsize=9, markerscale=2)
    fig.tight_layout()
    _save(fig, path)


def plot_covariances(scores: dict[str, list[tuple[str, float | None]]], shrinkage: dict[str, list[float]],
                     names: list[str], path) -> None:
    """Held-out likelihood of the covariance estimates, and the Ledoit-Wolf weight of every class."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": (1, 1.15)})
    colours = dict(zip(scores, (BLUE, ORANGE)))
    kinds = [kind for kind, _ in next(iter(scores.values()))]
    values = [v for rows in scores.values() for _, v in rows if v is not None]
    for i, (budget, rows) in enumerate(scores.items()):
        y = np.arange(len(kinds)) + (i - 0.5) * 0.3
        for yy, (_, v) in zip(y, rows):
            if v is None:
                axes[0].text(min(values), yy, f"{budget}: cannot be used", va="center", fontsize=9, color=MUTED)
            else:
                axes[0].plot(v, yy, "o", ms=9, color=colours[budget])
                axes[0].text(v, yy + (0.13 if i else -0.13), f"{v:.1f}", ha="center", va="top" if i else "bottom",
                             fontsize=9, color=INK)
        axes[0].plot([], [], "o", ms=9, color=colours[budget], label=budget)
    axes[0].set_yticks(range(len(kinds)), kinds, color=INK)
    axes[0].set_ylim(len(kinds) - 0.4, -0.6)
    axes[0].margins(x=0.12)
    axes[0].set_title("Mean log-likelihood of held-out codes\n(further right is better)", color=INK, fontsize=11)
    y = np.arange(len(names))
    for budget, weights in shrinkage.items():
        axes[1].plot(weights, y, "o", ms=8, color=colours[budget], label=budget)
    axes[1].set_yticks(y, names, color=INK)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 1)
    axes[1].set_title("Ledoit-Wolf shrinkage of every class\n(0 = sample covariance, 1 = scaled identity)",
                      color=INK, fontsize=11)
    for ax in axes:
        _clean(ax, "x")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, path)
