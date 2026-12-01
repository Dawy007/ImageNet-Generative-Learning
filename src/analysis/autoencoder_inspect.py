"""Milestone 1, step 3 ("look inside"): traversals and interpolations of the chosen autoencoder.

Run from the project root, after the four runs of step 2 are finished:

    python -m src.analysis.autoencoder_inspect

It uses the run named in results/ae/selection.json (the chosen autoencoder) and only its
encoder and decoder. No labels are used to make the pictures; the class names are only
used for titles and to pick example pictures.

1. Every VAL picture gets a latent vector (one row per picture, one column per latent
   number). The map of these rows (t-SNE or UMAP) is made separately.

2. Traversal ("turn one knob"). Take the latent vector of ONE VAL picture. Pick one of its
   numbers, change only that number step by step from -3 to +3, keep all other numbers
   fixed, and decode every step. The numbers shown are the ones that vary most across the
   VAL pictures (largest standard deviation), as the brief asks.

3. Interpolation ("walk from A to B"). Take two VAL pictures from different classes and
   their latent vectors A and B. At every step mix them number by number,
   (1 - t) * A + t * B, and decode the mix. For comparison, the picture also shows a plain
   cross-fade of the two pictures themselves (an extra row, not required by the brief).

Outputs:
    results/ae/figures/ae_traversal_<run>_<class>.png    one picture per example picture
    results/ae/figures/ae_interpolation_<run>.png        all pairs in one picture
    results/ae/tables/traversal_numbers_<run>.csv        the numbers picked and their spread
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from src.data.dataset import load_npz, to_tensor
from src.models.autoencoder import Autoencoder


# ---------------------------------------------------------------- the maths (no files)

@torch.no_grad()
def encode_all(model: Autoencoder, x: torch.Tensor, batch_size: int = 256) -> np.ndarray:
    """Latent vectors of all pictures x (float, in [0, 1]): one row per picture."""
    model.eval()
    parts = [model.encode(x[start:start + batch_size]).cpu() for start in range(0, x.shape[0], batch_size)]
    return torch.cat(parts).numpy()


@torch.no_grad()
def decode_all(model: Autoencoder, latents: np.ndarray, device) -> np.ndarray:
    """Decode latent vectors into pictures of shape (N, 64, 64, 3) with values in [0, 1]."""
    model.eval()
    z = torch.as_tensor(np.asarray(latents), dtype=torch.float32, device=device)
    return model.decode(z).clamp(0.0, 1.0).cpu().numpy().transpose(0, 2, 3, 1)


def pick_numbers(latents: np.ndarray, count: int) -> list[int]:
    """The latent numbers that vary most across the pictures (largest standard deviation)."""
    return [int(i) for i in np.argsort(-latents.std(axis=0))[:count]]


def number_statistics(latents: np.ndarray, numbers: list[int], limit: float) -> list[dict]:
    """Spread of the chosen numbers over all VAL pictures."""
    rows = []
    for number in numbers:
        column = latents[:, number]
        rows.append({
            "number": number,
            "std": float(column.std()),
            "mean": float(column.mean()),
            "min": float(column.min()),
            "max": float(column.max()),
            "share_within_limit": float(np.mean(np.abs(column) <= limit)),
        })
    return rows


def traversal_values(own_value: float, std: float, span: float, steps: int, unit: str):
    """The values one latent number takes along the traversal, with a label for each.

    unit "absolute": the number itself runs from -span to +span (the brief's wording).
    unit "std": the number runs from own_value - span*std to own_value + span*std.
    """
    offsets = np.linspace(-span, span, steps)
    if unit == "absolute":
        return offsets, [f"{v:+.1f}" for v in offsets]
    if unit == "std":
        return own_value + std * offsets, [f"{v:+.1f}\u03c3" for v in offsets]
    raise ValueError("unit must be 'absolute' or 'std'")


def traversal_latents(z0: np.ndarray, number: int, values: np.ndarray) -> np.ndarray:
    """Copies of z0 where ONLY the chosen number changes, one copy per value."""
    rows = np.tile(np.asarray(z0, dtype=np.float32), (len(values), 1))
    rows[:, number] = values
    return rows


def interpolation_latents(za: np.ndarray, zb: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """(1 - t) * A + t * B, number by number, for every t."""
    ts = np.asarray(ts, dtype=np.float32)[:, None]
    return (1.0 - ts) * np.asarray(za, dtype=np.float32) + ts * np.asarray(zb, dtype=np.float32)


# ---------------------------------------------------------------------------- pictures

def plot_traversal(path: Path, title: str, original: np.ndarray, rebuilt: np.ndarray,
                   decoded: np.ndarray, row_labels: list[str], column_labels: list[list[str]]) -> None:
    """decoded has shape (rows, steps, 64, 64, 3): one row per latent number."""
    rows, steps = decoded.shape[:2]
    fig, axes = plt.subplots(rows, steps + 2, figsize=(1.15 * (steps + 2) + 2.2, 1.3 * rows + 1.0), squeeze=False)
    for r in range(rows):
        axes[r, 0].imshow(original)
        axes[r, 1].imshow(rebuilt)
        for s in range(steps):
            axes[r, s + 2].imshow(decoded[r, s])
        for axis in axes[r]:
            axis.axis("off")
        axes[r, 0].text(-0.1, 0.5, row_labels[r], transform=axes[r, 0].transAxes,
                        ha="right", va="center", fontsize=8)
        for s in range(steps):
            axes[r, s + 2].set_title(column_labels[r][s], fontsize=7)
    axes[0, 0].set_title("original", fontsize=7)
    axes[0, 1].set_title("rebuilt", fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_interpolation(path: Path, title: str, ts: np.ndarray, pair_labels: list[str],
                       latent_rows: np.ndarray, crossfade_rows: np.ndarray | None) -> None:
    """latent_rows has shape (pairs, steps, 64, 64, 3); crossfade_rows has the same shape."""
    pairs, steps = latent_rows.shape[:2]
    per_pair = 2 if crossfade_rows is not None else 1
    fig, axes = plt.subplots(pairs * per_pair, steps, figsize=(1.1 * steps + 2.4, 1.2 * pairs * per_pair + 1.0),
                             squeeze=False)
    for p in range(pairs):
        for s in range(steps):
            axes[p * per_pair, s].imshow(latent_rows[p, s])
            if crossfade_rows is not None:
                axes[p * per_pair + 1, s].imshow(crossfade_rows[p, s])
        axes[p * per_pair, 0].text(-0.1, 0.5, f"{pair_labels[p]}\nlatent mix", transform=axes[p * per_pair, 0].transAxes,
                                   ha="right", va="center", fontsize=8)
        if crossfade_rows is not None:
            axes[p * per_pair + 1, 0].text(-0.1, 0.5, "pixel cross-fade\n(for comparison)",
                                           transform=axes[p * per_pair + 1, 0].transAxes,
                                           ha="right", va="center", fontsize=7, color="dimgray")
    for axis in axes.ravel():
        axis.axis("off")
    for s in range(steps):
        axes[0, s].set_title(f"t={ts[s]:.1f}", fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------------- the script

def _short(name: str) -> str:
    return name.split(" / ")[0]


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _first_val_picture(y_val: np.ndarray, label: int) -> int:
    return int(np.flatnonzero(y_val == label)[0])


def _parse_pair(text: str) -> tuple[int, int]:
    first, second = text.split(":")
    return int(first), int(second)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/autoencoder.yaml")
    parser.add_argument("--data", help="path of the .npz dataset (overrides data_file)")
    parser.add_argument("--run", help="run to inspect (default: the chosen run in results/ae/selection.json)")
    parser.add_argument("--numbers", type=int, default=4, help="how many latent numbers to traverse")
    parser.add_argument("--classes", type=int, nargs="+", default=[0, 4],
                        help="class indices whose first VAL picture is traversed")
    parser.add_argument("--span", type=float, default=3.0, help="traversal runs from -span to +span")
    parser.add_argument("--steps", type=int, default=7, help="pictures per traversal row")
    parser.add_argument("--unit", choices=("absolute", "std"), default="absolute",
                        help="absolute: the number runs from -3 to +3 (the brief); std: +-3 standard "
                             "deviations of that number around the picture's own value")
    parser.add_argument("--pairs", nargs="+", default=["0:4", "3:9", "6:7", "1:8"],
                        help="class pairs A:B for the interpolations, e.g. 0:4")
    parser.add_argument("--interp-steps", type=int, default=11, help="pictures per interpolation row")
    parser.add_argument("--no-crossfade", action="store_true", help="leave out the pixel cross-fade rows")
    args = parser.parse_args()
    if args.steps < 2 or args.interp_steps < 2 or args.span <= 0:
        parser.error("--steps and --interp-steps must be at least 2, and --span positive")

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    data_file = args.data or cfg["data_file"]
    results = Path("results/ae")
    run = args.run or json.loads((results / "selection.json").read_text(encoding="utf-8"))["chosen_run"]
    record = json.loads((results / "runs" / f"{run}.json").read_text(encoding="utf-8"))
    latent_dim = int(record["config"]["model"]["latent_dim"])
    checkpoint = Path(cfg["output"]["checkpoint_dir"]) / f"{run}_last.pt"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Autoencoder(latent_dim).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()

    dataset_cfg = yaml.safe_load(Path(cfg["data_config"]).read_text(encoding="utf-8"))
    class_names = [_short(item["name"]) for item in dataset_cfg["classes"]]
    for label in list(args.classes) + [n for pair in map(_parse_pair, args.pairs) for n in pair]:
        if not 0 <= label < len(class_names):
            parser.error(f"class index {label} is not between 0 and {len(class_names) - 1}")
    pairs = [_parse_pair(text) for text in args.pairs]
    if any(a == b for a, b in pairs):
        parser.error("each interpolation pair needs two different classes")

    data = load_npz(data_file)
    x_val, y_val = data.split("val")
    pictures = to_tensor(x_val, device)
    latents = encode_all(model, pictures)  # one row per VAL picture, one column per latent number
    print(f"{run}: latent size {latent_dim}, {latents.shape[0]} VAL pictures encoded")

    # ---- traversals
    numbers = pick_numbers(latents, args.numbers)
    stats = number_statistics(latents, numbers, args.span)
    print(f"\nLatent numbers that vary most across VAL (traversal range -{args.span:g} to +{args.span:g}):")
    print("  number      std     mean      min      max   share of VAL within +-limit")
    for row in stats:
        print(f"  {row['number']:6d} {row['std']:8.3f} {row['mean']:8.3f} {row['min']:8.3f} {row['max']:8.3f}"
              f"   {100 * row['share_within_limit']:5.1f}%")
    table = results / "tables" / f"traversal_numbers_{run}.csv"
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)

    figures = results / "figures"
    written = [table]
    for label in args.classes:
        index = _first_val_picture(y_val, label)
        z0 = latents[index]
        original = pictures[index].cpu().numpy().transpose(1, 2, 0)
        rebuilt = decode_all(model, z0[None], device)[0]
        decoded, row_labels, column_labels = [], [], []
        for row in stats:
            number = row["number"]
            values, labels = traversal_values(float(z0[number]), row["std"], args.span, args.steps, args.unit)
            decoded.append(decode_all(model, traversal_latents(z0, number, values), device))
            row_labels.append(f"number {number}\n(own value {z0[number]:+.2f})")
            column_labels.append(labels)
        path = figures / f"ae_traversal_{run}_{_slug(class_names[label])}.png"
        plot_traversal(path, f"{run}: traversal of a VAL picture of '{class_names[label]}' "
                             f"(one number changes, all others fixed)",
                       original, rebuilt, np.stack(decoded), row_labels, column_labels)
        written.append(path)

    # ---- interpolations
    ts = np.linspace(0.0, 1.0, args.interp_steps)
    latent_rows, crossfade_rows, pair_labels = [], [], []
    for first, second in pairs:
        index_a, index_b = _first_val_picture(y_val, first), _first_val_picture(y_val, second)
        mixes = interpolation_latents(latents[index_a], latents[index_b], ts)
        latent_rows.append(decode_all(model, mixes, device))
        a = pictures[index_a].cpu().numpy().transpose(1, 2, 0)
        b = pictures[index_b].cpu().numpy().transpose(1, 2, 0)
        crossfade_rows.append(np.stack([(1 - t) * a + t * b for t in ts]))
        pair_labels.append(f"{class_names[first]} \u2192 {class_names[second]}")
    path = figures / f"ae_interpolation_{run}.png"
    plot_interpolation(path, f"{run}: interpolation from picture A to picture B, (1 - t) * A + t * B", ts,
                       pair_labels, np.stack(latent_rows), None if args.no_crossfade else np.stack(crossfade_rows))
    written.append(path)

    print("\nWritten:")
    for item in written:
        print("  ", item)


if __name__ == "__main__":
    main()
