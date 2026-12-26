"""Tables and figures of Milestone 2 that are built from the run records only (nothing is trained).

    python -m src.analysis.milestone2 --final <vaegan run> --trials <run> <run> ... --control <run>

Table 2.1  the three classifiers, the Milestone 1 encoders and the pretrained reference
Table 2.6  cost of every model (from the project brief)
Figure 1   training and VAL curves of the three classifiers
Figure 7   loss curves of the discriminator run and of the failed runs, and FID during training
Figure 8   accuracy at ratio 0 and ratio 1, with the spread over the seeds
Also       results/tables/vaegan_trials.csv: one row for every VAE-GAN run, failed ones included
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.visualization.generation import BLUE, GRID, INK, MUTED, ORANGE, _save, _tile

GREEN = "#1f9d6b"
RUNS, TABLES, FIGURES = Path("results/runs"), Path("results/tables"), Path("results/figures")
CLASSIFIERS = (("resnet", "Residual network (ResNet64)", "step 1"), ("efficientnet", "Efficient network (EfficientNet64)", "step 1"),
               ("vit", "Vision transformer (ViT64)", "step 1"), ("fine_tuned_encoder", "Fine-tuned encoder", "Milestone 1"),
               ("supervised_encoder", "Supervised baseline", "Milestone 1"),
               ("pretrained_resnet18", "Pretrained ResNet-18 (reference)", "Milestone 1, TEST only"))


def load(run_id: str, folder: Path = RUNS) -> dict:
    return json.loads((folder / f"{run_id}.json").read_text(encoding="utf-8"))


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def style(ax, title: str, x: str = "", y: str = "") -> None:
    ax.set_title(title, color=INK, fontsize=10.5)
    ax.set_xlabel(x, color=MUTED, fontsize=9)
    ax.set_ylabel(y, color=MUTED, fontsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8.5)


def table_classifiers() -> None:
    rows = []
    for run_id, name, origin in CLASSIFIERS:
        run = load(run_id)
        m, reference = run["metrics"], run_id == "pretrained_resnet18"
        rows.append({"model": name, "from": origin,
                     "val_accuracy": "" if reference else m["val_accuracy"], "val_macro_f1": "" if reference else m["val_macro_f1"],
                     "test_accuracy": m["test_accuracy"], "test_macro_f1": m["test_macro_f1"], "parameters": m["parameters"],
                     "training_time_s": m["training_time_s"] or "", "inference_ms_per_image": m["inference_ms_per_image"],
                     "peak_gpu_mem_mb": m["peak_gpu_mem_mb"] or "", "gpu": run["gpu"]})
    write(TABLES / "table_2_1_classifiers.csv", rows)


def figure_classifiers() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharex=True)
    for (run_id, name, _), colour in zip(CLASSIFIERS[:3], (BLUE, GREEN, ORANGE)):
        h = load(run_id)["history"]
        steps, short = [p["step"] for p in h], name.split(" (")[0]
        for ax, key in zip(axes, ("train_loss", "val_loss", "val_macro_f1")):
            ax.plot(steps, [p[key] for p in h], color=colour, lw=2, label=short)
    for ax, title in zip(axes, ("TRAIN cross-entropy", "VAL cross-entropy", "VAL macro-F1")):
        style(ax, title, "training step")
    axes[2].legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    _save(fig, FIGURES / "m2_classifier_curves.png")


def table_trials(runs: list[dict]) -> None:
    rows = []
    for run in runs:
        c, m, h = run["config"], run["metrics"], run.get("history", [])
        a = c["adversarial"]
        best = min(h, key=lambda p: p["fid_fitted_gaussian"], default={})  # an interrupted run has no final metrics
        rows.append({"run_id": run["run_id"], "status": run["status"], "networks": c["model"]["architecture"],
                     "discriminator": a["discriminator"]["architecture"] if a["enabled"] else "none",
                     "loss": a["loss"] if a["enabled"] else "", "spectral_norm": bool(a["discriminator"].get("spectral_norm", a["discriminator"]["architecture"] == "residual")) if a["enabled"] else "",
                     "augment": a["augment"] if a["enabled"] else "", "lambda_adv": a["lambda_adv"] if a["enabled"] else 0,
                     "lambda_feature": a["lambda_feature"] if a["enabled"] else 0, "beta": c["objective"]["beta"],
                     "steps": h[-1]["step"] if h else 0, "best_step": m.get("best_step", best.get("step", "")),
                     "best_fid": m.get("fid_fitted_gaussian", best.get("fid_fitted_gaussian", "")), "last_fid": h[-1].get("fid_fitted_gaussian", "") if h else "",
                     "val_mse_per_pixel": m.get("mean_code_mse", best.get("val_mean_code_mse", "")), "sample_spread": m.get("sample_spread", best.get("sample_spread", "")),
                     "last_d_accuracy": h[-1].get("d_accuracy", "") if h else "", "training_time_s": run["train_time_s"],
                     "peak_gpu_mem_mb": run["peak_gpu_mem_mb"]})
    write(TABLES / "vaegan_trials.csv", rows)


def loss_panels(run: dict, axes, title: str, reference_fid: float | None) -> None:
    h = run["history"]
    x = [p["step"] / 1000 for p in h]
    axes[0].plot(x, [p["d_loss"] for p in h], color=BLUE, lw=2, label="discriminator")
    axes[0].plot(x, [p["adversarial"] for p in h], color=ORANGE, lw=2, label="adversarial (decoder)")
    style(axes[0], f"{title}\nadversarial losses")
    for key, colour, label in (("p_real", GREEN, "TRAIN images"), ("p_rebuilt", BLUE, "rebuilds"), ("p_new", ORANGE, "new images")):
        axes[1].plot(x, [p[key] for p in h], color=colour, lw=2, label=label)
    axes[1].axhline(0.5, color=MUTED, lw=1, ls=":")
    axes[1].set_ylim(0, 1)
    style(axes[1], "P(real) given by the discriminator")
    axes[2].plot(x, [p["val_mean_code_mse"] for p in h], color=BLUE, lw=2)
    axes[2].set_ylim(0, 1.15 * max(p["val_mean_code_mse"] for p in h))
    style(axes[2], "VAL reconstruction error per pixel")
    axes[3].plot(x, [p["fid_fitted_gaussian"] for p in h], color=ORANGE, lw=2, label="this run")
    if reference_fid:
        axes[3].axhline(reference_fid, color=MUTED, lw=1.2, ls="--", label="VAE without discriminator")
    axes[3].set_ylim(0, 1.4 * max(reference_fid or 0, *(p["fid_fitted_gaussian"] for p in h)))
    style(axes[3], "FID of new images (lower is better)")


def figure_losses(final: dict, failed: list[dict], reference_fid: float) -> None:
    runs = [final, *failed]
    fig, axes = plt.subplots(len(runs), 4, figsize=(14, 2.9 * len(runs)), squeeze=False)
    for row, run in zip(axes, runs):
        loss_panels(run, row, run["run_id"], reference_fid)
    for ax in axes[0][[0, 1, 3]]:
        ax.legend(frameon=False, fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("training step (thousands)", color=MUTED, fontsize=9)
    fig.tight_layout()
    _save(fig, FIGURES / "m2_vaegan_loss_curves.png")


def figure_progress(run_id: str, folder: Path) -> None:
    """The same eight codes' images during training."""
    path = folder / f"{run_id}_snapshots.npz"
    if not path.exists():
        return
    z = np.load(path)
    pick = np.unique(np.linspace(0, len(z["steps"]) - 1, 7).round().astype(int))
    fig, axes = plt.subplots(len(pick), 1, figsize=(8.4, 1.0 * len(pick) + 0.3))
    for ax, i in zip(axes, pick):
        ax.imshow(_tile(z["images"][i], 8))
        ax.set_ylabel(f"{z['steps'][i]:,} steps", rotation=0, ha="right", va="center", fontsize=9, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
    fig.tight_layout(h_pad=0.2)
    _save(fig, FIGURES / "m2_vaegan_progress.png")


def figure_usefulness() -> None:
    path = TABLES / "table_2_4_generated_as_training_data.csv"
    if not path.exists():
        return
    rows = list(csv.DictReader(path.open()))
    runs = [json.loads(p.read_text()) for p in sorted((RUNS / "m2_usefulness").glob("*.json"))]
    main = [r for r in rows if r["model"] == "resnet" and float(r["label_percent"]) == 10 and float(r["synthetic_ratio"]) in (0, 1)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1, 1.25]})
    for i, (split, offset) in enumerate((("val", -0.2), ("test", 0.2))):
        for j, r in enumerate(main):
            colour = BLUE if float(r["synthetic_ratio"]) == 0 else ORANGE
            mean, std = float(r[f"{split}_accuracy_mean"]), float(r[f"{split}_accuracy_std"])
            x = i + (-0.2 if j == 0 else 0.2)
            axes[0].bar(x, mean, 0.36, color=colour, yerr=std, capsize=4, ecolor=INK, label=f"ratio {float(r['synthetic_ratio']):g}" if i == 0 else None)
            seeds = [q["metrics"][f"{split}_accuracy"] for q in runs if q["config"]["model"] == "resnet"
                     and q["config"]["train_fraction"] == 10 and q["config"]["synthetic_ratio"] == float(r["synthetic_ratio"])]
            axes[0].scatter([x + 0.09] * len(seeds), seeds, s=14, color="white", edgecolor=INK, zorder=3, lw=0.8)
            axes[0].text(x, mean + std + 0.012, f"{mean:.3f}", ha="center", fontsize=8.5, color=INK)
    axes[0].set_xticks([0, 1], ["VAL", "TEST"])
    axes[0].set_ylim(0, axes[0].get_ylim()[1] * 1.12)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper right", ncol=2)
    style(axes[0], "Best classifier at 10 % of the labels", y="accuracy (mean, std, three seeds)")
    for model, colour, label in (("resnet", BLUE, "best classifier"), ("fine_tuned_vae_encoder", GREEN, "fine-tuned VAE encoder")):
        own = sorted((r for r in rows if r["model"] == model and float(r["label_percent"]) == 10), key=lambda r: float(r["synthetic_ratio"]))
        if len(own) > 2:
            x = [float(r["synthetic_ratio"]) for r in own]
            for split, line in (("val", "-"), ("test", "--")):
                axes[1].errorbar(x, [float(r[f"{split}_accuracy_mean"]) for r in own], yerr=[float(r[f"{split}_accuracy_std"]) for r in own],
                                 color=colour, ls=line, lw=2, marker="o", ms=5, capsize=3, label=f"{label}, {split.upper()}")
    axes[1].set_xticks([0, 0.25, 0.5, 1])
    axes[1].set_ylim(axes[1].get_ylim()[0], axes[1].get_ylim()[1] + 0.05)
    axes[1].legend(frameon=False, fontsize=8, ncol=2, loc="upper center", handlelength=3.5)
    style(axes[1], "All ratios (extra)", "generated images per real image", "accuracy")
    fig.tight_layout()
    _save(fig, FIGURES / "m2_accuracy_by_ratio.png")


def table_cost(generators: list[str]) -> None:
    rows = []
    for run_id, name, _ in CLASSIFIERS:
        run = load(run_id)
        m = run["metrics"]
        rows.append({"model": name, "task": "classification", "parameters": m["parameters"], "training_time_s": m["training_time_s"] or "",
                     "peak_gpu_mem_mb": m["peak_gpu_mem_mb"] or "", "ms_per_image": m["inference_ms_per_image"], "gpu": run["gpu"]})
    times = json.loads((TABLES / "generation_speed.json").read_text()) if (TABLES / "generation_speed.json").exists() else {}
    for run_id in generators:
        run = load(run_id, RUNS if (RUNS / f"{run_id}.json").exists() else Path("results/local_vae/runs"))
        parts = run.get("parameters")
        rows.append({"model": run_id, "task": "generation", "parameters": sum(parts.values()) if parts else times.get(run_id, {}).get("parameters", ""),
                     "training_time_s": run["train_time_s"], "peak_gpu_mem_mb": run["peak_gpu_mem_mb"],
                     "ms_per_image": times.get(run_id, {}).get("ms_per_image", ""), "gpu": run["gpu"]})
    write(TABLES / "table_2_6_cost.csv", rows)


def checkpoint_list(generators: list[str], notes: dict) -> None:
    """results/checkpoints.csv: every step 4 and step 5 checkpoint, plus the ones used from before."""
    from src.utils.test_gate import sha256_file
    rows = []

    def add(checkpoint_id, model, path, record, split, note=""):
        if Path(path).exists():
            rows.append({"checkpoint_id": checkpoint_id, "model": model, "run_id": checkpoint_id, "cloud_uri": "",
                         "sha256": sha256_file(path), "split_evaluation": split, "notes": note,
                         "local_path": str(path), "run_record": str(record)})

    add("resnet", "resnet", "checkpoints/resnet_best.pt", RUNS / "resnet.json", "VAL; TEST once", "step 1, judge of the generated images")
    add("grid_gaussian_z256_b1", "generator", "results/local_vae/checkpoints/grid_gaussian_z256_b1_last.pt",
        "results/local_vae/runs/grid_gaussian_z256_b1.json", "VAL only", "Milestone 1 VAE")
    for run_id in generators:
        add(run_id, "generator", f"checkpoints/vaegan/{run_id}_best.pt", RUNS / f"{run_id}.json", "VAL only", notes.get(run_id, ""))
    for record in sorted((RUNS / "m2_usefulness").glob("*.json")):
        run = json.loads(record.read_text())
        add(run["run_id"], run["config"]["model"], f"checkpoints/usefulness/{run['run_id']}_best.pt", record, "VAL; TEST once", "step 5")
    write(Path("results/checkpoints.csv"), rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--final", required=True)
    parser.add_argument("--control")
    parser.add_argument("--trials", nargs="*", default=[])
    parser.add_argument("--failed", nargs="*", default=[], help="failed runs drawn below the final run in figure 7")
    args = parser.parse_args()
    table_classifiers()
    figure_classifiers()
    final = load(args.final)
    table_trials([load(r) for r in [*args.trials, *([args.control] if args.control else []), args.final]])
    m1 = json.loads((RUNS / "generation_grid_gaussian_z256_b1.json").read_text())["metrics"]
    figure_losses(final, [load(r) for r in args.failed], m1["fid_fitted_gaussian"])
    figure_progress(args.final, Path("checkpoints/vaegan"))
    figure_usefulness()
    checkpoint_list([*args.trials, *([args.control] if args.control else []), args.final], {args.final: "step 4, final VAE-GAN"})
    table_cost(["grid_gaussian_z256_b1", *([args.control] if args.control else []), args.final])


if __name__ == "__main__":
    main()
