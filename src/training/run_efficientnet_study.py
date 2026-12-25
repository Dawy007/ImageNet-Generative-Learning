"""Milestone 2 Step 1: Controlled 4-trial study for from-scratch EfficientNet64.

Workflow (Milestone 2 Autoencoder Slides 8-10 and 14):
1. Sweep at most 4 hyperparameter trials at 100% TRAIN labels on VAL only
   (TEST untouched), registering every trial in `results/trials.json`.
2. Use the exact shared Milestone 1 protocol: same splits, same augmentation,
   max_steps=5000, batch_size=128, validation every 250 steps, early stopping
   with patience=10 on VAL macro-F1.
3. Select the winning trial strictly by highest VAL macro-F1.
4. Train/evaluate the winning `efficientnet` once on TEST through the one-time
   TEST gate (`test_evals.json`).
5. Export trial/summary CSV tables, checkpoint SHA-256 hash, learning curves,
   and architecture block diagram.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import torch
import torch.nn.functional as F
import yaml

from src.data.dataset import load_npz, to_tensor
from src.models.classification import augment_images
from src.models.efficient_classifier import EfficientNet64
from src.training.train_classifiers import _atomic_json, _parameter_count, evaluate
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.ledger import register_trial
from src.utils.predictions import require_filled_predictions
from src.utils.run_record import RunRecord
from src.utils.test_gate import evaluate_test_once


# Strictly at most 4 trials per Milestone 2 Slide 14
EFFICIENTNET_TRIALS = (
    {"trial_id": "lr1e-3_wd1e-4_drop0p2", "lr": 1e-3, "weight_decay": 1e-4, "dropout": 0.2},
    {"trial_id": "lr3e-3_wd1e-4_drop0p2", "lr": 3e-3, "weight_decay": 1e-4, "dropout": 0.2},
    {"trial_id": "lr1e-3_wd1e-3_drop0p2", "lr": 1e-3, "weight_decay": 1e-3, "dropout": 0.2},
    {"trial_id": "lr3e-3_wd1e-3_drop0p3", "lr": 3e-3, "weight_decay": 1e-3, "dropout": 0.3},
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def train_efficientnet_one(
    *,
    run_name: str,
    lr: float,
    weight_decay: float,
    dropout: float,
    seed: int,
    cfg: dict,
    device: torch.device,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    runs_dir: Path,
    checkpoints_dir: Path,
    test_eval_file: Path,
    skip_test: bool = True,
) -> dict:
    """Train one EfficientNet64 configuration under the shared Milestone 1/2 protocol."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    record_path = runs_dir / f"{run_name}.json"
    if record_path.exists():
        existing = json.loads(record_path.read_text(encoding="utf-8"))
        if existing.get("status") == "finished":
            return existing

    train_cfg = cfg["training"]
    classes = int(cfg["num_classes"])
    checkpoint = checkpoints_dir / f"{run_name}_last.pt"
    best_checkpoint = checkpoints_dir / f"{run_name}_best.pt"

    run_config = {
        "kind": "efficientnet",
        "seed": int(seed),
        "train_fraction": 100.0,
        "dropout": float(dropout),
        "training": {
            **train_cfg,
            "learning_rate": float(lr),
            "weight_decay": float(weight_decay),
        },
    }
    record = RunRecord(runs_dir, run_name, config=run_config, seed=seed, kind="classifier")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = EfficientNet64(num_classes=classes, dropout=dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))

    start_step, history, best_f1, best_accuracy, best_step, bad_checks = 0, [], -1.0, -1.0, 0, 0
    running_loss, running_loss_count = 0.0, 0
    if checkpoint.exists():
        state = load_checkpoint(checkpoint, model, optimizer, map_location=device)
        start_step = int(state["step"])
        extra = state.get("extra", {})
        history = extra.get("history", [])
        best_f1 = float(extra.get("best_f1", best_f1))
        best_accuracy = float(extra.get("best_accuracy", best_accuracy))
        best_step = int(extra.get("best_step", 0))
        bad_checks = int(extra.get("bad_checks", 0))
        running_loss = float(extra.get("running_loss", 0.0))
        running_loss_count = int(extra.get("running_loss_count", 0))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    steps = int(train_cfg["max_steps"])
    validation_every = int(train_cfg["validation_every_steps"])
    patience = int(train_cfg["early_stopping_patience"])
    batch_size = int(train_cfg["batch_size"])
    checkpoint_every = int(train_cfg["checkpoint_every_steps"])
    n = len(x_train)
    steps_per_epoch = (n + batch_size - 1) // batch_size

    t0 = time.perf_counter()
    completed_step = start_step
    model.train()
    try:
        for step in range(start_step, steps):
            epoch, batch_no = divmod(step, steps_per_epoch)
            generator = torch.Generator(device="cpu").manual_seed(seed * 100003 + epoch)
            order = torch.randperm(n, generator=generator)
            selected = order[batch_no * batch_size:(batch_no + 1) * batch_size].to(device)
            xb = augment_images(x_train[selected])
            yb = y_train[selected]

            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item())
            running_loss_count += 1
            next_step = step + 1
            completed_step = next_step

            if next_step % validation_every == 0 or next_step == steps:
                val_metrics = evaluate(model, x_val, y_val, classes)
                improved = val_metrics["macro_f1"] > best_f1
                history.append({
                    "step": next_step,
                    "train_loss": running_loss / max(1, running_loss_count),
                    "val_loss": val_metrics["cross_entropy"],
                    "val_accuracy": val_metrics["accuracy"],
                    "val_macro_f1": val_metrics["macro_f1"],
                })
                print(
                    f"[{run_name}] step={next_step}/{steps} "
                    f"train_ce={history[-1]['train_loss']:.4f} "
                    f"val_ce={val_metrics['cross_entropy']:.4f} "
                    f"val_acc={val_metrics['accuracy']:.4f} "
                    f"val_macro_f1={val_metrics['macro_f1']:.4f}"
                )
                running_loss, running_loss_count = 0.0, 0
                if improved:
                    best_f1 = val_metrics["macro_f1"]
                    best_accuracy = val_metrics["accuracy"]
                    best_step = next_step
                    bad_checks = 0
                    save_checkpoint(
                        best_checkpoint, model, optimizer, next_step,
                        extra={
                            "kind": "efficientnet", "seed": seed, "history": history,
                            "best_f1": best_f1, "best_accuracy": best_accuracy, "best_step": best_step,
                        },
                        epoch=next_step // steps_per_epoch,
                    )
                else:
                    bad_checks += 1

            if next_step % checkpoint_every == 0 or next_step == steps:
                save_checkpoint(
                    checkpoint, model, optimizer, next_step,
                    extra={
                        "kind": "efficientnet", "seed": seed, "history": history,
                        "best_f1": best_f1, "best_accuracy": best_accuracy,
                        "best_step": best_step, "bad_checks": bad_checks,
                        "running_loss": running_loss, "running_loss_count": running_loss_count,
                    },
                    epoch=next_step // steps_per_epoch,
                )
                record.add_time(time.perf_counter() - t0)
                t0 = time.perf_counter()
                if device.type == "cuda":
                    record.set_peak_mem(torch.cuda.max_memory_allocated(device) / 2**20)
            if bad_checks >= patience:
                break
    except Exception as error:
        record.data["error"] = repr(error)
        record.finish("failed")
        raise

    if device.type == "cuda":
        record.set_peak_mem(torch.cuda.max_memory_allocated(device) / 2**20)
    record.add_time(time.perf_counter() - t0)
    training_time_s = record.data["train_time_s"]

    if not best_checkpoint.exists():
        raise RuntimeError(f"No best checkpoint was saved for {run_name}")
    best_state = torch.load(best_checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(best_state["model"])
    val_result = evaluate(model, x_val, y_val, classes)

    metrics = {
        "val_accuracy": val_result["accuracy"],
        "val_macro_f1": val_result["macro_f1"],
        "best_step": best_step,
        "parameters": _parameter_count(model),
        "training_steps": completed_step,
        "training_time_s": training_time_s,
        "peak_gpu_mem_mb": record.data["peak_gpu_mem_mb"],
        "input_size": 64,
    }

    if not skip_test:
        test_id = f"{run_name}-seed-{seed}"
        existing_test_log = (
            json.loads(test_eval_file.read_text(encoding="utf-8")) if test_eval_file.exists() else {}
        )
        if test_id in existing_test_log:
            test_result = existing_test_log[test_id]["metrics"]
        else:
            def _eval_test():
                measured = evaluate(model, x_test, y_test, classes)
                preds = measured.pop("predictions")
                np.savez_compressed(
                    runs_dir / f"{run_name}_predictions.npz",
                    y_true=y_test.cpu().numpy(),
                    y_pred=np.asarray(preds, dtype=np.int64),
                )
                return measured

            test_result = evaluate_test_once(
                test_id, best_checkpoint, _eval_test, log_path=str(test_eval_file)
            )
        metrics["test_accuracy"] = test_result["accuracy"]
        metrics["test_macro_f1"] = test_result["macro_f1"]
        metrics["inference_time_s"] = test_result["inference_time_s"]
        metrics["inference_ms_per_image"] = test_result["inference_ms_per_image"]

    record.update_metrics(metrics)
    record.data["history"] = history
    record.finish("finished")
    record.data["train_time_s"] = training_time_s
    _atomic_json(record_path, record.data)
    return record.data


def plot_efficientnet_curves(trial_rows: list[dict], final_rec: dict, out_path: Path) -> None:
    """Plot 4-trial VAL comparison alongside training/VAL loss and accuracy/F1 curves."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # (a) 4 VAL trials
    ax = axes[0]
    labels = [r["trial_id"] for r in trial_rows]
    scores = [r["val_macro_f1"] for r in trial_rows]
    colors = ["#2ca02c" if r["selected"] else "#1f77b4" for r in trial_rows]
    bars = ax.bar(range(len(labels)), scores, color=colors)
    ax.set_xticks(range(len(labels)), labels, rotation=24, ha="right", fontsize=8)
    ax.set_ylabel("VAL Macro-F1")
    ax.set_title("EfficientNet64: 4 VAL Trials (green = chosen)")
    ax.grid(axis="y", alpha=0.25)
    for bar, sc in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width() / 2, sc + 0.005, f"{sc:.3f}", ha="center", va="bottom", fontsize=8)

    hist = final_rec.get("history", [])
    steps = [pt["step"] for pt in hist]

    # (b) Train vs VAL cross-entropy
    ax = axes[1]
    if hist:
        ax.plot(steps, [pt["train_loss"] for pt in hist], linewidth=2.0, color="#1f77b4", label="TRAIN cross-entropy")
        ax.plot(steps, [pt["val_loss"] for pt in hist], linewidth=2.0, linestyle="--", color="#d95f02", label="VAL cross-entropy")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("Chosen EfficientNet64: Loss Curves")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    # (c) VAL accuracy and Macro-F1
    ax = axes[2]
    if hist:
        ax.plot(steps, [pt["val_accuracy"] for pt in hist], linewidth=2.0, color="#1f77b4", label="VAL accuracy")
        ax.plot(steps, [pt["val_macro_f1"] for pt in hist], linewidth=2.0, linestyle="--", color="#2ca02c", label="VAL macro-F1")
        best_step = final_rec["metrics"]["best_step"]
        ax.axvline(best_step, color="#888888", linestyle=":", linewidth=1.4, label=f"Best step ({best_step})")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Validation score")
    ax.set_title("Chosen EfficientNet64: VAL Accuracy & Macro-F1")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_efficientnet_block_diagram(out_path: Path, param_count: int) -> None:
    """Render a clean architectural block diagram of EfficientNet64 for the Milestone 2 report."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11.5, 4.8), dpi=300)
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 4.8)
    ax.axis("off")

    ax.text(
        0.15, 4.50,
        f"EfficientNet64 (from-scratch MBConv classifier) — {param_count:,} trainable parameters",
        fontsize=11.8, fontweight="bold", color="#111111",
    )
    ax.text(
        0.15, 4.20,
        "All weights start random (no pretrained weights). Each MBConv block = 1x1 Expand -> 3x3 Depthwise -> 1x1 Project (+ skip if stride=1).",
        fontsize=8.8, color="#444444",
    )

    styles = {
        "none": ("#EFEFEF", "#666666"),
        "conv": ("#DEEBF7", "#2F6BB2"),
        "mbconv": ("#E2F0D9", "#38761D"),
        "head": ("#FCE4D6", "#C55A11"),
    }

    row1 = [
        (0.15, 1.25, "Input\n3x64x64", "none"),
        (1.68, 1.50, "Stem Conv 3x3\ns2 + BN + ReLU6\n32x32x32", "conv"),
        (3.46, 1.68, "Stage 1: MBConv\n1x (e=1, s=1)\n24x32x32", "mbconv"),
        (5.42, 1.68, "Stage 2: MBConv\n2x (e=4, s=1)\n32x32x32", "mbconv"),
        (7.38, 1.75, "Stage 3: MBConv\n3x (e=4, s=2)\n64x16x16", "mbconv"),
        (9.41, 1.85, "Stage 4: MBConv\n3x (e=6, s=2)\n96x8x8", "mbconv"),
    ]
    row2 = [
        (1.10, 1.95, "Stage 5: MBConv\n2x (e=6, s=2)\n160x4x4", "mbconv"),
        (3.40, 1.75, "Head Conv 1x1\n+ BN + ReLU6\n320x4x4", "conv"),
        (5.50, 1.55, "Global Avg Pool\n+ Dropout\n320", "none"),
        (7.40, 1.65, "Linear Head\n320 -> 10\n(3,210 params)", "head"),
        (9.40, 1.30, "Logits\n10 classes", "none"),
    ]

    def _draw_row(boxes, y, h):
        for idx, (x, w, txt, kind) in enumerate(boxes):
            fc, ec = styles[kind]
            patch = FancyBboxPatch(
                (x, y), w, h,
                boxstyle="round,pad=0.03,rounding_size=0.10",
                facecolor=fc, edgecolor=ec, linewidth=1.5,
            )
            ax.add_patch(patch)
            ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.3, color="#1A1A1A", linespacing=1.25)
            if idx < len(boxes) - 1:
                nx = boxes[idx + 1][0]
                ax.annotate(
                    "", xy=(nx - 0.03, y + h / 2), xytext=(x + w + 0.03, y + h / 2),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.30", color="#222222", lw=1.2),
                )

    _draw_row(row1, 2.75, 1.15)
    _draw_row(row2, 0.95, 1.15)

    # Clean orthogonal connector path in the white gap between Row 1 and Row 2
    ax.plot([10.33, 10.33, 2.075], [2.72, 2.42, 2.42], color="#333333", lw=1.3)
    ax.annotate(
        "", xy=(2.075, 2.13), xytext=(2.075, 2.42),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.30", color="#333333", lw=1.3),
    )

    # Clean 2x2 legend with generous spacing
    legend_items = [
        (0.20, 0.42, "none", "No weights / pooling"),
        (4.60, 0.42, "conv", "Standard conv + BN + ReLU6 (random start)"),
        (0.20, 0.12, "mbconv", "MBConv depthwise separable block (random start)"),
        (4.60, 0.12, "head", "Linear classifier head (random start)"),
    ]
    for lx, ly, kind, lbl in legend_items:
        fc, ec = styles[kind]
        ax.add_patch(FancyBboxPatch((lx, ly), 0.30, 0.16, boxstyle="round,pad=0.01,rounding_size=0.03", facecolor=fc, edgecolor=ec, lw=1.3))
        ax.text(lx + 0.40, ly + 0.08, lbl, va="center", ha="left", fontsize=8.4, color="#222222")

    fig.tight_layout(pad=0.2)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run_efficientnet_study(
    *,
    config_path: str,
    data_path: str,
    runs_dir: str,
    checkpoints_dir: str,
    test_eval_file: str,
    trials_ledger_path: str = "results/trials.json",
    output_dir: str = "results",
    drive_staging_dir: str | None = None,
    skip_prediction_check: bool = False,
) -> dict:
    """Run the 4 VAL trials, select the best EfficientNet64, evaluate once on TEST, and export artifacts."""
    if not skip_prediction_check:
        require_filled_predictions("results/predictions.md", ("Advanced classifiers",))

    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    device_name = cfg["training"].get("device", "auto")
    device = torch.device(
        "cuda" if device_name == "auto" and torch.cuda.is_available()
        else "cpu" if device_name == "auto" else device_name
    )

    data = load_npz(data_path)
    x_train = to_tensor(data.split("train")[0], device)
    y_train = torch.as_tensor(data.split("train")[1], dtype=torch.long, device=device)
    x_val = to_tensor(data.split("val")[0], device)
    y_val = torch.as_tensor(data.split("val")[1], dtype=torch.long, device=device)
    x_test = to_tensor(data.split("test")[0], device)
    y_test = torch.as_tensor(data.split("test")[1], dtype=torch.long, device=device)

    runs_root = Path(runs_dir)
    trials_runs_dir = runs_root / "trials"
    ckpts_root = Path(checkpoints_dir)
    trials_ckpts_dir = ckpts_root / "trials_efficientnet"
    test_log = Path(test_eval_file)
    seed_main = int(cfg["seed"])

    # 1. Run 4 VAL-only trials
    trial_records: list[tuple[dict, dict]] = []
    for spec in EFFICIENTNET_TRIALS:
        trial_id = spec["trial_id"]
        register_trial("efficientnet", trial_id, spec, path=trials_ledger_path)
        run_name = f"efficientnet__{trial_id}"
        rec = train_efficientnet_one(
            run_name=run_name,
            lr=spec["lr"],
            weight_decay=spec["weight_decay"],
            dropout=spec["dropout"],
            seed=seed_main,
            cfg=cfg,
            device=device,
            x_train=x_train,
            y_train=y_train,
            x_val=x_val,
            y_val=y_val,
            x_test=x_test,
            y_test=y_test,
            runs_dir=trials_runs_dir,
            checkpoints_dir=trials_ckpts_dir,
            test_eval_file=test_log,
            skip_test=True,
        )
        trial_records.append((spec, rec))
        # Remove temporary trial .pt files to keep disk clean
        for suffix in ("_best.pt", "_last.pt"):
            tmp_pt = trials_ckpts_dir / f"{run_name}{suffix}"
            if tmp_pt.exists():
                tmp_pt.unlink()

    best_spec, _ = max(trial_records, key=lambda item: item[1]["metrics"]["val_macro_f1"])
    trial_rows = []
    for spec, rec in trial_records:
        m = rec["metrics"]
        trial_rows.append({
            "model": "efficientnet",
            "trial_id": spec["trial_id"],
            "learning_rate": spec["lr"],
            "weight_decay": spec["weight_decay"],
            "dropout": spec["dropout"],
            "best_step": m["best_step"],
            "val_accuracy": round(m["val_accuracy"], 6),
            "val_macro_f1": round(m["val_macro_f1"], 6),
            "parameters": m["parameters"],
            "training_time_s": round(m["training_time_s"], 3),
            "peak_gpu_mem_mb": m["peak_gpu_mem_mb"],
            "selected": spec["trial_id"] == best_spec["trial_id"],
        })

    out_root = Path(output_dir)
    _write_csv(out_root / "tables" / "m2_efficientnet_trials.csv", trial_rows, list(trial_rows[0].keys()))
    print(f"Chosen EfficientNet64 trial: {best_spec}")

    # 2. Final 100%-label run with one-time TEST evaluation
    final_rec = train_efficientnet_one(
        run_name="efficientnet",
        lr=best_spec["lr"],
        weight_decay=best_spec["weight_decay"],
        dropout=best_spec["dropout"],
        seed=seed_main,
        cfg=cfg,
        device=device,
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        x_test=x_test,
        y_test=y_test,
        runs_dir=runs_root,
        checkpoints_dir=ckpts_root,
        test_eval_file=test_log,
        skip_test=False,
    )

    fm = final_rec["metrics"]
    summary_rows = [{
        "model": "efficientnet",
        "chosen_setting": best_spec["trial_id"],
        "val_accuracy": round(fm["val_accuracy"], 6),
        "val_macro_f1": round(fm["val_macro_f1"], 6),
        "test_accuracy": round(fm["test_accuracy"], 6),
        "test_macro_f1": round(fm["test_macro_f1"], 6),
        "parameters": fm["parameters"],
        "training_time_s": round(fm["training_time_s"], 3),
        "inference_ms_per_image": round(fm["inference_ms_per_image"], 6),
        "peak_gpu_mem_mb": fm["peak_gpu_mem_mb"],
    }]
    _write_csv(out_root / "tables" / "m2_efficientnet_summary.csv", summary_rows, list(summary_rows[0].keys()))

    best_pt = ckpts_root / "efficientnet_best.pt"
    ckpt_rows = [{
        "checkpoint_id": "efficientnet",
        "model": "efficientnet",
        "filename": best_pt.name,
        "sha256": _sha256(best_pt),
        "split_evaluation": "VAL; TEST once",
        "notes": f"100% labels, seed {seed_main}, {best_spec['trial_id']}",
    }]
    _write_csv(out_root / "tables" / "m2_efficientnet_checkpoints_sha256.csv", ckpt_rows, list(ckpt_rows[0].keys()))

    plot_efficientnet_curves(trial_rows, final_rec, out_root / "figures" / "m2_efficientnet_curves.png")
    plot_efficientnet_block_diagram(out_root / "figures" / "m2_efficientnet_block_diagram.png", fm["parameters"])

    if drive_staging_dir is not None:
        staging = Path(drive_staging_dir)
        (staging / "checkpoints").mkdir(parents=True, exist_ok=True)
        (staging / "predictions").mkdir(parents=True, exist_ok=True)
        for pt in (ckpts_root / "efficientnet_best.pt", ckpts_root / "efficientnet_last.pt"):
            if pt.exists():
                shutil.copy2(pt, staging / "checkpoints" / pt.name)
        pred_npz = runs_root / "efficientnet_predictions.npz"
        if pred_npz.exists():
            shutil.copy2(pred_npz, staging / "predictions" / pred_npz.name)
        if test_log.exists():
            shutil.copy2(test_log, staging / test_log.name)

    return {
        "best_trial": best_spec,
        "final_metrics": fm,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/classification.yaml")
    parser.add_argument("--data", required=True, help="Path to imagenet10_64_rgb.npz")
    parser.add_argument("--runs-dir", default="results/runs")
    parser.add_argument("--checkpoints-dir", required=True)
    parser.add_argument("--test-eval-file", required=True)
    parser.add_argument("--trials-ledger", default="results/trials.json")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--drive-staging-dir", default=None)
    args = parser.parse_args()

    summary = run_efficientnet_study(
        config_path=args.config,
        data_path=args.data,
        runs_dir=args.runs_dir,
        checkpoints_dir=args.checkpoints_dir,
        test_eval_file=args.test_eval_file,
        trials_ledger_path=args.trials_ledger,
        output_dir=args.output_dir,
        drive_staging_dir=args.drive_staging_dir,
    )
    print("EfficientNet64 study complete:", summary)


if __name__ == "__main__":
    main()
