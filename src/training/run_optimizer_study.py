"""Milestone 2 Step 2: Controlled 5-optimizer study on the selected best classifier.

Workflow (Milestone 2 Autoencoder Slides, Slides 15-19):
1. Fix the selected classifier architecture, augmentation, batch size, and step budget.
2. Sweep 5 optimizers (SGD+Nesterov, RMSprop, Adam, NAdam, AdamW) x 3 log-spaced
   learning rates = 15 runs at 100% TRAIN labels on VAL only (TEST untouched).
3. Record for each run: best VAL accuracy, best VAL macro-F1, training time, peak
   GPU memory, and steps required to reach 90% of its own best VAL accuracy.
4. Pick the single overall best setting by highest VAL macro-F1 and repeat it on
   2 additional seeds (3 seeds total: [473, 474, 475]) to report mean +/- std.
5. Evaluate the highest-VAL-macro-F1 seed of that winning setting ONCE on TEST
   through the one-time TEST gate (`test_evals.json`).
6. Export `table_2_2_optimizers.csv`, `m2_optimizer_grid_15runs.csv`,
   `m2_optimizer_checkpoints_sha256.csv`, and `m2_optimizer_study.png`.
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
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from src.data.dataset import load_npz, to_tensor
from src.models.classification import EncoderClassifier, augment_images
from src.models.efficient_classifier import EfficientNet64
from src.models.resnet_classifier import ResNet64
from src.models.vit_classifier import ViT64
from src.training.train_classifiers import _atomic_json, _parameter_count, evaluate
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.predictions import require_filled_predictions
from src.utils.run_record import RunRecord
from src.utils.test_gate import evaluate_test_once


# Registry of supported Milestone 2 classifier builders; new Step 1 architectures
# (e.g., resnet, efficientnet, vit) register here as they are merged.
MODEL_BUILDERS: dict[str, Callable[[int], nn.Module]] = {
    "supervised_encoder": lambda num_classes: EncoderClassifier(latent_dim=256, num_classes=num_classes),
    "resnet": lambda num_classes: ResNet64(num_classes=num_classes, dropout=0.0),
    "efficientnet": lambda num_classes: EfficientNet64(num_classes=num_classes, dropout=0.3),
    "vit": lambda num_classes: ViT64(num_classes=num_classes, dropout=0.2),
}


def register_model_builder(name: str, builder: Callable[[int], nn.Module]) -> None:
    """Register a callable `(num_classes) -> nn.Module` for the optimizer study."""
    MODEL_BUILDERS[name] = builder


def build_optimizer(opt_name: str, params, lr: float, opt_kwargs: dict) -> torch.optim.Optimizer:
    """Construct one of the five Milestone 2 optimizers with documented settings."""
    kwargs = dict(opt_kwargs)
    if "betas" in kwargs and isinstance(kwargs["betas"], list):
        kwargs["betas"] = tuple(float(b) for b in kwargs["betas"])
    name = opt_name.lower()
    if name == "sgd_nesterov":
        return torch.optim.SGD(params, lr=float(lr), **kwargs)
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=float(lr), **kwargs)
    if name == "adam":
        return torch.optim.Adam(params, lr=float(lr), **kwargs)
    if name == "nadam":
        return torch.optim.NAdam(params, lr=float(lr), **kwargs)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=float(lr), **kwargs)
    raise ValueError(f"Unsupported optimizer name: {opt_name}")


def steps_to_90pct_val_accuracy(history: list[dict], best_val_accuracy: float) -> int | None:
    """Return the first logged step where VAL accuracy reaches >= 90% of best VAL accuracy."""
    if not history or best_val_accuracy <= 0.0:
        return None
    threshold = 0.90 * best_val_accuracy
    for entry in history:
        if float(entry["val_accuracy"]) >= threshold:
            return int(entry["step"])
    return int(history[-1]["step"])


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


def _format_lr_tag(lr: float) -> str:
    return f"{lr:g}".replace(".", "p")


def train_single_optimizer_run(
    *,
    run_name: str,
    model_name: str,
    model_builder: Callable[[int], nn.Module],
    opt_name: str,
    lr: float,
    opt_kwargs: dict,
    seed: int,
    cfg: dict,
    device: torch.device,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    runs_dir: Path,
    checkpoints_dir: Path,
    keep_checkpoints: bool = False,
    config_note: dict | None = None,
    kind: str = "optimizer_study",
) -> dict:
    """Train one (optimizer, lr, seed) run on the given images and evaluate on VAL only.

    `config_note` is added to the recorded configuration. Step 5 uses it to record the label
    fraction and the synthetic ratio of its training set.
    """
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
        "model": model_name,
        "optimizer": opt_name,
        "learning_rate": float(lr),
        "optimizer_kwargs": opt_kwargs,
        "seed": int(seed),
        "train_fraction": 100.0,
        "training": train_cfg,
        **(config_note or {}),
    }
    record = RunRecord(runs_dir, run_name, config=run_config, seed=seed, kind=kind)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = model_builder(classes).to(device)
    optimizer = build_optimizer(opt_name, model.parameters(), lr=lr, opt_kwargs=opt_kwargs)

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
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    model.train()
    try:
        for step in range(start_step, steps):
            epoch, batch_no = divmod(step, steps_per_epoch)
            generator = torch.Generator(device="cpu").manual_seed(seed * 100003 + epoch)
            order = torch.randperm(n, generator=generator)
            selected = order[batch_no * batch_size:(batch_no + 1) * batch_size].to(device)
            xb = augment_images(x_train[selected])
            yb = y_train[selected]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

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
                            "model": model_name, "optimizer": opt_name, "lr": lr, "seed": seed,
                            "history": history, "best_f1": best_f1,
                            "best_accuracy": best_accuracy, "best_step": best_step,
                        },
                        epoch=next_step // steps_per_epoch,
                    )
                else:
                    bad_checks += 1

            if next_step % checkpoint_every == 0 or next_step == steps:
                save_checkpoint(
                    checkpoint, model, optimizer, next_step,
                    extra={
                        "model": model_name, "optimizer": opt_name, "lr": lr, "seed": seed,
                        "history": history, "best_f1": best_f1,
                        "best_accuracy": best_accuracy, "best_step": best_step,
                        "bad_checks": bad_checks, "running_loss": running_loss,
                        "running_loss_count": running_loss_count,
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
        raise RuntimeError(f"No best checkpoint saved for {run_name}")
    best_state = torch.load(best_checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(best_state["model"])
    val_result = evaluate(model, x_val, y_val, classes)
    steps_90 = steps_to_90pct_val_accuracy(history, val_result["accuracy"])

    record.update_metrics({
        "val_accuracy": val_result["accuracy"],
        "val_macro_f1": val_result["macro_f1"],
        "best_step": best_step,
        "steps_to_90pct_val_acc": steps_90,
        "parameters": _parameter_count(model),
        "training_steps": completed_step,
        "training_time_s": training_time_s,
        "peak_gpu_mem_mb": record.data["peak_gpu_mem_mb"],
    })
    record.data["history"] = history
    record.finish("finished")
    record.data["train_time_s"] = training_time_s
    _atomic_json(record_path, record.data)

    if not keep_checkpoints and checkpoint.exists():
        checkpoint.unlink()
    if device.type == "cuda":
        del model, optimizer, scaler
        torch.cuda.empty_cache()
    return record.data


def _plot_optimizer_study(
    opt_specs: dict,
    grid_records: dict[str, list[tuple[float, dict]]],
    best_per_opt: dict[str, tuple[float, dict]],
    out_path: Path,
) -> None:
    """Create Milestone 2 Figure 2: VAL accuracy vs LR (left) & best training curves (right)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    palette = {
        "sgd_nesterov": "#1f77b4",
        "rmsprop": "#9467bd",
        "adam": "#2ca02c",
        "nadam": "#d97706",
        "adamw": "#d62728",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))

    # Left panel: VAL accuracy vs Learning Rate (log x-axis)
    for opt_name, pairs in grid_records.items():
        display = opt_specs[opt_name].get("display_name", opt_name)
        color = palette.get(opt_name, "#333333")
        lrs = [lr for lr, _ in pairs]
        accs = [rec["metrics"]["val_accuracy"] for _, rec in pairs]
        ax1.plot(lrs, accs, marker="o", linewidth=2.0, markersize=6, color=color, label=display)
    ax1.set_xscale("log")
    ax1.set_xlabel("Learning rate (log scale)")
    ax1.set_ylabel("Best VAL accuracy")
    ax1.set_title("VAL Accuracy vs Learning Rate (5 Optimisers × 3 LRs)")
    ax1.legend(fontsize=8.5)
    ax1.grid(alpha=0.25)

    # Right panel: VAL accuracy curves of the best setting per optimiser + 90%-step marker
    for opt_name, (best_lr, rec) in best_per_opt.items():
        display = opt_specs[opt_name].get("display_name", opt_name)
        color = palette.get(opt_name, "#333333")
        hist = rec.get("history", [])
        if not hist:
            continue
        steps = [pt["step"] for pt in hist]
        accs = [pt["val_accuracy"] for pt in hist]
        s90 = rec["metrics"].get("steps_to_90pct_val_acc")
        label = f"{display} (lr={best_lr:g}, 90%@{s90})"
        ax2.plot(steps, accs, linewidth=2.0, color=color, label=label)
        if s90 is not None:
            pt90 = next((pt for pt in hist if int(pt["step"]) == int(s90)), None)
            if pt90 is not None:
                ax2.scatter([pt90["step"]], [pt90["val_accuracy"]], color=color, s=55, zorder=5)
    ax2.set_xlabel("Training step")
    ax2.set_ylabel("VAL accuracy")
    ax2.set_title("Best Setting per Optimiser (dots = 90% of best VAL acc)")
    ax2.legend(fontsize=8.0)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_optimizer_study(
    *,
    config_path: str,
    data_path: str,
    model_name: str,
    model_builder: Callable[[int], nn.Module] | None = None,
    runs_dir: str | None = None,
    checkpoints_dir: str | None = None,
    test_eval_file: str | None = None,
    output_dir: str = "results",
    drive_staging_dir: str | None = None,
    skip_prediction_check: bool = False,
) -> dict:
    """Execute the full 15-run optimizer study, 3-seed confirmation, and one-time TEST eval."""
    if not skip_prediction_check:
        require_filled_predictions("results/predictions.md", ("Optimiser study",))

    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    builder = model_builder or MODEL_BUILDERS.get(model_name)
    if builder is None:
        raise KeyError(
            f"Model '{model_name}' is not registered in MODEL_BUILDERS. "
            f"Available: {sorted(MODEL_BUILDERS.keys())}"
        )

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

    runs_root = Path(runs_dir or cfg["output"]["run_record_dir"])
    ckpts_root = Path(checkpoints_dir or cfg["output"]["checkpoint_dir"])
    test_log = Path(test_eval_file or cfg["output"]["test_eval_file"])
    out_root = Path(output_dir)
    seed_main = int(cfg["seed"])
    repeat_seeds = [int(s) for s in cfg.get("repeat_seeds", [473, 474, 475])]
    classes = int(cfg["num_classes"])

    opt_specs = cfg["optimizers"]
    grid_records: dict[str, list[tuple[float, dict]]] = {}
    grid_rows: list[dict] = []

    # 1. Sweep 5 optimizers x 3 learning rates = 15 runs (VAL only)
    for opt_name, spec in opt_specs.items():
        grid_records[opt_name] = []
        opt_kwargs = spec.get("kwargs", {})
        for lr in spec["learning_rates"]:
            lr_val = float(lr)
            run_name = f"m2opt_{model_name}__{opt_name}__lr{_format_lr_tag(lr_val)}__seed{seed_main}"
            rec = train_single_optimizer_run(
                run_name=run_name,
                model_name=model_name,
                model_builder=builder,
                opt_name=opt_name,
                lr=lr_val,
                opt_kwargs=opt_kwargs,
                seed=seed_main,
                cfg=cfg,
                device=device,
                x_train=x_train,
                y_train=y_train,
                x_val=x_val,
                y_val=y_val,
                runs_dir=runs_root,
                checkpoints_dir=ckpts_root,
                keep_checkpoints=False,
            )
            grid_records[opt_name].append((lr_val, rec))
            m = rec["metrics"]
            grid_rows.append({
                "model": model_name,
                "optimizer": opt_name,
                "display_name": spec.get("display_name", opt_name),
                "learning_rate": lr_val,
                "seed": seed_main,
                "best_step": m["best_step"],
                "steps_to_90pct_val_acc": m["steps_to_90pct_val_acc"],
                "val_accuracy": round(m["val_accuracy"], 6),
                "val_macro_f1": round(m["val_macro_f1"], 6),
                "parameters": m["parameters"],
                "training_time_s": round(m["training_time_s"], 3),
                "peak_gpu_mem_mb": m["peak_gpu_mem_mb"],
            })

    # 2. Best setting per optimizer + single overall best setting
    best_per_opt: dict[str, tuple[float, dict]] = {}
    for opt_name, pairs in grid_records.items():
        best_per_opt[opt_name] = max(pairs, key=lambda item: item[1]["metrics"]["val_macro_f1"])

    best_opt_name, (best_lr, best_main_rec) = max(
        best_per_opt.items(), key=lambda item: item[1][1]["metrics"]["val_macro_f1"]
    )
    print(
        f"Overall best optimizer setting: {best_opt_name} lr={best_lr:g} "
        f"(VAL macro-F1={best_main_rec['metrics']['val_macro_f1']:.4f})"
    )

    # 3. Repeat overall best setting with remaining seeds (3 seeds total)
    seed_runs: list[dict] = []
    best_opt_kwargs = opt_specs[best_opt_name].get("kwargs", {})
    for seed in repeat_seeds:
        if seed == seed_main:
            seed_runs.append(best_main_rec)
            continue
        run_name = f"m2opt_{model_name}__{best_opt_name}__lr{_format_lr_tag(best_lr)}__seed{seed}"
        rec = train_single_optimizer_run(
            run_name=run_name,
            model_name=model_name,
            model_builder=builder,
            opt_name=best_opt_name,
            lr=best_lr,
            opt_kwargs=best_opt_kwargs,
            seed=seed,
            cfg=cfg,
            device=device,
            x_train=x_train,
            y_train=y_train,
            x_val=x_val,
            y_val=y_val,
            runs_dir=runs_root,
            checkpoints_dir=ckpts_root,
            keep_checkpoints=False,
        )
        seed_runs.append(rec)

    # 4. Evaluate the best seed run of the winning setting ONCE on TEST
    best_seed_rec = max(seed_runs, key=lambda r: r["metrics"]["val_macro_f1"])
    best_seed_name = best_seed_rec["run_id"]
    best_seed_ckpt = ckpts_root / f"{best_seed_name}_best.pt"
    test_id = f"m2-best-optimizer-{best_seed_name}"

    model_best = builder(classes).to(device)
    best_state = torch.load(best_seed_ckpt, map_location=device, weights_only=False)
    model_best.load_state_dict(best_state["model"])

    existing_test_log = json.loads(test_log.read_text(encoding="utf-8")) if test_log.exists() else {}
    if test_id in existing_test_log:
        test_result = existing_test_log[test_id]["metrics"]
    else:
        def _eval_test():
            measured = evaluate(model_best, x_test, y_test, classes)
            preds = measured.pop("predictions")
            np.savez_compressed(
                runs_root / f"{best_seed_name}_test_predictions.npz",
                y_true=y_test.cpu().numpy(),
                y_pred=np.asarray(preds, dtype=np.int64),
            )
            return measured

        test_result = evaluate_test_once(
            test_id, best_seed_ckpt, _eval_test, log_path=str(test_log)
        )

    # Update best seed run record with one-time TEST metrics
    best_seed_rec["metrics"]["test_accuracy"] = test_result["accuracy"]
    best_seed_rec["metrics"]["test_macro_f1"] = test_result["macro_f1"]
    best_seed_rec["metrics"]["inference_ms_per_image"] = test_result["inference_ms_per_image"]
    _atomic_json(runs_root / f"{best_seed_name}.json", best_seed_rec)

    # 5. Export tables & Figure 2
    _write_csv(
        out_root / "tables" / "m2_optimizer_grid_15runs.csv",
        grid_rows,
        list(grid_rows[0].keys()),
    )

    win_val_accs = np.array([r["metrics"]["val_accuracy"] for r in seed_runs], dtype=float)
    win_val_f1s = np.array([r["metrics"]["val_macro_f1"] for r in seed_runs], dtype=float)
    ddof = 1 if len(seed_runs) > 1 else 0

    table_2_2_rows: list[dict] = []
    for opt_name, (opt_best_lr, rec) in best_per_opt.items():
        all_f1s = [r["metrics"]["val_macro_f1"] for _, r in grid_records[opt_name]]
        lr_sensitivity = max(all_f1s) - min(all_f1s)
        is_winner = opt_name == best_opt_name
        m = rec["metrics"]
        table_2_2_rows.append({
            "optimizer": opt_specs[opt_name].get("display_name", opt_name),
            "best_lr": opt_best_lr,
            "val_accuracy": round(float(win_val_accs.mean()) if is_winner else m["val_accuracy"], 6),
            "val_accuracy_std": round(float(win_val_accs.std(ddof=ddof)), 6) if is_winner else "",
            "val_macro_f1": round(float(win_val_f1s.mean()) if is_winner else m["val_macro_f1"], 6),
            "val_macro_f1_std": round(float(win_val_f1s.std(ddof=ddof)), 6) if is_winner else "",
            "steps_to_90pct_val_acc": m["steps_to_90pct_val_acc"],
            "lr_sensitivity_f1_range": round(lr_sensitivity, 6),
            "training_time_s": round(m["training_time_s"], 3),
            "test_accuracy": round(test_result["accuracy"], 6) if is_winner else "",
            "test_macro_f1": round(test_result["macro_f1"], 6) if is_winner else "",
            "is_best_overall": is_winner,
        })

    _write_csv(
        out_root / "tables" / "table_2_2_optimizers.csv",
        table_2_2_rows,
        list(table_2_2_rows[0].keys()),
    )

    ckpt_rows = []
    for rec in seed_runs:
        ckpt_file = ckpts_root / f"{rec['run_id']}_best.pt"
        if ckpt_file.exists():
            is_test_eval = rec["run_id"] == best_seed_name
            ckpt_rows.append({
                "checkpoint_id": rec["run_id"],
                "model": model_name,
                "optimizer": best_opt_name,
                "filename": ckpt_file.name,
                "sha256": _sha256(ckpt_file),
                "split_evaluation": "VAL; TEST once" if is_test_eval else "VAL only",
                "notes": f"lr={best_lr:g}, seed={rec['seed']}",
            })
    if ckpt_rows:
        _write_csv(
            out_root / "tables" / "m2_optimizer_checkpoints_sha256.csv",
            ckpt_rows,
            list(ckpt_rows[0].keys()),
        )

    _plot_optimizer_study(
        opt_specs,
        grid_records,
        best_per_opt,
        out_root / "figures" / "m2_optimizer_study.png",
    )

    if drive_staging_dir is not None:
        staging = Path(drive_staging_dir)
        (staging / "checkpoints").mkdir(parents=True, exist_ok=True)
        (staging / "predictions").mkdir(parents=True, exist_ok=True)
        for rec in seed_runs:
            ckpt_file = ckpts_root / f"{rec['run_id']}_best.pt"
            if ckpt_file.exists():
                shutil.copy2(ckpt_file, staging / "checkpoints" / ckpt_file.name)
        pred_file = runs_root / f"{best_seed_name}_test_predictions.npz"
        if pred_file.exists():
            shutil.copy2(pred_file, staging / "predictions" / pred_file.name)
        if test_log.exists():
            shutil.copy2(test_log, staging / test_log.name)

    return {
        "model": model_name,
        "best_optimizer": best_opt_name,
        "best_lr": best_lr,
        "best_seed_run": best_seed_name,
        "val_accuracy_mean": float(win_val_accs.mean()),
        "val_accuracy_std": float(win_val_accs.std(ddof=ddof)),
        "val_macro_f1_mean": float(win_val_f1s.mean()),
        "val_macro_f1_std": float(win_val_f1s.std(ddof=ddof)),
        "test_accuracy": float(test_result["accuracy"]),
        "test_macro_f1": float(test_result["macro_f1"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/milestone2_optimizers.yaml")
    parser.add_argument("--data", required=True, help="Path to imagenet10_64_rgb.npz")
    parser.add_argument("--model", required=True, help="Registered Step 1 winning classifier name")
    parser.add_argument("--runs-dir", default=None)
    parser.add_argument("--checkpoints-dir", default=None)
    parser.add_argument("--test-eval-file", default=None)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--drive-staging-dir", default=None)
    args = parser.parse_args()

    summary = run_optimizer_study(
        config_path=args.config,
        data_path=args.data,
        model_name=args.model,
        runs_dir=args.runs_dir,
        checkpoints_dir=args.checkpoints_dir,
        test_eval_file=args.test_eval_file,
        output_dir=args.output_dir,
        drive_staging_dir=args.drive_staging_dir,
    )
    print("Optimizer study complete:", summary)


if __name__ == "__main__":
    main()
