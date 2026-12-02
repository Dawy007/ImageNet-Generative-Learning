"""Controlled tuning and evaluation study for Milestone 1 fine-tuned encoder classifier.

Workflow:
1. Initialize EncoderClassifier from the selected Milestone 1 autoencoder (`ae_z256`).
2. Sweep 6 hyperparameter trials on VAL only (`skip_test=True`) comparing uniform
   learning rates against differential learning rates (gentle encoder lr + faster
   head lr), registering every trial in `results/trials.json` (<= 8 trial budget).
3. Select the winning trial strictly by highest VAL Macro-F1.
4. Train/evaluate the winning `fine_tuned_encoder` at 100% labels (evaluating TEST
   once through the one-time TEST gate).
5. Reuse the winning settings unchanged at 10% labels across the three configured
   seeds (`[473, 474, 475]`).
6. Export trial/summary CSV tables, checkpoint SHA-256 hashes, and comparison plots
   against the frozen probes.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from src.data.dataset import load_npz, to_tensor
from src.training.train_classifiers import (
    AE_CHECKPOINT_DIR,
    AE_RUN_DIR,
    encode_means,
    load_ae,
    run_one,
    select_ae_run,
)
from src.utils.ledger import register_trial
from src.utils.predictions import require_filled_predictions


FINETUNE_TRIALS = (
    {"trial_id": "uniform_lr1e-4_wd1e-4", "encoder_lr": None, "head_lr": 1e-4, "weight_decay": 1e-4},
    {"trial_id": "uniform_lr3e-4_wd1e-4", "encoder_lr": None, "head_lr": 3e-4, "weight_decay": 1e-4},
    {"trial_id": "uniform_lr1e-3_wd1e-4", "encoder_lr": None, "head_lr": 1e-3, "weight_decay": 1e-4},
    {"trial_id": "diff_enc1e-4_head1e-3_wd1e-4", "encoder_lr": 1e-4, "head_lr": 1e-3, "weight_decay": 1e-4},
    {"trial_id": "diff_enc3e-4_head1e-3_wd1e-4", "encoder_lr": 3e-4, "head_lr": 1e-3, "weight_decay": 1e-4},
    {"trial_id": "diff_enc1e-4_head1e-3_wd1e-3", "encoder_lr": 1e-4, "head_lr": 1e-3, "weight_decay": 1e-3},
)


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _make_cfg(
    base_cfg: dict,
    *,
    head_lr: float,
    weight_decay: float,
    runs_dir: Path,
    checkpoints_dir: Path,
    test_eval_file: Path,
) -> dict:
    cfg = copy.deepcopy(base_cfg)
    cfg["training"]["learning_rate"] = float(head_lr)
    cfg["training"]["weight_decay"] = float(weight_decay)
    cfg["output"]["run_record_dir"] = str(runs_dir)
    cfg["output"]["checkpoint_dir"] = str(checkpoints_dir)
    cfg["output"]["test_eval_file"] = str(test_eval_file)
    return cfg


def _load_optional_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _plot_finetune_study(
    trial_rows: list[dict],
    finetune_final: dict,
    finetune_label10: list[dict],
    runs_root: Path,
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10))

    # (a) Fine-tuned encoder VAL trials (blue=uniform, orange=differential, green=chosen)
    ax = axes[0, 0]
    labels = [r["trial_id"] for r in trial_rows]
    scores = [r["val_macro_f1"] for r in trial_rows]
    colors = [
        "#2ca02c" if r["selected"]
        else ("#ff7f0e" if r["mode"] == "differential" else "#1f77b4")
        for r in trial_rows
    ]
    bars = ax.bar(range(len(labels)), scores, color=colors)
    ax.set_xticks(range(len(labels)), labels, rotation=28, ha="right", fontsize=7.5)
    ax.set_ylabel("VAL Macro-F1")
    ax.set_title("Fine-Tuned Encoder: VAL Hyperparameter Trials (green = chosen)")
    ax.grid(axis="y", alpha=0.25)
    for bar, score in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width() / 2, score + 0.005, f"{score:.3f}",
                ha="center", va="bottom", fontsize=7.5)

    # (b) Training/VAL cross-entropy and VAL Macro-F1 curve of chosen fine-tuned encoder
    ax = axes[0, 1]
    hist = finetune_final.get("history", [])
    if hist:
        steps = [pt["step"] for pt in hist]
        ax.plot(steps, [pt["val_macro_f1"] for pt in hist],
                marker="o", markersize=3, linewidth=2.0, color="#2ca02c", label="VAL Macro-F1")
        ax.plot(steps, [pt["val_accuracy"] for pt in hist],
                linestyle="--", linewidth=1.6, color="#1f77b4", label="VAL Accuracy")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Validation score")
    ax.set_title("Chosen Fine-Tuned Encoder: Validation Curve (100% labels)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)

    # (c) Frozen Probes vs Fine-Tuned Encoder (100% labels: VAL & TEST Macro-F1)
    ax = axes[1, 0]
    lin_rec = _load_optional_json(runs_root / "linear_probe.json")
    mlp_rec = _load_optional_json(runs_root / "mlp_probe.json")
    comp_models = []
    if lin_rec and "metrics" in lin_rec:
        comp_models.append(("Linear Probe\n(frozen)", lin_rec["metrics"]))
    if mlp_rec and "metrics" in mlp_rec:
        comp_models.append(("MLP Probe\n(frozen)", mlp_rec["metrics"]))
    comp_models.append(("Fine-Tuned Encoder\n(unlocked)", finetune_final["metrics"]))

    x = np.arange(len(comp_models))
    width = 0.35
    val_vals = [m["val_macro_f1"] for _, m in comp_models]
    test_vals = [m["test_macro_f1"] for _, m in comp_models]
    b1 = ax.bar(x - width / 2, val_vals, width, label="VAL Macro-F1", color="#1f77b4")
    b2 = ax.bar(x + width / 2, test_vals, width, label="TEST Macro-F1", color="#d62728")
    ax.set_xticks(x, [name for name, _ in comp_models], fontsize=8.5)
    ax.set_ylabel("Macro-F1")
    ax.set_title("Effect of Unfreezing Encoder: Probes vs Fine-Tuning (100% labels)")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    for bar, val in [*zip(b1, val_vals), *zip(b2, test_vals)]:
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.006, f"{val:.3f}",
                ha="center", va="bottom", fontsize=7.5)

    # (d) Label efficiency (100% vs 10% TEST Macro-F1)
    ax = axes[1, 1]
    ft_l10_test = np.array([r["metrics"]["test_macro_f1"] for r in finetune_label10], dtype=float)
    lin_l10 = [
        _load_optional_json(runs_root / f"linear_probe_label10_seed{s}.json")
        for s in (473, 474, 475)
    ]
    if lin_rec and all(r is not None for r in lin_l10):
        lin_l10_test = np.array([r["metrics"]["test_macro_f1"] for r in lin_l10], dtype=float)
        groups = ["Linear Probe", "Fine-Tuned Encoder"]
        full_t = [lin_rec["metrics"]["test_macro_f1"], finetune_final["metrics"]["test_macro_f1"]]
        l10_mean = [float(lin_l10_test.mean()), float(ft_l10_test.mean())]
        l10_std = [float(lin_l10_test.std(ddof=1)), float(ft_l10_test.std(ddof=1))]
        xg = np.arange(2)
        ax.bar(xg - width / 2, full_t, width, label="100% TRAIN labels", color="#1f77b4")
        ax.bar(xg + width / 2, l10_mean, width, yerr=l10_std, capsize=5,
               label="10% TRAIN labels (mean ± SD, 3 seeds)", color="#9467bd")
        ax.set_xticks(xg, groups)
    else:
        ft_l10_val = np.array([r["metrics"]["val_macro_f1"] for r in finetune_label10], dtype=float)
        xg = np.arange(2)
        ax.bar(xg - width / 2,
               [finetune_final["metrics"]["val_macro_f1"], finetune_final["metrics"]["test_macro_f1"]],
               width, label="100% TRAIN labels", color="#1f77b4")
        ax.bar(xg + width / 2,
               [float(ft_l10_val.mean()), float(ft_l10_test.mean())],
               width, yerr=[float(ft_l10_val.std(ddof=1)), float(ft_l10_test.std(ddof=1))],
               capsize=5, label="10% TRAIN labels (mean ± SD)", color="#9467bd")
        ax.set_xticks(xg, ["VAL Macro-F1", "TEST Macro-F1"])
    ax.set_ylabel("TEST Macro-F1")
    ax.set_title("Label Efficiency (100% vs 10% Labels)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_finetune_study(
    *,
    config_path: str,
    data_path: str,
    ae_runs_dir: str,
    ae_checkpoints_dir: str,
    runs_dir: str,
    checkpoints_dir: str,
    test_eval_file: str,
    trials_ledger_path: str = "results/trials.json",
    output_dir: str = "results",
    drive_staging_dir: str | None = None,
) -> dict:
    base_cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    device_name = base_cfg["training"].get("device", "auto")
    device = torch.device(
        "cuda" if device_name == "auto" and torch.cuda.is_available()
        else "cpu" if device_name == "auto" else device_name
    )

    data = load_npz(data_path)
    ae_run = select_ae_run(ae_runs_dir)
    print(f"Selected autoencoder: {ae_run['run_id']} (VAL MSE/pixel={ae_run['metrics']['val_mse_per_pixel']:.6f})")
    ae_model = load_ae(ae_run, ae_checkpoints_dir, device)
    latent_dim = ae_model.latent_dim
    ae_state = {k: v.detach().clone() for k, v in ae_model.encoder.state_dict().items()}

    x_train = to_tensor(data.split("train")[0], device)
    y_train = torch.as_tensor(data.split("train")[1], dtype=torch.long, device=device)
    x_val = to_tensor(data.split("val")[0], device)
    y_val = torch.as_tensor(data.split("val")[1], dtype=torch.long, device=device)
    x_test = to_tensor(data.split("test")[0], device)
    y_test = torch.as_tensor(data.split("test")[1], dtype=torch.long, device=device)

    # Dummy empty tensors since fine_tuned_encoder operates directly on images
    dummy_features = torch.empty((0, latent_dim), device=device)

    runs_root = Path(runs_dir)
    trials_runs_dir = runs_root / "trials"
    ckpts_root = Path(checkpoints_dir)
    trials_ckpts_dir = ckpts_root / "trials_finetune"
    test_log = Path(test_eval_file)
    seed_main = int(base_cfg["seed"])

    # 1. Sweep 6 VAL-only trials
    trial_records: list[tuple[dict, dict]] = []
    for spec in FINETUNE_TRIALS:
        trial_id = spec["trial_id"]
        register_trial("fine_tuned_encoder", trial_id, spec, path=trials_ledger_path)
        t_cfg = _make_cfg(
            base_cfg,
            head_lr=spec["head_lr"],
            weight_decay=spec["weight_decay"],
            runs_dir=trials_runs_dir,
            checkpoints_dir=trials_ckpts_dir,
            test_eval_file=test_log,
        )
        run_name = f"fine_tuned_encoder__{trial_id}"
        rec = run_one(
            name=run_name,
            kind="fine_tuned_encoder",
            seed=seed_main,
            train_fraction=100.0,
            cfg=t_cfg,
            data=data,
            device=device,
            latent_dim=latent_dim,
            vae_state=ae_state,
            vae_model=ae_model,
            train_images=x_train,
            train_labels=y_train,
            val_images=x_val,
            val_labels=y_val,
            test_images=x_test,
            test_labels=y_test,
            train_features=dummy_features,
            val_features=dummy_features,
            skip_test=True,
            encoder_lr=spec["encoder_lr"],
        )
        trial_records.append((spec, rec))
        # Clean up temporary VAL-trial .pt files to save local disk space
        for suffix in ("_best.pt", "_last.pt"):
            tmp_pt = trials_ckpts_dir / f"{run_name}{suffix}"
            if tmp_pt.exists():
                tmp_pt.unlink()

    best_spec, _ = max(trial_records, key=lambda item: item[1]["metrics"]["val_macro_f1"])
    trial_rows = []
    for spec, rec in trial_records:
        m = rec["metrics"]
        enc_lr_val = spec["head_lr"] if spec["encoder_lr"] is None else spec["encoder_lr"]
        trial_rows.append({
            "model": "fine_tuned_encoder",
            "trial_id": spec["trial_id"],
            "mode": "uniform" if spec["encoder_lr"] is None else "differential",
            "encoder_lr": enc_lr_val,
            "head_lr": spec["head_lr"],
            "weight_decay": spec["weight_decay"],
            "best_step": m["best_step"],
            "val_accuracy": round(m["val_accuracy"], 6),
            "val_macro_f1": round(m["val_macro_f1"], 6),
            "parameters": m["parameters"],
            "training_time_s": round(m["training_time_s"], 3),
            "peak_gpu_mem_mb": m["peak_gpu_mem_mb"],
            "selected": spec["trial_id"] == best_spec["trial_id"],
        })

    out_root = Path(output_dir)
    _write_csv(
        out_root / "tables" / "finetune_hyperparameter_trials.csv",
        trial_rows,
        [
            "model", "trial_id", "mode", "encoder_lr", "head_lr", "weight_decay",
            "best_step", "val_accuracy", "val_macro_f1", "parameters",
            "training_time_s", "peak_gpu_mem_mb", "selected",
        ],
    )
    print(f"Chosen fine_tuned_encoder trial: {best_spec}")

    # 2. Final 100%-label run with one-time TEST evaluation
    best_cfg = _make_cfg(
        base_cfg,
        head_lr=best_spec["head_lr"],
        weight_decay=best_spec["weight_decay"],
        runs_dir=runs_root,
        checkpoints_dir=ckpts_root,
        test_eval_file=test_log,
    )
    finetune_final = run_one(
        name="fine_tuned_encoder",
        kind="fine_tuned_encoder",
        seed=seed_main,
        train_fraction=100.0,
        cfg=best_cfg,
        data=data,
        device=device,
        latent_dim=latent_dim,
        vae_state=ae_state,
        vae_model=ae_model,
        train_images=x_train,
        train_labels=y_train,
        val_images=x_val,
        val_labels=y_val,
        test_images=x_test,
        test_labels=y_test,
        train_features=dummy_features,
        val_features=dummy_features,
        skip_test=False,
        encoder_lr=best_spec["encoder_lr"],
    )

    # 3. Label-efficiency 10%-label runs across 3 seeds (unchanged chosen settings)
    label10_runs: list[dict] = []
    for seed in base_cfg["label_efficiency"]["repeat_seeds"]:
        rec = run_one(
            name=f"fine_tuned_encoder_label10_seed{seed}",
            kind="fine_tuned_encoder",
            seed=int(seed),
            train_fraction=10.0,
            cfg=best_cfg,
            data=data,
            device=device,
            latent_dim=latent_dim,
            vae_state=ae_state,
            vae_model=ae_model,
            train_images=x_train,
            train_labels=y_train,
            val_images=x_val,
            val_labels=y_val,
            test_images=x_test,
            test_labels=y_test,
            train_features=dummy_features,
            val_features=dummy_features,
            skip_test=False,
            encoder_lr=best_spec["encoder_lr"],
        )
        label10_runs.append(rec)

    # 4. Summary CSV & checkpoint SHA-256 table
    l10_val_acc = np.array([r["metrics"]["val_accuracy"] for r in label10_runs], dtype=float)
    l10_val_f1 = np.array([r["metrics"]["val_macro_f1"] for r in label10_runs], dtype=float)
    l10_test_acc = np.array([r["metrics"]["test_accuracy"] for r in label10_runs], dtype=float)
    l10_test_f1 = np.array([r["metrics"]["test_macro_f1"] for r in label10_runs], dtype=float)

    summary_rows = [
        {
            "run_group": "fine_tuned_encoder_100pct",
            "model": "fine_tuned_encoder",
            "label_fraction": 1.0,
            "chosen_setting": best_spec["trial_id"],
            "val_accuracy": round(finetune_final["metrics"]["val_accuracy"], 6),
            "val_accuracy_std": "",
            "val_macro_f1": round(finetune_final["metrics"]["val_macro_f1"], 6),
            "val_macro_f1_std": "",
            "test_accuracy": round(finetune_final["metrics"]["test_accuracy"], 6),
            "test_accuracy_std": "",
            "test_macro_f1": round(finetune_final["metrics"]["test_macro_f1"], 6),
            "test_macro_f1_std": "",
            "parameters": finetune_final["metrics"]["parameters"],
            "training_time_s": round(finetune_final["metrics"]["training_time_s"], 3),
            "inference_ms_per_image": round(finetune_final["metrics"]["inference_ms_per_image"], 6),
            "peak_gpu_mem_mb": finetune_final["metrics"]["peak_gpu_mem_mb"],
        },
        {
            "run_group": "fine_tuned_encoder_10pct_3seeds",
            "model": "fine_tuned_encoder",
            "label_fraction": 0.10,
            "chosen_setting": best_spec["trial_id"],
            "val_accuracy": round(float(l10_val_acc.mean()), 6),
            "val_accuracy_std": round(float(l10_val_acc.std(ddof=1)), 6),
            "val_macro_f1": round(float(l10_val_f1.mean()), 6),
            "val_macro_f1_std": round(float(l10_val_f1.std(ddof=1)), 6),
            "test_accuracy": round(float(l10_test_acc.mean()), 6),
            "test_accuracy_std": round(float(l10_test_acc.std(ddof=1)), 6),
            "test_macro_f1": round(float(l10_test_f1.mean()), 6),
            "test_macro_f1_std": round(float(l10_test_f1.std(ddof=1)), 6),
            "parameters": finetune_final["metrics"]["parameters"],
            "training_time_s": round(float(np.mean([r["metrics"]["training_time_s"] for r in label10_runs])), 3),
            "inference_ms_per_image": round(float(np.mean([r["metrics"]["inference_ms_per_image"] for r in label10_runs])), 6),
            "peak_gpu_mem_mb": max(r["metrics"]["peak_gpu_mem_mb"] for r in label10_runs),
        },
    ]
    _write_csv(
        out_root / "tables" / "finetune_results_summary.csv",
        summary_rows,
        list(summary_rows[0].keys()),
    )

    ckpt_rows = []
    final_runs = [finetune_final, *label10_runs]
    for run in final_runs:
        ckpt_file = ckpts_root / f"{run['run_id']}_best.pt"
        ckpt_rows.append({
            "checkpoint_id": run["run_id"],
            "model": run["config"]["kind"],
            "filename": ckpt_file.name,
            "sha256": _sha256(ckpt_file),
            "split_evaluation": "VAL; TEST once",
            "notes": f"{run['config']['train_fraction']:g}% labels, seed {run['config']['seed']}",
        })
    _write_csv(
        out_root / "tables" / "finetune_checkpoints_sha256.csv",
        ckpt_rows,
        ["checkpoint_id", "model", "filename", "sha256", "split_evaluation", "notes"],
    )

    _plot_finetune_study(
        trial_rows,
        finetune_final,
        label10_runs,
        runs_root,
        out_root / "figures" / "finetune_study_curves.png",
    )

    if drive_staging_dir is not None:
        staging = Path(drive_staging_dir)
        (staging / "checkpoints").mkdir(parents=True, exist_ok=True)
        (staging / "predictions").mkdir(parents=True, exist_ok=True)
        for run in final_runs:
            best_pt = ckpts_root / f"{run['run_id']}_best.pt"
            last_pt = ckpts_root / f"{run['run_id']}_last.pt"
            pred_npz = runs_root / f"{run['run_id']}_predictions.npz"
            if best_pt.exists():
                shutil.copy2(best_pt, staging / "checkpoints" / best_pt.name)
            if last_pt.exists():
                shutil.copy2(last_pt, staging / "checkpoints" / last_pt.name)
            if pred_npz.exists():
                shutil.copy2(pred_npz, staging / "predictions" / pred_npz.name)
        if test_log.exists():
            shutil.copy2(test_log, staging / test_log.name)

    return {
        "best_finetune": best_spec,
        "finetune_final": finetune_final["metrics"],
        "label10_val_f1_mean": float(l10_val_f1.mean()),
        "label10_val_f1_std": float(l10_val_f1.std(ddof=1)),
        "label10_test_f1_mean": float(l10_test_f1.mean()),
        "label10_test_f1_std": float(l10_test_f1.std(ddof=1)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/classification.yaml")
    parser.add_argument("--data", required=True, help="Path to imagenet10_64_rgb.npz")
    parser.add_argument("--ae-runs-dir", default=AE_RUN_DIR)
    parser.add_argument("--ae-checkpoints-dir", default=AE_CHECKPOINT_DIR)
    parser.add_argument("--runs-dir", default="results/runs")
    parser.add_argument("--checkpoints-dir", required=True, help="Directory to store classifier .pt checkpoints")
    parser.add_argument("--test-eval-file", required=True, help="Path to test_evals.json log")
    parser.add_argument("--trials-ledger", default="results/trials.json")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--drive-staging-dir", default=None, help="Optional folder staging files to upload to Drive")
    args = parser.parse_args()

    require_filled_predictions("results/predictions.md", ("Autoencoder settings", "Label efficiency"))
    summary = run_finetune_study(
        config_path=args.config,
        data_path=args.data,
        ae_runs_dir=args.ae_runs_dir,
        ae_checkpoints_dir=args.ae_checkpoints_dir,
        runs_dir=args.runs_dir,
        checkpoints_dir=args.checkpoints_dir,
        test_eval_file=args.test_eval_file,
        trials_ledger_path=args.trials_ledger,
        output_dir=args.output_dir,
        drive_staging_dir=args.drive_staging_dir,
    )
    print("Fine-tune study complete:", summary)


if __name__ == "__main__":
    main()
