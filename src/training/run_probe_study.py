"""Controlled tuning and evaluation study for Milestone 1 frozen-encoder probes.

Workflow:
1. Encode TRAIN and VAL images once with the selected Milestone 1 autoencoder.
2. Sweep up to 8 hyperparameter trials on VAL only (`skip_test=True`) for both
   `linear_probe` and `mlp_probe`, registering each trial in `results/trials.json`.
3. Select the best trial per probe strictly by highest VAL macro-F1.
4. Train/evaluate the winning `linear_probe` and `mlp_probe` at 100% labels
   (evaluating TEST once through the TEST gate).
5. Reuse the winning `linear_probe` settings unchanged at 10% labels across the
   three configured seeds (`[473, 474, 475]`).
6. Export trial/summary CSV tables, checkpoint SHA-256 hashes, and summary plots.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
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


LINEAR_TRIALS = (
    {"trial_id": "lr1e-4_wd1e-4", "lr": 1e-4, "weight_decay": 1e-4},
    {"trial_id": "lr3e-4_wd1e-4", "lr": 3e-4, "weight_decay": 1e-4},
    {"trial_id": "lr1e-3_wd1e-4", "lr": 1e-3, "weight_decay": 1e-4},
    {"trial_id": "lr3e-3_wd1e-4", "lr": 3e-3, "weight_decay": 1e-4},
    {"trial_id": "lr1e-3_wd0", "lr": 1e-3, "weight_decay": 0.0},
    {"trial_id": "lr1e-3_wd1e-3", "lr": 1e-3, "weight_decay": 1e-3},
)

MLP_TRIALS = (
    {"trial_id": "h128_lr3e-4", "lr": 3e-4, "weight_decay": 1e-4, "hidden_dim": 128},
    {"trial_id": "h128_lr1e-3", "lr": 1e-3, "weight_decay": 1e-4, "hidden_dim": 128},
    {"trial_id": "h128_lr3e-3", "lr": 3e-3, "weight_decay": 1e-4, "hidden_dim": 128},
    {"trial_id": "h256_lr3e-4", "lr": 3e-4, "weight_decay": 1e-4, "hidden_dim": 256},
    {"trial_id": "h256_lr1e-3", "lr": 1e-3, "weight_decay": 1e-4, "hidden_dim": 256},
    {"trial_id": "h256_lr3e-3", "lr": 3e-3, "weight_decay": 1e-4, "hidden_dim": 256},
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


def _make_trial_cfg(
    base_cfg: dict,
    *,
    lr: float,
    weight_decay: float,
    runs_dir: Path,
    checkpoints_dir: Path,
    test_eval_file: Path,
) -> dict:
    cfg = copy.deepcopy(base_cfg)
    cfg["training"]["learning_rate"] = float(lr)
    cfg["training"]["weight_decay"] = float(weight_decay)
    cfg["output"]["run_record_dir"] = str(runs_dir)
    cfg["output"]["checkpoint_dir"] = str(checkpoints_dir)
    cfg["output"]["test_eval_file"] = str(test_eval_file)
    return cfg


def _plot_probe_study(
    linear_trials: list[dict],
    mlp_trials: list[dict],
    linear_final: dict,
    mlp_final: dict,
    label10_runs: list[dict],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))

    # (a) Linear probe hyperparameter trials on VAL
    ax = axes[0, 0]
    labels_lin = [row["trial_id"] for row in linear_trials]
    scores_lin = [row["val_macro_f1"] for row in linear_trials]
    colors_lin = ["#1f77b4" if not row["selected"] else "#2ca02c" for row in linear_trials]
    bars = ax.bar(range(len(labels_lin)), scores_lin, color=colors_lin)
    ax.set_xticks(range(len(labels_lin)), labels_lin, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("VAL Macro-F1")
    ax.set_title("Linear Probe: VAL Hyperparameter Trials (green = chosen)")
    ax.grid(axis="y", alpha=0.25)
    for bar, score in zip(bars, scores_lin):
        ax.text(bar.get_x() + bar.get_width() / 2, score + 0.004, f"{score:.3f}",
                ha="center", va="bottom", fontsize=7.5)

    # (b) MLP probe hyperparameter trials on VAL
    ax = axes[0, 1]
    labels_mlp = [row["trial_id"] for row in mlp_trials]
    scores_mlp = [row["val_macro_f1"] for row in mlp_trials]
    colors_mlp = ["#ff7f0e" if not row["selected"] else "#2ca02c" for row in mlp_trials]
    bars = ax.bar(range(len(labels_mlp)), scores_mlp, color=colors_mlp)
    ax.set_xticks(range(len(labels_mlp)), labels_mlp, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("VAL Macro-F1")
    ax.set_title("MLP Probe: VAL Hyperparameter Trials (green = chosen)")
    ax.grid(axis="y", alpha=0.25)
    for bar, score in zip(bars, scores_mlp):
        ax.text(bar.get_x() + bar.get_width() / 2, score + 0.004, f"{score:.3f}",
                ha="center", va="bottom", fontsize=7.5)

    # (c) Chosen probes: validation Macro-F1 curves over training steps
    ax = axes[1, 0]
    for run, title, color in (
        (linear_final, "Linear Probe (chosen)", "#1f77b4"),
        (mlp_final, "MLP Probe (chosen)", "#d62728"),
    ):
        hist = run.get("history", [])
        if hist:
            steps = [pt["step"] for pt in hist]
            ax.plot(steps, [pt["val_macro_f1"] for pt in hist],
                    marker="o", markersize=3, linewidth=1.8, label=f"{title} VAL Macro-F1", color=color)
            ax.plot(steps, [pt["val_accuracy"] for pt in hist],
                    linestyle="--", alpha=0.65, linewidth=1.3, label=f"{title} VAL Acc", color=color)
    ax.set_xlabel("Training step")
    ax.set_ylabel("Validation score")
    ax.set_title("Chosen Probes: Validation Learning Curves (100% labels)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # (d) Linear probe label efficiency (100% vs 10% across 3 seeds)
    ax = axes[1, 1]
    l10_val_f1 = np.array([r["metrics"]["val_macro_f1"] for r in label10_runs], dtype=float)
    l10_test_f1 = np.array([r["metrics"]["test_macro_f1"] for r in label10_runs], dtype=float)
    x = np.arange(2)
    width = 0.34
    full_scores = [linear_final["metrics"]["val_macro_f1"], linear_final["metrics"]["test_macro_f1"]]
    l10_means = [float(l10_val_f1.mean()), float(l10_test_f1.mean())]
    l10_stds = [float(l10_val_f1.std(ddof=1)), float(l10_test_f1.std(ddof=1))]

    ax.bar(x - width / 2, full_scores, width, label="100% TRAIN labels", color="#1f77b4")
    ax.bar(x + width / 2, l10_means, width, yerr=l10_stds, capsize=5,
           label="10% TRAIN labels (mean ± SD, 3 seeds)", color="#9467bd")
    ax.set_xticks(x, ["VAL Macro-F1", "TEST Macro-F1"])
    ax.set_ylabel("Macro-F1")
    ax.set_title("Linear Probe Label Efficiency: 100% vs 10% Labels")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_probe_study(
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

    print("Encoding TRAIN and VAL images once with frozen autoencoder encoder...")
    train_features = encode_means(ae_model, x_train)
    val_features = encode_means(ae_model, x_val)

    runs_root = Path(runs_dir)
    trials_runs_dir = runs_root / "trials"
    ckpts_root = Path(checkpoints_dir)
    trials_ckpts_dir = ckpts_root / "trials"
    test_log = Path(test_eval_file)
    seed_main = int(base_cfg["seed"])

    trial_rows: list[dict] = []

    # 1. Sweep Linear Probe trials on VAL only
    linear_records: list[tuple[dict, dict]] = []
    for spec in LINEAR_TRIALS:
        trial_id = spec["trial_id"]
        register_trial("linear_probe", trial_id, spec, path=trials_ledger_path)
        t_cfg = _make_trial_cfg(
            base_cfg,
            lr=spec["lr"],
            weight_decay=spec["weight_decay"],
            runs_dir=trials_runs_dir,
            checkpoints_dir=trials_ckpts_dir,
            test_eval_file=test_log,
        )
        rec = run_one(
            name=f"linear_probe__{trial_id}",
            kind="linear_probe",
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
            train_features=train_features,
            val_features=val_features,
            skip_test=True,
        )
        linear_records.append((spec, rec))

    best_linear_spec, _ = max(linear_records, key=lambda item: item[1]["metrics"]["val_macro_f1"])
    linear_trial_rows = []
    for spec, rec in linear_records:
        m = rec["metrics"]
        row = {
            "model": "linear_probe",
            "trial_id": spec["trial_id"],
            "learning_rate": spec["lr"],
            "weight_decay": spec["weight_decay"],
            "hidden_dim": "",
            "best_step": m["best_step"],
            "val_accuracy": round(m["val_accuracy"], 6),
            "val_macro_f1": round(m["val_macro_f1"], 6),
            "parameters": m["parameters"],
            "training_time_s": round(m["training_time_s"], 3),
            "peak_gpu_mem_mb": m["peak_gpu_mem_mb"],
            "selected": spec["trial_id"] == best_linear_spec["trial_id"],
        }
        linear_trial_rows.append(row)
        trial_rows.append(row)

    # 2. Sweep MLP Probe trials on VAL only
    mlp_records: list[tuple[dict, dict]] = []
    for spec in MLP_TRIALS:
        trial_id = spec["trial_id"]
        register_trial("mlp_probe", trial_id, spec, path=trials_ledger_path)
        t_cfg = _make_trial_cfg(
            base_cfg,
            lr=spec["lr"],
            weight_decay=spec["weight_decay"],
            runs_dir=trials_runs_dir,
            checkpoints_dir=trials_ckpts_dir,
            test_eval_file=test_log,
        )
        rec = run_one(
            name=f"mlp_probe__{trial_id}",
            kind="mlp_probe",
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
            train_features=train_features,
            val_features=val_features,
            skip_test=True,
            hidden_dim=int(spec["hidden_dim"]),
        )
        mlp_records.append((spec, rec))

    best_mlp_spec, _ = max(mlp_records, key=lambda item: item[1]["metrics"]["val_macro_f1"])
    mlp_trial_rows = []
    for spec, rec in mlp_records:
        m = rec["metrics"]
        row = {
            "model": "mlp_probe",
            "trial_id": spec["trial_id"],
            "learning_rate": spec["lr"],
            "weight_decay": spec["weight_decay"],
            "hidden_dim": spec["hidden_dim"],
            "best_step": m["best_step"],
            "val_accuracy": round(m["val_accuracy"], 6),
            "val_macro_f1": round(m["val_macro_f1"], 6),
            "parameters": m["parameters"],
            "training_time_s": round(m["training_time_s"], 3),
            "peak_gpu_mem_mb": m["peak_gpu_mem_mb"],
            "selected": spec["trial_id"] == best_mlp_spec["trial_id"],
        }
        mlp_trial_rows.append(row)
        trial_rows.append(row)

    out_root = Path(output_dir)
    _write_csv(
        out_root / "tables" / "probe_hyperparameter_trials.csv",
        trial_rows,
        [
            "model", "trial_id", "learning_rate", "weight_decay", "hidden_dim",
            "best_step", "val_accuracy", "val_macro_f1", "parameters",
            "training_time_s", "peak_gpu_mem_mb", "selected",
        ],
    )

    print(f"Chosen linear_probe trial: {best_linear_spec}")
    print(f"Chosen mlp_probe trial: {best_mlp_spec}")

    # 3. Final 100%-label runs with one-time TEST evaluation
    best_linear_cfg = _make_trial_cfg(
        base_cfg,
        lr=best_linear_spec["lr"],
        weight_decay=best_linear_spec["weight_decay"],
        runs_dir=runs_root,
        checkpoints_dir=ckpts_root,
        test_eval_file=test_log,
    )
    linear_final = run_one(
        name="linear_probe",
        kind="linear_probe",
        seed=seed_main,
        train_fraction=100.0,
        cfg=best_linear_cfg,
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
        train_features=train_features,
        val_features=val_features,
        skip_test=False,
    )

    best_mlp_cfg = _make_trial_cfg(
        base_cfg,
        lr=best_mlp_spec["lr"],
        weight_decay=best_mlp_spec["weight_decay"],
        runs_dir=runs_root,
        checkpoints_dir=ckpts_root,
        test_eval_file=test_log,
    )
    mlp_final = run_one(
        name="mlp_probe",
        kind="mlp_probe",
        seed=seed_main,
        train_fraction=100.0,
        cfg=best_mlp_cfg,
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
        train_features=train_features,
        val_features=val_features,
        skip_test=False,
        hidden_dim=int(best_mlp_spec["hidden_dim"]),
    )

    # 4. Label-efficiency 10%-label runs for linear_probe across 3 seeds (unchanged settings)
    label10_runs: list[dict] = []
    for seed in base_cfg["label_efficiency"]["repeat_seeds"]:
        rec = run_one(
            name=f"linear_probe_label10_seed{seed}",
            kind="linear_probe",
            seed=int(seed),
            train_fraction=10.0,
            cfg=best_linear_cfg,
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
            train_features=train_features,
            val_features=val_features,
            skip_test=False,
        )
        label10_runs.append(rec)

    # 5. Summary table & checkpoint SHA-256 index
    l10_val_acc = np.array([r["metrics"]["val_accuracy"] for r in label10_runs], dtype=float)
    l10_val_f1 = np.array([r["metrics"]["val_macro_f1"] for r in label10_runs], dtype=float)
    l10_test_acc = np.array([r["metrics"]["test_accuracy"] for r in label10_runs], dtype=float)
    l10_test_f1 = np.array([r["metrics"]["test_macro_f1"] for r in label10_runs], dtype=float)

    summary_rows = [
        {
            "run_group": "linear_probe_100pct",
            "model": "linear_probe",
            "label_fraction": 1.0,
            "chosen_setting": best_linear_spec["trial_id"],
            "val_accuracy": round(linear_final["metrics"]["val_accuracy"], 6),
            "val_accuracy_std": "",
            "val_macro_f1": round(linear_final["metrics"]["val_macro_f1"], 6),
            "val_macro_f1_std": "",
            "test_accuracy": round(linear_final["metrics"]["test_accuracy"], 6),
            "test_accuracy_std": "",
            "test_macro_f1": round(linear_final["metrics"]["test_macro_f1"], 6),
            "test_macro_f1_std": "",
            "parameters": linear_final["metrics"]["parameters"],
            "training_time_s": round(linear_final["metrics"]["training_time_s"], 3),
            "inference_ms_per_image": round(linear_final["metrics"]["inference_ms_per_image"], 6),
            "peak_gpu_mem_mb": linear_final["metrics"]["peak_gpu_mem_mb"],
        },
        {
            "run_group": "mlp_probe_100pct",
            "model": "mlp_probe",
            "label_fraction": 1.0,
            "chosen_setting": best_mlp_spec["trial_id"],
            "val_accuracy": round(mlp_final["metrics"]["val_accuracy"], 6),
            "val_accuracy_std": "",
            "val_macro_f1": round(mlp_final["metrics"]["val_macro_f1"], 6),
            "val_macro_f1_std": "",
            "test_accuracy": round(mlp_final["metrics"]["test_accuracy"], 6),
            "test_accuracy_std": "",
            "test_macro_f1": round(mlp_final["metrics"]["test_macro_f1"], 6),
            "test_macro_f1_std": "",
            "parameters": mlp_final["metrics"]["parameters"],
            "training_time_s": round(mlp_final["metrics"]["training_time_s"], 3),
            "inference_ms_per_image": round(mlp_final["metrics"]["inference_ms_per_image"], 6),
            "peak_gpu_mem_mb": mlp_final["metrics"]["peak_gpu_mem_mb"],
        },
        {
            "run_group": "linear_probe_10pct_3seeds",
            "model": "linear_probe",
            "label_fraction": 0.10,
            "chosen_setting": best_linear_spec["trial_id"],
            "val_accuracy": round(float(l10_val_acc.mean()), 6),
            "val_accuracy_std": round(float(l10_val_acc.std(ddof=1)), 6),
            "val_macro_f1": round(float(l10_val_f1.mean()), 6),
            "val_macro_f1_std": round(float(l10_val_f1.std(ddof=1)), 6),
            "test_accuracy": round(float(l10_test_acc.mean()), 6),
            "test_accuracy_std": round(float(l10_test_acc.std(ddof=1)), 6),
            "test_macro_f1": round(float(l10_test_f1.mean()), 6),
            "test_macro_f1_std": round(float(l10_test_f1.std(ddof=1)), 6),
            "parameters": linear_final["metrics"]["parameters"],
            "training_time_s": round(float(np.mean([r["metrics"]["training_time_s"] for r in label10_runs])), 3),
            "inference_ms_per_image": round(float(np.mean([r["metrics"]["inference_ms_per_image"] for r in label10_runs])), 6),
            "peak_gpu_mem_mb": max(r["metrics"]["peak_gpu_mem_mb"] for r in label10_runs),
        },
    ]
    _write_csv(
        out_root / "tables" / "probe_results_summary.csv",
        summary_rows,
        list(summary_rows[0].keys()),
    )

    ckpt_rows = []
    final_runs = [linear_final, mlp_final, *label10_runs]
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
        out_root / "tables" / "probe_checkpoints_sha256.csv",
        ckpt_rows,
        ["checkpoint_id", "model", "filename", "sha256", "split_evaluation", "notes"],
    )

    _plot_probe_study(
        linear_trial_rows,
        mlp_trial_rows,
        linear_final,
        mlp_final,
        label10_runs,
        out_root / "figures" / "probe_study_curves.png",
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
        "best_linear": best_linear_spec,
        "best_mlp": best_mlp_spec,
        "linear_final": linear_final["metrics"],
        "mlp_final": mlp_final["metrics"],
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
    summary = run_probe_study(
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
    print("Probe study complete:", summary)


if __name__ == "__main__":
    main()
