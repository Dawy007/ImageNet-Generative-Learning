"""Supervised baseline and pretrained ResNet-18 (Milestone 1, classifiers 4 and 5).

Same protocol as run_finetune_study.py: VAL-only hyperparameter trials at 100 % of the
labels (registered in the trial ledger, at most 8 per model), one final 100 % run that is
evaluated once on TEST, then, for the supervised baseline only, three 10 %-label seeds
with the chosen setting. Neither model needs the autoencoder weights: the baseline only
copies the autoencoder's latent size so that it uses exactly the same encoder architecture.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from src.data.dataset import load_npz, to_tensor
from src.models.autoencoder import Autoencoder
from src.models.classification import EncoderClassifier
from src.training.run_finetune_study import _make_cfg, _sha256, _write_csv
from src.training.train_classifiers import AE_RUN_DIR, run_one, select_ae_run
from src.utils.ledger import register_trial, trials_used

SUPERVISED_TRIALS = [
    {"trial_id": "lr1e-4_wd1e-4", "lr": 1e-4, "weight_decay": 1e-4},
    {"trial_id": "lr3e-4_wd1e-4", "lr": 3e-4, "weight_decay": 1e-4},
    {"trial_id": "lr1e-3_wd1e-4", "lr": 1e-3, "weight_decay": 1e-4},
    {"trial_id": "lr3e-3_wd1e-4", "lr": 3e-3, "weight_decay": 1e-4},
    {"trial_id": "lr1e-3_wd0", "lr": 1e-3, "weight_decay": 0.0},
    {"trial_id": "lr1e-3_wd1e-3", "lr": 1e-3, "weight_decay": 1e-3},
]
PRETRAINED_TRIALS = [
    {"trial_id": "lr1e-4_wd1e-4", "lr": 1e-4, "weight_decay": 1e-4},
    {"trial_id": "lr3e-4_wd1e-4", "lr": 3e-4, "weight_decay": 1e-4},
    {"trial_id": "lr1e-3_wd1e-4", "lr": 1e-3, "weight_decay": 1e-4},
]


def _summary_row(group, kind, fraction, setting, runs):
    def col(key):
        return np.array([r["metrics"][key] for r in runs], dtype=float)

    def mean(key):
        return round(float(col(key).mean()), 6)

    def std(key):
        return round(float(col(key).std(ddof=1)), 6) if len(runs) > 1 else ""

    return {
        "run_group": group, "model": kind, "label_fraction": fraction, "chosen_setting": setting,
        "val_accuracy": mean("val_accuracy"), "val_accuracy_std": std("val_accuracy"),
        "val_macro_f1": mean("val_macro_f1"), "val_macro_f1_std": std("val_macro_f1"),
        "test_accuracy": mean("test_accuracy"), "test_accuracy_std": std("test_accuracy"),
        "test_macro_f1": mean("test_macro_f1"), "test_macro_f1_std": std("test_macro_f1"),
        "parameters": runs[0]["metrics"]["parameters"],
        "training_time_s": round(float(col("training_time_s").mean()), 3),
        "inference_ms_per_image": round(float(col("inference_ms_per_image").mean()), 6),
        "peak_gpu_mem_mb": max(r["metrics"]["peak_gpu_mem_mb"] for r in runs),
    }


def _study(kind, short, trials, with_label10, *, base_cfg, args, data, device, latent_dim, tensors):
    runs_root = Path(args.runs_dir)
    ckpts_root = Path(args.checkpoints_dir)
    trial_ckpts = ckpts_root / f"trials_{kind}"
    test_log = Path(args.test_eval_file)
    out_root = Path(args.output_dir)
    seed_main = int(base_cfg["seed"])
    placeholder = Autoencoder(latent_dim).to(device)  # never used by these two kinds
    dummy = torch.empty((0, latent_dim), device=device)
    common = dict(kind=kind, data=data, device=device, latent_dim=latent_dim,
                  vae_state=None, vae_model=placeholder,
                  train_features=dummy, val_features=dummy, encoder_lr=None, **tensors)

    # 1. VAL-only trials at 100 % of the labels
    records = []
    for spec in trials:
        register_trial(kind, spec["trial_id"], spec, path=args.trials_ledger)
        cfg = _make_cfg(base_cfg, head_lr=spec["lr"], weight_decay=spec["weight_decay"],
                        runs_dir=runs_root / "trials", checkpoints_dir=trial_ckpts,
                        test_eval_file=test_log)
        name = f"{kind}__{spec['trial_id']}"
        rec = run_one(name=name, seed=seed_main, train_fraction=100.0, cfg=cfg,
                      skip_test=True, **common)
        records.append((spec, rec))
        for suffix in ("_best.pt", "_last.pt"):
            tmp = trial_ckpts / f"{name}{suffix}"
            if tmp.exists():
                tmp.unlink()

    best, _ = max(records, key=lambda item: item[1]["metrics"]["val_macro_f1"])
    rows = []
    for spec, rec in records:
        m = rec["metrics"]
        rows.append({
            "model": kind, "trial_id": spec["trial_id"], "lr": spec["lr"],
            "weight_decay": spec["weight_decay"], "best_step": m["best_step"],
            "val_accuracy": round(m["val_accuracy"], 6),
            "val_macro_f1": round(m["val_macro_f1"], 6),
            "parameters": m["parameters"],
            "training_time_s": round(m["training_time_s"], 3),
            "peak_gpu_mem_mb": m["peak_gpu_mem_mb"],
            "selected": spec["trial_id"] == best["trial_id"],
        })
    _write_csv(out_root / "tables" / f"{short}_hyperparameter_trials.csv", rows, list(rows[0].keys()))
    print(f"Chosen {kind} trial: {best}")

    # 2. Final 100 % run, TEST evaluated once
    best_cfg = _make_cfg(base_cfg, head_lr=best["lr"], weight_decay=best["weight_decay"],
                         runs_dir=runs_root, checkpoints_dir=ckpts_root, test_eval_file=test_log)
    final = run_one(name=kind, seed=seed_main, train_fraction=100.0, cfg=best_cfg,
                    skip_test=False, **common)
    final_runs = [final]
    summary = [_summary_row(f"{kind}_100pct", kind, 1.0, best["trial_id"], [final])]

    # 3. 10 %-label seeds (supervised baseline only), same chosen setting
    if with_label10:
        label10 = []
        for seed in base_cfg["label_efficiency"]["repeat_seeds"]:
            label10.append(run_one(name=f"{kind}_label10_seed{seed}", seed=int(seed),
                                   train_fraction=10.0, cfg=best_cfg, skip_test=False, **common))
        final_runs += label10
        summary.append(_summary_row(f"{kind}_10pct_3seeds", kind, 0.10, best["trial_id"], label10))

    _write_csv(out_root / "tables" / f"{short}_results_summary.csv", summary, list(summary[0].keys()))
    ckpt_rows = []
    for run in final_runs:
        ckpt = ckpts_root / f"{run['run_id']}_best.pt"
        ckpt_rows.append({
            "checkpoint_id": run["run_id"], "model": run["config"]["kind"],
            "filename": ckpt.name, "sha256": _sha256(ckpt),
            "split_evaluation": "VAL; TEST once",
            "notes": f"{run['config']['train_fraction']:g}% labels, seed {run['config']['seed']}",
        })
    _write_csv(out_root / "tables" / f"{short}_checkpoints_sha256.csv", ckpt_rows,
               ["checkpoint_id", "model", "filename", "sha256", "split_evaluation", "notes"])


def _dry_run(base_cfg, args):
    ae_run = select_ae_run(args.ae_runs_dir)
    latent_dim = int(ae_run["config"]["model"]["latent_dim"])
    print(f"Autoencoder run: {ae_run['run_id']}, latent size: {latent_dim}")
    model = EncoderClassifier(latent_dim, int(base_cfg["num_classes"]))
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    out = model(torch.rand(2, 3, 64, 64))
    print(f"Supervised baseline: {n_params:,} parameters, output shape {tuple(out.shape)}")
    for kind in ("supervised_encoder", "pretrained_resnet18"):
        print(f"{kind}: trials already registered = {trials_used(kind, args.trials_ledger)} (max 8)")
    test_log = Path(args.test_eval_file)
    print("TEST log:", test_log, "| exists:", test_log.exists())
    print("Checkpoint dir:", args.checkpoints_dir)
    print("Runs dir:", args.runs_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/classification.yaml")
    parser.add_argument("--data", default="/content/data/imagenet10_64_rgb.npz")
    parser.add_argument("--only", choices=("supervised", "pretrained", "both"), default="both")
    parser.add_argument("--ae-runs-dir", default=AE_RUN_DIR)
    parser.add_argument("--runs-dir", default="results/runs")
    parser.add_argument("--checkpoints-dir", default=None)
    parser.add_argument("--test-eval-file", default=None)
    parser.add_argument("--trials-ledger", default="results/trials.json")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--dry-run", action="store_true", help="check the setup only, train nothing")
    args = parser.parse_args()

    base_cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    args.checkpoints_dir = args.checkpoints_dir or base_cfg["output"]["checkpoint_dir"]
    args.test_eval_file = args.test_eval_file or base_cfg["output"]["test_eval_file"]
    if args.dry_run:
        _dry_run(base_cfg, args)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise SystemExit("No GPU: switch the Colab runtime to a T4 GPU first.")
    data = load_npz(args.data)
    latent_dim = int(select_ae_run(args.ae_runs_dir)["config"]["model"]["latent_dim"])
    tensors = {}
    for split in ("train", "val", "test"):
        tensors[f"{split}_images"] = to_tensor(data.split(split)[0], device)
        tensors[f"{split}_labels"] = torch.as_tensor(data.split(split)[1], dtype=torch.long, device=device)

    studies = []
    if args.only in ("supervised", "both"):
        studies.append(("supervised_encoder", "supervised", SUPERVISED_TRIALS, True))
    if args.only in ("pretrained", "both"):
        studies.append(("pretrained_resnet18", "pretrained", PRETRAINED_TRIALS, False))
    for kind, short, trials, with_label10 in studies:
        _study(kind, short, trials, with_label10, base_cfg=base_cfg, args=args, data=data,
               device=device, latent_dim=latent_dim, tensors=tensors)


if __name__ == "__main__":
    main()
