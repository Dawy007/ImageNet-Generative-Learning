"""Run the Milestone 1 probes and image-classifier comparisons.

Run after the four plain-autoencoder settings have completed. The selected
autoencoder is chosen by minimum validation MSE per pixel; TEST metrics are only
evaluated once per saved model and are protected by the project TEST gate.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import accuracy_score, f1_score

from src.data.dataset import load_npz, to_tensor
from src.models.classification import (
    EncoderClassifier,
    LatentProbe,
    PretrainedResNet18,
    augment_images,
    standardize_features,
)
from src.models.autoencoder import Autoencoder
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.predictions import require_filled_predictions
from src.utils.run_record import RunRecord, load_all_runs
from src.utils.test_gate import evaluate_test_once


AE_RUN_DIR = "results/ae/runs"
AE_CHECKPOINT_DIR = "results/ae/checkpoints"


def select_ae_run(run_dir: str = AE_RUN_DIR) -> dict:
    """The autoencoder chosen in Milestone 1: lowest VAL reconstruction error."""
    runs = [
        run for run in load_all_runs(run_dir)
        if run.get("kind") == "autoencoder"
        and run.get("status") == "finished"
        and "val_mse_per_pixel" in run.get("metrics", {})
    ]
    if not runs:
        raise FileNotFoundError(f"No finished autoencoder run records with VAL metrics in {run_dir}")
    return min(runs, key=lambda run: run["metrics"]["val_mse_per_pixel"])


def load_ae(ae_run: dict, checkpoint_dir: str, device: torch.device) -> Autoencoder:
    latent_dim = int(ae_run["config"]["model"]["latent_dim"])
    model = Autoencoder(latent_dim).to(device)
    path = Path(checkpoint_dir) / f"{ae_run['run_id']}_last.pt"
    if not path.exists():
        raise FileNotFoundError(f"Selected autoencoder checkpoint not found: {path}")
    state = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()
    return model


@torch.no_grad()
def encode_means(model: Autoencoder, images: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
    """Encode pictures once with the frozen encoder (the latent vector itself)."""
    features = [model.encode(images[start:start + batch_size])
                for start in range(0, len(images), batch_size)]
    return torch.cat(features)


def classification_metrics(logits: torch.Tensor, labels: torch.Tensor, classes: int) -> dict:
    predicted = logits.argmax(dim=1).cpu().numpy()
    truth = labels.cpu().numpy()
    return {
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_f1": float(f1_score(truth, predicted, labels=np.arange(classes),
                                   average="macro", zero_division=0)),
        "predictions": predicted,
    }


@torch.no_grad()
def evaluate(model, images, labels, classes: int, *, features=None, batch_size: int = 256):
    was_training = model.training
    model.eval()
    all_logits = []
    elapsed_start = time.perf_counter()
    inputs = features if features is not None else images
    labels = labels.to(inputs.device)
    for start in range(0, len(inputs), batch_size):
        all_logits.append(model(inputs[start:start + batch_size]))
    if inputs.is_cuda:
        torch.cuda.synchronize(inputs.device)
    elapsed = time.perf_counter() - elapsed_start
    logits = torch.cat(all_logits)
    metrics = classification_metrics(logits, labels, classes)
    metrics["cross_entropy"] = float(F.cross_entropy(logits, labels).item())
    metrics["inference_time_s"] = elapsed
    metrics["inference_ms_per_image"] = elapsed * 1000 / len(inputs)
    if was_training:
        model.train()
    return metrics


def _make_model(
    kind: str,
    latent_dim: int,
    classes: int,
    vae_state: dict | None,
    hidden_dim: int = 128,
):
    if kind == "linear_probe":
        return LatentProbe(latent_dim, classes)
    if kind == "mlp_probe":
        return LatentProbe(latent_dim, classes, hidden_dim=hidden_dim)
    if kind == "fine_tuned_encoder":
        return EncoderClassifier(latent_dim, classes, encoder_state=vae_state)
    if kind == "supervised_encoder":
        return EncoderClassifier(latent_dim, classes)
    if kind == "pretrained_resnet18":
        return PretrainedResNet18(classes)
    raise ValueError(f"unknown classifier kind: {kind}")


def _parameter_count(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(path)


def run_one(
    *,
    name: str,
    kind: str,
    seed: int,
    train_fraction: float,
    cfg: dict,
    data,
    device: torch.device,
    latent_dim: int,
    vae_state: dict,
    vae_model: Autoencoder,
    train_images: torch.Tensor,
    train_labels: torch.Tensor,
    val_images: torch.Tensor,
    val_labels: torch.Tensor,
    test_images: torch.Tensor,
    test_labels: torch.Tensor,
    train_features: torch.Tensor,
    val_features: torch.Tensor,
    skip_test: bool = False,
    hidden_dim: int = 128,
    encoder_lr: float | None = None,
) -> dict:
    train_cfg = cfg["training"]
    out_cfg = cfg["output"]
    classes = int(cfg["num_classes"])
    is_probe = kind in {"linear_probe", "mlp_probe"}
    if train_fraction < 100.0:
        train_idx = np.searchsorted(np.asarray(data.train_idx), np.asarray(data.label10_idx))
    else:
        train_idx = np.arange(len(data.train_idx))
    feature_mean, feature_std = None, None
    if is_probe:
        raw_train = train_features[torch.as_tensor(train_idx, device=device)]
        feature_mean = raw_train.mean(dim=0, keepdim=True)
        feature_std = raw_train.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
        x_train, x_val = standardize_features(raw_train, val_features)
    else:
        x_train = train_images[torch.as_tensor(train_idx, device=device)]
        x_val = val_images
    y_train = train_labels[torch.as_tensor(train_idx, device=device)]
    x_val_target = val_labels
    checkpoint_dir = Path(out_cfg["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = checkpoint_dir / f"{name}_last.pt"
    best_checkpoint = checkpoint_dir / f"{name}_best.pt"
    record_path = Path(out_cfg["run_record_dir"]) / f"{name}.json"
    if record_path.exists() and json.loads(record_path.read_text(encoding="utf-8")).get("status") == "finished":
        return json.loads(record_path.read_text(encoding="utf-8"))
    run_config = {
        "kind": kind, "seed": seed, "train_fraction": train_fraction,
        "latent_dim": latent_dim, "training": train_cfg,
    }
    if kind == "mlp_probe":
        run_config["hidden_dim"] = hidden_dim
    if encoder_lr is not None and kind == "fine_tuned_encoder":
        run_config["encoder_learning_rate"] = float(encoder_lr)
    record = RunRecord(out_cfg["run_record_dir"], name, config=run_config, seed=seed, kind="classifier")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = _make_model(kind, latent_dim, classes, vae_state, hidden_dim=hidden_dim).to(device)
    head_lr = float(train_cfg["learning_rate"])
    if encoder_lr is not None and kind == "fine_tuned_encoder":
        param_groups = [
            {"params": model.encoder.parameters(), "lr": float(encoder_lr)},
            {"params": model.head.parameters(), "lr": head_lr},
        ]
        optimizer = torch.optim.AdamW(
            param_groups,
            weight_decay=float(train_cfg["weight_decay"]),
        )
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=head_lr,
            weight_decay=float(train_cfg["weight_decay"]),
        )
    start_step, history, best_f1, best_accuracy, bad_checks = 0, [], -1.0, -1.0, 0
    best_step = 0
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
            xb = x_train[selected]
            yb = y_train[selected]
            if not is_probe:
                xb = augment_images(xb)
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
                val_metrics = evaluate(
                    model, x_val, x_val_target, classes,
                    features=x_val if is_probe else None,
                )
                improved = val_metrics["macro_f1"] > best_f1
                history.append({
                    "step": next_step,
                    "train_loss": running_loss / max(1, running_loss_count),
                    "val_loss": val_metrics["cross_entropy"],
                    "val_accuracy": val_metrics["accuracy"],
                    "val_macro_f1": val_metrics["macro_f1"],
                })
                print(
                    f"[{name}] step={next_step}/{steps} "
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
                    save_checkpoint(best_checkpoint, model, optimizer, next_step, extra={
                        "kind": kind, "seed": seed, "history": history,
                        "best_f1": best_f1, "best_accuracy": best_accuracy,
                        "best_step": best_step,
                        "running_loss": running_loss,
                        "running_loss_count": running_loss_count,
                    }, epoch=next_step // steps_per_epoch)
                else:
                    bad_checks += 1

            if next_step % int(train_cfg["checkpoint_every_steps"]) == 0 or next_step == steps:
                save_checkpoint(checkpoint, model, optimizer, next_step, extra={
                    "kind": kind, "seed": seed, "history": history,
                    "best_f1": best_f1, "best_accuracy": best_accuracy,
                    "best_step": best_step, "bad_checks": bad_checks,
                    "running_loss": running_loss,
                    "running_loss_count": running_loss_count,
                }, epoch=next_step // steps_per_epoch)
                record.add_time(time.perf_counter() - t0)
                t0 = time.perf_counter()
                if device.type == "cuda":
                    record.set_peak_mem(torch.cuda.max_memory_allocated(device) / 2**20)
            if bad_checks >= patience:
                break
    except KeyboardInterrupt:
        save_checkpoint(checkpoint, model, optimizer, step + 1, extra={
            "kind": kind, "seed": seed, "history": history,
            "best_f1": best_f1, "best_accuracy": best_accuracy,
            "best_step": best_step, "bad_checks": bad_checks,
            "running_loss": running_loss,
            "running_loss_count": running_loss_count,
        }, epoch=(step + 1) // steps_per_epoch)
        record.finish("interrupted")
        raise
    except Exception as error:
        record.data["error"] = repr(error)
        record.finish("failed")
        raise

    save_checkpoint(checkpoint, model, optimizer, completed_step, extra={
        "kind": kind, "seed": seed, "history": history,
        "best_f1": best_f1, "best_accuracy": best_accuracy,
        "best_step": best_step, "bad_checks": bad_checks,
        "running_loss": running_loss,
        "running_loss_count": running_loss_count,
    }, epoch=completed_step // steps_per_epoch)
    if device.type == "cuda":
        record.set_peak_mem(torch.cuda.max_memory_allocated(device) / 2**20)
    record.add_time(time.perf_counter() - t0)
    t0 = time.perf_counter()
    training_time_s = record.data["train_time_s"]
    if not best_checkpoint.exists():
        raise RuntimeError(f"No best checkpoint was written for {name}")
    best_state = torch.load(best_checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(best_state["model"])
    val_result = evaluate(model, x_val, x_val_target, classes,
                          features=x_val if is_probe else None)
    if skip_test:
        record.update_metrics({
            "val_accuracy": val_result["accuracy"],
            "val_macro_f1": val_result["macro_f1"],
            "best_step": best_step,
            "parameters": _parameter_count(model),
            "training_steps": completed_step,
            "training_time_s": training_time_s,
            "peak_gpu_mem_mb": record.data["peak_gpu_mem_mb"],
            "input_size": getattr(model, "input_size", 64),
        })
        record.data["history"] = history
        record.finish("finished")
        record.data["train_time_s"] = training_time_s
        _atomic_json(Path(out_cfg["run_record_dir"]) / f"{name}.json", record.data)
        return record.data

    test_id = f"{name}-seed-{seed}"
    test_encoder_seconds = 0.0
    if is_probe:
        encode_start = time.perf_counter()
        test_feature_values = (encode_means(vae_model, test_images) - feature_mean) / feature_std
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        test_encoder_seconds = time.perf_counter() - encode_start
    else:
        test_feature_values = None
    test_log_path = Path(out_cfg["test_eval_file"])
    existing_test_log = json.loads(test_log_path.read_text(encoding="utf-8")) if test_log_path.exists() else {}
    if test_id in existing_test_log:
        test_result = existing_test_log[test_id]["metrics"]
        pred_path = Path(out_cfg["run_record_dir"]) / f"{name}_predictions.npz"
        if not pred_path.exists():
            raise FileNotFoundError(
                f"TEST was already used for {test_id}, but its saved predictions are missing: "
                f"{pred_path}. Do not rerun TEST; restore the prediction artifact."
            )
        with np.load(pred_path) as saved_predictions:
            saved_truth = saved_predictions["y_true"]
            test_predictions = saved_predictions["y_pred"].copy()
        if not np.array_equal(saved_truth, test_labels.cpu().numpy()):
            raise ValueError(
                f"Saved TEST labels do not match the current dataset for {test_id}; "
                "refusing to reuse stale predictions."
            )
    else:
        test_outputs = {}

        def evaluate_test():
            measured = evaluate(
                model, test_images, test_labels, classes, features=test_feature_values,
            )
            test_outputs["predictions"] = measured.pop("predictions")
            test_outputs["encoder_time_s"] = test_encoder_seconds
            np.savez_compressed(
                Path(out_cfg["run_record_dir"]) / f"{name}_predictions.npz",
                y_true=test_labels.cpu().numpy(),
                y_pred=np.asarray(test_outputs["predictions"], dtype=np.int64),
            )
            return measured

        test_result = evaluate_test_once(
            test_id, best_checkpoint, evaluate_test,
            log_path=out_cfg["test_eval_file"],
        )
        test_predictions = test_outputs["predictions"]
    if is_probe:
        inference_seconds = test_result["inference_time_s"] + test_encoder_seconds
    else:
        inference_seconds = test_result["inference_time_s"]
    record.update_metrics({
        "val_accuracy": val_result["accuracy"],
        "val_macro_f1": val_result["macro_f1"],
        "test_accuracy": test_result["accuracy"],
        "test_macro_f1": test_result["macro_f1"],
        "best_step": best_step,
        "parameters": _parameter_count(model),
        "training_steps": completed_step,
        "training_time_s": training_time_s,
        "inference_time_s": inference_seconds,
        "inference_ms_per_image": inference_seconds * 1000 / len(test_labels),
        "peak_gpu_mem_mb": record.data["peak_gpu_mem_mb"],
        "input_size": getattr(model, "input_size", 64),
    })
    record.data["history"] = history
    record.finish("finished")
    record.data["train_time_s"] = training_time_s
    _atomic_json(Path(out_cfg["run_record_dir"]) / f"{name}.json", record.data)
    if test_predictions is not None:
        np.savez_compressed(
            Path(out_cfg["run_record_dir"]) / f"{name}_predictions.npz",
            y_true=test_labels.cpu().numpy(),
            y_pred=np.asarray(test_predictions, dtype=np.int64),
        )
    return record.data


def run_experiments(
    config_path: str,
    data_path: str,
    phase: str,
    *,
    models: list[str] | None = None,
    runs_dir: str | None = None,
    checkpoints_dir: str | None = None,
    ae_runs_dir: str = AE_RUN_DIR,
    ae_checkpoints_dir: str = AE_CHECKPOINT_DIR,
    test_eval_file: str | None = None,
    lr: float | None = None,
    encoder_lr: float | None = None,
    hidden_dim: int = 128,
    skip_test: bool = False,
    run_prefix: str = "",
) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if runs_dir is not None:
        cfg["output"]["run_record_dir"] = runs_dir
    if checkpoints_dir is not None:
        cfg["output"]["checkpoint_dir"] = checkpoints_dir
    if test_eval_file is not None:
        cfg["output"]["test_eval_file"] = test_eval_file
    if lr is not None:
        cfg["training"]["learning_rate"] = float(lr)

    device_name = cfg["training"].get("device", "auto")
    device = torch.device(
        "cuda" if device_name == "auto" and torch.cuda.is_available()
        else "cpu" if device_name == "auto" else device_name
    )
    data = load_npz(data_path)
    ae_run = select_ae_run(ae_runs_dir)
    print(f"Using autoencoder {ae_run['run_id']} (VAL MSE/pixel {ae_run['metrics']['val_mse_per_pixel']:.5f})")
    vae = load_ae(ae_run, ae_checkpoints_dir, device)  # variable name kept: frozen encoder source
    latent_dim = vae.latent_dim
    vae_state = {key: value.detach().clone() for key, value in vae.encoder.state_dict().items()}

    x_train = to_tensor(data.split("train")[0], device)
    y_train = torch.as_tensor(data.split("train")[1], dtype=torch.long, device=device)
    x_val = to_tensor(data.split("val")[0], device)
    y_val = torch.as_tensor(data.split("val")[1], dtype=torch.long, device=device)
    x_test = to_tensor(data.split("test")[0], device)
    y_test = torch.as_tensor(data.split("test")[1], dtype=torch.long, device=device)
    train_features = encode_means(vae, x_train)
    val_features = encode_means(vae, x_val)

    allowed = set(models) if models else None
    jobs = []
    if phase in {"all", "full"}:
        for kind in ("linear_probe", "mlp_probe", "fine_tuned_encoder",
                     "supervised_encoder", "pretrained_resnet18"):
            if allowed is None or kind in allowed:
                jobs.append((f"{run_prefix}{kind}", kind, 100.0, int(cfg["seed"])))
    if phase in {"all", "label10"}:
        for kind in ("linear_probe", "fine_tuned_encoder", "supervised_encoder"):
            if allowed is None or kind in allowed:
                for seed in cfg["label_efficiency"]["repeat_seeds"]:
                    jobs.append((f"{run_prefix}{kind}_label10_seed{seed}", kind, 10.0, int(seed)))

    for name, kind, fraction, seed in jobs:
        print(f"Starting {name} ({fraction:g}% labels, seed {seed})")
        run_one(
            name=name, kind=kind, seed=seed, train_fraction=fraction, cfg=cfg,
            data=data, device=device, latent_dim=latent_dim, vae_state=vae_state,
            vae_model=vae,
            train_images=x_train, train_labels=y_train, val_images=x_val,
            val_labels=y_val, test_images=x_test, test_labels=y_test,
            train_features=train_features, val_features=val_features,
            skip_test=skip_test, hidden_dim=hidden_dim, encoder_lr=encoder_lr,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/classification.yaml")
    parser.add_argument("--data", default="/content/data/imagenet10_64_rgb.npz")
    parser.add_argument("--phase", choices=("all", "full", "label10"), default="all")
    parser.add_argument("--models", nargs="+", default=None, help="Optional subset of model kinds to run")
    parser.add_argument("--runs-dir", default=None, help="Override classifier run-record directory")
    parser.add_argument("--checkpoints-dir", default=None, help="Override classifier checkpoint directory")
    parser.add_argument("--ae-runs-dir", default=AE_RUN_DIR, help="Directory with autoencoder run JSONs")
    parser.add_argument("--ae-checkpoints-dir", default=AE_CHECKPOINT_DIR, help="Directory with autoencoder checkpoints")
    parser.add_argument("--test-eval-file", default=None, help="Override one-time TEST gate log file")
    parser.add_argument("--lr", type=float, default=None, help="Override head/global learning rate")
    parser.add_argument("--encoder-lr", type=float, default=None, help="Optional gentle encoder lr for fine_tuned_encoder")
    parser.add_argument("--hidden-dim", type=int, default=128, help="Hidden layer width for mlp_probe")
    parser.add_argument("--skip-test", action="store_true", help="Evaluate VAL only (for hyperparameter trials)")
    parser.add_argument("--run-prefix", default="", help="Optional prefix for trial run names")
    args = parser.parse_args()
    required_sections = ["Autoencoder settings"]
    if args.phase in {"all", "label10"}:
        required_sections.append("Label efficiency")
    require_filled_predictions("results/predictions.md", tuple(required_sections))
    run_experiments(
        args.config,
        args.data,
        args.phase,
        models=args.models,
        runs_dir=args.runs_dir,
        checkpoints_dir=args.checkpoints_dir,
        ae_runs_dir=args.ae_runs_dir,
        ae_checkpoints_dir=args.ae_checkpoints_dir,
        test_eval_file=args.test_eval_file,
        lr=args.lr,
        encoder_lr=args.encoder_lr,
        hidden_dim=args.hidden_dim,
        skip_test=args.skip_test,
        run_prefix=args.run_prefix,
    )


if __name__ == "__main__":
    main()
