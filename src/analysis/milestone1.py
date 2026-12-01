"""Create Milestone 1 tables and figures from dataset and run artifacts.

Run after VAE and classifier training:
    python -m src.analysis.milestone1
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.manifold import TSNE

from src.data.dataset import load_npz, to_tensor
from src.models.vae import VAE
from src.training.train_classifiers import encode_means, select_vae_run
from src.utils.run_record import load_all_runs


def _read_yaml(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _write_csv(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if columns is None:
        columns = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _load_vae(run: dict, checkpoint_dir: str, device: torch.device) -> VAE:
    latent_dim = int(run["config"]["model"]["latent_dim"])
    model = VAE(latent_dim).to(device)
    path = Path(checkpoint_dir) / f"{run['run_id']}_last.pt"
    if not path.exists():
        raise FileNotFoundError(f"VAE checkpoint not found: {path}")
    state = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()
    return model


def _save_grid(images: np.ndarray, path: Path, titles: list[str] | None = None,
               nrows: int = 2, ncols: int = 5, figsize=(12, 5)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    for index, ax in enumerate(axes.flat):
        ax.axis("off")
        if index >= len(images):
            continue
        ax.imshow(np.clip(images[index], 0, 1))
        if titles and index < len(titles):
            ax.set_title(titles[index], fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _dataset_artifacts(data, classes: list[str], output: Path, manifest: Path,
                       report_path: Path) -> None:
    (output / "tables").mkdir(parents=True, exist_ok=True)
    if manifest.exists():
        shutil.copy2(manifest, output / "tables" / "table_1_1_dataset.csv")
    else:
        raise FileNotFoundError(
            f"Dataset manifest not found at {manifest}; build the subset first."
        )
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        issue_rows = [
            {"kind": "converted", **entry} for entry in report.get("converted", [])
        ] + [
            {"kind": "rejected", **entry} for entry in report.get("rejected", [])
        ]
        if issue_rows:
            columns = sorted({key for row in issue_rows for key in row})
            _write_csv(output / "tables" / "table_1_1_data_quality.csv",
                       issue_rows, columns)
        else:
            _write_csv(output / "tables" / "table_1_1_data_quality.csv", [
                {"kind": "summary", "converted_count": report.get("n_converted", 0),
                 "rejected_count": report.get("n_rejected", 0)}
            ])
        indices = {
            "train_idx": data.train_idx,
            "val_idx": data.val_idx,
            "label10_idx": data.label10_idx,
            "test_idx": np.arange(len(data.y_test), dtype=np.int64),
        }
        split_hash_rows = [{
            "artifact": "processed arrays",
            "sha256": report.get("sha256", ""),
            "count": len(data.y_trainval) + len(data.y_test),
        }]
        for name, array in indices.items():
            path = Path("data/indices") / f"{name}.npy"
            if path.exists():
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
            else:
                buffer = io.BytesIO()
                np.save(buffer, array)
                digest = hashlib.sha256(buffer.getvalue()).hexdigest()
            split_hash_rows.append({
                "artifact": name, "sha256": digest, "count": len(array),
            })
        source_index = Path("data/indices/test_source_idx.npy")
        if source_index.exists():
            split_hash_rows.append({
                "artifact": "test_source_idx",
                "sha256": hashlib.sha256(source_index.read_bytes()).hexdigest(),
                "count": len(np.load(source_index)),
            })
        _write_csv(output / "tables" / "table_1_1_dataset_hashes.csv", split_hash_rows)
    x_train, y_train = data.split("train")
    selected, titles = [], []
    for local_label, class_name in enumerate(classes):
        class_indices = np.flatnonzero(y_train == local_label)
        if not len(class_indices):
            raise ValueError(f"No TRAIN images found for class {class_name}")
        selected.append(x_train[class_indices[0]].astype(np.float32) / 255.0)
        titles.append(class_name)
    _save_grid(np.asarray(selected), output / "figures" / "dataset_examples.png",
               titles, nrows=2, ncols=5, figsize=(14, 6))


def _vae_table_and_curves(runs_dir: Path, output: Path) -> tuple[dict, list[dict]]:
    runs = [
        run for run in load_all_runs(runs_dir)
        if run.get("kind") == "vae" and run.get("status") == "finished"
        and "neg_elbo" in run.get("metrics", {})
    ]
    if len(runs) < 6:
        raise RuntimeError(f"Expected six finished VAE runs; found {len(runs)} in {runs_dir}")
    selected = min(runs, key=lambda run: run["metrics"]["neg_elbo"])
    rows = []
    for run in runs:
        cfg = run["config"]
        metrics = run.get("metrics", {})
        rows.append({
            "run_id": run["run_id"],
            "selected_by_val_neg_elbo": run["run_id"] == selected["run_id"],
            "latent_dim": cfg["model"]["latent_dim"],
            "beta": cfg["objective"]["beta"],
            "kl_warmup": cfg["objective"]["kl_warmup"],
            "val_mse_per_pixel": metrics["mse_per_pixel"],
            "val_kl": metrics["kl"],
            "val_neg_elbo_beta1": metrics["neg_elbo"],
            "active_units": metrics["active_units"],
            "training_time_s": run.get("train_time_s", 0.0),
            "peak_gpu_mem_mb": run.get("peak_gpu_mem_mb", 0.0),
            "selection_criterion": "minimum VAL negative ELBO (beta=1)",
        })
    _write_csv(output / "tables" / "table_1_2_vae.csv", rows)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for run in sorted(runs, key=lambda item: item["run_id"]):
        curve = output / "tables" / "curves" / f"{run['run_id']}.csv"
        if not curve.exists():
            continue
        with curve.open(newline="", encoding="utf-8") as stream:
            points = list(csv.DictReader(stream))
        if not points:
            continue
        steps = [int(point["step"]) for point in points]
        sigma2 = float(run["config"]["objective"]["sigma2"])
        for axis, train_key, val_key, title in (
            (axes[0], "train_recon", "val_recon", "Reconstruction term (lower is better)"),
            (axes[1], "train_kl", "val_kl", "KL divergence"),
        ):
            train_values = [float(point[train_key]) for point in points]
            if val_key == "val_recon":
                val_values = [
                    float(point.get(val_key) or
                          float(point["val_mse_per_pixel"]) * (3 * 64 * 64) / (2 * sigma2))
                    for point in points
                ]
            else:
                val_values = [float(point[val_key]) for point in points]
            axis.plot(steps, train_values, alpha=0.45, linewidth=1)
            axis.plot(steps, val_values, linewidth=1.5, label=run["run_id"])
            axis.set_title(title)
            axis.set_xlabel("Training step")
            axis.set_ylabel("Per-image value")
            axis.grid(alpha=0.25)
    axes[0].legend(fontsize=6, ncol=2)
    axes[1].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(output / "figures" / "vae_reconstruction_kl_curves.png",
                dpi=180, bbox_inches="tight")
    plt.close(fig)
    return selected, runs


def _classifier_tables_and_curves(runs_dir: Path, output: Path) -> tuple[list[dict], dict | None]:
    records = [
        run for run in load_all_runs(runs_dir)
        if run.get("kind") == "classifier" and run.get("status") == "finished"
    ]
    full = [
        run for run in records
        if float(run["config"].get("train_fraction", 100.0)) >= 100.0
    ]
    rows = []
    for run in full:
        metrics = run.get("metrics", {})
        rows.append({
            "run_id": run["run_id"],
            "model": run["config"]["kind"],
            "val_accuracy": metrics.get("val_accuracy"),
            "val_macro_f1": metrics.get("val_macro_f1"),
            "test_accuracy": metrics.get("test_accuracy"),
            "test_macro_f1": metrics.get("test_macro_f1"),
            "parameters": metrics.get("parameters"),
            "training_time_s": metrics.get("training_time_s", run.get("train_time_s")),
            "inference_ms_per_image": metrics.get("inference_ms_per_image"),
            "peak_gpu_mem_mb": metrics.get("peak_gpu_mem_mb"),
            "input_size": metrics.get("input_size"),
            "note": ("pretrained VAL is optimistic; use TEST for comparison"
                     if run["config"]["kind"] == "pretrained_resnet18" else ""),
        })
    required_full = {
        "linear_probe", "mlp_probe", "fine_tuned_encoder",
        "supervised_encoder", "pretrained_resnet18",
    }
    found_full = {run["config"]["kind"] for run in full}
    if not required_full.issubset(found_full):
        raise RuntimeError(f"Missing full-label classifier runs: {sorted(required_full - found_full)}")
    _write_csv(output / "tables" / "table_1_3_classifiers.csv", rows)

    seeds = [
        run for run in records
        if float(run["config"].get("train_fraction", 100.0)) < 100.0
    ]
    grouped: dict[str, list[dict]] = {}
    for run in seeds:
        grouped.setdefault(run["config"]["kind"], []).append(run)
    efficiency_rows = []
    for kind, group in sorted(grouped.items()):
        if len(group) != 3:
            raise RuntimeError(f"{kind} must have exactly three 10%-label seeds; found {len(group)}")
        full_run = next((r for r in full if r["config"]["kind"] == kind), None)
        row = {"model": kind, "label_fraction": 0.10, "n_seeds": len(group)}
        for metric in ("val_accuracy", "val_macro_f1", "test_accuracy", "test_macro_f1"):
            values = np.asarray([r["metrics"][metric] for r in group], dtype=float)
            row[f"label10_{metric}_mean"] = float(values.mean())
            row[f"label10_{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            row[f"full_{metric}"] = (
                full_run["metrics"].get(metric) if full_run is not None else None
            )
        efficiency_rows.append(row)
    required_label10 = {"linear_probe", "fine_tuned_encoder", "supervised_encoder"}
    if not required_label10.issubset(grouped):
        raise RuntimeError(f"Missing 10%-label runs: {sorted(required_label10 - set(grouped))}")
    _write_csv(output / "tables" / "table_1_4_label_efficiency.csv", efficiency_rows)

    image_kinds = ("fine_tuned_encoder", "supervised_encoder", "pretrained_resnet18")
    fig, axes = plt.subplots(len(image_kinds), 2, figsize=(13, 12), squeeze=False)
    for row_index, kind in enumerate(image_kinds):
        group = [run for run in full if run["config"]["kind"] == kind]
        for run in group:
            history = run.get("history", [])
            if not history:
                continue
            steps = [point["step"] for point in history]
            axes[row_index, 0].plot(steps, [point["train_loss"] for point in history],
                                    label=run["run_id"])
            axes[row_index, 0].plot(steps, [point["val_loss"] for point in history],
                                    linestyle="--")
            axes[row_index, 1].plot(steps, [point["val_accuracy"] for point in history],
                                    label=f"{run['run_id']} accuracy")
            axes[row_index, 1].plot(steps, [point["val_macro_f1"] for point in history],
                                    linestyle="--", label=f"{run['run_id']} macro-F1")
        axes[row_index, 0].set_title(f"{kind}: train / validation cross-entropy")
        axes[row_index, 1].set_title(f"{kind}: validation accuracy / macro-F1")
        for ax in axes[row_index]:
            ax.set_xlabel("Training step")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(output / "figures" / "classifier_training_curves.png",
                dpi=180, bbox_inches="tight")
    plt.close(fig)
    eligible = [
        run for run in full if run["config"]["kind"] != "pretrained_resnet18"
        and "val_macro_f1" in run.get("metrics", {})
    ]
    best = max(eligible, key=lambda run: run["metrics"]["val_macro_f1"]) if eligible else None
    return records, best


def _checkpoint_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint_index(
    vae_runs: list[dict], classifier_runs: list[dict],
    vae_checkpoint_dir: Path, classifier_checkpoint_dir: Path,
    output: Path,
) -> None:
    rows = []
    for run in vae_runs:
        checkpoint = vae_checkpoint_dir / f"{run['run_id']}_last.pt"
        cloud_uri = f"MyDrive/imagenet-representation-learning/checkpoints/{checkpoint.name}"
        rows.append({
            "checkpoint_id": run["run_id"],
            "model": "vae",
            "run_id": run["run_id"],
            "cloud_uri": cloud_uri,
            "sha256": _checkpoint_sha256(checkpoint),
            "split_evaluation": "VAL",
            "notes": "Full-data VAE; beta=1 VAL negative ELBO is selection metric.",
        })
    for run in classifier_runs:
        checkpoint = classifier_checkpoint_dir / f"{run['run_id']}_best.pt"
        cloud_uri = f"MyDrive/imagenet-representation-learning/checkpoints/{checkpoint.name}"
        note = (
            "ImageNet-pretrained reference; compare on TEST only."
            if run["config"]["kind"] == "pretrained_resnet18"
            else f"{run['config']['train_fraction']:g}% label run, seed {run['config']['seed']}."
        )
        rows.append({
            "checkpoint_id": run["run_id"],
            "model": run["config"]["kind"],
            "run_id": run["run_id"],
            "cloud_uri": cloud_uri,
            "sha256": _checkpoint_sha256(checkpoint),
            "split_evaluation": "VAL; TEST once",
            "notes": note,
        })
    _write_csv(output / "checkpoints.csv", rows)


def _vae_analysis(
    data,
    classes: list[str],
    selected_run: dict,
    checkpoint_dir: str,
    output: Path,
    device: torch.device,
) -> None:
    model = _load_vae(selected_run, checkpoint_dir, device)
    x_val_np, y_val_np = data.split("val")
    x_val = to_tensor(x_val_np, device)
    labels = y_val_np.astype(int)
    with torch.no_grad():
        mus = encode_means(model, x_val).cpu().numpy()
        reconstructions = []
        representatives = []
        for class_id, class_name in enumerate(classes):
            idx = int(np.flatnonzero(labels == class_id)[0])
            representatives.append(idx)
            image = x_val[idx:idx + 1]
            mu, logvar = model.encode(image)
            # Use posterior mean for deterministic reconstruction examples.
            reconstructions.append(model.decode(mu)[0].permute(1, 2, 0).cpu().numpy())
    originals = x_val_np[representatives].astype(np.float32) / 255.0
    paired = np.stack([image for pair in zip(originals, reconstructions) for image in pair])
    paired_titles = [label for name in classes for label in (f"{name}: VAL", f"{name}: recon")]
    _save_grid(paired, output / "figures" / "vae_val_reconstructions.png",
               paired_titles, nrows=4, ncols=5, figsize=(14, 10))

    try:
        import umap
        projection = umap.UMAP(n_components=2, random_state=473).fit_transform(mus)
        projection_name = "UMAP"
    except ImportError:
        perplexity = min(30.0, max(2.0, (len(mus) - 1) / 3))
        projection = TSNE(
            n_components=2, random_state=473, init="pca", learning_rate="auto",
            perplexity=perplexity,
        ).fit_transform(mus)
        projection_name = "t-SNE"
    fig, ax = plt.subplots(figsize=(9, 7))
    scatter = ax.scatter(projection[:, 0], projection[:, 1], c=labels, cmap="tab10",
                         s=8, alpha=0.7)
    handles, _ = scatter.legend_elements()
    legend = ax.legend(handles, classes, title="Class", loc="best", fontsize=7)
    ax.add_artist(legend)
    ax.set_title(f"VAL posterior means projected with {projection_name}")
    fig.tight_layout()
    fig.savefig(output / "figures" / "vae_val_latent_projection.png",
                dpi=180, bbox_inches="tight")
    plt.close(fig)

    variances = mus.var(axis=0)
    active = np.flatnonzero(variances > 0.01)
    if len(active) == 0:
        active = np.argsort(variances)[-min(4, len(variances)):]
    active = active[np.argsort(variances[active])[::-1]][:4]
    center = torch.as_tensor(mus.mean(axis=0), dtype=torch.float32, device=device)
    std = np.sqrt(np.maximum(variances, 1e-8))
    traversal_images = []
    traversal_titles = []
    with torch.no_grad():
        for dim in active:
            for value in np.linspace(-2, 2, 9):
                latent = center.clone()
                latent[dim] += float(value * std[dim])
                traversal_images.append(
                    model.decode(latent[None])[0].permute(1, 2, 0).cpu().numpy()
                )
                traversal_titles.append(f"z{dim}: {value:+.1f}σ")
    _save_grid(
        np.asarray(traversal_images), output / "figures" / "vae_latent_traversals.png",
        traversal_titles, nrows=len(active), ncols=9, figsize=(18, 2.8 * len(active)),
    )

    class_mu = {}
    for class_id in range(len(classes)):
        class_mu[class_id] = mus[np.flatnonzero(labels == class_id)[0]]
    pairs = [(class_id, (class_id + 1) % len(classes)) for class_id in range(len(classes))]
    interpolation_images, interpolation_titles = [], []
    with torch.no_grad():
        for left, right in pairs:
            for alpha in np.linspace(0, 1, 8):
                latent = (1 - alpha) * class_mu[left] + alpha * class_mu[right]
                latent = torch.as_tensor(latent, dtype=torch.float32, device=device)[None]
                interpolation_images.append(
                    model.decode(latent)[0].permute(1, 2, 0).cpu().numpy()
                )
                interpolation_titles.append(
                    f"{classes[left]}→{classes[right]} {alpha:.2f}"
                )
    _save_grid(
        np.asarray(interpolation_images), output / "figures" / "vae_class_interpolations.png",
        interpolation_titles, nrows=len(pairs), ncols=8, figsize=(16, 2.0 * len(pairs)),
    )
    _write_csv(output / "tables" / "table_1_2_active_units.csv", [
        {"latent_dimension": int(index), "variance_of_val_mu": float(variances[index]),
         "active": bool(variances[index] > 0.01)}
        for index in range(len(variances))
    ])


def _confusion_matrix(best: dict | None, classes: list[str], output: Path,
                      runs_dir: Path) -> None:
    if best is None:
        return
    prediction_path = runs_dir / f"{best['run_id']}_predictions.npz"
    if not prediction_path.exists():
        raise FileNotFoundError(
            f"Best classifier TEST prediction artifact missing: {prediction_path}"
        )
    values = np.load(prediction_path)
    matrix = confusion_matrix(values["y_true"], values["y_pred"],
                              labels=np.arange(len(classes)))
    np.savetxt(output / "tables" / "table_1_3_test_confusion_matrix.csv", matrix,
               delimiter=",", fmt="%d")
    confusion_rows = []
    for true_id in range(len(classes)):
        for predicted_id in range(len(classes)):
            if true_id != predicted_id and matrix[true_id, predicted_id] > 0:
                confusion_rows.append({
                    "true_class": classes[true_id],
                    "predicted_class": classes[predicted_id],
                    "count": int(matrix[true_id, predicted_id]),
                })
    confusion_rows.sort(key=lambda row: row["count"], reverse=True)
    _write_csv(output / "tables" / "table_1_3_most_confused_pairs.csv",
               confusion_rows[:10], ["true_class", "predicted_class", "count"])
    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay(matrix, display_labels=classes).plot(
        ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False, values_format="d",
    )
    ax.set_title(f"TEST confusion matrix: {best['run_id']}")
    fig.tight_layout()
    fig.savefig(output / "figures" / "best_classifier_test_confusion_matrix.png",
                dpi=180, bbox_inches="tight")
    plt.close(fig)


def build_artifacts(
    data_path: str,
    dataset_config: str,
    vae_config: str,
    classifier_config: str,
    output_dir: str,
) -> None:
    dataset_cfg = _read_yaml(dataset_config)
    vae_cfg = _read_yaml(vae_config)
    classifier_cfg = _read_yaml(classifier_config)
    if classifier_cfg.get("vae_selection_metric") != "val_neg_elbo_min":
        raise ValueError("Milestone 1 VAE selection must use val_neg_elbo_min.")
    output = Path(output_dir)
    figures = output / "figures"
    (output / "tables").mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    data = load_npz(data_path)
    classes = [item["name"] for item in dataset_cfg["classes"]]
    run_dir = Path(classifier_cfg["output"]["run_record_dir"])
    _dataset_artifacts(
        data, classes, output,
        Path(dataset_cfg["artifacts"]["manifest"]),
        Path(dataset_cfg["artifacts"]["dataset_report"]),
    )
    selected, _ = _vae_table_and_curves(Path(vae_cfg["output"]["run_record_dir"]), output)
    records, best_classifier = _classifier_tables_and_curves(run_dir, output)
    vae_runs = [
        run for run in load_all_runs(Path(vae_cfg["output"]["run_record_dir"]))
        if run.get("kind") == "vae" and run.get("status") == "finished"
    ]
    _checkpoint_index(
        vae_runs, records,
        Path(vae_cfg["output"]["checkpoint_dir"]),
        Path(classifier_cfg["output"]["checkpoint_dir"]),
        output,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _vae_analysis(
        data, classes, selected, vae_cfg["output"]["checkpoint_dir"], output, device,
    )
    _confusion_matrix(best_classifier, classes, output, run_dir)
    selection = {
        "selected_vae": selected["run_id"],
        "vae_selection_criterion": "minimum VAL negative ELBO (beta=1)",
        "best_non_pretrained_classifier": best_classifier["run_id"] if best_classifier else None,
        "classifier_selection_criterion": "maximum VAL macro-F1; pretrained reference excluded",
        "completed_classifier_runs": len(records),
    }
    (output / "milestone1_selection.json").write_text(
        json.dumps(selection, indent=2), encoding="utf-8"
    )
    print(f"Milestone 1 tables and figures saved under {output}")
    print(json.dumps(selection, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="/content/data/imagenet10_64_rgb.npz")
    parser.add_argument("--dataset-config", default="configs/dataset.yaml")
    parser.add_argument("--vae-config", default="configs/vae.yaml")
    parser.add_argument("--classifier-config", default="configs/classification.yaml")
    parser.add_argument("--output", default="results")
    args = parser.parse_args()
    build_artifacts(
        args.data, args.dataset_config, args.vae_config,
        args.classifier_config, args.output,
    )


if __name__ == "__main__":
    main()
