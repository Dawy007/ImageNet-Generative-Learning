"""Download the ten class-specific Hub datasets and build the project NPZ.

Run from the project root after confirming that each repository's `validation`
split is the official ILSVRC-2012 validation data for that class::

    python -m src.data.build_hf_subset \
        --confirm-validation-is-official-test \
        --out /content/drive/MyDrive/imagenet-representation-learning/data/imagenet10_64_rgb.npz

Hugging Face downloads are cached by `datasets`; only the combined 64x64 arrays
and small split indexes are written by this script. Each repository's validation
rows are used as project TEST only after the explicit confirmation flag above.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import yaml
from datasets import load_dataset
from PIL import Image as PILImage
from tqdm.auto import tqdm

from src.data.build_subset import sha256_of_arrays
from src.data.preprocess import resize_short_side_center_crop
from src.data.splits import check_splits, make_label_subset, make_train_val_split


def normalized_name(value: str) -> str:
    """Normalize class names so punctuation and capitalization do not matter."""
    return re.sub(r"[^a-z0-9]+", "", value.casefold())


def source_label(split, expected_name: str) -> tuple[int | str, str]:
    """Check that every row in a class-specific split has its expected ImageNet label."""
    if "label" not in split.features:
        raise ValueError("expected a 'label' column in the Hugging Face split")

    values = split["label"]
    unique = set(values)
    if len(unique) != 1:
        raise ValueError(f"expected one class label for {expected_name}; found {len(unique)} labels")
    value = next(iter(unique))
    feature = split.features["label"]
    if hasattr(feature, "int2str"):
        label_name = feature.int2str(int(value))
    else:
        label_name = str(value)

    expected = normalized_name(expected_name)
    actual = normalized_name(label_name)
    if expected not in actual and actual not in expected:
        raise ValueError(
            f"repository label mismatch: expected {expected_name!r}, got {label_name!r}"
        )
    return value, label_name


def process_images(split, count: int, repo_id: str, split_name: str,
                   local_label: int, report: dict) -> np.ndarray:
    """Decode, convert, and resize the first `count` rows in stable repository order."""
    images = []
    for row_index in tqdm(range(count), desc=f"{repo_id} [{split_name}]", leave=False):
        try:
            row = split[row_index]
            image = row["image"]
            if not isinstance(image, PILImage.Image):
                raise TypeError(f"expected a decoded PIL image, received {type(image).__name__}")
            original_mode = image.mode
            rgb = image.convert("RGB")
            resized = resize_short_side_center_crop(rgb, size=64)
            array = np.asarray(resized, dtype=np.uint8)
            if array.shape != (64, 64, 3):
                raise ValueError(f"unexpected image shape: {array.shape}")
            if original_mode != "RGB":
                report["converted"].append({
                    "local_label": local_label,
                    "repo_id": repo_id, "split": split_name,
                    "row_index": row_index, "from_mode": original_mode,
                })
            images.append(array)
        except Exception as exc:
            report["rejected"].append({
                "local_label": local_label,
                "repo_id": repo_id, "split": split_name,
                "row_index": row_index, "reason": repr(exc),
            })

    if len(images) != count:
        raise ValueError(
            f"{repo_id} {split_name}: expected {count} readable images, got {len(images)}"
        )
    return np.stack(images)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/dataset.yaml")
    parser.add_argument("--out", help="Output NPZ path; defaults to data/processed/<configured filename>")
    parser.add_argument("--splits-dir", help="Index directory; defaults to the configured directory")
    parser.add_argument("--report", help="Dataset report path; defaults to the configured path")
    parser.add_argument("--manifest", help="Class-count CSV path; defaults to the configured path")
    parser.add_argument(
        "--confirm-validation-is-official-test", action="store_true",
        help="Confirm you checked that every Hub validation split is the official ILSVRC-2012 TEST data.",
    )
    args = parser.parse_args()

    if not args.confirm_validation_is_official_test:
        parser.error(
            "review the dataset cards and official ImageNet split provenance, then pass "
            "--confirm-validation-is-official-test to use the Hub validation rows as TEST"
        )

    project_cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    hf_cfg = project_cfg["huggingface"]
    classes = hf_cfg["classes"]
    if len(classes) != project_cfg["class_count"]:
        raise ValueError(f"configured {len(classes)} Hub classes, expected {project_cfg['class_count']}")

    assignment_classes = project_cfg["classes"]
    if any(item["name"] != "PENDING" for item in assignment_classes):
        if any(item["name"] == "PENDING" for item in assignment_classes):
            raise ValueError("fill all assignment-card class names before building the combined dataset")
        expected_order = [normalized_name(item["name"]) for item in assignment_classes]
        source_order = [normalized_name(item["name"]) for item in classes]
        if expected_order != source_order:
            raise ValueError("Hugging Face class order does not match configs/dataset.yaml class order")

    train_parts, train_labels = [], []
    test_parts, test_labels = [], []
    class_reports = []
    test_rows = []
    report = {"converted": [], "rejected": [], "classes": []}
    train_split_name = hf_cfg["train_split"]
    test_split_name = hf_cfg["validation_split"]
    train_limit = int(hf_cfg["train_limit_per_class"])
    test_count = int(hf_cfg["test_examples_per_class"])

    for local_label, class_cfg in enumerate(classes):
        repo_id = class_cfg["repo_id"]
        class_name = class_cfg["name"]
        print(f"Loading {class_name} from {repo_id} ({hf_cfg['revision']})")
        dataset = load_dataset(repo_id, revision=hf_cfg["revision"])
        if train_split_name not in dataset or test_split_name not in dataset:
            raise ValueError(
                f"{repo_id} must provide {train_split_name!r} and {test_split_name!r}; "
                f"found {list(dataset.keys())}"
            )

        train_data = dataset[train_split_name]
        test_data = dataset[test_split_name]
        if len(train_data) == 0:
            raise ValueError(f"{repo_id} has an empty {train_split_name!r} split")
        if len(test_data) != test_count:
            raise ValueError(
                f"{repo_id} has {len(test_data)} {test_split_name} rows; expected exactly {test_count}"
            )

        train_label_id, train_label_name = source_label(train_data, class_name)
        test_label_id, test_label_name = source_label(test_data, class_name)
        if train_label_id != test_label_id:
            raise ValueError(f"{repo_id} train and validation labels do not match")

        train_count = min(len(train_data), train_limit)
        x_train_class = process_images(
            train_data, train_count, repo_id, train_split_name, local_label, report
        )
        x_test_class = process_images(
            test_data, test_count, repo_id, test_split_name, local_label, report
        )
        train_parts.append(x_train_class)
        train_labels.append(np.full(train_count, local_label, dtype=np.int64))
        test_parts.append(x_test_class)
        test_labels.append(np.full(test_count, local_label, dtype=np.int64))
        class_reports.append({
            "local_label": local_label,
            "name": class_name,
            "repo_id": repo_id,
            "revision": hf_cfg["revision"],
            "source_label_id": int(train_label_id) if isinstance(train_label_id, (int, np.integer)) else str(train_label_id),
            "source_label_name": train_label_name,
            "source_test_label_id": int(test_label_id) if isinstance(test_label_id, (int, np.integer)) else str(test_label_id),
            "source_test_label_name": test_label_name,
            "source_train_rows": len(train_data),
            "used_train_rows": train_count,
            "used_test_rows": test_count,
        })
        test_rows.extend({
            "local_label": local_label,
            "class_name": class_name,
            "repo_id": repo_id,
            "split": test_split_name,
            "row_index": row_index,
        } for row_index in range(test_count))

    x_trainval = np.concatenate(train_parts, axis=0)
    y_trainval = np.concatenate(train_labels)
    x_test = np.concatenate(test_parts, axis=0)
    y_test = np.concatenate(test_labels)

    split_cfg = project_cfg["splits"]
    seed = int(split_cfg["seed"])
    train_idx, val_idx = make_train_val_split(
        y_trainval, float(split_cfg["validation_fraction"]), seed
    )
    label10_idx = make_label_subset(y_trainval, train_idx, 0.10, seed)
    check_splits(
        y_trainval, train_idx, val_idx, y_test, len(classes), test_per_class=test_count
    )

    artifact_name = Path(project_cfg["artifacts"]["processed_array"])
    out_path = Path(args.out) if args.out else (
        artifact_name if artifact_name.is_absolute() else Path("data/processed") / artifact_name
    )
    index_dir = Path(args.splits_dir) if args.splits_dir else Path(split_cfg["index_directory"])
    report_path = Path(args.report) if args.report else Path(project_cfg["artifacts"]["dataset_report"])
    manifest_path = Path(args.manifest) if args.manifest else Path(project_cfg["artifacts"]["manifest"])

    per_class = []
    for local_label, class_cfg in enumerate(classes):
        per_class.append({
            "local_label": local_label,
            "name": class_cfg["name"],
            "repo_id": class_cfg["repo_id"],
            "train_pool": int((y_trainval == local_label).sum()),
            "train": int((y_trainval[train_idx] == local_label).sum()),
            "val": int((y_trainval[val_idx] == local_label).sum()),
            "test": int((y_test == local_label).sum()),
        })

    report.update({
        "test_source": "Hugging Face validation splits; caller confirmed official ILSVRC-2012 provenance",
        "official_validation_confirmed_by_caller": True,
        "revision": hf_cfg["revision"],
        "seed": seed,
        "validation_fraction": float(split_cfg["validation_fraction"]),
        "classes": class_reports,
        "per_class": per_class,
        "class_sources": class_reports,
        "n_converted": len(report["converted"]),
        "n_rejected": len(report["rejected"]),
        "sha256": sha256_of_arrays(
            x_trainval=x_trainval, y_trainval=y_trainval, x_test=x_test, y_test=y_test
        ),
    })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        x_trainval=x_trainval, y_trainval=y_trainval,
        x_test=x_test, y_test=y_test,
        train_idx=train_idx, val_idx=val_idx, label10_idx=label10_idx,
    )
    index_dir.mkdir(parents=True, exist_ok=True)
    np.save(index_dir / "train_idx.npy", train_idx)
    np.save(index_dir / "val_idx.npy", val_idx)
    np.save(index_dir / "label10_idx.npy", label10_idx)
    np.save(index_dir / "test_idx.npy", np.arange(len(y_test), dtype=np.int64))
    with (index_dir / "hf_validation_rows.csv").open("w", newline="", encoding="utf-8") as stream:
        columns = ("local_label", "class_name", "repo_id", "split", "row_index")
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(test_rows)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as stream:
        columns = ("local_label", "name", "repo_id", "train_pool", "train", "val", "test")
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(per_class)

    print(
        f"Saved {out_path}; train={len(train_idx)}, val={len(val_idx)}, test={len(y_test)}; "
        f"sha256={report['sha256']}"
    )


if __name__ == "__main__":
    main()
