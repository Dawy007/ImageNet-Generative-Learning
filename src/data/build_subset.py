"""Build the 64x64 subset from raw ILSVRC-2012 files. Deterministic: same raw files
in -> same SHA-256 out.

Expected raw layout (adjust paths on the command line):
  <train_dir>/<wnid>/*.JPEG                 e.g. ILSVRC/Data/CLS-LOC/train
  <val_dir>/ILSVRC2012_val_00000001.JPEG    flat folder of the 50,000 validation images
  --val-gt   ILSVRC2012_validation_ground_truth.txt   (devkit, one ID per line)
  --meta     meta.mat                                 (devkit, ID -> WNID)
  OR --val-wnids  a text file with the WNID of validation image i on line i.

Example:
  python -m src.data.build_subset --config configs/dataset.yaml \
      --train-dir /kaggle/input/.../train --val-dir /kaggle/input/.../val \
      --val-gt .../ILSVRC2012_validation_ground_truth.txt --meta .../meta.mat \
      --out /content/drive/MyDrive/imagenet-representation-learning/data/imagenet10_64_rgb.npz
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

from src.data.preprocess import load_and_resize
from src.data.splits import check_splits, make_label_subset, make_train_val_split

MAX_PER_CLASS = 1300
IMG_EXTS = {".jpeg", ".jpg", ".png"}


def sha256_of_arrays(**arrays) -> str:
    h = hashlib.sha256()
    for name in sorted(arrays):
        a = np.ascontiguousarray(arrays[name])
        h.update(name.encode())
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)


def devkit_val_wnids(gt_txt: Path, meta_mat: Path) -> list[str]:
    """WNID of validation image i (1-based) via the official ground truth + meta.mat."""
    import scipy.io

    ids = [int(line.strip()) for line in open(gt_txt) if line.strip()]
    meta = scipy.io.loadmat(str(meta_mat), simplify_cells=True)
    id2wnid = {int(s["ILSVRC2012_ID"]): str(s["WNID"]) for s in meta["synsets"]}
    return [id2wnid[i] for i in ids]


def build(classes: list[str], train_dir: Path, val_dir: Path, val_wnids: list[str],
          size: int = 64, max_per_class: int = MAX_PER_CLASS):
    """Return arrays plus a report dict. `classes` order defines local labels 0..K-1."""
    cls_to_local = {w: i for i, w in enumerate(classes)}
    report = {"classes": classes, "converted": [], "rejected": [], "mode_counts": {}}
    modes = Counter()

    xs, ys = [], []
    for w in classes:
        files = list_images(train_dir / w)[:max_per_class]  # sorted -> deterministic
        for f in files:
            try:
                arr, info = load_and_resize(f, size)
            except Exception as e:  # corrupt / unreadable
                report["rejected"].append({"file": str(f), "reason": repr(e)})
                continue
            modes[info.original_mode] += 1
            if info.converted:
                report["converted"].append({"file": str(f), "from": info.original_mode})
            xs.append(arr)
            ys.append(cls_to_local[w])

    # TEST: the official validation images whose ground-truth WNID is one of ours
    val_files = list_images(val_dir)
    assert len(val_files) == len(val_wnids), (
        f"{len(val_files)} validation files but {len(val_wnids)} ground-truth labels")
    xt, yt = [], []
    selected_test_indices = []
    for source_idx, (f, w) in enumerate(zip(val_files, val_wnids)):
        if w not in cls_to_local:
            continue
        try:
            arr, info = load_and_resize(f, size)
        except Exception as e:
            report["rejected"].append({"file": str(f), "reason": repr(e)})
            continue
        modes[info.original_mode] += 1
        if info.converted:
            report["converted"].append({"file": str(f), "from": info.original_mode})
        xt.append(arr)
        yt.append(cls_to_local[w])
        selected_test_indices.append(source_idx)

    report["mode_counts"] = dict(modes)
    report["test_source_indices"] = selected_test_indices
    x_tv, y_tv = np.stack(xs), np.array(ys, dtype=np.int64)
    x_te, y_te = np.stack(xt), np.array(yt, dtype=np.int64)
    return x_tv, y_tv, x_te, y_te, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dataset.yaml")
    ap.add_argument("--train-dir")
    ap.add_argument("--val-dir")
    ap.add_argument("--val-gt")
    ap.add_argument("--meta")
    ap.add_argument("--val-wnids")
    ap.add_argument("--out")
    ap.add_argument("--splits-dir")
    ap.add_argument("--report")
    ap.add_argument("--manifest")
    ap.add_argument("--seed", type=int)
    args = ap.parse_args()

    config_path = Path(args.config)
    project_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    class_cfg = project_cfg["classes"]
    if any(c["wordnet_id"] == "PENDING" for c in class_cfg):
        raise ValueError("Fill configs/dataset.yaml with the ten assignment-card classes before building data")
    classes = [c["wordnet_id"] for c in class_cfg]
    raw_root = Path(project_cfg["source"]["raw_root"])
    train_dir = Path(args.train_dir) if args.train_dir else raw_root / "train"
    val_dir = Path(args.val_dir) if args.val_dir else raw_root / "val"
    if args.val_wnids:
        val_wnids = [l.strip() for l in open(args.val_wnids) if l.strip()]
    else:
        if not args.val_gt or not args.meta:
            ap.error("provide --val-wnids or both --val-gt and --meta")
        val_wnids = devkit_val_wnids(Path(args.val_gt), Path(args.meta))

    x_tv, y_tv, x_te, y_te, report = build(classes, train_dir, val_dir, val_wnids)
    split_cfg = project_cfg["splits"]
    seed = split_cfg["seed"] if args.seed is None else args.seed
    train_idx, val_idx = make_train_val_split(y_tv, split_cfg["validation_fraction"], seed)
    label10_idx = make_label_subset(y_tv, train_idx, 0.10, seed)
    check_splits(y_tv, train_idx, val_idx, y_te, len(classes))

    out_path = Path(args.out) if args.out else Path("data/processed") / project_cfg["artifacts"]["processed_array"]
    index_dir = Path(args.splits_dir) if args.splits_dir else Path(split_cfg["index_directory"])
    report_path = Path(args.report) if args.report else Path(project_cfg["artifacts"]["dataset_report"])
    manifest_path = Path(args.manifest) if args.manifest else Path(project_cfg["artifacts"]["manifest"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, x_trainval=x_tv, y_trainval=y_tv, x_test=x_te, y_test=y_te,
             train_idx=train_idx, val_idx=val_idx, label10_idx=label10_idx)
    sdir = index_dir
    sdir.mkdir(parents=True, exist_ok=True)
    np.save(sdir / "train_idx.npy", train_idx)
    np.save(sdir / "val_idx.npy", val_idx)
    np.save(sdir / "label10_idx.npy", label10_idx)
    np.save(sdir / "test_idx.npy", np.arange(len(y_te), dtype=np.int64))
    np.save(sdir / "test_source_idx.npy", np.asarray(report["test_source_indices"], dtype=np.int64))

    per_class = defaultdict(dict)
    for i, w in enumerate(classes):
        per_class[w] = {
            "train": int((y_tv[train_idx] == i).sum()),
            "val": int((y_tv[val_idx] == i).sum()),
            "test": int((y_te == i).sum()),
        }
    report["per_class"] = per_class
    report["sha256"] = sha256_of_arrays(x_trainval=x_tv, y_trainval=y_tv, x_test=x_te, y_test=y_te)
    report["n_converted"] = len(report["converted"])
    report["n_rejected"] = len(report["rejected"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as stream:
        columns = ("local_label", "name", "wordnet_id", "train", "val", "test")
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for local_label, class_item in enumerate(class_cfg):
            counts = per_class[class_item["wordnet_id"]]
            writer.writerow({
                "local_label": local_label,
                "name": class_item["name"],
                "wordnet_id": class_item["wordnet_id"],
                "train": counts["train"],
                "val": counts["val"],
                "test": counts["test"],
            })
    print(f"saved {out_path}  sha256={report['sha256'][:16]}...  "
          f"train={len(train_idx)} val={len(val_idx)} test={len(y_te)} "
          f"converted={report['n_converted']} rejected={report['n_rejected']}")


if __name__ == "__main__":
    main()
