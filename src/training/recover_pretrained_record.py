"""Rebuild the lost run record of the pretrained ResNet-18 reference.

The Colab session ended before this run's record and predictions were committed.
Nothing is re-trained and nothing is written to the TEST log. The script
(1) checks that the checkpoint on Drive is the file whose SHA-256 the TEST gate logged,
(2) recomputes VAL and TEST predictions from it and requires the TEST numbers to equal
    the logged ones,
(3) rebuilds results/runs/pretrained_resnet18.json from the logged TEST numbers, the VAL
    recomputation and the history stored inside the checkpoint.
Training time and peak GPU memory were never saved: they are written as null.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch
import yaml

from src.data.dataset import load_npz, to_tensor
from src.models.classification import PretrainedResNet18
from src.training.train_classifiers import _parameter_count, evaluate
from src.utils.test_gate import sha256_file

MODEL_ID = "pretrained_resnet18-seed-473"
RUN_NAME = "pretrained_resnet18"


def _load(path, device):
    return torch.load(path, map_location=device, weights_only=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/classification.yaml")
    parser.add_argument("--data", default="/content/data/imagenet10_64_rgb.npz")
    parser.add_argument("--checkpoints-dir", required=True)
    parser.add_argument("--test-eval-file", required=True)
    parser.add_argument("--runs-dir", default="results/runs")
    parser.add_argument("--template", default="results/runs/supervised_encoder.json")
    parser.add_argument("--copy-predictions-to", default=None)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    logged = json.loads(Path(args.test_eval_file).read_text(encoding="utf-8"))[MODEL_ID]
    ckpt_dir = Path(args.checkpoints_dir)
    best_path = ckpt_dir / f"{RUN_NAME}_best.pt"
    last_path = ckpt_dir / f"{RUN_NAME}_last.pt"
    if not best_path.exists():
        raise SystemExit(f"Missing checkpoint: {best_path}")
    digest = sha256_file(best_path)
    print("logged     sha256:", logged["sha256"])
    print("checkpoint sha256:", digest)
    if digest != logged["sha256"]:
        raise SystemExit("HASH MISMATCH: not the checkpoint that was evaluated on TEST. Stop.")
    print("Hash matches the TEST log.")
    print("last checkpoint present:", last_path.exists())
    print("logged TEST metrics:", logged["metrics"])

    src_state = _load(last_path if last_path.exists() else best_path, "cpu")
    extra = src_state.get("extra", {})
    history = extra.get("history", [])
    print("checkpoint step:", src_state.get("step"), "| best_step:", extra.get("best_step"),
          "| history points:", len(history))
    if args.check_only:
        return

    out = Path(args.runs_dir) / f"{RUN_NAME}.json"
    if out.exists():
        raise SystemExit(f"{out} already exists: refusing to overwrite.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    base_cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    classes = int(base_cfg["num_classes"])
    data = load_npz(args.data)
    x_val = to_tensor(data.split("val")[0], device)
    y_val = torch.as_tensor(data.split("val")[1], dtype=torch.long, device=device)
    x_test = to_tensor(data.split("test")[0], device)
    y_test = torch.as_tensor(data.split("test")[1], dtype=torch.long, device=device)

    model = PretrainedResNet18(classes).to(device)
    model.load_state_dict(_load(best_path, device)["model"])
    model.eval()
    val = evaluate(model, x_val, y_val, classes)
    test = evaluate(model, x_test, y_test, classes)
    m = logged["metrics"]
    print(f"VAL  accuracy={val['accuracy']:.4f} macro_f1={val['macro_f1']:.4f}")
    print(f"TEST accuracy={test['accuracy']:.4f} (logged {m['accuracy']:.4f}) "
          f"macro_f1={test['macro_f1']:.6f} (logged {m['macro_f1']:.6f})")
    if abs(test["accuracy"] - m["accuracy"]) > 1e-9 or abs(test["macro_f1"] - m["macro_f1"]) > 1e-6:
        raise SystemExit("TEST numbers differ from the logged ones: nothing was written.")

    template = json.loads(Path(args.template).read_text(encoding="utf-8"))
    train_cfg = dict(base_cfg["training"])
    train_cfg["learning_rate"] = args.lr
    train_cfg["weight_decay"] = args.weight_decay
    seed = int(base_cfg["seed"])
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    record = {
        "run_id": RUN_NAME,
        "kind": "classifier",
        "member": template.get("member"),
        "commit": commit,
        "config": {"kind": RUN_NAME, "seed": seed, "train_fraction": 100.0,
                   "latent_dim": template["config"]["latent_dim"], "training": train_cfg},
        "seed": seed,
        "gpu": template.get("gpu"),
        "train_time_s": None,
        "peak_gpu_mem_mb": None,
        "status": "finished",
        "sessions": None,
        "metrics": {
            "val_accuracy": val["accuracy"],
            "val_macro_f1": val["macro_f1"],
            "test_accuracy": m["accuracy"],
            "test_macro_f1": m["macro_f1"],
            "best_step": int(extra.get("best_step", 0)),
            "parameters": _parameter_count(model),
            "training_steps": int(src_state.get("step", extra.get("best_step", 0))),
            "training_time_s": None,
            "inference_time_s": m["inference_time_s"],
            "inference_ms_per_image": m["inference_ms_per_image"],
            "peak_gpu_mem_mb": None,
            "input_size": getattr(model, "input_size", 224),
        },
        "history": history,
        "recovered_from_checkpoint": True,
        "recovery_note": (
            "Record rebuilt after a Colab disconnect. TEST numbers and the checkpoint hash come "
            "from the TEST gate log; VAL numbers were recomputed from the logged checkpoint; the "
            "history comes from the checkpoint. Training time, peak GPU memory and the "
            "hyperparameter-trial records were not saved. commit = HEAD at recovery time."
        ),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    npz = out.parent / f"{RUN_NAME}_predictions.npz"
    np.savez_compressed(npz, y_true=y_test.cpu().numpy(),
                        y_pred=np.asarray(test["predictions"], dtype=np.int64))
    out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    if args.copy_predictions_to:
        dest = Path(args.copy_predictions_to)
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(npz, dest / npz.name)
    print("Wrote", out, "and", npz)


if __name__ == "__main__":
    main()
