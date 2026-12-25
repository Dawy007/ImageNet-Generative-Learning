"""Evaluate one checkpoint listed in results/checkpoints.csv, to reproduce a number of a table.

    python -m src.evaluation.evaluate_checkpoint --id vaegan_final --split val
    python -m src.evaluation.evaluate_checkpoint --id step5_resnet_label10_ratio1_seed473 --split test

The SHA-256 of the file is checked first. Classifiers give accuracy and macro-F1; generators give the
reconstruction error per pixel (from the mean codes). Nothing is written and nothing is chosen here,
so repeating a TEST number that is already in a table does not break the "TEST once" rule.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from src.analysis.generate_images import load_vae, mean_code_mse
from src.data.dataset import load_npz, to_tensor
from src.models.vae import VAE
from src.training.run_optimizer_study import MODEL_BUILDERS
from src.training.run_usefulness_study import CodeClassifier
from src.training.train_classifiers import evaluate
from src.utils.test_gate import sha256_file


def listed(checkpoint_id: str, path: str = "results/checkpoints.csv") -> dict:
    with open(path, newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["checkpoint_id"] == checkpoint_id:
                return row
    raise KeyError(f"{checkpoint_id} is not listed in {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--id", required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--data", default="data/processed/imagenet10_64_rgb.npz")
    args = parser.parse_args()
    row = listed(args.id)
    path = Path(row["local_path"])
    if sha256_file(path) != row["sha256"]:
        raise SystemExit(f"{path} is not the listed file (SHA-256 differs)")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images, labels = load_npz(args.data).split(args.split)
    x, y = to_tensor(images, device), torch.as_tensor(labels, dtype=torch.long, device=device)
    if row["model"] == "generator":
        run = json.loads(Path(row["run_record"]).read_text(encoding="utf-8"))
        print(f"{args.id} on {args.split.upper()}: MSE per pixel {mean_code_mse(load_vae(run, str(path.parent), device), x):.6f}")
        return
    model = CodeClassifier(VAE(256), 10) if row["model"] == "fine_tuned_vae_encoder" else MODEL_BUILDERS[row["model"]](10)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"])
    m = evaluate(model.to(device), x, y, 10)
    print(f"{args.id} on {args.split.upper()}: accuracy {m['accuracy']:.4f}, macro-F1 {m['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
