"""Do the generated training images of step 5 show the class they are labelled with?

    python -m src.analysis.check_step5_images

The images of the largest ratio are drawn again (same seed) and shown to the judge of step 3, the step 1
ResNet that was trained on all labels. This explains the result of step 5; nothing is chosen with it.
Writes results/tables/usefulness_image_agreement.csv.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from src.analysis.generate_images import load_classifier, load_vae
from src.data.dataset import load_npz
from src.evaluation.generation import predict
from src.training.run_usefulness_study import generate_labelled


def main() -> None:
    cfg = yaml.safe_load(Path("configs/usefulness.yaml").read_text())
    generation = yaml.safe_load(Path("configs/generation.yaml").read_text())
    classes = sorted(yaml.safe_load(Path(generation["data_config"]).read_text())["classes"], key=lambda c: c["assigned_label"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator, data = cfg["generator"], load_npz(cfg["data_file"])
    run = json.loads((Path(generator["run_record_dir"]) / f"{generator['run_id']}.json").read_text())
    x, y = data.split("label10")
    per_class = int(np.bincount(y).min())
    images, labels = generate_labelled(load_vae(run, generator["checkpoint_dir"], device), x, y, per_class, len(classes),
                                       generator["class_covariance"], int(cfg["seed"]), device)
    answer = np.asarray(predict(load_classifier(generation["classifier"], device), images, device))
    rows = [{"class": c["name"], "generated_images": per_class, "agreement": float((answer[labels == i] == i).mean())} for i, c in enumerate(classes)]
    rows.append({"class": "all classes", "generated_images": len(labels), "agreement": float((answer == labels).mean())})
    with Path("results/tables/usefulness_image_agreement.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(*rows, sep="\n")


if __name__ == "__main__":
    main()
