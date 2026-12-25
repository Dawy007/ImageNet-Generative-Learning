"""Milestone 2, step 5: do generated images help a classifier that has few labels?

    python -m src.training.run_usefulness_study --config configs/usefulness.yaml

The best classifier of step 2 (its network and its optimiser setting) is trained at 10 % of the
labels on the real images alone (ratio 0) and with generated images added in equal numbers per
class (ratio 1: one generated image per real image). Every ratio has three seeds.

The label budget stays at 10 %: the class Gaussians are fitted on the codes of the labelled 10 %
only. The generator itself never used a label.

The generated images are drawn once, with a fixed seed, and are the same for every training seed;
a smaller ratio uses the first images of every class. The step budget, the augmentation and the
early stopping are those of step 2. VAL picks the checkpoint of every run; TEST is used once per run.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

from src.analysis.generate_images import decode, encode, load_vae
from src.data.dataset import load_npz, to_tensor
from src.models.latent_gaussian import fit_class_gaussians
from src.training.run_optimizer_study import MODEL_BUILDERS, train_single_optimizer_run
from src.training.train_classifiers import evaluate
from src.utils.predictions import require_filled_predictions
from src.utils.test_gate import evaluate_test_once, sha256_file


class CodeClassifier(nn.Module):
    """A VAE encoder with a linear layer on its mean code, trained end to end."""

    def __init__(self, vae, num_classes: int):
        super().__init__()
        self.encoder = vae.encoder
        self.head = nn.Linear(vae.latent_dim, num_classes)

    def forward(self, images):
        return self.head(self.encoder(images)[0])


def images_per_class(ratio: float, real_per_class: int) -> int:
    return int(round(ratio * real_per_class))


def generate_labelled(vae, images: np.ndarray, labels: np.ndarray, per_class: int, n_classes: int,
                      covariance: str, seed: int, device) -> tuple[np.ndarray, np.ndarray]:
    """New images of every class. Everything that needs a label sees only `images` and `labels`."""
    gaussians = fit_class_gaussians(encode(vae, images, device).numpy(), labels, n_classes, covariance)
    codes = torch.cat([g.sample(per_class, torch.Generator().manual_seed(seed * 1000 + 100 + c))
                       for c, g in enumerate(gaussians)])
    return decode(vae, codes, device), np.repeat(np.arange(n_classes), per_class)


def take_first(images: np.ndarray, labels: np.ndarray, per_class: int, n_classes: int):
    keep = np.concatenate([np.flatnonzero(labels == c)[:per_class] for c in range(n_classes)]).astype(int)
    return images[keep], labels[keep]


def verdict(before: list[float], after: list[float]) -> str:
    """Slide 38: a difference is real only if it is larger than the larger standard deviation."""
    gap = np.mean(after) - np.mean(before)
    if abs(gap) <= max(np.std(before, ddof=1), np.std(after, ddof=1)):
        return "no real difference"
    return "helps" if gap > 0 else "hurts"


def run(cfg: dict, data=None, device: str | None = None) -> list[dict]:
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    data = data or load_npz(cfg["data_file"])
    out, n_classes = cfg["output"], int(cfg["num_classes"])
    runs_dir, ckpt_dir = Path(out["run_record_dir"]), Path(out["checkpoint_dir"])
    generator = cfg["generator"]
    vae_run = json.loads((Path(generator["run_record_dir"]) / f"{generator['run_id']}.json").read_text())
    vae = load_vae(vae_run, generator["checkpoint_dir"], device)
    x_val, x_test = (to_tensor(data.split(s)[0], device) for s in ("val", "test"))
    y_val, y_test = (torch.as_tensor(data.split(s)[1], dtype=torch.long, device=device) for s in ("val", "test"))
    results = []
    for study in cfg["studies"]:
        split = {10: "label10", 100: "train"}[int(study["label_percent"])]
        x_real, y_real = data.split(split)
        per_class = int(np.bincount(y_real, minlength=n_classes).min())
        most = images_per_class(max(study["ratios"]), per_class)
        x_new, y_new = generate_labelled(vae, x_real, y_real, max(most, 1), n_classes,
                                         generator["class_covariance"], int(cfg["seed"]), device)
        model, optimiser = study["model"], cfg["models"][study["model"]]
        if model == "fine_tuned_vae_encoder":
            encoder_run = json.loads((Path(optimiser["run_record_dir"]) / f"{optimiser['run_id']}.json").read_text())

            def builder(classes, _run=encoder_run, _dir=optimiser["checkpoint_dir"]):
                return CodeClassifier(load_vae(_run, _dir, "cpu"), classes)
        else:
            builder = MODEL_BUILDERS[model]
        for ratio in study["ratios"]:
            x_add, y_add = take_first(x_new, y_new, images_per_class(ratio, per_class), n_classes)
            x = to_tensor(np.concatenate([x_real, x_add]), device)
            y = torch.as_tensor(np.concatenate([y_real, y_add]), dtype=torch.long, device=device)
            for seed in cfg["seeds"]:
                name = f"step5_{model}_label{study['label_percent']}_ratio{ratio:g}_seed{seed}".replace(".", "p")
                record = train_single_optimizer_run(
                    run_name=name, model_name=model, model_builder=builder, opt_name=optimiser["optimizer"],
                    lr=float(optimiser["learning_rate"]), opt_kwargs=optimiser["kwargs"], seed=int(seed), cfg=cfg,
                    device=device, x_train=x, y_train=y, x_val=x_val, y_val=y_val, runs_dir=runs_dir,
                    checkpoints_dir=ckpt_dir, kind="usefulness_study",
                    config_note={"train_fraction": float(study["label_percent"]), "synthetic_ratio": float(ratio),
                                 "real_images": len(x_real), "generated_images": len(x_add),
                                 "generator": generator["run_id"], "class_covariance": generator["class_covariance"]})
                if "test_accuracy" not in record["metrics"]:
                    path = ckpt_dir / f"{name}_best.pt"
                    network = builder(n_classes).to(device)
                    network.load_state_dict(torch.load(path, map_location=device, weights_only=False)["model"])

                    def on_test():
                        m = evaluate(network, x_test, y_test, n_classes)
                        return {"test_accuracy": m["accuracy"], "test_macro_f1": m["macro_f1"],
                                "inference_ms_per_image": m["inference_ms_per_image"]}

                    record["metrics"].update(evaluate_test_once(name, path, on_test, out["test_eval_file"]))
                    record["checkpoint_sha256"] = {path.name: sha256_file(path)}
                    (runs_dir / f"{name}.json").write_text(json.dumps(record, indent=2))
                results.append(record)
                m = record["metrics"]
                print(f"== {name}: VAL F1 {m['val_macro_f1']:.4f}  TEST F1 {m['test_macro_f1']:.4f}", flush=True)
    write_table(results, Path(out["tables_dir"]) / "table_2_4_generated_as_training_data.csv")
    return results


def write_table(records: list[dict], path: Path) -> list[dict]:
    """Table 2.4: mean and standard deviation over the seeds, from the run records."""
    groups: dict[tuple, list[dict]] = {}
    for r in records:
        c = r["config"]
        groups.setdefault((c["model"], c["train_fraction"], c["synthetic_ratio"]), []).append(r)
    rows = []
    for (model, percent, ratio), runs in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0] != "resnet", kv[0][2])):
        row = {"model": model, "label_percent": percent, "synthetic_ratio": ratio, "seeds": len(runs),
               "real_images": runs[0]["config"]["real_images"], "generated_images": runs[0]["config"]["generated_images"]}
        for metric in ("val_accuracy", "val_macro_f1", "test_accuracy", "test_macro_f1"):
            values = [r["metrics"][metric] for r in runs]
            row[f"{metric}_mean"], row[f"{metric}_std"] = float(np.mean(values)), float(np.std(values, ddof=1))
        base = groups.get((model, percent, 0.0))
        row["against_ratio_0"] = "" if ratio == 0 or not base else verdict(
            [r["metrics"]["val_macro_f1"] for r in base], [r["metrics"]["val_macro_f1"] for r in runs])
        row["training_time_s_mean"] = float(np.mean([r["metrics"]["training_time_s"] for r in runs]))
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/usefulness.yaml")
    args = parser.parse_args()
    require_filled_predictions("results/predictions.md", ("Generated images as training data",))
    run(yaml.safe_load(Path(args.config).read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
