"""Milestone 2, step 4: compare the VAE with the VAE-GAN on the same images and the same codes.

    python -m src.analysis.compare_generators --runs grid_gaussian_z256_b1 <vaegan run> [<more runs>]

Table 2.3 comes from src/analysis/generate_images.py, which is run once for every generator. This
script adds what needs both generators side by side:

  * rebuilds of the same VAL images (required figure 5) and samples of every class (figure 4);
  * interpolations between the same pairs of VAL images;
  * FID and KID with 10,000 images, as the project brief asks (the slides ask for 5,000);
  * a linear probe on the frozen encoder of every generator (did the representation change?).

TEST is used once per probe, through the TEST gate.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml

from src.analysis.generate_images import decode, encode, load_classifier, load_vae
from src.data.dataset import load_npz, to_tensor
from src.evaluation.generation import agreement, predict
from src.models.classification import LatentProbe, standardize_features
from src.models.latent_gaussian import fit_class_gaussians, fit_gaussian
from src.training.train_classifiers import classification_metrics
from src.training.train_vaegan import TrainFid
from src.utils.run_record import RunRecord
from src.utils.test_gate import evaluate_test_once
from src.visualization.generation import INK, _save, _tile

# The linear-probe setting chosen in Milestone 1 (results/runs/linear_probe.json).
PROBE = {"learning_rate": 1e-3, "weight_decay": 1e-4, "batch_size": 128, "max_steps": 5000,
         "validation_every_steps": 250, "early_stopping_patience": 10}


def find_run(run_id: str) -> tuple[dict, str]:
    """The run record and the folder of its weights."""
    for runs, weights in (("results/runs", "checkpoints/vaegan"),
                          ("results/local_vae/runs", "results/local_vae/checkpoints")):
        path = Path(runs) / f"{run_id}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8")), weights
    raise FileNotFoundError(f"no run record for {run_id}")


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train_probe(x: torch.Tensor, y: torch.Tensor, x_val: torch.Tensor, y_val: torch.Tensor, classes: int, seed: int):
    """Linear probe with the Milestone 1 rules; returns the network of the best VAL macro-F1."""
    torch.manual_seed(seed)
    probe = LatentProbe(x.shape[1], classes).to(x.device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=PROBE["learning_rate"], weight_decay=PROBE["weight_decay"])
    best, best_state, bad, size = {"macro_f1": -1.0}, None, 0, PROBE["batch_size"]
    per_epoch = (len(x) + size - 1) // size
    for step in range(PROBE["max_steps"]):
        epoch, number = divmod(step, per_epoch)
        order = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed * 100003 + epoch))
        pick = order[number * size:(number + 1) * size].to(x.device)
        loss = F.cross_entropy(probe(x[pick]), y[pick])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if (step + 1) % PROBE["validation_every_steps"] == 0:
            with torch.no_grad():
                m = classification_metrics(probe(x_val), y_val, classes)
            if m["macro_f1"] > best["macro_f1"]:
                best, bad = {**m, "step": step + 1}, 0
                best_state = {k: v.clone() for k, v in probe.state_dict().items()}
            else:
                bad += 1
                if bad >= PROBE["early_stopping_patience"]:
                    break
    probe.load_state_dict(best_state)
    return probe, best


def probe_encoder(run_id: str, vae, data, classes: int, seed: int, device) -> dict:
    codes = {s: encode(vae, data.split(s)[0], device).to(device) for s in ("train", "val", "test")}
    labels = {s: torch.as_tensor(data.split(s)[1], dtype=torch.long, device=device) for s in codes}
    x, x_val, x_test = standardize_features(codes["train"], codes["val"], codes["test"])
    record = RunRecord("results/runs", f"linear_probe_{run_id}", config={"encoder": run_id, **PROBE}, seed=seed, kind="representation_probe")
    if record.data["metrics"].get("test_macro_f1") is not None:  # finished before: TEST is not used again
        record.data["status"] = "finished"
        record.save()
        return record.data["metrics"]
    probe, best = train_probe(x, labels["train"], x_val, labels["val"], classes, seed)
    path = Path("checkpoints/vaegan") / f"linear_probe_{run_id}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": probe.state_dict()}, path)

    def on_test():
        with torch.no_grad():
            m = classification_metrics(probe(x_test), labels["test"], classes)
        return {"test_accuracy": m["accuracy"], "test_macro_f1": m["macro_f1"]}

    test = evaluate_test_once(f"linear_probe_{run_id}", path, on_test, "results/test_evals.json")
    record.update_metrics({"val_accuracy": best["accuracy"], "val_macro_f1": best["macro_f1"], "best_step": best["step"], **test})
    record.finish("finished")
    return record.data["metrics"]


@torch.no_grad()
def generation_speed(vae, device, n: int = 2560, batch: int = 256) -> dict:
    """Milliseconds to decode one new image, and the number of weights of the encoder and decoder."""
    z = torch.randn(batch, vae.latent_dim, device=device)
    for _ in range(3):  # warm-up
        vae.decode(z)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(n // batch):
        vae.decode(z)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return {"ms_per_image": 1000 * (time.perf_counter() - start) / n, "parameters": sum(p.numel() for p in vae.parameters())}


def rows_figure(rows: list[tuple[str, np.ndarray]], title: str, path: Path, width: float) -> None:
    fig, axes = plt.subplots(len(rows), 1, figsize=(width, len(rows) * 1.0 + 0.5), squeeze=False)
    for ax, (name, images) in zip(axes[:, 0], rows):
        ax.imshow(_tile(images, len(images)))
        ax.set_ylabel(name, rotation=0, ha="right", va="center", color=INK, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
    fig.suptitle(title, color=INK, fontsize=11)
    fig.tight_layout(h_pad=0.2)
    _save(fig, path)


def class_grid_figure(samples: dict[str, np.ndarray], requested: np.ndarray, names: list[str], k: int, path: Path) -> None:
    """Required figure 4: the first k samples of every class, one column of images per generator."""
    fig, axes = plt.subplots(1, len(samples), figsize=(5.6 * len(samples) + 1.2, 6.6), squeeze=False)
    for ax, (label, images) in zip(axes[0], samples.items()):
        grid = np.concatenate([images[requested == c][:k] for c in range(len(names))])
        ax.imshow(_tile(grid, k))
        ax.set_title(label, color=INK)
        ax.set_xticks([])
        ax.set_yticks([33 + 66 * c for c in range(len(names))] if ax is axes[0][0] else [])
        if ax is axes[0][0]:
            ax.set_yticklabels(names)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    fig.tight_layout()
    _save(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/generation.yaml")
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--labels", nargs="+", help="names for the figures, in the order of --runs")
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--figures-only", action="store_true", help="draw the figures again; measure nothing, no TEST")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, seed = load_npz(cfg["data_file"]), int(cfg["seed"])
    classes = sorted(yaml.safe_load(Path(cfg["data_config"]).read_text())["classes"], key=lambda c: c["assigned_label"])
    names, figures, tables = [c["name"] for c in classes], Path(cfg["output"]["figures_dir"]), Path(cfg["output"]["tables_dir"])
    labels = args.labels or args.runs
    x_train, y_train = data.split("train")
    x_val, y_val = data.split("val")
    fid = TrainFid(x_train, cuda=device.type == "cuda")
    judge = load_classifier(cfg["classifier"], device)

    show = np.concatenate([np.flatnonzero(y_val == c)[:1] for c in range(10)])
    pairs = [(0, 4), (3, 9), (6, 7)]  # squash-forklift, eft-king snake, the two dogs
    first = {c: x_val[np.flatnonzero(y_val == c)[1]] for c in range(10)}
    rebuild_rows, morphs, samples, quality, probes = [("VAL image", x_val[show])], {p: [] for p in pairs}, {}, [], []
    n, k, speed = args.samples, len(names), {}
    requested = np.repeat(np.arange(k), n // k)
    for run_id, label in zip(args.runs, labels):
        run, weights = find_run(run_id)
        vae = load_vae(run, weights, device)
        if not args.figures_only:
            speed[run_id] = generation_speed(vae, device)
        rebuild_rows.append((label, decode(vae, encode(vae, x_val[show], device), device)))
        for a, b in pairs:
            ends = encode(vae, np.stack([first[a], first[b]]), device)
            t = torch.linspace(0, 1, 9)[:, None]
            morphs[a, b].append((label, decode(vae, (1 - t) * ends[0] + t * ends[1], device)))
        codes = encode(vae, x_train, device).numpy()
        gaussians = fit_class_gaussians(codes, y_train, k, cfg["latent_gaussian"]["class_covariance"])
        stream = lambda i: torch.Generator().manual_seed(seed * 1000 + i)  # noqa: E731
        sets = {"standard_normal": torch.randn(n, codes.shape[1], generator=stream(0)),
                "fitted_gaussian": fit_gaussian(codes, "full").sample(n, stream(1)),
                "class_conditional": torch.cat([g.sample(n // k, stream(2 + c)) for c, g in enumerate(gaussians)])}
        for name, z in sets.items():
            if args.figures_only:
                if name == "class_conditional":
                    samples[label] = decode(vae, z, device)
                continue
            images = decode(vae, z, device)
            row = {"generator": run_id, "codes": name, "images": n, **fid(images, kid=True), "classifier_agreement": ""}
            if name == "class_conditional":
                samples[label] = images
                row["classifier_agreement"] = agreement(predict(judge, images, device), requested, k)[0]
            quality.append(row)
            print(row, flush=True)
        if not args.figures_only:
            probes.append({"encoder": run_id, **{m: v for m, v in probe_encoder(run_id, vae, data, k, seed, device).items()}})
            print(probes[-1], flush=True)
        del vae, run
    if not args.figures_only:
        (tables / "generation_speed.json").write_text(json.dumps(speed, indent=2))
        write_rows(tables / "generation_fid_kid_10000.csv", quality)
        write_rows(tables / "representation_linear_probe.csv", probes)
    rows_figure(rebuild_rows, "The same VAL images, rebuilt by each generator", figures / "m2_rebuilds_vae_vs_vaegan.png", 10.5)
    for (a, b), rows in morphs.items():
        rows_figure(rows, f"Interpolation: {names[a]} to {names[b]}", figures / f"m2_interpolation_{a}_{b}.png", 10.5)
    both = {label: samples[label] for label in (labels[0], labels[-1])}  # the first and the last run: VAE and VAE-GAN
    class_grid_figure(both, requested, names, 8, figures / "m2_class_samples_vae_vs_vaegan.png")


if __name__ == "__main__":
    main()
