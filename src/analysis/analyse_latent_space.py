"""Milestone 2, step 3: why and how well the Gaussians describe the latent codes.

    python -m src.analysis.analyse_latent_space

It uses the VAE, the judge and the seed of configs/generation.yaml and trains no network:
  * where real codes, fitted samples and N(0, I) lie, in numbers;
  * which covariance, and one Gaussian or a mixture, by five-fold cross-validation on TRAIN
    codes, with all labels and with the labelled 10 %;
  * FID and classifier agreement of the images for every covariance (--skip-fid leaves it out).
VAL is used only to check the VAE. TEST is never touched here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from joblib import Parallel, delayed
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold

from src.analysis.compare_mixtures import fit_mixture, log_densities
from src.analysis.generate_images import _write_csv, check_against_record, decode, encode, load_classifier, load_vae
from src.data.dataset import load_npz, to_tensor
from src.evaluation.generation import agreement, fid_against_reference, predict
from src.models.latent_gaussian import fit_class_gaussians, fit_gaussian
from src.visualization import latent as figures

# name in the tables -> (kind, components)
MODELS = {
    "one Gaussian, full covariance": ("full", 1),
    "one Gaussian, Ledoit-Wolf": ("ledoit_wolf", 1),
    "one Gaussian, scaled Ledoit-Wolf": ("ledoit_wolf_scaled", 1),
    "one Gaussian, diagonal": ("diagonal", 1),
    "mixture of 2, diagonal": ("diagonal", 2),
    "mixture of 3, diagonal": ("diagonal", 3),
    "mixture of 2, own Ledoit-Wolf": ("own", 2),
    "mixture of 3, own Ledoit-Wolf": ("own", 3),
    "mixture of 2, shared Ledoit-Wolf": ("shared", 2),
    "mixture of 3, shared Ledoit-Wolf": ("shared", 3),
}


def log_likelihood(gaussian, x: np.ndarray) -> np.ndarray:
    return log_densities([gaussian], np.ones(1), np.asarray(x, np.float64))[:, 0]


def held_out_scores(train: np.ndarray, test: np.ndarray, kind: str, k: int, seed: int) -> np.ndarray | None:
    """Log-likelihood of the test codes; None if the model cannot be fitted to so few codes."""
    try:
        if k > 1 and kind == "diagonal":
            return GaussianMixture(k, covariance_type="diag", n_init=4, random_state=seed).fit(train).score_samples(test)
        if k > 1:
            return logsumexp(log_densities(*fit_mixture(train, k, kind, seed), test), axis=1)
        return log_likelihood(fit_gaussian(train, kind), test)
    except ValueError:
        return None


def cross_validate(codes: np.ndarray, labels: np.ndarray, classes: int, models: dict, seed: int,
                   folds: int = 5, jobs: int = 4) -> dict[str, float | None]:
    """Mean held-out log-likelihood per code. Every code is held out once, within its class."""
    tasks = []
    for name, (kind, k) in models.items():
        for c in range(classes):
            x = np.asarray(codes[labels == c], np.float64)
            for train, test in KFold(folds, shuffle=True, random_state=seed).split(x):
                tasks.append((name, x[train], x[test], kind, k))
    scores = Parallel(n_jobs=jobs)(delayed(held_out_scores)(a, b, kind, k, seed) for _, a, b, kind, k in tasks)
    result = {}
    for name in models:
        parts = [s for s, task in zip(scores, tasks) if task[0] == name]
        result[name] = None if any(p is None for p in parts) else float(np.mean(np.concatenate(parts)))
    return result


def _mean_pair_distance(x: torch.Tensor) -> float:
    return float(torch.pdist(x).mean())


def describe_codes(codes: torch.Tensor, images: np.ndarray, mean: torch.Tensor, train: torch.Tensor,
                   are_train_codes: bool) -> dict:
    """Distances in the latent space, and how different the decoded images are from each other."""
    nearest = torch.cdist(codes, train).topk(2, largest=False).values
    pixels = to_tensor(images).flatten(1)
    return {"distance_to_mean_code": float((codes - mean).norm(dim=1).mean()),
            "distance_between_codes": _mean_pair_distance(codes),
            # A TRAIN code is its own nearest code, so its second nearest is used.
            "distance_to_nearest_train_code": float(nearest[:, int(are_train_codes)].mean()),
            "rmse_between_decoded_images": _mean_pair_distance(pixels) / pixels.shape[1] ** 0.5}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/generation.yaml")
    parser.add_argument("--jobs", type=int, default=4, help="parallel processes of the cross-validation")
    parser.add_argument("--skip-fid", action="store_true", help="leave out the images of every covariance")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed, run_id = int(cfg["seed"]), cfg["vae"]["run_id"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = json.loads((Path(cfg["vae"]["run_record_dir"]) / f"{run_id}.json").read_text(encoding="utf-8"))
    entries = yaml.safe_load(Path(cfg["data_config"]).read_text(encoding="utf-8"))["classes"]
    names = [entry["name"] for entry in sorted(entries, key=lambda entry: entry["assigned_label"])]
    classes = len(names)
    vae, judge = load_vae(run, cfg["vae"]["checkpoint_dir"], device), load_classifier(cfg["classifier"], device)
    data = load_npz(cfg["data_file"])
    (x_train, y_train), (x_val, _), (x_ten, y_ten) = (data.split(s) for s in ("train", "val", "label10"))
    check_against_record(vae, run, to_tensor(x_val, device))
    codes, ten_codes = encode(vae, x_train, device), encode(vae, x_ten, device)
    folder, tables = Path(cfg["output"]["figures_dir"]), Path(cfg["output"]["tables_dir"])

    def figure(name: str) -> Path:
        return folder / f"latent_{name}_{run_id}.png"

    def generator(stream: int) -> torch.Generator:  # the streams of the main run
        return torch.Generator().manual_seed(seed * 1000 + stream)

    numbers: dict = {}
    n = int(cfg["quality_metrics"]["generated_images_per_model"])
    overall = fit_gaussian(codes.numpy(), cfg["latent_gaussian"]["overall_covariance"])
    noise, fitted = torch.randn(n, codes.shape[1], generator=generator(0)), overall.sample(n, generator(1))

    # 1. Where the codes lie. 1,000 codes of each kind.
    spread = codes.std(0)
    numbers["smallest_std_of_a_latent_number"], numbers["largest_std"] = float(spread.min()), float(spread.max())
    pick = torch.from_numpy(np.random.default_rng(seed).choice(len(codes), 1000, replace=False))
    sets = {"real TRAIN codes": codes[pick], "samples of the fitted Gaussian": fitted[:1000], "N(0, I)": noise[:1000]}
    mean = codes.mean(0)
    table = [{"codes": name, **describe_codes(z, decode(vae, z, device), mean, codes, name.startswith("real"))}
             for name, z in sets.items()]
    pixels = to_tensor(x_train[pick.numpy()]).flatten(1)
    numbers["rmse_between_real_photographs"] = _mean_pair_distance(pixels) / pixels.shape[1] ** 0.5
    _write_csv(tables / f"latent_code_distances_{run_id}.csv", table)
    axes = torch.linalg.svd(codes - mean, full_matrices=False).Vh[:2].T
    figures.plot_code_cloud({k: ((z - mean) @ axes).numpy() for k, z in sets.items()},
                            {k: (z - mean).norm(dim=1).numpy() for k, z in sets.items()}, figure("code_cloud"))
    for row in table:
        print(row, flush=True)

    # 2. Which covariance, and one Gaussian or a mixture.
    budgets = {"all TRAIN labels": (codes.numpy(), y_train), "labelled 10 %": (ten_codes.numpy(), y_ten)}
    scores = {b: cross_validate(x, y, classes, MODELS, seed, jobs=args.jobs) for b, (x, y) in budgets.items()}
    _write_csv(tables / f"latent_held_out_likelihood_{run_id}.csv",
               [{"model_of_each_class": m, **{b: "not usable" if scores[b][m] is None else scores[b][m]
                                              for b in budgets}} for m in MODELS])
    shrinkage = {b: [g.shrinkage for g in fit_class_gaussians(x, y, classes, "ledoit_wolf")]
                 for b, (x, y) in budgets.items()}
    _write_csv(tables / f"latent_shrinkage_{run_id}.csv",
               [{"class": name, **{b: shrinkage[b][c] for b in budgets}} for c, name in enumerate(names)])
    single = {"full": "one Gaussian, full covariance", "Ledoit-Wolf": "one Gaussian, Ledoit-Wolf",
              "scaled Ledoit-Wolf": "one Gaussian, scaled Ledoit-Wolf",
              "diagonal": "one Gaussian, diagonal"}
    figures.plot_covariances({b: [(k, scores[b][m]) for k, m in single.items()] for b in budgets},
                             shrinkage, names, figure("covariances"))
    for m in MODELS:
        print(m, {b: scores[b][m] for b in budgets}, flush=True)

    _write_csv(tables / f"latent_numbers_{run_id}.csv", [{"measure": k, "value": v} for k, v in numbers.items()])
    for name, value in numbers.items():
        print(f"{name}: {value:.5g}")

    # 3. Does the covariance change the images? Three sampling seeds, all TRAIN labels.
    if args.skip_fid:
        return
    rows, sets, requested = [], {}, np.repeat(np.arange(classes), n // classes)
    for label, model in single.items():
        gaussians = fit_class_gaussians(codes.numpy(), y_train, classes, MODELS[model][0])
        for s in range(seed, seed + 3):
            z = torch.cat([g.sample(n // classes, torch.Generator().manual_seed(s * 1000 + 2 + c))
                           for c, g in enumerate(gaussians)])
            sets[label, s] = decode(vae, z, device)
            rows.append({"covariance": label, "seed": s, "classifier_agreement":
                         agreement(predict(judge, sets[label, s], device), requested, classes)[0]})
    fids = fid_against_reference(sets, x_train, int(cfg["quality_metrics"]["batch_size"]), cuda=device.type == "cuda")
    for row in rows:
        row["fid"] = fids[row["covariance"], row["seed"]]
        print(row)
    _write_csv(tables / f"latent_covariance_images_{run_id}.csv", rows)


if __name__ == "__main__":
    main()
