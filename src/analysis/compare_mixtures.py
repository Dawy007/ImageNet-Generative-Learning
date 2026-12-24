"""Milestone 2, step 3 extra: a mixture of Gaussians per class against one Gaussian per class.

    python -m src.analysis.compare_mixtures            # everything
    python -m src.analysis.compare_mixtures --skip-fid # about a minute

Only the way new codes are drawn changes. The VAE, the judge, the number of images and the
FID settings come from configs/generation.yaml. Mixtures are fitted to TRAIN codes; VAL codes
only measure how well each one describes new codes. The files of the main run are not touched.

A code belongs to one component at a time (hard EM, started from k-means). With 256 latent
numbers the soft memberships are almost always 0 or 1, so this is close to ordinary EM.
"own" gives every component its own Ledoit-Wolf covariance. "shared" gives the components of
a class different means but one common Ledoit-Wolf covariance.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.linalg import solve_triangular
from scipy.special import logsumexp
from sklearn.cluster import KMeans

from src.analysis.generate_images import _write_csv, check_against_record, decode, encode, load_classifier, load_vae
from src.data.dataset import load_npz, to_tensor
from src.evaluation.generation import agreement, fid_against_reference, predict
from src.models.latent_gaussian import LatentGaussian, fit_gaussian

METHODS = [(1, "own"), (2, "own"), (3, "own"), (5, "own"), (2, "shared"), (3, "shared"), (5, "shared"), (10, "shared")]


def log_densities(parts, weights, x: np.ndarray) -> np.ndarray:
    """log(weight * density) of every code under every component: (N, K)."""
    out = []
    for g, w in zip(parts, weights):
        z = solve_triangular(g.cholesky, (x - g.mean).T, lower=True)
        out.append(np.log(w) - 0.5 * (z ** 2).sum(0) - np.log(np.diag(g.cholesky)).sum()
                   - 0.5 * x.shape[1] * np.log(2 * np.pi))
    return np.stack(out, 1)


def _m_step(x, member, k, covariance):
    weights = np.bincount(member, minlength=k) / len(x)
    if covariance == "own":
        return [fit_gaussian(x[member == j], "ledoit_wolf") for j in range(k)], weights
    means = np.stack([x[member == j].mean(0) for j in range(k)])
    common = fit_gaussian(x - means[member], "ledoit_wolf")
    return [LatentGaussian(m, common.covariance, common.cholesky, int((member == j).sum()), "ledoit_wolf_shared",
                           common.shrinkage, common.jitter) for j, m in enumerate(means)], weights


def fit_mixture(codes, k: int, covariance: str, seed: int, restarts: int = 4, min_codes: int = 20):
    """Best of several hard-EM fits on the codes of one class: (components, weights)."""
    x = np.asarray(codes, dtype=np.float64)
    if k == 1:
        return [fit_gaussian(x, "ledoit_wolf")], np.ones(1)
    best, best_score = None, -np.inf
    # k-means on the 20 main directions: in all 256 it tends to split off single odd images.
    centred = x - x.mean(0)
    main_part = centred @ np.linalg.svd(centred, full_matrices=False)[2][:20].T
    for r in range(restarts):
        member = KMeans(k, n_init=1, random_state=seed + r).fit_predict(main_part)
        for _ in range(30):
            if np.bincount(member, minlength=k).min() < min_codes:
                break  # a component almost vanished: drop this start
            parts, weights = _m_step(x, member, k, covariance)
            scores = log_densities(parts, weights, x)
            new = scores.argmax(1)
            if scores.max(1).sum() > best_score:
                best, best_score = (parts, weights), scores.max(1).sum()
            if (new == member).all():
                break
            member = new
    if best is None:
        raise ValueError(f"no usable mixture with {k} components")
    return best


def sample_mixture(mixture, n: int, generator: torch.Generator) -> torch.Tensor:
    parts, weights = mixture
    if len(parts) == 1:
        return parts[0].sample(n, generator)  # the same random stream as the main run
    chosen = torch.multinomial(torch.from_numpy(weights), n, replacement=True, generator=generator)
    codes = torch.empty(n, len(parts[0].mean))
    for j, g in enumerate(parts):
        here = chosen == j
        codes[here] = g.sample(int(here.sum()), generator)
    return codes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/generation.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(473, 483)))
    parser.add_argument("--fid-seeds", type=int, default=3, help="FID uses only the first seeds, because it is slow")
    parser.add_argument("--fid-methods", nargs="+", help="for example 1-own 3-shared; default: all")
    parser.add_argument("--skip-fid", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = json.loads((Path(cfg["vae"]["run_record_dir"]) / f"{cfg['vae']['run_id']}.json").read_text(encoding="utf-8"))
    vae, judge = load_vae(run, cfg["vae"]["checkpoint_dir"], device), load_classifier(cfg["classifier"], device)
    data = load_npz(cfg["data_file"])
    (x_train, y_train), (x_val, y_val) = data.split("train"), data.split("val")
    check_against_record(vae, run, to_tensor(x_val, device))
    codes, val_codes = encode(vae, x_train, device).numpy(), encode(vae, x_val, device).numpy().astype(np.float64)
    n, classes = int(cfg["quality_metrics"]["generated_images_per_model"]), 10
    requested = np.repeat(np.arange(classes), n // classes)
    out = Path(cfg["output"]["tables_dir"]) / "generation_mixture_comparison.csv"

    rows, sets = [], {}
    for k, covariance in METHODS:
        name = f"{k}-{covariance}"
        mixtures = [fit_mixture(codes[y_train == c], k, covariance, args.seeds[0]) for c in range(classes)]
        fit = {split: float(np.mean(np.concatenate([
            logsumexp(log_densities(*mixtures[c], x[y == c]), axis=1) for c in range(classes)])))
            for split, x, y in (("train", codes.astype(np.float64), y_train), ("val", val_codes, y_val))}
        smallest = min(g.n_codes for parts, _ in mixtures for g in parts)
        shrinkage = float(np.mean([g.shrinkage for parts, _ in mixtures for g in parts]))
        for seed in args.seeds:
            new = torch.cat([sample_mixture(m, n // classes, torch.Generator().manual_seed(seed * 1000 + 2 + c))
                             for c, m in enumerate(mixtures)])
            images = decode(vae, new, device)
            if not args.skip_fid and seed in args.seeds[:args.fid_seeds] and name in (args.fid_methods or [name]):
                sets[name, seed] = images
            total, _ = agreement(predict(judge, images, device), requested, classes)
            rows.append({"method": name, "components": k, "covariance": covariance, "seed": seed,
                         "train_log_likelihood": fit["train"], "val_log_likelihood": fit["val"],
                         "smallest_component": smallest, "mean_shrinkage": shrinkage,
                         "classifier_agreement": total, "fid": ""})
        shares = [r["classifier_agreement"] for r in rows[-len(args.seeds):]]
        print(f"{name:10} logL train {fit['train']:.1f} val {fit['val']:.1f}  smallest {smallest:4d}  "
              f"shrinkage {shrinkage:.2f}  agreement {np.mean(shares):.4f} sd {np.std(shares):.4f}", flush=True)
    _write_csv(out, rows)
    if args.skip_fid:
        return
    fids = fid_against_reference(sets, x_train, int(cfg["quality_metrics"]["batch_size"]), cuda=device.type == "cuda")
    for row in rows:
        row["fid"] = fids.get((row["method"], row["seed"]), "")
    _write_csv(out, rows)
    for name in dict.fromkeys(r["method"] for r in rows if r["fid"] != ""):
        f = [r["fid"] for r in rows if r["method"] == name and r["fid"] != ""]
        print(f"{name:10} FID mean {np.mean(f):.2f}  by seed {np.round(f, 2).tolist()}")


if __name__ == "__main__":
    main()
