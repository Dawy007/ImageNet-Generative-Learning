"""Gaussians fitted to the latent codes of the VAE (Milestone 2, step 3).

The KL term pulls the codes of a VAE towards N(0, I) but does not make them follow it
exactly. To make new images we estimate the mean and covariance of the real TRAIN codes, factorise the covariance as
L L^T (Cholesky) and draw z = mean + L * eps with eps ~ N(0, I). Nothing is trained.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.covariance import ledoit_wolf

COVARIANCES = ("full", "ledoit_wolf", "ledoit_wolf_scaled", "diagonal")


@dataclass
class LatentGaussian:
    mean: np.ndarray        # (D,)
    covariance: np.ndarray  # (D, D)
    cholesky: np.ndarray    # (D, D), lower triangular
    n_codes: int
    kind: str
    shrinkage: float        # Ledoit-Wolf weight of the scaled identity; 0 for the others
    jitter: float           # added to the diagonal only if the factorisation needed it

    def sample(self, n: int, generator: torch.Generator) -> torch.Tensor:
        """n new codes (n, D) as float32 on the CPU: z = mean + L * eps."""
        eps = torch.randn(n, len(self.mean), generator=generator, dtype=torch.float64)
        z = torch.from_numpy(self.mean) + eps @ torch.from_numpy(self.cholesky).T
        return z.float()


def _cholesky(covariance: np.ndarray) -> tuple[np.ndarray, float]:
    """Cholesky factor. A latent number that never varies makes the covariance singular,
    so a tiny value is added to the diagonal in that case."""
    scale = float(np.trace(covariance)) / len(covariance)
    for jitter in (0.0, 1e-8 * scale, 1e-6 * scale, 1e-4 * scale):
        try:
            return np.linalg.cholesky(covariance + jitter * np.eye(len(covariance))), jitter
        except np.linalg.LinAlgError:
            continue
    raise ValueError("covariance of the latent codes is not positive definite")


def fit_gaussian(codes, kind: str = "full") -> LatentGaussian:
    """Fit mean and covariance to codes (N, D). Pass TRAIN codes only."""
    x = np.asarray(codes, dtype=np.float64)
    if x.ndim != 2 or len(x) < 2:
        raise ValueError(f"expected at least two codes with shape (N, D), got {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("latent codes contain NaN or infinite values")
    n, d = x.shape
    shrinkage = 0.0
    if kind == "full":
        if n <= d:
            raise ValueError(f"a full covariance needs more codes than latent numbers ({n} <= {d})")
        covariance = np.cov(x, rowvar=False).reshape(d, d)
    elif kind == "ledoit_wolf":
        covariance, shrinkage = ledoit_wolf(x)
    elif kind == "ledoit_wolf_scaled":
        # Every latent number is first divided by its own spread, so the shrinkage pulls towards
        # the diagonal covariance and not towards one common variance.
        spread = x.std(axis=0)
        spread[spread == 0] = 1.0
        covariance, shrinkage = ledoit_wolf(x / spread)
        covariance = covariance * np.outer(spread, spread)
    elif kind == "diagonal":
        covariance = np.diag(x.var(axis=0, ddof=1))
    else:
        raise ValueError(f"unknown covariance '{kind}'; choose one of {COVARIANCES}")
    cholesky, jitter = _cholesky(covariance)
    return LatentGaussian(x.mean(axis=0), covariance, cholesky, n, kind, float(shrinkage), jitter)


def fit_class_gaussians(codes, labels, n_classes: int, kind: str = "ledoit_wolf") -> list[LatentGaussian]:
    """One Gaussian per class, in label order. For step 5 pass the labelled 10 % only."""
    codes, labels = np.asarray(codes), np.asarray(labels)
    return [fit_gaussian(codes[labels == c], kind) for c in range(n_classes)]
