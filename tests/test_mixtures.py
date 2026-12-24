"""Tests of the mixture comparison (Milestone 2, step 3)."""
import numpy as np
import pytest
import torch

from src.analysis.compare_mixtures import fit_mixture, sample_mixture
from src.models.latent_gaussian import fit_gaussian


def two_groups(n=300, d=24):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(n, d))
    x[: n // 3, 0] += 12
    return x


@pytest.mark.parametrize("covariance", ["own", "shared"])
def test_mixture_finds_two_groups_and_samples_from_both(covariance):
    parts, weights = fit_mixture(two_groups(), 2, covariance, seed=0)
    assert sorted(np.round(weights, 2)) == [0.33, 0.67]
    assert sorted(round(float(g.mean[0])) for g in parts) == [0, 12]
    codes = sample_mixture((parts, weights), 3000, torch.Generator().manual_seed(1))
    assert codes.shape == (3000, 24)
    assert float((codes[:, 0] > 6).float().mean()) == pytest.approx(1 / 3, abs=0.04)


def test_one_component_is_the_gaussian_of_the_main_run():
    x = two_groups()
    codes = sample_mixture(fit_mixture(x, 1, "own", seed=0), 10, torch.Generator().manual_seed(3))
    expected = fit_gaussian(x, "ledoit_wolf").sample(10, torch.Generator().manual_seed(3))
    assert torch.equal(codes, expected)
