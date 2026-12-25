"""Tests of the latent-space analysis (Milestone 2, step 3)."""
import numpy as np
import pytest
import torch
from scipy.stats import multivariate_normal

from src.analysis.analyse_latent_space import cross_validate, describe_codes, held_out_scores, log_likelihood
from src.models.latent_gaussian import fit_gaussian


def test_log_likelihood_matches_scipy():
    x = np.random.default_rng(0).normal(size=(200, 5)) @ np.diag([1, 2, 3, 0.5, 1])
    g = fit_gaussian(x, "full")
    assert np.allclose(log_likelihood(g, x[:9]), multivariate_normal(g.mean, g.covariance).logpdf(x[:9]))


def test_full_covariance_is_not_usable_with_too_few_codes():
    x = np.random.default_rng(0).normal(size=(30, 40))
    assert held_out_scores(x[:20], x[20:], "full", 1, 0) is None
    assert np.isfinite(held_out_scores(x[:20], x[20:], "ledoit_wolf", 1, 0)).all()


def test_scaled_shrinkage_keeps_the_spread_of_every_number():
    x = np.random.default_rng(0).normal(size=(30, 40)) * np.geomspace(0.1, 10, 40)
    scaled, plain = fit_gaussian(x, "ledoit_wolf_scaled"), fit_gaussian(x, "ledoit_wolf")
    assert np.allclose(np.diag(scaled.covariance), x.var(axis=0))
    assert plain.covariance[0, 0] > 10 * x[:, 0].var()  # pulled towards the average variance


def test_cross_validation_prefers_the_model_that_made_the_codes():
    rng = np.random.default_rng(1)
    tilted = rng.normal(size=(400, 6)) @ rng.normal(size=(6, 6))
    groups = rng.normal(size=(400, 6)) + 8 * rng.integers(0, 2, size=(400, 1))
    models = {"full": ("full", 1), "diagonal": ("diagonal", 1), "two": ("diagonal", 2)}
    labels = np.repeat([0, 1], 200)
    a = cross_validate(tilted, labels, 2, models, seed=0, jobs=1)
    b = cross_validate(groups, labels, 2, models, seed=0, jobs=1)
    assert a["full"] > a["diagonal"] and b["two"] > b["full"]


def test_distances_of_codes():
    train = torch.tensor([[0.0, 0.0], [3.0, 4.0]])
    images = np.stack([np.zeros((4, 4, 3), np.uint8), np.full((4, 4, 3), 255, np.uint8)])
    row = describe_codes(train, images, torch.zeros(2), train, are_train_codes=True)
    assert row["distance_to_mean_code"] == pytest.approx(2.5)
    assert row["distance_between_codes"] == row["distance_to_nearest_train_code"] == pytest.approx(5)
    assert row["rmse_between_decoded_images"] == pytest.approx(1)
