import argparse

import pytest

from src.training.run_vae_grid import (
    METHODS,
    _parse_betas,
    _parse_latent_dims,
    _parse_methods,
    _run_id,
)


def test_default_grid_dimensions_produce_48_unique_experiment_ids():
    dimensions = _parse_latent_dims("32,64,128,256")
    betas = _parse_betas("0.25,0.5,1,4")
    methods = _parse_methods(",".join(METHODS))
    run_ids = {
        _run_id("grid", method, dimension, beta)
        for method in methods
        for dimension in dimensions
        for beta in betas
    }

    assert len(run_ids) == 48
    assert "grid_gaussian_z32_b0p25" in run_ids
    assert "grid_mse_z256_b4" in run_ids


@pytest.mark.parametrize(
    ("parser", "value"),
    [
        (_parse_latent_dims, "32,0"),
        (_parse_latent_dims, "32,32"),
        (_parse_betas, "1,-1"),
        (_parse_betas, "1,nan"),
        (_parse_methods, "gaussian,binary_cross_entropy"),
        (_parse_methods, "mse,mse"),
    ],
)
def test_grid_parsers_reject_invalid_values(parser, value):
    with pytest.raises(argparse.ArgumentTypeError):
        parser(value)
