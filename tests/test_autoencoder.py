"""Checks for the plain autoencoder: shapes, parameter count, denoising, a tiny run."""
import json

import numpy as np
import pytest
import torch

from src.data.dataset import Data
from src.models.autoencoder import (
    Autoencoder,
    add_noise,
    count_parameters,
    reconstruction_error,
)
from src.training.train_autoencoder import evaluate_ae, train


def test_shapes_and_output_range():
    model = Autoencoder(latent_dim=64)
    x = torch.rand(5, 3, 64, 64)
    z = model.encode(x)
    assert z.shape == (5, 64)  # one exact latent vector per picture
    out = model(x)
    assert out.shape == x.shape
    assert out.min() >= 0.0 and out.max() <= 1.0  # sigmoid output


def test_parameter_count_matches_the_slide_example():
    assert count_parameters(Autoencoder(64)) == 1_243_203


def test_latent_size_is_a_setting():
    for size in (16, 64, 256):
        assert Autoencoder(size).encode(torch.rand(2, 3, 64, 64)).shape == (2, size)


def test_reconstruction_error_is_mean_squared_error_per_pixel():
    x = torch.zeros(2, 3, 64, 64)
    x_hat = torch.full_like(x, 0.5)
    assert reconstruction_error(x_hat, x).item() == pytest.approx(0.25)


def test_noise_goes_into_the_input_only_and_stays_in_range():
    clean = torch.rand(4, 3, 64, 64)
    before = clean.clone()
    generator = torch.Generator().manual_seed(0)
    noisy = add_noise(clean, 0.1, generator)
    assert torch.equal(clean, before)  # the clean target is untouched
    assert not torch.equal(noisy, clean)
    assert noisy.min() >= 0.0 and noisy.max() <= 1.0
    again = add_noise(clean, 0.1, torch.Generator().manual_seed(0))
    assert torch.equal(noisy, again)  # same seed, same noise


def _tiny_data():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, size=(60, 64, 64, 3), dtype=np.uint8)
    y = np.repeat(np.arange(10), 6).astype(np.int64)
    return Data(
        x_trainval=x, y_trainval=y,
        x_test=x[:10], y_test=np.arange(10, dtype=np.int64),
        train_idx=np.arange(0, 50), val_idx=np.arange(50, 60), label10_idx=np.arange(0, 5),
    )


def _cfg(tmp_path, denoising=False):
    return {
        "run_name": "tiny", "seed": 1, "data_file": "unused",
        "model": {"input_channels": 3, "image_size": 64, "latent_dim": 16},
        "loss": "mse",
        "denoising": {"enabled": denoising, "noise_std": 0.1},
        "training": {"epochs": 2, "batch_size": 16, "optimizer": "adam",
                     "learning_rate": 0.001, "device": "cpu"},
        "output": {"run_record_dir": str(tmp_path / "runs"),
                   "checkpoint_dir": str(tmp_path / "ckpt"),
                   "curves_dir": str(tmp_path / "curves"),
                   "predictions_file": "unused"},
    }


@pytest.mark.parametrize("denoising", [False, True])
def test_tiny_run_finishes_and_writes_its_record(tmp_path, denoising):
    cfg = _cfg(tmp_path, denoising)
    final = train(cfg, data=_tiny_data(), quiet=True)
    assert final["val_mse_per_pixel"] > 0
    record = json.loads((tmp_path / "runs" / "tiny.json").read_text())
    assert record["status"] == "finished"
    assert record["kind"] == "autoencoder"
    assert len(record["history"]) == 2  # one entry per epoch
    assert record["train_time_s"] > 0
    assert (tmp_path / "curves" / "tiny.csv").exists()
    assert (tmp_path / "ckpt" / "tiny_last.pt").exists()


def test_finished_run_is_not_retrained_and_other_settings_are_refused(tmp_path):
    cfg = _cfg(tmp_path)
    first = train(cfg, data=_tiny_data(), quiet=True)
    again = train(cfg, data=_tiny_data(), quiet=True)
    assert again["val_mse_per_pixel"] == first["val_mse_per_pixel"]
    other = _cfg(tmp_path)
    other["model"]["latent_dim"] = 32  # a different run must not reuse the name
    with pytest.raises(ValueError):
        train(other, data=_tiny_data(), quiet=True)


def test_evaluate_uses_clean_input_and_restores_train_mode():
    model = Autoencoder(16)
    model.train()
    result = evaluate_ae(model, torch.rand(8, 3, 64, 64))
    assert result["val_mse_per_pixel"] > 0
    assert model.training
