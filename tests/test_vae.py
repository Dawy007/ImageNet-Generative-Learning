import copy

import numpy as np
import pytest
import torch
from torch.distributions import Normal, kl_divergence

from src.data.dataset import Data
from src.models.metrics import evaluate_vae
from src.models.vae import VAE, beta_at_step, kl_per_dim, vae_loss
from src.training.train_vae import train


def test_shapes_and_output_range():
    m = VAE(latent_dim=32)
    x = torch.rand(5, 3, 64, 64)
    x_hat, mu, logvar = m(x)
    assert x_hat.shape == x.shape and mu.shape == (5, 32) and logvar.shape == (5, 32)
    assert x_hat.min() >= 0 and x_hat.max() <= 1  # sigmoid output matches [0,1] inputs
    assert m.decode(torch.randn(4, 32)).shape == (4, 3, 64, 64)


def test_kl_matches_torch_distributions():
    torch.manual_seed(0)
    mu, logvar = torch.randn(6, 10), torch.randn(6, 10)
    ref = kl_divergence(Normal(mu, (0.5 * logvar).exp()), Normal(torch.zeros(6, 10), torch.ones(6, 10)))
    assert torch.allclose(kl_per_dim(mu, logvar), ref, atol=1e-5)
    # standard cloud has zero KL
    assert kl_per_dim(torch.zeros(2, 4), torch.zeros(2, 4)).abs().max() == 0


def test_reparameterisation_passes_gradient_to_mu_and_logvar():
    mu = torch.zeros(3, 4, requires_grad=True)
    logvar = torch.zeros(3, 4, requires_grad=True)
    VAE.reparameterize(mu, logvar).pow(2).sum().backward()
    assert mu.grad is not None and logvar.grad is not None
    assert logvar.grad.abs().sum() > 0


def test_loss_sums_over_pixels_not_averages():
    """Guard against the classic bug: averaging reconstruction over pixels multiplies beta by 12,288."""
    x = torch.zeros(2, 3, 64, 64)
    x_hat = torch.full_like(x, 0.1)  # squared error 0.01 per pixel
    mu = logvar = torch.zeros(2, 8)
    _, recon, kl = vae_loss(x_hat, x, mu, logvar, beta=1.0, sigma2=0.5)
    assert recon.item() == pytest.approx(0.01 * 12288 / (2 * 0.5), rel=1e-4)
    assert kl.item() == 0.0


def test_laplace_loss_sums_absolute_error_over_pixels():
    x = torch.zeros(2, 3, 64, 64)
    x_hat = torch.full_like(x, 0.1)
    mu = logvar = torch.zeros(2, 8)
    _, recon, kl = vae_loss(
        x_hat, x, mu, logvar, beta=1.0, reconstruction_likelihood="laplace",
        laplace_scale=0.5,
    )
    assert recon.item() == pytest.approx(0.1 * 12288 / 0.5, rel=1e-4)
    assert kl.item() == 0.0


def test_mse_loss_sums_squared_error_over_pixels():
    x = torch.zeros(2, 3, 64, 64)
    x_hat = torch.full_like(x, 0.1)
    mu = logvar = torch.zeros(2, 8)
    _, recon, kl = vae_loss(
        x_hat, x, mu, logvar, beta=1.0, reconstruction_likelihood="mse",
    )
    assert recon.item() == pytest.approx(0.01 * 12288, rel=1e-4)
    assert kl.item() == 0.0


def test_beta_warmup_schedule():
    assert beta_at_step(0, 4.0, False, 100) == 4.0
    assert beta_at_step(0, 4.0, True, 100) == 0.0
    assert beta_at_step(50, 4.0, True, 100) == pytest.approx(2.0)
    assert beta_at_step(500, 4.0, True, 100) == 4.0


def test_active_units_counts_only_informative_dimensions():
    class Fake(torch.nn.Module):
        """Encoder whose posterior mean varies in 3 of 10 dims; the rest are collapsed."""
        def encode(self, x):
            b = x.shape[0]
            mu = torch.zeros(b, 10)
            # one pixel varies a lot across images (variance ~ 1/12 * scale^2 >> 0.01)
            mu[:, :3] = x[:, 0, 0, 0][:, None] * torch.tensor([1.0, 2.0, 3.0])
            return mu, torch.zeros(b, 10)
        reparameterize = staticmethod(VAE.reparameterize)
        def decode(self, z):
            return torch.zeros(z.shape[0], 3, 64, 64)
    x = torch.rand(50, 3, 64, 64)
    out = evaluate_vae(Fake(), x, sigma2=0.1)
    assert out["active_units"] == 3
    assert len(out["kl_per_dim"]) == 10


def test_evaluate_is_repeatable_and_restores_train_mode():
    m = VAE(16)
    m.train()
    x = torch.rand(20, 3, 64, 64)
    a, b = evaluate_vae(m, x, 0.1), evaluate_vae(m, x, 0.1)
    assert a["mse_per_pixel"] == b["mse_per_pixel"] and m.training
    assert a["neg_elbo"] == pytest.approx(a["recon"] + a["kl"])


def test_laplace_evaluation_reports_laplace_reconstruction_term():
    class Constant(torch.nn.Module):
        def encode(self, x):
            return torch.zeros(x.shape[0], 2), torch.zeros(x.shape[0], 2)
        reparameterize = staticmethod(VAE.reparameterize)
        def decode(self, z):
            return torch.full((z.shape[0], 3, 64, 64), 0.25, device=z.device)

    metrics = evaluate_vae(
        Constant(), torch.zeros(2, 3, 64, 64), sigma2=0.1,
        reconstruction_likelihood="laplace", laplace_scale=0.5,
    )
    assert metrics["recon"] == pytest.approx(0.25 * 12288 / 0.5)
    assert metrics["neg_elbo"] == pytest.approx(metrics["recon"] + metrics["kl"])


def test_mse_evaluation_reports_sum_squared_error_and_pixel_mse():
    class Constant(torch.nn.Module):
        def encode(self, x):
            return torch.zeros(x.shape[0], 2), torch.zeros(x.shape[0], 2)
        reparameterize = staticmethod(VAE.reparameterize)
        def decode(self, z):
            return torch.full((z.shape[0], 3, 64, 64), 0.25, device=z.device)

    metrics = evaluate_vae(
        Constant(), torch.zeros(2, 3, 64, 64), sigma2=0.1,
        reconstruction_likelihood="mse",
    )
    assert metrics["recon"] == pytest.approx(0.25**2 * 12288)
    assert metrics["mse_per_pixel"] == pytest.approx(0.25**2)
    assert metrics["neg_elbo"] == pytest.approx(metrics["recon"] + metrics["kl"])


def _tiny_data(n=96, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 256, (n + 24, 64, 64, 3), dtype=np.uint8)
    y = np.arange(n + 24) % 3
    idx = np.arange(n + 24)
    return Data(x_trainval=x, y_trainval=y, x_test=x[:6], y_test=y[:6],
                train_idx=idx[:n], val_idx=idx[n:], label10_idx=idx[:9])


def _cfg(tmp_path, steps, name="t"):
    return {
        "run_name": name, "seed": 0, "data_file": "unused",
        "model": {"latent_dim": 8},
        "objective": {"reconstruction_likelihood": "gaussian", "sigma2": 0.1, "beta": 1.0,
                      "kl_warmup": False, "kl_warmup_steps": 10},
        "training": {"epochs": None, "max_steps": steps, "batch_size": 16, "learning_rate": 1e-3,
                     "validation_every_steps": 5, "checkpoint_every_steps": 5},
        "output": {"checkpoint_dir": str(tmp_path / "ck"), "run_record_dir": str(tmp_path / "runs")},
    }


def test_vae_can_overfit_a_small_batch():
    """If this fails there is a bug in the model or loss, not in data or settings."""
    torch.manual_seed(0)
    m = VAE(16)
    opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    x = torch.rand(16, 3, 64, 64)
    first = last = None
    for i in range(150):
        xh, mu, lv = m(x)
        loss, _, _ = vae_loss(xh, x, mu, lv, beta=1.0, sigma2=0.1)
        opt.zero_grad(); loss.backward(); opt.step()
        first = loss.item() if first is None else first
        last = loss.item()
    assert last < 0.5 * first


def test_training_resume_is_exact(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # curves are written under ./results
    data = _tiny_data()
    full = train(_cfg(tmp_path / "a", 20, "full"), data=data, device="cpu", quiet=True)

    cfg = _cfg(tmp_path / "b", 10, "split")
    train(cfg, data=data, device="cpu", quiet=True)  # session 1: stops at step 10
    cfg2 = copy.deepcopy(cfg); cfg2["training"]["max_steps"] = 20
    resumed = train(cfg2, data=data, device="cpu", quiet=True)  # session 2: resumes, ends at 20

    assert resumed["mse_per_pixel"] == pytest.approx(full["mse_per_pixel"], rel=1e-5)
    assert resumed["kl"] == pytest.approx(full["kl"], rel=1e-5)
    import json
    rec = json.loads((tmp_path / "b" / "runs" / "split.json").read_text())
    assert rec["sessions"] == 2 and rec["status"] == "finished"
