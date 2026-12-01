"""Convolutional VAE for 64x64 RGB images in [0, 1], written from scratch.

Loss (state this in the report):
  Gaussian likelihood -> recon = SUM_pixels (x - x_hat)^2 / (2*sigma2)
  Laplace likelihood  -> recon = SUM_pixels |x - x_hat| / laplace_scale
  MSE objective       -> recon = SUM_pixels (x - x_hat)^2
  KL          KL(q(z|x) || N(0, I)) summed over latent dimensions
  Both terms are SUMMED per image (never averaged over pixels) and only the batch is
  averaged. Averaging over pixels would silently multiply beta by 12,288 and collapse
  the posterior. The Gaussian and Laplace objectives are negative ELBOs up to constants
  at beta=1; the MSE objective is a squared-error objective plus KL.
sigma2 plays the role of an inverse weight on reconstruction: smaller sigma2 means
sharper reconstructions and a weaker effective KL.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _down(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 4, 2, 1), nn.BatchNorm2d(c_out), nn.LeakyReLU(0.2, inplace=True))


def _up(c_in, c_out):
    return nn.Sequential(nn.ConvTranspose2d(c_in, c_out, 4, 2, 1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class Encoder(nn.Module):
    """64 -> 32 -> 16 -> 8 -> 4 spatial; outputs mean and log-variance per latent dim."""

    def __init__(self, latent_dim: int = 128):
        super().__init__()
        self.conv = nn.Sequential(_down(3, 32), _down(32, 64), _down(64, 128), _down(128, 256))
        self.fc_mu = nn.Linear(256 * 4 * 4, latent_dim)
        self.fc_logvar = nn.Linear(256 * 4 * 4, latent_dim)

    def forward(self, x):
        h = self.conv(x).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)


class Decoder(nn.Module):
    def __init__(self, latent_dim: int = 128):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 256 * 4 * 4)
        self.deconv = nn.Sequential(_up(256, 128), _up(128, 64), _up(64, 32),
                                    nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid())

    def forward(self, z):
        return self.deconv(self.fc(z).view(-1, 256, 4, 4))


class VAE(nn.Module):
    def __init__(self, latent_dim: int = 128):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)

    def encode(self, x):
        return self.encoder(x)

    @staticmethod
    def reparameterize(mu, logvar, eps=None):
        """z = mu + sigma * eps: the randomness is an input, so gradients reach mu and sigma."""
        if eps is None:
            eps = torch.randn_like(mu)
        return mu + torch.exp(0.5 * logvar) * eps

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


def kl_per_dim(mu, logvar):
    """KL(N(mu, sigma^2) || N(0,1)) for each latent dimension, shape (B, D)."""
    return -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())


def vae_loss(
    x_hat,
    x,
    mu,
    logvar,
    beta: float = 1.0,
    sigma2: float = 0.1,
    reconstruction_likelihood: str = "gaussian",
    laplace_scale: float = 1.0,
):
    """Return (total, recon, kl), each averaged over the batch only."""
    if reconstruction_likelihood == "gaussian":
        recon = (x_hat - x).pow(2).sum(dim=(1, 2, 3)) / (2.0 * sigma2)
    elif reconstruction_likelihood == "laplace":
        if laplace_scale <= 0:
            raise ValueError("laplace_scale must be positive")
        recon = (x_hat - x).abs().sum(dim=(1, 2, 3)) / laplace_scale
    elif reconstruction_likelihood == "mse":
        recon = (x_hat - x).pow(2).sum(dim=(1, 2, 3))
    else:
        raise ValueError(
            "reconstruction_likelihood must be 'gaussian', 'laplace', or 'mse'"
        )
    kl = kl_per_dim(mu, logvar).sum(dim=1)
    total = recon + beta * kl
    return total.mean(), recon.mean(), kl.mean()


def beta_at_step(step: int, beta: float, warmup: bool, warmup_steps: int) -> float:
    """Linear KL warm-up from 0 to beta over `warmup_steps`; constant beta if warm-up is off."""
    if not warmup:
        return beta
    return beta * min(1.0, step / max(1, warmup_steps))
