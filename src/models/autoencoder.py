"""Plain convolutional autoencoder for 64x64 RGB pictures in [0, 1].

Written from scratch (no pretrained weights). It follows the design of the milestone
slides: three convolutions with stride 2 shrink the grid 64 -> 32 -> 16 -> 8 while the
channels grow 3 -> 32 -> 64 -> 128; the 8 x 8 x 128 = 8,192 numbers are flattened and
a dense layer squeezes them into the latent vector. The decoder is the mirror image:
a dense layer back to 8,192 numbers, then three transposed convolutions that double
the grid again and end in a sigmoid, so every rebuilt pixel lies in [0, 1].

With latent_dim = 64 the network has 1,243,203 trainable parameters.

Unlike the VAE in src/models/vae.py there is ONE output per picture (a single exact
point in latent space), no mean/log-variance pair, no sampling and no KL term. The
loss is only the reconstruction error.
"""
from __future__ import annotations

import torch
import torch.nn as nn

CHANNELS = (32, 64, 128)  # channels after each stride-2 convolution
GRID = 8                  # side of the grid after the encoder: 64 / 2 / 2 / 2


class Encoder(nn.Module):
    """picture (B, 3, 64, 64) -> latent vector (B, latent_dim)."""

    def __init__(self, latent_dim: int = 64, input_channels: int = 3):
        super().__init__()
        c1, c2, c3 = CHANNELS
        self.conv = nn.Sequential(
            nn.Conv2d(input_channels, c1, kernel_size=3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1), nn.ReLU(inplace=True),
        )
        self.fc = nn.Linear(c3 * GRID * GRID, latent_dim)  # no activation: the latent is free

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(x).flatten(1))


class Decoder(nn.Module):
    """latent vector (B, latent_dim) -> rebuilt picture (B, 3, 64, 64) in [0, 1]."""

    def __init__(self, latent_dim: int = 64, output_channels: int = 3):
        super().__init__()
        c1, c2, c3 = CHANNELS
        self.fc = nn.Linear(latent_dim, c3 * GRID * GRID)
        self.deconv = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c3, c2, kernel_size=3, stride=2, padding=1, output_padding=1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c2, c1, kernel_size=3, stride=2, padding=1, output_padding=1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c1, output_channels, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.deconv(self.fc(z).view(-1, CHANNELS[-1], GRID, GRID))


class Autoencoder(nn.Module):
    def __init__(self, latent_dim: int = 64, input_channels: int = 3):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = Encoder(latent_dim, input_channels)
        self.decoder = Decoder(latent_dim, input_channels)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))


def reconstruction_error(x_hat: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Mean squared error per pixel: the mean over every number of the picture batch.

    Both tensors hold values in [0, 1]. This is the one measure used to train and to
    compare all runs. The target x is always the CLEAN picture.
    """
    return (x_hat - x).pow(2).mean()


def add_noise(x: torch.Tensor, noise_std: float, generator: torch.Generator | None = None) -> torch.Tensor:
    """Denoising input: add Gaussian noise and clip back to [0, 1].

    The noise goes into the INPUT only. The caller keeps the clean x as the target.
    """
    noise = torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype)
    return (x + noise_std * noise).clamp_(0.0, 1.0)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
