"""Classifier heads and encoders used by the Milestone 1 comparisons."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

from src.models.autoencoder import Encoder


class LatentProbe(nn.Module):
    """Linear probe or one-hidden-layer MLP over frozen autoencoder latent vectors."""

    def __init__(self, latent_dim: int, num_classes: int, hidden_dim: int | None = None):
        super().__init__()
        if hidden_dim is None:
            self.layers = nn.Linear(latent_dim, num_classes)
        else:
            self.layers = nn.Sequential(
                nn.Linear(latent_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, num_classes),
            )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features)


class EncoderClassifier(nn.Module):
    """Classification head over an encoder initialized from an autoencoder or from scratch."""

    def __init__(self, latent_dim: int, num_classes: int, encoder_state: dict | None = None):
        super().__init__()
        self.encoder = Encoder(latent_dim)
        if encoder_state is not None:
            self.encoder.load_state_dict(encoder_state)
        self.head = nn.Linear(latent_dim, num_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(images))


class PretrainedResNet18(nn.Module):
    """ImageNet-1k reference classifier evaluated at the pretrained 224px input size."""

    input_size = 224

    def __init__(self, num_classes: int):
        super().__init__()
        self.network = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.network.fc = nn.Linear(self.network.fc.in_features, num_classes)
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        images = F.interpolate(
            images, size=(self.input_size, self.input_size),
            mode="bilinear", align_corners=False,
        )
        return self.network((images - self.mean) / self.std)


def augment_images(images: torch.Tensor) -> torch.Tensor:
    """Shared horizontal-flip and color-jitter augmentation for image classifiers."""
    images = images.clone()
    batch = images.shape[0]
    flips = torch.rand(batch, device=images.device) < 0.5
    images[flips] = images[flips].flip(-1)

    brightness = 0.8 + 0.4 * torch.rand(batch, 1, 1, 1, device=images.device)
    contrast = 0.8 + 0.4 * torch.rand(batch, 1, 1, 1, device=images.device)
    saturation = 0.8 + 0.4 * torch.rand(batch, 1, 1, 1, device=images.device)
    mean = images.mean(dim=(2, 3), keepdim=True)
    images = (images - mean) * contrast + mean
    gray = images[:, :1] * 0.299 + images[:, 1:2] * 0.587 + images[:, 2:3] * 0.114
    images = (images - gray) * saturation + gray
    return (images * brightness).clamp_(0.0, 1.0)


def standardize_features(
    train_features: torch.Tensor,
    *other_features: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, ...]:
    """Standardize latent features using TRAIN mean and std only (no VAL/TEST leakage)."""
    mean = train_features.mean(dim=0, keepdim=True)
    std = train_features.std(dim=0, unbiased=False, keepdim=True).clamp_min(eps)
    outputs = [(train_features - mean) / std]
    for features in other_features:
        outputs.append((features - mean) / std)
    return tuple(outputs)
