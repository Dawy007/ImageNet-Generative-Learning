"""From-scratch EfficientNet-style (MBConv) image classifier for 64x64 RGB images.

Built strictly from scratch (random initialization, no pretrained weights) using
inverted-residual MBConv blocks: 1x1 expansion -> 3x3 depthwise separable
convolution -> 1x1 linear projection, with residual skip connections when input
and output dimensions match (Milestone 2 Autoencoder Slides 8-10).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MBConvBlock(nn.Module):
    """Inverted residual block with depthwise separable 3x3 convolution."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        expand_ratio: int = 4,
    ) -> None:
        super().__init__()
        self.use_skip = stride == 1 and in_channels == out_channels
        hidden_dim = in_channels * expand_ratio

        layers: list[nn.Module] = []
        # 1. Pointwise 1x1 expansion (skipped when expand_ratio == 1)
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
            ])

        # 2. Depthwise 3x3 convolution (one spatial filter per channel, no cross-channel mixing)
        layers.extend([
            nn.Conv2d(
                hidden_dim,
                hidden_dim,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=hidden_dim,
                bias=False,
            ),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
        ])

        # 3. Pointwise 1x1 linear projection back to out_channels (no ReLU on bottleneck)
        layers.extend([
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        ])
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self.use_skip:
            return x + out
        return out


class EfficientNet64(nn.Module):
    """Compact MBConv-based efficient convolutional classifier tailored to 64x64 images (~0.9M params)."""

    input_size = 64

    def __init__(self, num_classes: int = 10, dropout: float = 0.2) -> None:
        super().__init__()
        # Stem keeps full 64x64 resolution so fine details are preserved early
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
        )

        # Five MBConv stages gradually downsampling 64 -> 32 -> 16 -> 8 -> 4
        self.stages = nn.Sequential(
            # Stage 1: 64x64, 32 -> 24
            MBConvBlock(32, 24, stride=1, expand_ratio=1),
            # Stage 2: 32x32, 24 -> 32
            MBConvBlock(24, 32, stride=2, expand_ratio=4),
            MBConvBlock(32, 32, stride=1, expand_ratio=4),
            # Stage 3: 16x16, 32 -> 64
            MBConvBlock(32, 64, stride=2, expand_ratio=4),
            MBConvBlock(64, 64, stride=1, expand_ratio=4),
            MBConvBlock(64, 64, stride=1, expand_ratio=4),
            # Stage 4: 8x8, 64 -> 96
            MBConvBlock(64, 96, stride=2, expand_ratio=6),
            MBConvBlock(96, 96, stride=1, expand_ratio=6),
            MBConvBlock(96, 96, stride=1, expand_ratio=6),
            # Stage 5: 4x4, 96 -> 160
            MBConvBlock(96, 160, stride=2, expand_ratio=6),
            MBConvBlock(160, 160, stride=1, expand_ratio=6),
        )

        # Classification head: 1x1 conv -> global average pooling -> dropout -> linear
        self.head_conv = nn.Sequential(
            nn.Conv2d(160, 320, kernel_size=1, bias=False),
            nn.BatchNorm2d(320),
            nn.ReLU6(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=float(dropout))
        self.classifier = nn.Linear(320, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.01)
                nn.init.zeros_(m.bias)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.stem(images)
        x = self.stages(x)
        x = self.head_conv(x)
        x = self.pool(x).flatten(1)
        x = self.dropout(x)
        return self.classifier(x)
