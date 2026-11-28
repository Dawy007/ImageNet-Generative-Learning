"""Loading the subset into memory and basic helpers. Pixels are floats in [0, 1]
(NCHW), which is what the VAE expects and what makes reconstruction errors
comparable across runs."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Data:
    x_trainval: np.ndarray  # (N,64,64,3) uint8
    y_trainval: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    train_idx: np.ndarray
    val_idx: np.ndarray
    label10_idx: np.ndarray

    def split(self, name: str):
        """Return (x_uint8, y) for 'train' | 'val' | 'label10' | 'test'."""
        if name == "test":
            return self.x_test, self.y_test
        idx = {"train": self.train_idx, "val": self.val_idx, "label10": self.label10_idx}[name]
        return self.x_trainval[idx], self.y_trainval[idx]


def load_npz(path: str) -> Data:
    z = np.load(path)
    return Data(**{k: z[k] for k in Data.__dataclass_fields__})


def to_tensor(x_uint8: np.ndarray, device="cpu") -> torch.Tensor:
    """(N,H,W,3) uint8 -> (N,3,H,W) float32 in [0,1]."""
    t = torch.from_numpy(x_uint8).permute(0, 3, 1, 2).contiguous().float().div_(255.0)
    return t.to(device)


def batches(x: torch.Tensor, batch_size: int, shuffle: bool, generator: torch.Generator | None = None):
    """Yield batches from an in-memory tensor (no DataLoader needed at 64x64)."""
    n = x.shape[0]
    order = torch.randperm(n, generator=generator, device="cpu") if shuffle else torch.arange(n)
    for i in range(0, n, batch_size):
        yield x[order[i:i + batch_size].to(x.device)]


def train_channel_stats(x_uint8_train: np.ndarray):
    """Per-channel mean/std from TRAIN only (use these for classifiers; the VAE uses [0,1])."""
    a = x_uint8_train.astype(np.float32) / 255.0
    return a.mean(axis=(0, 1, 2)), a.std(axis=(0, 1, 2))
