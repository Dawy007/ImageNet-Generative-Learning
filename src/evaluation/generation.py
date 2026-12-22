"""Measures for generated images: FID, classifier agreement and the copy check.

Generated and real images are uint8 NHWC arrays, so both sides have the same rounding.
"""
from __future__ import annotations

import tempfile

import numpy as np
import torch

from src.data.dataset import to_tensor


class _UInt8Images(torch.utils.data.Dataset):
    """torch-fidelity expects uint8 tensors with shape (3, H, W)."""

    def __init__(self, images: np.ndarray):
        self.images = images

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int) -> torch.Tensor:
        return torch.from_numpy(self.images[i]).permute(2, 0, 1).contiguous()


def fid_against_reference(sets: dict[str, np.ndarray], reference: np.ndarray, batch_size: int = 64,
                          cuda: bool | None = None) -> dict[str, float]:
    """FID of every image set against the same reference images, with torch-fidelity.

    The reference features are computed once and shared through a cache that is deleted
    afterwards, so a changed dataset can never reuse old features.
    """
    from torch_fidelity import calculate_metrics

    cuda = torch.cuda.is_available() if cuda is None else cuda
    result = {}
    with tempfile.TemporaryDirectory() as cache:
        for name, images in sets.items():
            metrics = calculate_metrics(
                input1=_UInt8Images(images), input2=_UInt8Images(reference),
                input2_cache_name="reference", cache_root=cache,
                fid=True, cuda=cuda, batch_size=batch_size, save_cpu_ram=True, verbose=False,
            )
            result[name] = float(metrics["frechet_inception_distance"])
    return result


@torch.no_grad()
def predict(classifier: torch.nn.Module, images: np.ndarray, device, batch_size: int = 256) -> np.ndarray:
    classifier.eval()
    return np.concatenate([
        classifier(to_tensor(images[i:i + batch_size], device)).argmax(1).cpu().numpy()
        for i in range(0, len(images), batch_size)
    ])


def agreement(predicted: np.ndarray, requested: np.ndarray, n_classes: int) -> tuple[float, list[float]]:
    """Share of images classified as the requested class: overall and for every class."""
    match = np.asarray(predicted) == np.asarray(requested)
    return float(match.mean()), [float(match[requested == c].mean()) for c in range(n_classes)]


def rmse(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Root-mean-square pixel distance of paired images, on the [0, 1] scale."""
    out = [np.sqrt(np.square((a[i:i + 256].astype(np.float32) - b[i:i + 256]) / 255).mean(axis=(1, 2, 3)))
           for i in range(0, len(a), 256)]
    return np.concatenate(out)


@torch.no_grad()
def nearest_images(queries: np.ndarray, reference: np.ndarray, device="cpu",
                   chunk: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """For every query, the index of its nearest reference image and their RMSE in [0, 1]."""
    q = to_tensor(queries).flatten(1)
    best = torch.full((len(q),), float("inf"))
    index = torch.zeros(len(q), dtype=torch.long)
    for r0 in range(0, len(reference), 4096):
        r = to_tensor(reference[r0:r0 + 4096], device).flatten(1)
        r_norm = r.square().sum(1)
        for q0 in range(0, len(q), chunk):
            block = q[q0:q0 + chunk].to(device)
            squared = block.square().sum(1, keepdim=True) + r_norm - 2 * block @ r.T
            value, position = squared.min(1)
            value, position = value.cpu(), position.cpu() + r0
            better = value < best[q0:q0 + chunk]
            best[q0:q0 + chunk] = torch.where(better, value, best[q0:q0 + chunk])
            index[q0:q0 + chunk] = torch.where(better, position, index[q0:q0 + chunk])
    index = index.numpy()
    return index, rmse(queries, reference[index])  # exact distance for the chosen pairs
