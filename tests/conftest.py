"""Shared fixtures: a tiny fake 'ImageNet' on disk, including awkward files
(grayscale, CMYK, RGBA, non-square, corrupt), so the builder is tested without real data."""
import numpy as np
import pytest
from PIL import Image

WNIDS = ["n00000001", "n00000002", "n00000003"]
OTHER = "n99999999"
PER_CLASS = 30


def _save(path, mode, size, seed):
    rng = np.random.default_rng(seed)
    if mode == "L":
        arr = rng.integers(0, 256, size[::-1], dtype=np.uint8)
    elif mode == "CMYK":
        arr = rng.integers(0, 256, (*size[::-1], 4), dtype=np.uint8)
    elif mode == "RGBA":
        arr = rng.integers(0, 256, (*size[::-1], 4), dtype=np.uint8)
    else:
        arr = rng.integers(0, 256, (*size[::-1], 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode if mode != "RGBA" else "RGBA")
    if mode == "RGBA":
        img.save(path.with_suffix(".png"))  # JPEG cannot hold alpha
        path.with_suffix(".png").rename(path)  # keep the .JPEG name: reading is by content
    else:
        img.save(path, format="JPEG")


@pytest.fixture()
def fake_imagenet(tmp_path):
    train, val = tmp_path / "train", tmp_path / "val"
    val.mkdir(parents=True)
    modes = ["RGB", "L", "CMYK", "RGBA"]
    sizes = [(80, 64), (64, 100), (200, 150), (40, 40)]  # incl. one smaller than 64
    seed = 0
    for w in WNIDS:
        (train / w).mkdir(parents=True)
        for i in range(PER_CLASS):
            _save(train / w / f"{w}_{i:04d}.JPEG", modes[i % 4], sizes[i % 4], seed)
            seed += 1
    (train / WNIDS[0] / f"{WNIDS[0]}_9999.JPEG").write_bytes(b"this is not an image")  # corrupt
    val_wnids = []
    for i in range(1, 25):  # 8 per target class + 0 others for the first 24, then others
        w = WNIDS[(i - 1) % 3]
        val_wnids.append(w)
        _save(val / f"ILSVRC2012_val_{i:08d}.JPEG", modes[i % 4], sizes[i % 4], 1000 + i)
    for i in range(25, 31):
        val_wnids.append(OTHER)
        _save(val / f"ILSVRC2012_val_{i:08d}.JPEG", "RGB", (64, 64), 1000 + i)
    return train, val, val_wnids
