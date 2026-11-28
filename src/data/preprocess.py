"""Image preprocessing: any ImageNet file -> 64x64 RGB uint8.

Documented choice (put this in the report):
  1. open with Pillow and convert to RGB (handles grayscale, CMYK, palette, RGBA);
  2. resize the SHORT side to 64 with the box filter (the filter Chrabaszcz et al.
     found best for downsampled ImageNet), keeping the aspect ratio;
  3. centre-crop to 64x64.
No random element, so running it twice gives identical bytes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

SIZE = 64


@dataclass
class LoadInfo:
    original_mode: str
    converted: bool  # True if the file was not already RGB


def resize_short_side_center_crop(img: Image.Image, size: int = SIZE) -> Image.Image:
    w, h = img.size
    if w <= 0 or h <= 0:
        raise ValueError("empty image")
    scale = size / min(w, h)
    new_w = max(size, int(round(w * scale)))
    new_h = max(size, int(round(h * scale)))
    img = img.resize((new_w, new_h), resample=Image.BOX)
    left = (new_w - size) // 2
    top = (new_h - size) // 2
    return img.crop((left, top, left + size, top + size))


def load_and_resize(path, size: int = SIZE) -> tuple[np.ndarray, LoadInfo]:
    """Return a (size, size, 3) uint8 array and info about the conversion.

    Raises on unreadable files; the caller logs them as rejected.
    """
    with Image.open(path) as img:
        img.load()  # force decode so corrupt files fail here
        mode = img.mode
        rgb = img.convert("RGB")
        out = resize_short_side_center_crop(rgb, size)
    arr = np.asarray(out, dtype=np.uint8)
    assert arr.shape == (size, size, 3), arr.shape
    return arr, LoadInfo(original_mode=mode, converted=(mode != "RGB"))
