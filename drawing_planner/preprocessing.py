"""
Image preprocessing: convert a PIL image into a discrete (H×W) color-id grid
plus an (N×3) RGB palette.

Two paths:
  preprocess_from_simplified — for simplified images that are already
      flat-colour; uses NEAREST resize to preserve exact region boundaries.
  preprocess_raw_image       — for raw uploads; resizes with LANCZOS then
      quantizes to a manageable palette via PIL median-cut.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
from PIL import Image


def _rgb_to_ids(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert H×W×3 uint8 array to (color_grid H×W uint16, palette N×3 uint8).
    Uses packed-integer trick: maps each RGB triple to a 24-bit int for fast unique().
    """
    flat = arr.reshape(-1, 3).astype(np.int32)
    packed = (flat[:, 0] << 16) | (flat[:, 1] << 8) | flat[:, 2]
    unique_packed, inverse = np.unique(packed, return_inverse=True)

    palette_r = ((unique_packed >> 16) & 0xFF).astype(np.uint8)
    palette_g = ((unique_packed >> 8) & 0xFF).astype(np.uint8)
    palette_b = (unique_packed & 0xFF).astype(np.uint8)
    palette = np.column_stack([palette_r, palette_g, palette_b])

    H, W = arr.shape[:2]
    color_grid = inverse.reshape(H, W).astype(np.uint16)
    return color_grid, palette


def preprocess_from_simplified(
    simplified_pil: Image.Image,
    canvas_w: int,
    canvas_h: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract color-id grid from an already-quantized simplified image.
    NEAREST resize preserves the flat colour regions.
    Returns (color_grid H×W uint16, palette N×3 RGB uint8).
    """
    img = simplified_pil.convert("RGB")
    if (img.width, img.height) != (canvas_w, canvas_h):
        img = img.resize((canvas_w, canvas_h), Image.NEAREST)
    arr = np.array(img, dtype=np.uint8)
    return _rgb_to_ids(arr)


def preprocess_raw_image(
    pil_image: Image.Image,
    canvas_w: int,
    canvas_h: int,
    n_colors: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Resize and median-cut quantize a raw image.
    Returns (color_grid H×W uint16, palette N×3 RGB uint8).
    """
    n_colors = max(2, min(int(n_colors), 256))
    img = pil_image.convert("RGB")
    img = img.resize((canvas_w, canvas_h), Image.LANCZOS)

    quantized = img.quantize(colors=n_colors, method=Image.Quantize.MEDIANCUT, dither=0)
    quantized_rgb = quantized.convert("RGB")

    arr = np.array(quantized_rgb, dtype=np.uint8)
    return _rgb_to_ids(arr)
