"""
Stage F: Colour palette swatch strip.

Visualises the retained cluster centroids as a horizontal row of equal-width
colour swatches so the user can see exactly which colours the simplified image
uses.
"""

import logging

import numpy as np

from .utils import log_array_stats

log = logging.getLogger(__name__)


def create_palette(
    centers_bgr: np.ndarray,
    swatch_h: int = 64,
    swatch_w: int = 64,
) -> np.ndarray:
    """
    Build a horizontal swatch strip from the cluster centroids.

    Args:
        centers_bgr: (n_colors, 3) BGR uint8 centroid array.
        swatch_h:    Height of each swatch in pixels.
        swatch_w:    Width of each swatch in pixels.

    Returns:
        (swatch_h, swatch_w * n_colors, 3) BGR uint8 palette image.

    Note:
        ``centers_bgr[i]`` is a 1-D array of shape (3,).  Assigning it to a
        2-D swatch slice relies on NumPy broadcasting:  (3,) → (swatch_h, swatch_w, 3).
        Every pixel in the swatch receives the same [B, G, R] values.
    """
    n = len(centers_bgr)
    if n == 0:
        raise ValueError("[palette] centers_bgr is empty")

    log.info("[I] create_palette  n_colors=%d  swatch=%dx%d", n, swatch_w, swatch_h)

    palette = np.zeros((swatch_h, swatch_w * n, 3), dtype=np.uint8)
    for i, color in enumerate(centers_bgr):
        palette[:, i * swatch_w : (i + 1) * swatch_w] = color

    log_array_stats(palette, "palette_bgr")
    return palette


def create_palette_grid(
    centers_bgr: np.ndarray,
    swatch_size: int = 40,
    max_cols: int = 16,
) -> np.ndarray:
    """
    Build a compact grid of colour swatches, wrapping after *max_cols* columns.

    Keeps the preview image browser-safe regardless of colour count: at most
    ``max_cols * swatch_size`` pixels wide with as many rows as needed.

    Args:
        centers_bgr: (n_colors, 3) BGR uint8 colour array.
        swatch_size: Width and height of each square swatch in pixels.
        max_cols:    Swatches per row before wrapping.

    Returns:
        (n_rows * swatch_size, n_cols * swatch_size, 3) BGR uint8 grid image.
    """
    n = len(centers_bgr)
    if n == 0:
        raise ValueError("[palette] centers_bgr is empty")

    n_cols = min(n, max_cols)
    n_rows = (n + max_cols - 1) // max_cols

    grid = np.zeros((n_rows * swatch_size, n_cols * swatch_size, 3), dtype=np.uint8)
    for i, color in enumerate(centers_bgr):
        row, col = divmod(i, max_cols)
        r0, r1 = row * swatch_size, (row + 1) * swatch_size
        c0, c1 = col * swatch_size, (col + 1) * swatch_size
        grid[r0:r1, c0:c1] = color

    log.info("[I] create_palette_grid  n_colors=%d  grid_cols=%d  grid_rows=%d  swatch=%dpx",
             n, n_cols, n_rows, swatch_size)
    return grid
