"""
Stage D: Region-boundary outline extraction.

Derives a crisp boundary map directly from the cleaned label map rather than
from raw pixel edges.  This guarantees that every outline boundary corresponds
exactly to a fill-region boundary in the simplified image.

Output convention:
    255 = interior pixel (white)
      0 = boundary pixel (black)
"""

import logging

import cv2
import numpy as np

from .utils import log_array_stats

log = logging.getLogger(__name__)


def extract_outline(label_map: np.ndarray, thickness: int = 1) -> np.ndarray:
    """
    Mark every pixel that has at least one differently-labelled neighbour.

    Strategy:
        - Compare each pixel with its right neighbour (horizontal boundaries).
        - Compare each pixel with its lower neighbour (vertical boundaries).
        - Mark both pixels of each differing pair as boundary (0).
        - Optionally dilate the boundary pixels for thicker lines.

    This avoids edge-wrapping artefacts by only comparing within the image
    bounds (no ``np.roll`` which would create false boundaries at the edges).

    Args:
        label_map: (H, W) int32 cleaned label array from Stage C.
        thickness: Outline stroke width in pixels (1 = hairline, up to 5).

    Returns:
        (H, W) uint8 array — 255 interior, 0 boundaries.
    """
    log.info(
        "[G] extract_outline  thickness=%d  label_map=%s",
        thickness, label_map.shape,
    )

    outline = np.full(label_map.shape, 255, dtype=np.uint8)

    # ── Horizontal boundaries ──────────────────────────────────────────────────
    # diff_h[y, x] is True when pixel (y,x) and its right neighbour (y,x+1) differ.
    diff_h = label_map[:, :-1] != label_map[:, 1:]
    outline[:, :-1][diff_h] = 0   # left pixel of differing pair
    outline[:, 1:][diff_h] = 0    # right pixel of differing pair

    # ── Vertical boundaries ────────────────────────────────────────────────────
    # diff_v[y, x] is True when pixel (y,x) and its lower neighbour (y+1,x) differ.
    diff_v = label_map[:-1, :] != label_map[1:, :]
    outline[:-1, :][diff_v] = 0   # upper pixel of differing pair
    outline[1:, :][diff_v] = 0    # lower pixel of differing pair

    # ── Optional thickening ────────────────────────────────────────────────────
    if thickness > 1:
        kernel = np.ones((thickness, thickness), np.uint8)
        # Dilate the inverted image (boundary=255) then re-invert
        outline = 255 - cv2.dilate(255 - outline, kernel)

    log_array_stats(outline, "outline_gray")
    boundary_px = int((outline == 0).sum())
    log.debug(
        "[G] boundary pixels: %d  (%.2f%% of image)",
        boundary_px, 100.0 * boundary_px / outline.size,
    )
    return outline
