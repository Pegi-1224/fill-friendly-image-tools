"""
Stage E: Outline-over-colour overlay.

Composites the black boundary pixels from Stage D on top of the simplified
colour image so the user can see colour regions and their boundaries together.
"""

import logging

import numpy as np

from .utils import validate_image_array, log_array_stats

log = logging.getLogger(__name__)


def create_overlay(
    simplified_bgr: np.ndarray,
    outline_gray: np.ndarray,
) -> np.ndarray:
    """
    Draw the outline boundaries (black) on top of the simplified colour image.

    Args:
        simplified_bgr: (H, W, 3) BGR uint8 simplified image from Stage C.
        outline_gray:   (H, W) uint8 outline — 0 = boundary, 255 = interior.

    Returns:
        (H, W, 3) BGR uint8 overlay image.
    """
    validate_image_array(simplified_bgr, name="overlay_simplified_input")

    if outline_gray.ndim != 2:
        raise ValueError(
            f"[overlay] outline_gray must be 2D, got shape {outline_gray.shape}"
        )
    if outline_gray.shape != simplified_bgr.shape[:2]:
        raise ValueError(
            f"[overlay] shape mismatch — simplified: {simplified_bgr.shape[:2]}, "
            f"outline: {outline_gray.shape}"
        )

    log.info("[H] create_overlay  shape=%s", simplified_bgr.shape)

    overlay = simplified_bgr.copy()
    overlay[outline_gray == 0] = [0, 0, 0]

    log_array_stats(overlay, "overlay_bgr")
    return overlay
