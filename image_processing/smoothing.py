"""
Stage A: Edge-preserving smoothing.

``cv2.pyrMeanShiftFiltering`` blurs colour regions while keeping hard
boundaries intact — exactly what is needed before colour quantisation.
Higher ``spatial_radius`` blends across more distance; higher ``color_radius``
merges more tonally similar colours.
"""

import logging

import cv2
import numpy as np

from .utils import validate_image_array, log_array_stats

log = logging.getLogger(__name__)


def smooth_image(
    bgr: np.ndarray,
    spatial_radius: int = 10,
    color_radius: int = 20,
    iterations: int = 1,
) -> np.ndarray:
    """
    Apply edge-preserving mean-shift filtering to *bgr*.

    Args:
        bgr:            BGR uint8 image (H, W, 3).
        spatial_radius: Spatial window radius (``sp``).  Larger = more distance blending.
        color_radius:   Colour window radius (``sr``).  Larger = merges more distinct colours.
        iterations:     Number of successive filter passes (1 is usually sufficient).

    Returns:
        Smoothed BGR uint8 array with the same shape as *bgr*.

    Note:
        ``pyrMeanShiftFiltering`` is CPU-bound and slow on images larger than
        ~1 MP at high radius settings.  Consider down-scaling before calling
        if performance is an issue.
    """
    validate_image_array(bgr, name="smooth_input")
    log.info(
        "[A] smooth_image  sp=%d  sr=%d  iterations=%d  input=%s",
        spatial_radius, color_radius, iterations, bgr.shape,
    )

    result = bgr.copy()
    for i in range(iterations):
        result = cv2.pyrMeanShiftFiltering(result, sp=spatial_radius, sr=color_radius)
        log.debug("[A] smoothing pass %d/%d complete", i + 1, iterations)

    validate_image_array(result, name="smooth_output")
    log_array_stats(result, "smoothed_bgr")
    return result
