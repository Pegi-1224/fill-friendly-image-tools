"""
Stage B: K-means colour quantisation.

Reduces the image to exactly *n_colors* representative colours and returns:
  - a label map (H, W) where each pixel holds its cluster index
  - a centres array (n_colors, 3) of BGR uint8 centroid values

The quantised image is NOT returned here; it is deferred so that the label
map can be cleaned up in Stage C first.  Reconstruct it any time with:
    ``simplified_bgr = centers[label_map]``
"""

import logging
from typing import Tuple

import cv2
import numpy as np

from .utils import validate_image_array, validate_label_map, log_array_stats

log = logging.getLogger(__name__)


def quantize_image(
    bgr: np.ndarray,
    n_colors: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Quantise *bgr* to *n_colors* using K-means++ clustering.

    Args:
        bgr:      BGR uint8 image (H, W, 3).
        n_colors: Number of colour clusters (4–32 recommended).

    Returns:
        label_map: (H, W) int32 array; value at each pixel is its cluster index.
        centers:   (n_colors, 3) uint8 BGR array of cluster centroids.

    Bugs fixed:
        - Added ``np.clip(..., 0, 255)`` before ``astype(np.uint8)``.  K-means
          floating-point accumulation can occasionally produce centroid values
          very slightly outside [0, 255].  Without clipping, ``astype(uint8)``
          wraps the value (e.g. 256 → 0), causing a centroid to flip to the
          wrong colour entirely.
    """
    validate_image_array(bgr, name="quantize_input")
    h, w = bgr.shape[:2]
    log.info("[B] quantize_image  n_colors=%d  input=%s", n_colors, bgr.shape)

    pixels = bgr.reshape(-1, 3).astype(np.float32)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    compactness, labels_raw, centers_f32 = cv2.kmeans(
        pixels,
        n_colors,
        None,
        criteria,
        attempts=5,
        flags=cv2.KMEANS_PP_CENTERS,
    )

    # cv2.kmeans returns labels as (N, 1) float32 centres.
    # Clip before casting: defensive guard against floating-point overshoot.
    centers = np.clip(np.round(centers_f32), 0, 255).astype(np.uint8)

    # labels_raw has shape (N, 1); flatten to (N,) then reshape to (H, W).
    label_map = labels_raw.flatten().astype(np.int32).reshape(h, w)

    log.debug(
        "[B] kmeans done  compactness=%.2f  centers.shape=%s",
        compactness, centers.shape,
    )
    log_array_stats(centers, "centers_bgr")
    validate_label_map(label_map, (h, w), n_colors, name="quantized_label_map")

    return label_map, centers
