"""
Stage B: SLIC superpixel generation.

Splits the smoothed image into many small, spatially coherent colour regions
before K-means clustering.  Clustering region descriptors (mean LAB colour)
rather than raw pixels produces larger, cleaner fill blocks in the output.

Dependency: scikit-image  (pip install scikit-image)
"""

import logging

import cv2
import numpy as np
from skimage.segmentation import slic

from .utils import validate_image_array

log = logging.getLogger(__name__)

# Spatial-vs-colour trade-off for SLIC.
# Higher = more uniform grid; lower = follows colour boundaries more closely.
_SLIC_COMPACTNESS: float = 10.0


def generate_superpixels(
    bgr: np.ndarray,
    n_segments: int = 400,
    compactness: float = _SLIC_COMPACTNESS,
) -> np.ndarray:
    """
    Generate SLIC superpixels from a BGR uint8 image.

    SLIC assigns each pixel to a nearby cluster that is compact in both
    colour and spatial space.  ``enforce_connectivity=True`` guarantees every
    superpixel is a single connected component.  Colour distances are measured
    in LAB space (``convert2lab=True``) for perceptual uniformity.

    Args:
        bgr:        (H, W, 3) BGR uint8 smoothed image from Stage A.
        n_segments: Target number of superpixels.  The actual count may differ
                    slightly because of connectivity enforcement.  More segments
                    = finer granularity at higher CPU cost.
        compactness: Spatial-vs-colour trade-off.  Lower → follows colour
                    boundaries more closely.  Higher → more regular grid.

    Returns:
        (H, W) int32 label array with values 0 … n_actual-1.
    """
    validate_image_array(bgr, name="superpixel_input")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    log.info(
        "[B] SLIC  n_segments=%d  compactness=%.1f  input=%s",
        n_segments, compactness, bgr.shape,
    )

    sp_labels = slic(
        rgb,
        n_segments=n_segments,
        compactness=compactness,
        sigma=1.0,
        enforce_connectivity=True,
        convert2lab=True,
        start_label=0,
        channel_axis=2,
    )

    n_actual = int(sp_labels.max()) + 1
    log.info("[B] Superpixels done  actual=%d  target=%d", n_actual, n_segments)
    return sp_labels.astype(np.int32)
