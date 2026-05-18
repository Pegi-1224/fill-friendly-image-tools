"""
Stages C, D, F: region feature extraction, K-means clustering,
label-map construction, and colour-strategy application.

Stage C — Region-based K-means
    Compute the mean LAB colour for each superpixel (the feature vector), then
    run K-means on those feature vectors.  This clusters regions, not pixels,
    so perceptually similar areas of the image get assigned the same final colour
    even when they are spatially separated.

Stage D — Label map construction
    Map each superpixel's cluster assignment back to a (H, W) pixel label map
    using a lookup table so the operation is O(H*W) regardless of region count.

Stage F — Colour strategy (apply_color_strategy)
    After region cleanup (Stage E) the final label map is fixed.  This stage
    assigns one display colour per final region and renders the simplified image.

    Architecture contract
    ---------------------
    apply_color_strategy is split into two strictly-ordered steps:

    Step 1 — Colour estimation
        For each label L in the FINAL label map, select all pixels whose label
        equals L and compute one representative BGR colour (mean or mode).
        The mask ``final_label_map == L`` is the only geometry input.
        No re-segmentation, no region splitting, no boundary changes.

    Step 2 — Mask-based rendering
        Render the simplified image as:
            for L in valid_labels:
                simplified_bgr[final_label_map == L] = region_colour[L]
        This guarantees:
          * Every pixel is filled exactly once.
          * No pixel is coloured outside its assigned region.
          * Both mean and mode produce identical region boundaries;
            only the colour values differ.

    mean strategy
        Per-channel mean of all BGR pixels in the region, rounded and clipped
        to [0, 255].  Smooth, averaged fill blocks.

    mode strategy
        Quantise pixels to 16 levels per channel (step = 16) to locate the
        dominant colour bin.  Return the non-quantised mean of pixels in that
        bin so that two adjacent regions which happen to share a dominant bin
        still receive distinct colours.  Poster-like, vivid fill blocks.
"""

from __future__ import annotations

import logging
from typing import Tuple

import cv2
import numpy as np

log = logging.getLogger(__name__)


# ── Stage C: region features + K-means ───────────────────────────────────────

def compute_region_features(
    bgr: np.ndarray,
    sp_labels: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the mean LAB colour for every superpixel region.

    LAB is used because Euclidean distances in LAB space correspond more
    closely to human colour perception than BGR or RGB distances.

    Args:
        bgr:       (H, W, 3) BGR uint8 smoothed image from Stage A.
        sp_labels: (H, W) int32 superpixel label map from Stage B.

    Returns:
        features:   (n_regions, 3) float32 mean LAB per region.
        region_ids: (n_regions,) int32 sorted unique superpixel IDs.
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    region_ids = np.unique(sp_labels).astype(np.int32)
    n_regions = len(region_ids)

    features = np.empty((n_regions, 3), dtype=np.float32)
    for i, rid in enumerate(region_ids):
        features[i] = lab[sp_labels == rid].mean(axis=0)

    log.info("[C] Region features computed  n_regions=%d", n_regions)
    log.debug("[C] features  shape=%s  min=%.1f  max=%.1f",
              features.shape, float(features.min()), float(features.max()))
    return features, region_ids


def cluster_regions(
    features: np.ndarray,
    n_colors: int,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    K-means cluster superpixel regions by their LAB colour features.

    Uses cv2.kmeans with k-means++ initialisation (KMEANS_PP_CENTERS) and
    10 independent restarts so the result is stable across runs.

    Args:
        features:  (n_regions, 3) float32 feature matrix from compute_region_features.
        n_colors:  Number of desired colour clusters.

    Returns:
        assignments: (n_regions,) int32 cluster index per region.
        centers_lab: (k, 3) float32 cluster centroids in LAB space.
        k:           Actual cluster count used (= min(n_colors, n_regions)).
    """
    k = min(n_colors, len(features))
    if k < n_colors:
        log.warning(
            "[C] Fewer regions (%d) than requested colours (%d) -- using k=%d",
            len(features), n_colors, k,
        )

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    _, labels_raw, centers = cv2.kmeans(
        features,
        k,
        None,
        criteria,
        10,
        cv2.KMEANS_PP_CENTERS,
    )

    assignments = labels_raw.flatten().astype(np.int32)
    log.info("[C] K-means done  k=%d  restarts=10", k)
    return assignments, centers, k


# ── Stage D: pixel label map ──────────────────────────────────────────────────

def build_label_map(
    sp_labels: np.ndarray,
    region_ids: np.ndarray,
    assignments: np.ndarray,
) -> np.ndarray:
    """
    Build a (H, W) pixel label map by propagating superpixel cluster assignments.

    Uses a flat lookup table (LUT) indexed by superpixel ID: faster than
    iterating over each pixel because only one numpy fancy-index is needed.

    Args:
        sp_labels:   (H, W) int32 superpixel label map from Stage B.
        region_ids:  (n_regions,) sorted unique superpixel IDs.
        assignments: (n_regions,) cluster index per superpixel (from Stage C).

    Returns:
        (H, W) int32 label map with values in 0 ... k-1.
    """
    max_sp_id = int(sp_labels.max())
    lut = np.zeros(max_sp_id + 1, dtype=np.int32)
    for i, rid in enumerate(region_ids):
        lut[rid] = assignments[i]

    label_map = lut[sp_labels]
    n_active = int(np.unique(label_map).size)
    log.info("[D] Label map built  shape=%s  active_labels=%d", label_map.shape, n_active)
    return label_map.astype(np.int32)


# ── Stage F: colour strategy ──────────────────────────────────────────────────

def apply_color_strategy(
    bgr: np.ndarray,
    final_label_map: np.ndarray,
    n_labels: int,
    strategy: str = "mean",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Stage F: assign one display colour per final region and render.

    Two strictly-separated steps — colour estimation never touches geometry:

    Step 1 — Colour estimation
        For each label L in *final_label_map*, compute a representative BGR
        colour using only pixels where ``final_label_map == L``.  This mask
        is the sole geometry input; no re-segmentation occurs.

        mean  : per-channel mean of the region's pixels.
        mode  : find the dominant bin (step=16 quantisation per channel),
                then return the non-quantised per-channel mean of pixels
                in that bin.  Using the bin mean rather than the bin centre
                prevents two adjacent regions that share a dominant bin from
                receiving identical colours, which would make their shared
                boundary invisible in the simplified image.

    Step 2 — Mask-based rendering
        Build a colour LUT indexed by label, then render:
            simplified_bgr = lut[final_label_map]
        Equivalent to the explicit mask loop:
            for L in valid_labels:
                simplified_bgr[final_label_map == L] = region_colour[L]
        Guarantees full fill coverage and no cross-region colour leakage.
        The rendered image has the same region geometry regardless of strategy.

    Args:
        bgr:             (H, W, 3) BGR uint8 smoothed source image (Stage A).
        final_label_map: (H, W) int32 authoritative label map (Stage E output).
                         Read-only here; values must be in [0, n_labels-1].
        n_labels:        Number of valid label slots (max label + 1).
        strategy:        "mean" or "mode".

    Returns:
        simplified_bgr: (H, W, 3) BGR uint8.  Every pixel filled by its
                        region colour; geometry identical for all strategies.
        palette_colors: (k, 3) BGR uint8, one entry per label present in
                        final_label_map (k <= n_labels), in ascending label order.
    """
    if strategy not in ("mean", "mode"):
        log.warning("[F] Unknown strategy %r -- falling back to 'mean'", strategy)
        strategy = "mean"

    valid_labels = np.unique(final_label_map)
    n_valid = len(valid_labels)

    log.info(
        "[F] Step 1 -- colour estimation  strategy=%r  final_regions=%d",
        strategy, n_valid,
    )

    # ── Step 1: one colour per final region ───────────────────────────────────
    # region_colour[L] = BGR uint8 colour for all pixels with label L.
    # Geometry comes exclusively from the mask (final_label_map == L).

    region_colour: dict[int, np.ndarray] = {}

    if strategy == "mode":
        _STEP = 16  # 16 quantisation levels per channel (256 / 16)
        for label_id in valid_labels:
            pixels = bgr[final_label_map == label_id]    # (N, 3) uint8
            # Quantise to find the dominant colour bin
            q = (pixels.astype(np.int32) // _STEP * _STEP).clip(0, 255).astype(np.uint8)
            unique_q, counts = np.unique(q, axis=0, return_counts=True)
            dominant_bin = unique_q[counts.argmax()]     # (3,) quantised bin
            # Non-quantised mean of pixels in that bin preserves distinctiveness
            # between adjacent regions that share the same dominant bin.
            in_bin = np.all(q == dominant_bin, axis=1)
            region_colour[int(label_id)] = (
                np.clip(pixels[in_bin].mean(axis=0).round(), 0, 255).astype(np.uint8)
            )
            log.debug(
                "[F]   mode label=%d  pixels=%d  bin=%s  colour=%s",
                label_id, len(pixels), dominant_bin, region_colour[int(label_id)],
            )
    else:  # "mean"
        for label_id in valid_labels:
            pixels = bgr[final_label_map == label_id]    # (N, 3) uint8
            region_colour[int(label_id)] = (
                np.clip(pixels.mean(axis=0).round(), 0, 255).astype(np.uint8)
            )
            log.debug(
                "[F]   mean label=%d  pixels=%d  colour=%s",
                label_id, len(pixels), region_colour[int(label_id)],
            )

    log.info(
        "[F] Step 2 -- mask-based rendering  "
        "geometry source: final_label_map (same map used by outline and overlay)",
    )

    # ── Step 2: render via LUT (equivalent to explicit mask-based fill) ───────
    # lut[final_label_map] assigns each pixel the colour of its region.
    # This is identical to:
    #   for L in valid_labels:  simplified_bgr[final_label_map == L] = region_colour[L]
    lut = np.zeros((n_labels, 3), dtype=np.uint8)
    for label_id, colour in region_colour.items():
        lut[label_id] = colour

    simplified_bgr = lut[final_label_map]   # (H, W, 3) uint8

    # ── Geometry validation (debug) ───────────────────────────────────────────
    if log.isEnabledFor(logging.DEBUG):
        faults = 0
        for label_id in valid_labels:
            expected = region_colour[int(label_id)]
            actual   = simplified_bgr[final_label_map == label_id]
            if not np.all(actual == expected):
                faults += 1
                log.error(
                    "[F] GEOMETRY FAULT label=%d: expected %s but %d/%d pixels differ",
                    label_id, expected,
                    int(np.any(actual != expected, axis=1).sum()), len(actual),
                )
        if faults == 0:
            log.debug("[F] Geometry OK -- all %d regions fully and exclusively filled", n_valid)

    palette_colors = np.array(
        [region_colour[int(L)] for L in valid_labels], dtype=np.uint8
    )
    log.info("[F] Done  simplified=%s  palette=%s",
             simplified_bgr.shape, palette_colors.shape)
    return simplified_bgr, palette_colors
