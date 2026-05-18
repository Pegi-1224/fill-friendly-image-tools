"""
Stage C: Small connected-region merging.

After quantisation many tiny isolated fragments remain within each colour
cluster.  This stage iteratively absorbs components smaller than *min_size*
pixels into whichever neighbouring label occupies the most border pixels.
Multiple passes are run until no more small components remain or *max_passes*
is reached.
"""

import logging

import cv2
import numpy as np

from .utils import validate_label_map, log_array_stats

log = logging.getLogger(__name__)

_DILATE_KERNEL = np.ones((3, 3), np.uint8)


def merge_small_regions(
    label_map: np.ndarray,
    n_labels: int,
    min_size: int,
    max_passes: int = 10,
) -> np.ndarray:
    """
    Replace connected components smaller than *min_size* with the most-common
    neighbouring label, iterating until stable.

    Args:
        label_map:  (H, W) int32 label array from Stage B.
        n_labels:   Total number of label indices (= n_colors from Stage B).
        min_size:   Area threshold in pixels; components below this are merged.
        max_passes: Safety cap on iteration count.

    Returns:
        Cleaned (H, W) int32 label array.

    Bug fixed:
        ``np.bincount`` requires a non-negative integer array.  The label map is
        int32, which is accepted on most platforms, but passing it as int64 is
        explicit and avoids edge-case failures on platforms where int32 is not
        accepted.  Conversion is now done explicitly before the call.
    """
    h, w = label_map.shape
    validate_label_map(label_map, (h, w), n_labels, name="merge_input")
    log.info(
        "[E] merge_small_regions  n_labels=%d  min_size=%d  max_passes=%d",
        n_labels, min_size, max_passes,
    )

    label_map = label_map.copy().astype(np.int32)
    total_merged = 0

    for pass_idx in range(max_passes):
        merged_this_pass = 0

        for label_id in range(n_labels):
            binary = (label_map == label_id).astype(np.uint8)
            if not binary.any():
                continue  # label has been completely eliminated already

            n_comp, comp_map, stats, _ = cv2.connectedComponentsWithStats(
                binary, connectivity=8
            )

            for comp_id in range(1, n_comp):   # component 0 is always background
                area = int(stats[comp_id, cv2.CC_STAT_AREA])
                if area >= min_size:
                    continue

                comp_mask = comp_map == comp_id

                # Expand 1 pixel to discover which labels are adjacent
                dilated = cv2.dilate(
                    comp_mask.astype(np.uint8), _DILATE_KERNEL
                ).astype(bool)
                border = dilated & ~comp_mask

                neighbors = label_map[border]
                # Exclude the component's own label from replacement candidates
                neighbors = neighbors[neighbors != label_id]

                if neighbors.size == 0:
                    log.debug(
                        "[E]   label=%d comp_id=%d area=%d: isolated, skipping",
                        label_id, comp_id, area,
                    )
                    continue

                # Convert to int64 explicitly before np.bincount (bug fix)
                counts = np.bincount(
                    neighbors.astype(np.int64), minlength=n_labels
                )
                replacement = int(counts.argmax())

                log.debug(
                    "[E]   label=%d comp_id=%d area=%d → reassigned to label=%d",
                    label_id, comp_id, area, replacement,
                )
                label_map[comp_mask] = replacement
                merged_this_pass += 1

        total_merged += merged_this_pass
        log.debug(
            "[E] pass %d/%d — merged %d component(s) this pass",
            pass_idx + 1, max_passes, merged_this_pass,
        )

        if merged_this_pass == 0:
            log.debug("[E] converged after %d pass(es)", pass_idx + 1)
            break
    else:
        log.warning("[E] reached max_passes=%d without converging", max_passes)

    log.info("[E] done — total components merged: %d", total_merged)
    validate_label_map(label_map, (h, w), n_labels, name="merge_output")
    return label_map
