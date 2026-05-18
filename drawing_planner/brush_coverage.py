"""
Greedy brush-coverage algorithm.

Scans region pixels in top-to-bottom, left-to-right order.
For each uncovered pixel, tries all brushes from largest to smallest
and places the one with the highest gain (most new target pixels covered).

allow_spill=False (always used): only placements whose active pixels all
fall within *spill_mask* are accepted.  When spill_mask=None it defaults
to coverage_mask, i.e. the brush must stay strictly within the coverage
target.  Pass spill_mask=full_region_mask to allow a brush to paint into
the region's interior while covering boundary pixels (useful in fill
strategy to let larger brushes span several boundary pixels at once).
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from .brushes import BRUSHES, BRUSH_ORDER


def _gain(
    remaining: np.ndarray,
    spill_mask: np.ndarray,
    brush_mask: np.ndarray,
    cy: int,
    cx: int,
    H: int,
    W: int,
) -> Tuple[int, bool]:
    """
    Compute coverage gain for a brush whose top-left corner is at (cy, cx).
    Returns (gain, valid):
      gain  = uncovered target-pixels the brush would paint.
      valid = False if the placement is entirely OOB or exits spill_mask.
    """
    bh, bw = brush_mask.shape
    r0 = max(0, cy);  r1 = min(H, cy + bh)
    c0 = max(0, cx);  c1 = min(W, cx + bw)
    if r0 >= r1 or c0 >= c1:
        return 0, False

    br0 = r0 - cy;  br1 = br0 + (r1 - r0)
    bc0 = c0 - cx;  bc1 = bc0 + (c1 - c0)
    bsub = brush_mask[br0:br1, bc0:bc1]

    gain = int((remaining[r0:r1, c0:c1] & bsub).sum())

    outside = bsub & ~spill_mask[r0:r1, c0:c1]
    if outside.any():
        return gain, False

    return gain, True


def _stamp(
    remaining: np.ndarray,
    brush_mask: np.ndarray,
    cy: int,
    cx: int,
    H: int,
    W: int,
) -> None:
    bh, bw = brush_mask.shape
    r0 = max(0, cy);  r1 = min(H, cy + bh)
    c0 = max(0, cx);  c1 = min(W, cx + bw)
    if r0 >= r1 or c0 >= c1:
        return
    br0 = r0 - cy;  br1 = br0 + (r1 - r0)
    bc0 = c0 - cx;  bc1 = bc0 + (c1 - c0)
    remaining[r0:r1, c0:c1] &= ~brush_mask[br0:br1, bc0:bc1]


def greedy_cover(
    coverage_mask: np.ndarray,
    H: int,
    W: int,
    spill_mask: Optional[np.ndarray] = None,
) -> List[Tuple[str, int, int]]:
    """
    Greedy stamp coverage for a pixel set.

    Parameters
    ----------
    coverage_mask : bool array (H, W) — pixels that must be covered.
    H, W          : canvas dimensions.
    spill_mask    : bool array (H, W) — pixels the brush is allowed to
                    paint.  Defaults to coverage_mask (strict: brush must
                    stay entirely within the coverage target).  Pass the
                    full region mask to allow inward spill when covering
                    the boundary sub-mask.

    Returns
    -------
    List of (brush_name, top_row, left_col) tuples.
    """
    _spill = spill_mask if spill_mask is not None else coverage_mask
    remaining: np.ndarray = coverage_mask.copy()
    actions: List[Tuple[str, int, int]] = []

    pix_rows, pix_cols = np.where(coverage_mask)

    for i in range(len(pix_rows)):
        py = int(pix_rows[i])
        px = int(pix_cols[i])

        if not remaining[py, px]:
            continue

        best_gain = 0
        best_name = "pixel"
        best_cy, best_cx = py, px

        for brush_name in BRUSH_ORDER:
            brush = BRUSHES[brush_name]
            bh, bw = brush.mask.shape
            cy = py - bh // 2
            cx = px - bw // 2

            g, valid = _gain(remaining, _spill, brush.mask, cy, cx, H, W)
            if valid and g > best_gain:
                best_gain = g
                best_name = brush_name
                best_cy, best_cx = cy, cx

        _stamp(remaining, BRUSHES[best_name].mask, best_cy, best_cx, H, W)
        actions.append((best_name, best_cy, best_cx))

    return actions
