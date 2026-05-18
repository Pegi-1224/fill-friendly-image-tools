"""
Shared brush rasterization utility.

Center-anchor convention (matches JSON output from scheduler.py):
  cx = column of the brush centre (0-indexed)
  cy = row    of the brush centre (0-indexed)

Used by simulator.py to paint stamps onto an RGB canvas.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def stamp_on_canvas(
    canvas: np.ndarray,
    brush_mask: np.ndarray,
    cx: int,
    cy: int,
    color: Tuple[int, int, int],
) -> None:
    """
    Paint *color* onto *canvas* at every True pixel of *brush_mask*,
    centred at column cx, row cy.  Clips silently at canvas boundaries.

    Parameters
    ----------
    canvas     : (H, W, 3) uint8 RGB array, modified in place.
    brush_mask : (bh, bw) bool array — True pixels are painted.
    cx         : brush centre column (0-indexed).
    cy         : brush centre row    (0-indexed).
    color      : (R, G, B) uint8 tuple.
    """
    H, W = canvas.shape[:2]
    bh, bw = brush_mask.shape

    r0 = cy - bh // 2
    c0 = cx - bw // 2
    r1 = r0 + bh
    c1 = c0 + bw

    cr0, cr1 = max(0, r0), min(H, r1)
    cc0, cc1 = max(0, c0), min(W, c1)
    if cr1 <= cr0 or cc1 <= cc0:
        return

    mr0 = cr0 - r0
    mc0 = cc0 - c0
    mr1 = mr0 + (cr1 - cr0)
    mc1 = mc0 + (cc1 - cc0)

    canvas[cr0:cr1, cc0:cc1][brush_mask[mr0:mr1, mc0:mc1]] = color


def brush_canvas_footprint(
    brush_mask: np.ndarray,
    cx: int,
    cy: int,
    H: int,
    W: int,
) -> Optional[Tuple[int, int, int, int, int, int, int, int]]:
    """
    Return the canvas and mask slice indices for a brush centred at (cx, cy),
    clipped to the canvas.  Returns None if the footprint is entirely outside.

    Returns (cr0, cr1, cc0, cc1, mr0, mr1, mc0, mc1).
    """
    bh, bw = brush_mask.shape
    r0 = cy - bh // 2
    c0 = cx - bw // 2
    r1 = r0 + bh
    c1 = c0 + bw
    cr0, cr1 = max(0, r0), min(H, r1)
    cc0, cc1 = max(0, c0), min(W, c1)
    if cr1 <= cr0 or cc1 <= cc0:
        return None
    mr0 = cr0 - r0
    mc0 = cc0 - c0
    mr1 = mr0 + (cr1 - cr0)
    mc1 = mc0 + (cc1 - cc0)
    return cr0, cr1, cc0, cc1, mr0, mr1, mc0, mc1
