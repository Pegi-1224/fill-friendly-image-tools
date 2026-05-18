"""
Brush mask definitions for the 5 built-in stamp brushes.
All masks are 2-D boolean numpy arrays.
BRUSH_ORDER lists brushes largest-to-smallest for greedy coverage priority.

Custom brushes can be created via parse_brush_mask().
classify_brush() assigns a size category ("small"/"medium"/"large") to any Brush.
"""
from __future__ import annotations

from typing import Dict, NamedTuple

import numpy as np


class Brush(NamedTuple):
    name: str
    mask: np.ndarray  # bool H×W
    size: int         # number of active pixels


def _mask(rows: list) -> np.ndarray:
    return np.array(rows, dtype=np.bool_)


# Brush 1 — single pixel (1×1)
_m_pixel = _mask([[1]])

# Brush 2 — cross 3×3  (5 px)
_m_cross3 = _mask([
    [0, 1, 0],
    [1, 1, 1],
    [0, 1, 0],
])

# Brush 3 — rounded diamond 7×7  (37 px)
_m_diamond7 = _mask([
    [0, 0, 1, 1, 1, 0, 0],
    [0, 1, 1, 1, 1, 1, 0],
    [1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1],
    [0, 1, 1, 1, 1, 1, 0],
    [0, 0, 1, 1, 1, 0, 0],
])

# Brush 4 — square 3×3  (9 px)
_m_square3 = np.ones((3, 3), dtype=np.bool_)

# Brush 5 — square 7×7  (49 px)
_m_square7 = np.ones((7, 7), dtype=np.bool_)


BRUSHES: Dict[str, Brush] = {
    "pixel":    Brush("pixel",    _m_pixel,    int(_m_pixel.sum())),
    "cross3":   Brush("cross3",   _m_cross3,   int(_m_cross3.sum())),
    "diamond7": Brush("diamond7", _m_diamond7, int(_m_diamond7.sum())),
    "square3":  Brush("square3",  _m_square3,  int(_m_square3.sum())),
    "square7":  Brush("square7",  _m_square7,  int(_m_square7.sum())),
}

# Greedy coverage order: try largest brush first
BRUSH_ORDER = ["square7", "diamond7", "square3", "cross3", "pixel"]

# Fixed size categories for the five built-in brushes.
BRUSH_CATEGORY: Dict[str, str] = {
    "pixel":    "small",
    "cross3":   "medium",
    "square3":  "medium",
    "diamond7": "large",
    "square7":  "large",
}


def classify_brush(brush: Brush) -> str:
    """
    Return the size category of any Brush based on its active pixel count.
    Built-in brushes use BRUSH_CATEGORY; custom brushes are auto-classified:
      size == 1  → "small"
      2–15       → "medium"
      > 15       → "large"
    """
    known = BRUSH_CATEGORY.get(brush.name)
    if known is not None:
        return known
    if brush.size <= 1:
        return "small"
    if brush.size <= 15:
        return "medium"
    return "large"


def parse_brush_mask(name: str, mask_str: str) -> Brush:
    """
    Parse a 0/1 text mask into a Brush.

    Each row is a line of '0' and '1' characters (whitespace stripped).
    Blank lines are ignored.  All non-blank rows must have the same width.

    Example mask_str for a cross:
        010
        111
        010

    Raises ValueError on bad input.
    """
    rows: list = []
    for line in mask_str.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        if not all(c in "01" for c in line):
            raise ValueError(f"Mask row contains invalid characters: {line!r}")
        rows.append([int(c) for c in line])
    if not rows:
        raise ValueError("Empty mask — no rows found")
    width = len(rows[0])
    if any(len(r) != width for r in rows):
        raise ValueError("Mask rows have inconsistent widths")
    mask = np.array(rows, dtype=np.bool_)
    return Brush(name=name, mask=mask, size=int(mask.sum()))
