"""
Connected-component analysis: find all colour regions in the color-id grid.
Each region becomes a RegionInfo with area, perimeter, compactness, etc.
Uses OpenCV connectedComponents (8-connectivity) so diagonal blobs stay joined.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class RegionInfo:
    region_id: int
    color_id: int
    mask: np.ndarray              # bool H×W — pixels that belong to this region
    area: int                     # pixel count
    perimeter: int                # boundary pixel count (4-connectivity)
    bbox: Tuple[int, int, int, int]  # row_min, col_min, row_max, col_max
    compactness: float            # 4π·area / perimeter²  (1.0 = perfect circle)
    centroid: Tuple[float, float]  # (row, col) center of mass


def _perimeter(mask: np.ndarray) -> int:
    """Count pixels that are in mask AND have at least one 4-neighbor outside mask."""
    padded = np.pad(mask.view(np.uint8), 1, mode="constant", constant_values=0)
    boundary = (
        (padded[1:-1, 1:-1] == 1)
        & (
            (padded[0:-2, 1:-1] == 0)
            | (padded[2:, 1:-1] == 0)
            | (padded[1:-1, 0:-2] == 0)
            | (padded[1:-1, 2:] == 0)
        )
    )
    return int(boundary.sum())


def find_regions(color_grid: np.ndarray) -> List[RegionInfo]:
    """Return a RegionInfo for every connected component in color_grid."""
    regions: List[RegionInfo] = []
    region_id = 0

    for cid in np.unique(color_grid):
        color_mask = (color_grid == cid).view(np.uint8) * 255
        n_labels, labeled = cv2.connectedComponents(color_mask, connectivity=8)

        for comp_idx in range(1, n_labels):
            comp_mask = labeled == comp_idx
            area = int(comp_mask.sum())
            if area == 0:
                continue

            perim = _perimeter(comp_mask)
            compactness = (
                min(1.0, 4 * np.pi * area / (perim ** 2)) if perim > 1 else 1.0
            )

            rows, cols = np.where(comp_mask)
            bbox = (int(rows.min()), int(cols.min()), int(rows.max()), int(cols.max()))
            centroid = (float(rows.mean()), float(cols.mean()))

            regions.append(
                RegionInfo(
                    region_id=region_id,
                    color_id=int(cid),
                    mask=comp_mask,
                    area=area,
                    perimeter=perim,
                    bbox=bbox,
                    compactness=compactness,
                    centroid=centroid,
                )
            )
            region_id += 1

    return regions
