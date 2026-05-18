"""
Per-region strategy selection: direct brush coverage vs. boundary-trace + fill.

For each region we compute both strategies' costs and pick the cheaper one,
subject to mode-specific constraints.

Modes
─────
fidelity  — Brushes must stay strictly within the region.  Boundary pixels
             are covered by 1×1 stamps because larger brushes would need to
             leave the region.  Fill is chosen when boundary cost < direct.

balanced  — For small regions (area < BALANCED_THRESHOLD): same as fidelity.
             For large regions: boundary stamps may paint inward into the
             region interior (but never outside the region).  This lets
             larger brushes cover several boundary pixels at once.
             Fill is chosen when boundary cost < direct cost.

min_steps — All regions use the relaxed boundary (inward spill allowed).
             Fill is chosen when fill_total < direct_cost.  Because the
             relaxed boundary lets larger brushes span multiple boundary
             pixels, fill_total is lower than in the other modes, so fill
             wins more often — but it is never forced when direct is cheaper.

In every mode, no brush ever paints outside the current region's mask.
The repair pass in planner.py catches any residual mismatches.

FILL_MIN_AREA      — regions below this always use direct coverage.
BALANCED_THRESHOLD — size boundary between strict and relaxed coverage
                     in balanced mode.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .regions import RegionInfo
from .brush_coverage import greedy_cover

FILL_MIN_AREA = 30
BALANCED_THRESHOLD = 200

# Describes the effective configuration for each objective.
# Imported by planner.py for diagnostic logging.
MODE_CONFIG: dict = {
    "fidelity": {
        "boundary_spill":    "strict (no inward spill)",
        "relaxed_threshold": None,
        "fill_forced":       False,
        "fill_min_area":     FILL_MIN_AREA,
        "balanced_threshold": None,
    },
    "balanced": {
        "boundary_spill":    f"relaxed for area >= {BALANCED_THRESHOLD}",
        "relaxed_threshold": BALANCED_THRESHOLD,
        "fill_forced":       False,
        "fill_min_area":     FILL_MIN_AREA,
        "balanced_threshold": BALANCED_THRESHOLD,
    },
    "min_steps": {
        "boundary_spill":    "relaxed always",
        "relaxed_threshold": FILL_MIN_AREA,
        "fill_forced":       False,
        "fill_min_area":     FILL_MIN_AREA,
        "balanced_threshold": None,
    },
}


# ── Region plan ───────────────────────────────────────────────────────────────

@dataclass
class RegionPlan:
    region: RegionInfo
    strategy: str                              # "direct" or "fill"
    stamp_actions: List[Tuple[str, int, int]]  # (brush_name, top_row, left_col)
    fill_point: Optional[Tuple[int, int]]      # (row, col) for flood-fill
    total_cost: float
    loose_boundary_stamps: int = 0             # stamps placed with relaxed spill_mask


# ── Helpers ───────────────────────────────────────────────────────────────────

def _boundary_mask(mask: np.ndarray) -> np.ndarray:
    """Pixels inside mask that have at least one 4-neighbor outside the mask."""
    padded = np.pad(mask.view(np.uint8), 1, mode="constant", constant_values=0)
    return (
        (padded[1:-1, 1:-1] == 1)
        & (
            (padded[0:-2, 1:-1] == 0)
            | (padded[2:, 1:-1] == 0)
            | (padded[1:-1, 0:-2] == 0)
            | (padded[1:-1, 2:] == 0)
        )
    )


def _interior_point(mask: np.ndarray, boundary: np.ndarray) -> Optional[Tuple[int, int]]:
    """
    Return a pixel inside the region that is NOT on the boundary.
    Falls back to any region pixel if the region is entirely boundary.
    """
    interior = mask & ~boundary
    pts = np.argwhere(interior)
    if len(pts) == 0:
        pts = np.argwhere(mask)
    if len(pts) == 0:
        return None
    cy = float(pts[:, 0].mean())
    cx = float(pts[:, 1].mean())
    dists = (pts[:, 0] - cy) ** 2 + (pts[:, 1] - cx) ** 2
    best = pts[int(dists.argmin())]
    return int(best[0]), int(best[1])


# ── Main ──────────────────────────────────────────────────────────────────────

def plan_region(
    region: RegionInfo,
    H: int,
    W: int,
    allow_fill: bool,
    stamp_cost: float,
    fill_cost: float,
    objective: str = "fidelity",
) -> RegionPlan:
    """
    Choose the cheaper of direct brush coverage or boundary-trace + fill.

    objective controls spill and fill-preference behaviour:

    "fidelity"
        Brushes stay strictly within the region (spill_mask = region.mask).
        Boundary pixels mostly need 1×1 stamps.
        Fill chosen when fill_total < direct_cost.

    "balanced"
        Small regions (area < BALANCED_THRESHOLD): same as fidelity.
        Large regions: boundary stamps may reach inward into the region
        interior (spill_mask = region.mask for boundary coverage).
        Larger brushes can cover several adjacent boundary pixels at once.
        Fill chosen when fill_total < direct_cost.

    "min_steps"
        All regions use relaxed boundary coverage (inward spill allowed).
        Fill is chosen when fill_total < direct_cost (same rule as other
        modes).  The relaxed boundary lowers fill_total so fill wins more
        often, but direct is still preferred when it uses fewer steps.
    """
    # ── Direct strategy (identical for all modes) ─────────────────────────────
    # Brushes must stay within the region.
    direct_stamps = greedy_cover(region.mask, H, W)
    direct_cost = len(direct_stamps) * stamp_cost

    if not allow_fill or region.area < FILL_MIN_AREA:
        return RegionPlan(
            region=region,
            strategy="direct",
            stamp_actions=direct_stamps,
            fill_point=None,
            total_cost=direct_cost,
            loose_boundary_stamps=0,
        )

    # ── Fill strategy ─────────────────────────────────────────────────────────
    boundary = _boundary_mask(region.mask)
    if not boundary.any():
        return RegionPlan(
            region=region,
            strategy="direct",
            stamp_actions=direct_stamps,
            fill_point=None,
            total_cost=direct_cost,
            loose_boundary_stamps=0,
        )

    # Decide boundary spill_mask based on mode
    use_relaxed = False
    if objective == "fidelity":
        use_relaxed = False
    elif objective == "balanced":
        use_relaxed = region.area >= BALANCED_THRESHOLD
    else:  # "min_steps"
        use_relaxed = True

    if use_relaxed:
        # Brushes for boundary coverage may paint into the region's interior
        # (but never outside the region).  Larger brushes can now cover
        # multiple boundary pixels at once where the boundary runs along a
        # wide axis, reducing stamp count.
        boundary_stamps = greedy_cover(boundary, H, W, spill_mask=region.mask)
        loose_count = len(boundary_stamps)
    else:
        boundary_stamps = greedy_cover(boundary, H, W)
        loose_count = 0

    fill_pt = _interior_point(region.mask, boundary)
    fill_total = len(boundary_stamps) * stamp_cost + fill_cost

    # Cost-compare in all modes.  The relaxed boundary already makes fill_total
    # lower in min_steps (larger brushes span multiple boundary pixels), so fill
    # wins more often naturally — forcing it would pick fill even when direct
    # stamps are fewer, producing the wrong ordering (min_steps > fidelity).
    choose_fill = fill_pt is not None and fill_total < direct_cost

    if choose_fill:
        return RegionPlan(
            region=region,
            strategy="fill",
            stamp_actions=boundary_stamps,
            fill_point=fill_pt,
            total_cost=fill_total,
            loose_boundary_stamps=loose_count,
        )

    return RegionPlan(
        region=region,
        strategy="direct",
        stamp_actions=direct_stamps,
        fill_point=None,
        total_cost=direct_cost,
        loose_boundary_stamps=0,
    )
