"""
Global step ordering and JSON output construction.

Ordering heuristic
──────────────────
1. Group by color_id (ascending) — minimises color switches.
2. Within each color, sort by area descending — large regions first.
3. Within each stamp group, emit select_brush only when the brush changes.

The first select_color / select_brush are initial selections, not switches;
color_switches and brush_switches count only transitions between different values.

Coordinate convention
─────────────────────
Stamp x/y are the CENTRE of the brush footprint (x = column, y = row).
Fill  x/y are the point clicked inside the region  (x = column, y = row).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .brushes import BRUSHES
from .fill_strategy import RegionPlan


@dataclass
class PlanSummary:
    total_steps: int
    stamp_count: int
    fill_count: int
    color_switches: int
    brush_switches: int
    total_cost: float
    loose_boundary_stamps: int  # stamps placed with relaxed spill_mask


def build_step_list(
    region_plans: List[RegionPlan],
    palette: np.ndarray,
    stamp_cost: float,
    fill_cost: float,
    color_switch_penalty: float,
    brush_switch_penalty: float,
) -> Tuple[List[Dict[str, Any]], PlanSummary]:
    """
    Flatten region plans into an ordered action list and compute summary stats.
    """
    sorted_plans = sorted(
        region_plans, key=lambda p: (p.region.color_id, -p.region.area)
    )

    steps: List[Dict[str, Any]] = []
    current_color: Optional[int] = None
    current_brush: Optional[str] = None

    stamp_count = 0
    fill_count = 0
    color_switches = 0
    brush_switches = 0
    total_cost = 0.0
    total_loose = 0

    for plan in sorted_plans:
        cid = plan.region.color_id
        rgb = palette[cid].tolist() if cid < len(palette) else [0, 0, 0]

        if cid != current_color:
            steps.append({"action": "select_color", "color_id": cid, "color_rgb": rgb})
            if current_color is not None:
                color_switches += 1
                total_cost += color_switch_penalty
            current_color = cid

        for brush_name, top_row, left_col in plan.stamp_actions:
            if brush_name != current_brush:
                steps.append({"action": "select_brush", "brush": brush_name})
                if current_brush is not None:
                    brush_switches += 1
                    total_cost += brush_switch_penalty
                current_brush = brush_name

            bh, bw = BRUSHES[brush_name].mask.shape
            cx = left_col + bw // 2
            cy = top_row + bh // 2

            steps.append({"action": "stamp", "x": cx, "y": cy, "brush": brush_name})
            stamp_count += 1
            total_cost += stamp_cost

        if plan.fill_point is not None:
            fill_row, fill_col = plan.fill_point
            steps.append({"action": "fill", "x": fill_col, "y": fill_row})
            fill_count += 1
            total_cost += fill_cost

        total_loose += plan.loose_boundary_stamps

    summary = PlanSummary(
        total_steps=len(steps),
        stamp_count=stamp_count,
        fill_count=fill_count,
        color_switches=color_switches,
        brush_switches=brush_switches,
        total_cost=round(total_cost, 2),
        loose_boundary_stamps=total_loose,
    )
    return steps, summary
