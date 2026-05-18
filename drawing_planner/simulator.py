"""
Drawing Plan Simulator — replays a plan dict onto a virtual canvas.

Coordinate convention (matches scheduler.py and the JSON output):
  stamp : x = column (0-indexed), y = row (0-indexed)
          x, y are the CENTRE of the brush footprint.
  fill  : x = column, y = row of the flood-fill seed pixel.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Optional, Tuple

import cv2
import numpy as np

from .brushes import BRUSHES
from .rasterize import stamp_on_canvas

log = logging.getLogger(__name__)


def simulate_plan(
    plan: Dict[str, Any],
    progress_callback: Optional[Callable[[float, str], None]] = None,
    bg_color: Tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """
    Replay every action in *plan* onto a blank canvas and return the result.

    Parameters
    ----------
    plan : dict
        Full plan dict as returned by run_planner().  Must contain
        "summary", "palette", and "steps" keys.
    progress_callback : callable(float, str) | None
        Called with (fraction 0..1, description) during replay.
    bg_color : (R, G, B) tuple
        Background fill colour for the canvas (default white).

    Returns
    -------
    np.ndarray  shape (H, W, 3) dtype uint8, RGB.
    """
    summary = plan["summary"]
    W = int(summary["canvas_size"]["width"])
    H = int(summary["canvas_size"]["height"])
    steps = plan["steps"]

    id_to_rgb: Dict[int, Tuple[int, int, int]] = {
        int(e["id"]): (int(e["rgb"][0]), int(e["rgb"][1]), int(e["rgb"][2]))
        for e in plan["palette"]
    }

    canvas = np.full((H, W, 3), fill_value=bg_color, dtype=np.uint8)
    current_color: Tuple[int, int, int] = bg_color
    current_brush_mask: np.ndarray = BRUSHES["pixel"].mask

    n_steps = len(steps)
    report_every = max(1, n_steps // 40)

    for i, step in enumerate(steps):
        if i % report_every == 0 and progress_callback is not None:
            progress_callback(i / n_steps, f"Step {i + 1}/{n_steps}")

        action = step.get("action", "")

        if action == "select_color":
            current_color = id_to_rgb.get(int(step["color_id"]), bg_color)

        elif action == "select_brush":
            brush = BRUSHES.get(step.get("brush", "pixel"))
            if brush is not None:
                current_brush_mask = brush.mask

        elif action == "stamp":
            cx, cy = int(step["x"]), int(step["y"])
            stamp_on_canvas(canvas, current_brush_mask, cx, cy, current_color)

        elif action == "fill":
            fx, fy = int(step["x"]), int(step["y"])
            if 0 <= fy < H and 0 <= fx < W:
                flood_mask = np.zeros((H + 2, W + 2), dtype=np.uint8)
                cv2.floodFill(
                    canvas,
                    flood_mask,
                    (fx, fy),
                    (int(current_color[0]), int(current_color[1]), int(current_color[2])),
                )

    if progress_callback is not None:
        progress_callback(1.0, "Simulation complete.")

    return canvas
