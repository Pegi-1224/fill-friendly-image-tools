"""
Greedy Layered Drawing Planner (v2).

Three objective modes, each with a distinct pipeline:

Fidelity First — 3 stages
  1. Base fill: flood-fill canvas with most-frequent colour.
  2. Greedy all brushes (square7→diamond7→square3→cross3→pixel),
     penalty=2.0, max_loss_ratio=1.0.  Base colour appended as final
     layer for overpainting correction pass.
  3. Full 1×1 pixel cleanup for exact reconstruction.

Balanced — 4 stages
  1. Base fill.
  2. Large-brush greedy (square7, diamond7), penalty=0.5, max_loss_ratio=1.0.
     Processes all non-base colour layers without early stop.
  3. Medium-brush refinement (square3, cross3), penalty=1.0, max_loss_ratio=0.5.
     Processes all colours (including base).  Stops per-stamp when target reached.
  4. Pixel cleanup sorted worst-first by colour distance.  Stops per-stamp when
     target reached (hard cap: BALANCED_CLEANUP_FRACTION of total pixels).

Min Steps — 3 stages
  1. Base fill.
  2. All non-small brushes (large+medium, sorted largest→smallest), penalty=0.5,
     max_loss_ratio=1.0.  Processes all colour layers including base re-pass.
  3. Medium-brush refinement (same as Balanced stage 3).
     Stops per-stamp once target is reached.  No pixel cleanup stage.

Per-stamp constraints (all modes, all stages):
    (a)  gain > 0
    (b)  net  ≥ max(0.5, brush_size × 0.10)   [proportional min-net]
    (c)  loss ≤ gain × max_loss_ratio           [ratio cap]

Critical design property — max_loss_ratio=1.0 for stage 2 in all modes:
  With loss ≤ gain every stamp has gain − loss ≥ 0, so the running
  pixel-match count is monotonically non-decreasing throughout stage 2.
  This prevents the damage cascades (50% match results) that arise when
  max_loss_ratio > 1.0 allows stamps with net-negative canvas impact.

  Example: gain=10, loss=20, penalty=0.1 → net=8, passes net check.
           But this stamp breaks 20 correct pixels to fix 10, worsening
           the canvas by 10 pixels.  With max_loss_ratio=1.0 it is
           rejected by constraint (c): 20 > 1.0×10.

Default quality targets:
  fidelity  = 1.00  (exact)
  balanced  = 0.92  (≥92 % exact-pixel match)
  min_steps = 0.82  (≥82 % exact-pixel match)

Stop condition:
  matched_count is tracked incrementally (matched_count += gain − loss after
  each accepted stamp).  For min_steps the target is checked after every stamp
  in stage 2.  For balanced, stages 3 and 4 also stop per stamp.  This gives
  immediate termination rather than checking only before each colour layer.

Visual quality metrics (computed at end):
    color_tolerant_match_ratio  — pixels within COLOR_TOLERANCE_RGB distance
    mean_color_error            — average RGB Euclidean distance canvas→target
    visual_score                — 0.6×tolerant + 0.4×(1 − mean_err/128)

Brush library:
  run_planner() accepts an optional brush_library parameter (Dict[str, Brush]).
  When provided, all stages use only the brushes in that dict.  Each stage
  selects brushes by size category ("large"/"medium"/"small" via classify_brush):
    Fidelity stage 2   : all categories
    Balanced  stage 2  : large only
    Balanced  stage 3  : medium only
    Min Steps stage 2  : large + medium
    Min Steps stage 3  : medium only
  Stage 4 pixel cleanup always uses the smallest available brush (fallback to
  the global pixel brush if none is present in the library).

Coordinate convention (matches rasterize.py and simulator.py):
  stamp: x = column (cx), y = row (cy)  — CENTRE of brush footprint.
  fill:  x = column (fx), y = row (fy)  — flood-fill seed pixel.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from .preprocessing import preprocess_from_simplified, preprocess_raw_image
from .brushes import BRUSHES, Brush, classify_brush
from .rasterize import stamp_on_canvas, brush_canvas_footprint

_log = logging.getLogger(__name__)

# ── Quality targets ───────────────────────────────────────────────────────────

TARGET_MATCH_RATIOS: Dict[str, float] = {
    "fidelity":  1.0,
    "balanced":  0.92,
    "min_steps": 0.82,
}

# ── Stage 2: main greedy pass ─────────────────────────────────────────────────
# Stage 2 brushes are selected dynamically from the active brush library by
# size category.  The objective controls which categories are allowed:
#   fidelity : all categories (large + medium + small)
#   balanced : large only
#   min_steps: large + medium
# Brushes within each stage are sorted largest→smallest (greedy order).
_STAGE2_CATS: Dict[str, set] = {
    "fidelity":  {"large", "medium", "small"},
    "balanced":  {"large"},
    "min_steps": {"large", "medium"},
}
_STAGE2_PENALTY: Dict[str, float] = {
    "fidelity":  2.0,
    "balanced":  0.5,
    "min_steps": 0.5,
}
_STAGE2_MAX_LOSS: Dict[str, float] = {
    "fidelity":  1.0,
    "balanced":  1.0,
    "min_steps": 1.0,
}

# ── Stage 3: medium-brush refinement (balanced + min_steps) ──────────────────
# Uses medium brushes from the active library.  Stricter ratio (0.5) favours
# precision.  Runs after stage 2 so canvas context is fully established.
_STAGE3_CATS: set = {"medium"}
_STAGE3_PENALTY: float = 1.0
_STAGE3_MAX_LOSS: float = 0.5

# ── Stage 4: balanced pixel cleanup ──────────────────────────────────────────
# Runs until target match ratio is reached; hard cap prevents blowup.
BALANCED_CLEANUP_FRACTION: float = 0.10

# ── Visual quality metrics ────────────────────────────────────────────────────
COLOR_TOLERANCE_RGB: float = 30.0

# ── Per-stamp net-gain floor ──────────────────────────────────────────────────
_MIN_NET_GAIN: float = 0.5
_NET_GAIN_FRAC: float = 0.10


# ── Brush-selection helpers ───────────────────────────────────────────────────

def _brushes_for_stage(
    active: Dict[str, Brush],
    allowed_cats: set,
) -> List[str]:
    """
    Return brush names from *active* whose classify_brush() category is in
    *allowed_cats*, sorted largest-to-smallest by active pixel count.
    """
    selected = [b for b in active.values() if classify_brush(b) in allowed_cats]
    return [b.name for b in sorted(selected, key=lambda b: -b.size)]


# ── Scoring helpers ───────────────────────────────────────────────────────────

def _score_stamp(
    canvas: np.ndarray,
    target: np.ndarray,
    brush_name: str,
    cx: int,
    cy: int,
    color: np.ndarray,
    H: int,
    W: int,
    penalty: float,
    _brushes: Optional[Dict[str, Brush]] = None,
) -> Tuple[float, int, int]:
    """
    Returns (net_gain, gain, loss).
      gain     = brush pixels where canvas was wrong → will become right.
      loss     = brush pixels where canvas was right → will become wrong.
      net_gain = gain − penalty × loss.

    _brushes: brush dict to look up masks in (defaults to global BRUSHES).
    """
    brushes = _brushes if _brushes is not None else BRUSHES
    fp = brush_canvas_footprint(brushes[brush_name].mask, cx, cy, H, W)
    if fp is None:
        return 0.0, 0, 0

    cr0, cr1, cc0, cc1, mr0, mr1, mc0, mc1 = fp
    brush_sub  = brushes[brush_name].mask[mr0:mr1, mc0:mc1]
    canvas_sub = canvas[cr0:cr1, cc0:cc1]
    target_sub = target[cr0:cr1, cc0:cc1]

    correct = np.all(canvas_sub == target_sub, axis=2)
    want    = np.all(target_sub == color,      axis=2)

    gain = int((brush_sub & ~correct &  want).sum())
    loss = int((brush_sub &  correct & ~want).sum())
    return gain - penalty * loss, gain, loss


def _stamp_ok(
    net: float,
    gain: int,
    loss: int,
    brush_size: int,
    max_loss_ratio: float,
) -> bool:
    """
    Return True if a stamp passes all three placement constraints.

    (a) gain > 0
    (b) net  ≥ max(0.5, brush_size × 0.10)   [proportional min-net]
    (c) loss ≤ gain × max_loss_ratio           [ratio cap]
    """
    if gain <= 0:
        return False
    if net < max(_MIN_NET_GAIN, brush_size * _NET_GAIN_FRAC):
        return False
    if loss > gain * max_loss_ratio:
        return False
    return True


# ── Public entry point ────────────────────────────────────────────────────────

def run_planner(
    target_image: Image.Image,
    canvas_w: int,
    canvas_h: int,
    is_simplified: bool = False,
    n_colors: int = 16,
    allow_fill: bool = True,
    stamp_cost: float = 1.0,
    fill_cost: float = 2.0,
    color_switch_penalty: float = 3.0,
    brush_switch_penalty: float = 1.0,
    objective: str = "fidelity",
    target_match_ratio: Optional[float] = None,
    brush_library: Optional[Dict[str, Brush]] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """
    Compute a drawing plan for target_image and return (plan_dict, target_rgb).

    Parameters
    ----------
    target_image        : PIL RGB image to plan from.
    canvas_w / canvas_h : Drawing canvas dimensions in pixels.
    is_simplified       : True → NEAREST resize (image already quantized).
    n_colors            : Colours for median-cut quantization (raw image only).
    allow_fill          : If True, use a single flood-fill for the base layer.
    stamp_cost          : Cost of one brush stamp.
    fill_cost           : Cost of one flood-fill action.
    color_switch_penalty: Cost of changing active colour.
    brush_switch_penalty: Cost of changing active brush.
    objective           : "fidelity" | "balanced" | "min_steps"
    target_match_ratio  : Override default match threshold (ignored for fidelity).
    brush_library       : Optional dict of Brush objects to use.  When None, all
                          built-in brushes (BRUSHES) are available.  Each objective
                          stage selects from this set by size category.
    progress_callback   : Optional (frac 0..1, desc) callable.

    Returns
    -------
    (plan_dict, target_rgb)
      plan_dict  : JSON-serialisable dict with "summary", "palette", "steps".
      target_rgb : (H, W, 3) uint8 RGB — the planner's quantised reference.
    """

    def _prog(frac: float, desc: str) -> None:
        if progress_callback:
            try:
                progress_callback(frac, desc)
            except Exception:
                pass

    # ── 1. Preprocess ─────────────────────────────────────────────────────────
    _prog(0.04, "Preprocessing image…")
    if is_simplified:
        color_grid, palette = preprocess_from_simplified(
            target_image, canvas_w, canvas_h
        )
    else:
        color_grid, palette = preprocess_raw_image(
            target_image, canvas_w, canvas_h, n_colors
        )

    H, W     = color_grid.shape
    n_found  = int(len(palette))
    total_px = H * W
    target_rgb: np.ndarray = palette[color_grid.astype(np.int32)]  # (H,W,3)

    # ── Mode flags and stage-2 parameters ────────────────────────────────────
    default_ratio = TARGET_MATCH_RATIOS.get(objective, 1.0)
    if target_match_ratio is not None and objective != "fidelity":
        eff_ratio = float(max(0.0, min(1.0, target_match_ratio)))
    else:
        eff_ratio = default_ratio

    do_full_cleanup     = objective == "fidelity"
    do_balanced_cleanup = objective == "balanced"
    do_stop_per_stamp   = objective == "min_steps"   # per-stamp stop in stage 2

    penalty        = _STAGE2_PENALTY.get(objective, 2.0)
    max_loss_ratio = _STAGE2_MAX_LOSS.get(objective, 1.0)

    # ── Brush library setup ────────────────────────────────────────────────────
    # active_brushes is the user-selected set (or all built-ins if none given).
    # Each stage picks from this set by size category.
    active_brushes: Dict[str, Brush] = brush_library if brush_library else BRUSHES
    if not active_brushes:
        active_brushes = BRUSHES   # never operate with an empty library

    # Stage brush lists (sorted largest→smallest within each category).
    greedy_brushes: List[str] = _brushes_for_stage(
        active_brushes, _STAGE2_CATS.get(objective, {"large", "medium", "small"})
    )
    stage3_brushes: List[str] = _brushes_for_stage(active_brushes, _STAGE3_CATS)

    # Smallest available brush for stage 4 pixel-level cleanup.
    _cleanup_brush_obj = min(active_brushes.values(), key=lambda b: b.size)
    cleanup_bname: str = _cleanup_brush_obj.name

    # ── 2. Base colour ────────────────────────────────────────────────────────
    _prog(0.08, "Choosing base colour…")
    counts   = np.bincount(color_grid.astype(np.int64).ravel(), minlength=n_found)
    base_cid = int(counts.argmax())
    base_rgb = palette[base_cid]
    base_tup: Tuple[int, int, int] = (
        int(base_rgb[0]), int(base_rgb[1]), int(base_rgb[2])
    )

    # ── 3. Live canvas ────────────────────────────────────────────────────────
    canvas: np.ndarray = np.full((H, W, 3), base_tup, dtype=np.uint8)

    # ── Step-list state ───────────────────────────────────────────────────────
    steps: List[Dict[str, Any]] = []
    _cur: Dict[str, Any] = {"color": None, "brush": None}
    _cnt: Dict[str, Any] = {
        "stamps":          0,
        "fills":           0,
        "color_switches":  0,
        "brush_switches":  0,
        "total_cost":      0.0,
        "brush_hist":      {},
        "cleanup_px":      0,
        "stage2_stamps":   0,
        "stage3_stamps":   0,
        "stage4_stamps":   0,
        "rejected_net":    0,
        "rejected_ratio":  0,
        "pixels_skipped":  0,
    }

    def _sel_color(cid: int, rgb_arr: np.ndarray) -> None:
        if cid == _cur["color"]:
            return
        steps.append({
            "action":    "select_color",
            "color_id":  cid,
            "color_rgb": [int(rgb_arr[0]), int(rgb_arr[1]), int(rgb_arr[2])],
        })
        if _cur["color"] is not None:
            _cnt["color_switches"] += 1
            _cnt["total_cost"]     += color_switch_penalty
        _cur["color"] = cid

    def _sel_brush(bname: str) -> None:
        if bname == _cur["brush"]:
            return
        steps.append({"action": "select_brush", "brush": bname})
        if _cur["brush"] is not None:
            _cnt["brush_switches"] += 1
            _cnt["total_cost"]     += brush_switch_penalty
        _cur["brush"] = bname

    def _do_stamp(cx: int, cy: int, bname: str, tup: Tuple[int, int, int]) -> None:
        _sel_brush(bname)
        steps.append({"action": "stamp", "x": cx, "y": cy, "brush": bname})
        # Use active_brushes if the brush is in the library, else fall back to
        # global BRUSHES (e.g. pixel brush for stage 4 cleanup).
        brush_obj = active_brushes.get(bname) or BRUSHES.get(bname)
        if brush_obj is not None:
            stamp_on_canvas(canvas, brush_obj.mask, cx, cy, tup)
        _cnt["stamps"]     += 1
        _cnt["total_cost"] += stamp_cost
        _cnt["brush_hist"][bname] = _cnt["brush_hist"].get(bname, 0) + 1

    def _do_fill(fx: int, fy: int) -> None:
        steps.append({"action": "fill", "x": fx, "y": fy})
        _cnt["fills"]      += 1
        _cnt["total_cost"] += fill_cost

    # ── Stage 1: Base fill ────────────────────────────────────────────────────
    _prog(0.12, f"Base fill: colour {base_cid}…")
    _sel_color(base_cid, base_rgb)

    if allow_fill:
        _do_fill(W // 2, H // 2)
    else:
        for fy in range(3, H + 4, 4):
            for fx in range(3, W + 4, 4):
                _do_stamp(fx, fy, "square7", base_tup)

    _log.info(
        "[PLANNER] base fill  cid=%d  rgb=%s  allow_fill=%s",
        base_cid, base_tup, allow_fill,
    )

    # Initialise incremental matched_count.
    # canvas is uniformly base_tup; matched pixels = those whose target is base_tup.
    matched_count: int = int(np.all(canvas == target_rgb, axis=2).sum())
    target_count:  int = int(round(total_px * eff_ratio))

    # ── Stage 2: Greedy colour layers ─────────────────────────────────────────
    # Non-base colours largest-first, then base colour at the end for ALL modes.
    # The base re-pass is essential: stage 2 stamps for other colours routinely
    # overpaint base pixels (within ratio=1.0 constraints).  Without a re-pass
    # those overprinted base pixels stay wrong permanently and the final match
    # ratio plateaus well below the quality target.
    sorted_cids: List[Tuple[int, int]] = sorted(
        [(cid, int(cnt)) for cid, cnt in enumerate(counts)
         if cid != base_cid and cnt > 0],
        key=lambda x: -x[1],
    )
    if int(counts[base_cid]) > 0:
        sorted_cids.append((base_cid, int(counts[base_cid])))

    n_layers    = len(sorted_cids)
    stop_reason: Optional[str] = None
    _s2_done    = False   # flag for multi-level break (min_steps only)

    _prog(0.15, "Stage 2: greedy colour layers…")
    for layer_idx, (cid, cnt) in enumerate(sorted_cids):
        if _s2_done:
            break
        _prog(
            0.15 + 0.55 * (layer_idx / max(1, n_layers)),
            f"Stage 2 — layer {layer_idx + 1}/{n_layers}: colour {cid} ({cnt:,} px)…",
        )

        color_arr = palette[cid]
        color_tup: Tuple[int, int, int] = (
            int(color_arr[0]), int(color_arr[1]), int(color_arr[2])
        )
        _sel_color(cid, color_arr)

        target_mask = np.all(target_rgb == color_arr, axis=2)
        needed      = target_mask & ~np.all(canvas == color_arr, axis=2)
        if not needed.any():
            continue

        prows, pcols = np.where(needed)

        for ii in range(len(prows)):
            if _s2_done:
                break
            py, px = int(prows[ii]), int(pcols[ii])

            if np.array_equal(canvas[py, px], color_arr):
                continue  # already covered by an earlier stamp this pass

            placed = False
            for bname in greedy_brushes:
                net, gain, loss = _score_stamp(
                    canvas, target_rgb, bname, px, py, color_arr, H, W, penalty,
                    active_brushes,
                )

                bsize = active_brushes[bname].size
                if gain <= 0 or net < max(_MIN_NET_GAIN, bsize * _NET_GAIN_FRAC):
                    _cnt["rejected_net"] += 1
                    continue

                if loss > gain * max_loss_ratio:
                    _cnt["rejected_ratio"] += 1
                    continue

                _do_stamp(px, py, bname, color_tup)
                _cnt["stage2_stamps"] += 1
                matched_count += gain - loss
                placed = True

                # Per-stamp stop for min_steps.
                if do_stop_per_stamp and matched_count >= target_count:
                    stop_reason = "target_match_threshold_reached"
                    _s2_done    = True

                break   # stamp placed; move to next pixel

            if not placed:
                _cnt["pixels_skipped"] += 1

    # ── Stage 3: Balanced medium-brush refinement ─────────────────────────────
    # Runs after stage 2 completes (all colour layers), balanced mode only.
    # Includes base colour — stage 2 overpainting may have damaged it.
    # Stops per-stamp once target is reached.
    refinement_stage_used = False
    if objective in ("balanced", "min_steps"):
        _prog(0.72, "Stage 3: medium-brush refinement…")
        refinement_stage_used = True

        all_sorted_cids: List[Tuple[int, int]] = sorted(
            [(cid, int(cnt)) for cid, cnt in enumerate(counts) if cnt > 0],
            key=lambda x: -x[1],
        )
        _s3_done = False

        for cid, _ in all_sorted_cids:
            if _s3_done:
                break
            color_arr = palette[cid]
            color_tup = (int(color_arr[0]), int(color_arr[1]), int(color_arr[2]))

            mismatch_for_color = (
                np.all(target_rgb == color_arr, axis=2) &
                ~np.all(canvas == color_arr, axis=2)
            )
            if not mismatch_for_color.any():
                continue

            _sel_color(cid, color_arr)
            prows, pcols = np.where(mismatch_for_color)

            for ii in range(len(prows)):
                if _s3_done:
                    break
                py, px = int(prows[ii]), int(pcols[ii])
                if np.array_equal(canvas[py, px], color_arr):
                    continue

                for bname in stage3_brushes:
                    net, gain, loss = _score_stamp(
                        canvas, target_rgb, bname, px, py,
                        color_arr, H, W, _STAGE3_PENALTY,
                        active_brushes,
                    )
                    bsize = active_brushes[bname].size
                    if gain <= 0 or net < max(_MIN_NET_GAIN, bsize * _NET_GAIN_FRAC):
                        _cnt["rejected_net"] += 1
                        continue
                    if loss > gain * _STAGE3_MAX_LOSS:
                        _cnt["rejected_ratio"] += 1
                        continue
                    _do_stamp(px, py, bname, color_tup)
                    _cnt["stage3_stamps"] += 1
                    matched_count += gain - loss
                    if matched_count >= target_count:
                        stop_reason = "target_match_threshold_reached"
                        _s3_done    = True
                    break

    # ── Stage 4: Cleanup ──────────────────────────────────────────────────────
    if do_full_cleanup:
        # Fidelity: full 1×1 repair for exact reconstruction.
        _prog(0.82, "Stage 4 (fidelity): 1×1 pixel cleanup…")
        mismatch_mask = ~np.all(canvas == target_rgb, axis=2)
        bad_rows, bad_cols = np.where(mismatch_mask)
        bad_cids_arr = color_grid[bad_rows, bad_cols]

        if len(bad_rows) > 0:
            order        = np.argsort(bad_cids_arr, kind="stable")
            bad_rows     = bad_rows[order]
            bad_cols     = bad_cols[order]
            bad_cids_arr = bad_cids_arr[order]

            for row, col, bcid in zip(bad_rows, bad_cols, bad_cids_arr):
                bcid = int(bcid)
                ca   = palette[bcid]
                ct   = (int(ca[0]), int(ca[1]), int(ca[2]))
                _sel_color(bcid, ca)
                _do_stamp(int(col), int(row), cleanup_bname, ct)
                _cnt["cleanup_px"]    += 1
                _cnt["stage4_stamps"] += 1
                matched_count         += 1

    elif do_balanced_cleanup:
        # Balanced: worst-first pixel cleanup, stop when target reached.
        _prog(0.82, "Stage 4 (balanced): targeted 1×1 cleanup…")
        mismatch_mask = ~np.all(canvas == target_rgb, axis=2)
        bad_rows, bad_cols = np.where(mismatch_mask)

        if len(bad_rows) > 0:
            canvas_colors = canvas[bad_rows, bad_cols].astype(np.int32)
            target_colors = target_rgb[bad_rows, bad_cols].astype(np.int32)
            diffs         = canvas_colors - target_colors
            distances     = np.sqrt((diffs * diffs).sum(axis=1))

            order       = np.argsort(-distances)   # worst first
            max_cleanup = max(1, int(total_px * BALANCED_CLEANUP_FRACTION))

            for i in order:
                if matched_count >= target_count:
                    stop_reason = "target_match_threshold_reached"
                    break
                if _cnt["stage4_stamps"] >= max_cleanup:
                    if stop_reason is None:
                        stop_reason = "cleanup_cap_reached"
                    break
                row, col = int(bad_rows[i]), int(bad_cols[i])
                bcid = int(color_grid[row, col])
                ca   = palette[bcid]
                ct   = (int(ca[0]), int(ca[1]), int(ca[2]))
                _sel_color(bcid, ca)
                _do_stamp(col, row, cleanup_bname, ct)
                _cnt["cleanup_px"]    += 1
                _cnt["stage4_stamps"] += 1
                matched_count         += 1

    # ── Final metrics ─────────────────────────────────────────────────────────
    _prog(0.90, "Computing metrics…")

    # Recompute from canvas for authoritative final values.
    match_mask  = np.all(canvas == target_rgb, axis=2)
    matched     = int(match_mask.sum())
    mismatch    = total_px - matched
    final_ratio = matched / total_px

    diff             = canvas.astype(np.int32) - target_rgb.astype(np.int32)
    color_distances  = np.sqrt((diff * diff).sum(axis=2))
    mean_color_error = float(color_distances.mean())
    tol_matched      = int((color_distances < COLOR_TOLERANCE_RGB).sum())
    tolerant_ratio   = tol_matched / total_px
    visual_score     = max(0.0, min(1.0,
        0.6 * tolerant_ratio + 0.4 * (1.0 - mean_color_error / 128.0)
    ))

    if stop_reason is None:
        stop_reason = (
            "exact_match_reached" if mismatch == 0 else "no_more_useful_actions"
        )

    bg_white  = np.array([255, 255, 255], dtype=np.uint8)
    unpainted = int(np.all(canvas == bg_white, axis=2).sum())

    # Convenience derived counts for diagnostics.
    large_brush_names = {n for n, b in active_brushes.items() if classify_brush(b) == "large"}
    accepted_large    = sum(_cnt["brush_hist"].get(b, 0) for b in large_brush_names)

    brush_lib_info = [
        {
            "name":     name,
            "width":    int(b.mask.shape[1]),
            "height":   int(b.mask.shape[0]),
            "size":     b.size,
            "category": classify_brush(b),
        }
        for name, b in sorted(active_brushes.items(), key=lambda kv: -kv[1].size)
    ]

    # ── Build plan dict ───────────────────────────────────────────────────────
    _prog(0.93, "Building plan…")
    palette_list = [
        {"id": int(i), "rgb": [int(palette[i, 0]), int(palette[i, 1]), int(palette[i, 2])]}
        for i in range(len(palette))
    ]

    plan_dict: Dict[str, Any] = {
        "summary": {
            "objective":          objective,
            "total_steps":        len(steps),
            "stamp_count":        _cnt["stamps"],
            "fill_count":         _cnt["fills"],
            "color_switches":     _cnt["color_switches"],
            "brush_switches":     _cnt["brush_switches"],
            "total_cost":         round(_cnt["total_cost"], 2),
            "canvas_size":        {"width": int(W), "height": int(H)},
            "n_regions":          n_found,
            "n_colors":           n_found,
            "loose_boundary_stamps": 0,
            "fill_regions":       _cnt["fills"],
            "direct_regions":     n_layers,
            "base_fill_color_id": base_cid,
            "base_fill_used":     True,
            "reconstruction": {
                "pixel_match_count":          matched,
                "total_pixels":               total_px,
                "pixel_match_ratio":          round(final_ratio, 6),
                "mismatch_count":             mismatch,
                "exact_match":                mismatch == 0,
                "required_match_ratio":       round(eff_ratio, 4),
                "repair_pass_used":           False,
                "repair_steps_added":         0,
                "exact_cleanup_used":         do_full_cleanup and _cnt["cleanup_px"] > 0,
                "stop_reason":                stop_reason,
                "color_tolerant_match_ratio": round(tolerant_ratio, 6),
                "mean_color_error":           round(mean_color_error, 3),
                "visual_score":               round(visual_score, 4),
            },
            "diagnostics": {
                "brush_usage_histogram":       _cnt["brush_hist"],
                "cleanup_1x1_primary":         0,
                "cleanup_1x1_repair":          0,
                "cleanup_1x1_total":           _cnt["cleanup_px"],
                "one_px_cleanup_count":        _cnt["cleanup_px"],
                "loose_boundary_stamps":       0,
                "strict_stamps":               _cnt["stamps"] - _cnt["cleanup_px"],
                "fill_regions":                _cnt["fills"],
                "direct_regions":              n_layers,
                "unpainted_pixel_count":       unpainted,
                "stopped_because":             stop_reason,
                "base_fill_color_id":          base_cid,
                "base_fill_used":              True,
                # Stage breakdown
                "stage2_stamps":               _cnt["stage2_stamps"],
                "stage3_stamps":               _cnt["stage3_stamps"],
                "stage4_stamps":               _cnt["stage4_stamps"],
                "refinement_stage_used":       refinement_stage_used,
                # Explicit diagnostic fields (user-requested)
                "accepted_large_brush_count":  accepted_large,
                "medium_refinement_steps":     _cnt["stage3_stamps"],
                "rejected_bad_gain_loss_count": _cnt["rejected_ratio"],
                "rejected_net_count":          _cnt["rejected_net"],
                "pixels_skipped_count":        _cnt["pixels_skipped"],
                "brush_library":               brush_lib_info,
                "cleanup_brush":               cleanup_bname,
                "scoring_params": {
                    "stage2_penalty":    penalty,
                    "stage2_max_loss":   max_loss_ratio,
                    "stage3_penalty":    _STAGE3_PENALTY if refinement_stage_used else None,
                    "stage3_max_loss":   _STAGE3_MAX_LOSS if refinement_stage_used else None,
                    "net_gain_frac":     _NET_GAIN_FRAC,
                    "min_net_gain":      _MIN_NET_GAIN,
                },
            },
        },
        "palette": palette_list,
        "steps":   steps,
    }

    _log.info(
        "[PLANNER] done: obj=%s  steps=%d  stamps=%d  fills=%d  "
        "ratio=%.4f  required=%.4f  exact=%s  "
        "s2=%d  s3=%d  s4=%d(cleanup)  "
        "skipped=%d  rej_net=%d  rej_ratio=%d  unpainted=%d  stop=%s  "
        "tolerant=%.4f  err=%.2f  visual=%.4f",
        objective, len(steps), _cnt["stamps"], _cnt["fills"],
        final_ratio, eff_ratio, mismatch == 0,
        _cnt["stage2_stamps"], _cnt["stage3_stamps"], _cnt["stage4_stamps"],
        _cnt["pixels_skipped"],
        _cnt["rejected_net"], _cnt["rejected_ratio"],
        unpainted, stop_reason,
        tolerant_ratio, mean_color_error, visual_score,
    )

    _prog(0.98, "Done.")
    return plan_dict, target_rgb
