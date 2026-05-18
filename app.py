"""
Fill-Friendly Image Tools — Gradio UI

Two tabs
────────
  Simplifier      — converts images into flat colour-region blocks for fill tools.
  Drawing Planner — computes a step-by-step brush/fill plan for drawing an image.

Single-shot event architecture (applies to BOTH tabs)
──────────────────────────────────────────────────────
Each processing callback (on_process, on_plan) is a plain function — NOT a
generator, NOT chained with .then().  A single atomic return releases the
Gradio queue slot immediately, keeping the UI interactive after the run.

Reset buttons always use queue=False so they respond instantly.

Algorithm selector (Simplifier tab)
────────────────────────────────────
  KMeans              — Region-based K-means on SLIC superpixel descriptors.
  SLIC + Boundary-Aware — Boundary-aware greedy RAG merge.

Drawing Planner tab
────────────────────
  Greedy layered strategy (v2):
    1. Base fill — entire canvas painted with the most frequent colour (1 action).
    2. Colour layering — remaining colours painted largest-area-first using
       net-gain-scored brush placement (correct_gain − penalty × correct_loss).
    3. Canvas simulated in-place during planning so later strokes see real state.
    4. Balanced / Min Steps stop early when target match ratio is reached;
       Fidelity First runs a final 1×1 cleanup pass for exact reconstruction.
"""

import datetime
import json
import logging
import os
import tempfile
import time
from typing import Optional

import base64
from io import BytesIO

import gradio as gr
import numpy as np
from PIL import Image, ImageDraw

import config
from logger import setup_logging, get_logger
from image_processing import run_pipeline, PipelineResult
from image_processing.pipeline import _resize_for_preview
from drawing_planner import run_planner, simulate_plan

setup_logging(log_to_file=config.LOG_TO_FILE, log_file=config.LOG_FILE)
log = get_logger(__name__)


# ── Shared helpers ────────────────────────────────────────────────────────────

def _ts() -> str:
    return datetime.datetime.now().strftime("%H:%M:%S")


def _pil_to_numpy(img: Optional[Image.Image]) -> Optional[np.ndarray]:
    if img is None:
        return None
    return np.array(img)


def _resize_and_numpy(img: Optional[Image.Image]) -> Optional[np.ndarray]:
    if img is None:
        return None
    resized = _resize_for_preview(img, max_px=config.PREVIEW_DISPLAY_MAX_PX)
    return np.array(resized)


def _algo_key(display_name: str) -> str:
    if isinstance(display_name, str) and "SLIC" in display_name:
        return "slic_ba"
    return "kmeans"


def _resize_strategy_key(display: str) -> str:
    return "after" if isinstance(display, str) and "After" in display else "before"


# ── Simplifier presets ────────────────────────────────────────────────────────

_PRESETS = {
    "Detail Preserving": dict(
        n_colors=32, spatial=5, color=10, iters=0,
        n_superpixels=1500, min_region=1, compactness=5.0, boundary=1.0,
    ),
    "Balanced": dict(
        n_colors=config.N_COLORS_DEFAULT,
        spatial=config.SPATIAL_RADIUS_DEFAULT,
        color=config.COLOR_RADIUS_DEFAULT,
        iters=config.SMOOTHING_ITERATIONS_DEFAULT,
        n_superpixels=config.N_SUPERPIXELS_DEFAULT,
        min_region=config.MIN_REGION_SIZE_DEFAULT,
        compactness=config.SLIC_COMPACTNESS_DEFAULT,
        boundary=config.BOUNDARY_WEIGHT_DEFAULT,
    ),
    "Strong Simplification": dict(
        n_colors=8, spatial=20, color=35, iters=3,
        n_superpixels=400, min_region=100, compactness=20.0, boundary=4.0,
    ),
}


# ── Simplifier output validation ──────────────────────────────────────────────

def _validate_previews(result: PipelineResult) -> None:
    for attr in (
        "simplified", "outline", "overlay", "palette",
        "simplified_preview", "outline_preview", "overlay_preview", "palette_preview",
    ):
        img = getattr(result, attr)
        if img is None:
            raise ValueError(f"PipelineResult.{attr} is None")
        if not isinstance(img, Image.Image):
            raise ValueError(f"PipelineResult.{attr} is {type(img).__name__}, expected PIL")
        if img.mode != "RGB":
            raise ValueError(f"PipelineResult.{attr} mode={img.mode!r}, expected 'RGB'")


def _validate_downloads(result: PipelineResult) -> None:
    for attr in ("simplified_path", "outline_path", "overlay_path", "palette_path", "zip_path"):
        path = getattr(result, attr)
        if not path:
            raise ValueError(f"PipelineResult.{attr} is empty")
        if not os.path.exists(path):
            raise ValueError(f"PipelineResult.{attr} = {path!r} — file missing")


def _validate_output_payload(arrays: dict) -> None:
    for name, arr in arrays.items():
        if arr is None:
            continue  # None = intentionally omitted in current RESTORE_STAGE — not an error
        if not isinstance(arr, np.ndarray):
            raise ValueError(f"Output {name!r} is {type(arr).__name__}, expected ndarray")
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Output {name!r} shape={arr.shape}, expected (H,W,3)")
        if arr.dtype != np.uint8:
            raise ValueError(f"Output {name!r} dtype={arr.dtype}, expected uint8")


def _log_payload_summary(arrays: dict) -> None:
    total_mb = 0.0
    for name, arr in arrays.items():
        if arr is None:
            log.info("[UI][PAYLOAD]   %-20s  None", name)
        else:
            mb = arr.nbytes / 1_048_576
            total_mb += mb
            log.info("[UI][PAYLOAD]   %-20s  shape=%-14s  dtype=%s  MB=%.2f",
                     name, str(arr.shape), arr.dtype, mb)
    log.info("[UI][PAYLOAD]   %-20s  total_MB=%.2f", "TOTAL", total_mb)


# ── Simplifier callbacks ──────────────────────────────────────────────────────

def on_preset_change(preset_name):
    p = _PRESETS.get(preset_name)
    if p is None:
        return (gr.update(),) * 8
    return (
        p["n_colors"], p["spatial"], p["color"], p["iters"],
        p["n_superpixels"], p["min_region"], p["compactness"], p["boundary"],
    )


def on_process(
    img,
    n_colors,
    color_strategy,
    algorithm,
    spatial_radius,
    color_radius,
    smoothing_iterations,
    n_superpixels,
    slic_compactness,
    min_region_size,
    outline_thickness,
    boundary_weight,
    output_width,
    output_height,
    resize_strategy,
    debug_mode,
    progress=gr.Progress(track_tqdm=False),
):
    """
    Plain (non-generator) callback: runs the pipeline and returns once.

    ══════════════════════════════════════════════════════════════════════════
    REGRESSION CHECK — run after EVERY change to app.py or event wiring:
      1. Output images appear after processing completes.
      2. Page stays fully interactive — buttons respond, sliders move.
      3. Process button works for a second run without page reload.
      4. Reset button responds instantly at any point.
      5. No white screen, no invisible overlay blocking clicks.
         (Check: DevTools → Elements → look for pointer-events:none / z-index
          overlays that survive after the run, or JS errors in the console.)
      6. All sliders, radios, and image_input remain usable after a run.
      7. No PermissionError in pipeline.log.  The original image preview MUST
         come from the in-memory normalised PIL (Image.fromarray), NEVER from
         the Gradio temp upload path.  On Windows, Gradio's PIL Images are
         lazy-loaded from a temp file; that file can be locked or deleted
         before our callback finishes.  img.copy() forces an immediate load
         and detaches the object from the temp file — see normalisation block.
      8. config.SAFE_OUTPUT_MODE is NOT accidentally left True.  When True,
         only simplified is returned and all other outputs are suppressed.
    ──────────────────────────────────────────────────────────────────────────
    Architecture invariants — NEVER violate:
      • This function has ONE return statement. No generators, no .then() chains.
        Both patterns hold ALL inputs locked until the chain fully completes.
      • process_btn, reset_btn, image_input are in all_outputs so Gradio
        receives an explicit interactive=True update for each of them.
        Do NOT rely on Gradio's auto-restore — it is unreliable inside gr.Tabs.
      • reset_btn.click uses queue=False (bypasses queue; never gets locked).
    ══════════════════════════════════════════════════════════════════════════

    SAFE_OUTPUT_MODE (config.py) — currently False (normal staged operation)
    ──────────────────────────────────────────────────────────────────────────
    When True: returns ONLY status + simplified (minimal diagnostic path).
    When False (current): staged restoration via config.RESTORE_STAGE (1–4).
      Stage 1 — simplified + outline
      Stage 2 — + overlay
      Stage 3 — + original (in-memory) + palette
      Stage 4 — + session state + downloads
    Set SAFE_OUTPUT_MODE=True to revert to the minimal path if needed.
    ──────────────────────────────────────────────────────────────────────────

    Outputs (15): status_md |
                  out_original out_simplified out_outline out_overlay out_palette |
                  result_state |
                  dl_simplified dl_outline dl_overlay dl_palette dl_zip |
                  process_btn  reset_btn  image_input
    """
    t_start = time.perf_counter()
    algo_key = _algo_key(algorithm)
    strategy = color_strategy.lower() if color_strategy else "mean"

    log.info("[UI] Processing started  algorithm=%r  strategy=%r  n_colors=%s  "
             "compactness=%.1f  out=%dx%d  resize=%r",
             algo_key, strategy, n_colors, float(slic_compactness),
             int(output_width), int(output_height), resize_strategy)

    if img is None:
        raise gr.Error("No image provided — please upload an image first.")

    log.info("[UI] input received  type=%s", type(img).__name__)
    try:
        # ── Normalise to fully in-memory numpy array ──────────────────────────
        # image_input now uses type="numpy": Gradio converts the uploaded file
        # to a numpy array (H,W,3 or H,W,4) RGB uint8 BEFORE calling this
        # callback, so the Gradio temp file is never accessed here.
        # This is the definitive fix for the PermissionError:
        #   - PIL lazy-loading from Gradio's _copy.JPG temp file is bypassed
        #     entirely because Gradio performs the decode internally.
        #   - After this block, `img` is Image.fromarray — a pure in-memory PIL
        #     object with no file reference whatsoever.
        # PIL Image / str / dict branches are defensive fallbacks only.
        if isinstance(img, np.ndarray):
            img_arr = np.ascontiguousarray(img, dtype=np.uint8)
            if img_arr.ndim == 2:
                img_arr = np.stack([img_arr] * 3, axis=-1)
            elif img_arr.ndim == 3 and img_arr.shape[2] == 4:
                img_arr = img_arr[:, :, :3]
        elif isinstance(img, Image.Image):
            # Fallback if Gradio ever delivers PIL — force-load to detach from temp file
            img_arr = np.array(img.copy().convert("RGB"), dtype=np.uint8)
        elif isinstance(img, str):
            # Fallback: Gradio delivered a file path string
            with Image.open(img) as _f:
                _loaded = _f.copy()
            img_arr = np.array(_loaded.convert("RGB"), dtype=np.uint8)
        elif isinstance(img, dict):
            # Fallback: Gradio dict payload {"path": "...", ...}
            _path = img.get("path") or img.get("name") or ""
            if not _path:
                raise TypeError(f"Gradio image dict has no path key: {list(img)}")
            with Image.open(_path) as _f:
                _loaded = _f.copy()
            img_arr = np.array(_loaded.convert("RGB"), dtype=np.uint8)
        else:
            raise TypeError(f"Unexpected image type from Gradio: {type(img).__name__}")

        if img_arr.ndim != 3 or img_arr.shape[2] != 3:
            raise ValueError(f"Expected (H,W,3) after normalisation, got {img_arr.shape}")

        img = Image.fromarray(img_arr, mode="RGB")
        log.info("[UI] input normalised  size=%s  mode=RGB  (fully in-memory)", img.size)
    except gr.Error:
        raise
    except PermissionError as exc:
        log.error("[UI] Gradio temp-file PermissionError (type=%s): %s", type(img).__name__, exc)
        raise gr.Error(
            "Could not read the uploaded image — Windows denied access to the "
            "Gradio upload temp file.  Please try uploading the image again."
        ) from exc
    except Exception as exc:
        log.error("[UI] Input normalisation failed: %s", exc)
        raise gr.Error(f"Could not read uploaded image: {exc}") from exc

    def _fwd(fraction: float, desc: str) -> None:
        try:
            progress(fraction, desc=desc)
        except Exception:
            log.debug("[progress] tracker error (fraction=%.2f)", fraction)

    _fwd(0.03, "Preparing…")

    try:
        result = run_pipeline(
            pil_image=img,
            n_colors=int(n_colors),
            spatial_radius=int(spatial_radius),
            color_radius=int(color_radius),
            smoothing_iterations=int(smoothing_iterations),
            n_superpixels=int(n_superpixels),
            min_region_size=int(min_region_size),
            outline_thickness=int(outline_thickness),
            color_strategy=strategy,
            algorithm=algo_key,
            boundary_weight=float(boundary_weight),
            slic_compactness=float(slic_compactness),
            output_width=int(output_width or 0),
            output_height=int(output_height or 0),
            resize_strategy=_resize_strategy_key(resize_strategy),
            debug=bool(debug_mode),
            debug_dir=config.DEBUG_OUTPUT_DIR,
            progress_callback=_fwd,
        )
    except ValueError as exc:
        log.warning("Pipeline rejected input: %s", exc)
        raise gr.Error(str(exc)) from exc
    except Exception as exc:
        log.exception("Unexpected pipeline error")
        raise gr.Error(f"Processing failed: {exc}") from exc

    t_pipeline = time.perf_counter() - t_start
    log.info("[UI] pipeline done  pipeline=%.3fs", t_pipeline)

    try:
        _validate_previews(result)
    except ValueError as exc:
        log.error("Output validation failed: %s", exc)
        raise gr.Error(f"Output validation error: {exc}") from exc

    _fwd(0.99, "Encoding previews…")

    t_enc0 = time.perf_counter()
    original_arr   = _resize_and_numpy(img)
    simplified_arr = _pil_to_numpy(result.simplified_preview)
    outline_arr    = _pil_to_numpy(result.outline_preview)
    overlay_arr    = _pil_to_numpy(result.overlay_preview)
    palette_arr    = _pil_to_numpy(result.palette_preview)
    t_enc   = time.perf_counter() - t_enc0
    t_total = time.perf_counter() - t_start
    ts      = _ts()

    payload = {
        "original": original_arr, "simplified": simplified_arr,
        "outline": outline_arr,   "overlay": overlay_arr,
        "palette": palette_arr,
    }

    log.info(
        "[TIMING] previews ready  ts=%s  pipeline=%.3fs  encode=%.3fs  total=%.3fs"
        "  algorithm=%r  strategy=%r  preview=%s  full=%s",
        ts, t_pipeline, t_enc, t_total,
        algo_key, strategy,
        result.simplified_preview.size, result.simplified.size,
    )

    # ── Explicit interactive=True for every locked input ──────────────────────
    # Gradio 6 does NOT reliably auto-restore interactivity for components inside
    # gr.Tabs.  We must send an explicit gr.update(interactive=True) for each
    # input that gets locked when the event fires.  These three components cover
    # the most common failure modes; they map to positions 13-15 in all_outputs.
    _restore = (
        gr.update(interactive=True),   # process_btn (pos 13)
        gr.update(interactive=True),   # reset_btn   (pos 14)
        gr.update(interactive=True),   # image_input (pos 15)
    )

    # ── Shared safe-fallback tuple (simplified only, no state, no downloads) ──
    # Used by both the validation-failure fallback and the SAFE_OUTPUT_MODE
    # diagnostic override below.  Positions 2-15 of the 15-element return tuple.
    _safe_tail = (
        None, simplified_arr, None, None, None,  # original/simplified/outline/overlay/palette
        None,                                     # result_state
        gr.update(visible=False),                 # dl_simplified
        gr.update(visible=False),                 # dl_outline
        gr.update(visible=False),                 # dl_overlay
        gr.update(visible=False),                 # dl_palette
        gr.update(visible=False),                 # dl_zip
        *_restore,                                # process_btn, reset_btn, image_input
    )

    # ── Output validation — automatic safe fallback on failure ────────────────
    # SAFE mode is NOT a config-controlled primary gate.  The staged restoration
    # path below is the normal return.  SAFE fallback triggers only if the
    # pipeline produced malformed arrays — never during a clean run.
    try:
        _validate_output_payload(payload)
        _log_payload_summary(payload)
    except Exception as val_exc:
        log.error("[RESTORE] Output validation failed — safe fallback: %s", val_exc)
        return (
            f"[SAFE FALLBACK] Done at {ts} — output validation error: {val_exc}  "
            f"(Pipeline: {t_pipeline:.2f}s)",
            *_safe_tail,
        )

    # ── Explicit SAFE_OUTPUT_MODE diagnostic override ─────────────────────────
    # Set SAFE_OUTPUT_MODE=True in config.py ONLY as a deliberate UI diagnostic.
    # The staged restoration path below is the normal code path.
    # REGRESSION CHECK: if [UI][SAFE] appears in logs during a normal run, the
    # flag has been accidentally left True.
    if config.SAFE_OUTPUT_MODE:
        log.info("[UI][SAFE] Diagnostic override (SAFE_OUTPUT_MODE=True in config.py) — "
                 "returning simplified only.  Set False for normal output.")
        return (
            f"[DIAG SAFE] Done at {ts} — simplified only (SAFE_OUTPUT_MODE=True). "
            f"Set SAFE_OUTPUT_MODE=False in config.py.  Pipeline: {t_pipeline:.2f}s",
            *_safe_tail,
        )

    # ── Staged restoration — normal return path ───────────────────────────────
    # Controlled by config.RESTORE_STAGE (1–4).  Increment one stage at a time
    # and verify the page stays interactive before moving to the next.
    #
    #   Stage 1 — simplified + outline
    #   Stage 2 — simplified + outline + overlay           ← current
    #   Stage 3 — original (in-memory) + all previews + palette
    #   Stage 4 — everything + session state + downloads
    #
    # If the UI freezes at a stage, that stage's new output is the culprit.
    stage = config.RESTORE_STAGE
    log.info("[RESTORE] stage=%d  pipeline=%.3fs", stage, t_pipeline)

    def _safe_img(arr, name):
        if arr is None:
            log.warning("[RESTORE] %s is None — omitting", name)
            return None
        if not isinstance(arr, np.ndarray) or arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
            log.warning("[RESTORE] %s invalid shape/dtype %s/%s — omitting",
                        name, getattr(arr, "shape", "?"), getattr(arr, "dtype", "?"))
            return None
        log.info("[RESTORE] %s OK  shape=%s  MB=%.2f", name, arr.shape, arr.nbytes / 1_048_576)
        return arr

    # original_arr is always from Image.fromarray — never the Gradio temp path.
    s_original   = _safe_img(original_arr,   "original")   if stage >= 3 else None
    s_simplified = _safe_img(simplified_arr, "simplified")  # always
    s_outline    = _safe_img(outline_arr,    "outline")    if stage >= 1 else None
    s_overlay    = _safe_img(overlay_arr,    "overlay")    if stage >= 2 else None
    s_palette    = _safe_img(palette_arr,    "palette")    if stage >= 3 else None
    imgs = (s_original, s_simplified, s_outline, s_overlay, s_palette)

    stage_label = {
        1: "simplified + outline",
        2: "simplified + outline + overlay",
        3: "original(in-memory) + simplified + outline + overlay + palette",
        4: "all previews + state + downloads",
    }.get(stage, f"stage-{stage}")
    log.info("[RESTORE] stage %d returning: %s", stage, stage_label)

    if stage >= 4:
        session_state = {
            "simplified":      result.simplified,
            "simplified_path": result.simplified_path,
            "outline_path":    result.outline_path,
            "overlay_path":    result.overlay_path,
            "palette_path":    result.palette_path,
            "zip_path":        result.zip_path,
        }
        try:
            _validate_downloads(result)
            dl_updates = (
                gr.update(value=result.simplified_path, visible=True),
                gr.update(value=result.outline_path,    visible=True),
                gr.update(value=result.overlay_path,    visible=True),
                gr.update(value=result.palette_path,    visible=True),
                gr.update(value=result.zip_path,        visible=True),
            )
            log.info("[RESTORE] stage 4 — downloads validated and enabled")
        except Exception as exc:
            log.error("[RESTORE] stage 4 — download validation failed: %s", exc)
            dl_updates = (gr.update(visible=False),) * 5
    else:
        session_state = None
        dl_updates = (gr.update(visible=False),) * 5

    status = f"[STAGE {stage}] Done at {ts} — {stage_label}. Pipeline: {t_pipeline:.2f}s"
    log.info("[RESTORE] Complete  stage=%d  ts=%s  total=%.3fs — UI now interactive",
             stage, ts, t_total)

    # 15-element return — must match len(all_outputs) exactly.
    return (status, *imgs, session_state, *dl_updates, *_restore)


def on_reset():
    cleared_img = gr.update(value=None)
    cleared_dl  = gr.update(value=None, visible=False)
    return (
        cleared_img,
        config.N_COLORS_DEFAULT,
        config.COLOR_STRATEGY_DEFAULT.capitalize(),
        config.ALGORITHM_DEFAULT,
        "Balanced",
        config.SPATIAL_RADIUS_DEFAULT,
        config.COLOR_RADIUS_DEFAULT,
        config.SMOOTHING_ITERATIONS_DEFAULT,
        config.N_SUPERPIXELS_DEFAULT,
        config.SLIC_COMPACTNESS_DEFAULT,
        config.MIN_REGION_SIZE_DEFAULT,
        config.OUTLINE_THICKNESS_DEFAULT,
        config.BOUNDARY_WEIGHT_DEFAULT,
        config.OUTPUT_WIDTH_DEFAULT,
        config.OUTPUT_HEIGHT_DEFAULT,
        "Before simplification",
        False,
        "",
        cleared_img, cleared_img,
        cleared_img, cleared_img, cleared_img,
        cleared_dl, cleared_dl, cleared_dl,
        cleared_dl, cleared_dl,
        None,
    )


# ── Brush library helpers ────────────────────────────────────────────────────

_DEFAULT_BRUSH_CHOICES = [
    ("pixel — 1×1, 1px [small]",     "pixel"),
    ("cross3 — 3×3, 5px [medium]",   "cross3"),
    ("square3 — 3×3, 9px [medium]",  "square3"),
    ("diamond7 — 7×7, 37px [large]", "diamond7"),
    ("square7 — 7×7, 49px [large]",  "square7"),
]
_DEFAULT_BRUSH_VALUES = ["pixel", "cross3", "square3", "diamond7", "square7"]

_CAT_COLORS = {"small": "#6c757d", "medium": "#0066cc", "large": "#1a7f37"}


def render_brush_preview(mask: np.ndarray, cell_px: int = None) -> Image.Image:
    """
    Render a boolean brush mask as a pixel-art PIL image.
    cell_px auto-scales so the preview fits inside ~70px on the longest side.
    """
    h, w = mask.shape
    if cell_px is None:
        cell_px = max(6, min(16, 70 // max(h, w, 1)))
    img = Image.new("RGB", (w * cell_px, h * cell_px), color=(240, 240, 240))
    draw = ImageDraw.Draw(img)
    for row in range(h):
        for col in range(w):
            x0, y0 = col * cell_px, row * cell_px
            x1, y1 = x0 + cell_px - 1, y0 + cell_px - 1
            fill   = (45, 45, 45)    if mask[row, col] else (220, 220, 220)
            outline = (22, 22, 22)   if mask[row, col] else (185, 185, 185)
            draw.rectangle([x0, y0, x1, y1], fill=fill, outline=outline)
    return img


def _pil_to_data_uri(pil_img: Image.Image) -> str:
    buf = BytesIO()
    pil_img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _brush_preview_img_tag(mask: np.ndarray) -> str:
    """Return an <img> tag with the brush preview embedded as a base64 PNG data URI."""
    pil = render_brush_preview(mask)
    uri = _pil_to_data_uri(pil)
    return (
        f'<img src="{uri}" width="{pil.width}" height="{pil.height}" '
        f'alt="brush preview" style="display:block;margin:0 auto 4px auto;'
        f'image-rendering:pixelated;">'
    )


def _brush_card_html(
    name: str, mask: np.ndarray, category: str,
    enabled: bool = True, is_custom: bool = False,
) -> str:
    """Render a single brush as a self-contained HTML card."""
    h, w = mask.shape
    size = int(mask.sum())
    preview = _brush_preview_img_tag(mask)
    cat_color  = _CAT_COLORS.get(category, "#6c757d")
    border_col = "#0066cc" if enabled else "#cccccc"
    bg_col     = "#f0f4ff" if enabled else "#f5f5f5"
    opacity    = "1.0"     if enabled else "0.45"
    custom_tag = (
        '<br><span style="font-size:9px;background:#cc6600;color:#fff;'
        'padding:1px 5px;border-radius:8px;margin-top:2px;display:inline-block;">custom</span>'
    ) if is_custom else ""
    return (
        f'<div style="display:inline-block;margin:4px;padding:8px 10px;'
        f'border:2px solid {border_col};border-radius:7px;background:{bg_col};'
        f'text-align:center;vertical-align:top;opacity:{opacity};min-width:68px;">'
        f'<div style="font-size:11px;font-weight:700;margin-bottom:3px;">{name}</div>'
        f'<div style="font-size:10px;color:#555;margin-bottom:5px;">'
        f'{w}×{h} &nbsp;·&nbsp; {size}px</div>'
        f'{preview}'
        f'<div style="margin-top:5px;">'
        f'<span style="font-size:9px;background:{cat_color};color:#fff;'
        f'padding:2px 6px;border-radius:10px;">{category}</span>'
        f'</div>'
        f'{custom_tag}</div>'
    )


def _render_brush_library_html(enabled_defaults: list, custom_brushes_val: list) -> str:
    """Render the full brush library (defaults + custom) as an HTML card row."""
    from drawing_planner import BRUSHES, parse_brush_mask, classify_brush
    cards = []
    for _, val in _DEFAULT_BRUSH_CHOICES:
        b = BRUSHES[val]
        cards.append(_brush_card_html(
            val, b.mask, classify_brush(b),
            enabled=val in (enabled_defaults or []),
        ))
    for cb in (custom_brushes_val or []):
        try:
            b = parse_brush_mask(cb["name"], cb["mask_str"])
            cards.append(_brush_card_html(
                b.name, b.mask, classify_brush(b),
                enabled=True, is_custom=True,
            ))
        except Exception:
            pass
    if not cards:
        return '<em style="color:#888;">No brushes in library.</em>'
    return (
        '<div style="display:flex;flex-wrap:wrap;gap:2px;padding:4px;">'
        + "".join(cards) + '</div>'
    )


def _build_brush_library(enabled_defaults: list, custom_brushes_val: list):
    """
    Build a brush_library dict from UI selections.
    Returns None when the full default set is selected with no custom brushes
    (lets planner skip unnecessary dict construction).
    """
    from drawing_planner import BRUSHES, parse_brush_mask
    library = {}
    for name in (enabled_defaults or []):
        if name in BRUSHES:
            library[name] = BRUSHES[name]
    for cb in (custom_brushes_val or []):
        try:
            b = parse_brush_mask(cb["name"], cb["mask_str"])
            library[b.name] = b
        except ValueError:
            pass
    if not library:
        return None
    if not custom_brushes_val and set(library.keys()) == set(_DEFAULT_BRUSH_VALUES):
        return None
    return library


# ── Brush library callbacks ───────────────────────────────────────────────────

def on_brush_library_update(enabled_defaults: list, custom_brushes_val: list) -> str:
    """Regenerate the visual brush library HTML when checkbox state changes."""
    return _render_brush_library_html(enabled_defaults, custom_brushes_val)


def on_custom_mask_change(name_txt: str, mask_txt: str) -> str:
    """Live-preview the custom brush as the user types the mask."""
    from drawing_planner import parse_brush_mask, classify_brush
    if not (mask_txt or "").strip():
        return ""
    try:
        b = parse_brush_mask(name_txt or "preview", mask_txt)
        card = _brush_card_html(b.name, b.mask, classify_brush(b), enabled=True, is_custom=True)
        return f'<div style="margin-top:4px;"><strong>Preview:</strong><br>{card}</div>'
    except ValueError as exc:
        return f'<span style="color:#c00;font-size:11px;">⚠ {exc}</span>'


def on_add_brush(name: str, mask_str: str, existing: list, enabled_defaults: list):
    """Add a custom brush to the state list; return updated state, HTML, and message."""
    from drawing_planner import parse_brush_mask
    name = (name or "").strip()
    if not name:
        msg = "⚠️ Please enter a brush name."
        return existing, _render_brush_library_html(enabled_defaults, existing), msg
    if name in [cb["name"] for cb in existing]:
        msg = f"⚠️ A brush named **{name}** already exists."
        return existing, _render_brush_library_html(enabled_defaults, existing), msg
    try:
        parse_brush_mask(name, mask_str or "")
    except ValueError as exc:
        msg = f"⚠️ Invalid mask: {exc}"
        return existing, _render_brush_library_html(enabled_defaults, existing), msg
    new_list = existing + [{"name": name, "mask_str": (mask_str or "").strip()}]
    return new_list, _render_brush_library_html(enabled_defaults, new_list), ""


def on_remove_last_brush(existing: list, enabled_defaults: list):
    """Remove the most recently added custom brush."""
    new_list = existing[:-1] if existing else existing
    return new_list, _render_brush_library_html(enabled_defaults, new_list), ""


# ── Resize-mode callback ─────────────────────────────────────────────────────

def on_resize_mode_change(mode: str):
    """Show/hide scale slider and numerical px inputs based on resize mode."""
    scale_vis     = mode == "Ratio"
    numerical_vis = mode == "Numerical"
    return (
        gr.update(visible=scale_vis),
        gr.update(visible=numerical_vis),
        gr.update(visible=numerical_vis),
    )


# ── Drawing Planner helpers ───────────────────────────────────────────────────

_MAX_DISPLAY_STEPS = 300


def _plan_display_json(plan: dict) -> str:
    """Truncate step list for textbox display; full plan goes to download file."""
    steps = plan["steps"]
    if len(steps) <= _MAX_DISPLAY_STEPS:
        return json.dumps(plan, indent=2)
    display = {
        "summary": plan["summary"],
        "palette": plan["palette"],
        "_note": (
            f"Showing first {_MAX_DISPLAY_STEPS} of {len(steps)} steps. "
            "Download the JSON file for the complete plan."
        ),
        "steps": steps[:_MAX_DISPLAY_STEPS],
    }
    return json.dumps(display, indent=2)


_OBJECTIVE_LABELS = {
    "fidelity":  "Fidelity First",
    "balanced":  "Balanced",
    "min_steps": "Min Steps",
}


def _plan_summary_md(s: dict) -> str:
    obj_key = s.get("objective", "fidelity")
    obj_label = _OBJECTIVE_LABELS.get(obj_key, obj_key)

    rec = s.get("reconstruction") or {}
    exact = rec.get("exact_match")
    ratio = rec.get("pixel_match_ratio")
    mismatch = rec.get("mismatch_count")
    rec_error = rec.get("error")

    if rec_error:
        rec_rows = f"| Validation | ERROR: {rec_error} |\n"
    elif exact is None:
        rec_rows = "| Validation | not available |\n"
    else:
        exact_str = "YES — exact match" if exact else f"NO — {mismatch:,} px differ"
        ratio_str = f"{ratio * 100:.3f}%" if ratio is not None else "n/a"
        required_ratio = rec.get("required_match_ratio")
        required_str = f"{required_ratio * 100:.1f}%" if required_ratio is not None else "n/a"
        repair_used = rec.get("repair_pass_used", False)
        repair_added = rec.get("repair_steps_added", 0)
        exact_cleanup = rec.get("exact_cleanup_used", False)
        stop_reason = rec.get("stop_reason") or "n/a"
        tolerant_ratio = rec.get("color_tolerant_match_ratio")
        mean_err = rec.get("mean_color_error")
        vis_score = rec.get("visual_score")
        tolerant_str = f"{tolerant_ratio * 100:.2f}%" if tolerant_ratio is not None else "n/a"
        mean_err_str = f"{mean_err:.1f}" if mean_err is not None else "n/a"
        vis_score_str = f"{vis_score:.3f}" if vis_score is not None else "n/a"
        repair_row = (
            f"| Repair steps added | {repair_added:,} |\n" if repair_used else ""
        )
        rec_rows = (
            f"| Required match ratio | {required_str} |\n"
            f"| Exact match ratio | {ratio_str} |\n"
            f"| Color-tolerant match | {tolerant_str} |\n"
            f"| Mean color error | {mean_err_str} |\n"
            f"| Visual score | {vis_score_str} |\n"
            f"| Exact match | **{exact_str}** |\n"
            f"| Exact cleanup used | {'YES' if exact_cleanup else 'NO'} |\n"
            f"| Mismatched pixels | {mismatch:,} |\n"
            f"| Stop reason | {stop_reason} |\n"
            + repair_row
        )

    diag = s.get("diagnostics") or {}
    brush_hist = diag.get("brush_usage_histogram") or {}
    hist_str = "  ".join(
        f"{b}: {n}" for b, n in sorted(brush_hist.items(), key=lambda x: -x[1])
    ) if brush_hist else "n/a"
    cleanup_total    = diag.get("cleanup_1x1_total", 0)
    strict           = diag.get("strict_stamps", s.get("stamp_count", 0))
    n_layers         = diag.get("direct_regions", s.get("direct_regions", 0))
    base_cid         = diag.get("base_fill_color_id", s.get("base_fill_color_id", "n/a"))
    base_used        = diag.get("base_fill_used", s.get("base_fill_used", False))
    unpainted        = diag.get("unpainted_pixel_count", 0)
    refinement_used  = diag.get("refinement_stage_used", False)
    stage2_stamps    = diag.get("stage2_stamps", strict)
    stage3_stamps    = diag.get("stage3_stamps", 0)
    stage4_stamps    = diag.get("stage4_stamps", cleanup_total)
    ref_row = f"| Stage 3 stamps (medium) | {stage3_stamps:,} |\n" if refinement_used else ""

    diag_rows = (
        f"| Base fill used | {'YES' if base_used else 'NO'} |\n"
        f"| Base fill colour ID | {base_cid} |\n"
        f"| Colour layers painted | {n_layers:,} |\n"
        f"| Stage 2 stamps (large) | {stage2_stamps:,} |\n"
        + ref_row
        + f"| Stage 4 cleanup stamps | {stage4_stamps:,} |\n"
        f"| Refinement stage used | {'YES' if refinement_used else 'NO'} |\n"
        f"| Unpainted pixels | {unpainted:,} |\n"
        f"| Brush usage | {hist_str} |\n"
    ) if diag else ""

    return (
        "### Plan Summary\n\n"
        "| | |\n|:---|---:|\n"
        f"| Objective | {obj_label} |\n"
        f"| Canvas | {s['canvas_size']['width']} × {s['canvas_size']['height']} px |\n"
        f"| Colors | {s['n_colors']} |\n"
        f"| Total steps | **{s['total_steps']}** |\n"
        f"| Stamp actions | {s['stamp_count']} |\n"
        f"| Fill actions | {s['fill_count']} |\n"
        f"| Color switches | {s['color_switches']} |\n"
        f"| Brush switches | {s['brush_switches']} |\n"
        f"| **Total cost** | **{s['total_cost']}** |\n"
        "\n### Reconstruction Quality\n\n"
        "| | |\n|:---|---:|\n"
        + rec_rows
        + "\n### Brush Diagnostics\n\n"
        "| | |\n|:---|---:|\n"
        + diag_rows
    )


# ── Drawing Planner callbacks ─────────────────────────────────────────────────

_OBJECTIVE_MATCH_DEFAULTS = {
    "Fidelity First": 1.0,
    "Balanced":       0.92,
    "Min Steps":      0.82,
}


def on_objective_change(objective):
    """Update the min_match_ratio slider default when the objective changes."""
    return gr.update(value=_OBJECTIVE_MATCH_DEFAULTS.get(objective, 1.0))


def on_plan(
    planner_img,
    use_simplified,
    result_state_val,
    resize_mode,           # "Original" | "Scale %" | "Custom px"
    canvas_scale,          # scale percentage (only used when resize_mode == "Scale %")
    canvas_w,
    canvas_h,
    planner_n_colors,
    allow_fill,
    stamp_cost,
    fill_cost,
    color_switch,
    brush_switch,
    objective,
    min_match_ratio,
    enabled_brush_names,
    custom_brushes_val,
    progress=gr.Progress(track_tqdm=False),
):
    """
    Plain (non-generator) callback: generates a drawing plan, simulates it,
    and returns once.

    Outputs (7): planner_status_md | plan_json_output | plan_summary_md |
                 plan_dl_btn | plan_btn | sim_target_img | sim_result_img
    """
    _OBJ_MAP = {
        "Fidelity First": "fidelity",
        "Balanced":       "balanced",
        "Min Steps":      "min_steps",
    }
    obj_key = _OBJ_MAP.get(objective or "Fidelity First", "fidelity")
    def _fwd(frac: float, desc: str) -> None:
        try:
            progress(frac, desc=desc)
        except Exception:
            pass

    def _fwd_plan(frac: float, desc: str) -> None:
        _fwd(0.02 + frac * 0.73, desc)

    def _fwd_sim(frac: float, desc: str) -> None:
        _fwd(0.75 + frac * 0.20, desc)

    _fwd(0.02, "Starting planner…")

    # ── Resolve target image ──────────────────────────────────────────────────
    if use_simplified:
        if result_state_val is None:
            hint = (
                " Note: SAFE_OUTPUT_MODE=True in config.py prevents state storage — "
                "set it to False and re-run the Simplifier."
                if config.SAFE_OUTPUT_MODE else ""
            )
            raise gr.Error(
                "No simplified image available. Run the Simplifier tab first, then "
                "come back and check 'Use simplified image'." + hint
            )
        # State is now a dict: {"simplified": PIL, "simplified_path": str, ...}
        # Legacy fallback: also handle old PipelineResult objects in state.
        if isinstance(result_state_val, dict):
            target_pil = result_state_val.get("simplified")
        else:
            target_pil = getattr(result_state_val, "simplified", None)

        if target_pil is None:
            raise gr.Error(
                "Simplified image missing from session. Re-run the Simplifier tab."
            )
        is_simplified = True
        log.info("[PLANNER] using simplified image  size=%s", target_pil.size)
    else:
        if planner_img is None:
            raise gr.Error("Please upload an image in the Drawing Planner tab.")
        if isinstance(planner_img, Image.Image):
            target_pil = planner_img.copy().convert("RGB")  # force-load + detach from temp file
        elif isinstance(planner_img, np.ndarray):
            arr = np.ascontiguousarray(planner_img, dtype=np.uint8)
            if arr.ndim == 2:
                arr = np.stack([arr] * 3, axis=-1)
            elif arr.ndim == 3 and arr.shape[2] == 4:
                arr = arr[:, :, :3]
            target_pil = Image.fromarray(arr, mode="RGB")
        elif isinstance(planner_img, str):
            with Image.open(planner_img) as _f:
                target_pil = _f.copy().convert("RGB")
        elif isinstance(planner_img, dict):
            _path = planner_img.get("path") or planner_img.get("name") or ""
            if not _path:
                raise gr.Error(f"Unexpected Gradio image format: {list(planner_img)}")
            with Image.open(_path) as _f:
                target_pil = _f.copy().convert("RGB")
        else:
            raise gr.Error(f"Unexpected image type: {type(planner_img).__name__}")
        is_simplified = False
        log.info("[PLANNER] using uploaded image  size=%s", target_pil.size)

    # ── Resolve canvas dimensions ─────────────────────────────────────────────
    orig_w, orig_h = target_pil.size
    if resize_mode == "Ratio":
        scale = float(canvas_scale or 100) / 100.0
        cw = max(1, round(orig_w * scale))
        ch = max(1, round(orig_h * scale))
    else:  # "Numerical" or unset
        cw_in = int(canvas_w or 0)
        ch_in = int(canvas_h or 0)
        if cw_in == 0 and ch_in == 0:
            cw, ch = orig_w, orig_h
        elif cw_in > 0 and ch_in > 0:
            cw, ch = cw_in, ch_in
        else:
            raise gr.Error(
                "Canvas width and height must both be 0 (original size) "
                "or both be positive integers."
            )

    # ── Build brush library from UI selections ────────────────────────────────
    brush_lib = _build_brush_library(enabled_brush_names, custom_brushes_val)

    # ── Run planner ───────────────────────────────────────────────────────────
    try:
        plan, planner_target_arr = run_planner(
            target_image=target_pil,
            canvas_w=cw,
            canvas_h=ch,
            is_simplified=is_simplified,
            n_colors=max(2, int(planner_n_colors or 16)),
            allow_fill=bool(allow_fill),
            stamp_cost=float(stamp_cost or 1.0),
            fill_cost=float(fill_cost or 2.0),
            color_switch_penalty=float(color_switch or 3.0),
            brush_switch_penalty=float(brush_switch or 1.0),
            objective=obj_key,
            target_match_ratio=float(min_match_ratio) if min_match_ratio is not None else None,
            brush_library=brush_lib,
            progress_callback=_fwd_plan,
        )
    except Exception as exc:
        log.exception("Planner error")
        raise gr.Error(f"Planning failed: {exc}") from exc

    # planner_target_arr is the (H, W, 3) uint8 RGB of the planner's quantized
    # target canvas — the canonical reference for reconstruction quality.
    # Use it as the display target in sim_target_img (not a PIL resize) so the
    # user sees exactly what the planner tried to reproduce.
    target_arr = planner_target_arr  # may be None if run_planner raised internally

    # ── Simulate for display (second pass; validation metrics already in plan) ──
    _fwd(0.75, "Simulating drawing plan…")
    try:
        sim_arr = simulate_plan(plan, progress_callback=_fwd_sim)
        log.info("[PLANNER] display simulation complete  shape=%s", sim_arr.shape)
    except Exception as exc:
        log.error("[PLANNER] display simulation failed: %s", exc)
        sim_arr = None

    # Log reconstruction metrics from the validation pass inside run_planner()
    rec = (plan.get("summary") or {}).get("reconstruction") or {}
    if rec.get("exact_match") is not None:
        log.info(
            "[PLANNER] reconstruction: matched=%s/%s (%.3f%%)  exact=%s  "
            "repair_used=%s  repair_steps=%s  objective=%s",
            rec.get("pixel_match_count"), rec.get("total_pixels"),
            100.0 * (rec.get("pixel_match_ratio") or 0.0),
            rec.get("exact_match"),
            rec.get("repair_pass_used"), rec.get("repair_steps_added"),
            obj_key,
        )

    _fwd(0.95, "Saving plan file…")

    full_json = json.dumps(plan, indent=2)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix="_drawing_plan.json", delete=False, encoding="utf-8"
    ) as f:
        f.write(full_json)
        tmp_path = f.name

    s = plan["summary"]
    rec = s.get("reconstruction") or {}
    exact = rec.get("exact_match")
    ratio = rec.get("pixel_match_ratio")
    rec_str = ""
    if exact is not None:
        if exact:
            rec_str = "  Reconstruction: exact match."
        elif ratio is not None:
            rec_str = f"  Reconstruction: {ratio * 100:.2f}% match ({rec.get('mismatch_count', '?')} px differ)."
    status = (
        f"[{_OBJECTIVE_LABELS.get(obj_key, obj_key)}] "
        f"Plan ready — {s['total_steps']} steps "
        f"({s['stamp_count']} stamps, {s['fill_count']} fills, "
        f"cost {s['total_cost']}).{rec_str}"
    )
    log.info("[PLANNER] %s  json=%s", status, tmp_path)

    # 7-element return — must match len(plan_all_outputs) exactly.
    return (
        status,
        _plan_display_json(plan),
        _plan_summary_md(s),
        gr.update(value=tmp_path, visible=True),
        gr.update(interactive=True),   # plan_btn restore — regression guard
        target_arr,                    # sim_target_img
        sim_arr,                       # sim_result_img
    )


def on_plan_reset():
    """Restore all planner controls and outputs to initial state."""
    return (
        gr.update(value=None),                        # planner_image_input
        False,                                        # use_simplified_check
        gr.update(value=0, visible=True),             # canvas_w_num
        gr.update(value=0, visible=True),             # canvas_h_num
        16,                                           # planner_n_colors_sl
        True,                                         # allow_fill_check
        "Fidelity First",                             # objective_radio
        1.0,                                          # min_match_ratio_sl
        1.0,                                          # stamp_cost_num
        2.0,                                          # fill_cost_num
        3.0,                                          # color_switch_num
        1.0,                                          # brush_switch_num
        "",                                           # planner_status_md
        "",                                           # plan_json_output
        "",                                           # plan_summary_md
        gr.update(value=None, visible=False),         # plan_dl_btn
        gr.update(value=None),                        # sim_target_img
        gr.update(value=None),                        # sim_result_img
        _DEFAULT_BRUSH_VALUES,                        # default_brushes_check
        [],                                           # custom_brushes_state
        _render_brush_library_html(_DEFAULT_BRUSH_VALUES, []),  # brush_library_html
        "",                                           # custom_brush_msg_md
        "",                                           # custom_brush_preview_html
        "Numerical",                                  # resize_mode_radio
        gr.update(value=100, visible=False),          # canvas_scale_sl
    )


# ── UI layout ─────────────────────────────────────────────────────────────────

def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Fill-Friendly Image Tools") as demo:

        # result_state is defined outside the tabs so the Planner tab can read
        # the simplified image produced by the Simplifier tab.
        result_state = gr.State(None)

        gr.Markdown("""
# Fill-Friendly Image Tools
**Simplify images into colour regions — then compute an optimised brush-and-fill drawing plan.**
        """)

        with gr.Tabs():

            # ══════════════════════════════════════════════════════════════════
            #  Tab 1 — Simplifier
            # ══════════════════════════════════════════════════════════════════
            with gr.Tab("Simplifier"):

                status_md = gr.Markdown("")

                with gr.Row(equal_height=False):

                    # ── Left panel: controls ──────────────────────────────────
                    with gr.Column(scale=1, min_width=320):

                        image_input = gr.Image(
                            type="numpy",
                            label="Upload Image",
                            sources=["upload"],
                            height=270,
                        )

                        n_colors_sl = gr.Slider(
                            2, 256,
                            value=config.N_COLORS_DEFAULT,
                            step=1,
                            label="Number of Colors",
                            info="How many distinct fill colours the output uses.",
                        )

                        color_strategy_radio = gr.Radio(
                            choices=["Mean", "Mode"],
                            value=config.COLOR_STRATEGY_DEFAULT.capitalize(),
                            label="Region Color Strategy",
                            info=(
                                "Mean — averaged colour, smooth blocks  |  "
                                "Mode — dominant colour, poster-like blocks"
                            ),
                        )

                        algo_radio = gr.Radio(
                            choices=["KMeans", "SLIC + Boundary-Aware"],
                            value=config.ALGORITHM_DEFAULT,
                            label="Simplification Algorithm",
                            info=(
                                "KMeans — fast, global colour clustering  |  "
                                "SLIC + Boundary-Aware — slower, respects object edges"
                            ),
                        )

                        preset_radio = gr.Radio(
                            choices=["Detail Preserving", "Balanced", "Strong Simplification"],
                            value="Balanced",
                            label="Detail Preset",
                            info=(
                                "Quick-start presets — adjusts all advanced parameters at once. "
                                "Fine-tune in Advanced Settings afterwards."
                            ),
                        )

                        gr.Markdown("**Output Size** — enter 0 to keep original resolution")
                        with gr.Row():
                            output_w_num = gr.Number(
                                value=config.OUTPUT_WIDTH_DEFAULT,
                                minimum=0, maximum=8000, precision=0,
                                label="Output Width (px)", info="0 = original",
                            )
                            output_h_num = gr.Number(
                                value=config.OUTPUT_HEIGHT_DEFAULT,
                                minimum=0, maximum=8000, precision=0,
                                label="Output Height (px)", info="0 = original",
                            )
                        resize_strategy_radio = gr.Radio(
                            choices=["Before simplification", "After simplification"],
                            value="Before simplification",
                            label="Resize Timing",
                            info=(
                                "Before — resize input first (faster).  "
                                "After — simplify at full resolution then resize (higher quality)."
                            ),
                        )

                        with gr.Accordion("Advanced Settings", open=False):
                            spatial_sl = gr.Slider(
                                2, 30, value=config.SPATIAL_RADIUS_DEFAULT, step=1,
                                label="Spatial Smoothing Radius",
                                info="How far to blend — larger keeps fewer small details",
                            )
                            color_sl = gr.Slider(
                                5, 60, value=config.COLOR_RADIUS_DEFAULT, step=1,
                                label="Color Smoothing Radius",
                                info="How different colours can be and still merge",
                            )
                            iter_sl = gr.Slider(
                                0, 4, value=config.SMOOTHING_ITERATIONS_DEFAULT, step=1,
                                label="Smoothing Passes",
                                info="0 = skip smoothing (fastest). More passes = smoother.",
                            )
                            n_superpixels_sl = gr.Slider(
                                100, 3000, value=config.N_SUPERPIXELS_DEFAULT, step=50,
                                label="Region Granularity (superpixels)",
                                info="More regions = finer colour clusters.",
                            )
                            compactness_sl = gr.Slider(
                                0.5, 40.0, value=config.SLIC_COMPACTNESS_DEFAULT, step=0.5,
                                label="SLIC Compactness",
                                info=(
                                    "Low (~2–5): follow colour boundaries.  "
                                    "High (~15–30): regular/square superpixels."
                                ),
                            )
                            min_region_sl = gr.Slider(
                                1, 200, value=config.MIN_REGION_SIZE_DEFAULT, step=1,
                                label="Minimum Region Size (px)",
                                info="Regions smaller than this are absorbed by neighbours",
                            )
                            thickness_sl = gr.Slider(
                                1, 5, value=config.OUTLINE_THICKNESS_DEFAULT, step=1,
                                label="Outline Thickness",
                            )
                            boundary_sl = gr.Slider(
                                0.0, 5.0, value=config.BOUNDARY_WEIGHT_DEFAULT, step=0.25,
                                label="Boundary Sensitivity (SLIC + Boundary-Aware only)",
                                info=(
                                    "0 = colour-only.  2 = strong resistance (default).  "
                                    "5 = very strong — preserves faint boundaries."
                                ),
                            )
                            debug_check = gr.Checkbox(
                                value=config.DEBUG_MODE,
                                label=(
                                    f"Debug mode — save intermediate images to "
                                    f"./{config.DEBUG_OUTPUT_DIR}/"
                                ),
                            )

                        with gr.Row():
                            process_btn = gr.Button("Process Image", variant="primary")
                            reset_btn   = gr.Button("Reset")

                        gr.Markdown("### Downloads")
                        gr.Markdown("_Buttons appear after processing (mode D only)._")
                        with gr.Row():
                            dl_simplified = gr.DownloadButton("Simplified", visible=False)
                            dl_outline    = gr.DownloadButton("Outline",    visible=False)
                        with gr.Row():
                            dl_overlay = gr.DownloadButton("Overlay", visible=False)
                            dl_palette = gr.DownloadButton("Palette", visible=False)
                        dl_zip = gr.DownloadButton(
                            "All Outputs (ZIP)", visible=False, variant="secondary"
                        )

                    # ── Right panel: output previews ──────────────────────────
                    with gr.Column(scale=2):
                        with gr.Row():
                            out_original   = gr.Image(label="Original",   interactive=False, height=240)
                            out_simplified = gr.Image(label="Simplified", interactive=False, height=240)
                        with gr.Row():
                            out_outline    = gr.Image(label="Outline",    interactive=False, height=240)
                            out_overlay    = gr.Image(label="Overlay",    interactive=False, height=240)
                        out_palette = gr.Image(label="Color Palette", interactive=False, height=100)

                # ── Simplifier event wiring ───────────────────────────────────
                # ── MANDATORY REGRESSION CHECK after every app.py change ──────
                # 1. After processing, output images appear.
                # 2. Page stays interactive — sliders, radios, image_input work.
                # 3. Process button is re-enabled immediately after run.
                # 4. Reset button works instantly (queue=False — never gets locked).
                # 5. A second run after a completed run works without page reload.
                # 6. No white screen, no invisible overlay blocking clicks.
                #    Browser check: DevTools → Elements → search for any element
                #    with pointer-events:none or a fixed-position loading overlay
                #    that is not removed after the run completes.
                # 7. No JS errors in browser console after render.
                #
                # Architecture invariants — NEVER violate:
                #  - on_process is a plain function with ONE return — no generator,
                #    no .then() chain.  Both patterns lock all inputs until done.
                #  - all_outputs has exactly 15 entries matching on_process's return.
                #  - process_btn / reset_btn / image_input are in all_outputs for
                #    explicit interactive=True — Gradio 6 Tabs do not auto-restore.
                #  - reset_btn.click uses queue=False.
                # ─────────────────────────────────────────────────────────────
                all_inputs = [
                    image_input, n_colors_sl, color_strategy_radio, algo_radio,
                    spatial_sl, color_sl, iter_sl, n_superpixels_sl, compactness_sl,
                    min_region_sl, thickness_sl, boundary_sl,
                    output_w_num, output_h_num, resize_strategy_radio, debug_check,
                ]
                # ── REGRESSION GUARD — all_outputs must stay in sync with on_process ──
                # on_process returns 15 values; this list must have exactly 15 entries.
                # process_btn / reset_btn / image_input are included so Gradio receives
                # an EXPLICIT interactive=True for each — do NOT remove them.
                # Gradio 6 does not reliably auto-restore inputs inside gr.Tabs.
                all_outputs = [
                    status_md,                                      # 1
                    out_original, out_simplified,                   # 2, 3
                    out_outline, out_overlay, out_palette,          # 4, 5, 6
                    result_state,                                   # 7
                    dl_simplified, dl_outline,                      # 8, 9
                    dl_overlay, dl_palette, dl_zip,                 # 10, 11, 12
                    process_btn,   # explicit interactive=True      # 13
                    reset_btn,     # explicit interactive=True      # 14
                    image_input,   # explicit interactive=True      # 15
                ]

                preset_radio.change(
                    fn=on_preset_change,
                    inputs=[preset_radio],
                    outputs=[
                        n_colors_sl, spatial_sl, color_sl, iter_sl,
                        n_superpixels_sl, min_region_sl, compactness_sl, boundary_sl,
                    ],
                )

                process_btn.click(fn=on_process, inputs=all_inputs, outputs=all_outputs)

                reset_btn.click(
                    fn=on_reset,
                    queue=False,
                    outputs=[
                        image_input,
                        n_colors_sl, color_strategy_radio, algo_radio, preset_radio,
                        spatial_sl, color_sl, iter_sl,
                        n_superpixels_sl, compactness_sl, min_region_sl, thickness_sl,
                        boundary_sl,
                        output_w_num, output_h_num, resize_strategy_radio,
                        debug_check,
                        status_md,
                        out_original, out_simplified, out_outline, out_overlay, out_palette,
                        dl_simplified, dl_outline, dl_overlay, dl_palette, dl_zip,
                        result_state,
                    ],
                )

            # ══════════════════════════════════════════════════════════════════
            #  Tab 2 — Drawing Planner
            # ══════════════════════════════════════════════════════════════════
            with gr.Tab("Drawing Planner"):

                gr.Markdown("""
### Drawing Planner
Computes a step-by-step brush-and-fill plan using greedy layered painting.

**How it works:** Fills the whole canvas with the most frequent colour first (no white holes),
then layers remaining colours largest-to-smallest using large brushes where possible.
Balanced and Min Steps stop once the target match ratio is reached.
Fidelity First adds a 1×1 pixel cleanup pass for exact reconstruction.

**Brushes:** pixel · cross 3×3 · square 3×3 · diamond 7×7 · square 7×7 · custom — all configurable in the Brush Library section below.

**Workflow:** Run the Simplifier → switch here and check _Use simplified image_,
or upload any image directly and set a target canvas size.
                """)

                planner_status_md = gr.Markdown("")

                with gr.Row(equal_height=False):

                    # ── Left panel: controls ──────────────────────────────────
                    with gr.Column(scale=1, min_width=320):

                        planner_image_input = gr.Image(
                            type="numpy",
                            label="Upload Image (for direct planning)",
                            sources=["upload"],
                            height=200,
                        )

                        use_simplified_check = gr.Checkbox(
                            value=False,
                            label="Use simplified image from Simplifier tab",
                            info=(
                                "When checked, the upload above is ignored and the "
                                "Simplifier's output is used as the drawing target."
                            ),
                        )

                        resize_mode_radio = gr.Radio(
                            choices=["Numerical", "Ratio"],
                            value="Numerical",
                            label="Canvas Size Mode",
                            info=(
                                "Numerical — enter exact pixel dimensions "
                                "(0 × 0 = original size).  "
                                "Ratio — scale by percentage of original."
                            ),
                        )
                        canvas_scale_sl = gr.Slider(
                            minimum=10, maximum=400, value=100, step=5,
                            label="Resize Ratio (%)",
                            info="100% = original size. 50% = half size. 200% = double size.",
                            visible=False,
                        )
                        with gr.Row():
                            canvas_w_num = gr.Number(
                                value=0, minimum=0, maximum=4000, precision=0,
                                label="Canvas Width (px)",
                                info="0 × 0 = original size",
                                visible=True,
                            )
                            canvas_h_num = gr.Number(
                                value=0, minimum=0, maximum=4000, precision=0,
                                label="Canvas Height (px)",
                                info="Both must be 0 or both positive",
                                visible=True,
                            )

                        objective_radio = gr.Radio(
                            choices=["Fidelity First", "Balanced", "Min Steps"],
                            value="Fidelity First",
                            label="Planning Objective",
                            info=(
                                "Fidelity First — exact reconstruction; repair until 100% match.  "
                                "Balanced — strict for small regions, loose for large; "
                                "stops at ~95% match (fewer steps).  "
                                "Min Steps — fewest steps; stops at ~85% match."
                            ),
                        )

                        min_match_ratio_sl = gr.Slider(
                            minimum=0.50,
                            maximum=1.00,
                            value=1.0,
                            step=0.01,
                            label="Minimum Match Ratio",
                            info=(
                                "Fraction of pixels that must match the target. "
                                "Auto-set by objective (100% / 95% / 85%). "
                                "Fidelity First always uses 100% regardless of this value."
                            ),
                        )

                        planner_n_colors_sl = gr.Slider(
                            2, 64, value=16, step=1,
                            label="Colors (raw image only)",
                            info=(
                                "Number of quantized colours when planning from a raw upload. "
                                "Ignored when 'Use simplified image' is checked."
                            ),
                        )

                        allow_fill_check = gr.Checkbox(
                            value=True,
                            label="Allow fill operations",
                            info=(
                                "Enable flood-fill for large, compact regions. "
                                "Often reduces total step count significantly."
                            ),
                        )

                        with gr.Accordion("Brush Library", open=False):
                            gr.Markdown(
                                "Choose which brushes the planner may use. "
                                "Each objective stage selects from this set by size category — "
                                "large (>15 px), medium (2–15 px), small (1 px). "
                                "Disabled brushes are shown faded."
                            )

                            # Visual grid: all brushes (default + custom) with previews.
                            brush_library_html = gr.HTML(
                                value=_render_brush_library_html(_DEFAULT_BRUSH_VALUES, [])
                            )

                            default_brushes_check = gr.CheckboxGroup(
                                choices=_DEFAULT_BRUSH_CHOICES,
                                value=_DEFAULT_BRUSH_VALUES,
                                label="Enable / disable default brushes",
                                info="Uncheck to remove a brush from all objectives.",
                            )

                            gr.Markdown("#### Add Custom Brush")
                            gr.Markdown(
                                "Type a 0/1 mask — one row per line, `0` = empty cell, "
                                "`1` = active cell. Rows must all be the same width. "
                                "A live preview appears as you type."
                            )
                            with gr.Row():
                                custom_brush_name_txt = gr.Textbox(
                                    label="Brush name",
                                    placeholder="my_brush",
                                    scale=1,
                                )
                                custom_brush_mask_txt = gr.Textbox(
                                    label="0/1 mask (one row per line)",
                                    placeholder="010\n111\n010",
                                    lines=5,
                                    scale=2,
                                )
                            custom_brush_preview_html = gr.HTML("")
                            with gr.Row():
                                add_brush_btn   = gr.Button("Add Brush",          scale=1)
                                remove_last_btn = gr.Button("Remove Last Brush",  scale=1)
                            custom_brush_msg_md  = gr.Markdown("")
                            custom_brushes_state = gr.State([])

                        with gr.Accordion("Cost Settings", open=False):
                            gr.Markdown(
                                "These weights control which strategy is chosen per region "
                                "and the total-cost estimate in the summary."
                            )
                            stamp_cost_num = gr.Number(
                                value=1.0, minimum=0.1, maximum=100.0,
                                label="Stamp cost",
                                info="Cost of one brush stamp action.",
                            )
                            fill_cost_num = gr.Number(
                                value=2.0, minimum=0.1, maximum=100.0,
                                label="Fill cost",
                                info="Cost of one flood-fill action.",
                            )
                            color_switch_num = gr.Number(
                                value=3.0, minimum=0.0, maximum=100.0,
                                label="Color switch penalty",
                                info="Extra cost each time the active color changes.",
                            )
                            brush_switch_num = gr.Number(
                                value=1.0, minimum=0.0, maximum=100.0,
                                label="Brush switch penalty",
                                info="Extra cost each time the active brush changes.",
                            )

                        with gr.Row():
                            plan_btn          = gr.Button("Generate Plan", variant="primary")
                            planner_reset_btn = gr.Button("Reset")

                        plan_dl_btn = gr.DownloadButton(
                            "Download Plan JSON", visible=False, variant="secondary"
                        )

                    # ── Right panel: outputs ──────────────────────────────────
                    with gr.Column(scale=2):
                        with gr.Row():
                            sim_target_img = gr.Image(
                                label="Target (canvas size)",
                                interactive=False,
                                height=280,
                            )
                            sim_result_img = gr.Image(
                                label="Simulated Result",
                                interactive=False,
                                height=280,
                            )
                        plan_summary_md = gr.Markdown("")
                        plan_json_output = gr.Textbox(
                            label="Drawing Plan (JSON)",
                            lines=22,
                            max_lines=50,
                            placeholder=(
                                "The plan will appear here after clicking Generate Plan.\n\n"
                                "Large plans are truncated in this view — "
                                "use Download Plan JSON for the complete file."
                            ),
                        )

                # ── Planner event wiring ──────────────────────────────────────
                # Same architecture rules as the Simplifier:
                #  - on_plan is a plain single-return function.
                #  - plan_btn is in plan_all_outputs for explicit interactive=True.
                #  - planner_reset_btn.click uses queue=False.
                plan_inputs = [
                    planner_image_input,                 # 1  → planner_img
                    use_simplified_check,                # 2  → use_simplified
                    result_state,                        # 3  → result_state_val
                    resize_mode_radio,                   # 4  → resize_mode
                    canvas_scale_sl,                     # 5  → canvas_scale
                    canvas_w_num, canvas_h_num,          # 6, 7 → canvas_w, canvas_h
                    planner_n_colors_sl,                 # 8  → planner_n_colors
                    allow_fill_check,                    # 9  → allow_fill
                    stamp_cost_num, fill_cost_num,       # 10, 11 → stamp_cost, fill_cost
                    color_switch_num, brush_switch_num,  # 12, 13 → color_switch, brush_switch
                    objective_radio,                     # 14 → objective
                    min_match_ratio_sl,                  # 15 → min_match_ratio
                    default_brushes_check,               # 16 → enabled_brush_names
                    custom_brushes_state,                # 17 → custom_brushes_val
                ]
                # ── REGRESSION GUARD — plan_all_outputs must stay in sync with on_plan ──
                # on_plan returns 7 values; this list must have exactly 7 entries.
                plan_all_outputs = [
                    planner_status_md,      # 1
                    plan_json_output,       # 2
                    plan_summary_md,        # 3
                    plan_dl_btn,            # 4
                    plan_btn,               # 5  explicit interactive=True restore
                    sim_target_img,         # 6
                    sim_result_img,         # 7
                ]
                plan_reset_outputs = [
                    planner_image_input,    # 1
                    use_simplified_check,   # 2
                    canvas_w_num,           # 3  (value + visible=False)
                    canvas_h_num,           # 4  (value + visible=False)
                    planner_n_colors_sl,    # 5
                    allow_fill_check,       # 6
                    objective_radio,        # 7
                    min_match_ratio_sl,     # 8
                    stamp_cost_num, fill_cost_num,       # 9, 10
                    color_switch_num, brush_switch_num,  # 11, 12
                    planner_status_md,      # 13
                    plan_json_output,       # 14
                    plan_summary_md,        # 15
                    plan_dl_btn,            # 16
                    sim_target_img,         # 17
                    sim_result_img,         # 18
                    default_brushes_check,  # 19
                    custom_brushes_state,   # 20
                    brush_library_html,     # 21
                    custom_brush_msg_md,    # 22
                    custom_brush_preview_html,  # 23
                    resize_mode_radio,      # 24
                    canvas_scale_sl,        # 25  (value + visible=False)
                ]

                plan_btn.click(
                    fn=on_plan,
                    inputs=plan_inputs,
                    outputs=plan_all_outputs,
                )

                planner_reset_btn.click(
                    fn=on_plan_reset,
                    queue=False,
                    outputs=plan_reset_outputs,
                )

                objective_radio.change(
                    fn=on_objective_change,
                    inputs=[objective_radio],
                    outputs=[min_match_ratio_sl],
                    queue=False,
                )

                resize_mode_radio.change(
                    fn=on_resize_mode_change,
                    inputs=[resize_mode_radio],
                    outputs=[canvas_scale_sl, canvas_w_num, canvas_h_num],
                    queue=False,
                )

                default_brushes_check.change(
                    fn=on_brush_library_update,
                    inputs=[default_brushes_check, custom_brushes_state],
                    outputs=[brush_library_html],
                    queue=False,
                )

                add_brush_btn.click(
                    fn=on_add_brush,
                    inputs=[custom_brush_name_txt, custom_brush_mask_txt,
                            custom_brushes_state, default_brushes_check],
                    outputs=[custom_brushes_state, brush_library_html, custom_brush_msg_md],
                    queue=False,
                )

                remove_last_btn.click(
                    fn=on_remove_last_brush,
                    inputs=[custom_brushes_state, default_brushes_check],
                    outputs=[custom_brushes_state, brush_library_html, custom_brush_msg_md],
                    queue=False,
                )

                custom_brush_mask_txt.change(
                    fn=on_custom_mask_change,
                    inputs=[custom_brush_name_txt, custom_brush_mask_txt],
                    outputs=[custom_brush_preview_html],
                    queue=False,
                )

                custom_brush_name_txt.change(
                    fn=on_custom_mask_change,
                    inputs=[custom_brush_name_txt, custom_brush_mask_txt],
                    outputs=[custom_brush_preview_html],
                    queue=False,
                )

    return demo


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    log.info(
        "Starting Fill-Friendly Image Tools  OUTPUT_LEVEL=%r  PREVIEW_DISPLAY_MAX_PX=%d",
        config.OUTPUT_LEVEL,
        config.PREVIEW_DISPLAY_MAX_PX,
    )
    demo = build_ui()
    demo.launch(theme=gr.themes.Soft())
