"""
Master pipeline: orchestrates both algorithm paths and produces Gradio-ready PIL images.

Two algorithm paths share Stages A (smoothing) and B (SLIC superpixels), then
diverge for the clustering/merging stages, and re-join at Stages G–I (outline,
overlay, palette) and the final PIL conversion / file-save / ZIP phases.

──────────────────────────────────────────────────────────────────────────────
Algorithm 1 — KMeans  (original pipeline)
──────────────────────────────────────────────────────────────────────────────
A  Edge-preserving smoothing          smoothing.py
B  SLIC superpixel generation         superpixels.py
C  Region features + K-means          region_kmeans.py
D  Pixel label map (LUT)              region_kmeans.py
E  Small region cleanup               region_merge.py
F  Colour strategy (mean / mode)      region_kmeans.py

──────────────────────────────────────────────────────────────────────────────
Algorithm 2 — SLIC + Boundary-Aware
──────────────────────────────────────────────────────────────────────────────
A  Edge-preserving smoothing          smoothing.py
B  SLIC superpixel generation         superpixels.py
C  Build RAG (adjacency + gradients)  rag_merge.py
D  Boundary-aware greedy merge        rag_merge.py
E  Pixel label map + small cleanup    rag_merge.py + region_merge.py
F  Colour strategy (mean / mode)      region_kmeans.py

──────────────────────────────────────────────────────────────────────────────
Shared tail
──────────────────────────────────────────────────────────────────────────────
G  Region-boundary outline            outline.py
H  Outline-over-colour overlay        overlay.py
I  Colour palette swatch strip        palette.py
   PIL conversion, resize, save, ZIP

Colour-space contract
─────────────────────
All numpy arrays are BGR uint8 (OpenCV convention).
Every PIL image in PipelineResult is 3-channel RGB.
Grayscale arrays are converted via gray_to_rgb_pil() to avoid L-mode bugs.
"""

from __future__ import annotations

import logging
import os
import tempfile
import time
import zipfile
from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple

import numpy as np
from PIL import Image

from .smoothing import smooth_image
from .superpixels import generate_superpixels
from .region_kmeans import (
    compute_region_features,
    cluster_regions,
    build_label_map,
    apply_color_strategy,
)
from .region_merge import merge_small_regions
from .rag_merge import build_rag, merge_regions_ba, assign_pixel_labels
from .outline import extract_outline
from .overlay import create_overlay
from .palette import create_palette, create_palette_grid
from .utils import (
    pil_to_bgr,
    bgr_to_rgb_pil,
    gray_to_rgb_pil,
    validate_image_array,
    validate_label_map,
    save_debug_image,
    log_array_stats,
)

log = logging.getLogger(__name__)

ProgressFn = Callable[[float, str], None]

_PREVIEW_MAX_PX = 800


# ── Result container ──────────────────────────────────────────────────────────

@dataclass
class PipelineResult:
    """All pipeline outputs as 3-channel RGB PIL images, ready for Gradio."""

    # Full-resolution images — written to disk for download buttons.
    simplified: Image.Image
    outline: Image.Image
    overlay: Image.Image
    palette: Image.Image

    # Display-sized preview PIL images — capped at _PREVIEW_MAX_PX.
    simplified_preview: Image.Image = field(default=None)
    outline_preview: Image.Image    = field(default=None)
    overlay_preview: Image.Image    = field(default=None)
    palette_preview: Image.Image    = field(default=None)

    # Full-resolution download file paths.
    simplified_path: str = field(default="")
    outline_path:    str = field(default="")
    overlay_path:    str = field(default="")
    palette_path:    str = field(default="")
    zip_path:        str = field(default="")


# ── Internal helpers ──────────────────────────────────────────────────────────

def _save_output(img: Image.Image, filename: str) -> str:
    path = os.path.join(tempfile.gettempdir(), filename)
    img.save(path, format="PNG")
    log.debug("[save_png] %s", path)
    return path


def _pil_spec(img: Image.Image) -> str:
    if img is None:
        return "None"
    return f"PIL mode={img.mode} size={img.size}"


def _resize_for_preview(img: Image.Image, max_px: int = _PREVIEW_MAX_PX) -> Image.Image:
    """Return a display-sized copy, preserving aspect ratio."""
    w, h = img.size
    if max(w, h) <= max_px:
        return img
    scale = max_px / max(w, h)
    return img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)


def _log_result_diagnostics(result: PipelineResult) -> None:
    if not log.isEnabledFor(logging.DEBUG):
        return
    log.debug("─── PipelineResult ───────────────────────────────────────")
    for attr in ("simplified", "outline", "overlay", "palette",
                 "simplified_preview", "outline_preview",
                 "overlay_preview", "palette_preview"):
        log.debug("  %-22s: %s", attr, _pil_spec(getattr(result, attr)))
    for attr in ("simplified_path", "outline_path", "overlay_path",
                 "palette_path", "zip_path"):
        p = getattr(result, attr)
        log.debug("  %-22s: %s  exists=%s", attr, p, os.path.exists(p))
    log.debug("──────────────────────────────────────────────────────────")


def _compute_target_size(
    w: int, h: int, target_w: int, target_h: int
) -> Optional[Tuple[int, int]]:
    """Return (out_w, out_h) PIL tuple, or None if no resize is requested."""
    if target_w <= 0 and target_h <= 0:
        return None
    if target_w > 0 and target_h > 0:
        return (target_w, target_h)
    if target_w > 0:
        return (target_w, max(1, round(h * target_w / w)))
    return (max(1, round(w * target_h / h)), target_h)


# ── Public entry point ────────────────────────────────────────────────────────

def run_pipeline(
    pil_image:           Optional[Image.Image],
    n_colors:            int,
    spatial_radius:      int,
    color_radius:        int,
    smoothing_iterations: int,
    n_superpixels:       int,
    min_region_size:     int,
    outline_thickness:   int,
    color_strategy:      str   = "mean",
    algorithm:           str   = "kmeans",
    boundary_weight:     float = 2.0,
    slic_compactness:    float = 10.0,
    output_width:        int   = 0,
    output_height:       int   = 0,
    resize_strategy:     str   = "before",
    debug:               bool  = False,
    debug_dir:           str   = "debug_outputs",
    progress_callback:   Optional[ProgressFn] = None,
) -> PipelineResult:
    """
    Run the fill-friendly simplification pipeline with the chosen algorithm.

    Args:
        pil_image:            RGB PIL image from Gradio.
        n_colors:             Target number of final colour regions.
        spatial_radius:       Stage A — mean-shift spatial window.
        color_radius:         Stage A — mean-shift colour window.
        smoothing_iterations: Stage A — number of filter passes.
        n_superpixels:        Stage B — target SLIC superpixel count.
        min_region_size:      Stage E — components smaller than this are merged.
        outline_thickness:    Stage G — boundary line width in pixels.
        color_strategy:       Stage F — "mean" or "mode".
        algorithm:            "kmeans" or "slic_ba".
        boundary_weight:      SLIC+BA only — boundary resistance multiplier.
        debug:                Save numbered intermediate images to *debug_dir*.
        debug_dir:            Directory for debug output images.
        progress_callback:    Optional callable(fraction, desc).

    Returns:
        PipelineResult with PIL images, previews, and download file paths.

    Raises:
        ValueError: On None input or invalid stage output.
    """
    if pil_image is None:
        raise ValueError("No image provided — please upload an image first.")

    def _prog(fraction: float, desc: str) -> None:
        log.debug("[progress] %.2f  %s", fraction, desc)
        if progress_callback is not None:
            progress_callback(fraction, desc)

    algo_tag = "SLIC+BA" if algorithm == "slic_ba" else "KMeans"
    log.info(
        "=== [PIPELINE] Start  algorithm=%s  n_colors=%d  n_superpixels=%d  "
        "strategy=%r  sp=%d  sr=%d  iters=%d  min_region=%d  thickness=%d  "
        "boundary_weight=%.2f  compactness=%.1f  "
        "out_size=%dx%d  resize=%r  debug=%s ===",
        algo_tag, n_colors, n_superpixels, color_strategy,
        spatial_radius, color_radius, smoothing_iterations,
        min_region_size, outline_thickness, boundary_weight,
        slic_compactness, output_width, output_height, resize_strategy, debug,
    )

    _prog(0.03, "Loading image…")
    bgr = pil_to_bgr(pil_image)
    validate_image_array(bgr, name="input_bgr")
    h, w = bgr.shape[:2]
    t_pipe_start = time.perf_counter()
    log.info("[load] %s  dtype=%s", bgr.shape, bgr.dtype)

    target_size = _compute_target_size(w, h, output_width, output_height)
    if resize_strategy == "before" and target_size is not None:
        tw, th = target_size
        log.info("[pre-resize] %dx%d -> %dx%d (before strategy)", w, h, tw, th)
        pil_image = pil_image.resize(target_size, Image.LANCZOS)
        bgr = pil_to_bgr(pil_image)
        validate_image_array(bgr, name="pre_resize_bgr")
        h, w = bgr.shape[:2]

    if debug:
        save_debug_image(bgr, "01_original.png", debug_dir, is_bgr=True)

    # ── Stage A: Edge-preserving smoothing (shared) ───────────────────────────
    _prog(0.07, "[A] Edge-preserving smoothing…")
    if smoothing_iterations == 0:
        smoothed = bgr.copy()
        log.info("[A] smoothing_iterations=0 — skipping filter, using raw input")
    else:
        smoothed = smooth_image(bgr, spatial_radius, color_radius, smoothing_iterations)
    validate_image_array(smoothed, name="stage_A_output")
    if smoothed.shape != bgr.shape:
        raise ValueError(
            f"[A] output shape {smoothed.shape} differs from input {bgr.shape}"
        )
    if debug:
        save_debug_image(smoothed, "02_smoothed.png", debug_dir, is_bgr=True)
    log.info("[CKPT-A] smoothing done  elapsed=%.3fs", time.perf_counter() - t_pipe_start)

    # ── Stage B: SLIC superpixels (shared) ────────────────────────────────────
    _prog(0.16, "[B] Generating superpixels (SLIC)…")
    sp_labels = generate_superpixels(smoothed, n_segments=n_superpixels, compactness=slic_compactness)
    if debug:
        try:
            from skimage.segmentation import mark_boundaries
            import cv2 as _cv2
            rgb_s  = _cv2.cvtColor(smoothed, _cv2.COLOR_BGR2RGB)
            sp_vis = (mark_boundaries(rgb_s, sp_labels) * 255).astype(np.uint8)
            save_debug_image(
                _cv2.cvtColor(sp_vis, _cv2.COLOR_RGB2BGR),
                "03_superpixels.png", debug_dir, is_bgr=True,
            )
        except Exception:
            pass
    log.info("[CKPT-B] superpixels done  n_sp=%d  elapsed=%.3fs",
             int(sp_labels.max()) + 1, time.perf_counter() - t_pipe_start)

    # ── Stages C–F: algorithm-specific ───────────────────────────────────────
    if algorithm == "slic_ba":
        simplified_bgr, palette_colors, final_label_map, n_final = _slic_ba_stages(
            smoothed, sp_labels, n_colors, min_region_size,
            color_strategy, boundary_weight,
            _prog, debug, debug_dir, t_pipe_start,
        )
    else:
        simplified_bgr, palette_colors, final_label_map, n_final = _kmeans_stages(
            smoothed, sp_labels, n_colors, min_region_size,
            color_strategy,
            _prog, debug, debug_dir, t_pipe_start,
        )

    log.info("[CKPT-F] stages C-F done  elapsed=%.3fs", time.perf_counter() - t_pipe_start)

    # final_label_map is the single authoritative geometry source for all
    # downstream stages.  simplified_bgr was already rendered from it inside
    # apply_color_strategy (Stage F).  Stages G, H, and I all use this same map
    # so that simplified / outline / overlay share identical region boundaries.
    validate_label_map(final_label_map, (h, w), n_final, name="final_label_map")
    validate_image_array(simplified_bgr, name="stage_F_simplified")
    log.info(
        "[GEOM] Final label map  shape=%s  n_regions=%d  "
        "geometry source: simplified + outline + overlay all use this map",
        final_label_map.shape, n_final,
    )

    # ── Stage G: Outline ──────────────────────────────────────────────────────
    _prog(0.73, "[G] Extracting region outlines…")
    outline_gray = extract_outline(final_label_map, outline_thickness)
    if outline_gray.ndim != 2 or outline_gray.shape != (h, w):
        raise ValueError(
            f"[G] outline shape {outline_gray.shape} doesn't match image ({h},{w})"
        )
    if debug:
        save_debug_image(outline_gray, "07_outline.png", debug_dir, is_bgr=False)
    log.info("[CKPT-G] outline done  elapsed=%.3fs", time.perf_counter() - t_pipe_start)

    # ── Stage H: Overlay ──────────────────────────────────────────────────────
    _prog(0.79, "[H] Generating overlay…")
    overlay_bgr = create_overlay(simplified_bgr, outline_gray)
    validate_image_array(overlay_bgr, name="stage_H_overlay")
    if debug:
        save_debug_image(overlay_bgr, "08_overlay.png", debug_dir, is_bgr=True)
    log.info("[CKPT-H] overlay done  elapsed=%.3fs", time.perf_counter() - t_pipe_start)

    # ── Stage I: Palette ──────────────────────────────────────────────────────
    _prog(0.84, "[I] Building colour palette…")
    palette_bgr = create_palette(palette_colors)
    validate_image_array(palette_bgr, name="stage_I_palette")
    if debug:
        save_debug_image(palette_bgr, "09_palette.png", debug_dir, is_bgr=True)
    log.info("[CKPT-I] palette done  elapsed=%.3fs", time.perf_counter() - t_pipe_start)

    t_fin = time.perf_counter()

    # ── FINAL: Convert to RGB PIL ─────────────────────────────────────────────
    _prog(0.87, "[FINAL] Converting outputs to RGB…")
    t0 = time.perf_counter()
    simplified_pil       = bgr_to_rgb_pil(simplified_bgr)
    outline_pil          = gray_to_rgb_pil(outline_gray)
    overlay_pil          = bgr_to_rgb_pil(overlay_bgr)
    palette_pil          = bgr_to_rgb_pil(palette_bgr)
    # Compact grid for browser display — palette_bgr is a horizontal strip that
    # can be thousands of pixels wide; create_palette_grid wraps to max 16 cols.
    palette_preview_bgr  = create_palette_grid(palette_colors)
    palette_preview_pil  = bgr_to_rgb_pil(palette_preview_bgr)
    log.info("[FINAL] RGB conversion  %.3fs", time.perf_counter() - t0)
    log.info(
        "[CKPT-RGB] rgb convert done  palette_full=%s  palette_preview=%s  elapsed=%.3fs",
        palette_pil.size, palette_preview_pil.size, time.perf_counter() - t_pipe_start,
    )

    if resize_strategy == "after" and target_size is not None:
        tw, th = target_size
        log.info("[post-resize] %s -> %dx%d (after strategy)",
                 simplified_pil.size, tw, th)
        simplified_pil = simplified_pil.resize(target_size, Image.LANCZOS)
        outline_pil    = outline_pil.resize(target_size, Image.LANCZOS)
        overlay_pil    = overlay_pil.resize(target_size, Image.LANCZOS)
        log.info("[post-resize] done  new_size=%s", simplified_pil.size)

    # ── FINAL: Resize previews ────────────────────────────────────────────────
    _prog(0.90, "[FINAL] Resizing previews…")
    t0 = time.perf_counter()
    simplified_preview = _resize_for_preview(simplified_pil)
    outline_preview    = _resize_for_preview(outline_pil)
    overlay_preview    = _resize_for_preview(overlay_pil)
    palette_preview    = palette_preview_pil  # compact grid, already browser-safe
    log.info(
        "[FINAL] Resize done  %.3fs  full=%s → preview=%s",
        time.perf_counter() - t0, simplified_pil.size, simplified_preview.size,
    )
    log.info("[CKPT-RESIZE] resize done  elapsed=%.3fs", time.perf_counter() - t_pipe_start)

    # ── FINAL: Save full-resolution outputs ───────────────────────────────────
    _prog(0.93, "[FINAL] Saving full-res outputs…")
    t0 = time.perf_counter()
    s_path  = _save_output(simplified_pil, "simplified.png")
    o_path  = _save_output(outline_pil,    "outline.png")
    ov_path = _save_output(overlay_pil,    "overlay.png")
    p_path  = _save_output(palette_pil,    "palette.png")
    log.info("[FINAL] Full-res files saved  %.3fs", time.perf_counter() - t0)
    log.info("[CKPT-SAVE] files saved  elapsed=%.3fs", time.perf_counter() - t_pipe_start)

    # ── FINAL: ZIP ────────────────────────────────────────────────────────────
    _prog(0.96, "[FINAL] Creating ZIP archive…")
    t0 = time.perf_counter()
    zip_path = os.path.join(tempfile.gettempdir(), "fill_simplifier_all.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for src, arc in [
            (s_path,  "simplified.png"),
            (o_path,  "outline.png"),
            (ov_path, "overlay.png"),
            (p_path,  "palette.png"),
        ]:
            zf.write(src, arc)
    log.info("[FINAL] ZIP done  %.3fs", time.perf_counter() - t0)
    log.info("[CKPT-ZIP] zip done  elapsed=%.3fs", time.perf_counter() - t_pipe_start)

    # ── FINAL: Assemble ───────────────────────────────────────────────────────
    _prog(0.98, "[FINAL] Assembling result…")
    result = PipelineResult(
        simplified=simplified_pil,
        outline=outline_pil,
        overlay=overlay_pil,
        palette=palette_pil,
        simplified_preview=simplified_preview,
        outline_preview=outline_preview,
        overlay_preview=overlay_preview,
        palette_preview=palette_preview,
        simplified_path=s_path,
        outline_path=o_path,
        overlay_path=ov_path,
        palette_path=p_path,
        zip_path=zip_path,
    )

    _log_result_diagnostics(result)
    log.info(
        "=== [PIPELINE] Complete  algorithm=%s  finalize=%.3fs ===",
        algo_tag, time.perf_counter() - t_fin,
    )
    return result


# ── KMeans stages (C–F) ───────────────────────────────────────────────────────

def _kmeans_stages(
    smoothed:       np.ndarray,
    sp_labels:      np.ndarray,
    n_colors:       int,
    min_region_size: int,
    color_strategy: str,
    progress:       ProgressFn,
    debug:          bool,
    debug_dir:      str,
    t_pipe_start:   float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    KMeans path: Stages C–F.

    C  Region features + K-means clustering on mean-LAB superpixel descriptors.
    D  Build pixel label map via LUT.
    E  Small connected-region cleanup.
    F  Colour strategy (mean / mode).

    Returns (simplified_bgr, palette_colors, label_map, n_final).
    """
    h, w = smoothed.shape[:2]

    # C: Region features
    progress(0.28, "[C] Computing region features…")
    features, region_ids = compute_region_features(smoothed, sp_labels)
    log.info("[CKPT-C1] region features done  elapsed=%.3fs", time.perf_counter() - t_pipe_start)

    progress(0.38, "[C] Region-based K-means clustering…")
    assignments, _centers_lab, k_actual = cluster_regions(features, n_colors)
    log.info("[CKPT-C2] k-means done  k=%d  elapsed=%.3fs",
             k_actual, time.perf_counter() - t_pipe_start)

    # D: Pixel label map
    progress(0.50, "[D] Building label map…")
    label_map = build_label_map(sp_labels, region_ids, assignments)
    validate_label_map(label_map, (h, w), k_actual, name="stage_D_label_map")
    log.info("[CKPT-D] label map built  elapsed=%.3fs", time.perf_counter() - t_pipe_start)
    if debug:
        save_debug_image(
            (label_map * (255 // max(k_actual - 1, 1))).astype(np.uint8),
            "04_label_map.png", debug_dir, is_bgr=False,
        )

    # E: Small region cleanup
    progress(0.58, "[E] Merging small regions…")
    label_map = merge_small_regions(label_map, k_actual, min_region_size)
    validate_label_map(label_map, (h, w), k_actual, name="stage_E_label_map")
    log.info("[CKPT-E] small region merge done  elapsed=%.3fs", time.perf_counter() - t_pipe_start)
    if debug:
        save_debug_image(
            (label_map * (255 // max(k_actual - 1, 1))).astype(np.uint8),
            "05_label_map_clean.png", debug_dir, is_bgr=False,
        )

    # label_map is now final: segmentation and all cleanup steps are complete.
    # Stage F reads this map as read-only geometry to assign colours per region.
    log.info(
        "[E] Final label map established (KMeans)  n_labels=%d  "
        "shape=%s  unique_labels=%d",
        k_actual, label_map.shape, int(np.unique(label_map).size),
    )

    # F: Colour strategy — reads final label map, never modifies it
    progress(0.66, f"[F] Applying colour strategy ({color_strategy})…")
    simplified_bgr, palette_colors = apply_color_strategy(
        smoothed, label_map, k_actual, color_strategy
    )
    log_array_stats(palette_colors, "palette_colors")
    log.info("[CKPT-F] colour strategy done  elapsed=%.3fs", time.perf_counter() - t_pipe_start)
    if debug:
        save_debug_image(simplified_bgr, "06_simplified.png", debug_dir, is_bgr=True)

    # Return label_map as the final_label_map for the caller (run_pipeline).
    return simplified_bgr, palette_colors, label_map, k_actual


# ── SLIC + Boundary-Aware stages (C–F) ───────────────────────────────────────

def _slic_ba_stages(
    smoothed:        np.ndarray,
    sp_labels:       np.ndarray,
    n_colors:        int,
    min_region_size: int,
    color_strategy:  str,
    boundary_weight: float,
    progress:        ProgressFn,
    debug:           bool,
    debug_dir:       str,
    t_pipe_start:    float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    SLIC + Boundary-Aware path: Stages C–F.

    C  Build RAG — adjacency graph with gradient-based boundary strengths.
    D  Boundary-aware greedy merge (min-heap, cost weighted by boundary strength).
    E  Assign pixel labels; optional small-region cleanup.
    F  Colour strategy (mean / mode).

    Returns (simplified_bgr, palette_colors, label_map, n_final).
    """
    h, w = smoothed.shape[:2]

    # C: Build RAG
    progress(0.28, "[C] Building region adjacency graph…")
    region_lab, region_size, adjacency, grad_ref = build_rag(smoothed, sp_labels)
    log.info("[C] RAG complete  grad_ref=%.1f", grad_ref)
    log.info("[CKPT-C] RAG done  elapsed=%.3fs", time.perf_counter() - t_pipe_start)

    # D: Boundary-aware merge
    progress(0.45, "[D] Boundary-aware region merging…")
    merge_map = merge_regions_ba(
        region_lab, region_size, adjacency,
        n_target=n_colors,
        boundary_weight=boundary_weight,
    )
    log.info("[CKPT-D] merge done  elapsed=%.3fs", time.perf_counter() - t_pipe_start)

    # E: Pixel label map
    progress(0.55, "[E] Assigning pixel labels…")
    label_map, n_final = assign_pixel_labels(sp_labels, merge_map)
    validate_label_map(label_map, (h, w), n_final, name="stage_E_label_map")
    if debug:
        save_debug_image(
            (label_map * (255 // max(n_final - 1, 1))).astype(np.uint8),
            "04_label_map.png", debug_dir, is_bgr=False,
        )

    # E continued: small region cleanup (using the same utility as KMeans)
    progress(0.60, "[E] Small region cleanup…")
    label_map = merge_small_regions(label_map, n_final, min_region_size)
    validate_label_map(label_map, (h, w), n_final, name="stage_E_cleaned")
    log.info("[CKPT-E] label assignment + cleanup done  elapsed=%.3fs",
             time.perf_counter() - t_pipe_start)
    if debug:
        save_debug_image(
            (label_map * (255 // max(n_final - 1, 1))).astype(np.uint8),
            "05_label_map_clean.png", debug_dir, is_bgr=False,
        )

    # label_map is now final: RAG merge and all cleanup steps are complete.
    # Stage F reads this map as read-only geometry to assign colours per region.
    log.info(
        "[E] Final label map established (SLIC+BA)  n_labels=%d  "
        "shape=%s  unique_labels=%d",
        n_final, label_map.shape, int(np.unique(label_map).size),
    )

    # F: Colour strategy — reads final label map, never modifies it
    progress(0.66, f"[F] Applying colour strategy ({color_strategy})…")
    simplified_bgr, palette_colors = apply_color_strategy(
        smoothed, label_map, n_final, color_strategy
    )
    log_array_stats(palette_colors, "palette_colors")
    log.info("[CKPT-F] colour strategy done  elapsed=%.3fs", time.perf_counter() - t_pipe_start)
    if debug:
        save_debug_image(simplified_bgr, "06_simplified.png", debug_dir, is_bgr=True)

    # Return label_map as the final_label_map for the caller (run_pipeline).
    return simplified_bgr, palette_colors, label_map, n_final
