"""
Shared utilities: validation helpers, array-stat logging, and the explicit
colour-space conversion functions used throughout the package.

Colour-space contract
─────────────────────
• All numpy arrays inside the pipeline are BGR uint8 (OpenCV convention)
  unless the variable name or a comment states otherwise.
• Grayscale arrays are 2-D (H, W) uint8.
• Every PIL image returned to Gradio is 3-channel RGB.
  Grayscale numpy arrays are converted to 3-channel RGB — not L-mode —
  before being handed to Gradio so every output panel has a consistent format.

  *** This is the fix for the primary display bug:  the original code returned
  the outline as an L-mode PIL image.  Gradio renders L-mode images
  inconsistently across versions and browsers, causing the outline panel to
  display with wrong colours or appear garbled.  gray_to_rgb_pil() converts
  the 2-D grayscale array to a proper 3-channel RGB PIL image. ***
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image

log = logging.getLogger(__name__)


# ── Array stat logging ─────────────────────────────────────────────────────────

def log_array_stats(arr: np.ndarray, name: str) -> None:
    """Log shape, dtype, min, and max for any numpy array."""
    if arr is None:
        log.warning("[stats] %s: None", name)
        return
    if arr.size == 0:
        log.warning("[stats] %s: empty (size=0)", name)
        return
    log.debug(
        "[stats] %-22s  shape=%-16s  dtype=%-7s  min=%-5s  max=%s",
        name, arr.shape, arr.dtype, arr.min(), arr.max(),
    )


# ── Validation helpers ─────────────────────────────────────────────────────────

def validate_image_array(
    arr: Optional[np.ndarray],
    name: str = "image",
    expected_ndim: int = 3,
    expected_channels: int = 3,
) -> np.ndarray:
    """
    Assert that *arr* is a valid image numpy array.
    Raises ``ValueError`` / ``TypeError`` with a descriptive message on failure.
    Returns *arr* unchanged so it can be used inline: ``x = validate_image_array(x)``.
    """
    if arr is None:
        raise ValueError(f"[validate] {name}: array is None")
    if not isinstance(arr, np.ndarray):
        raise TypeError(
            f"[validate] {name}: expected np.ndarray, got {type(arr).__name__}"
        )
    if arr.size == 0:
        raise ValueError(f"[validate] {name}: array is empty (size=0)")
    if arr.ndim != expected_ndim:
        raise ValueError(
            f"[validate] {name}: expected {expected_ndim}D array, got shape {arr.shape}"
        )
    if expected_ndim == 3 and arr.shape[2] != expected_channels:
        raise ValueError(
            f"[validate] {name}: expected {expected_channels} channels, "
            f"got {arr.shape[2]}  (full shape={arr.shape})"
        )
    if arr.dtype != np.uint8:
        log.warning("[validate] %s: dtype=%s (expected uint8)", name, arr.dtype)
    log_array_stats(arr, name)
    return arr


def validate_label_map(
    label_map: Optional[np.ndarray],
    image_shape: Tuple[int, int],
    n_labels: int,
    name: str = "label_map",
) -> np.ndarray:
    """
    Assert that *label_map* is a valid 2-D integer array with all values
    in the range [0, n_labels).

    Args:
        label_map:   (H, W) integer array to validate.
        image_shape: Expected (H, W) tuple.
        n_labels:    Number of valid label indices (labels must be < n_labels).
        name:        Descriptive name used in log/error messages.
    """
    if label_map is None:
        raise ValueError(f"[validate] {name}: is None")
    if label_map.ndim != 2:
        raise ValueError(
            f"[validate] {name}: expected 2D, got shape {label_map.shape}"
        )
    if label_map.shape != image_shape:
        raise ValueError(
            f"[validate] {name}: shape {label_map.shape} "
            f"does not match image shape {image_shape}"
        )

    min_lbl = int(label_map.min())
    max_lbl = int(label_map.max())
    n_unique = int(np.unique(label_map).size)

    log.debug(
        "[stats] %-22s  shape=%-16s  dtype=%-7s  "
        "label_range=[%d,%d]  unique=%d / %d",
        name, label_map.shape, label_map.dtype,
        min_lbl, max_lbl, n_unique, n_labels,
    )

    if min_lbl < 0:
        raise ValueError(
            f"[validate] {name}: contains negative label values (min={min_lbl})"
        )
    if max_lbl >= n_labels:
        raise ValueError(
            f"[validate] {name}: label {max_lbl} is out of range "
            f"for n_labels={n_labels}"
        )
    return label_map


# ── Explicit colour-space conversions ─────────────────────────────────────────

def pil_to_bgr(pil_image: Image.Image) -> np.ndarray:
    """Convert a PIL image (any mode) to a BGR uint8 numpy array for OpenCV."""
    rgb = np.array(pil_image.convert("RGB"), dtype=np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    log.debug("[convert] PIL→BGR  mode=%s  shape=%s", pil_image.mode, bgr.shape)
    return bgr


def bgr_to_rgb_pil(bgr: np.ndarray) -> Image.Image:
    """
    Convert a BGR uint8 numpy array to an RGB PIL Image for Gradio display.
    This is the standard final step for every colour output.
    """
    validate_image_array(bgr, name="bgr_to_rgb_pil", expected_ndim=3, expected_channels=3)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def gray_to_rgb_pil(gray: np.ndarray) -> Image.Image:
    """
    Convert a 2-D grayscale uint8 numpy array to a 3-channel RGB PIL Image.

    Bug fixed: the original implementation called ``Image.fromarray(gray)``
    which produces an L-mode (single-channel) PIL image.  Gradio renders
    L-mode images inconsistently, causing the outline panel to show incorrect
    or garbled output.  This function always returns a 3-channel RGB image so
    every pipeline output has a consistent format.
    """
    if gray.ndim != 2:
        raise ValueError(
            f"[gray_to_rgb_pil] expected 2D grayscale array, got shape {gray.shape}"
        )
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    return Image.fromarray(rgb)


# ── Debug image saving ─────────────────────────────────────────────────────────

def save_debug_image(
    arr: np.ndarray,
    filename: str,
    debug_dir: str,
    *,
    is_bgr: bool = True,
) -> None:
    """
    Save *arr* to *debug_dir/filename* for visual inspection of pipeline stages.

    Args:
        arr:       The numpy array to save.
        filename:  Output filename (e.g. ``"03_quantized.png"``).
        debug_dir: Directory path; created automatically if absent.
        is_bgr:    True for 3-channel BGR arrays; False for grayscale or RGB.
    """
    if arr is None or not debug_dir:
        return
    try:
        os.makedirs(debug_dir, exist_ok=True)
        path = os.path.join(debug_dir, filename)
        if is_bgr and arr.ndim == 3 and arr.shape[2] == 3:
            save_arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        else:
            save_arr = arr
        Image.fromarray(save_arr).save(path)
        log.debug("[debug_save] → %s", path)
    except Exception:
        log.exception("[debug_save] failed to save %s", filename)
