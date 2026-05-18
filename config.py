"""
Central configuration — default parameter values and app-level flags.
Edit these constants to change global defaults without touching UI or pipeline code.
"""

# ── Processing defaults ────────────────────────────────────────────────────────
N_COLORS_DEFAULT: int = 24
SPATIAL_RADIUS_DEFAULT: int = 10
COLOR_RADIUS_DEFAULT: int = 20
SMOOTHING_ITERATIONS_DEFAULT: int = 1
N_SUPERPIXELS_DEFAULT: int = 800      # Stage B: target superpixel count
MIN_REGION_SIZE_DEFAULT: int = 10
OUTLINE_THICKNESS_DEFAULT: int = 1
COLOR_STRATEGY_DEFAULT: str = "mean"  # Stage F: "mean" or "mode"

# SLIC compactness: spatial-vs-colour trade-off.
# Low (~5): superpixels follow colour boundaries closely (detail-preserving).
# High (~20): more regular/square superpixels (uniform, less boundary-following).
SLIC_COMPACTNESS_DEFAULT: float = 10.0

# ── Algorithm selection ────────────────────────────────────────────────────────
# "KMeans"              — region-based K-means (original pipeline)
# "SLIC + Boundary-Aware" — boundary-aware greedy RAG merge (new pipeline)
ALGORITHM_DEFAULT: str = "KMeans"

# Boundary sensitivity multiplier for the SLIC + Boundary-Aware algorithm.
# 0.0 = pure colour similarity (ignores edges, similar to K-means)
# 2.0 = strong edges are 3× more expensive to cross (default)
# 5.0 = very strong boundary resistance
BOUNDARY_WEIGHT_DEFAULT: float = 2.0

# ── Output size / resize ───────────────────────────────────────────────────────
# 0 × 0 = use original image resolution (no resize).
OUTPUT_WIDTH_DEFAULT: int  = 0
OUTPUT_HEIGHT_DEFAULT: int = 0

# "before" — resize input to target size, then simplify at that resolution.
# "after"  — simplify at original resolution, then resize the outputs.
RESIZE_STRATEGY_DEFAULT: str = "before"

# ── Debug mode ─────────────────────────────────────────────────────────────────
# When True, each pipeline run saves numbered intermediate images to DEBUG_OUTPUT_DIR.
DEBUG_MODE: bool = False
DEBUG_OUTPUT_DIR: str = "debug_outputs"

# ── Preview image sizing ───────────────────────────────────────────────────────
# Preview images returned to gr.Image components as numpy arrays are capped at
# this pixel dimension (longest side).  Download files are always full-res.
PREVIEW_DISPLAY_MAX_PX: int = 800

# ── Output-level mode ─────────────────────────────────────────────────────────
# Controls which preview images are sent to the Gradio frontend.
# Change and restart; all modes run the full pipeline and save full-res files.
#
# All modes always show the original image and enable download buttons (D/E).
#
#   "A" — original + simplified only            (minimal — baseline test)
#   "B" — original + simplified + outline
#   "C" — original + simplified + outline + overlay
#   "D" — same as C (palette HIDDEN)            ← default — browser-safe
#   "E" — all five outputs including palette    (full mode — try last)
#
# Diagnosis: start with "D".  If white-screen occurs drop to "C", "B", "A".
# If "D" is stable, try "E" to confirm whether palette causes the white-screen.
# Modes A/B/C do not enable download buttons (frontend stays lighter).
OUTPUT_LEVEL: str = "D"

# ── Safe-output mode (frontend freeze diagnosis) ───────────────────────────────
#
# When True, on_process returns ONLY: status + simplified image.
# Everything else (original, outline, overlay, palette, downloads, session state)
# is omitted.  Use this to confirm the page stays interactive with minimal output,
# then set to False once the full output path is confirmed working.
#
# Checklist: after setting False and running a full pipeline,
#   1. Simplified image appears
#   2. Page stays interactive (buttons respond, sliders move)
#   3. Process button works for a second run
#   4. Reset button works
#   5. No invisible overlay blocking clicks
#      (Open browser DevTools → Elements → look for pointer-events:none or
#       z-index overlays that don't disappear after the run completes)
#   6. No JS errors in the browser console
#
SAFE_OUTPUT_MODE: bool = False

# Staged output restoration — only used when SAFE_OUTPUT_MODE is False.
# Increment one stage at a time, confirm the page stays interactive, then go to the next.
#
#   Stage 1 — simplified + outline
#   Stage 2 — simplified + outline + overlay
#   Stage 3 — simplified + outline + overlay + palette
#   Stage 4 — stage 3 + session state + all download buttons
#
# Start at 1.  If the UI freezes at a stage, the output added at that stage is the culprit.
# The SAFE_OUTPUT_MODE path (simplified only) is unaffected by this value.
RESTORE_STAGE: int = 3

# ── Logging ────────────────────────────────────────────────────────────────────
LOG_TO_FILE: bool = True
LOG_FILE: str = "pipeline.log"
