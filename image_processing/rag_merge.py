"""
SLIC + Boundary-Aware Region Merging.

Provides the two key stages for the SLIC+BA pipeline:

  build_rag()          Build a Region Adjacency Graph from SLIC superpixel
                       labels.  For every adjacent pair the mean LAB colour
                       and normalised Sobel-gradient boundary strength are
                       computed.

  merge_regions_ba()   Greedily merge adjacent regions toward n_target using
                       a min-heap sorted by:
                           cost = color_dist * (1 + boundary_weight * bstr)
                       Strong edges (high gradient) inflate the cost, making
                       the algorithm strongly prefer NOT to cross them.

  assign_pixel_labels() Convert the per-superpixel merge result to a dense
                       (H, W) pixel label map remapped to 0…n_final-1.

Why this is different from K-means
───────────────────────────────────
K-means operates on a global feature space: every region is a candidate for
every cluster centre regardless of spatial neighbours.  That means two regions
of similar colour are merged even when they are separated by a strong edge.

This module only merges NEIGHBOURING regions, and the boundary strength of
their shared interface is a first-class factor in the merge cost.  Regions
separated by a strong Sobel edge can only be merged by paying a large cost
multiplier — so such merges happen last (or not at all if n_target is reached
beforehand).

Colour-space contract: all ``bgr`` inputs are BGR uint8 (OpenCV convention).
"""

from __future__ import annotations

import heapq
import logging
from typing import Dict, Set, Tuple

import cv2
import numpy as np

log = logging.getLogger(__name__)


# ── Region Adjacency Graph ────────────────────────────────────────────────────

def build_rag(
    bgr: np.ndarray,
    sp_labels: np.ndarray,
) -> Tuple[
    Dict[int, np.ndarray],   # region_lab
    Dict[int, int],          # region_size
    Dict[int, Dict[int, float]],  # adjacency
    float,                   # grad_ref  (for logging)
]:
    """
    Build a Region Adjacency Graph from SLIC superpixel labels.

    For each pair of superpixels that share at least one pixel-edge boundary
    we record:
      • The mean normalised Sobel-gradient magnitude along that boundary
        (boundary strength, in [0, 1]).
      • The mean LAB colour of each region.

    Vectorised implementation: no Python loops over individual pixels.

    Args:
        bgr:       (H, W, 3) BGR uint8 smoothed image (Stage A output).
        sp_labels: (H, W) int32 superpixel label map (Stage B output).

    Returns:
        region_lab:  {region_id → (3,) float32 mean LAB}.
        region_size: {region_id → int pixel count}.
        adjacency:   {r1 → {r2 → normalised boundary strength}}.
                     Always symmetric: adj[r1][r2] == adj[r2][r1].
        grad_ref:    95th-percentile gradient value used for normalisation.
    """
    # ── Sobel gradient magnitude ──────────────────────────────────────────────
    gray   = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx     = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy     = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad   = np.sqrt(gx * gx + gy * gy)

    # Normalise to [0, 1] — use 95th percentile as reference so extreme
    # highlights don't compress the dynamic range.
    grad_ref  = float(np.percentile(grad, 95)) + 1e-6
    grad_norm = np.clip(grad / grad_ref, 0.0, 1.0)

    # ── Mean LAB and pixel counts per region ──────────────────────────────────
    lab        = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    region_ids = np.unique(sp_labels).astype(np.int32)

    region_lab:  Dict[int, np.ndarray] = {}
    region_size: Dict[int, int]        = {}
    for rid in region_ids:
        mask              = sp_labels == rid
        region_lab[int(rid)]  = lab[mask].mean(axis=0)
        region_size[int(rid)] = int(mask.sum())

    # ── Adjacency from pixel-edge scanning ───────────────────────────────────
    # Collect all boundary pixel-edge pairs in one vectorised pass.

    # Horizontal neighbours: compare (y,x) with (y, x+1)
    lft   = sp_labels[:, :-1].ravel()
    rgt   = sp_labels[:, 1: ].ravel()
    gd_h  = grad_norm[:, :-1].ravel()
    h_bnd = lft != rgt

    # Vertical neighbours: compare (y,x) with (y+1, x)
    top   = sp_labels[:-1, :].ravel()
    bot   = sp_labels[1:,  :].ravel()
    gd_v  = grad_norm[:-1, :].ravel()
    v_bnd = top != bot

    r1_all = np.concatenate([lft[h_bnd], top[v_bnd]]).astype(np.int64)
    r2_all = np.concatenate([rgt[h_bnd], bot[v_bnd]]).astype(np.int64)
    gd_all = np.concatenate([gd_h[h_bnd], gd_v[v_bnd]])

    # Canonicalise: always r1 < r2 so each pair appears once.
    swap        = r1_all > r2_all
    tmp         = r1_all[swap].copy()
    r1_all[swap] = r2_all[swap]
    r2_all[swap] = tmp

    # Encode pair as a single int64 key for groupby.
    max_id   = int(sp_labels.max()) + 1
    pair_key = r1_all * max_id + r2_all

    # Group by key → mean gradient per pair using vectorised sort+slice.
    sort_idx   = np.argsort(pair_key)
    skeys      = pair_key[sort_idx]
    sgrads     = gd_all[sort_idx]
    unique_keys, first_occ = np.unique(skeys, return_index=True)

    adjacency: Dict[int, Dict[int, float]] = {int(rid): {} for rid in region_ids}
    n_pairs = len(unique_keys)

    for idx in range(n_pairs):
        start   = first_occ[idx]
        end     = first_occ[idx + 1] if idx + 1 < n_pairs else len(sgrads)
        mean_g  = float(sgrads[start:end].mean())
        key     = unique_keys[idx]
        r1      = int(key // max_id)
        r2      = int(key  % max_id)
        adjacency[r1][r2] = mean_g
        adjacency[r2][r1] = mean_g

    log.info(
        "[C] RAG built  n_regions=%d  n_pairs=%d  grad_ref=%.1f",
        len(region_ids), n_pairs, grad_ref,
    )
    return region_lab, region_size, adjacency, grad_ref


# ── Boundary-aware greedy merging ─────────────────────────────────────────────

def merge_regions_ba(
    region_lab:      Dict[int, np.ndarray],
    region_size:     Dict[int, int],
    adjacency:       Dict[int, Dict[int, float]],
    n_target:        int,
    boundary_weight: float = 2.0,
) -> Dict[int, int]:
    """
    Greedily merge adjacent regions down to *n_target* using a min-heap.

    Merge cost between adjacent regions A and B:
        cost = color_dist(A, B) * (1.0 + boundary_weight * boundary_strength(A, B))

    where:
        color_dist        = Euclidean distance in LAB (perceptually uniform).
        boundary_strength = normalised mean Sobel gradient along shared boundary,
                            in [0, 1].
        boundary_weight   = user-configurable multiplier.
                            0   → pure colour similarity (like K-means, but local).
                            2.0 → strong edges ×3 more expensive to cross (default).
                            5.0 → very strong boundary resistance.

    Lazy-deletion min-heap: when a region is merged away its stale heap entries
    are simply skipped (O(1) check via the ``active`` set).

    Args:
        region_lab:      {id → (3,) float32 LAB} — modified in-place.
        region_size:     {id → int} — modified in-place.
        adjacency:       {id → {neighbour → float}} — modified in-place.
        n_target:        Desired number of final regions.
        boundary_weight: Boundary resistance multiplier (≥ 0).

    Returns:
        merge_map: {original_sp_id → final_canonical_id}.
    """
    active: Set[int] = set(region_lab.keys())
    n_active          = len(active)
    n_target          = max(1, min(n_target, n_active))

    # Union-find parent for tracking which original ID each region folded into.
    parent: Dict[int, int] = {r: r for r in active}

    def find_root(r: int) -> int:
        """Path-compressing root finder."""
        root = r
        while parent[root] != root:
            root = parent[root]
        while parent[r] != root:
            parent[r], r = root, parent[r]
        return root

    def merge_cost(a: int, b: int) -> float:
        cdist = float(np.linalg.norm(region_lab[a] - region_lab[b]))
        bstr  = adjacency[a].get(b, 0.0)
        return cdist * (1.0 + boundary_weight * bstr)

    # ── Initialise heap (one entry per adjacent pair) ─────────────────────────
    heap: list = []
    for r1 in sorted(active):           # sorted for determinism
        for r2 in adjacency[r1]:
            if r2 > r1:
                heapq.heappush(heap, (merge_cost(r1, r2), r1, r2))

    log.info(
        "[D] BA merge start  n_active=%d  n_target=%d  "
        "boundary_weight=%.2f  heap_size=%d",
        n_active, n_target, boundary_weight, len(heap),
    )

    merges_done = 0

    while n_active > n_target and heap:
        _c, r1, r2 = heapq.heappop(heap)

        # Lazy deletion: skip if either was already merged away.
        if r1 not in active or r2 not in active:
            continue

        # ── Merge r2 into r1 (r1 survives) ───────────────────────────────────
        s1, s2 = region_size[r1], region_size[r2]
        total  = s1 + s2

        # Weighted mean LAB
        region_lab[r1]  = (region_lab[r1] * s1 + region_lab[r2] * s2) / total
        region_size[r1] = total

        # Absorb r2's neighbours into r1
        for nb, bstr in list(adjacency[r2].items()):
            if nb == r1 or nb not in active:
                continue
            if nb in adjacency[r1]:
                # Average boundary strengths (both were measured to different
                # sides of the old boundary; the combined interface uses mean).
                new_bstr = (adjacency[r1][nb] + bstr) * 0.5
            else:
                new_bstr = bstr
            adjacency[r1][nb] = new_bstr
            adjacency[nb][r1] = new_bstr
            adjacency[nb].pop(r2, None)
            # Push updated merge candidate (lazy: stale entries get skipped).
            heapq.heappush(heap, (merge_cost(r1, nb), r1, nb))

        # Remove r2 completely
        adjacency[r1].pop(r2, None)
        del adjacency[r2]
        active.discard(r2)
        parent[r2] = r1             # union-find: r2 now points at r1
        n_active  -= 1
        merges_done += 1

    log.info("[D] BA merge done  merges=%d  final_regions=%d", merges_done, n_active)

    # ── Build merge map (every original sp_id → its final canonical region) ───
    merge_map: Dict[int, int] = {}
    for orig in list(region_lab.keys()):
        merge_map[orig] = find_root(orig)

    return merge_map


# ── Pixel label map construction ──────────────────────────────────────────────

def assign_pixel_labels(
    sp_labels: np.ndarray,
    merge_map: Dict[int, int],
) -> Tuple[np.ndarray, int]:
    """
    Convert the per-superpixel merge map to a dense (H, W) pixel label map.

    Final region IDs are remapped to the contiguous range [0, n_final-1].

    Args:
        sp_labels: (H, W) int32 original SLIC superpixel label map.
        merge_map: {original_sp_id → final_canonical_id} from merge_regions_ba().

    Returns:
        label_map: (H, W) int32 with values in [0, n_final-1].
        n_final:   Number of distinct final labels.
    """
    # Dense remap: canonical IDs → 0…n_final-1
    unique_finals = sorted(set(merge_map.values()))
    remap = {old: new for new, old in enumerate(unique_finals)}
    n_final = len(unique_finals)

    max_sp = int(sp_labels.max())
    lut    = np.zeros(max_sp + 1, dtype=np.int32)
    for sp_id, canonical_id in merge_map.items():
        lut[sp_id] = remap[canonical_id]

    label_map = lut[sp_labels].astype(np.int32)
    log.info("[E] Pixel label map built  n_final=%d  shape=%s", n_final, label_map.shape)
    return label_map, n_final
