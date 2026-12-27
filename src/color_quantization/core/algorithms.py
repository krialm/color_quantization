"""High-performance palette extraction algorithms (Wu, K-Means++, Median Cut, Octree)."""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

from .color_space import rgb_to_space, space_to_rgb
from .presets import get_preset_palette
from .types import CancellationToken, ColorSpace


def _weighted_histogram(
    rgb_flat: np.ndarray,
    bits_shift: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Compress (N, 3) uint8 RGB into exact weighted centroids and pixel counts.

    Uses packed integer bin keys at ``8 - bits_shift`` bits per channel.
    With ``bits_shift=2`` (6-bit/ch), up to 262,144 bins are possible, which
    typically collapses a multi-megapixel photo to 5k–25k weighted colors.
    """
    if rgb_flat.shape[0] == 0:
        return np.zeros((1, 3), dtype=np.uint8), np.array([1.0], dtype=np.float32)

    bits = 8 - bits_shift
    r = rgb_flat[:, 0].astype(np.uint32)
    g = rgb_flat[:, 1].astype(np.uint32)
    b = rgb_flat[:, 2].astype(np.uint32)
    keys = ((r >> bits_shift) << (2 * bits)) | ((g >> bits_shift) << bits) | (b >> bits_shift)

    _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    n_bins = counts.shape[0]
    weights = counts.astype(np.float64)

    sum_r = np.bincount(inverse, weights=r, minlength=n_bins)
    sum_g = np.bincount(inverse, weights=g, minlength=n_bins)
    sum_b = np.bincount(inverse, weights=b, minlength=n_bins)

    centroids = np.stack((sum_r / weights, sum_g / weights, sum_b / weights), axis=-1)
    centroids_u8 = np.clip(np.rint(centroids), 0.0, 255.0).astype(np.uint8)
    return centroids_u8, counts.astype(np.float32)


def _unique_rgb_weighted(rgb_flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return exact unique uint8 RGB triplets and their counts."""
    r = rgb_flat[:, 0].astype(np.uint32)
    g = rgb_flat[:, 1].astype(np.uint32)
    b = rgb_flat[:, 2].astype(np.uint32)
    keys = (r << 16) | (g << 8) | b
    uniq_keys, counts = np.unique(keys, return_counts=True)
    colors = np.stack(
        (
            ((uniq_keys >> 16) & 0xFF).astype(np.uint8),
            ((uniq_keys >> 8) & 0xFF).astype(np.uint8),
            (uniq_keys & 0xFF).astype(np.uint8),
        ),
        axis=-1,
    )
    return colors, counts.astype(np.float32)


def _cap_weighted_samples(
    colors_u8: np.ndarray,
    weights: np.ndarray,
    max_samples: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep top-weighted colors plus a stratified remainder if exceeding max_samples."""
    if colors_u8.shape[0] <= max_samples:
        return colors_u8, weights
    order = np.argsort(weights)[::-1]
    keep_top = max_samples // 2
    top_idx = order[:keep_top]
    rest_idx = order[keep_top:]
    rest_w = weights[rest_idx]
    probs = rest_w / rest_w.sum()
    n_rest = max_samples - keep_top
    sampled_idx = rng.choice(rest_idx, size=n_rest, replace=False, p=probs)
    chosen = np.concatenate((top_idx, sampled_idx))
    return colors_u8[chosen], weights[chosen]


def _squared_distances_matrix(x: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Compute (N, K) float32 squared Euclidean distances using BLAS GEMM."""
    x_norm = np.einsum("ij,ij->i", x, x)[:, None]
    c_norm = np.einsum("ij,ij->i", centers, centers)[None, :]
    d2 = x_norm + c_norm - np.float32(2.0) * (x @ centers.T)
    np.maximum(d2, np.float32(0.0), out=d2)
    return d2


def _weighted_lloyd_polish(
    colors_u8: np.ndarray,
    weights: np.ndarray,
    palette_u8: np.ndarray,
    color_space: ColorSpace,
    iters: int = 2,
    cancel_token: CancellationToken | None = None,
) -> np.ndarray:
    """Run a few fast weighted Lloyd refinement steps in the target color space."""
    if palette_u8.shape[0] <= 1 or colors_u8.shape[0] <= palette_u8.shape[0]:
        return palette_u8
    pts = rgb_to_space(colors_u8, color_space)
    centers = rgb_to_space(palette_u8, color_space).copy()
    k = centers.shape[0]
    for _ in range(iters):
        if cancel_token is not None:
            cancel_token.check()
        d2 = _squared_distances_matrix(pts, centers)
        labels = np.argmin(d2, axis=1)
        w_sum = np.bincount(labels, weights=weights, minlength=k).astype(np.float32)
        non_empty = w_sum > 0
        new_centers = centers.copy()
        for ch in range(3):
            c_sum = np.bincount(labels, weights=weights * pts[:, ch], minlength=k)
            new_centers[non_empty, ch] = c_sum[non_empty] / w_sum[non_empty]
        centers = new_centers
    return space_to_rgb(centers, color_space)


# ---------------------------------------------------------------------------
# 1. Xiaolin Wu (1992) 3D Variance-Minimizing Quantizer
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _WuBox:
    r0: int
    r1: int
    g0: int
    g1: int
    b0: int
    b1: int
    vol: float = 0.0


def _wu_vol(cube: np.ndarray, box: _WuBox) -> float:
    return float(
        cube[box.r1, box.g1, box.b1]
        - cube[box.r1, box.g1, box.b0]
        - cube[box.r1, box.g0, box.b1]
        + cube[box.r1, box.g0, box.b0]
        - cube[box.r0, box.g1, box.b1]
        + cube[box.r0, box.g1, box.b0]
        + cube[box.r0, box.g0, box.b1]
        - cube[box.r0, box.g0, box.b0]
    )


def _wu_bottom(cube: np.ndarray, box: _WuBox, axis: int) -> float:
    if axis == 0:
        return float(
            -cube[box.r0, box.g1, box.b1]
            + cube[box.r0, box.g1, box.b0]
            + cube[box.r0, box.g0, box.b1]
            - cube[box.r0, box.g0, box.b0]
        )
    if axis == 1:
        return float(
            -cube[box.r1, box.g0, box.b1]
            + cube[box.r1, box.g0, box.b0]
            + cube[box.r0, box.g0, box.b1]
            - cube[box.r0, box.g0, box.b0]
        )
    return float(
        -cube[box.r1, box.g1, box.b0]
        + cube[box.r1, box.g0, box.b0]
        + cube[box.r0, box.g1, box.b0]
        - cube[box.r0, box.g0, box.b0]
    )


def _wu_top_slice(cube: np.ndarray, box: _WuBox, axis: int) -> np.ndarray:
    """Return 1D array of cumulative partial sums for pos in [lo+1, hi]."""
    if axis == 0:
        return (
            cube[box.r0 + 1 : box.r1 + 1, box.g1, box.b1]
            - cube[box.r0 + 1 : box.r1 + 1, box.g1, box.b0]
            - cube[box.r0 + 1 : box.r1 + 1, box.g0, box.b1]
            + cube[box.r0 + 1 : box.r1 + 1, box.g0, box.b0]
        )
    if axis == 1:
        return (
            cube[box.r1, box.g0 + 1 : box.g1 + 1, box.b1]
            - cube[box.r1, box.g0 + 1 : box.g1 + 1, box.b0]
            - cube[box.r0, box.g0 + 1 : box.g1 + 1, box.b1]
            + cube[box.r0, box.g0 + 1 : box.g1 + 1, box.b0]
        )
    return (
        cube[box.r1, box.g1, box.b0 + 1 : box.b1 + 1]
        - cube[box.r1, box.g0, box.b0 + 1 : box.b1 + 1]
        - cube[box.r0, box.g1, box.b0 + 1 : box.b1 + 1]
        + cube[box.r0, box.g0, box.b0 + 1 : box.b1 + 1]
    )


def _wu_variance(
    wt: np.ndarray,
    mr: np.ndarray,
    mg: np.ndarray,
    mb: np.ndarray,
    m2: np.ndarray,
    box: _WuBox,
) -> float:
    w = _wu_vol(wt, box)
    if w <= 1e-9:
        return 0.0
    dr = _wu_vol(mr, box)
    dg = _wu_vol(mg, box)
    db = _wu_vol(mb, box)
    xx = _wu_vol(m2, box)
    return max(0.0, xx - (dr * dr + dg * dg + db * db) / w)


def _wu_maximize(
    wt: np.ndarray,
    mr: np.ndarray,
    mg: np.ndarray,
    mb: np.ndarray,
    box: _WuBox,
    axis: int,
    whole_r: float,
    whole_g: float,
    whole_b: float,
    whole_w: float,
) -> tuple[float, int]:
    lo = (box.r0, box.g0, box.b0)[axis]
    hi = (box.r1, box.g1, box.b1)[axis]
    if hi - lo <= 1:
        return 0.0, -1

    base_r = _wu_bottom(mr, box, axis)
    base_g = _wu_bottom(mg, box, axis)
    base_b = _wu_bottom(mb, box, axis)
    base_w = _wu_bottom(wt, box, axis)

    # Exclude the final index `hi` (must leave at least 1 bin on each side).
    half_r = base_r + _wu_top_slice(mr, box, axis)[:-1]
    half_g = base_g + _wu_top_slice(mg, box, axis)[:-1]
    half_b = base_b + _wu_top_slice(mb, box, axis)[:-1]
    half_w = base_w + _wu_top_slice(wt, box, axis)[:-1]

    rem_w = whole_w - half_w
    valid = (half_w > 0.0) & (rem_w > 0.0)
    if not np.any(valid):
        return 0.0, -1

    rem_r = whole_r - half_r
    rem_g = whole_g - half_g
    rem_b = whole_b - half_b

    score = np.full(half_w.shape, -1.0, dtype=np.float64)
    score[valid] = (half_r[valid] ** 2 + half_g[valid] ** 2 + half_b[valid] ** 2) / half_w[
        valid
    ] + (rem_r[valid] ** 2 + rem_g[valid] ** 2 + rem_b[valid] ** 2) / rem_w[valid]
    best_rel = int(np.argmax(score))
    return float(score[best_rel]), lo + 1 + best_rel


def _wu_cut(
    wt: np.ndarray,
    mr: np.ndarray,
    mg: np.ndarray,
    mb: np.ndarray,
    m2: np.ndarray,
    box1: _WuBox,
) -> _WuBox | None:
    whole_r = _wu_vol(mr, box1)
    whole_g = _wu_vol(mg, box1)
    whole_b = _wu_vol(mb, box1)
    whole_w = _wu_vol(wt, box1)

    max_r, cut_r = _wu_maximize(wt, mr, mg, mb, box1, 0, whole_r, whole_g, whole_b, whole_w)
    max_g, cut_g = _wu_maximize(wt, mr, mg, mb, box1, 1, whole_r, whole_g, whole_b, whole_w)
    max_b, cut_b = _wu_maximize(wt, mr, mg, mb, box1, 2, whole_r, whole_g, whole_b, whole_w)

    if max_r >= max_g and max_r >= max_b:
        if cut_r < 0:
            return None
        box2 = _WuBox(cut_r, box1.r1, box1.g0, box1.g1, box1.b0, box1.b1)
        box1.r1 = cut_r
    elif max_g >= max_r and max_g >= max_b:
        if cut_g < 0:
            return None
        box2 = _WuBox(box1.r0, box1.r1, cut_g, box1.g1, box1.b0, box1.b1)
        box1.g1 = cut_g
    else:
        if cut_b < 0:
            return None
        box2 = _WuBox(box1.r0, box1.r1, box1.g0, box1.g1, cut_b, box1.b1)
        box1.b1 = cut_b

    box1.vol = float((box1.r1 - box1.r0) * (box1.g1 - box1.g0) * (box1.b1 - box1.b0))
    box2.vol = float((box2.r1 - box2.r0) * (box2.g1 - box2.g0) * (box2.b1 - box2.b0))
    return box2


def wu_quantize(
    rgb_flat: np.ndarray,
    k: int,
    color_space: ColorSpace = ColorSpace.OKLAB,
    cancel_token: CancellationToken | None = None,
) -> np.ndarray:
    """Xiaolin Wu's 1992 variance-minimizing 3D color quantizer.

    When a perceptual color space (OKLab / CIE Lab) is selected, performs 2 fast
    weighted Lloyd refinement steps on the 6-bit histogram to align centroids
    perceptually.
    """
    if rgb_flat.shape[0] == 0:
        return np.zeros((1, 3), dtype=np.uint8)

    r = rgb_flat[:, 0]
    g = rgb_flat[:, 1]
    b = rgb_flat[:, 2]

    # 33x33x33 integral tables (index 0 stays zero for clean inclusion-exclusion)
    hist_size = 33
    rf = r.astype(np.float64)
    gf = g.astype(np.float64)
    bf = b.astype(np.float64)
    m2_vals = rf * rf + gf * gf + bf * bf

    total_cells = hist_size * hist_size * hist_size
    idx33 = (
        ((r >> 3).astype(np.int32) + 1) * (hist_size * hist_size)
        + ((g >> 3).astype(np.int32) + 1) * hist_size
        + ((b >> 3).astype(np.int32) + 1)
    )
    wt = np.bincount(idx33, minlength=total_cells).astype(np.float64).reshape(33, 33, 33)
    mr = np.bincount(idx33, weights=rf, minlength=total_cells).reshape(33, 33, 33)
    mg = np.bincount(idx33, weights=gf, minlength=total_cells).reshape(33, 33, 33)
    mb = np.bincount(idx33, weights=bf, minlength=total_cells).reshape(33, 33, 33)
    m2 = np.bincount(idx33, weights=m2_vals, minlength=total_cells).reshape(33, 33, 33)

    # 3D prefix sums (cumulative moments)
    for arr in (wt, mr, mg, mb, m2):
        np.cumsum(arr, axis=0, out=arr)
        np.cumsum(arr, axis=1, out=arr)
        np.cumsum(arr, axis=2, out=arr)

    boxes = [_WuBox(0, 32, 0, 32, 0, 32, vol=float(32**3))]
    variances = [_wu_variance(wt, mr, mg, mb, m2, boxes[0])]

    while len(boxes) < k:
        if cancel_token is not None:
            cancel_token.check()
        # Pick the splittable box with highest remaining variance.
        best_i = -1
        best_var = 0.0
        for i, box in enumerate(boxes):
            if box.vol > 1.0 and variances[i] > best_var:
                best_var = variances[i]
                best_i = i
        if best_i < 0:
            break

        box1 = boxes[best_i]
        box2 = _wu_cut(wt, mr, mg, mb, m2, box1)
        if box2 is None:
            variances[best_i] = 0.0
            continue
        variances[best_i] = _wu_variance(wt, mr, mg, mb, m2, box1) if box1.vol > 1.0 else 0.0
        boxes.append(box2)
        variances.append(_wu_variance(wt, mr, mg, mb, m2, box2) if box2.vol > 1.0 else 0.0)

    palette_list: list[tuple[int, int, int]] = []
    for box in boxes:
        w = _wu_vol(wt, box)
        if w > 0.0:
            cr = int(np.clip(round(_wu_vol(mr, box) / w), 0, 255))
            cg = int(np.clip(round(_wu_vol(mg, box) / w), 0, 255))
            cb = int(np.clip(round(_wu_vol(mb, box) / w), 0, 255))
            palette_list.append((cr, cg, cb))

    if not palette_list:
        return np.zeros((1, 3), dtype=np.uint8)

    palette = np.array(palette_list, dtype=np.uint8)
    # Deduplicate exact RGB entries while preserving count <= k
    palette = np.unique(palette, axis=0)

    if color_space != ColorSpace.SRGB and palette.shape[0] > 1:
        colors_u8, weights = _weighted_histogram(rgb_flat, bits_shift=2)
        palette = _weighted_lloyd_polish(
            colors_u8, weights, palette, color_space, iters=2, cancel_token=cancel_token
        )
        palette = np.unique(palette, axis=0)

    return np.ascontiguousarray(palette, dtype=np.uint8)


# ---------------------------------------------------------------------------
# 2. Histogram-Weighted K-Means++ (Fast & Exact)
# ---------------------------------------------------------------------------


def _kmeans_pp_init(
    points: np.ndarray,
    weights: np.ndarray,
    k: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Weighted K-Means++ seeding in working float32 space."""
    n = points.shape[0]
    centers = np.empty((k, 3), dtype=np.float32)
    probs = weights / weights.sum()
    first = int(rng.choice(n, p=probs))
    centers[0] = points[first]

    closest_d2 = np.sum((points - centers[0]) ** 2, axis=1)
    for i in range(1, k):
        weighted_d2 = closest_d2 * weights
        total = float(weighted_d2.sum())
        if total <= 1e-12:
            idx = int(rng.integers(0, n))
        else:
            idx = int(rng.choice(n, p=weighted_d2 / total))
        centers[i] = points[idx]
        new_d2 = np.sum((points - centers[i]) ** 2, axis=1)
        np.minimum(closest_d2, new_d2, out=closest_d2)
    return centers


def kmeans_quantize(
    rgb_flat: np.ndarray,
    k: int,
    color_space: ColorSpace = ColorSpace.OKLAB,
    seed: int = 42,
    sample_size: int = 32768,
    exact: bool = False,
    cancel_token: CancellationToken | None = None,
) -> np.ndarray:
    """Histogram-compressed weighted K-Means++ clustering in target color space."""
    if rgb_flat.shape[0] == 0:
        return np.zeros((1, 3), dtype=np.uint8)

    rng = np.random.default_rng(seed)
    if exact:
        # Try exact unique colors first; fall back to 7-bit histogram for very noisy photos.
        colors_u8, weights = _weighted_histogram(rgb_flat, bits_shift=1)
        if colors_u8.shape[0] > sample_size * 2:
            colors_u8, weights = _cap_weighted_samples(colors_u8, weights, sample_size * 2, rng)
        n_restarts = 3
        max_iter = 60
        tol = 1e-5
    else:
        colors_u8, weights = _weighted_histogram(rgb_flat, bits_shift=2)
        if colors_u8.shape[0] > sample_size:
            colors_u8, weights = _cap_weighted_samples(colors_u8, weights, sample_size, rng)
        n_restarts = 1
        max_iter = 25
        tol = 1e-4

    if colors_u8.shape[0] <= k:
        return np.ascontiguousarray(colors_u8, dtype=np.uint8)

    points = rgb_to_space(colors_u8, color_space)
    best_centers: np.ndarray | None = None
    best_inertia = float("inf")

    # Precompute ||x||^2 once for fast BLAS distances.
    x_norm = np.einsum("ij,ij->i", points, points)[:, None]

    for _ in range(n_restarts):
        if cancel_token is not None:
            cancel_token.check()
        centers = _kmeans_pp_init(points, weights, k, rng)
        inertia = float("inf")

        for _it in range(max_iter):
            if cancel_token is not None:
                cancel_token.check()
            c_norm = np.einsum("ij,ij->i", centers, centers)[None, :]
            d2 = x_norm + c_norm - np.float32(2.0) * (points @ centers.T)
            np.maximum(d2, np.float32(0.0), out=d2)
            labels = np.argmin(d2, axis=1)
            min_d2 = d2[np.arange(points.shape[0]), labels]
            inertia = float(np.dot(min_d2, weights))

            w_sum = np.bincount(labels, weights=weights, minlength=k).astype(np.float32)
            new_centers = np.empty_like(centers)
            empty = np.flatnonzero(w_sum <= 0)
            non_empty = w_sum > 0
            for ch in range(3):
                c_sum = np.bincount(labels, weights=weights * points[:, ch], minlength=k)
                new_centers[non_empty, ch] = c_sum[non_empty] / w_sum[non_empty]

            # Reseed empty clusters at the highest-weighted-error points.
            if empty.size > 0:
                err_scores = min_d2 * weights
                far_order = np.argsort(err_scores)[::-1]
                for idx_pos, cid in enumerate(empty):
                    new_centers[cid] = points[far_order[idx_pos % far_order.size]]

            shift = float(np.max(np.sum((new_centers - centers) ** 2, axis=1)))
            centers = new_centers
            if shift <= tol * tol:
                break

        if inertia < best_inertia:
            best_inertia = inertia
            best_centers = centers.copy()

    assert best_centers is not None
    palette = space_to_rgb(best_centers, color_space)
    palette = np.unique(palette, axis=0)
    return np.ascontiguousarray(palette, dtype=np.uint8)


# ---------------------------------------------------------------------------
# 3. Weighted Median Cut in Working Color Space
# ---------------------------------------------------------------------------


def median_cut_quantize(
    rgb_flat: np.ndarray,
    k: int,
    color_space: ColorSpace = ColorSpace.OKLAB,
    cancel_token: CancellationToken | None = None,
) -> np.ndarray:
    """Weighted Median Cut performed directly in the target color space."""
    if rgb_flat.shape[0] == 0:
        return np.zeros((1, 3), dtype=np.uint8)

    colors_u8, weights = _weighted_histogram(rgb_flat, bits_shift=2)
    if colors_u8.shape[0] <= k:
        return np.ascontiguousarray(colors_u8, dtype=np.uint8)

    pts = rgb_to_space(colors_u8, color_space)

    def _box_metric(indices: np.ndarray) -> tuple[float, int]:
        sub = pts[indices]
        span = sub.max(axis=0) - sub.min(axis=0)
        axis = int(np.argmax(span))
        w_tot = float(weights[indices].sum())
        # Weight perceptual spread by log-dampened pixel mass for balanced highlights.
        score = float(span[axis]) * (w_tot**0.5)
        return score, axis

    # Max-heap via negated score
    all_idx = np.arange(pts.shape[0], dtype=np.int32)
    score, axis = _box_metric(all_idx)
    counter = 0
    heap: list[tuple[float, int, int, np.ndarray]] = [(-score, counter, axis, all_idx)]

    while len(heap) < k:
        if cancel_token is not None:
            cancel_token.check()
        neg_score, _, split_axis, indices = heapq.heappop(heap)
        if indices.size < 2 or neg_score >= 0.0:
            heapq.heappush(heap, (0.0, counter, split_axis, indices))
            break

        order = np.argsort(pts[indices, split_axis])
        sorted_idx = indices[order]
        cum_w = np.cumsum(weights[sorted_idx])
        half_w = cum_w[-1] * 0.5
        cut = int(np.searchsorted(cum_w, half_w))
        cut = max(1, min(sorted_idx.size - 1, cut))

        left = sorted_idx[:cut]
        right = sorted_idx[cut:]
        for part in (left, right):
            counter += 1
            sc, ax = _box_metric(part)
            heapq.heappush(heap, (-sc, counter, ax, part))

    palette_pts = np.empty((len(heap), 3), dtype=np.float32)
    for i, (_, _, _, indices) in enumerate(heap):
        w = weights[indices]
        palette_pts[i] = (pts[indices] * w[:, None]).sum(axis=0) / w.sum()

    palette = space_to_rgb(palette_pts, color_space)
    palette = np.unique(palette, axis=0)
    return np.ascontiguousarray(palette, dtype=np.uint8)


# ---------------------------------------------------------------------------
# 4. Fast Bottom-Up Octree Quantizer
# ---------------------------------------------------------------------------


def octree_quantize(
    rgb_flat: np.ndarray,
    k: int,
    cancel_token: CancellationToken | None = None,
) -> np.ndarray:
    """Fast vectorized bottom-up octree color reduction (depth 6 leaves)."""
    if rgb_flat.shape[0] == 0:
        return np.zeros((1, 3), dtype=np.uint8)

    # Start with exact 6-bit leaves (depth 6 -> shifts 2..7).
    r = rgb_flat[:, 0].astype(np.uint32)
    g = rgb_flat[:, 1].astype(np.uint32)
    b = rgb_flat[:, 2].astype(np.uint32)
    keys = ((r >> 2) << 12) | ((g >> 2) << 6) | (b >> 2)
    uniq_keys, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    n = uniq_keys.shape[0]
    if n <= k:
        w = counts.astype(np.float64)
        sr = np.bincount(inverse, weights=r, minlength=n) / w
        sg = np.bincount(inverse, weights=g, minlength=n) / w
        sb = np.bincount(inverse, weights=b, minlength=n) / w
        return np.clip(np.rint(np.stack((sr, sg, sb), axis=-1)), 0, 255).astype(np.uint8)

    w = counts.astype(np.float64)
    sum_r = np.bincount(inverse, weights=r, minlength=n)
    sum_g = np.bincount(inverse, weights=g, minlength=n)
    sum_b = np.bincount(inverse, weights=b, minlength=n)
    rq = (uniq_keys >> 12) & 0x3F
    gq = (uniq_keys >> 6) & 0x3F
    bq = uniq_keys & 0x3F

    # Merge bottom-up across octree levels (bit precision 6 -> 5 -> 4 -> ... -> 1)
    # until merging the entire next level would dip below k; then selectively merge
    # lowest-weight parent groups to hit k exactly.
    for _level in range(6):
        if cancel_token is not None:
            cancel_token.check()
        if w.shape[0] <= k:
            break
        parent_keys = ((rq >> 1) << 12) | ((gq >> 1) << 6) | (bq >> 1)
        p_uniq, p_inv, p_counts = np.unique(parent_keys, return_inverse=True, return_counts=True)
        n_parents = p_uniq.shape[0]

        if n_parents >= k:
            # Merge all sibling groups at this level in one vectorized pass.
            w = np.bincount(p_inv, weights=w, minlength=n_parents)
            sum_r = np.bincount(p_inv, weights=sum_r, minlength=n_parents)
            sum_g = np.bincount(p_inv, weights=sum_g, minlength=n_parents)
            sum_b = np.bincount(p_inv, weights=sum_b, minlength=n_parents)
            rq = (p_uniq >> 12) & 0x3F
            gq = (p_uniq >> 6) & 0x3F
            bq = p_uniq & 0x3F
        else:
            # Selectively merge lowest-weight multi-child parents until count == k.
            current_count = int(w.shape[0])
            p_weights = np.bincount(p_inv, weights=w, minlength=n_parents)
            order = np.argsort(p_weights)
            groups: list[list[int]] = [[] for _ in range(n_parents)]
            for idx, pid in enumerate(p_inv.tolist()):
                groups[pid].append(idx)

            out_w: list[float] = []
            out_r: list[float] = []
            out_g: list[float] = []
            out_b: list[float] = []
            merged = np.zeros(n_parents, dtype=bool)
            for pid in order.tolist():
                members = groups[pid]
                if len(members) > 1 and current_count > k:
                    if current_count - (len(members) - 1) >= k:
                        out_w.append(float(w[members].sum()))
                        out_r.append(float(sum_r[members].sum()))
                        out_g.append(float(sum_g[members].sum()))
                        out_b.append(float(sum_b[members].sum()))
                        current_count -= len(members) - 1
                        merged[pid] = True
                    else:
                        # Partially merge smallest leaves in this parent to hit k exactly.
                        members_sorted = sorted(members, key=lambda idx: float(w[idx]))
                        take = (current_count - k) + 1
                        head = members_sorted[:take]
                        tail = members_sorted[take:]
                        out_w.append(float(w[head].sum()))
                        out_r.append(float(sum_r[head].sum()))
                        out_g.append(float(sum_g[head].sum()))
                        out_b.append(float(sum_b[head].sum()))
                        for idx in tail:
                            out_w.append(float(w[idx]))
                            out_r.append(float(sum_r[idx]))
                            out_g.append(float(sum_g[idx]))
                            out_b.append(float(sum_b[idx]))
                        current_count = k
                        merged[pid] = True

            for pid in range(n_parents):
                if not merged[pid]:
                    for idx in groups[pid]:
                        out_w.append(float(w[idx]))
                        out_r.append(float(sum_r[idx]))
                        out_g.append(float(sum_g[idx]))
                        out_b.append(float(sum_b[idx]))

            w = np.array(out_w, dtype=np.float64)
            sum_r = np.array(out_r, dtype=np.float64)
            sum_g = np.array(out_g, dtype=np.float64)
            sum_b = np.array(out_b, dtype=np.float64)
            break

    palette = np.stack((sum_r / w, sum_g / w, sum_b / w), axis=-1)
    palette_u8 = np.clip(np.rint(palette), 0.0, 255.0).astype(np.uint8)
    # Keep up to k unique colors.
    palette_u8 = np.unique(palette_u8, axis=0)
    if palette_u8.shape[0] > k:
        palette_u8 = palette_u8[:k]
    return np.ascontiguousarray(palette_u8, dtype=np.uint8)


# ---------------------------------------------------------------------------
# 5. Preset / Custom Palette Helper
# ---------------------------------------------------------------------------


def preset_palette_quantize(
    preset_name: str | None = None,
    custom_palette: np.ndarray | None = None,
) -> np.ndarray:
    """Return a custom palette array or a named built-in preset palette."""
    if custom_palette is not None:
        return np.ascontiguousarray(custom_palette, dtype=np.uint8)
    return get_preset_palette(preset_name or "PICO-8")
