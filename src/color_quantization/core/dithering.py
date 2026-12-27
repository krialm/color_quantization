"""Fast nearest-neighbor pixel mapping, ordered Bayer dithering, and error diffusion."""

from __future__ import annotations

import numpy as np
from PIL import Image

from .color_space import rgb_to_space
from .types import CancellationToken, ColorSpace, DitherMethod

_CHUNK_PIXELS = 65536

# Normalized recursive Bayer matrix cache
_BAYER_CACHE: dict[int, np.ndarray] = {}

# Error diffusion kernels: list of (dx, dy, weight) for forward (left->right) scan.
_KERNELS: dict[DitherMethod, list[tuple[int, int, float]]] = {
    DitherMethod.FLOYD_STEINBERG: [
        (1, 0, 7.0 / 16.0),
        (-1, 1, 3.0 / 16.0),
        (0, 1, 5.0 / 16.0),
        (1, 1, 1.0 / 16.0),
    ],
    DitherMethod.ATKINSON: [
        (1, 0, 1.0 / 8.0),
        (2, 0, 1.0 / 8.0),
        (-1, 1, 1.0 / 8.0),
        (0, 1, 1.0 / 8.0),
        (1, 1, 1.0 / 8.0),
        (0, 2, 1.0 / 8.0),
    ],
    DitherMethod.SIERRA_LITE: [
        (1, 0, 2.0 / 4.0),
        (-1, 1, 1.0 / 4.0),
        (0, 1, 1.0 / 4.0),
    ],
}


def _bayer_matrix(size: int) -> np.ndarray:
    """Return a normalized Bayer threshold matrix in [-0.5, 0.5)."""
    if size in _BAYER_CACHE:
        return _BAYER_CACHE[size]
    if size == 2:
        mat = np.array([[0, 2], [3, 1]], dtype=np.float32)
    else:
        sub = _bayer_matrix_int(size // 2)
        mat = np.block([[4 * sub, 4 * sub + 2], [4 * sub + 3, 4 * sub + 1]]).astype(np.float32)
    norm = (mat + np.float32(0.5)) / np.float32(size * size) - np.float32(0.5)
    _BAYER_CACHE[size] = norm
    return norm


def _bayer_matrix_int(size: int) -> np.ndarray:
    if size == 2:
        return np.array([[0, 2], [3, 1]], dtype=np.int32)
    sub = _bayer_matrix_int(size // 2)
    return np.block([[4 * sub, 4 * sub + 2], [4 * sub + 3, 4 * sub + 1]])


def map_pixels_nearest(
    rgb_hwc: np.ndarray,
    palette_rgb: np.ndarray,
    color_space: ColorSpace,
    cancel_token: CancellationToken | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Map every pixel of ``rgb_hwc`` to its closest palette entry in ``color_space``.

    Returns ``(indexed_hw, quantized_rgb_hwc)``.
    """
    h, w, _ = rgb_hwc.shape
    flat_rgb = rgb_hwc.reshape(-1, 3)
    n = flat_rgb.shape[0]
    k = palette_rgb.shape[0]

    idx_dtype = np.uint8 if k <= 256 else np.uint16
    indices = np.empty(n, dtype=idx_dtype)

    if k == 1:
        indices.fill(0)
        quant = np.broadcast_to(palette_rgb[0], (h, w, 3)).copy()
        return indices.reshape(h, w), quant

    pal_space = rgb_to_space(palette_rgb, color_space)
    c_norm = np.einsum("ij,ij->i", pal_space, pal_space)[None, :]
    pal_t = np.ascontiguousarray(pal_space.T)

    for start in range(0, n, _CHUNK_PIXELS):
        if cancel_token is not None:
            cancel_token.check()
        end = min(start + _CHUNK_PIXELS, n)
        chunk = rgb_to_space(flat_rgb[start:end], color_space)
        x_norm = np.einsum("ij,ij->i", chunk, chunk)[:, None]
        d2 = x_norm + c_norm - np.float32(2.0) * (chunk @ pal_t)
        indices[start:end] = np.argmin(d2, axis=1).astype(idx_dtype)

    indexed = indices.reshape(h, w)
    quant = palette_rgb[indexed]
    return indexed, np.ascontiguousarray(quant, dtype=np.uint8)


def apply_ordered_bayer(
    rgb_hwc: np.ndarray,
    palette_rgb: np.ndarray,
    color_space: ColorSpace,
    matrix_size: int,
    strength: float,
    cancel_token: CancellationToken | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply vectorized ordered Bayer dithering followed by nearest palette mapping."""
    if strength <= 0.0 or palette_rgb.shape[0] <= 1:
        return map_pixels_nearest(rgb_hwc, palette_rgb, color_space, cancel_token=cancel_token)

    h, w, _ = rgb_hwc.shape
    bayer = _bayer_matrix(matrix_size)
    tiles_y = (h + matrix_size - 1) // matrix_size
    tiles_x = (w + matrix_size - 1) // matrix_size
    tiled = np.tile(bayer, (tiles_y, tiles_x))[:h, :w]

    # Adaptive spread scaled by cube root of palette size (gentle filmic dither).
    k = palette_rgb.shape[0]
    spread = np.float32(140.0 / max(k ** (1.0 / 3.0), 1.5) * strength)
    perturbed = rgb_hwc.astype(np.float32) + tiled[..., None] * spread
    perturbed_u8 = np.clip(np.rint(perturbed), 0.0, 255.0).astype(np.uint8)
    return map_pixels_nearest(perturbed_u8, palette_rgb, color_space, cancel_token=cancel_token)


def _build_15bit_lut(palette_rgb: np.ndarray, color_space: ColorSpace) -> np.ndarray:
    """Build a 32×32×32 (32,768) nearest-palette lookup table in target color space."""
    grid = np.arange(32, dtype=np.uint8)
    # Map bin index 0..31 to bin centers in [0, 255].
    centers = np.clip(np.rint((grid.astype(np.float32) + 0.5) * (255.0 / 32.0)), 0, 255).astype(
        np.uint8
    )
    rr, gg, bb = np.meshgrid(centers, centers, centers, indexing="ij")
    cube_rgb = np.stack((rr, gg, bb), axis=-1).reshape(-1, 1, 3)
    indexed, _ = map_pixels_nearest(cube_rgb, palette_rgb, color_space)
    return indexed.reshape(-1)


def _pillow_floyd_steinberg_srgb(
    rgb_hwc: np.ndarray,
    palette_rgb: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Ultra-fast C Floyd-Steinberg path via Pillow for full-strength sRGB.

    Important: unused slots in the 256-entry PIL palette are padded with a copy of
    ``palette_rgb[-1]`` (NOT black 0,0,0) so dark pixels are never captured by
    unused slots.
    """
    k = palette_rgb.shape[0]
    pal_img = Image.new("P", (1, 1))
    padded = np.empty((256, 3), dtype=np.uint8)
    padded[:k] = palette_rgb
    padded[k:] = palette_rgb[-1]
    pal_img.putpalette(padded.reshape(-1).tolist())

    src = Image.fromarray(rgb_hwc, mode="RGB")
    q_img = src.quantize(palette=pal_img, dither=Image.Dither.FLOYDSTEINBERG)
    indexed = np.asarray(q_img, dtype=np.uint8)
    if k < 256:
        indexed = np.clip(indexed, 0, k - 1).astype(np.uint8)
    quant = palette_rgb[indexed]
    return indexed, np.ascontiguousarray(quant, dtype=np.uint8)


def apply_error_diffusion(
    rgb_hwc: np.ndarray,
    palette_rgb: np.ndarray,
    color_space: ColorSpace,
    method: DitherMethod,
    strength: float,
    cancel_token: CancellationToken | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply serpentine error diffusion using a fast 15-bit perceptual LUT."""
    if strength <= 0.0 or palette_rgb.shape[0] <= 1:
        return map_pixels_nearest(rgb_hwc, palette_rgb, color_space, cancel_token=cancel_token)

    k = palette_rgb.shape[0]
    if (
        method == DitherMethod.FLOYD_STEINBERG
        and color_space == ColorSpace.SRGB
        and strength >= 0.999
        and k <= 256
    ):
        return _pillow_floyd_steinberg_srgb(rgb_hwc, palette_rgb)

    kernel = _KERNELS[method]
    scaled_kernel = [(dx, dy, float(wt * strength)) for dx, dy, wt in kernel]

    lut = _build_15bit_lut(palette_rgb, color_space).tolist()
    pal_r = palette_rgb[:, 0].astype(float).tolist()
    pal_g = palette_rgb[:, 1].astype(float).tolist()
    pal_b = palette_rgb[:, 2].astype(float).tolist()

    h, w, _ = rgb_hwc.shape
    # Three flat float buffers (faster inner loop in CPython than NumPy scalar indexing).
    buf_r = rgb_hwc[:, :, 0].astype(float).ravel().tolist()
    buf_g = rgb_hwc[:, :, 1].astype(float).ravel().tolist()
    buf_b = rgb_hwc[:, :, 2].astype(float).ravel().tolist()
    out_idx = [0] * (h * w)

    for y in range(h):
        if cancel_token is not None and (y & 63) == 0:
            cancel_token.check()

        row_off = y * w
        if (y & 1) == 0:
            x_iter = range(w)
            dir_sign = 1
        else:
            x_iter = range(w - 1, -1, -1)
            dir_sign = -1

        for x in x_iter:
            pos = row_off + x
            old_r = buf_r[pos]
            old_g = buf_g[pos]
            old_b = buf_b[pos]

            cr = 0 if old_r < 0.0 else (255 if old_r > 255.0 else int(old_r + 0.5))
            cg = 0 if old_g < 0.0 else (255 if old_g > 255.0 else int(old_g + 0.5))
            cb = 0 if old_b < 0.0 else (255 if old_b > 255.0 else int(old_b + 0.5))

            lut_key = ((cr >> 3) << 10) | ((cg >> 3) << 5) | (cb >> 3)
            cidx = lut[lut_key]
            out_idx[pos] = cidx

            err_r = old_r - pal_r[cidx]
            err_g = old_g - pal_g[cidx]
            err_b = old_b - pal_b[cidx]

            for dx, dy, wt in scaled_kernel:
                ny = y + dy
                if ny < h:
                    nx = x + dx * dir_sign
                    if 0 <= nx < w:
                        npos = ny * w + nx
                        buf_r[npos] += err_r * wt
                        buf_g[npos] += err_g * wt
                        buf_b[npos] += err_b * wt

    idx_dtype = np.uint8 if k <= 256 else np.uint16
    indexed = np.array(out_idx, dtype=idx_dtype).reshape(h, w)
    quant = palette_rgb[indexed]
    return indexed, np.ascontiguousarray(quant, dtype=np.uint8)


def apply_dithering(
    rgb_hwc: np.ndarray,
    palette_rgb: np.ndarray,
    color_space: ColorSpace,
    method: DitherMethod,
    strength: float = 1.0,
    cancel_token: CancellationToken | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Dispatch pixel mapping / dithering according to ``method``."""
    if method == DitherMethod.NONE or strength <= 0.0:
        return map_pixels_nearest(rgb_hwc, palette_rgb, color_space, cancel_token=cancel_token)
    if method == DitherMethod.BAYER_2X2:
        return apply_ordered_bayer(
            rgb_hwc, palette_rgb, color_space, 2, strength, cancel_token=cancel_token
        )
    if method == DitherMethod.BAYER_4X4:
        return apply_ordered_bayer(
            rgb_hwc, palette_rgb, color_space, 4, strength, cancel_token=cancel_token
        )
    if method == DitherMethod.BAYER_8X8:
        return apply_ordered_bayer(
            rgb_hwc, palette_rgb, color_space, 8, strength, cancel_token=cancel_token
        )
    return apply_error_diffusion(
        rgb_hwc, palette_rgb, color_space, method, strength, cancel_token=cancel_token
    )
