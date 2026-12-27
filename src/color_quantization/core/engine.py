"""High-level quantization pipeline orchestrator."""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
from PIL import Image

from .algorithms import (
    kmeans_quantize,
    median_cut_quantize,
    octree_quantize,
    preset_palette_quantize,
    wu_quantize,
)
from .color_space import rgb_to_hex
from .dithering import apply_dithering
from .io_utils import image_has_transparency
from .metrics import compute_metrics
from .types import (
    Algorithm,
    CancellationToken,
    PaletteColor,
    QuantizeConfig,
    QuantizeResult,
)

ProgressCallback = Callable[[float, str], None]


def _extract_rgb_and_alpha(
    image: Image.Image,
    preserve_alpha: bool,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Return ``(rgb_hwc_u8, alpha_hw_u8_or_none, opaque_mask_hw_or_none)``."""
    has_alpha = preserve_alpha and image_has_transparency(image)
    if has_alpha:
        rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
        rgb = np.ascontiguousarray(rgba[:, :, :3])
        alpha = np.ascontiguousarray(rgba[:, :, 3])
        opaque_mask = alpha > 0
        return rgb, alpha, opaque_mask
    rgb = np.ascontiguousarray(np.asarray(image.convert("RGB"), dtype=np.uint8))
    return rgb, None, None


def _build_palette_entries(
    palette_rgb: np.ndarray,
    indexed: np.ndarray,
    alpha_mask: np.ndarray | None,
    sort_by_dominance: bool,
) -> tuple[np.ndarray, np.ndarray, list[PaletteColor]]:
    """Count swatch coverage, optionally sort by dominance, and remap indices."""
    k = palette_rgb.shape[0]
    if alpha_mask is not None and np.any(alpha_mask):
        counts = np.bincount(indexed[alpha_mask].ravel(), minlength=k)
    else:
        counts = np.bincount(indexed.ravel(), minlength=k)

    if sort_by_dominance and k > 1:
        order = np.argsort(counts)[::-1]
        palette_rgb = np.ascontiguousarray(palette_rgb[order], dtype=np.uint8)
        inv = np.empty(k, dtype=indexed.dtype)
        inv[order] = np.arange(k, dtype=indexed.dtype)
        indexed = inv[indexed]
        counts = counts[order]

    total = int(counts.sum()) or 1
    entries = [
        PaletteColor(
            rgb=(int(rgb[0]), int(rgb[1]), int(rgb[2])),
            hex_code=rgb_to_hex(rgb),
            proportion=float(cnt) / float(total),
            pixel_count=int(cnt),
        )
        for rgb, cnt in zip(palette_rgb, counts, strict=True)
    ]
    return palette_rgb, indexed, entries


def quantize_image(
    image: Image.Image,
    config: QuantizeConfig | None = None,
    cancel_token: CancellationToken | None = None,
    progress_cb: ProgressCallback | None = None,
) -> QuantizeResult:
    """Quantize a PIL image according to ``config`` and return full results & metrics."""
    cfg = (config or QuantizeConfig()).normalized()
    t0 = time.perf_counter()

    if progress_cb is not None:
        progress_cb(0.05, "Preparing image…")
    if cancel_token is not None:
        cancel_token.check()

    rgb_hwc, alpha_hw, opaque_mask = _extract_rgb_and_alpha(image, cfg.preserve_alpha)
    if opaque_mask is not None and np.any(opaque_mask):
        sample_pixels = rgb_hwc[opaque_mask]
    else:
        sample_pixels = rgb_hwc.reshape(-1, 3)

    if progress_cb is not None:
        progress_cb(0.25, f"Extracting palette ({cfg.algorithm.label})…")
    if cancel_token is not None:
        cancel_token.check()

    using_custom = cfg.custom_palette is not None
    if using_custom:
        palette_rgb = np.ascontiguousarray(cfg.custom_palette, dtype=np.uint8)
    elif cfg.algorithm == Algorithm.PRESET:
        palette_rgb = preset_palette_quantize(cfg.preset_name)
    elif cfg.algorithm == Algorithm.WU:
        palette_rgb = wu_quantize(
            sample_pixels, cfg.n_colors, cfg.color_space, cancel_token=cancel_token
        )
    elif cfg.algorithm == Algorithm.KMEANS_FAST:
        palette_rgb = kmeans_quantize(
            sample_pixels,
            cfg.n_colors,
            cfg.color_space,
            seed=cfg.seed,
            sample_size=cfg.sample_size,
            exact=False,
            cancel_token=cancel_token,
        )
    elif cfg.algorithm == Algorithm.KMEANS_EXACT:
        palette_rgb = kmeans_quantize(
            sample_pixels,
            cfg.n_colors,
            cfg.color_space,
            seed=cfg.seed,
            sample_size=cfg.sample_size,
            exact=True,
            cancel_token=cancel_token,
        )
    elif cfg.algorithm == Algorithm.MEDIAN_CUT:
        palette_rgb = median_cut_quantize(
            sample_pixels, cfg.n_colors, cfg.color_space, cancel_token=cancel_token
        )
    elif cfg.algorithm == Algorithm.OCTREE:
        palette_rgb = octree_quantize(sample_pixels, cfg.n_colors, cancel_token=cancel_token)
    else:
        raise ValueError(f"Unsupported algorithm: {cfg.algorithm!r}")

    if progress_cb is not None:
        progress_cb(0.65, f"Mapping pixels ({cfg.dither.label})…")
    if cancel_token is not None:
        cancel_token.check()

    indexed, quant_rgb = apply_dithering(
        rgb_hwc,
        palette_rgb,
        cfg.color_space,
        cfg.dither,
        strength=cfg.dither_strength,
        cancel_token=cancel_token,
    )

    palette_rgb, indexed, palette_entries = _build_palette_entries(
        palette_rgb,
        indexed,
        opaque_mask,
        sort_by_dominance=not using_custom,
    )

    if alpha_hw is not None:
        out_rgba = np.dstack((quant_rgb, alpha_hw))
        out_image = Image.fromarray(out_rgba, mode="RGBA")
    else:
        out_image = Image.fromarray(quant_rgb, mode="RGB")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if progress_cb is not None:
        progress_cb(0.9, "Computing quality metrics…")
    metrics = compute_metrics(rgb_hwc, quant_rgb, alpha_mask=opaque_mask, elapsed_ms=elapsed_ms)

    if progress_cb is not None:
        progress_cb(1.0, "Done")

    return QuantizeResult(
        image=out_image,
        indexed=indexed,
        palette_rgb=palette_rgb,
        palette=palette_entries,
        metrics=metrics,
        config=cfg,
        has_alpha=alpha_hw is not None,
    )


def remap_with_palette(
    image: Image.Image,
    palette_rgb: np.ndarray,
    config: QuantizeConfig,
    cancel_token: CancellationToken | None = None,
) -> QuantizeResult:
    """Re-render ``image`` instantly against a user-edited ``palette_rgb``."""
    cfg = config.normalized()
    cfg.custom_palette = np.ascontiguousarray(palette_rgb, dtype=np.uint8)
    return quantize_image(image, cfg, cancel_token=cancel_token)
