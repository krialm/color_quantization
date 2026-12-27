"""Objective and perceptual image quality metrics (PSNR, RMSE, SSIM, ΔE76)."""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import uniform_filter

from .color_space import srgb_to_cielab
from .types import QualityMetrics


def _count_unique_colors(rgb_flat: np.ndarray) -> int:
    if rgb_flat.shape[0] == 0:
        return 0
    packed = (
        (rgb_flat[:, 0].astype(np.uint32) << 16)
        | (rgb_flat[:, 1].astype(np.uint32) << 8)
        | rgb_flat[:, 2].astype(np.uint32)
    )
    return int(np.unique(packed).size)


def _luminance_ssim(orig_f: np.ndarray, quant_f: np.ndarray) -> float:
    """Compute windowed 7×7 luminance SSIM in [0, 1]."""
    y1 = (
        np.float32(0.2126) * orig_f[..., 0]
        + np.float32(0.7152) * orig_f[..., 1]
        + np.float32(0.0722) * orig_f[..., 2]
    )
    y2 = (
        np.float32(0.2126) * quant_f[..., 0]
        + np.float32(0.7152) * quant_f[..., 1]
        + np.float32(0.0722) * quant_f[..., 2]
    )
    if min(y1.shape) < 7:
        # Fallback global SSIM for tiny images.
        mu1, mu2 = float(y1.mean()), float(y2.mean())
        s1 = float(y1.var())
        s2 = float(y2.var())
        s12 = float(((y1 - mu1) * (y2 - mu2)).mean())
        c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
        val = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1**2 + mu2**2 + c1) * (s1 + s2 + c2))
        return float(max(0.0, min(1.0, val)))

    c1 = np.float32((0.01 * 255.0) ** 2)
    c2 = np.float32((0.03 * 255.0) ** 2)
    win = 7

    mu1 = uniform_filter(y1, size=win)
    mu2 = uniform_filter(y2, size=win)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sig1_sq = np.maximum(uniform_filter(y1 * y1, size=win) - mu1_sq, 0.0)
    sig2_sq = np.maximum(uniform_filter(y2 * y2, size=win) - mu2_sq, 0.0)
    sig12 = uniform_filter(y1 * y2, size=win) - mu1_mu2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sig12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sig1_sq + sig2_sq + c2)
    ssim_map = num / den
    return float(max(0.0, min(1.0, float(ssim_map.mean()))))


def compute_metrics(
    original_rgb: np.ndarray,
    quantized_rgb: np.ndarray,
    alpha_mask: np.ndarray | None = None,
    elapsed_ms: float = 0.0,
) -> QualityMetrics:
    """Compute PSNR, RMSE, luminance SSIM, CIE Lab ΔE76, and unique color counts."""
    orig_f = original_rgb.astype(np.float32)
    quant_f = quantized_rgb.astype(np.float32)

    if alpha_mask is not None and np.any(alpha_mask):
        orig_valid = original_rgb[alpha_mask]
        quant_valid = quantized_rgb[alpha_mask]
        diff = orig_valid.astype(np.float32) - quant_valid.astype(np.float32)
    else:
        orig_valid = original_rgb.reshape(-1, 3)
        quant_valid = quantized_rgb.reshape(-1, 3)
        diff = orig_f - quant_f

    mse = float(np.mean(diff * diff))
    rmse = math.sqrt(mse)
    psnr_db = float("inf") if mse <= 1e-12 else 20.0 * math.log10(255.0 / rmse)
    ssim = _luminance_ssim(orig_f, quant_f)

    # Stride large images for fast perceptual ΔE calculation (< 15 ms).
    n_valid = orig_valid.shape[0]
    max_de_samples = 250_000
    if n_valid > max_de_samples:
        step = max(1, n_valid // max_de_samples)
        de_orig = orig_valid[::step]
        de_quant = quant_valid[::step]
    else:
        de_orig = orig_valid
        de_quant = quant_valid

    lab_orig = srgb_to_cielab(de_orig)
    lab_quant = srgb_to_cielab(de_quant)
    delta_e = np.sqrt(np.sum((lab_orig - lab_quant) ** 2, axis=-1))
    mean_de = float(np.mean(delta_e)) if delta_e.size else 0.0
    p95_de = float(np.percentile(delta_e, 95)) if delta_e.size else 0.0

    uniq_orig = _count_unique_colors(orig_valid)
    uniq_quant = _count_unique_colors(quant_valid)

    return QualityMetrics(
        psnr_db=psnr_db,
        rmse=rmse,
        ssim=ssim,
        mean_delta_e=mean_de,
        p95_delta_e=p95_de,
        unique_colors_original=uniq_orig,
        unique_colors_quantized=uniq_quant,
        elapsed_ms=float(elapsed_ms),
    )
