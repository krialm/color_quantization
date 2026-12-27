"""Tests for objective and perceptual quality metrics."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

from color_quantization.core import Algorithm, QuantizeConfig, compute_metrics, quantize_image


def test_identical_image_metrics(gradient_image: Image.Image) -> None:
    arr = np.asarray(gradient_image, dtype=np.uint8)
    m = compute_metrics(arr, arr, elapsed_ms=1.5)
    assert math.isinf(m.psnr_db)
    assert m.rmse == 0.0
    assert abs(m.ssim - 1.0) < 1e-6
    assert abs(m.mean_delta_e) < 1e-5
    assert m.unique_colors_original == m.unique_colors_quantized


def test_more_colors_improves_quality(gradient_image: Image.Image) -> None:
    r4 = quantize_image(gradient_image, QuantizeConfig(n_colors=4, algorithm=Algorithm.WU))
    r32 = quantize_image(gradient_image, QuantizeConfig(n_colors=32, algorithm=Algorithm.WU))
    assert r32.metrics.psnr_db > r4.metrics.psnr_db
    assert r32.metrics.ssim > r4.metrics.ssim
    assert r32.metrics.mean_delta_e < r4.metrics.mean_delta_e
