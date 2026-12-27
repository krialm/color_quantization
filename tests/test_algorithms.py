"""Tests for all quantization algorithms across color spaces and edge cases."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from color_quantization.core import (
    Algorithm,
    CancellationToken,
    ColorSpace,
    QuantizationCancelled,
    QuantizeConfig,
    quantize_image,
    remap_with_palette,
)


@pytest.mark.parametrize(
    "algo",
    [
        Algorithm.WU,
        Algorithm.KMEANS_FAST,
        Algorithm.KMEANS_EXACT,
        Algorithm.MEDIAN_CUT,
        Algorithm.OCTREE,
    ],
)
@pytest.mark.parametrize("space", [ColorSpace.OKLAB, ColorSpace.CIELAB, ColorSpace.SRGB])
def test_clustering_algorithms_respect_color_limit(
    gradient_image: Image.Image,
    algo: Algorithm,
    space: ColorSpace,
) -> None:
    cfg = QuantizeConfig(n_colors=8, algorithm=algo, color_space=space, seed=42)
    res = quantize_image(gradient_image, cfg)
    assert res.image.size == gradient_image.size
    assert res.image.mode == "RGB"
    assert 1 <= res.palette_rgb.shape[0] <= 8
    assert res.metrics.unique_colors_quantized <= 8
    assert abs(sum(c.proportion for c in res.palette) - 1.0) < 1e-4


def test_preset_palette_quantization(gradient_image: Image.Image) -> None:
    cfg = QuantizeConfig(algorithm=Algorithm.PRESET, preset_name="Game Boy")
    res = quantize_image(gradient_image, cfg)
    assert res.palette_rgb.shape[0] == 4
    assert res.metrics.unique_colors_quantized <= 4


def test_kmeans_determinism_with_seed(gradient_image: Image.Image) -> None:
    cfg = QuantizeConfig(n_colors=12, algorithm=Algorithm.KMEANS_FAST, seed=7)
    r1 = quantize_image(gradient_image, cfg)
    r2 = quantize_image(gradient_image, cfg)
    assert np.array_equal(r1.palette_rgb, r2.palette_rgb)
    assert np.array_equal(np.asarray(r1.image), np.asarray(r2.image))


def test_edge_cases_k1_k2_and_k_exceeds_unique(tiny_image: Image.Image) -> None:
    r1 = quantize_image(tiny_image, QuantizeConfig(n_colors=1, algorithm=Algorithm.WU))
    assert r1.metrics.unique_colors_quantized == 1

    r2 = quantize_image(tiny_image, QuantizeConfig(n_colors=2, algorithm=Algorithm.OCTREE))
    assert r2.metrics.unique_colors_quantized <= 2

    r_big = quantize_image(tiny_image, QuantizeConfig(n_colors=64, algorithm=Algorithm.KMEANS_FAST))
    assert r_big.metrics.unique_colors_quantized == 4


def test_alpha_preservation(rgba_image: Image.Image) -> None:
    cfg = QuantizeConfig(n_colors=6, algorithm=Algorithm.WU, preserve_alpha=True)
    res = quantize_image(rgba_image, cfg)
    assert res.has_alpha is True
    assert res.image.mode == "RGBA"
    orig_a = np.asarray(rgba_image.getchannel("A"))
    out_a = np.asarray(res.image.getchannel("A"))
    assert np.array_equal(orig_a, out_a)


def test_grayscale_input(grayscale_image: Image.Image) -> None:
    cfg = QuantizeConfig(n_colors=4, algorithm=Algorithm.MEDIAN_CUT)
    res = quantize_image(grayscale_image, cfg)
    assert res.image.size == grayscale_image.size
    assert res.metrics.unique_colors_quantized <= 4


def test_remap_with_custom_palette(gradient_image: Image.Image) -> None:
    custom = np.array([[0, 0, 0], [255, 255, 255]], dtype=np.uint8)
    cfg = QuantizeConfig(color_space=ColorSpace.OKLAB)
    res = remap_with_palette(gradient_image, custom, cfg)
    assert np.array_equal(res.palette_rgb, custom)
    assert res.metrics.unique_colors_quantized <= 2


def test_cancellation_token_aborts(sample_image: Image.Image) -> None:
    token = CancellationToken()
    token.cancel()
    with pytest.raises(QuantizationCancelled):
        quantize_image(sample_image, QuantizeConfig(n_colors=16), cancel_token=token)
