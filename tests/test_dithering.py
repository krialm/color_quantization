"""Tests for nearest-neighbor mapping, ordered Bayer, and error diffusion dithering."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from color_quantization.core import (
    ColorSpace,
    DitherMethod,
    QuantizeConfig,
    apply_dithering,
    quantize_image,
)


def _unique_rgb_set(arr: np.ndarray) -> set[tuple[int, int, int]]:
    flat = arr.reshape(-1, 3)
    return {(int(r), int(g), int(b)) for r, g, b in np.unique(flat, axis=0)}


@pytest.mark.parametrize("method", list(DitherMethod))
def test_all_dither_methods_strictly_use_palette(
    gradient_image: Image.Image,
    method: DitherMethod,
) -> None:
    palette = np.array(
        [[15, 56, 15], [48, 98, 48], [139, 172, 15], [155, 188, 15]],
        dtype=np.uint8,
    )
    rgb = np.asarray(gradient_image, dtype=np.uint8)
    indexed, quant = apply_dithering(rgb, palette, ColorSpace.OKLAB, method, strength=0.9)
    assert indexed.shape == rgb.shape[:2]
    assert quant.shape == rgb.shape
    assert quant.dtype == np.uint8

    allowed = {(int(r), int(g), int(b)) for r, g, b in palette}
    assert _unique_rgb_set(quant).issubset(allowed)


def test_pillow_srgb_floyd_steinberg_pads_unused_slots(gradient_image: Image.Image) -> None:
    # Bright palette with NO black entry — ensures unused 256-slot entries never turn pixels black.
    palette = np.array(
        [[255, 220, 180], [220, 180, 255], [180, 255, 220]],
        dtype=np.uint8,
    )
    rgb = np.asarray(gradient_image, dtype=np.uint8)
    _, quant = apply_dithering(
        rgb, palette, ColorSpace.SRGB, DitherMethod.FLOYD_STEINBERG, strength=1.0
    )
    allowed = {(int(r), int(g), int(b)) for r, g, b in palette}
    used = _unique_rgb_set(quant)
    assert used.issubset(allowed)
    assert (0, 0, 0) not in used


def test_zero_dither_strength_matches_none(gradient_image: Image.Image) -> None:
    cfg_none = QuantizeConfig(n_colors=8, dither=DitherMethod.NONE)
    cfg_zero = QuantizeConfig(n_colors=8, dither=DitherMethod.ATKINSON, dither_strength=0.0)
    r_none = quantize_image(gradient_image, cfg_none)
    r_zero = quantize_image(gradient_image, cfg_zero)
    assert np.array_equal(np.asarray(r_none.image), np.asarray(r_zero.image))
