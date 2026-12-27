"""Tests for vectorized sRGB, Linear, OKLab, and CIE Lab conversions."""

from __future__ import annotations

import numpy as np

from color_quantization.core import (
    ColorSpace,
    cielab_to_srgb,
    hex_to_rgb,
    linear_to_srgb,
    oklab_to_srgb,
    rgb_to_hex,
    rgb_to_space,
    space_to_rgb,
    srgb_to_cielab,
    srgb_to_linear,
    srgb_to_oklab,
)


def _edge_colors() -> np.ndarray:
    return np.array(
        [
            [0, 0, 0],
            [255, 255, 255],
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [255, 255, 0],
            [0, 255, 255],
            [255, 0, 255],
            [128, 128, 128],
            [1, 2, 3],
            [254, 253, 252],
            [37, 150, 190],
        ],
        dtype=np.uint8,
    )


def test_srgb_linear_roundtrip() -> None:
    vals = np.arange(256, dtype=np.uint8)
    rgb = np.stack((vals, vals, vals), axis=-1)
    rt = linear_to_srgb(srgb_to_linear(rgb))
    assert np.max(np.abs(rt.astype(int) - rgb.astype(int))) == 0


def test_oklab_roundtrip_edge_and_grid() -> None:
    rng = np.random.default_rng(123)
    grid = rng.integers(0, 256, size=(2000, 3), dtype=np.uint8)
    colors = np.vstack((_edge_colors(), grid))
    rt = oklab_to_srgb(srgb_to_oklab(colors))
    max_err = int(np.max(np.abs(rt.astype(int) - colors.astype(int))))
    assert max_err <= 1


def test_cielab_roundtrip_edge_and_grid() -> None:
    rng = np.random.default_rng(456)
    grid = rng.integers(0, 256, size=(2000, 3), dtype=np.uint8)
    colors = np.vstack((_edge_colors(), grid))
    rt = cielab_to_srgb(srgb_to_cielab(colors))
    max_err = int(np.max(np.abs(rt.astype(int) - colors.astype(int))))
    assert max_err <= 1


def test_space_dispatch_all() -> None:
    colors = _edge_colors()
    for space in ColorSpace:
        conv = rgb_to_space(colors, space)
        assert conv.dtype == np.float32
        assert np.all(np.isfinite(conv))
        rt = space_to_rgb(conv, space)
        assert rt.dtype == np.uint8
        assert np.max(np.abs(rt.astype(int) - colors.astype(int))) <= 1


def test_hex_conversion_helpers() -> None:
    assert rgb_to_hex((15, 160, 255)) == "#0FA0FF"
    assert hex_to_rgb("#0fa0ff") == (15, 160, 255)
    assert hex_to_rgb("f0a") == (255, 0, 170)
