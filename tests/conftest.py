"""Shared pytest fixtures for Color Quantization Studio tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from color_quantization.core import find_sample_image, load_image


@pytest.fixture
def gradient_image() -> Image.Image:
    """Smooth 128x96 RGB gradient spanning rich hues and luminance."""
    w, h = 128, 96
    x = np.linspace(0, 255, w, dtype=np.uint8)[None, :]
    y = np.linspace(0, 255, h, dtype=np.uint8)[:, None]
    r = np.broadcast_to(x, (h, w))
    g = np.broadcast_to(y, (h, w))
    b = (255 - (r.astype(np.uint16) + g.astype(np.uint16)) // 2).astype(np.uint8)
    return Image.fromarray(np.dstack((r, g, b)), mode="RGB")


@pytest.fixture
def rgba_image() -> Image.Image:
    """64x64 RGBA image with transparent corners and opaque colored center."""
    arr = np.zeros((64, 64, 4), dtype=np.uint8)
    arr[12:52, 12:52, 0] = np.linspace(40, 240, 40, dtype=np.uint8)[None, :]
    arr[12:52, 12:52, 1] = np.linspace(220, 60, 40, dtype=np.uint8)[:, None]
    arr[12:52, 12:52, 2] = 180
    arr[12:52, 12:52, 3] = 255
    arr[16:24, 16:24, 3] = 128
    return Image.fromarray(arr, mode="RGBA")


@pytest.fixture
def tiny_image() -> Image.Image:
    """Tiny 2x2 RGB image for boundary-case checks."""
    arr = np.array(
        [
            [[255, 0, 0], [0, 255, 0]],
            [[0, 0, 255], [255, 255, 255]],
        ],
        dtype=np.uint8,
    )
    return Image.fromarray(arr, mode="RGB")


@pytest.fixture
def grayscale_image() -> Image.Image:
    """64x64 L-mode grayscale ramp."""
    ramp = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (64, 1))
    return Image.fromarray(ramp, mode="L")


@pytest.fixture
def sample_image_path() -> Path:
    path = find_sample_image()
    assert path is not None and path.is_file(), "Sample image Color-Quantization.jpeg not found"
    return path


@pytest.fixture
def sample_image(sample_image_path: Path) -> Image.Image:
    return load_image(sample_image_path)
