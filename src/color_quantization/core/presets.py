"""Curated palette presets and one-click studio workflow presets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .color_space import hex_to_rgb
from .types import Algorithm, ColorSpace, DitherMethod

PALETTE_PRESETS: dict[str, list[str]] = {
    "PICO-8": [
        "#000000",
        "#1D2B53",
        "#7E2553",
        "#008751",
        "#AB5236",
        "#5F574F",
        "#C2C3C7",
        "#FFF1E8",
        "#FF004D",
        "#FFA300",
        "#FFEC27",
        "#00E436",
        "#29ADFF",
        "#83769C",
        "#FF77A8",
        "#FFCCAA",
    ],
    "Game Boy": [
        "#0F380F",
        "#306230",
        "#8BAC0F",
        "#9BBC0F",
    ],
    "Nord": [
        "#2E3440",
        "#3B4252",
        "#434C5E",
        "#4C566A",
        "#D8DEE9",
        "#E5E9F0",
        "#ECEFF4",
        "#8FBCBB",
        "#88C0D0",
        "#81A1C1",
        "#5E81AC",
        "#BF616A",
        "#D08770",
        "#EBCB8B",
        "#A3BE8C",
        "#B48EAD",
    ],
    "Catppuccin Mocha": [
        "#1E1E2E",
        "#313244",
        "#45475A",
        "#585B70",
        "#CDD6F4",
        "#F5E0DC",
        "#F2CDCD",
        "#F5C2E7",
        "#CBA6F7",
        "#F38BA8",
        "#FAB387",
        "#F9E2AF",
        "#A6E3A1",
        "#94E2D5",
        "#89DCEB",
        "#89B4FA",
    ],
    "Gruvbox": [
        "#282828",
        "#3C3836",
        "#504945",
        "#665C54",
        "#928374",
        "#A89984",
        "#D5C4A1",
        "#FBF1C7",
        "#CC241D",
        "#98971A",
        "#D79921",
        "#458588",
        "#B16286",
        "#689D6A",
        "#D65D0E",
        "#FABD2F",
    ],
    "Solarized": [
        "#002B36",
        "#073642",
        "#586E75",
        "#657B83",
        "#839496",
        "#93A1A1",
        "#EEE8D5",
        "#FDF6E3",
        "#B58900",
        "#CB4B16",
        "#DC322F",
        "#D33682",
        "#6C71C4",
        "#268BD2",
        "#2AA198",
        "#859900",
    ],
    "Vaporwave": [
        "#1A0B2E",
        "#3D1766",
        "#6F1AB6",
        "#FF007F",
        "#FF71CE",
        "#01CDFE",
        "#05FFA1",
        "#FFFB96",
    ],
    "NES Classic": [
        "#000000",
        "#7C7C7C",
        "#BCBCBC",
        "#F8F8F8",
        "#0000FC",
        "#3CBCFC",
        "#6844FC",
        "#D800CC",
        "#E40058",
        "#F83800",
        "#E45C10",
        "#FCA044",
        "#AC7C00",
        "#00B800",
        "#00A844",
        "#00E8D8",
    ],
    "Monochrome 4": [
        "#111114",
        "#55555E",
        "#A6A6B0",
        "#F4F4F6",
    ],
    "Sepia": [
        "#1F140E",
        "#4A3022",
        "#7A5238",
        "#AD7C59",
        "#D4B08C",
        "#F4E5D2",
    ],
}


@dataclass(frozen=True, slots=True)
class WorkflowPreset:
    """One-click studio preset configuring algorithm, color space, and dithering."""

    id: str
    name: str
    subtitle: str
    n_colors: int
    algorithm: Algorithm
    color_space: ColorSpace
    dither: DitherMethod
    dither_strength: float


WORKFLOW_PRESETS: list[WorkflowPreset] = [
    WorkflowPreset(
        id="perceptual_photo",
        name="Perceptual Photo",
        subtitle="32 · Wu · OKLab · F-S",
        n_colors=32,
        algorithm=Algorithm.WU,
        color_space=ColorSpace.OKLAB,
        dither=DitherMethod.FLOYD_STEINBERG,
        dither_strength=0.75,
    ),
    WorkflowPreset(
        id="pixel_art",
        name="Pixel Art",
        subtitle="16 · K-M · Bayer 4×4",
        n_colors=16,
        algorithm=Algorithm.KMEANS_FAST,
        color_space=ColorSpace.OKLAB,
        dither=DitherMethod.BAYER_4X4,
        dither_strength=0.85,
    ),
    WorkflowPreset(
        id="retro_print",
        name="Retro Print",
        subtitle="8 · Median · Atkinson",
        n_colors=8,
        algorithm=Algorithm.MEDIAN_CUT,
        color_space=ColorSpace.CIELAB,
        dither=DitherMethod.ATKINSON,
        dither_strength=1.0,
    ),
    WorkflowPreset(
        id="minimal_poster",
        name="Minimal Poster",
        subtitle="6 · Exact K-M · Clean",
        n_colors=6,
        algorithm=Algorithm.KMEANS_EXACT,
        color_space=ColorSpace.OKLAB,
        dither=DitherMethod.NONE,
        dither_strength=0.0,
    ),
]


def hex_list_to_rgb_array(hex_codes: list[str]) -> np.ndarray:
    """Convert a list of hex color strings into a contiguous (K, 3) uint8 array."""
    if not hex_codes:
        raise ValueError("Palette cannot be empty.")
    return np.ascontiguousarray(np.array([hex_to_rgb(c) for c in hex_codes], dtype=np.uint8))


def get_preset_palette(name: str) -> np.ndarray:
    """Look up a built-in palette preset by name (case-insensitive fallback)."""
    if name in PALETTE_PRESETS:
        return hex_list_to_rgb_array(PALETTE_PRESETS[name])
    lower = name.lower()
    for key, values in PALETTE_PRESETS.items():
        if key.lower() == lower:
            return hex_list_to_rgb_array(values)
    available = ", ".join(PALETTE_PRESETS.keys())
    raise KeyError(f"Unknown palette preset {name!r}. Available: {available}")
