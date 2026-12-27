"""Core types, enums, configuration, and cancellation primitives."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from PIL import Image


class Algorithm(str, Enum):
    """Supported palette quantization algorithms."""

    WU = "wu"
    KMEANS_FAST = "kmeans_fast"
    KMEANS_EXACT = "kmeans_exact"
    MEDIAN_CUT = "median_cut"
    OCTREE = "octree"
    PRESET = "preset"

    @property
    def label(self) -> str:
        return _ALGORITHM_LABELS[self]

    @property
    def description(self) -> str:
        return _ALGORITHM_DESCRIPTIONS[self]


_ALGORITHM_LABELS: dict[Algorithm, str] = {
    Algorithm.WU: "Wu's Optimal",
    Algorithm.KMEANS_FAST: "K-Means++ Fast",
    Algorithm.KMEANS_EXACT: "K-Means++ Exact",
    Algorithm.MEDIAN_CUT: "Median Cut",
    Algorithm.OCTREE: "Octree",
    Algorithm.PRESET: "Preset Palette",
}

_ALGORITHM_DESCRIPTIONS: dict[Algorithm, str] = {
    Algorithm.WU: "Xiaolin Wu's 3D variance-minimizing quantizer (fast & sharp)",
    Algorithm.KMEANS_FAST: "Histogram-weighted K-Means++ clustering (balanced)",
    Algorithm.KMEANS_EXACT: "High-precision multi-restart K-Means++ (studio quality)",
    Algorithm.MEDIAN_CUT: "Weighted recursive perceptual box splitting",
    Algorithm.OCTREE: "Hierarchical bit-level color tree reduction",
    Algorithm.PRESET: "Map pixels to a curated retro or design system palette",
}


class ColorSpace(str, Enum):
    """Color space used for clustering and nearest-neighbor distance."""

    OKLAB = "oklab"
    CIELAB = "cielab"
    SRGB = "srgb"

    @property
    def label(self) -> str:
        return _COLOR_SPACE_LABELS[self]


_COLOR_SPACE_LABELS: dict[ColorSpace, str] = {
    ColorSpace.OKLAB: "OKLab",
    ColorSpace.CIELAB: "CIE Lab",
    ColorSpace.SRGB: "sRGB",
}


class DitherMethod(str, Enum):
    """Supported pixel mapping and dithering strategies."""

    NONE = "none"
    FLOYD_STEINBERG = "floyd_steinberg"
    ATKINSON = "atkinson"
    BAYER_2X2 = "bayer_2x2"
    BAYER_4X4 = "bayer_4x4"
    BAYER_8X8 = "bayer_8x8"
    SIERRA_LITE = "sierra_lite"

    @property
    def label(self) -> str:
        return _DITHER_LABELS[self]

    @property
    def uses_strength(self) -> bool:
        return self != DitherMethod.NONE


_DITHER_LABELS: dict[DitherMethod, str] = {
    DitherMethod.NONE: "None (Nearest)",
    DitherMethod.FLOYD_STEINBERG: "Floyd-Steinberg",
    DitherMethod.ATKINSON: "Atkinson",
    DitherMethod.BAYER_2X2: "Ordered Bayer 2×2",
    DitherMethod.BAYER_4X4: "Ordered Bayer 4×4",
    DitherMethod.BAYER_8X8: "Ordered Bayer 8×8",
    DitherMethod.SIERRA_LITE: "Sierra Lite",
}


class QuantizationCancelled(RuntimeError):
    """Raised when a running quantization operation is cancelled."""


class CancellationToken:
    """Thread-safe cooperative cancellation token."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def check(self) -> None:
        if self._event.is_set():
            raise QuantizationCancelled("Quantization was cancelled.")


@dataclass(frozen=True, slots=True)
class PaletteColor:
    """Single color entry in the extracted palette."""

    rgb: tuple[int, int, int]
    hex_code: str
    proportion: float
    pixel_count: int


@dataclass(frozen=True, slots=True)
class QualityMetrics:
    """Objective and perceptual quality metrics comparing original vs quantized."""

    psnr_db: float
    rmse: float
    ssim: float
    mean_delta_e: float
    p95_delta_e: float
    unique_colors_original: int
    unique_colors_quantized: int
    elapsed_ms: float


@dataclass(slots=True)
class QuantizeConfig:
    """Configuration parameters for a quantization run."""

    n_colors: int = 16
    algorithm: Algorithm = Algorithm.WU
    color_space: ColorSpace = ColorSpace.OKLAB
    dither: DitherMethod = DitherMethod.NONE
    dither_strength: float = 1.0
    preserve_alpha: bool = True
    seed: int = 42
    sample_size: int = 32768
    preset_name: str | None = None
    custom_palette: np.ndarray | None = None

    def normalized(self) -> QuantizeConfig:
        """Return a validated copy with clamped ranges and enum instances."""
        n_colors = int(max(1, min(256, self.n_colors)))
        strength = float(max(0.0, min(1.0, self.dither_strength)))
        sample_size = int(max(1024, self.sample_size))
        algo = (
            Algorithm(self.algorithm)
            if not isinstance(self.algorithm, Algorithm)
            else self.algorithm
        )
        space = (
            ColorSpace(self.color_space)
            if not isinstance(self.color_space, ColorSpace)
            else self.color_space
        )
        dither = (
            DitherMethod(self.dither) if not isinstance(self.dither, DitherMethod) else self.dither
        )
        custom = None
        if self.custom_palette is not None:
            arr = np.asarray(self.custom_palette, dtype=np.uint8)
            if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] == 0:
                raise ValueError("custom_palette must have shape (K, 3) with K >= 1.")
            custom = np.ascontiguousarray(arr)
        return QuantizeConfig(
            n_colors=n_colors,
            algorithm=algo,
            color_space=space,
            dither=dither,
            dither_strength=strength,
            preserve_alpha=bool(self.preserve_alpha),
            seed=int(self.seed),
            sample_size=sample_size,
            preset_name=self.preset_name,
            custom_palette=custom,
        )


@dataclass(slots=True)
class QuantizeResult:
    """Output bundle returned by the quantization engine."""

    image: Image.Image
    indexed: np.ndarray
    palette_rgb: np.ndarray
    palette: list[PaletteColor]
    metrics: QualityMetrics
    config: QuantizeConfig
    has_alpha: bool = False
    warnings: list[str] = field(default_factory=list)
