"""Fast vectorized color-space conversions (sRGB, Linear RGB, OKLab, CIE Lab)."""

from __future__ import annotations

import numpy as np

from .types import ColorSpace

# D65 reference white for CIE XYZ -> CIE Lab
_D65_WHITE = np.array([0.95047, 1.00000, 1.08883], dtype=np.float32)

# sRGB linear <-> CIE XYZ (D65)
_SRGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float32,
)
_XYZ_TO_SRGB = np.linalg.inv(_SRGB_TO_XYZ).astype(np.float32)

# OKLab matrices (Björn Ottosson, D65)
_LIN_TO_LMS = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ],
    dtype=np.float32,
)
_LMS_TO_OKLAB = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ],
    dtype=np.float32,
)
_OKLAB_TO_LMS = np.array(
    [
        [1.0000000000, 0.3963377774, 0.2158037573],
        [1.0000000000, -0.1055613458, -0.0638541728],
        [1.0000000000, -0.0894841775, -1.2914855480],
    ],
    dtype=np.float32,
)
_LMS_TO_LIN = np.array(
    [
        [4.0767416621, -3.3077115913, 0.2309699292],
        [-1.2684380046, 2.6097574011, -0.3413193965],
        [-0.0041960863, -0.7034186147, 1.7076147010],
    ],
    dtype=np.float32,
)

# Precomputed LUT for uint8 sRGB -> linear float32 (exact IEC 61966-2-1)
_U8_TO_LINEAR = np.empty(256, dtype=np.float32)
_u8_vals = np.arange(256, dtype=np.float32) / np.float32(255.0)
_U8_TO_LINEAR[:] = np.where(
    _u8_vals <= np.float32(0.04045),
    _u8_vals / np.float32(12.92),
    np.power((_u8_vals + np.float32(0.055)) / np.float32(1.055), np.float32(2.4)),
)


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB (uint8 in [0, 255] or float in [0, 1]) to linear RGB float32."""
    if rgb.dtype == np.uint8:
        return _U8_TO_LINEAR[rgb]
    c = np.clip(rgb.astype(np.float32, copy=False), 0.0, 1.0)
    return np.where(
        c <= np.float32(0.04045),
        c / np.float32(12.92),
        np.power((c + np.float32(0.055)) / np.float32(1.055), np.float32(2.4)),
    ).astype(np.float32, copy=False)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Convert linear RGB float array to sRGB uint8 in [0, 255]."""
    c = np.clip(linear.astype(np.float32, copy=False), 0.0, 1.0)
    srgb = np.where(
        c <= np.float32(0.0031308),
        c * np.float32(12.92),
        np.float32(1.055) * np.power(c, np.float32(1.0 / 2.4)) - np.float32(0.055),
    )
    return np.clip(np.rint(srgb * np.float32(255.0)), 0.0, 255.0).astype(np.uint8)


def srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB (uint8 [0, 255] or float [0, 1]) to OKLab float32."""
    lin = srgb_to_linear(rgb)
    lms = lin @ _LIN_TO_LMS.T
    lms_c = np.cbrt(lms).astype(np.float32, copy=False)
    return (lms_c @ _LMS_TO_OKLAB.T).astype(np.float32, copy=False)


def oklab_to_srgb(oklab: np.ndarray) -> np.ndarray:
    """Convert OKLab float array to sRGB uint8 [0, 255]."""
    lab = oklab.astype(np.float32, copy=False)
    lms_c = lab @ _OKLAB_TO_LMS.T
    lms = lms_c * lms_c * lms_c
    lin = lms @ _LMS_TO_LIN.T
    return linear_to_srgb(lin)


_LAB_EPS = np.float32((6.0 / 29.0) ** 3)
_LAB_KAPPA = np.float32((29.0 / 3.0) ** 3)


def srgb_to_cielab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB (uint8 [0, 255] or float [0, 1]) to CIE Lab (D65) float32."""
    lin = srgb_to_linear(rgb)
    xyz = (lin @ _SRGB_TO_XYZ.T) / _D65_WHITE
    f = np.where(
        xyz > _LAB_EPS,
        np.cbrt(xyz),
        (_LAB_KAPPA * xyz + np.float32(16.0)) / np.float32(116.0),
    ).astype(np.float32, copy=False)
    l_chan = np.float32(116.0) * f[..., 1] - np.float32(16.0)
    a_chan = np.float32(500.0) * (f[..., 0] - f[..., 1])
    b_chan = np.float32(200.0) * (f[..., 1] - f[..., 2])
    return np.stack((l_chan, a_chan, b_chan), axis=-1).astype(np.float32, copy=False)


def cielab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """Convert CIE Lab (D65) float array to sRGB uint8 [0, 255]."""
    lab_f = lab.astype(np.float32, copy=False)
    l_chan = lab_f[..., 0]
    a_chan = lab_f[..., 1]
    b_chan = lab_f[..., 2]
    fy = (l_chan + np.float32(16.0)) / np.float32(116.0)
    fx = fy + a_chan / np.float32(500.0)
    fz = fy - b_chan / np.float32(200.0)

    delta = np.float32(6.0 / 29.0)
    x = np.where(fx > delta, fx**3, (np.float32(116.0) * fx - np.float32(16.0)) / _LAB_KAPPA)
    y = np.where(fy > delta, fy**3, (np.float32(116.0) * fy - np.float32(16.0)) / _LAB_KAPPA)
    z = np.where(fz > delta, fz**3, (np.float32(116.0) * fz - np.float32(16.0)) / _LAB_KAPPA)

    xyz = np.stack((x, y, z), axis=-1).astype(np.float32, copy=False) * _D65_WHITE
    lin = xyz @ _XYZ_TO_SRGB.T
    return linear_to_srgb(lin)


def rgb_to_space(rgb: np.ndarray, space: ColorSpace) -> np.ndarray:
    """Convert uint8 sRGB array (..., 3) into target working float32 color space."""
    if space == ColorSpace.OKLAB:
        return srgb_to_oklab(rgb)
    if space == ColorSpace.CIELAB:
        return srgb_to_cielab(rgb)
    if rgb.dtype == np.uint8:
        return (rgb.astype(np.float32) / np.float32(255.0)).astype(np.float32, copy=False)
    return np.clip(rgb.astype(np.float32, copy=False), 0.0, 1.0)


def space_to_rgb(arr: np.ndarray, space: ColorSpace) -> np.ndarray:
    """Convert working float32 color space array (..., 3) back to sRGB uint8 [0, 255]."""
    if space == ColorSpace.OKLAB:
        return oklab_to_srgb(arr)
    if space == ColorSpace.CIELAB:
        return cielab_to_srgb(arr)
    return np.clip(
        np.rint(arr.astype(np.float32, copy=False) * np.float32(255.0)), 0.0, 255.0
    ).astype(np.uint8)


def rgb_to_hex(rgb: tuple[int, int, int] | np.ndarray) -> str:
    """Format an RGB triplet as uppercase #RRGGBB."""
    return f"#{int(rgb[0]):02X}{int(rgb[1]):02X}{int(rgb[2]):02X}"


def hex_to_rgb(hex_code: str) -> tuple[int, int, int]:
    """Parse #RRGGBB or RRGGBB string into an (R, G, B) uint8 tuple."""
    clean = hex_code.strip().lstrip("#")
    if len(clean) == 3:
        clean = "".join(ch * 2 for ch in clean)
    if len(clean) != 6:
        raise ValueError(f"Invalid hex color: {hex_code!r}")
    return (int(clean[0:2], 16), int(clean[2:4], 16), int(clean[4:6], 16))
