"""Image I/O, indexed PNG encoding, live size estimation, and palette exporters."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from .types import PaletteColor, QuantizeResult

SUPPORTED_INPUT_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
    ".gif",
)

SUPPORTED_OUTPUT_FORMATS: dict[str, tuple[str, str]] = {
    "PNG": ("png", "PNG (Truecolor)"),
    "PNG_INDEXED": ("png", "PNG (Indexed 8-bit)"),
    "JPEG": ("jpg", "JPEG"),
    "WEBP": ("webp", "WebP"),
    "BMP": ("bmp", "BMP"),
    "TIFF": ("tiff", "TIFF"),
}


def find_sample_image() -> Path | None:
    """Locate the bundled sample image ``Color-Quantization.jpeg`` if present."""
    here = Path(__file__).resolve()
    candidates = [
        here.parents[3] / "Color-Quantization.jpeg",
        here.parents[2] / "Color-Quantization.jpeg",
        Path.cwd() / "Color-Quantization.jpeg",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def image_has_transparency(image: Image.Image) -> bool:
    """Return True if an image actually carries non-opaque alpha pixels."""
    if image.mode not in ("RGBA", "LA") and not (
        image.mode == "P" and "transparency" in image.info
    ):
        return False
    rgba = image.convert("RGBA")
    alpha = np.asarray(rgba.getchannel("A"), dtype=np.uint8)
    return bool(np.any(alpha < 255))


def load_image(path: str | Path) -> Image.Image:
    """Load an image, honor EXIF orientation, and normalize to RGB or RGBA."""
    file_path = Path(path)
    with Image.open(file_path) as raw:
        transposed = ImageOps.exif_transpose(raw)
        if image_has_transparency(transposed):
            return transposed.convert("RGBA").copy()
        return transposed.convert("RGB").copy()


def _prepare_output_image(
    result: QuantizeResult,
    fmt: str,
    indexed_png: bool = False,
    scale: int = 1,
) -> tuple[Image.Image, str]:
    """Return ``(pil_image, pillow_format)`` prepared for encoding."""
    fmt_key = fmt.upper()
    use_indexed = indexed_png or fmt_key == "PNG_INDEXED"
    pillow_fmt = "PNG" if fmt_key == "PNG_INDEXED" else fmt_key
    if pillow_fmt == "JPG":
        pillow_fmt = "JPEG"

    img = result.image
    if scale > 1:
        new_size = (img.width * scale, img.height * scale)
        if use_indexed and pillow_fmt == "PNG" and result.palette_rgb.shape[0] <= 256:
            idx_img = Image.fromarray(result.indexed.astype(np.uint8), mode="P")
            idx_img = idx_img.resize(new_size, Image.Resampling.NEAREST)
            k = result.palette_rgb.shape[0]
            padded = np.empty((256, 3), dtype=np.uint8)
            padded[:k] = result.palette_rgb
            padded[k:] = result.palette_rgb[-1]
            idx_img.putpalette(padded.reshape(-1).tolist())
            return idx_img, "PNG"
        img = img.resize(new_size, Image.Resampling.NEAREST)

    if use_indexed and pillow_fmt == "PNG" and result.palette_rgb.shape[0] <= 256:
        k = result.palette_rgb.shape[0]
        idx_img = Image.fromarray(result.indexed.astype(np.uint8), mode="P")
        padded = np.empty((256, 3), dtype=np.uint8)
        padded[:k] = result.palette_rgb
        padded[k:] = result.palette_rgb[-1]
        idx_img.putpalette(padded.reshape(-1).tolist())
        return idx_img, "PNG"

    if pillow_fmt in ("JPEG", "BMP") and img.mode == "RGBA":
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.getchannel("A"))
        return bg, pillow_fmt

    return img, pillow_fmt


def save_quantized_image(
    result: QuantizeResult,
    path: str | Path,
    fmt: str | None = None,
    quality: int = 92,
    indexed_png: bool = False,
    scale: int = 1,
) -> Path:
    """Save a quantized image to disk in the requested format."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if fmt is None:
        ext = out_path.suffix.lower().lstrip(".")
        fmt = {"jpg": "JPEG", "jpeg": "JPEG", "tif": "TIFF"}.get(ext, ext.upper() or "PNG")

    img, pillow_fmt = _prepare_output_image(result, fmt=fmt, indexed_png=indexed_png, scale=scale)
    save_kwargs: dict[str, object] = {}
    if pillow_fmt == "JPEG":
        save_kwargs = {"quality": int(quality), "optimize": True}
    elif pillow_fmt == "WEBP":
        save_kwargs = {"quality": int(quality), "method": 4}
    elif pillow_fmt == "PNG":
        save_kwargs = {"optimize": True}

    img.save(out_path, format=pillow_fmt, **save_kwargs)
    return out_path


def estimate_encoded_size(
    result: QuantizeResult,
    fmt: str = "PNG",
    quality: int = 92,
    indexed_png: bool = False,
    scale: int = 1,
) -> int:
    """Estimate encoded output file size in bytes without touching disk."""
    img, pillow_fmt = _prepare_output_image(result, fmt=fmt, indexed_png=indexed_png, scale=scale)
    buf = io.BytesIO()
    save_kwargs: dict[str, object] = {}
    if pillow_fmt == "JPEG":
        save_kwargs = {"quality": int(quality), "optimize": True}
    elif pillow_fmt == "WEBP":
        save_kwargs = {"quality": int(quality), "method": 2}
    elif pillow_fmt == "PNG":
        save_kwargs = {"optimize": False}
    img.save(buf, format=pillow_fmt, **save_kwargs)
    return buf.tell()


def format_bytes(num_bytes: int) -> str:
    """Format a byte count cleanly (e.g. ``184.2 KB``)."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


# ---------------------------------------------------------------------------
# Palette exporters
# ---------------------------------------------------------------------------


def export_palette_hex(palette: list[PaletteColor]) -> str:
    return "\n".join(c.hex_code for c in palette) + "\n"


def export_palette_css(palette: list[PaletteColor], prefix: str = "color") -> str:
    lines = [":root {"]
    for i, c in enumerate(palette, start=1):
        lines.append(f"  --{prefix}-{i:02d}: {c.hex_code}; /* {c.proportion * 100:.1f}% */")
    lines.append("}")
    return "\n".join(lines) + "\n"


def export_palette_json(palette: list[PaletteColor]) -> str:
    payload = [
        {
            "hex": c.hex_code,
            "rgb": list(c.rgb),
            "proportion": round(c.proportion, 6),
            "pixel_count": c.pixel_count,
        }
        for c in palette
    ]
    return json.dumps({"colors": payload, "count": len(payload)}, indent=2) + "\n"


def export_palette_gpl(palette: list[PaletteColor], name: str = "Quantized Palette") -> str:
    lines = [
        "GIMP Palette",
        f"Name: {name}",
        f"Columns: {min(8, max(1, len(palette)))}",
        "#",
    ]
    for c in palette:
        r, g, b = c.rgb
        lines.append(f"{r:3d} {g:3d} {b:3d}\t{c.hex_code}")
    return "\n".join(lines) + "\n"


def render_palette_swatch_image(
    palette: list[PaletteColor],
    title: str = "Color Quantization Studio — Palette",
) -> Image.Image:
    """Render a crisp studio swatch sheet PNG with proportional bar and hex cards."""
    n = max(1, len(palette))
    cols = min(8, n)
    rows = (n + cols - 1) // cols

    pad = 32
    card_w, card_h, gap = 124, 108, 14
    bar_h = 26
    header_h = 44

    width = pad * 2 + cols * card_w + (cols - 1) * gap
    width = max(width, 640)
    height = pad * 2 + header_h + bar_h + 24 + rows * card_h + (rows - 1) * gap

    bg = (22, 22, 26)
    card_bg = (32, 32, 38)
    border = (54, 54, 66)
    text_primary = (244, 244, 246)
    text_muted = (161, 161, 170)

    canvas = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    draw.text((pad, pad), title, fill=text_primary, font=font)
    draw.text((pad, pad + 18), f"{len(palette)} colors", fill=text_muted, font=font)

    # Proportional coverage bar
    bar_y = pad + header_h
    bar_w = width - pad * 2
    x_cursor = pad
    total_prop = sum(c.proportion for c in palette) or 1.0
    for i, c in enumerate(palette):
        seg_w = round(bar_w * (c.proportion / total_prop))
        if i == len(palette) - 1:
            seg_w = pad + bar_w - x_cursor
        if seg_w > 0:
            draw.rectangle([x_cursor, bar_y, x_cursor + seg_w, bar_y + bar_h], fill=c.rgb)
            x_cursor += seg_w
    draw.rectangle([pad, bar_y, pad + bar_w, bar_y + bar_h], outline=border, width=1)

    # Swatch grid
    grid_y = bar_y + bar_h + 24
    for i, c in enumerate(palette):
        row = i // cols
        col = i % cols
        x0 = pad + col * (card_w + gap)
        y0 = grid_y + row * (card_h + gap)
        x1 = x0 + card_w
        y1 = y0 + card_h

        draw.rounded_rectangle([x0, y0, x1, y1], radius=8, fill=card_bg, outline=border, width=1)
        draw.rounded_rectangle([x0 + 6, y0 + 6, x1 - 6, y0 + 68], radius=5, fill=c.rgb)
        draw.text((x0 + 10, y0 + 76), c.hex_code, fill=text_primary, font=font)
        draw.text((x0 + 10, y0 + 91), f"{c.proportion * 100:.1f}%", fill=text_muted, font=font)

    return canvas


def save_palette(palette: list[PaletteColor], path: str | Path) -> Path:
    """Save a palette in CSS, JSON, GPL, HEX, or PNG swatch-sheet format."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ext = out_path.suffix.lower()
    if ext == ".png":
        img = render_palette_swatch_image(palette, title=out_path.stem)
        img.save(out_path, format="PNG")
    elif ext == ".css":
        out_path.write_text(export_palette_css(palette), encoding="utf-8")
    elif ext == ".json":
        out_path.write_text(export_palette_json(palette), encoding="utf-8")
    elif ext == ".gpl":
        out_path.write_text(export_palette_gpl(palette, name=out_path.stem), encoding="utf-8")
    else:
        out_path.write_text(export_palette_hex(palette), encoding="utf-8")
    return out_path
