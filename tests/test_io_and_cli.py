"""Tests for image I/O, palette exporters, and CLI subcommands."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from color_quantization.cli import main as cli_main
from color_quantization.core import (
    QuantizeConfig,
    estimate_encoded_size,
    export_palette_css,
    export_palette_gpl,
    export_palette_hex,
    export_palette_json,
    load_image,
    quantize_image,
    render_palette_swatch_image,
    save_palette,
    save_quantized_image,
)


def test_save_and_reload_formats_and_scale(gradient_image: Image.Image, tmp_path: Path) -> None:
    res = quantize_image(gradient_image, QuantizeConfig(n_colors=16))

    png_idx = tmp_path / "out_idx.png"
    save_quantized_image(res, png_idx, fmt="PNG_INDEXED", scale=2)
    with Image.open(png_idx) as loaded:
        assert loaded.mode == "P"
        assert loaded.size == (gradient_image.width * 2, gradient_image.height * 2)

    jpg = tmp_path / "out.jpg"
    save_quantized_image(res, jpg, fmt="JPEG", quality=88)
    assert load_image(jpg).size == gradient_image.size

    webp = tmp_path / "out.webp"
    save_quantized_image(res, webp, fmt="WEBP", quality=85)
    assert load_image(webp).size == gradient_image.size

    est_bytes = estimate_encoded_size(res, fmt="PNG_INDEXED")
    assert est_bytes > 0


def test_palette_exporters(gradient_image: Image.Image, tmp_path: Path) -> None:
    res = quantize_image(gradient_image, QuantizeConfig(n_colors=8))
    pal = res.palette

    css = export_palette_css(pal)
    assert ":root {" in css and "--color-01:" in css

    js = json.loads(export_palette_json(pal))
    assert js["count"] == len(pal)

    gpl = export_palette_gpl(pal)
    assert gpl.startswith("GIMP Palette")

    hx = export_palette_hex(pal)
    assert len(hx.strip().splitlines()) == len(pal)

    swatch = render_palette_swatch_image(pal)
    assert swatch.mode == "RGB" and swatch.width >= 640

    for ext in (".png", ".css", ".json", ".gpl", ".hex"):
        p = save_palette(pal, tmp_path / f"pal{ext}")
        assert p.is_file() and p.stat().st_size > 0


def test_cli_run_batch_benchmark_presets(
    gradient_image: Image.Image,
    tmp_path: Path,
    capsys,
) -> None:
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    img_path = in_dir / "grad.png"
    gradient_image.save(img_path)

    # run
    out_img = tmp_path / "quant.png"
    out_pal = tmp_path / "quant.css"
    rc = cli_main(
        [
            "run",
            str(img_path),
            "-o",
            str(out_img),
            "-k",
            "8",
            "--indexed-png",
            "--export-palette",
            str(out_pal),
            "--json-metrics",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["metrics"]["unique_colors_quantized"] <= 8
    assert out_img.is_file() and out_pal.is_file()

    # batch
    out_dir = tmp_path / "batch_out"
    rc = cli_main(["batch", str(in_dir), "-o", str(out_dir), "-k", "6", "--format", "PNG_INDEXED"])
    assert rc == 0
    assert (out_dir / "grad.png").is_file()

    # benchmark
    rc = cli_main(["benchmark", str(img_path), "-k", "8"])
    assert rc == 0
    bench_out = capsys.readouterr().out
    assert "Wu's Optimal" in bench_out and "PSNR" in bench_out

    # presets
    rc = cli_main(["presets"])
    assert rc == 0
    assert "PICO-8" in capsys.readouterr().out
