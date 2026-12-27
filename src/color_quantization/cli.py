"""Command-line interface for Color Quantization Studio."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path

from .core import (
    PALETTE_PRESETS,
    SUPPORTED_INPUT_EXTENSIONS,
    WORKFLOW_PRESETS,
    Algorithm,
    ColorSpace,
    DitherMethod,
    QuantizeConfig,
    format_bytes,
    load_image,
    quantize_image,
    save_palette,
    save_quantized_image,
)


def _add_quant_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("-k", "--colors", type=int, default=16, help="Number of colors (1-256).")
    parser.add_argument(
        "--algo",
        choices=[a.value for a in Algorithm],
        default=Algorithm.WU.value,
        help="Quantization algorithm.",
    )
    parser.add_argument(
        "--space",
        choices=[s.value for s in ColorSpace],
        default=ColorSpace.OKLAB.value,
        help="Perceptual working color space.",
    )
    parser.add_argument(
        "--dither",
        choices=[d.value for d in DitherMethod],
        default=DitherMethod.NONE.value,
        help="Dithering method.",
    )
    parser.add_argument(
        "--dither-strength",
        type=float,
        default=1.0,
        help="Dithering intensity in [0.0, 1.0].",
    )
    parser.add_argument(
        "--preset",
        dest="preset_name",
        default=None,
        help="Named preset palette (used with --algo preset).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for K-Means++.")
    parser.add_argument(
        "--no-alpha",
        action="store_true",
        help="Flatten alpha transparency instead of preserving it.",
    )
    parser.add_argument(
        "--indexed-png",
        action="store_true",
        help="Write PNG outputs in true 8-bit indexed palette ('P') mode.",
    )
    parser.add_argument(
        "--scale",
        type=int,
        default=1,
        help="Integer nearest-neighbor upscale factor for export (e.g. 2, 4).",
    )
    parser.add_argument(
        "--quality",
        type=int,
        default=92,
        help="Compression quality for JPEG/WebP exports (1-100).",
    )


def _config_from_args(args: argparse.Namespace) -> QuantizeConfig:
    return QuantizeConfig(
        n_colors=args.colors,
        algorithm=Algorithm(args.algo),
        color_space=ColorSpace(args.space),
        dither=DitherMethod(args.dither),
        dither_strength=args.dither_strength,
        preserve_alpha=not args.no_alpha,
        seed=args.seed,
        preset_name=args.preset_name,
    )


def _metrics_dict(result) -> dict[str, object]:
    m = result.metrics
    return {
        "psnr_db": None if math.isinf(m.psnr_db) else round(m.psnr_db, 3),
        "rmse": round(m.rmse, 4),
        "ssim": round(m.ssim, 5),
        "mean_delta_e": round(m.mean_delta_e, 3),
        "p95_delta_e": round(m.p95_delta_e, 3),
        "unique_colors_original": m.unique_colors_original,
        "unique_colors_quantized": m.unique_colors_quantized,
        "elapsed_ms": round(m.elapsed_ms, 2),
    }


def _cmd_run(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    if not in_path.is_file():
        print(f"Error: input file not found: {in_path}", file=sys.stderr)
        return 1

    image = load_image(in_path)
    config = _config_from_args(args)
    result = quantize_image(image, config)

    out_path = save_quantized_image(
        result,
        args.output,
        quality=args.quality,
        indexed_png=args.indexed_png,
        scale=max(1, args.scale),
    )

    if args.export_palette:
        save_palette(result.palette, args.export_palette)

    if args.json_metrics:
        payload = {
            "input": str(in_path),
            "output": str(out_path),
            "output_bytes": out_path.stat().st_size,
            "palette": [c.hex_code for c in result.palette],
            "metrics": _metrics_dict(result),
        }
        print(json.dumps(payload, indent=2))
    else:
        m = result.metrics
        psnr_str = "∞ dB" if math.isinf(m.psnr_db) else f"{m.psnr_db:.2f} dB"
        print(
            f"Saved {out_path} ({format_bytes(out_path.stat().st_size)}) | "
            f"{m.unique_colors_original:,} -> {m.unique_colors_quantized} colors | "
            f"PSNR {psnr_str} | SSIM {m.ssim:.4f} | ΔE {m.mean_delta_e:.2f} | "
            f"{m.elapsed_ms:.1f} ms"
        )
        if args.export_palette:
            print(f"Palette exported to {args.export_palette}")
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    if not in_dir.is_dir():
        print(f"Error: input directory not found: {in_dir}", file=sys.stderr)
        return 1

    pattern = "**/*" if args.recursive else "*"
    files = sorted(
        p
        for p in in_dir.glob(pattern)
        if p.is_file() and p.suffix.lower() in SUPPORTED_INPUT_EXTENSIONS
    )
    if not files:
        print(f"No supported images found in {in_dir}", file=sys.stderr)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    config = _config_from_args(args)
    ext = args.format.lower().lstrip(".")
    if ext == "png_indexed":
        ext = "png"

    for i, path in enumerate(files, start=1):
        rel = path.relative_to(in_dir)
        dest = (out_dir / rel).with_suffix(f".{ext}")
        image = load_image(path)
        result = quantize_image(image, config)
        save_quantized_image(
            result,
            dest,
            fmt=args.format,
            quality=args.quality,
            indexed_png=args.indexed_png or args.format.upper() == "PNG_INDEXED",
            scale=max(1, args.scale),
        )
        print(
            f"[{i}/{len(files)}] {rel} -> {dest.name} "
            f"({result.metrics.elapsed_ms:.1f} ms, ΔE {result.metrics.mean_delta_e:.2f})"
        )
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    if not in_path.is_file():
        print(f"Error: input file not found: {in_path}", file=sys.stderr)
        return 1

    image = load_image(in_path)
    space = ColorSpace(args.space)
    dither = DitherMethod(args.dither)
    algos = [
        Algorithm.WU,
        Algorithm.KMEANS_FAST,
        Algorithm.KMEANS_EXACT,
        Algorithm.MEDIAN_CUT,
        Algorithm.OCTREE,
    ]

    print(
        f"Benchmark: {in_path.name} ({image.width}×{image.height}) | "
        f"k={args.colors} | space={space.label} | dither={dither.label}\n"
    )
    print("| Algorithm | Time (ms) | PSNR (dB) | SSIM | Mean ΔE | P95 ΔE | Colors |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for algo in algos:
        cfg = QuantizeConfig(
            n_colors=args.colors,
            algorithm=algo,
            color_space=space,
            dither=dither,
            seed=42,
        )
        res = quantize_image(image, cfg)
        m = res.metrics
        psnr_str = "∞" if math.isinf(m.psnr_db) else f"{m.psnr_db:.2f}"
        print(
            f"| {algo.label} | {m.elapsed_ms:.1f} | {psnr_str} | {m.ssim:.4f} | "
            f"{m.mean_delta_e:.2f} | {m.p95_delta_e:.2f} | {m.unique_colors_quantized} |"
        )
    return 0


def _cmd_presets(_args: argparse.Namespace) -> int:
    print("Workflow Presets:")
    for wp in WORKFLOW_PRESETS:
        print(
            f"  - {wp.name}: k={wp.n_colors}, {wp.algorithm.label}, "
            f"{wp.color_space.label}, {wp.dither.label} ({int(wp.dither_strength * 100)}%)"
        )
    print("\nBuilt-in Palette Presets:")
    for name, hexes in PALETTE_PRESETS.items():
        print(
            f"  - {name} ({len(hexes)} colors): {' '.join(hexes[:6])}"
            + (" ..." if len(hexes) > 6 else "")
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="color-quantize",
        description="Color Quantization Studio — perceptual image quantization CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Quantize a single image.")
    p_run.add_argument("input", help="Input image path.")
    p_run.add_argument("-o", "--output", required=True, help="Output image path.")
    p_run.add_argument(
        "--export-palette",
        default=None,
        help="Optional palette export path (.css, .json, .gpl, .hex, .png).",
    )
    p_run.add_argument(
        "--json-metrics",
        action="store_true",
        help="Print JSON output containing metrics and palette.",
    )
    _add_quant_args(p_run)
    p_run.set_defaults(func=_cmd_run)

    p_batch = sub.add_parser("batch", help="Quantize all images in a directory.")
    p_batch.add_argument("input_dir", help="Input directory path.")
    p_batch.add_argument("-o", "--output-dir", required=True, help="Output directory path.")
    p_batch.add_argument("--recursive", action="store_true", help="Recurse into subdirectories.")
    p_batch.add_argument(
        "--format",
        default="PNG",
        choices=["PNG", "PNG_INDEXED", "JPEG", "WEBP", "BMP", "TIFF"],
        help="Output image format.",
    )
    _add_quant_args(p_batch)
    p_batch.set_defaults(func=_cmd_batch)

    p_bench = sub.add_parser("benchmark", help="Benchmark all clustering algorithms on an image.")
    p_bench.add_argument("input", help="Input image path.")
    p_bench.add_argument("-k", "--colors", type=int, default=16, help="Number of colors.")
    p_bench.add_argument(
        "--space",
        choices=[s.value for s in ColorSpace],
        default=ColorSpace.OKLAB.value,
        help="Working color space.",
    )
    p_bench.add_argument(
        "--dither",
        choices=[d.value for d in DitherMethod],
        default=DitherMethod.NONE.value,
        help="Dithering method.",
    )
    p_bench.set_defaults(func=_cmd_benchmark)

    p_presets = sub.add_parser("presets", help="List available workflow and palette presets.")
    p_presets.set_defaults(func=_cmd_presets)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
