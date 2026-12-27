# Color Quantization Studio

<div align="center">
  <img src="assets/screenshots/studio-dark.png" alt="Color Quantization Studio — Dark Pro Mode" width="100%"/>
</div>

<p align="center">
  <strong>Perceptual color quantization engine, CLI, and native PySide6 (Qt6) desktop studio.</strong><br/>
  Fast vectorized NumPy/SciPy algorithms · OKLab & CIE Lab color science · Interactive split-curtain comparison · Live palette editing · Zero <code>scikit-learn</code> or <code>matplotlib</code> bloat.
</p>

---

## Highlights

- **Native Qt6 Desktop Studio** — Calibrated **Dark Pro Studio** (neutral darkroom surfaces for unbiased color evaluation) and **Light Editorial Studio** themes, persisted automatically via `QSettings`.
- **6 Quantization Algorithms** — Xiaolin Wu's 3D variance-minimizing quantizer, histogram-weighted K-Means++ (Fast & Exact), Weighted Median Cut, Bottom-Up Octree, and curated Preset Palettes (`PICO-8`, `Game Boy`, `Nord`, `Catppuccin Mocha`, `Gruvbox`, `Solarized`, `Vaporwave`, `NES Classic`, `Monochrome 4`, `Sepia`).
- **Perceptual Color Spaces** — Cluster and map pixels in **OKLab**, **CIE Lab (D65)**, or **sRGB** using exact vectorized `float32` transforms.
- **7 Mapping & Dithering Modes** — Nearest Neighbor, Floyd-Steinberg (with a fast padded Pillow C path for full-strength sRGB), Serpentine Atkinson, Serpentine Sierra Lite, and Ordered Bayer `2×2`, `4×4`, `8×8` with adjustable strength (`0–100%`).
- **Interactive Comparison Viewport** — Four view modes (`Split` draggable curtain, synchronized `Side-by-Side`, `Result`, `Original`), cursor-centered wheel zoom (`0.1×–32×`), pixel grid overlay at `≥10×`, drag-and-drop file loading, clipboard paste (`Ctrl/Cmd+V`), `Space` peek-original, and live pixel hover inspector.
- **Live Editable Palette Dock** — Proportional color-distribution bar, clean dominance-ordered `#HEX` swatches with coverage tooltips, single-click copy, double-click live color override with instant re-mapping, and exports to **PNG Swatch Sheet**, **CSS Variables**, **JSON**, **GIMP/Aseprite `.gpl`**, and **HEX**.
- **Production Exports & Batch Queue** — Save truecolor PNG, compact **8-bit Indexed PNG**, JPEG, WebP, BMP, or TIFF with optional nearest-neighbor integer scaling (`1× / 2× / 4×`) and live estimated file size readout. Run background batch queues directly from the GUI or CLI.
- **Full Objective & Perceptual Telemetry** — Real-time **PSNR**, **RMSE**, luminance **SSIM**, **CIE Lab ΔE76** (mean & P95), unique color reduction, and runtime (ms).

---

## Demo

<div align="center">
  <img src="assets/demo/studio-demo.gif" alt="Color Quantization Studio Demo" width="100%"/>
</div>

Watch the full high-definition walkthrough: [assets/demo/studio-demo.mp4](assets/demo/studio-demo.mp4).

---

## Visual Showcase

| Light Editorial Studio (Side-by-Side) | Algorithm & Dithering Comparison (16 Colors) |
| :---: | :---: |
| ![Light Studio Mode](assets/screenshots/studio-light.png) | ![Algorithm Comparison](assets/screenshots/comparison.png) |

---

## Performance Benchmarks

Measured locally on `Color-Quantization.jpeg` (**1024 × 1024 px**, 293,021 unique colors → `k=16` colors, **OKLab**, no dithering) using `uv run color-quantize benchmark Color-Quantization.jpeg -k 16`:

| Algorithm | Time (ms) | PSNR (dB) | SSIM | Mean ΔE | P95 ΔE | Colors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Wu's Optimal** | 175.2 | **23.55** | 0.9022 | 9.90 | 29.92 | 16 |
| **K-Means++ Fast** | 190.5 | 23.36 | 0.9073 | 9.43 | **28.99** | 16 |
| **K-Means++ Exact** | 775.7 | 23.38 | **0.9152** | **9.42** | 31.58 | 16 |
| **Median Cut** | 164.6 | 21.64 | 0.8823 | 11.60 | 35.07 | 16 |
| **Octree** | **134.0** | 20.59 | 0.8684 | 13.12 | 30.70 | 16 |

---

## Quick Start

Requires **Python 3.10+** and [`uv`](https://docs.astral.sh/uv/) (recommended).

```bash
git clone https://github.com/krialm/color_quantization.git
cd color_quantization
uv sync
```

### Launch the Desktop App

```bash
uv run color-quantization
# or
uv run python main.py
# or pass an image directly
uv run color-quantization path/to/image.png
```

### CLI Usage

```bash
# Quantize a single image with indexed PNG output & CSS palette export
uv run color-quantize run Color-Quantization.jpeg -o output.png \
  -k 16 --algo wu --space oklab --dither floyd_steinberg --dither-strength 0.8 \
  --indexed-png --export-palette palette.css

# Batch-quantize a folder recursively
uv run color-quantize batch ./photos -o ./quantized --recursive -k 24 --format PNG_INDEXED

# Benchmark all 5 clustering algorithms on any image
uv run color-quantize benchmark Color-Quantization.jpeg -k 16 --space oklab

# List built-in workflow & palette presets
uv run color-quantize presets
```

### Python Library API

```python
from color_quantization import (
    Algorithm,
    ColorSpace,
    DitherMethod,
    QuantizeConfig,
    load_image,
    quantize_image,
    save_palette,
    save_quantized_image,
)

image = load_image("Color-Quantization.jpeg")
config = QuantizeConfig(
    n_colors=16,
    algorithm=Algorithm.WU,
    color_space=ColorSpace.OKLAB,
    dither=DitherMethod.BAYER_4X4,
    dither_strength=0.85,
)

result = quantize_image(image, config)
print(
    f"PSNR: {result.metrics.psnr_db:.2f} dB | SSIM: {result.metrics.ssim:.4f} | ΔE: {result.metrics.mean_delta_e:.2f}"
)

save_quantized_image(result, "output.png", fmt="PNG_INDEXED")
save_palette(result.palette, "palette.json")
```

---

## Architecture

```mermaid
flowchart LR
    UI["PySide6 Studio UI\n(ui/main_window.py)"] --> Worker["Background QRunnable\n(ui/workers.py)"]
    CLI["CLI (cli.py)"] --> Engine["Quantization Engine\n(core/engine.py)"]
    Worker --> Engine
    Engine --> CS["Color Spaces\nOKLab / CIE Lab / sRGB"]
    Engine --> Algo["Algorithms\nWu · K-Means++ · Median Cut · Octree · Preset"]
    Engine --> Dither["Dithering & LUT\nBayer · Floyd-Steinberg · Atkinson · Sierra Lite"]
    Engine --> Metrics["Quality Metrics\nPSNR · RMSE · SSIM · ΔE76"]
    Engine --> IO["I/O & Exporters\nIndexed PNG · WebP · CSS · JSON · GPL"]
```

```text
color_quantization/
├── src/color_quantization/
│   ├── core/
│   │   ├── algorithms.py       # Wu, K-Means++ Fast/Exact, Median Cut, Octree, Preset
│   │   ├── color_space.py      # Vectorized sRGB, Linear, OKLab, CIE Lab (D65)
│   │   ├── dithering.py        # Chunked BLAS mapping, Bayer 2/4/8, serpentine diffusion
│   │   ├── engine.py           # High-level pipeline & instant custom-palette remap
│   │   ├── io_utils.py         # EXIF-aware I/O, indexed PNG, palette exporters
│   │   ├── metrics.py          # PSNR, RMSE, windowed SSIM, CIE Lab ΔE76
│   │   ├── presets.py          # 10 curated palettes & 4 studio workflow presets
│   │   └── types.py            # Enums, dataclasses, CancellationToken
│   ├── ui/
│   │   ├── widgets/
│   │   │   ├── canvas.py       # Split curtain, side-by-side, zoom/pan, pixel grid, DnD
│   │   │   ├── palette_panel.py# Proportional bar, editable swatches & export
│   │   │   ├── metrics_bar.py  # Bottom telemetry & live pixel hover readout
│   │   │   ├── export_dialog.py# Format, quality, scale & live size estimation
│   │   │   └── batch_dialog.py # Multi-file background export queue
│   │   ├── app.py              # Qt6 bootstrap
│   │   ├── icons.py            # Tinted Lucide-style SVG icons & app icon
│   │   ├── main_window.py      # Studio shell, inspector, shortcuts, QSettings
│   │   ├── theme.py            # Dark Pro & Light Editorial design tokens & QSS
│   │   └── workers.py          # Thread-safe cancellable QuantizeWorker & BatchWorker
│   ├── cli.py                  # run, batch, benchmark, presets subcommands
│   ├── __main__.py             # Launches GUI (no args) or CLI (subcommands)
│   └── __init__.py             # Public library exports
├── packaging/
│   ├── color_quantization.spec # Cross-platform PyInstaller spec (macOS / Windows / Linux)
│   └── README.md               # Optional standalone bundle instructions
├── tests/                      # Unit, color science, dithering, CLI & offscreen Qt6 tests
├── assets/
│   ├── demo/                   # Demo walkthrough video (MP4) & animated preview (GIF)
│   └── screenshots/            # Captured Dark/Light Studio UI & comparison images
├── Color-Quantization.jpeg     # Built-in sample image
├── main.py                     # Thin desktop launcher
└── pyproject.toml              # uv / Hatchling packaging & Ruff / Pytest config
```

---

## Keyboard Shortcuts

| Shortcut | Action |
| --- | --- |
| `Ctrl/Cmd + O` | Open image |
| `Ctrl/Cmd + S` | Export quantized image |
| `Ctrl/Cmd + V` | Paste image from clipboard |
| `Ctrl/Cmd + T` | Toggle Dark / Light theme |
| `Hold Space` | Peek original image |
| `1` / `2` / `3` / `4` | Split / Side-by-Side / Result / Original |
| `+` / `-` / `0` | Zoom in / Zoom out / Reset to 100% |

---

## Cross-Platform Packaging

Standalone desktop bundles for **macOS (`.app`)**, **Windows (`.exe`)**, and **Linux** can be built optionally using the included PyInstaller spec. See [packaging/README.md](packaging/README.md).

---

## Development

```bash
# Run full test suite (includes offscreen Qt6 smoke tests)
QT_QPA_PLATFORM=offscreen uv run pytest -v

# Lint & format checks
uv run ruff check .
uv run ruff format --check .
```

---

## Contributing

Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for local setup, architecture guidelines, how to add new quantization or dithering algorithms, testing rules, and the PR checklist.

---

## Author & License

Developed by **Artem Konotopchyk**.  
Released under the [MIT License](LICENSE).
