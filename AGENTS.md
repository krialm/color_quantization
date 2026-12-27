# AGENTS.md

Repository guide for AI coding agents working on **Color Quantization Studio**.

## Overview & Architecture

Pure-Python perceptual color quantization library, CLI, and native PySide6 (Qt6) desktop app. Keep layers strictly decoupled:

- `src/color_quantization/core/` — Pure `numpy` / `scipy` / `pillow` quantization engine. **Never import `PySide6` here.**
  - `types.py` — Enums (`Algorithm`, `ColorSpace`, `DitherMethod`), dataclasses (`QuantizeConfig`, `QuantizeResult`, `PaletteColor`, `QualityMetrics`), `CancellationToken`.
  - `color_space.py` — Vectorized `float32` transforms (`sRGB`, Linear, `OKLab`, `CIE Lab` D65) and hex helpers.
  - `algorithms.py` — `wu_quantize`, `kmeans_quantize` (Fast & Exact), `median_cut_quantize`, `octree_quantize`, `preset_palette_quantize`.
  - `dithering.py` — Chunked BLAS nearest-neighbor mapping, vectorized ordered Bayer (`2/4/8`), serpentine error diffusion (`Floyd-Steinberg`, `Atkinson`, `Sierra Lite`) via 15-bit perceptual LUT.
  - `metrics.py` — PSNR, RMSE, windowed 7×7 luminance SSIM, CIE Lab ΔE76 (mean & P95), unique color counts.
  - `presets.py` — Built-in `PALETTE_PRESETS` and one-click `WORKFLOW_PRESETS`.
  - `io_utils.py` — EXIF-aware loading, alpha preservation, true 8-bit indexed PNG encoding, live size estimation, and palette exporters (`PNG`, `CSS`, `JSON`, `GPL`, `HEX`).
  - `engine.py` — High-level `quantize_image()` and instant `remap_with_palette()`.
- `src/color_quantization/cli.py` — `argparse` CLI (`run`, `batch`, `benchmark`, `presets`).
- `src/color_quantization/__main__.py` — Launches GUI with no args, or delegates to CLI with subcommands.
- `src/color_quantization/ui/` — PySide6 desktop app (Dark Pro default + Light Editorial toggle persisted via `QSettings`).
  - `main_window.py`, `app.py`, `theme.py`, `icons.py`, `workers.py`.
  - `widgets/` — `canvas.py`, `palette_panel.py`, `metrics_bar.py`, `export_dialog.py`, `batch_dialog.py`.
- `tests/` — Pytest suite (`conftest.py`, `test_color_space.py`, `test_algorithms.py`, `test_dithering.py`, `test_metrics.py`, `test_io_and_cli.py`, `test_ui_smoke.py`).
- `main.py` — Thin root launcher calling `color_quantization.ui.app.main()`.
- `packaging/` — Optional cross-platform PyInstaller spec (`color_quantization.spec`) and guide (`README.md`).

## Environment & Dependencies

- Python **3.11** (`.python-version`), `requires-python = ">=3.10"`, managed with `uv`.
- Runtime dependencies stay lean: `numpy`, `scipy`, `pillow`, `PySide6`. **Do not add `scikit-learn` or `matplotlib`.**
- Dev dependencies: `pytest`, `ruff` (line length `100`, rules `E, F, I, UP, B, SIM`).

## Standard Commands

```bash
uv sync
QT_QPA_PLATFORM=offscreen uv run pytest -v
uv run ruff check .
uv run ruff format --check .
uv run color-quantize benchmark Color-Quantization.jpeg -k 16
uv run color-quantization
```

Inside restricted sandboxes where `uv` fails on network/SystemConfiguration, invoke `.venv/bin/pytest`, `.venv/bin/ruff`, and `.venv/bin/color-quantize` directly.

## Codebase Pitfalls & Conventions

- **PySide6 `QComboBox.currentData()` unboxes `(str, Enum)`**: Always wrap retrieved values with `Algorithm(...)` / `DitherMethod(...)` instead of trusting enum methods directly on `.currentData()`.
- **`QImage` buffer ownership**: When wrapping a NumPy array in `QImage`, always return `.copy()` so Python GC never frees the backing buffer while Qt paints it.
- **Qt thread safety**: Never construct `QPixmap` or touch `QWidget` inside `QRunnable.run()`; pass `PIL.Image` / NumPy arrays back over Qt signals and convert on the main thread.
- **Pillow 256-slot palette bug**: When calling `Image.quantize(palette=pal_img)` with `K < 256` colors, pad unused entries with copies of `palette_rgb[-1]` (never `(0, 0, 0)`), or dark pixels will snap to unused black slots.
- **View-mode toggle vs `ViewMode.ORIGINAL`**: The top toolbar exposes 3 segmented buttons (`Split`, `Side`, `Result`), while `ViewMode.ORIGINAL` stays accessible via key `4`, `Space` hold-to-peek, and `set_view_mode(ViewMode.ORIGINAL)`. Guard `if mode in self._view_buttons:` when updating checked state.
- **Headless Qt tests**: Always run UI tests with `QT_QPA_PLATFORM=offscreen` and reuse the single `QApplication` instance (`scope="module"` fixture).
- **UI design tone**: Keep the desktop app calm and uncluttered — avoid re-introducing nested bordered cards, redundant toolbar controls, or verbose subtitles. Use `Advanced` disclosure for secondary controls.
- **Packaging & CI**: Keep `packaging/color_quantization.spec` ready for local builds on macOS, Windows, and Linux. Do **not** run binary builds or add `.github/workflows/` unless the user explicitly asks.

## Where to Make Common Changes

- **New algorithm**: `Algorithm` in `core/types.py` → implement in `core/algorithms.py` (check `cancel_token` in loops, return contiguous `(K, 3)` `uint8`) → dispatch in `core/engine.py` → add test in `tests/test_algorithms.py`.
- **New dithering method**: `DitherMethod` in `core/types.py` → implement / add kernel in `core/dithering.py` → add test in `tests/test_dithering.py`.
- **New palette or workflow preset**: `PALETTE_PRESETS` / `WORKFLOW_PRESETS` in `core/presets.py` (add short label in `_PRESET_SHORT_LABELS` inside `ui/main_window.py` if adding a workflow preset).
- **Commit style**: Use Conventional Commits (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`).
