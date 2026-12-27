# Contributing to Color Quantization Studio

Thank you for your interest in improving **Color Quantization Studio**! Whether you are fixing a bug, adding a quantization or dithering algorithm, polishing the Qt6 UI, or improving docs, this guide helps you get productive quickly.

## Prerequisites

- **Python 3.10+** (`.python-version` targets `3.11`)
- [`uv`](https://docs.astral.sh/uv/) (recommended package & virtualenv manager)
- Optional: `ffmpeg` (only if regenerating the README demo video/GIF)

## Quick Setup

```bash
git clone https://github.com/krialm/color_quantization.git
cd color_quantization
uv sync
```

Verify your environment:

```bash
# Run tests (Qt6 UI smoke test runs headlessly)
QT_QPA_PLATFORM=offscreen uv run pytest -v

# Lint & formatting checks
uv run ruff check .
uv run ruff format --check .

# Launch the desktop app
uv run color-quantization
```

## Architecture Overview

Keep the **core engine** strictly decoupled from Qt6:

- `src/color_quantization/core/` — Pure NumPy/SciPy/Pillow quantization logic. **Never import `PySide6` here.**
  - `types.py` — Enums (`Algorithm`, `ColorSpace`, `DitherMethod`), config/result dataclasses, and `CancellationToken`.
  - `color_space.py` — Vectorized `float32` conversions (`sRGB`, Linear, `OKLab`, `CIE Lab`).
  - `algorithms.py` — Palette extraction algorithms (`wu_quantize`, `kmeans_quantize`, `median_cut_quantize`, `octree_quantize`, `preset_palette_quantize`).
  - `dithering.py` — Nearest-neighbor chunked BLAS mapping, ordered Bayer matrices, and serpentine error diffusion.
  - `metrics.py` — PSNR, RMSE, windowed 7×7 luminance SSIM, and CIE Lab ΔE76.
  - `presets.py` — Curated retro/design palettes and one-click workflow presets.
  - `io_utils.py` — EXIF-aware loading, indexed PNG encoding, live size estimation, and palette exporters.
  - `engine.py` — High-level `quantize_image()` and `remap_with_palette()` orchestrators.
- `src/color_quantization/cli.py` — `argparse` CLI (`run`, `batch`, `benchmark`, `presets`).
- `src/color_quantization/ui/` — PySide6 (Qt6) desktop app (`main_window.py`, `theme.py`, `icons.py`, `workers.py`, and `widgets/`).
- `tests/` — Unit, color science, dithering, CLI, and offscreen Qt6 smoke tests.

## How to Extend

### Adding a New Quantization Algorithm

1. Add a member to `Algorithm` in `core/types.py` along with its label and tooltip description.
2. Implement the palette extractor in `core/algorithms.py` returning a contiguous `(K, 3)` `uint8` array (`1 <= K <= k`), honoring `cancel_token.check()` inside loops.
3. Wire it into the dispatch branch in `core/engine.py` (`quantize_image`).
4. Add parameterized coverage in `tests/test_algorithms.py` and verify output stays within `k` colors across `OKLab`, `CIE Lab`, and `sRGB`.

### Adding a New Dithering Method

1. Add a member to `DitherMethod` in `core/types.py` with its display label.
2. Implement the method (or add its `(dx, dy, weight)` kernel to `_KERNELS`) in `core/dithering.py`.
3. Add test cases in `tests/test_dithering.py` confirming output pixels are strictly a subset of the provided palette and `strength=0.0` matches `NONE`.

### Adding a Palette or Workflow Preset

1. Add hex strings to `PALETTE_PRESETS` or a `WorkflowPreset` entry to `WORKFLOW_PRESETS` in `core/presets.py`.
2. Verify it appears cleanly via `uv run color-quantize presets` and in the UI.

## Code Quality & Threading Rules

- **Style & Linting**: Line length is `100` chars (`[tool.ruff]` in `pyproject.toml`). Run `uv run ruff format .` and `uv run ruff check .` before committing.
- **Type Annotations**: Use `from __future__ import annotations` and modern Python 3.10+ unions (`X | None`).
- **Qt6 Thread Safety**:
  - Never mutate `QWidget` or construct `QPixmap` inside `QRunnable.run()`. Always return `PIL.Image` / NumPy data via Qt signals and convert on the main thread.
  - Always `.copy()` a `QImage` created from a NumPy buffer so garbage collection never invalidates backing memory while Qt paints it.
  - Remember that `QComboBox.currentData()` unboxes `(str, Enum)` values to plain `str` in PySide6; wrap retrieved values with `Algorithm(...)` / `DitherMethod(...)`.
- **Pillow Palette Padding**: When calling `Image.quantize(palette=...)` with fewer than 256 colors, pad unused palette slots with a copy of `palette_rgb[-1]` (never zeros), otherwise dark pixels will be mapped to black unused slots.
- **Keep Core Lean**: Do not re-introduce heavy dependencies such as `scikit-learn` or `matplotlib` into runtime dependencies.

## Testing Guidelines

- Add focused tests in `tests/` matching existing modules (`test_color_space.py`, `test_algorithms.py`, `test_dithering.py`, `test_metrics.py`, `test_io_and_cli.py`, `test_ui_smoke.py`).
- Run UI tests headlessly with `QT_QPA_PLATFORM=offscreen`.
- Reuse the single `QApplication` instance in pytest (`scope="module"` fixture).

## Pull Request Checklist

- [ ] Branch created from up-to-date `main` with focused, single-purpose changes.
- [ ] Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/) (e.g., `feat: add Sierra-2-4A dithering`, `fix: handle 16-bit grayscale PNGs`).
- [ ] `QT_QPA_PLATFORM=offscreen uv run pytest -v` passes.
- [ ] `uv run ruff check .` and `uv run ruff format --check .` pass cleanly.
- [ ] For visual UI changes, regenerate and inspect screenshots (`assets/screenshots/`) and note visual changes in the PR description.
- [ ] For performance/algorithm changes, include before/after numbers from `uv run color-quantize benchmark Color-Quantization.jpeg -k 16`.

## License

By contributing, you agree that your contributions will be licensed under the [MIT License](LICENSE).
