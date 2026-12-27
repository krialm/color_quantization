# Desktop Packaging Guide

Color Quantization Studio is a cross-platform Python + PySide6 (Qt6) desktop application. You can run it directly from source via `uv`, or optionally produce a standalone bundle for **macOS**, **Windows**, or **Linux** using the included PyInstaller spec.

## Option 1 — Run Directly (Recommended)

```bash
uv sync
uv run color-quantization
```

## Option 2 — Build a Standalone Bundle with PyInstaller

Install/invoke PyInstaller inside the same environment on the target operating system:

### macOS (`.app`)

```bash
uv run --with pyinstaller pyinstaller --noconfirm packaging/color_quantization.spec
```

Output: `dist/Color Quantization Studio.app`

### Windows (`.exe` directory bundle)

```powershell
uv run --with pyinstaller pyinstaller --noconfirm packaging/color_quantization.spec
```

Output: `dist\ColorQuantizationStudio\ColorQuantizationStudio.exe`

### Linux

```bash
uv run --with pyinstaller pyinstaller --noconfirm packaging/color_quantization.spec
```

Output: `dist/ColorQuantizationStudio/ColorQuantizationStudio`

## Notes

- Heavy unused libraries (`matplotlib`, `scikit-learn`, `tkinter`) are explicitly excluded in the spec to keep bundle size lean.
- `Color-Quantization.jpeg` is bundled automatically so the **Load Sample** action works inside standalone builds.
- PyInstaller builds must be executed on the target OS (macOS builds `.app`, Windows builds `.exe`, Linux builds ELF).
