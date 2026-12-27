# -*- mode: python ; coding: utf-8 -*-
"""Cross-platform PyInstaller spec for Color Quantization Studio.

Build locally (optional) with:
    uv run --with pyinstaller pyinstaller packaging/color_quantization.spec
"""

from __future__ import annotations

import sys
from pathlib import Path

block_cipher = None
REPO_ROOT = Path(SPECPATH).resolve().parent

datas = []
sample_img = REPO_ROOT / "Color-Quantization.jpeg"
if sample_img.is_file():
    datas.append((str(sample_img), "."))

hiddenimports = [
    "PySide6.QtSvg",
    "scipy.ndimage",
]

a = Analysis(
    [str(REPO_ROOT / "main.py")],
    pathex=[str(REPO_ROOT / "src")],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["matplotlib", "sklearn", "tkinter", "pytest", "ruff"],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ColorQuantizationStudio",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="ColorQuantizationStudio",
)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="Color Quantization Studio.app",
        icon=None,
        bundle_identifier="com.colorquantization.studio",
        info_plist={
            "CFBundleShortVersionString": "2.0.0",
            "CFBundleVersion": "2.0.0",
            "NSHighResolutionCapable": True,
        },
    )
