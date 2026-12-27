"""Offscreen Qt6 smoke tests for Color Quantization Studio desktop UI."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from color_quantization.core import WORKFLOW_PRESETS
from color_quantization.ui.main_window import MainWindow
from color_quantization.ui.theme import ThemeMode
from color_quantization.ui.widgets.canvas import ViewMode
from color_quantization.ui.widgets.export_dialog import ExportDialog


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _wait_for_result(win: MainWindow, app: QApplication, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while win._last_result is None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()


def test_main_window_workflow_smoke(qapp: QApplication, sample_image_path: Path) -> None:
    win = MainWindow()
    win.show()
    qapp.processEvents()

    # Load built-in sample image and wait for background worker.
    win.load_image_path(sample_image_path)
    _wait_for_result(win, qapp)
    assert win._last_result is not None
    assert win._export_btn.isEnabled()

    # Switch through all 4 view modes.
    for mode in ViewMode:
        win.set_view_mode(mode)
        qapp.processEvents()
        assert win.canvas.view_mode() == mode

    # Apply a workflow preset.
    win._last_result = None
    win.apply_workflow_preset(WORKFLOW_PRESETS[1])
    _wait_for_result(win, qapp)
    assert win._last_result is not None
    assert win._last_result.metrics.unique_colors_quantized <= WORKFLOW_PRESETS[1].n_colors

    # Simulate editing a swatch color.
    edited = win._last_result.palette_rgb.copy()
    edited[0] = (255, 0, 128)
    win._last_result = None
    win._on_palette_edited(edited)
    _wait_for_result(win, qapp)
    assert win._last_result is not None
    assert np.array_equal(win._last_result.palette_rgb[0], np.array([255, 0, 128], dtype=np.uint8))

    # Toggle theme Dark <-> Light.
    start_mode = win.theme_mode()
    win.toggle_theme()
    assert win.theme_mode() != start_mode
    win.toggle_theme()
    assert win.theme_mode() == start_mode
    assert win.theme_mode() in (ThemeMode.DARK, ThemeMode.LIGHT)

    # Export dialog size estimation.
    dlg = ExportDialog(win._last_result, suggested_stem="sample", parent=win)
    assert dlg.estimate_size_bytes() > 0
    dlg.close()

    win.close()
