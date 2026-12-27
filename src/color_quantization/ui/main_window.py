"""Main window for Color Quantization Studio (PySide6 / Qt6) — simplified, calm layout."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import QEvent, QSettings, Qt, QThreadPool, QTimer
from PySide6.QtGui import QGuiApplication, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..core import (
    PALETTE_PRESETS,
    SUPPORTED_INPUT_EXTENSIONS,
    WORKFLOW_PRESETS,
    Algorithm,
    CancellationToken,
    ColorSpace,
    DitherMethod,
    QuantizeConfig,
    QuantizeResult,
    WorkflowPreset,
    find_sample_image,
    load_image,
)
from .icons import get_app_icon, get_icon, icon_size
from .theme import ThemeMode, ThemeTokens, build_stylesheet, get_theme
from .widgets.batch_dialog import BatchDialog
from .widgets.canvas import ImageCanvas, ViewMode
from .widgets.export_dialog import ExportDialog
from .widgets.metrics_bar import MetricsBar
from .widgets.palette_panel import PalettePanel
from .workers import QuantizeWorker

_QUICK_COUNTS = (4, 8, 16, 32, 64)
_PREVIEW_MAX_SIDE = 1280

_PRESET_SHORT_LABELS: dict[str, str] = {
    "perceptual_photo": "Photo",
    "pixel_art": "Pixel Art",
    "retro_print": "Retro",
    "minimal_poster": "Poster",
}


def _qimage_to_pil(qimg) -> Image.Image:
    """Convert a QImage from the clipboard into an RGB/RGBA PIL Image."""
    from PySide6.QtGui import QImage

    converted = qimg.convertToFormat(QImage.Format.Format_RGBA8888)
    w, h = converted.width(), converted.height()
    ptr = converted.bits()
    buf = bytes(ptr[: w * h * 4])
    arr = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 4)).copy()
    if np.any(arr[:, :, 3] < 255):
        return Image.fromarray(arr, mode="RGBA")
    return Image.fromarray(arr[:, :, :3], mode="RGB")


class MainWindow(QMainWindow):
    """Calibrated native desktop studio for perceptual color quantization."""

    def __init__(self, initial_image: str | Path | None = None) -> None:
        super().__init__()
        self._settings = QSettings("ColorQuantizationStudio", "Studio")
        saved_theme = str(self._settings.value("theme", ThemeMode.DARK.value))
        self._theme: ThemeTokens = get_theme(saved_theme)

        self._pool = QThreadPool.globalInstance()
        self._request_id = 0
        self._active_cancel: CancellationToken | None = None

        self._source_path: Path | None = None
        self._source_image: Image.Image | None = None
        self._custom_palette: np.ndarray | None = None
        self._last_result: QuantizeResult | None = None
        self._suppress_auto = False

        self.setWindowTitle("Color Quantization")
        self.setWindowIcon(get_app_icon())
        self.resize(1320, 820)
        self.setMinimumSize(980, 640)

        self._debounce_timer = QTimer(self)
        self._debounce_timer.setSingleShot(True)
        self._debounce_timer.setInterval(120)
        self._debounce_timer.timeout.connect(self._dispatch_quantize)

        self._build_ui()
        self._setup_shortcuts()
        self._apply_theme(self._theme.mode)
        self._restore_geometry()

        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)

        if initial_image:
            self.load_image_path(initial_image)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Canvas constructed first so toolbar buttons can connect cleanly.
        self.canvas = ImageCanvas()
        self.canvas.fileDropped.connect(self.load_image_path)
        self.canvas.openRequested.connect(self.open_file_dialog)
        self.canvas.sampleRequested.connect(self.load_sample_image)
        self.canvas.zoomChanged.connect(self._on_zoom_changed)
        self.canvas.pixelHovered.connect(self._on_pixel_hovered)

        outer.addWidget(self._build_toolbar())

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        left_col = QVBoxLayout()
        left_col.setContentsMargins(0, 0, 0, 0)
        left_col.setSpacing(0)
        left_col.addWidget(self.canvas, 1)

        # Subtle 2px progress bar above the palette dock (visible only while processing).
        self._progress_bar = QProgressBar()
        self._progress_bar.setObjectName("thinProgress")
        self._progress_bar.setRange(0, 0)
        self._progress_bar.setTextVisible(False)
        self._progress_bar.setVisible(False)
        left_col.addWidget(self._progress_bar)

        self.palette_panel = PalettePanel()
        self.palette_panel.paletteEdited.connect(self._on_palette_edited)
        self.palette_panel.resetRequested.connect(self._on_reset_palette_edits)
        left_col.addWidget(self.palette_panel)

        self.metrics_bar = MetricsBar()
        left_col.addWidget(self.metrics_bar)

        body.addLayout(left_col, 1)
        body.addWidget(self._build_inspector())
        outer.addLayout(body, 1)

    def _toolbar_divider(self) -> QFrame:
        div = QFrame()
        div.setObjectName("toolbarDivider")
        div.setFixedWidth(1)
        return div

    def _inspector_divider(self) -> QFrame:
        div = QFrame()
        div.setObjectName("inspectorDivider")
        div.setFixedHeight(1)
        return div

    def _build_toolbar(self) -> QWidget:
        bar = QWidget()
        bar.setObjectName("topToolbar")
        bar.setFixedHeight(48)

        layout = QHBoxLayout(bar)
        layout.setContentsMargins(14, 0, 14, 0)
        layout.setSpacing(10)

        # Left: brand + Open
        self._brand_icon = QLabel()
        self._brand_icon.setPixmap(get_app_icon().pixmap(22, 22))
        layout.addWidget(self._brand_icon)

        title = QLabel("Color Quantization")
        title.setObjectName("appTitle")
        layout.addWidget(title)

        layout.addSpacing(4)
        layout.addWidget(self._toolbar_divider())

        self._open_btn = QPushButton("Open")
        self._open_btn.setObjectName("ghostButton")
        self._open_btn.setToolTip("Open image (Ctrl/Cmd+O) · Paste with Ctrl/Cmd+V")
        self._open_btn.clicked.connect(self.open_file_dialog)
        layout.addWidget(self._open_btn)

        layout.addStretch(1)

        # Center: clean 3-mode comparison toggle
        seg_wrap = QWidget()
        seg_wrap.setObjectName("segmentedGroup")
        seg_layout = QHBoxLayout(seg_wrap)
        seg_layout.setContentsMargins(2, 2, 2, 2)
        seg_layout.setSpacing(2)

        self._view_group = QButtonGroup(self)
        self._view_group.setExclusive(True)
        self._view_buttons: dict[ViewMode, QPushButton] = {}

        for mode, label, tip in [
            (ViewMode.SPLIT, "Split", "Split curtain comparison (1)"),
            (ViewMode.SIDE_BY_SIDE, "Side", "Side-by-side comparison (2)"),
            (ViewMode.QUANTIZED, "Result", "Quantized output only (3) · Hold Space for original"),
        ]:
            btn = QPushButton(label)
            btn.setObjectName("segmentButton")
            btn.setCheckable(True)
            btn.setToolTip(tip)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, m=mode: self.set_view_mode(m))
            self._view_group.addButton(btn)
            self._view_buttons[mode] = btn
            seg_layout.addWidget(btn)
        self._view_buttons[ViewMode.SPLIT].setChecked(True)
        layout.addWidget(seg_wrap)

        layout.addStretch(1)

        # Right: clickable zoom pill, theme toggle, Export
        self._zoom_label_btn = QPushButton("100%")
        self._zoom_label_btn.setObjectName("ghostButton")
        self._zoom_label_btn.setFixedWidth(54)
        self._zoom_label_btn.setToolTip("Click to fit viewport · Scroll to zoom · 0 for 100%")
        self._zoom_label_btn.clicked.connect(self.canvas.fit_to_view)
        layout.addWidget(self._zoom_label_btn)

        self._theme_btn = QPushButton()
        self._theme_btn.setObjectName("iconButton")
        self._theme_btn.setToolTip("Toggle Dark / Light theme (Ctrl/Cmd+T)")
        self._theme_btn.clicked.connect(self.toggle_theme)
        layout.addWidget(self._theme_btn)

        self._export_btn = QPushButton("Export")
        self._export_btn.setObjectName("primaryButton")
        self._export_btn.setEnabled(False)
        self._export_btn.setToolTip("Export quantized image (Ctrl/Cmd+S)")
        self._export_btn.clicked.connect(self.open_export_dialog)
        layout.addWidget(self._export_btn)

        return bar

    def _build_inspector(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("inspectorPanel")
        panel.setFixedWidth(284)

        outer = QVBoxLayout(panel)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        scroll = QScrollArea()
        scroll.setObjectName("inspectorScroll")
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        content = QWidget()
        content.setObjectName("inspectorContent")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        # 1. Presets (clean 1-line pills)
        presets_lbl = QLabel("PRESETS")
        presets_lbl.setObjectName("sectionTitle")
        layout.addWidget(presets_lbl)

        grid = QGridLayout()
        grid.setSpacing(6)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        self._preset_group = QButtonGroup(self)
        self._preset_group.setExclusive(False)
        self._preset_buttons: dict[str, QPushButton] = {}
        for i, wp in enumerate(WORKFLOW_PRESETS):
            short = _PRESET_SHORT_LABELS.get(wp.id, wp.name)
            btn = QPushButton(short)
            btn.setObjectName("presetCard")
            btn.setCheckable(True)
            btn.setMinimumWidth(0)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(
                f"{wp.name}: {wp.n_colors} colors · {wp.algorithm.label} · "
                f"{wp.color_space.label} · {wp.dither.label}"
            )
            btn.clicked.connect(lambda _=False, p=wp: self.apply_workflow_preset(p))
            self._preset_group.addButton(btn)
            self._preset_buttons[wp.id] = btn
            grid.addWidget(btn, i // 2, i % 2)
        layout.addLayout(grid)

        layout.addWidget(self._inspector_divider())

        # 2. Colors
        self._colors_section = QWidget()
        cv = QVBoxLayout(self._colors_section)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.setSpacing(8)

        top_row = QHBoxLayout()
        k_lbl = QLabel("COLORS")
        k_lbl.setObjectName("sectionTitle")
        top_row.addWidget(k_lbl)
        top_row.addStretch()
        self._colors_spin = QSpinBox()
        self._colors_spin.setRange(2, 256)
        self._colors_spin.setValue(16)
        self._colors_spin.setFixedWidth(68)
        self._colors_spin.valueChanged.connect(self._on_colors_spin_changed)
        top_row.addWidget(self._colors_spin)
        cv.addLayout(top_row)

        self._colors_slider = QSlider(Qt.Orientation.Horizontal)
        self._colors_slider.setRange(2, 256)
        self._colors_slider.setValue(16)
        self._colors_slider.valueChanged.connect(self._on_colors_slider_changed)
        cv.addWidget(self._colors_slider)

        chip_row = QHBoxLayout()
        chip_row.setSpacing(5)
        self._count_chips: dict[int, QPushButton] = {}
        for count in _QUICK_COUNTS:
            chip = QPushButton(str(count))
            chip.setObjectName("chipButton")
            chip.setCheckable(True)
            chip.setMinimumWidth(0)
            chip.setCursor(Qt.CursorShape.PointingHandCursor)
            chip.clicked.connect(lambda _=False, c=count: self._set_color_count(c))
            self._count_chips[count] = chip
            chip_row.addWidget(chip, 1)
        self._count_chips[16].setChecked(True)
        cv.addLayout(chip_row)
        layout.addWidget(self._colors_section)

        layout.addWidget(self._inspector_divider())

        # 3. Algorithm & Color Space
        algo_lbl = QLabel("ALGORITHM")
        algo_lbl.setObjectName("sectionTitle")
        layout.addWidget(algo_lbl)

        self._algo_combo = QComboBox()
        for algo in Algorithm:
            self._algo_combo.addItem(algo.label, algo)
            idx = self._algo_combo.count() - 1
            self._algo_combo.setItemData(idx, algo.description, Qt.ItemDataRole.ToolTipRole)
        self._algo_combo.currentIndexChanged.connect(self._on_algorithm_changed)
        layout.addWidget(self._algo_combo)

        self._palette_preset_lbl = QLabel("Preset Palette")
        self._palette_preset_lbl.setObjectName("fieldLabel")
        self._palette_preset_combo = QComboBox()
        for name, hexes in PALETTE_PRESETS.items():
            self._palette_preset_combo.addItem(f"{name} ({len(hexes)})", name)
        self._palette_preset_combo.currentIndexChanged.connect(self._schedule_quantize)
        self._palette_preset_lbl.setVisible(False)
        self._palette_preset_combo.setVisible(False)
        layout.addWidget(self._palette_preset_lbl)
        layout.addWidget(self._palette_preset_combo)

        space_seg = QWidget()
        space_seg.setObjectName("segmentedGroup")
        space_row = QHBoxLayout(space_seg)
        space_row.setContentsMargins(2, 2, 2, 2)
        space_row.setSpacing(2)
        self._space_group = QButtonGroup(self)
        self._space_group.setExclusive(True)
        self._space_buttons: dict[ColorSpace, QPushButton] = {}
        for sp, short_label in [
            (ColorSpace.OKLAB, "OKLab"),
            (ColorSpace.CIELAB, "Lab"),
            (ColorSpace.SRGB, "sRGB"),
        ]:
            sb = QPushButton(short_label)
            sb.setObjectName("segmentButton")
            sb.setCheckable(True)
            sb.setToolTip(f"Working color space: {sp.label}")
            sb.setCursor(Qt.CursorShape.PointingHandCursor)
            sb.clicked.connect(lambda _=False, _s=sp: self._schedule_quantize())
            self._space_group.addButton(sb)
            self._space_buttons[sp] = sb
            space_row.addWidget(sb, 1)
        self._space_buttons[ColorSpace.OKLAB].setChecked(True)
        layout.addWidget(space_seg)

        layout.addWidget(self._inspector_divider())

        # 4. Dithering (strength auto-hides when None is selected)
        dither_lbl = QLabel("DITHERING")
        dither_lbl.setObjectName("sectionTitle")
        layout.addWidget(dither_lbl)

        self._dither_combo = QComboBox()
        for d in DitherMethod:
            self._dither_combo.addItem(d.label, d)
        self._dither_combo.currentIndexChanged.connect(self._on_dither_changed)
        layout.addWidget(self._dither_combo)

        self._dither_strength_box = QWidget()
        ds_layout = QVBoxLayout(self._dither_strength_box)
        ds_layout.setContentsMargins(0, 2, 0, 0)
        ds_layout.setSpacing(5)
        str_row = QHBoxLayout()
        str_lbl = QLabel("Strength")
        str_lbl.setObjectName("fieldLabel")
        str_row.addWidget(str_lbl)
        str_row.addStretch()
        self._dither_strength_val = QLabel("100%")
        self._dither_strength_val.setObjectName("valueReadout")
        str_row.addWidget(self._dither_strength_val)
        ds_layout.addLayout(str_row)

        self._dither_slider = QSlider(Qt.Orientation.Horizontal)
        self._dither_slider.setRange(0, 100)
        self._dither_slider.setValue(100)
        self._dither_slider.valueChanged.connect(self._on_dither_strength_changed)
        ds_layout.addWidget(self._dither_slider)
        layout.addWidget(self._dither_strength_box)
        self._update_dither_controls_visibility()

        layout.addWidget(self._inspector_divider())

        # 5. Collapsible Advanced section (collapsed by default for calm UI)
        self._advanced_btn = QPushButton("▸  Advanced")
        self._advanced_btn.setObjectName("disclosureButton")
        self._advanced_btn.setCheckable(True)
        self._advanced_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._advanced_btn.toggled.connect(self._toggle_advanced)
        layout.addWidget(self._advanced_btn)

        self._advanced_box = QWidget()
        self._advanced_box.setVisible(False)
        av = QVBoxLayout(self._advanced_box)
        av.setContentsMargins(0, 4, 0, 0)
        av.setSpacing(10)

        self._preserve_alpha_cb = QCheckBox("Preserve Alpha")
        self._preserve_alpha_cb.setChecked(True)
        self._preserve_alpha_cb.toggled.connect(self._schedule_quantize)
        av.addWidget(self._preserve_alpha_cb)

        seed_row = QHBoxLayout()
        seed_lbl = QLabel("Seed")
        seed_lbl.setObjectName("fieldLabel")
        seed_row.addWidget(seed_lbl)
        seed_row.addStretch()
        self._seed_spin = QSpinBox()
        self._seed_spin.setRange(0, 999999)
        self._seed_spin.setValue(42)
        self._seed_spin.setFixedWidth(84)
        self._seed_spin.valueChanged.connect(self._schedule_quantize)
        seed_row.addWidget(self._seed_spin)
        av.addLayout(seed_row)

        util_row = QHBoxLayout()
        util_row.setSpacing(6)
        self._sample_btn = QPushButton("Load Sample")
        self._sample_btn.clicked.connect(self.load_sample_image)
        self._batch_btn = QPushButton("Batch…")
        self._batch_btn.clicked.connect(self.open_batch_dialog)
        util_row.addWidget(self._sample_btn, 1)
        util_row.addWidget(self._batch_btn, 1)
        av.addLayout(util_row)

        layout.addWidget(self._advanced_box)
        layout.addStretch(1)

        scroll.setWidget(content)
        outer.addWidget(scroll, 1)
        return panel

    def _toggle_advanced(self, expanded: bool) -> None:
        self._advanced_btn.setText("▾  Advanced" if expanded else "▸  Advanced")
        self._advanced_box.setVisible(expanded)

    # ------------------------------------------------------------------
    # Shortcuts & Spacebar Peek
    # ------------------------------------------------------------------

    def _setup_shortcuts(self) -> None:
        bindings = [
            (QKeySequence.StandardKey.Open, self.open_file_dialog),
            (QKeySequence.StandardKey.Save, self.open_export_dialog),
            (QKeySequence.StandardKey.Paste, self.paste_from_clipboard),
            (QKeySequence("Ctrl+T"), self.toggle_theme),
            (QKeySequence("1"), lambda: self.set_view_mode(ViewMode.SPLIT)),
            (QKeySequence("2"), lambda: self.set_view_mode(ViewMode.SIDE_BY_SIDE)),
            (QKeySequence("3"), lambda: self.set_view_mode(ViewMode.QUANTIZED)),
            (QKeySequence("4"), lambda: self.set_view_mode(ViewMode.ORIGINAL)),
            (QKeySequence("+"), self.canvas.zoom_in),
            (QKeySequence("="), self.canvas.zoom_in),
            (QKeySequence("-"), self.canvas.zoom_out),
            (QKeySequence("0"), self.canvas.reset_zoom),
        ]
        self._shortcuts: list[QShortcut] = []
        for seq, slot in bindings:
            sc = QShortcut(seq, self)
            sc.activated.connect(slot)
            self._shortcuts.append(sc)

    def eventFilter(self, obj, event) -> bool:
        if (
            self._source_image is not None
            and event.type() in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease)
            and event.key() == Qt.Key.Key_Space
            and not event.isAutoRepeat()
        ):
            focus = QApplication.focusWidget()
            if not isinstance(focus, (QSpinBox, QComboBox)):
                self.canvas.set_peek_original(event.type() == QEvent.Type.KeyPress)
                return True
        return super().eventFilter(obj, event)

    # ------------------------------------------------------------------
    # Theme
    # ------------------------------------------------------------------

    def theme_mode(self) -> ThemeMode:
        return self._theme.mode

    def toggle_theme(self) -> None:
        new_mode = ThemeMode.LIGHT if self._theme.mode == ThemeMode.DARK else ThemeMode.DARK
        self._apply_theme(new_mode)

    def _apply_theme(self, mode: ThemeMode) -> None:
        self._theme = get_theme(mode)
        self._settings.setValue("theme", mode.value)
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(build_stylesheet(self._theme))
        else:
            self.setStyleSheet(build_stylesheet(self._theme))

        t = self._theme
        self._open_btn.setIcon(get_icon("folder-open", t.text_secondary, 14))
        self._batch_btn.setIcon(get_icon("layers", t.text_secondary, 13))
        self._sample_btn.setIcon(get_icon("sparkles", t.text_secondary, 13))
        self._export_btn.setIcon(get_icon("download", "#FFFFFF", 13))

        toggle_icon = "sun" if mode == ThemeMode.DARK else "moon"
        self._theme_btn.setIcon(get_icon(toggle_icon, t.text_secondary, 15))
        self._theme_btn.setIconSize(icon_size(15))

        self.canvas.set_theme(t)
        self.palette_panel.set_theme(t)

    # ------------------------------------------------------------------
    # State & Config
    # ------------------------------------------------------------------

    def current_config(self) -> QuantizeConfig:
        algo = Algorithm(self._algo_combo.currentData())
        space = ColorSpace.OKLAB
        for sp, btn in self._space_buttons.items():
            if btn.isChecked():
                space = sp
                break
        dither = DitherMethod(self._dither_combo.currentData())
        preset_name = (
            str(self._palette_preset_combo.currentData()) if algo == Algorithm.PRESET else None
        )
        return QuantizeConfig(
            n_colors=int(self._colors_spin.value()),
            algorithm=algo,
            color_space=space,
            dither=dither,
            dither_strength=float(self._dither_slider.value()) / 100.0,
            preserve_alpha=self._preserve_alpha_cb.isChecked(),
            seed=int(self._seed_spin.value()),
            preset_name=preset_name,
            custom_palette=self._custom_palette,
        )

    def _clear_preset_highlight(self) -> None:
        for btn in self._preset_buttons.values():
            btn.setChecked(False)

    def _sync_count_chips(self, value: int) -> None:
        for c, chip in self._count_chips.items():
            chip.setChecked(c == value)

    def _set_color_count(self, count: int) -> None:
        self._colors_spin.setValue(count)

    def _on_colors_slider_changed(self, value: int) -> None:
        self._colors_spin.blockSignals(True)
        self._colors_spin.setValue(value)
        self._colors_spin.blockSignals(False)
        self._sync_count_chips(value)
        self._clear_preset_highlight()
        self._custom_palette = None
        self._schedule_quantize()

    def _on_colors_spin_changed(self, value: int) -> None:
        self._colors_slider.blockSignals(True)
        self._colors_slider.setValue(value)
        self._colors_slider.blockSignals(False)
        self._sync_count_chips(value)
        self._clear_preset_highlight()
        self._custom_palette = None
        self._schedule_quantize()

    def _on_algorithm_changed(self) -> None:
        algo = Algorithm(self._algo_combo.currentData())
        is_preset = algo == Algorithm.PRESET
        self._palette_preset_lbl.setVisible(is_preset)
        self._palette_preset_combo.setVisible(is_preset)
        self._colors_section.setEnabled(not is_preset)
        self._clear_preset_highlight()
        self._custom_palette = None
        self._schedule_quantize()

    def _on_dither_changed(self) -> None:
        self._update_dither_controls_visibility()
        self._clear_preset_highlight()
        self._schedule_quantize()

    def _on_dither_strength_changed(self, value: int) -> None:
        self._dither_strength_val.setText(f"{value}%")
        self._clear_preset_highlight()
        self._schedule_quantize()

    def _update_dither_controls_visibility(self) -> None:
        dither = DitherMethod(self._dither_combo.currentData())
        self._dither_strength_box.setVisible(dither.uses_strength)

    def apply_workflow_preset(self, preset: WorkflowPreset) -> None:
        self._suppress_auto = True
        self._custom_palette = None
        try:
            self._colors_spin.setValue(preset.n_colors)
            self._colors_slider.setValue(preset.n_colors)
            self._sync_count_chips(preset.n_colors)

            algo_idx = self._algo_combo.findData(preset.algorithm)
            if algo_idx >= 0:
                self._algo_combo.setCurrentIndex(algo_idx)
            self._space_buttons[preset.color_space].setChecked(True)

            dither_idx = self._dither_combo.findData(preset.dither)
            if dither_idx >= 0:
                self._dither_combo.setCurrentIndex(dither_idx)
            self._dither_slider.setValue(round(preset.dither_strength * 100))
            self._update_dither_controls_visibility()

            for pid, btn in self._preset_buttons.items():
                btn.setChecked(pid == preset.id)
        finally:
            self._suppress_auto = False
        self._run_now()

    def set_view_mode(self, mode: ViewMode) -> None:
        if mode in self._view_buttons:
            self._view_buttons[mode].setChecked(True)
        else:
            self._view_group.setExclusive(False)
            for btn in self._view_buttons.values():
                btn.setChecked(False)
            self._view_group.setExclusive(True)
        self.canvas.set_view_mode(mode)

    # ------------------------------------------------------------------
    # Image Loading & Clipboard
    # ------------------------------------------------------------------

    def open_file_dialog(self) -> None:
        exts = " ".join(f"*{e}" for e in SUPPORTED_INPUT_EXTENSIONS)
        path_str, _ = QFileDialog.getOpenFileName(
            self,
            "Open Image",
            "",
            f"Images ({exts});;All Files (*.*)",
        )
        if path_str:
            self.load_image_path(path_str)

    def load_image_path(self, path: str | Path) -> None:
        try:
            img = load_image(path)
        except Exception as exc:
            QMessageBox.critical(self, "Could Not Open Image", str(exc))
            return
        self._source_path = Path(path)
        self._set_source_image(img, title_hint=self._source_path.name)

    def load_sample_image(self) -> None:
        sample = find_sample_image()
        if sample is None:
            QMessageBox.information(
                self,
                "Sample Not Found",
                "Could not locate Color-Quantization.jpeg in the repository root.",
            )
            return
        self.load_image_path(sample)

    def paste_from_clipboard(self) -> None:
        clipboard = QGuiApplication.clipboard()
        if clipboard is None:
            return
        qimg = clipboard.image()
        if qimg.isNull():
            return
        self._source_path = None
        self._set_source_image(_qimage_to_pil(qimg), title_hint="Clipboard Image")

    def _set_source_image(self, image: Image.Image, title_hint: str) -> None:
        self._source_image = image
        self._custom_palette = None
        self._last_result = None
        self._export_btn.setEnabled(False)
        self.setWindowTitle(f"Color Quantization — {title_hint}")
        self.canvas.set_images(image, None, fit=True)
        self.palette_panel.clear()
        self.metrics_bar.clear()
        self._run_now()

    # ------------------------------------------------------------------
    # Background Quantization Pipeline
    # ------------------------------------------------------------------

    def _schedule_quantize(self) -> None:
        if self._suppress_auto or self._source_image is None:
            return
        self._debounce_timer.start()

    def _run_now(self) -> None:
        self._debounce_timer.stop()
        if self._source_image is None:
            return
        self._dispatch_quantize()

    def _dispatch_quantize(self, force_full: bool = False) -> None:
        if self._source_image is None:
            return
        if self._active_cancel is not None:
            self._active_cancel.cancel()

        self._request_id += 1
        req_id = self._request_id
        token = CancellationToken()
        self._active_cancel = token
        cfg = self.current_config()

        src = self._source_image
        is_preview = False
        if (
            not force_full
            and max(src.width, src.height) > _PREVIEW_MAX_SIDE
            and cfg.custom_palette is None
        ):
            scale = _PREVIEW_MAX_SIDE / float(max(src.width, src.height))
            new_size = (max(1, round(src.width * scale)), max(1, round(src.height * scale)))
            src = src.resize(new_size, Image.Resampling.BILINEAR)
            is_preview = True

        self._progress_bar.setVisible(True)
        self._export_btn.setEnabled(self._last_result is not None)

        worker = QuantizeWorker(req_id, src, cfg, token, is_preview=is_preview)
        worker.signals.finished.connect(self._on_quantize_finished)
        worker.signals.error.connect(self._on_quantize_error)
        self._pool.start(worker)

    def _on_quantize_finished(
        self, request_id: int, result: QuantizeResult, is_preview: bool
    ) -> None:
        if request_id != self._request_id:
            return

        if not is_preview:
            self._last_result = result
            self._active_cancel = None
            self._progress_bar.setVisible(False)
            self._export_btn.setEnabled(True)
            self.canvas.set_quantized(result.image, has_alpha=result.has_alpha)
            self.palette_panel.set_palette(
                result.palette,
                result.palette_rgb,
                is_edited=self._custom_palette is not None,
            )
            self.metrics_bar.set_metrics(result.metrics, result.image.width, result.image.height)
        else:
            assert self._source_image is not None
            upscaled = result.image.resize(self._source_image.size, Image.Resampling.NEAREST)
            self.canvas.set_quantized(upscaled, has_alpha=result.has_alpha)
            self.palette_panel.set_palette(result.palette, result.palette_rgb, is_edited=False)
            self._dispatch_quantize(force_full=True)

    def _on_quantize_error(self, request_id: int, message: str) -> None:
        if request_id != self._request_id:
            return
        self._active_cancel = None
        self._progress_bar.setVisible(False)
        QMessageBox.warning(self, "Quantization Error", message)

    def _on_palette_edited(self, new_palette_rgb: np.ndarray) -> None:
        self._custom_palette = np.ascontiguousarray(new_palette_rgb, dtype=np.uint8)
        self._run_now()

    def _on_reset_palette_edits(self) -> None:
        self._custom_palette = None
        self._run_now()

    def _on_zoom_changed(self, zoom: float) -> None:
        self._zoom_label_btn.setText(f"{round(zoom * 100)}%")

    def _on_pixel_hovered(self, x: int, y: int, orig_rgb, quant_rgb) -> None:
        self.metrics_bar.set_hovered_pixel(x, y, orig_rgb, quant_rgb)

    # ------------------------------------------------------------------
    # Dialogs & Persistence
    # ------------------------------------------------------------------

    def open_export_dialog(self) -> None:
        if self._last_result is None:
            return
        stem = self._source_path.stem if self._source_path else "image"
        dlg = ExportDialog(self._last_result, suggested_stem=stem, parent=self)
        dlg.exec()

    def open_batch_dialog(self) -> None:
        dlg = BatchDialog(self.current_config(), parent=self)
        dlg.exec()

    def _restore_geometry(self) -> None:
        geom = self._settings.value("geometry")
        if geom is not None:
            self.restoreGeometry(geom)

    def closeEvent(self, event) -> None:
        if self._active_cancel is not None:
            self._active_cancel.cancel()
        self._settings.setValue("geometry", self.saveGeometry())
        super().closeEvent(event)
