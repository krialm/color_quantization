"""Minimal, calm studio palette strip with proportional bar, copy & double-click edit."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QGuiApplication, QMouseEvent, QPainter, QPainterPath
from PySide6.QtWidgets import (
    QColorDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ...core import PaletteColor, save_palette
from ..icons import get_icon
from ..theme import DARK_THEME, ThemeTokens


class ProportionalBar(QWidget):
    """Horizontal bar showing each palette color proportional to pixel coverage."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(8)
        self._palette: list[PaletteColor] = []
        self._border_color = DARK_THEME.border_subtle

    def set_palette(self, palette: list[PaletteColor]) -> None:
        self._palette = palette
        self.update()

    def set_border_color(self, color: str) -> None:
        self._border_color = color
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = self.rect()
        path = QPainterPath()
        path.addRoundedRect(0, 0, rect.width(), rect.height(), 4, 4)
        painter.setClipPath(path)

        if not self._palette:
            painter.fillRect(rect, QColor(self._border_color))
            painter.end()
            return

        total = sum(c.proportion for c in self._palette) or 1.0
        x = 0.0
        for i, c in enumerate(self._palette):
            seg_w = rect.width() * (c.proportion / total)
            if i == len(self._palette) - 1:
                seg_w = rect.width() - x
            seg_px = max(1, int(round(x + seg_w)) - int(x))
            painter.fillRect(int(x), 0, seg_px, rect.height(), QColor(*c.rgb))
            x += seg_w
        painter.end()


class SwatchChip(QWidget):
    """Clean swatch chip (single-click copy HEX, double-click edit color)."""

    clicked = Signal(str)  # hex_code
    editRequested = Signal(int)  # palette_index

    def __init__(
        self,
        palette_index: int,
        color: PaletteColor,
        theme: ThemeTokens,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._index = palette_index
        self._color = color
        self._theme = theme
        self._hovered = False
        self.setFixedSize(68, 44)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(
            f"{color.hex_code}  ·  RGB({color.rgb[0]}, {color.rgb[1]}, {color.rgb[2]})\n"
            f"Coverage: {color.proportion * 100:.2f}% ({color.pixel_count:,} px)\n"
            "Click to copy HEX · Double-click to edit"
        )

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self._color.hex_code)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.editRequested.emit(self._index)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        t = self._theme
        r = self.rect().adjusted(0, 0, -1, -1)

        p.setBrush(QColor(t.surface_bg))
        p.setPen(QColor(t.accent if self._hovered else t.border_subtle))
        p.drawRoundedRect(r, 6, 6)

        tile_path = QPainterPath()
        tile_path.addRoundedRect(3, 3, self.width() - 6, 22, 4, 4)
        p.fillPath(tile_path, QColor(*self._color.rgb))

        font = p.font()
        font.setFamily("JetBrains Mono")
        font.setPointSize(9)
        font.setBold(False)
        p.setFont(font)
        p.setPen(QColor(t.text_secondary if not self._hovered else t.text_primary))
        p.drawText(
            0,
            27,
            self.width(),
            14,
            Qt.AlignmentFlag.AlignCenter,
            self._color.hex_code,
        )
        p.end()


class PalettePanel(QWidget):
    """Streamlined bottom palette dock with proportional bar, swatches, and export."""

    paletteEdited = Signal(object)  # np.ndarray (K, 3) uint8
    resetRequested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("palettePanel")
        self.setFixedHeight(104)
        self._theme: ThemeTokens = DARK_THEME
        self._palette: list[PaletteColor] = []
        self._palette_rgb: np.ndarray | None = None
        self._is_edited = False

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 8, 16, 6)
        root.setSpacing(7)

        # Quiet header row
        header = QHBoxLayout()
        header.setSpacing(8)

        title = QLabel("PALETTE")
        title.setObjectName("sectionTitle")
        header.addWidget(title)

        self._count_label = QLabel("·  0 colors")
        self._count_label.setObjectName("fieldLabel")
        header.addWidget(self._count_label)

        self._toast_label = QLabel("")
        self._toast_label.setObjectName("toastLabel")
        header.addWidget(self._toast_label)

        header.addStretch()

        self._reset_btn = QPushButton("Reset")
        self._reset_btn.setObjectName("ghostButton")
        self._reset_btn.setVisible(False)
        self._reset_btn.clicked.connect(self.resetRequested.emit)
        header.addWidget(self._reset_btn)

        self._export_btn = QPushButton("Export")
        self._export_btn.setObjectName("ghostButton")
        self._export_btn.setEnabled(False)
        self._export_menu = QMenu(self._export_btn)
        for label, ext in [
            ("PNG Swatch Sheet (.png)", ".png"),
            ("CSS Variables (.css)", ".css"),
            ("JSON (.json)", ".json"),
            ("GIMP / Aseprite (.gpl)", ".gpl"),
            ("HEX List (.hex)", ".hex"),
        ]:
            act = self._export_menu.addAction(label)
            act.triggered.connect(lambda _=False, e=ext: self._export_palette(e))
        self._export_btn.setMenu(self._export_menu)
        header.addWidget(self._export_btn)

        root.addLayout(header)

        self._bar = ProportionalBar()
        root.addWidget(self._bar)

        self._scroll = QScrollArea()
        self._scroll.setObjectName("paletteScroll")
        self._scroll.setWidgetResizable(True)
        self._scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._scroll.setFixedHeight(52)

        self._strip = QWidget()
        self._strip.setObjectName("paletteContent")
        self._strip_layout = QHBoxLayout(self._strip)
        self._strip_layout.setContentsMargins(0, 0, 0, 0)
        self._strip_layout.setSpacing(6)
        self._strip_layout.addStretch()
        self._scroll.setWidget(self._strip)
        root.addWidget(self._scroll)

        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(lambda: self._toast_label.setText(""))

        self.set_theme(DARK_THEME)

    def set_theme(self, theme: ThemeTokens) -> None:
        self._theme = theme
        self._reset_btn.setIcon(get_icon("rotate-ccw", theme.text_secondary, 12))
        self._export_btn.setIcon(get_icon("download", theme.text_secondary, 12))
        self._bar.set_border_color(theme.border_subtle)
        self._rebuild_chips()

    def set_palette(
        self,
        palette: list[PaletteColor],
        palette_rgb: np.ndarray,
        is_edited: bool = False,
    ) -> None:
        self._palette = list(palette)
        self._palette_rgb = palette_rgb.copy()
        self._is_edited = is_edited
        self._reset_btn.setVisible(is_edited)
        self._export_btn.setEnabled(bool(palette))
        suffix = " (edited)" if is_edited else ""
        self._count_label.setText(f"·  {len(palette)} colors{suffix}")
        self._rebuild_chips()

    def clear(self) -> None:
        self._palette = []
        self._palette_rgb = None
        self._is_edited = False
        self._reset_btn.setVisible(False)
        self._export_btn.setEnabled(False)
        self._count_label.setText("·  0 colors")
        self._bar.set_palette([])
        self._rebuild_chips()

    def _rebuild_chips(self) -> None:
        while self._strip_layout.count() > 0:
            item = self._strip_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        indexed = sorted(
            enumerate(self._palette),
            key=lambda item: item[1].proportion,
            reverse=True,
        )
        entries = [c for _, c in indexed]
        self._bar.set_palette(entries)
        for orig_idx, c in indexed:
            chip = SwatchChip(orig_idx, c, self._theme)
            chip.clicked.connect(self._copy_hex)
            chip.editRequested.connect(self._edit_swatch)
            self._strip_layout.addWidget(chip)
        self._strip_layout.addStretch()

    def _copy_hex(self, hex_code: str) -> None:
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(hex_code)
        self._toast_label.setText(f"Copied {hex_code}")
        self._toast_timer.start(1600)

    def _edit_swatch(self, palette_index: int) -> None:
        if self._palette_rgb is None or not (0 <= palette_index < self._palette_rgb.shape[0]):
            return
        cur = self._palette_rgb[palette_index]
        chosen = QColorDialog.getColor(
            QColor(int(cur[0]), int(cur[1]), int(cur[2])),
            self,
            f"Edit Swatch #{palette_index + 1}",
        )
        if chosen.isValid():
            updated = self._palette_rgb.copy()
            updated[palette_index] = (chosen.red(), chosen.green(), chosen.blue())
            self.paletteEdited.emit(updated)

    def _export_palette(self, ext: str) -> None:
        if not self._palette:
            return
        default_name = f"palette{ext}"
        path_str, _ = QFileDialog.getSaveFileName(
            self,
            "Export Palette",
            default_name,
            f"Palette (*{ext});;All Files (*.*)",
        )
        if path_str:
            out = Path(path_str)
            if out.suffix.lower() != ext:
                out = out.with_suffix(ext)
            save_palette(self._palette, out)
            self._toast_label.setText(f"Saved {out.name}")
            self._toast_timer.start(2200)
