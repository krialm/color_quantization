"""Interactive multi-mode comparison canvas with split curtain, zoom, pan, and drop zone."""

from __future__ import annotations

from enum import Enum
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QFont,
    QImage,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QWheelEvent,
)
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from ...core import SUPPORTED_INPUT_EXTENSIONS
from ..icons import get_icon
from ..theme import DARK_THEME, ThemeTokens


class ViewMode(str, Enum):
    SPLIT = "split"
    SIDE_BY_SIDE = "side_by_side"
    QUANTIZED = "quantized"
    ORIGINAL = "original"


def pil_to_qimage(image: Image.Image) -> QImage:
    """Safely convert a PIL Image to an owned RGBA QImage (avoids GC dangling buffers)."""
    rgba = np.ascontiguousarray(np.asarray(image.convert("RGBA"), dtype=np.uint8))
    h, w, _ = rgba.shape
    qimg = QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888)
    return qimg.copy()


def _make_checker_pixmap(color_a: str, color_b: str, cell: int = 10) -> QPixmap:
    pm = QPixmap(cell * 2, cell * 2)
    p = QPainter(pm)
    ca, cb = QColor(color_a), QColor(color_b)
    p.fillRect(0, 0, cell * 2, cell * 2, ca)
    p.fillRect(0, 0, cell, cell, cb)
    p.fillRect(cell, cell, cell, cell, cb)
    p.end()
    return pm


class ImageCanvas(QWidget):
    """High-craft image comparison viewport supporting 4 view modes & pixel inspection."""

    fileDropped = Signal(str)
    openRequested = Signal()
    sampleRequested = Signal()
    zoomChanged = Signal(float)
    pixelHovered = Signal(int, int, object, object)  # x, y, orig_rgb|None, quant_rgb|None

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(420, 320)

        self._theme: ThemeTokens = DARK_THEME
        self._checker: QPixmap = _make_checker_pixmap(DARK_THEME.checker_a, DARK_THEME.checker_b)

        self._orig_image: Image.Image | None = None
        self._orig_arr: np.ndarray | None = None
        self._orig_pixmap: QPixmap | None = None

        self._quant_image: Image.Image | None = None
        self._quant_arr: np.ndarray | None = None
        self._quant_pixmap: QPixmap | None = None

        self._has_alpha = False
        self._view_mode = ViewMode.SPLIT
        self._peek_original = False
        self._split_ratio = 0.5
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self._is_dragging_split = False
        self._is_panning = False
        self._last_mouse = QPointF()
        self._is_drag_over = False

        self._build_empty_overlay()

    def _build_empty_overlay(self) -> None:
        self._empty_widget = QWidget(self)
        self._empty_widget.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, False)
        layout = QVBoxLayout(self._empty_widget)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.setSpacing(10)

        self._empty_icon = QLabel()
        self._empty_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._empty_icon)

        self._empty_title = QLabel("Drop an image to begin")
        self._empty_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        font = QFont()
        font.setPointSize(16)
        font.setWeight(QFont.Weight.DemiBold)
        self._empty_title.setFont(font)
        layout.addWidget(self._empty_title)

        self._empty_sub = QLabel(
            "Supports PNG, JPEG, WebP, BMP, TIFF, and GIF · Paste with ⌘V / Ctrl+V"
        )
        self._empty_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._empty_sub)

        btn_row = QHBoxLayout()
        btn_row.setAlignment(Qt.AlignmentFlag.AlignCenter)
        btn_row.setSpacing(10)

        self._open_btn = QPushButton("Open Image")
        self._open_btn.setObjectName("primaryButton")
        self._open_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._open_btn.clicked.connect(self.openRequested.emit)
        btn_row.addWidget(self._open_btn)

        self._sample_btn = QPushButton("Load Sample")
        self._sample_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._sample_btn.clicked.connect(self.sampleRequested.emit)
        btn_row.addWidget(self._sample_btn)

        layout.addSpacing(8)
        layout.addLayout(btn_row)
        self._apply_empty_theme()

    def _apply_empty_theme(self) -> None:
        t = self._theme
        self._empty_icon.setPixmap(get_icon("image", t.text_muted, 44).pixmap(44, 44))
        self._empty_title.setStyleSheet(f"color: {t.text_primary}; background: transparent;")
        self._empty_sub.setStyleSheet(
            f"color: {t.text_muted}; background: transparent; font-size: 12px;"
        )
        self._open_btn.setIcon(get_icon("folder-open", "#FFFFFF", 14))
        self._sample_btn.setIcon(get_icon("sparkles", t.text_primary, 14))

    def set_theme(self, theme: ThemeTokens) -> None:
        self._theme = theme
        self._checker = _make_checker_pixmap(theme.checker_a, theme.checker_b)
        self._apply_empty_theme()
        self.update()

    def set_images(
        self,
        original: Image.Image | None,
        quantized: Image.Image | None = None,
        has_alpha: bool = False,
        fit: bool = False,
    ) -> None:
        if original is not None and original is not self._orig_image:
            self._orig_image = original
            self._orig_arr = np.asarray(original.convert("RGB"), dtype=np.uint8)
            self._orig_pixmap = QPixmap.fromImage(pil_to_qimage(original))
        elif original is None:
            self._orig_image = None
            self._orig_arr = None
            self._orig_pixmap = None

        if quantized is not None:
            self._quant_image = quantized
            self._quant_arr = np.asarray(quantized.convert("RGB"), dtype=np.uint8)
            self._quant_pixmap = QPixmap.fromImage(pil_to_qimage(quantized))
        elif original is None:
            self._quant_image = None
            self._quant_arr = None
            self._quant_pixmap = None

        self._has_alpha = has_alpha
        self._empty_widget.setVisible(self._orig_pixmap is None)
        if fit and self._orig_pixmap is not None:
            self.fit_to_view()
        else:
            self.update()

    def set_quantized(self, quantized: Image.Image, has_alpha: bool = False) -> None:
        self._quant_image = quantized
        self._quant_arr = np.asarray(quantized.convert("RGB"), dtype=np.uint8)
        self._quant_pixmap = QPixmap.fromImage(pil_to_qimage(quantized))
        self._has_alpha = has_alpha
        self.update()

    def set_view_mode(self, mode: ViewMode) -> None:
        self._view_mode = mode
        if self._orig_pixmap is not None:
            self.fit_to_view()
        self.update()

    def view_mode(self) -> ViewMode:
        return self._view_mode

    def set_peek_original(self, active: bool) -> None:
        if self._peek_original != active:
            self._peek_original = active
            self.update()

    def zoom(self) -> float:
        return self._zoom

    def set_zoom(self, zoom: float, anchor: QPointF | None = None) -> None:
        if self._orig_pixmap is None:
            return
        new_zoom = float(max(0.1, min(32.0, zoom)))
        if abs(new_zoom - self._zoom) < 1e-4:
            return
        if anchor is not None:
            center = QPointF(self.width() * 0.5, self.height() * 0.5)
            rel = anchor - center - self._pan
            ratio = new_zoom / self._zoom
            self._pan -= rel * (ratio - 1.0)
        self._zoom = new_zoom
        self.zoomChanged.emit(self._zoom)
        self.update()

    def zoom_in(self) -> None:
        self.set_zoom(self._zoom * 1.25)

    def zoom_out(self) -> None:
        self.set_zoom(self._zoom / 1.25)

    def reset_zoom(self) -> None:
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self.zoomChanged.emit(self._zoom)
        self.update()

    def fit_to_view(self) -> None:
        if self._orig_pixmap is None:
            return
        pad = 28.0
        img_w = float(self._orig_pixmap.width())
        img_h = float(self._orig_pixmap.height())
        if self._view_mode == ViewMode.SIDE_BY_SIDE:
            avail_w = max(60.0, (self.width() - pad * 3.0) * 0.5)
        else:
            avail_w = max(60.0, self.width() - pad * 2.0)
        avail_h = max(60.0, self.height() - pad * 2.0)
        scale = min(avail_w / img_w, avail_h / img_h, 4.0)
        self._zoom = max(0.1, scale)
        self._pan = QPointF(0.0, 0.0)
        self.zoomChanged.emit(self._zoom)
        self.update()

    def _single_target_rect(self) -> QRectF:
        assert self._orig_pixmap is not None
        dw = self._orig_pixmap.width() * self._zoom
        dh = self._orig_pixmap.height() * self._zoom
        cx = self.width() * 0.5 + self._pan.x()
        cy = self.height() * 0.5 + self._pan.y()
        return QRectF(cx - dw * 0.5, cy - dh * 0.5, dw, dh)

    def _side_target_rects(self) -> tuple[QRectF, QRectF]:
        assert self._orig_pixmap is not None
        dw = self._orig_pixmap.width() * self._zoom
        dh = self._orig_pixmap.height() * self._zoom
        half_w = self.width() * 0.5
        cy = self.height() * 0.5 + self._pan.y()
        left_cx = half_w * 0.5 + self._pan.x()
        right_cx = half_w * 1.5 + self._pan.x()
        return (
            QRectF(left_cx - dw * 0.5, cy - dh * 0.5, dw, dh),
            QRectF(right_cx - dw * 0.5, cy - dh * 0.5, dw, dh),
        )

    def _split_x(self, target: QRectF) -> float:
        return target.left() + target.width() * self._split_ratio

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._empty_widget.setGeometry(self.rect())

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if (
                    url.isLocalFile()
                    and Path(url.toLocalFile()).suffix.lower() in SUPPORTED_INPUT_EXTENSIONS
                ):
                    self._is_drag_over = True
                    event.acceptProposedAction()
                    self.update()
                    return
        event.ignore()

    def dragLeaveEvent(self, event) -> None:
        self._is_drag_over = False
        self.update()
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self._is_drag_over = False
        self.update()
        for url in event.mimeData().urls():
            if url.isLocalFile():
                path = Path(url.toLocalFile())
                if path.suffix.lower() in SUPPORTED_INPUT_EXTENSIONS:
                    self.fileDropped.emit(str(path))
                    event.acceptProposedAction()
                    return
        event.ignore()

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._orig_pixmap is None:
            return
        delta = event.angleDelta().y()
        if delta != 0:
            factor = 1.15 if delta > 0 else (1.0 / 1.15)
            self.set_zoom(self._zoom * factor, anchor=event.position())
            event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._orig_pixmap is None or event.button() != Qt.MouseButton.LeftButton:
            return
        pos = event.position()
        self._last_mouse = pos
        if (
            self._view_mode == ViewMode.SPLIT
            and not self._peek_original
            and self._quant_pixmap is not None
        ):
            rect = self._single_target_rect()
            sx = self._split_x(rect)
            if abs(pos.x() - sx) <= 14.0 and rect.top() <= pos.y() <= rect.bottom():
                self._is_dragging_split = True
                self.setCursor(Qt.CursorShape.SplitHCursor)
                return
        self._is_panning = True
        self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        if self._orig_pixmap is None:
            return

        if self._is_dragging_split:
            rect = self._single_target_rect()
            if rect.width() > 1.0:
                self._split_ratio = float(
                    max(0.0, min(1.0, (pos.x() - rect.left()) / rect.width()))
                )
                self.update()
            return

        if self._is_panning:
            self._pan += pos - self._last_mouse
            self._last_mouse = pos
            self.update()
            return

        # Hover cursor update for split handle
        if (
            self._view_mode == ViewMode.SPLIT
            and not self._peek_original
            and self._quant_pixmap is not None
        ):
            rect = self._single_target_rect()
            sx = self._split_x(rect)
            if abs(pos.x() - sx) <= 14.0 and rect.top() <= pos.y() <= rect.bottom():
                self.setCursor(Qt.CursorShape.SplitHCursor)
            else:
                self.setCursor(Qt.CursorShape.ArrowCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

        self._emit_hovered_pixel(pos)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._is_dragging_split = False
            self._is_panning = False
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def leaveEvent(self, event) -> None:
        self.pixelHovered.emit(-1, -1, None, None)
        super().leaveEvent(event)

    def _emit_hovered_pixel(self, pos: QPointF) -> None:
        if self._orig_arr is None:
            return
        h, w, _ = self._orig_arr.shape
        rect: QRectF | None = None
        if self._view_mode == ViewMode.SIDE_BY_SIDE:
            left_r, right_r = self._side_target_rects()
            if left_r.contains(pos):
                rect = left_r
            elif right_r.contains(pos):
                rect = right_r
        else:
            r = self._single_target_rect()
            if r.contains(pos):
                rect = r

        if rect is None or rect.width() <= 0 or rect.height() <= 0:
            self.pixelHovered.emit(-1, -1, None, None)
            return

        px = int((pos.x() - rect.left()) / rect.width() * w)
        py = int((pos.y() - rect.top()) / rect.height() * h)
        if 0 <= px < w and 0 <= py < h:
            o = tuple(int(v) for v in self._orig_arr[py, px])
            q = (
                tuple(int(v) for v in self._quant_arr[py, px])
                if self._quant_arr is not None
                else None
            )
            self.pixelHovered.emit(px, py, o, q)
        else:
            self.pixelHovered.emit(-1, -1, None, None)

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------

    def _draw_image_frame(self, painter: QPainter, pixmap: QPixmap, rect: QRectF) -> None:
        # Subtle shadow frame around artwork
        painter.fillRect(rect.adjusted(-1, -1, 1, 1), QColor(self._theme.border))
        if self._has_alpha:
            painter.fillRect(rect, QBrush(self._checker))
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self._zoom < 2.0)
        painter.drawPixmap(rect.toRect(), pixmap)

        # Subtle pixel grid when heavily zoomed in
        if self._zoom >= 10.0:
            iw, ih = pixmap.width(), pixmap.height()
            if iw * ih <= 600_000:
                pen = QPen(QColor(255, 255, 255, 34), 1.0)
                painter.setPen(pen)
                vis = rect.intersected(QRectF(self.rect()))
                x_start = max(0, int((vis.left() - rect.left()) / self._zoom))
                x_end = min(iw, int((vis.right() - rect.left()) / self._zoom) + 1)
                y_start = max(0, int((vis.top() - rect.top()) / self._zoom))
                y_end = min(ih, int((vis.bottom() - rect.top()) / self._zoom) + 1)
                for ix in range(x_start, x_end + 1):
                    x = rect.left() + ix * self._zoom
                    painter.drawLine(QPointF(x, vis.top()), QPointF(x, vis.bottom()))
                for iy in range(y_start, y_end + 1):
                    y = rect.top() + iy * self._zoom
                    painter.drawLine(QPointF(vis.left(), y), QPointF(vis.right(), y))

    def _draw_badge(self, painter: QPainter, text: str, x: int, y: int) -> None:
        font = painter.font()
        font.setPointSize(10)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        fm = painter.fontMetrics()
        tw = fm.horizontalAdvance(text)
        th = fm.height()
        badge_rect = QRectF(x, y, tw + 16, th + 8)
        painter.setPen(QPen(QColor(255, 255, 255, 28), 1.0))
        painter.setBrush(QColor(14, 14, 17, 190))
        painter.drawRoundedRect(badge_rect, 6, 6)
        painter.setPen(QColor("#F4F4F6"))
        painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, text)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor(self._theme.canvas_bg))

        if self._orig_pixmap is None:
            if self._is_drag_over:
                pen = QPen(QColor(self._theme.accent), 2.5, Qt.PenStyle.DashLine)
                painter.setPen(pen)
                painter.drawRoundedRect(self.rect().adjusted(12, 12, -12, -12), 14, 14)
            painter.end()
            return

        if self._peek_original:
            rect = self._single_target_rect()
            self._draw_image_frame(painter, self._orig_pixmap, rect)
            self._draw_badge(painter, "Original (Peek)", 14, 14)
        elif self._view_mode == ViewMode.ORIGINAL or self._quant_pixmap is None:
            rect = self._single_target_rect()
            self._draw_image_frame(painter, self._orig_pixmap, rect)
            self._draw_badge(painter, "Original", 14, 14)
        elif self._view_mode == ViewMode.QUANTIZED:
            rect = self._single_target_rect()
            self._draw_image_frame(painter, self._quant_pixmap, rect)
            self._draw_badge(painter, "Quantized", 14, 14)
        elif self._view_mode == ViewMode.SIDE_BY_SIDE:
            left_r, right_r = self._side_target_rects()
            mid_x = int(self.width() * 0.5)
            painter.save()
            painter.setClipRect(QRect(0, 0, mid_x, self.height()))
            self._draw_image_frame(painter, self._orig_pixmap, left_r)
            painter.restore()
            painter.save()
            painter.setClipRect(QRect(mid_x, 0, self.width() - mid_x, self.height()))
            self._draw_image_frame(painter, self._quant_pixmap, right_r)
            painter.restore()
            painter.setPen(QPen(QColor(self._theme.border), 1.0))
            painter.drawLine(mid_x, 0, mid_x, self.height())
            self._draw_badge(painter, "Original", 14, 14)
            self._draw_badge(painter, "Quantized", mid_x + 14, 14)
        else:
            # Split curtain mode
            rect = self._single_target_rect()
            sx = self._split_x(rect)

            painter.save()
            painter.setClipRect(
                QRectF(rect.left() - 1, rect.top() - 1, sx - rect.left() + 1, rect.height() + 2)
            )
            self._draw_image_frame(painter, self._orig_pixmap, rect)
            painter.restore()

            painter.save()
            painter.setClipRect(
                QRectF(sx, rect.top() - 1, rect.right() - sx + 1, rect.height() + 2)
            )
            self._draw_image_frame(painter, self._quant_pixmap, rect)
            painter.restore()

            # Divider line + circular handle
            line_pen = QPen(QColor("#FFFFFF"), 2.0)
            shadow_pen = QPen(QColor(0, 0, 0, 120), 4.0)
            painter.setPen(shadow_pen)
            painter.drawLine(QPointF(sx, rect.top()), QPointF(sx, rect.bottom()))
            painter.setPen(line_pen)
            painter.drawLine(QPointF(sx, rect.top()), QPointF(sx, rect.bottom()))

            handle_y = max(rect.top() + 20, min(rect.bottom() - 20, rect.center().y()))
            handle_pt = QPoint(round(sx), round(handle_y))
            painter.setPen(QPen(QColor(0, 0, 0, 90), 1.5))
            painter.setBrush(QColor("#FFFFFF"))
            painter.drawEllipse(handle_pt, 13, 13)

            # Tiny left/right chevrons inside handle
            chev_pen = QPen(QColor("#18181B"), 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
            painter.setPen(chev_pen)
            path = QPainterPath()
            path.moveTo(sx - 3.5, handle_y - 4)
            path.lineTo(sx - 7, handle_y)
            path.lineTo(sx - 3.5, handle_y + 4)
            path.moveTo(sx + 3.5, handle_y - 4)
            path.lineTo(sx + 7, handle_y)
            path.lineTo(sx + 3.5, handle_y + 4)
            painter.drawPath(path)

            self._draw_badge(painter, "Original", 14, 14)
            # Quantized badge top-right
            fm = painter.fontMetrics()
            qw = fm.horizontalAdvance("Quantized") + 16
            self._draw_badge(painter, "Quantized", self.width() - qw - 14, 14)

        if self._is_drag_over:
            pen = QPen(QColor(self._theme.accent), 2.5, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawRoundedRect(self.rect().adjusted(8, 8, -8, -8), 12, 12)

        painter.end()
