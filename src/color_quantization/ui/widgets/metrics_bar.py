"""Quiet single-line bottom telemetry bar with middot separators and pixel hover readout."""

from __future__ import annotations

import math

from PySide6.QtWidgets import QHBoxLayout, QLabel, QWidget

from ...core import QualityMetrics, rgb_to_hex


class MetricsBar(QWidget):
    """Compact 28px monochrome telemetry strip."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("metricsBar")
        self.setFixedHeight(28)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 0, 16, 0)
        layout.setSpacing(8)

        self._psnr = self._pair(layout, "PSNR", "—")
        self._dot(layout)
        self._ssim = self._pair(layout, "SSIM", "—")
        self._dot(layout)
        self._de = self._pair(layout, "ΔE", "—")
        self._dot(layout)
        self._colors = self._pair(layout, "", "—")
        self._dot(layout)
        self._time = self._pair(layout, "", "—")

        layout.addStretch()

        self._pixel_label = QLabel("")
        self._pixel_label.setObjectName("metricItem")
        layout.addWidget(self._pixel_label)

    def _dot(self, layout: QHBoxLayout) -> None:
        sep = QLabel("·")
        sep.setObjectName("metricItem")
        layout.addWidget(sep)

    def _pair(self, layout: QHBoxLayout, key: str, value: str) -> QLabel:
        wrap = QHBoxLayout()
        wrap.setSpacing(4)
        if key:
            k_lbl = QLabel(key)
            k_lbl.setObjectName("metricItem")
            wrap.addWidget(k_lbl)
        v_lbl = QLabel(value)
        v_lbl.setObjectName("metricValue")
        wrap.addWidget(v_lbl)
        layout.addLayout(wrap)
        return v_lbl

    def set_metrics(self, metrics: QualityMetrics, width: int, height: int) -> None:
        _ = (width, height)
        self._psnr.setText("∞ dB" if math.isinf(metrics.psnr_db) else f"{metrics.psnr_db:.1f} dB")
        self._ssim.setText(f"{metrics.ssim:.2f}")
        self._de.setText(f"{metrics.mean_delta_e:.1f}")
        self._colors.setText(
            f"{metrics.unique_colors_original:,} → {metrics.unique_colors_quantized}"
        )
        self._time.setText(f"{metrics.elapsed_ms:.0f} ms")

    def clear(self) -> None:
        for lbl in (self._psnr, self._ssim, self._de, self._colors, self._time):
            lbl.setText("—")
        self._pixel_label.setText("")

    def set_hovered_pixel(
        self,
        x: int,
        y: int,
        orig_rgb: tuple[int, int, int] | None,
        quant_rgb: tuple[int, int, int] | None,
    ) -> None:
        if x < 0 or y < 0 or orig_rgb is None:
            self._pixel_label.setText("")
            return
        o_hex = rgb_to_hex(orig_rgb)
        if quant_rgb is not None:
            q_hex = rgb_to_hex(quant_rgb)
            self._pixel_label.setText(
                f"{x},{y}  "
                f"<span style='color:{o_hex};'>■</span> {o_hex} → "
                f"<span style='color:{q_hex};'>■</span> {q_hex}"
            )
        else:
            self._pixel_label.setText(f"{x},{y}  <span style='color:{o_hex};'>■</span> {o_hex}")
