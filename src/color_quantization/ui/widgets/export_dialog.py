"""Studio Export dialog with format selector, quality, pixel-art scale, and live size preview."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ...core import (
    SUPPORTED_OUTPUT_FORMATS,
    QuantizeResult,
    estimate_encoded_size,
    format_bytes,
    save_quantized_image,
)


class ExportDialog(QDialog):
    """Modal dialog for saving a quantized image with live estimated file size."""

    def __init__(
        self,
        result: QuantizeResult,
        suggested_stem: str = "quantized",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._result = result
        self._suggested_stem = suggested_stem
        self.saved_path: Path | None = None

        self.setWindowTitle("Export Image")
        self.setMinimumWidth(400)
        self.setModal(True)

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(14)

        title = QLabel("Export Quantized Image")
        title.setStyleSheet("font-size: 15px; font-weight: 600;")
        root.addWidget(title)

        form = QFormLayout()
        form.setSpacing(10)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)

        self._fmt_combo = QComboBox()
        for key, (_ext, label) in SUPPORTED_OUTPUT_FORMATS.items():
            self._fmt_combo.addItem(label, key)
        # Default to Indexed PNG when palette fits cleanly in 256 colors
        if result.palette_rgb.shape[0] <= 256:
            idx = self._fmt_combo.findData("PNG_INDEXED")
            if idx >= 0:
                self._fmt_combo.setCurrentIndex(idx)
        self._fmt_combo.currentIndexChanged.connect(self._on_option_changed)
        form.addRow("Format", self._fmt_combo)

        # Quality slider (JPEG / WebP)
        q_row = QHBoxLayout()
        q_row.setSpacing(8)
        self._quality_slider = QSlider(Qt.Orientation.Horizontal)
        self._quality_slider.setRange(10, 100)
        self._quality_slider.setValue(92)
        self._quality_slider.valueChanged.connect(self._on_option_changed)
        self._quality_val = QLabel("92%")
        self._quality_val.setObjectName("valueReadout")
        self._quality_val.setFixedWidth(36)
        q_row.addWidget(self._quality_slider, 1)
        q_row.addWidget(self._quality_val)
        self._quality_widget = QWidget()
        self._quality_widget.setLayout(q_row)
        self._quality_label = QLabel("Quality")
        form.addRow(self._quality_label, self._quality_widget)

        # Nearest-neighbor upscale selector (great for pixel art)
        self._scale_combo = QComboBox()
        for s in (1, 2, 4):
            w, h = result.image.width * s, result.image.height * s
            self._scale_combo.addItem(f"{s}×  ({w} × {h} px)", s)
        self._scale_combo.currentIndexChanged.connect(self._on_option_changed)
        form.addRow("Scale (Nearest)", self._scale_combo)

        root.addLayout(form)

        # Estimated size card
        size_card = QWidget()
        size_card.setObjectName("sectionCard")
        size_layout = QHBoxLayout(size_card)
        size_layout.setContentsMargins(12, 10, 12, 10)
        size_key = QLabel("Estimated File Size")
        size_key.setObjectName("fieldLabel")
        self._size_value = QLabel("Calculating…")
        self._size_value.setObjectName("valueReadout")
        size_layout.addWidget(size_key)
        size_layout.addStretch()
        size_layout.addWidget(self._size_value)
        root.addWidget(size_card)

        self._note_label = QLabel("")
        self._note_label.setObjectName("fieldLabel")
        self._note_label.setWordWrap(True)
        root.addWidget(self._note_label)

        # Buttons
        btns = QHBoxLayout()
        btns.addStretch()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        save_btn = QPushButton("Save As…")
        save_btn.setObjectName("primaryButton")
        save_btn.setDefault(True)
        save_btn.clicked.connect(self._do_save)
        btns.addWidget(cancel_btn)
        btns.addWidget(save_btn)
        root.addLayout(btns)

        self._est_timer = QTimer(self)
        self._est_timer.setSingleShot(True)
        self._est_timer.timeout.connect(self._update_estimate)

        self._on_option_changed()

    def current_options(self) -> tuple[str, int, bool, int]:
        fmt = str(self._fmt_combo.currentData())
        quality = int(self._quality_slider.value())
        indexed = fmt == "PNG_INDEXED"
        scale = int(self._scale_combo.currentData())
        return fmt, quality, indexed, scale

    def _on_option_changed(self) -> None:
        fmt, quality, indexed, _scale = self.current_options()
        uses_q = fmt in ("JPEG", "WEBP")
        self._quality_widget.setVisible(uses_q)
        self._quality_label.setVisible(uses_q)
        self._quality_val.setText(f"{quality}%")
        if indexed:
            self._note_label.setText(
                f"Stores a compact 8-bit palette ({self._result.palette_rgb.shape[0]} entries) "
                "for maximum compression and lossless pixel edges."
            )
        elif fmt == "JPEG" and self._result.has_alpha:
            self._note_label.setText(
                "JPEG does not support transparency; alpha pixels will be composited over white."
            )
        else:
            self._note_label.setText("")
        self._size_value.setText("Calculating…")
        self._est_timer.start(80)

    def _update_estimate(self) -> None:
        fmt, quality, indexed, scale = self.current_options()
        try:
            n_bytes = estimate_encoded_size(
                self._result,
                fmt=fmt,
                quality=quality,
                indexed_png=indexed,
                scale=scale,
            )
            self._size_value.setText(format_bytes(n_bytes))
        except Exception:
            self._size_value.setText("—")

    def estimate_size_bytes(self) -> int:
        fmt, quality, indexed, scale = self.current_options()
        return estimate_encoded_size(
            self._result,
            fmt=fmt,
            quality=quality,
            indexed_png=indexed,
            scale=scale,
        )

    def _do_save(self) -> None:
        fmt, quality, indexed, scale = self.current_options()
        ext, label = SUPPORTED_OUTPUT_FORMATS[fmt]
        default_name = f"{self._suggested_stem}_quantized.{ext}"
        path_str, _ = QFileDialog.getSaveFileName(
            self,
            "Save Quantized Image",
            default_name,
            f"{label} (*.{ext});;All Files (*.*)",
        )
        if not path_str:
            return
        out = Path(path_str)
        if out.suffix.lower() != f".{ext}":
            out = out.with_suffix(f".{ext}")
        save_quantized_image(
            self._result,
            out,
            fmt=fmt,
            quality=quality,
            indexed_png=indexed,
            scale=scale,
        )
        self.saved_path = out
        self.accept()
