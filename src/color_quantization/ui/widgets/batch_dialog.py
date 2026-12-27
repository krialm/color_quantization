"""Batch quantization dialog running current studio config across multiple images."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QThreadPool
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ...core import (
    SUPPORTED_INPUT_EXTENSIONS,
    SUPPORTED_OUTPUT_FORMATS,
    CancellationToken,
    QuantizeConfig,
)
from ..workers import BatchWorker


class BatchDialog(QDialog):
    """Apply the current studio settings to a queue of images in the background."""

    def __init__(self, config: QuantizeConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._config = config
        self._files: list[Path] = []
        self._cancel_token: CancellationToken | None = None
        self._pool = QThreadPool.globalInstance()

        self.setWindowTitle("Batch Quantize")
        self.setMinimumSize(500, 400)
        self.setModal(True)

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(12)

        title = QLabel("Batch Export Queue")
        title.setStyleSheet("font-size: 15px; font-weight: 600;")
        root.addWidget(title)

        summary = QLabel(
            f"Config: {config.n_colors} colors · {config.algorithm.label} · "
            f"{config.color_space.label} · {config.dither.label}"
        )
        summary.setObjectName("fieldLabel")
        root.addWidget(summary)

        # File list controls
        list_btns = QHBoxLayout()
        add_files_btn = QPushButton("Add Images…")
        add_files_btn.clicked.connect(self._add_files)
        add_dir_btn = QPushButton("Add Folder…")
        add_dir_btn.clicked.connect(self._add_folder)
        clear_btn = QPushButton("Clear")
        clear_btn.setObjectName("ghostButton")
        clear_btn.clicked.connect(self._clear_files)
        list_btns.addWidget(add_files_btn)
        list_btns.addWidget(add_dir_btn)
        list_btns.addStretch()
        list_btns.addWidget(clear_btn)
        root.addLayout(list_btns)

        self._file_list = QListWidget()
        root.addWidget(self._file_list, 1)

        # Output directory
        out_row = QHBoxLayout()
        out_row.addWidget(QLabel("Output Folder"))
        self._out_edit = QLineEdit()
        self._out_edit.setPlaceholderText("Choose destination folder…")
        browse_btn = QPushButton("Browse…")
        browse_btn.clicked.connect(self._choose_output_dir)
        out_row.addWidget(self._out_edit, 1)
        out_row.addWidget(browse_btn)
        root.addLayout(out_row)

        # Format row
        fmt_row = QHBoxLayout()
        fmt_row.addWidget(QLabel("Format"))
        self._fmt_combo = QComboBox()
        for key, (_ext, label) in SUPPORTED_OUTPUT_FORMATS.items():
            self._fmt_combo.addItem(label, key)
        idx = self._fmt_combo.findData("PNG_INDEXED")
        if idx >= 0:
            self._fmt_combo.setCurrentIndex(idx)
        fmt_row.addWidget(self._fmt_combo)
        fmt_row.addStretch()
        root.addLayout(fmt_row)

        # Progress
        self._progress = QProgressBar()
        self._progress.setVisible(False)
        root.addWidget(self._progress)

        self._status_lbl = QLabel("")
        self._status_lbl.setObjectName("fieldLabel")
        root.addWidget(self._status_lbl)

        # Actions
        actions = QHBoxLayout()
        actions.addStretch()
        self._cancel_btn = QPushButton("Close")
        self._cancel_btn.clicked.connect(self._on_cancel_or_close)
        self._run_btn = QPushButton("Run Batch")
        self._run_btn.setObjectName("primaryButton")
        self._run_btn.clicked.connect(self._start_batch)
        actions.addWidget(self._cancel_btn)
        actions.addWidget(self._run_btn)
        root.addLayout(actions)

    def _add_files(self) -> None:
        exts = " ".join(f"*{e}" for e in SUPPORTED_INPUT_EXTENSIONS)
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Images",
            "",
            f"Images ({exts});;All Files (*.*)",
        )
        for p in paths:
            path = Path(p)
            if path not in self._files:
                self._files.append(path)
                self._file_list.addItem(str(path))
        self._status_lbl.setText(f"{len(self._files)} file(s) queued")

    def _add_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Source Folder")
        if not folder:
            return
        for p in sorted(Path(folder).iterdir()):
            if (
                p.is_file()
                and p.suffix.lower() in SUPPORTED_INPUT_EXTENSIONS
                and p not in self._files
            ):
                self._files.append(p)
                self._file_list.addItem(str(p))
        self._status_lbl.setText(f"{len(self._files)} file(s) queued")

    def _clear_files(self) -> None:
        self._files.clear()
        self._file_list.clear()
        self._status_lbl.setText("")

    def _choose_output_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Output Folder")
        if folder:
            self._out_edit.setText(folder)

    def _start_batch(self) -> None:
        if not self._files:
            QMessageBox.information(self, "No Files", "Add at least one image to process.")
            return
        out_dir_str = self._out_edit.text().strip()
        if not out_dir_str:
            QMessageBox.information(self, "Output Folder", "Choose a destination output folder.")
            return

        fmt = str(self._fmt_combo.currentData())
        self._cancel_token = CancellationToken()
        self._run_btn.setEnabled(False)
        self._cancel_btn.setText("Cancel")
        self._progress.setVisible(True)
        self._progress.setRange(0, len(self._files))
        self._progress.setValue(0)

        worker = BatchWorker(
            files=list(self._files),
            output_dir=Path(out_dir_str),
            config=self._config,
            fmt=fmt,
            quality=92,
            indexed_png=(fmt == "PNG_INDEXED"),
            scale=1,
            cancel_token=self._cancel_token,
        )
        worker.signals.progress.connect(self._on_progress)
        worker.signals.finished.connect(self._on_finished)
        self._pool.start(worker)

    def _on_progress(self, current: int, total: int, filename: str) -> None:
        self._progress.setValue(current)
        self._status_lbl.setText(f"Processing {current}/{total}: {filename}")

    def _on_finished(self, succeeded: int, errors: list) -> None:
        self._run_btn.setEnabled(True)
        self._cancel_btn.setText("Close")
        self._cancel_token = None
        if errors:
            self._status_lbl.setText(f"Done: {succeeded} exported, {len(errors)} failed.")
            QMessageBox.warning(self, "Batch Errors", "\n".join(errors[:10]))
        else:
            self._status_lbl.setText(f"Completed: {succeeded} image(s) exported.")

    def _on_cancel_or_close(self) -> None:
        if self._cancel_token is not None:
            self._cancel_token.cancel()
            self._status_lbl.setText("Cancelling…")
        else:
            self.accept()
