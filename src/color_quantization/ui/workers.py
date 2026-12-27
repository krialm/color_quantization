"""Background QRunnable workers for non-blocking quantization and batch export."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from PySide6.QtCore import QObject, QRunnable, Signal

from ..core import (
    CancellationToken,
    QuantizationCancelled,
    QuantizeConfig,
    load_image,
    quantize_image,
    save_quantized_image,
)


class QuantizeWorkerSignals(QObject):
    finished = Signal(int, object, bool)  # request_id, QuantizeResult, is_preview
    error = Signal(int, str)  # request_id, message


class QuantizeWorker(QRunnable):
    """Run ``quantize_image`` off the GUI thread with cooperative cancellation."""

    def __init__(
        self,
        request_id: int,
        image: Image.Image,
        config: QuantizeConfig,
        cancel_token: CancellationToken,
        is_preview: bool = False,
    ) -> None:
        super().__init__()
        self.setAutoDelete(True)
        self.request_id = request_id
        self.image = image
        self.config = config
        self.cancel_token = cancel_token
        self.is_preview = is_preview
        self.signals = QuantizeWorkerSignals()

    def run(self) -> None:
        try:
            self.cancel_token.check()
            result = quantize_image(
                self.image,
                self.config,
                cancel_token=self.cancel_token,
            )
            if not self.cancel_token.is_cancelled:
                self.signals.finished.emit(self.request_id, result, self.is_preview)
        except QuantizationCancelled:
            return
        except Exception as exc:  # pragma: no cover - surfaced to UI error handler
            if not self.cancel_token.is_cancelled:
                self.signals.error.emit(self.request_id, str(exc))


class BatchWorkerSignals(QObject):
    progress = Signal(int, int, str)  # current, total, filename
    finished = Signal(int, list)  # succeeded_count, errors_list


class BatchWorker(QRunnable):
    """Quantize and export a batch of files in the background."""

    def __init__(
        self,
        files: list[Path],
        output_dir: Path,
        config: QuantizeConfig,
        fmt: str,
        quality: int,
        indexed_png: bool,
        scale: int,
        cancel_token: CancellationToken,
    ) -> None:
        super().__init__()
        self.setAutoDelete(True)
        self.files = files
        self.output_dir = output_dir
        self.config = config
        self.fmt = fmt
        self.quality = quality
        self.indexed_png = indexed_png
        self.scale = scale
        self.cancel_token = cancel_token
        self.signals = BatchWorkerSignals()

    def run(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        ext = self.fmt.lower()
        if ext == "png_indexed":
            ext = "png"
        elif ext == "jpeg":
            ext = "jpg"

        succeeded = 0
        errors: list[str] = []
        total = len(self.files)

        for idx, src in enumerate(self.files, start=1):
            if self.cancel_token.is_cancelled:
                break
            self.signals.progress.emit(idx, total, src.name)
            try:
                img = load_image(src)
                res = quantize_image(img, self.config, cancel_token=self.cancel_token)
                dest = self.output_dir / f"{src.stem}.{ext}"
                save_quantized_image(
                    res,
                    dest,
                    fmt=self.fmt,
                    quality=self.quality,
                    indexed_png=self.indexed_png or self.fmt.upper() == "PNG_INDEXED",
                    scale=self.scale,
                )
                succeeded += 1
            except QuantizationCancelled:
                break
            except Exception as exc:
                errors.append(f"{src.name}: {exc}")

        self.signals.finished.emit(succeeded, errors)
