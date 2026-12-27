"""Application bootstrap for Color Quantization Studio desktop app."""

from __future__ import annotations

import sys
from collections.abc import Sequence

from PySide6.QtWidgets import QApplication

from .icons import get_app_icon
from .main_window import MainWindow


def main(argv: Sequence[str] | None = None) -> int:
    """Launch the Color Quantization Studio Qt6 desktop application."""
    args = list(sys.argv[1:] if argv is None else argv)
    initial_image = args[0] if args and not args[0].startswith("-") else None

    app = QApplication.instance()
    owns_app = app is None
    if app is None:
        app = QApplication(sys.argv)
    app.setApplicationName("Color Quantization Studio")
    app.setOrganizationName("ColorQuantizationStudio")
    app.setApplicationVersion("2.0.0")
    app.setWindowIcon(get_app_icon())

    window = MainWindow(initial_image=initial_image)
    window.show()

    if owns_app:
        return int(app.exec())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
