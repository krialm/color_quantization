"""Calibrated Dark Pro Studio and Light Editorial Studio design tokens & QSS."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ThemeMode(str, Enum):
    DARK = "dark"
    LIGHT = "light"


@dataclass(frozen=True, slots=True)
class ThemeTokens:
    mode: ThemeMode
    canvas_bg: str
    window_bg: str
    surface_bg: str
    elevated_bg: str
    input_bg: str
    hover_bg: str
    border: str
    border_subtle: str
    accent: str
    accent_hover: str
    accent_muted: str
    accent_text: str
    text_primary: str
    text_secondary: str
    text_muted: str
    badge_bg: str
    badge_text: str
    checker_a: str
    checker_b: str
    success: str
    danger: str


DARK_THEME = ThemeTokens(
    mode=ThemeMode.DARK,
    canvas_bg="#0E0E11",
    window_bg="#16161A",
    surface_bg="#1E1E24",
    elevated_bg="#24242C",
    input_bg="#26262E",
    hover_bg="#2E2E38",
    border="#32323D",
    border_subtle="#26262F",
    accent="#3B82F6",
    accent_hover="#60A5FA",
    accent_muted="#1E3A5F",
    accent_text="#FFFFFF",
    text_primary="#F4F4F6",
    text_secondary="#A1A1AA",
    text_muted="#71717A",
    badge_bg="rgba(14, 14, 17, 200)",
    badge_text="#F4F4F6",
    checker_a="#1B1B20",
    checker_b="#25252C",
    success="#22C55E",
    danger="#EF4444",
)

LIGHT_THEME = ThemeTokens(
    mode=ThemeMode.LIGHT,
    canvas_bg="#E5E5EA",
    window_bg="#F5F5F7",
    surface_bg="#FFFFFF",
    elevated_bg="#FAFAFC",
    input_bg="#EFEFF3",
    hover_bg="#E6E6EE",
    border="#D4D4DC",
    border_subtle="#E4E4EC",
    accent="#2563EB",
    accent_hover="#1D4ED8",
    accent_muted="#DBEAFE",
    accent_text="#FFFFFF",
    text_primary="#18181B",
    text_secondary="#52525B",
    text_muted="#71717A",
    badge_bg="rgba(24, 24, 27, 195)",
    badge_text="#FFFFFF",
    checker_a="#DCDCE2",
    checker_b="#EFEFF4",
    success="#16A34A",
    danger="#DC2626",
)


def get_theme(mode: ThemeMode | str) -> ThemeTokens:
    if isinstance(mode, str):
        mode = ThemeMode.LIGHT if mode.lower() == "light" else ThemeMode.DARK
    return LIGHT_THEME if mode == ThemeMode.LIGHT else DARK_THEME


def build_stylesheet(t: ThemeTokens) -> str:
    """Generate cohesive studio QSS from ``ThemeTokens``."""
    from .icons import get_chevron_svg_path

    chevron_url = get_chevron_svg_path(t.text_secondary)
    return f"""
    QMainWindow, QDialog {{
        background-color: {t.window_bg};
        color: {t.text_primary};
        font-family: "Inter", "SF Pro Text", "Segoe UI", -apple-system, sans-serif;
        font-size: 12px;
    }}

    QWidget {{
        color: {t.text_primary};
        font-size: 12px;
    }}

    /* Top Toolbar */
    #topToolbar {{
        background-color: {t.window_bg};
        border-bottom: 1px solid {t.border_subtle};
    }}

    #appTitle {{
        font-size: 13px;
        font-weight: 600;
        color: {t.text_primary};
        letter-spacing: -0.2px;
    }}

    #appVersion {{
        font-size: 10px;
        font-weight: 600;
        color: {t.text_muted};
        background-color: {t.input_bg};
        border: 1px solid {t.border_subtle};
        border-radius: 4px;
        padding: 1px 5px;
    }}

    /* Inspector Panel */
    #inspectorScroll, #inspectorContent {{
        background-color: {t.surface_bg};
        border: none;
    }}

    #inspectorPanel {{
        background-color: {t.surface_bg};
        border-left: 1px solid {t.border_subtle};
    }}

    #inspectorDivider {{
        background-color: {t.border_subtle};
        max-height: 1px;
        min-height: 1px;
    }}

    #sectionCard {{
        background-color: {t.surface_bg};
        border: 1px solid {t.border_subtle};
        border-radius: 10px;
    }}

    #sectionTitle {{
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 0.7px;
        color: {t.text_muted};
    }}

    #fieldLabel {{
        font-size: 11px;
        font-weight: 500;
        color: {t.text_secondary};
    }}

    #valueReadout {{
        font-family: "JetBrains Mono", "SF Mono", "Menlo", monospace;
        font-size: 11px;
        font-weight: 600;
        color: {t.text_primary};
    }}

    /* Palette Panel */
    #palettePanel {{
        background-color: {t.window_bg};
        border-top: 1px solid {t.border_subtle};
    }}

    #paletteScroll, #paletteContent {{
        background-color: transparent;
        border: none;
    }}

    #toastLabel {{
        color: {t.success};
        font-size: 11px;
        font-weight: 600;
    }}

    /* Metrics Bar */
    #metricsBar {{
        background-color: {t.window_bg};
        border-top: 1px solid {t.border_subtle};
    }}

    #metricItem {{
        font-family: "JetBrains Mono", "SF Mono", "Menlo", monospace;
        font-size: 10px;
        color: {t.text_muted};
    }}

    #metricValue {{
        font-family: "JetBrains Mono", "SF Mono", "Menlo", monospace;
        font-size: 10px;
        font-weight: 500;
        color: {t.text_secondary};
    }}

    /* Buttons */
    QPushButton, QToolButton {{
        background-color: {t.input_bg};
        color: {t.text_primary};
        border: 1px solid {t.border};
        border-radius: 7px;
        padding: 5px 10px;
        font-size: 12px;
        font-weight: 500;
    }}

    QPushButton:hover, QToolButton:hover {{
        background-color: {t.hover_bg};
        border-color: {t.text_muted};
    }}

    QPushButton:pressed, QToolButton:pressed {{
        background-color: {t.elevated_bg};
    }}

    QPushButton:disabled, QToolButton:disabled {{
        color: {t.text_muted};
        border-color: {t.border_subtle};
        background-color: {t.surface_bg};
    }}

    QPushButton#primaryButton {{
        background-color: {t.accent};
        color: {t.accent_text};
        border: 1px solid {t.accent};
        font-weight: 600;
        padding: 6px 14px;
    }}

    QPushButton#primaryButton:hover {{
        background-color: {t.accent_hover};
        border-color: {t.accent_hover};
    }}

    QPushButton#primaryButton:disabled {{
        background-color: {t.input_bg};
        color: {t.text_muted};
        border-color: {t.border_subtle};
    }}

    QPushButton#ghostButton {{
        background-color: transparent;
        border: 1px solid transparent;
        padding: 5px 8px;
        color: {t.text_secondary};
    }}

    QPushButton#ghostButton:hover {{
        background-color: {t.hover_bg};
        color: {t.text_primary};
    }}

    QPushButton#iconButton {{
        background-color: transparent;
        border: 1px solid transparent;
        padding: 5px;
        min-width: 28px;
        min-height: 28px;
    }}

    QPushButton#iconButton:hover {{
        background-color: {t.hover_bg};
        border-color: {t.border_subtle};
    }}

    /* Segmented Controls */
    #segmentedGroup {{
        background-color: {t.input_bg};
        border: 1px solid {t.border_subtle};
        border-radius: 8px;
        padding: 2px;
    }}

    QPushButton#segmentButton {{
        background-color: transparent;
        border: 1px solid transparent;
        border-radius: 6px;
        padding: 4px 10px;
        color: {t.text_secondary};
        font-size: 11px;
        font-weight: 500;
    }}

    QPushButton#segmentButton:hover {{
        color: {t.text_primary};
        background-color: {t.hover_bg};
    }}

    QPushButton#segmentButton:checked {{
        background-color: {t.surface_bg};
        color: {t.text_primary};
        border: 1px solid {t.border};
        font-weight: 600;
    }}

    /* Quick Preset Cards */
    QPushButton#presetCard {{
        background-color: {t.input_bg};
        border: 1px solid transparent;
        border-radius: 7px;
        padding: 7px 10px;
        font-size: 11px;
        font-weight: 500;
        color: {t.text_secondary};
        text-align: center;
    }}

    QPushButton#presetCard:hover {{
        background-color: {t.hover_bg};
        color: {t.text_primary};
    }}

    QPushButton#presetCard:checked {{
        background-color: {t.accent_muted};
        border-color: {t.accent};
        color: {t.text_primary};
        font-weight: 600;
    }}

    QPushButton#disclosureButton {{
        background-color: transparent;
        border: none;
        padding: 2px 0px;
        text-align: left;
        font-size: 11px;
        font-weight: 600;
        color: {t.text_muted};
    }}

    QPushButton#disclosureButton:hover {{
        color: {t.text_primary};
    }}

    /* Quick Color Count Chips */
    QPushButton#chipButton {{
        background-color: {t.input_bg};
        border: 1px solid {t.border_subtle};
        border-radius: 5px;
        padding: 3px 0px;
        font-family: "JetBrains Mono", "SF Mono", "Menlo", monospace;
        font-size: 11px;
        color: {t.text_secondary};
        min-height: 22px;
    }}

    QPushButton#chipButton:hover {{
        background-color: {t.hover_bg};
        color: {t.text_primary};
    }}

    QPushButton#chipButton:checked {{
        background-color: {t.accent};
        border-color: {t.accent};
        color: {t.accent_text};
        font-weight: 600;
    }}

    /* ComboBox & SpinBox & LineEdit */
    QComboBox, QSpinBox, QLineEdit {{
        background-color: {t.input_bg};
        color: {t.text_primary};
        border: 1px solid {t.border};
        border-radius: 7px;
        padding: 5px 8px;
        min-height: 20px;
    }}

    QComboBox:hover, QSpinBox:hover, QLineEdit:hover {{
        border-color: {t.text_muted};
    }}

    QComboBox:focus, QSpinBox:focus, QLineEdit:focus {{
        border-color: {t.accent};
    }}

    QComboBox::drop-down {{
        subcontrol-origin: padding;
        subcontrol-position: top right;
        width: 24px;
        border: none;
    }}

    QComboBox::down-arrow {{
        image: url("{chevron_url}");
        width: 11px;
        height: 11px;
        margin-right: 6px;
    }}

    QComboBox QAbstractItemView {{
        background-color: {t.surface_bg};
        color: {t.text_primary};
        border: 1px solid {t.border};
        selection-background-color: {t.accent};
        selection-color: {t.accent_text};
        outline: 0;
        padding: 4px;
    }}

    /* Sliders */
    QSlider::groove:horizontal {{
        height: 4px;
        background: {t.border};
        border-radius: 2px;
    }}

    QSlider::sub-page:horizontal {{
        background: {t.accent};
        border-radius: 2px;
    }}

    QSlider::handle:horizontal {{
        background: #FFFFFF;
        border: 2px solid {t.accent};
        width: 14px;
        height: 14px;
        margin: -6px 0;
        border-radius: 8px;
    }}

    QSlider::handle:horizontal:hover {{
        border-color: {t.accent_hover};
    }}

    /* CheckBox */
    QCheckBox {{
        spacing: 7px;
        color: {t.text_secondary};
        font-size: 12px;
    }}

    QCheckBox::indicator {{
        width: 15px;
        height: 15px;
        border-radius: 4px;
        border: 1px solid {t.border};
        background-color: {t.input_bg};
    }}

    QCheckBox::indicator:checked {{
        background-color: {t.accent};
        border-color: {t.accent};
    }}

    /* Scrollbars */
    QScrollBar:vertical {{
        background: transparent;
        width: 8px;
        margin: 2px;
    }}

    QScrollBar::handle:vertical {{
        background: {t.border};
        border-radius: 4px;
        min-height: 28px;
    }}

    QScrollBar::handle:vertical:hover {{
        background: {t.text_muted};
    }}

    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
        background: transparent;
        height: 0;
    }}

    QScrollBar:horizontal {{
        background: transparent;
        height: 8px;
        margin: 2px;
    }}

    QScrollBar::handle:horizontal {{
        background: {t.border};
        border-radius: 4px;
        min-width: 28px;
    }}

    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
    QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
        background: transparent;
        width: 0;
    }}

    /* ProgressBar */
    QProgressBar {{
        background-color: {t.input_bg};
        border: 1px solid {t.border_subtle};
        border-radius: 4px;
        height: 6px;
        text-align: center;
        font-size: 9px;
    }}

    QProgressBar::chunk {{
        background-color: {t.accent};
        border-radius: 3px;
    }}

    QProgressBar#thinProgress {{
        background-color: transparent;
        border: none;
        border-radius: 0px;
        max-height: 2px;
        min-height: 2px;
    }}

    QProgressBar#thinProgress::chunk {{
        background-color: {t.accent};
        border-radius: 0px;
    }}

    /* Menu */
    QMenu {{
        background-color: {t.surface_bg};
        border: 1px solid {t.border};
        border-radius: 8px;
        padding: 4px;
    }}

    QMenu::item {{
        padding: 6px 14px;
        border-radius: 5px;
    }}

    QMenu::item:selected {{
        background-color: {t.accent};
        color: {t.accent_text};
    }}

    /* Tooltips */
    QToolTip {{
        background-color: {t.surface_bg};
        color: {t.text_primary};
        border: 1px solid {t.border};
        border-radius: 6px;
        padding: 4px 8px;
        font-size: 11px;
    }}

    /* Separators */
    #toolbarDivider {{
        background-color: {t.border_subtle};
        max-width: 1px;
        min-width: 1px;
        margin-top: 8px;
        margin-bottom: 8px;
    }}

    /* Export/Batch list widget */
    QListWidget {{
        background-color: {t.input_bg};
        border: 1px solid {t.border};
        border-radius: 8px;
        padding: 4px;
    }}

    QListWidget::item {{
        padding: 4px 6px;
        border-radius: 4px;
    }}
    """
