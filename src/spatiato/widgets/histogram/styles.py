from __future__ import annotations

from qtpy.QtGui import QColor

from spatiato.widgets.common.theme import (
    WIDGET_BORDER_STRONG_COLOR,
    WIDGET_PANEL_COLOR,
    WIDGET_PANEL_MUTED_COLOR,
    WIDGET_PRESSED_COLOR,
    WIDGET_SUCCESS_COLOR,
    WIDGET_SURFACE_COLOR,
    WIDGET_TEXT_COLOR,
    WIDGET_WARNING_TEXT_COLOR,
)


def _rgba(color: str, alpha: int) -> str:
    qcolor = QColor(color)
    return f"rgba({qcolor.red()}, {qcolor.green()}, {qcolor.blue()}, {alpha})"


HISTOGRAM_PLOT_BACKGROUND_COLOR = "#343944"
HISTOGRAM_AXIS_TEXT_COLOR = "#E1E6EF"
HISTOGRAM_AXIS_GRID_COLOR = "#566071"
HISTOGRAM_BAR_FILL_ALPHA = 195


HISTOGRAM_BAR_FILL_COLOR = "#7EA7FF"
HISTOGRAM_BAR_FILL_ALPHA = 150
HISTOGRAM_BAR_EDGE_COLOR = None
HISTOGRAM_CONTRAST_LINE_COLOR = WIDGET_SUCCESS_COLOR
HISTOGRAM_CONTRAST_REGION_ALPHA = 32
HISTOGRAM_PERCENTILE_LINE_COLOR = WIDGET_WARNING_TEXT_COLOR
# The button over the top-right corner of a zoomed plot: opaque, so that it stays readable over the bars.
HISTOGRAM_RESET_ZOOM_BUTTON_STYLESHEET = (
    "QPushButton {"
    f"background-color: {WIDGET_PANEL_COLOR}; "
    f"border: 1px solid {WIDGET_BORDER_STRONG_COLOR}; "
    "border-radius: 6px; "
    f"color: {WIDGET_TEXT_COLOR}; "
    "font-weight: 500; "
    "padding: 2px 8px;}"
    f"QPushButton:hover {{ background-color: {WIDGET_PANEL_MUTED_COLOR}; }}"
    f"QPushButton:pressed {{ background-color: {WIDGET_PRESSED_COLOR}; }}"
)
# The hint over the plot after a plain scroll, which says how to zoom: nearly opaque, over the bars.
HISTOGRAM_ZOOM_HINT_STYLESHEET = (
    "QLabel {"
    f"background-color: {_rgba(WIDGET_SURFACE_COLOR, 235)}; "
    f"border: 1px solid {WIDGET_BORDER_STRONG_COLOR}; "
    "border-radius: 8px; "
    f"color: {WIDGET_TEXT_COLOR}; "
    "font-weight: 500; "
    "padding: 6px 12px;}"
)
