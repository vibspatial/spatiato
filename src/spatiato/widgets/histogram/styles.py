from __future__ import annotations

from qtpy.QtGui import QColor

from spatiato.widgets.common.theme import (
    WIDGET_BORDER_COLOR,
    WIDGET_BORDER_STRONG_COLOR,
    WIDGET_PANEL_COLOR,
    WIDGET_PANEL_MUTED_COLOR,
    WIDGET_PRESSED_COLOR,
    WIDGET_SURFACE_COLOR,
    WIDGET_TEXT_COLOR,
    WIDGET_TEXT_MUTED_COLOR,
    WIDGET_TEXT_SECONDARY_COLOR,
    WIDGET_WARNING_TEXT_COLOR,
)


def _rgba(color: str, alpha: int) -> str:
    qcolor = QColor(color)
    return f"rgba({qcolor.red()}, {qcolor.green()}, {qcolor.blue()}, {alpha})"


# The plot, with its caption and axes, is a dark panel inset in the card: the color of the
# surface between the cards, as if the card had a window onto it.
HISTOGRAM_PLOT_PANEL_COLOR = WIDGET_SURFACE_COLOR
# The plot sets this property to "true", because the card renames each plot.
HISTOGRAM_PLOT_PANEL_PROPERTY = "histogramPlotPanel"
HISTOGRAM_PLOT_PANEL_STYLESHEET = (
    f"QWidget[{HISTOGRAM_PLOT_PANEL_PROPERTY}='true'] {{"
    f"background-color: {HISTOGRAM_PLOT_PANEL_COLOR}; "
    f"border: 1px solid {WIDGET_BORDER_COLOR}; "
    "border-radius: 8px;}"
)
HISTOGRAM_TOOLTIP_BACKGROUND_COLOR = "#343944"
HISTOGRAM_AXIS_TEXT_COLOR = "#E1E6EF"
HISTOGRAM_AXIS_GRID_COLOR = "#566071"
HISTOGRAM_TICK_TEXT_COLOR = WIDGET_TEXT_MUTED_COLOR
# The histogram is drawn in its channel's color. Without one, as for a colormap of several
# colors, it is drawn in this blue.
HISTOGRAM_DEFAULT_CURVE_COLOR = "#7EA7FF"
# The fill under the histogram is more transparent for a lighter color, so that a light
# channel color such as yellow does not glare, while a dark one such as blue stays visible.
HISTOGRAM_CURVE_FILL_ALPHA_DARK = 130
HISTOGRAM_CURVE_FILL_ALPHA_LIGHT = 70
HISTOGRAM_CONTRAST_LINE_COLOR = WIDGET_TEXT_SECONDARY_COLOR
# Over the intensities outside the contrast limits, which the image shows clipped, the panel's
# own color fades the histogram and leaves the background as it is.
HISTOGRAM_CLIPPED_SHADE_COLOR = HISTOGRAM_PLOT_PANEL_COLOR
HISTOGRAM_CLIPPED_SHADE_ALPHA = 165
HISTOGRAM_PERCENTILE_LINE_COLOR = WIDGET_WARNING_TEXT_COLOR
# The caption above the plot that names its count axis, such as "Count, log scale".
HISTOGRAM_CAPTION_STYLESHEET = (
    f"QLabel {{ color: {HISTOGRAM_TICK_TEXT_COLOR}; background: transparent; padding: 0px; }}"
)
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
# The hint over the plot after a plain scroll, which says how to zoom: nearly opaque, over the histogram.
HISTOGRAM_ZOOM_HINT_STYLESHEET = (
    "QLabel {"
    f"background-color: {_rgba(WIDGET_SURFACE_COLOR, 235)}; "
    f"border: 1px solid {WIDGET_BORDER_STRONG_COLOR}; "
    "border-radius: 8px; "
    f"color: {WIDGET_TEXT_COLOR}; "
    "font-weight: 500; "
    "padding: 6px 12px;}"
)
