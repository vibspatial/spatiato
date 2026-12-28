"""The colors and sizes that Spatiato's widgets share."""

WIDGET_SURFACE_COLOR = "#25272c"
WIDGET_MIN_WIDTH = 390
WIDGET_PANEL_COLOR = "#30333a"
WIDGET_PANEL_MUTED_COLOR = "#3a3e47"
WIDGET_PANEL_SUBTLE_COLOR = "#2b2e34"
WIDGET_BORDER_COLOR = "#4b515d"
WIDGET_BORDER_STRONG_COLOR = "#67707f"
WIDGET_TEXT_COLOR = "#f2f4f8"
WIDGET_TEXT_MUTED_COLOR = "#aeb6c2"
WIDGET_TEXT_SECONDARY_COLOR = "#d4d9e2"
WIDGET_DISABLED_TEXT_COLOR = "#7f8794"
WIDGET_DISABLED_BORDER_COLOR = "#414651"
# The accent is the blue of napari's dark theme (its `current` color), so that
# a selection looks as it does in napari's layer list.
WIDGET_ACCENT_COLOR = "#4560c4"
# The accent at 30% over `WIDGET_PANEL_COLOR`.
WIDGET_ACCENT_SOFT_COLOR = "#364163"
# napari's `lighten(current, 20)`, the border of the focused row in napari's layer list.
WIDGET_ACCENT_BORDER_COLOR = "#6382f3"
# The accent for text, such as a text button: light enough for a contrast of at
# least 4.5:1 on the panels, which the border color does not reach.
WIDGET_ACCENT_TEXT_COLOR = "#8ea5f7"
# The accent of a hovered and of a pressed main action button: `WIDGET_TEXT_COLOR`
# keeps a contrast of at least 4.5:1 on both, which a lighter hover blue does not.
WIDGET_ACCENT_HOVER_COLOR = "#4d69cc"
WIDGET_ACCENT_PRESSED_COLOR = "#3a52a8"
WIDGET_SELECTION_COLOR = WIDGET_ACCENT_COLOR
WIDGET_PRESSED_COLOR = "#454a55"
WIDGET_SUCCESS_COLOR = "#70c98a"
WIDGET_SUCCESS_HOVER_COLOR = "#83d99b"
WIDGET_PRIMARY_BUTTON_TEXT_COLOR = "#111827"
WIDGET_WARNING_TEXT_COLOR = "#f0c36a"
WIDGET_WARNING_BACKGROUND_COLOR = "#3f3325"
WIDGET_WARNING_BORDER_COLOR = "#c99845"
WIDGET_WARNING_HOVER_COLOR = "#4f402c"
TOOLTIP_TEXT_COLOR = WIDGET_TEXT_COLOR
