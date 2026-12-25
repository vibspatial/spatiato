"""The style sheets that Spatiato's widgets share: buttons, checkboxes, input fields, popups, labels and list boxes."""

from spatiato._resources import get_combo_arrow_path
from spatiato.widgets.common.theme import (
    WIDGET_ACCENT_BORDER_COLOR,
    WIDGET_ACCENT_COLOR,
    WIDGET_ACCENT_HOVER_COLOR,
    WIDGET_ACCENT_PRESSED_COLOR,
    WIDGET_BORDER_COLOR,
    WIDGET_BORDER_STRONG_COLOR,
    WIDGET_DISABLED_BORDER_COLOR,
    WIDGET_DISABLED_TEXT_COLOR,
    WIDGET_PANEL_COLOR,
    WIDGET_PANEL_MUTED_COLOR,
    WIDGET_PANEL_SUBTLE_COLOR,
    WIDGET_PRESSED_COLOR,
    WIDGET_PRIMARY_BUTTON_TEXT_COLOR,
    WIDGET_SELECTION_COLOR,
    WIDGET_SUCCESS_COLOR,
    WIDGET_SUCCESS_HOVER_COLOR,
    WIDGET_TEXT_COLOR,
    WIDGET_TEXT_MUTED_COLOR,
    WIDGET_WARNING_BACKGROUND_COLOR,
    WIDGET_WARNING_BORDER_COLOR,
    WIDGET_WARNING_HOVER_COLOR,
    WIDGET_WARNING_TEXT_COLOR,
)

# A form label has the regular weight, so that only headings are semibold. Its
# muted color, not its weight, sets it apart from the value in its field.
FORM_LABEL_STYLESHEET = (
    f"color: {WIDGET_TEXT_MUTED_COLOR}; font-weight: 400; padding-top: 6px; background: transparent;"
)
# The heading of a section of a form, such as Annotation's "Draw shapes": a
# semibold title in the text color, at the size of the form labels, on a line
# across the form. It stands above the muted form labels, and the line marks
# where the section starts, also on a page without cards.
SECTION_HEADING_STYLESHEET = (
    f"color: {WIDGET_TEXT_COLOR}; font-weight: 600; background: transparent; "
    f"margin-top: 8px; border-top: 1px solid {WIDGET_BORDER_COLOR}; padding-top: 12px;"
)
# A small heading over a list, such as the count of loaded layers. Give the
# label `set_small_text(...)` too: the type scale sets its size.
SUBSECTION_LABEL_STYLESHEET = f"color: {WIDGET_TEXT_MUTED_COLOR}; font-weight: 600;"
# A button on the line of a small heading, such as "Remove all": flat until
# hovered, in the heading's font, so that the line reads as one. Give the
# button `set_small_text(...)` too.
SUBSECTION_BUTTON_STYLESHEET = (
    "QPushButton { background: transparent; border: 0px; border-radius: 4px; padding: 2px 6px; "
    f"color: {WIDGET_TEXT_MUTED_COLOR}; font-weight: 600; }}"
    f"QPushButton:hover {{ background-color: {WIDGET_PANEL_MUTED_COLOR}; color: {WIDGET_TEXT_COLOR}; }}"
    f"QPushButton:disabled {{ color: {WIDGET_DISABLED_TEXT_COLOR}; }}"
)
# The rounded box that holds the rows of a list, such as the elements of a
# Viewer section. The box sets this dynamic property to true, and also the
# `WA_StyledBackground` attribute, without which a plain `QWidget` paints no
# style sheet background.
LIST_BOX_PROPERTY = "spatiatoListBox"
LIST_BOX_STYLESHEET = (
    f"QWidget[{LIST_BOX_PROPERTY}='true'] {{"
    f"background-color: {WIDGET_PANEL_SUBTLE_COLOR}; "
    f"border: 1px solid {WIDGET_BORDER_COLOR}; "
    "border-radius: 8px;}"
)
ACTION_BUTTON_STYLESHEET = (
    "QPushButton {"
    f"background-color: {WIDGET_PANEL_COLOR}; "
    f"border: 1px solid {WIDGET_BORDER_COLOR}; "
    "border-radius: 8px; "
    f"color: {WIDGET_TEXT_COLOR}; "
    "font-weight: 600; "
    "padding: 4px 10px; "
    # The minimum height is that of the content: with the padding and the
    # border, a button is about as tall as a combo box or a line edit.
    "min-height: 20px;}"
    f"QPushButton:hover {{ background-color: {WIDGET_PANEL_MUTED_COLOR}; border-color: {WIDGET_BORDER_STRONG_COLOR}; }}"
    f"QPushButton:pressed {{ background-color: {WIDGET_PRESSED_COLOR}; border-color: {WIDGET_BORDER_STRONG_COLOR}; }}"
    f"QPushButton:disabled {{ background-color: {WIDGET_PANEL_SUBTLE_COLOR}; "
    f"border-color: {WIDGET_DISABLED_BORDER_COLOR}; color: {WIDGET_DISABLED_TEXT_COLOR}; }}"
)
# The main action of a widget, such as Calculate or Train classifier: filled with
# the accent once it can run. A widget has one. Disabled, it looks like any other
# disabled action, so that the accent also says the action is ready.
MAIN_ACTION_BUTTON_STYLESHEET = (
    "QPushButton {"
    f"background-color: {WIDGET_ACCENT_COLOR}; "
    f"border: 1px solid {WIDGET_ACCENT_COLOR}; "
    "border-radius: 8px; "
    f"color: {WIDGET_TEXT_COLOR}; "
    "font-weight: 600; "
    "padding: 4px 10px; "
    "min-height: 20px;}"
    f"QPushButton:hover {{ background-color: {WIDGET_ACCENT_HOVER_COLOR}; border-color: {WIDGET_ACCENT_BORDER_COLOR}; }}"
    f"QPushButton:pressed {{ background-color: {WIDGET_ACCENT_PRESSED_COLOR}; "
    f"border-color: {WIDGET_ACCENT_PRESSED_COLOR}; }}"
    f"QPushButton:disabled {{ background-color: {WIDGET_PANEL_SUBTLE_COLOR}; "
    f"border-color: {WIDGET_DISABLED_BORDER_COLOR}; color: {WIDGET_DISABLED_TEXT_COLOR}; }}"
)
CHECKBOX_STYLESHEET = (
    "QCheckBox {"
    f"color: {WIDGET_TEXT_COLOR}; "
    "font-weight: 500; "
    "spacing: 8px; "
    "background: transparent;}"
    f"QCheckBox:disabled {{ color: {WIDGET_DISABLED_TEXT_COLOR}; }}"
    "QCheckBox::indicator {"
    "width: 16px; "
    "height: 16px; "
    "border-radius: 4px; "
    f"border: 1px solid {WIDGET_BORDER_COLOR}; "
    f"background-color: {WIDGET_PANEL_COLOR};}}"
    f"QCheckBox::indicator:hover {{ border-color: {WIDGET_ACCENT_BORDER_COLOR}; }}"
    "QCheckBox::indicator:checked {"
    f"border-color: {WIDGET_ACCENT_COLOR}; "
    f"background-color: {WIDGET_ACCENT_COLOR};}}"
    "QCheckBox::indicator:disabled {"
    f"border-color: {WIDGET_DISABLED_BORDER_COLOR}; "
    f"background-color: {WIDGET_PANEL_MUTED_COLOR};}}"
)
COMPLETER_POPUP_STYLESHEET = (
    "QAbstractItemView {"
    f"background-color: {WIDGET_PANEL_COLOR}; "
    f"border: 1px solid {WIDGET_BORDER_COLOR}; "
    f"color: {WIDGET_TEXT_COLOR}; "
    f"selection-background-color: {WIDGET_SELECTION_COLOR}; "
    f"selection-color: {WIDGET_TEXT_COLOR}; "
    "outline: 0px;}"
    "QAbstractItemView::item { padding: 4px 8px; }"
)
PRIMARY_BUTTON_STYLESHEET = (
    "QPushButton {"
    f"background-color: {WIDGET_SUCCESS_COLOR}; "
    f"color: {WIDGET_PRIMARY_BUTTON_TEXT_COLOR}; "
    f"border: 1px solid {WIDGET_SUCCESS_COLOR}; "
    "border-radius: 6px; "
    "padding: 7px 14px; "
    "font-weight: 600;}"
    f"QPushButton:hover {{ background-color: {WIDGET_SUCCESS_HOVER_COLOR}; border-color: {WIDGET_SUCCESS_HOVER_COLOR}; }}"
)
WARNING_BUTTON_STYLESHEET = (
    "QPushButton {"
    f"background-color: {WIDGET_WARNING_BACKGROUND_COLOR}; "
    f"color: {WIDGET_WARNING_TEXT_COLOR}; "
    f"border: 1px solid {WIDGET_WARNING_BORDER_COLOR}; "
    "border-radius: 6px; "
    "padding: 7px 14px; "
    "font-weight: 600;}"
    f"QPushButton:hover {{ background-color: {WIDGET_WARNING_HOVER_COLOR}; }}"
)
SECONDARY_BUTTON_STYLESHEET = (
    "QPushButton {"
    f"background-color: {WIDGET_PANEL_COLOR}; "
    f"color: {WIDGET_TEXT_COLOR}; "
    f"border: 1px solid {WIDGET_BORDER_COLOR}; "
    "border-radius: 6px; "
    "padding: 7px 14px;}"
    f"QPushButton:hover {{ background-color: {WIDGET_PANEL_MUTED_COLOR}; }}"
)


# The drop-down area at the right of a combo box, and the chevron in it.
INPUT_DROP_DOWN_WIDTH = 24
INPUT_DROP_DOWN_ARROW_SIZE = 12


def build_input_control_stylesheet(control_selector: str) -> str:
    selectors = [selector.strip() for selector in control_selector.split(",")]
    disabled_selector = ", ".join(f"{selector}:disabled" for selector in selectors)
    focus_selector = ", ".join(f"{selector}:focus" for selector in selectors)

    return (
        f"{control_selector} {{"
        f"background-color: {WIDGET_PANEL_COLOR}; "
        f"border: 1px solid {WIDGET_BORDER_COLOR}; "
        "border-radius: 8px; "
        f"color: {WIDGET_TEXT_COLOR}; "
        "padding: 4px 10px; "
        "min-height: 20px;}"
        f"{disabled_selector} {{"
        f"background-color: {WIDGET_PANEL_MUTED_COLOR}; "
        f"border-color: {WIDGET_DISABLED_BORDER_COLOR}; "
        f"color: {WIDGET_DISABLED_TEXT_COLOR};}}"
        f"{focus_selector} {{"
        f"border-color: {WIDGET_ACCENT_COLOR}; "
        f"background-color: {WIDGET_PANEL_COLOR};}}"
        f"QComboBox {{ padding-right: {INPUT_DROP_DOWN_WIDTH}px; }}"
        "QComboBox::drop-down {"
        "subcontrol-origin: padding; "
        "subcontrol-position: top right; "
        f"width: {INPUT_DROP_DOWN_WIDTH}px; "
        "border: 0px; "
        "background: transparent;}"
        # A thin chevron, as on the disclosure toggles, instead of napari's solid triangle.
        f'QComboBox::down-arrow {{ image: url("{get_combo_arrow_path().as_posix()}"); '
        f"width: {INPUT_DROP_DOWN_ARROW_SIZE}px; height: {INPUT_DROP_DOWN_ARROW_SIZE}px; }}"
    )


# A line edit that reads as a combo box: room at the right for the chevron it
# paints, and its text where a combo box has its text. QLineEdit keeps 2 pixels
# on each side of its text, so its left padding is 2 pixels less than 10.
SEARCHABLE_CHOICE_INPUT_STYLESHEET = build_input_control_stylesheet("QLineEdit") + (
    f"QLineEdit {{ padding-left: 8px; padding-right: {INPUT_DROP_DOWN_WIDTH}px; }}"
)
