"""The status card: a titled message in a colored box, in a label."""

from __future__ import annotations

from html import escape
from typing import Literal, cast

from qtpy.QtWidgets import QLabel

from spatiato.widgets.common.text import format_feedback_text, format_tooltip
from spatiato.widgets.common.theme import (
    WIDGET_SUCCESS_COLOR,
    WIDGET_WARNING_BACKGROUND_COLOR,
    WIDGET_WARNING_BORDER_COLOR,
    WIDGET_WARNING_TEXT_COLOR,
)

StatusCardKind = Literal["info", "warning", "success", "error"]
STATUS_CARD_KINDS: tuple[StatusCardKind, ...] = ("info", "warning", "success", "error")
STATUS_CARD_PALETTE: dict[StatusCardKind, dict[str, str]] = {
    "info": {"text": "#9ecbff", "border": "#5f8fd9", "background": "#28384f"},
    "warning": {
        "text": WIDGET_WARNING_TEXT_COLOR,
        "border": WIDGET_WARNING_BORDER_COLOR,
        "background": WIDGET_WARNING_BACKGROUND_COLOR,
    },
    "success": {"text": "#8ee6a6", "border": WIDGET_SUCCESS_COLOR, "background": "#253b30"},
    "error": {"text": "#ff9aa2", "border": "#e06c75", "background": "#4a2b31"},
}


def validate_status_card_kind(kind: str) -> StatusCardKind:
    """Return a validated status-card kind, or fail loudly for invalid input."""
    if kind not in STATUS_CARD_KINDS:
        allowed_kinds = ", ".join(repr(allowed_kind) for allowed_kind in STATUS_CARD_KINDS)
        raise ValueError(f"Invalid status card kind {kind!r}. Expected one of: {allowed_kinds}.")

    return cast(StatusCardKind, kind)


def set_status_card(
    label: QLabel,
    *,
    title: str,
    lines: list[str],
    kind: StatusCardKind,
    tooltip_message: str | None = None,
) -> None:
    """Render a compact titled status card into a QLabel."""
    palette = STATUS_CARD_PALETTE.get(kind, STATUS_CARD_PALETTE["info"])
    formatted_lines = "<br>".join(f"<span>{escape(format_feedback_text(line), quote=False)}</span>" for line in lines)
    label.setText(
        "<div>"
        # `small` is relative to the label's font, which napari's font size sets.
        f"<span style='font-size: small; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;'>"
        f"{escape(title, quote=False)}</span><br>"
        f"{formatted_lines}"
        "</div>"
    )
    label.setStyleSheet(
        "font-weight: 500; "
        f"color: {palette['text']}; "
        f"background-color: {palette['background']}; "
        f"border: 1px solid {palette['border']}; "
        "border-radius: 8px; "
        "padding: 10px 12px;"
    )
    label.setToolTip(format_tooltip(tooltip_message) if tooltip_message else "")
    label.setVisible(bool(lines))
