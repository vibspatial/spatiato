"""Formatting of the text that Spatiato's widgets show: tooltips, feedback and identifiers."""

from __future__ import annotations

import re
from html import escape

from spatiato.widgets.common.theme import TOOLTIP_TEXT_COLOR

_INLINE_BACKTICK_RE = re.compile(r"`([^`]+)`")


def format_tooltip(message: str) -> str:
    message = format_feedback_text(message)
    escaped_message = (
        escape(message).replace("_", "_&#8203;").replace("/", "/&#8203;").replace("-", "-&#8203;").replace("\n", "<br>")
    )
    return f"<qt><div style='color: {TOOLTIP_TEXT_COLOR}; max-width: 360px;'>{escaped_message}</div></qt>"


def format_feedback_text(message: str) -> str:
    """Return text with napari-friendly inline identifier styling."""
    return _INLINE_BACKTICK_RE.sub(r'"\1"', message)


def format_feedback_identifier(name: str, *, max_length: int = 56) -> tuple[str, bool]:
    """Return a visible identifier and whether it was shortened."""
    if max_length < 4:
        raise ValueError("`max_length` must be at least 4.")
    if len(name) <= max_length:
        return name, False

    head_length = min(32, max_length - 4)
    tail_length = max_length - head_length - 1
    return f"{name[:head_length]}…{name[-tail_length:]}", True
