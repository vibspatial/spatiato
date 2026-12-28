from __future__ import annotations

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
# Single source of truth for the logo; the README links to this file too.
LOGO_PATH = PACKAGE_ROOT / "_static" / "logo.svg"
# The arrow of a combo box. A style sheet loads an image only from a path, so
# the chevron is a file; its stroke is `WIDGET_TEXT_MUTED_COLOR`.
COMBO_ARROW_PATH = PACKAGE_ROOT / "_static" / "chevron_down.svg"


def get_logo_path() -> Path:
    return LOGO_PATH


def get_combo_arrow_path() -> Path:
    return COMBO_ARROW_PATH
