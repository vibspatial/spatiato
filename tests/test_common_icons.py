from spatiato._resources import get_logo_path
from spatiato.widgets.common.icons import HEADER_LOGO_WIDTH, LOGO_NAVY_COLOR, create_header_logo


def test_create_header_logo_shows_packaged_logo_at_header_width(qtbot) -> None:
    assert get_logo_path().is_file()

    logo_label = create_header_logo("test_header_logo")
    qtbot.addWidget(logo_label)

    pixmap = logo_label.pixmap()
    assert logo_label.objectName() == "test_header_logo"
    assert pixmap is not None and not pixmap.isNull()
    assert round(pixmap.width() / pixmap.devicePixelRatio()) == HEADER_LOGO_WIDTH


def test_logo_svg_uses_navy_that_header_logo_recolors() -> None:
    # If the logo's navy changes, the header would silently draw it unreadable on the dark widget surface.
    assert LOGO_NAVY_COLOR in get_logo_path().read_text(encoding="utf-8")
