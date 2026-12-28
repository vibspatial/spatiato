from qtpy.QtCore import Qt
from qtpy.QtWidgets import QFrame, QProxyStyle, QScrollArea, QScrollBar, QStyle, QWidget

from spatiato.widgets.common.scroll_area import reserve_scroll_bar_space

_PAGE_WIDTH = 300
_PAGE_HEIGHT = 400
_SHORT_CONTENT_HEIGHT = 100
_TALL_CONTENT_HEIGHT = 1000


class _ScrollBarStyle(QProxyStyle):
    """A style whose scroll bar takes room beside the content, or floats over it as on macOS."""

    def __init__(self, *, floats: bool) -> None:
        super().__init__()
        self._floats = floats

    def styleHint(self, hint, option=None, widget=None, return_data=None) -> int:
        if hint == QStyle.StyleHint.SH_ScrollBar_Transient:
            return int(self._floats)
        return super().styleHint(hint, option, widget, return_data)

    def pixelMetric(self, metric, option=None, widget=None) -> int:
        # A floating scroll bar overlaps the content by its whole width, as macOS's does.
        if metric == QStyle.PixelMetric.PM_ScrollView_ScrollBarOverlap and self._floats:
            assert isinstance(widget, QScrollBar)
            return widget.sizeHint().width()
        return super().pixelMetric(metric, option, widget)


def _make_page(qtbot) -> tuple[QScrollArea, QWidget]:
    """Return a page scroll area, set up as the dock widgets set theirs up, and its content."""
    scroll_area = QScrollArea()
    qtbot.addWidget(scroll_area)
    scroll_area.setWidgetResizable(True)
    scroll_area.setFrameShape(QFrame.Shape.NoFrame)
    scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    content = QWidget()
    content.setMinimumHeight(_SHORT_CONTENT_HEIGHT)
    scroll_area.setWidget(content)
    reserve_scroll_bar_space(scroll_area)
    return scroll_area, content


def _set_scroll_bar_style(scroll_bar: QScrollBar, *, floats: bool) -> None:
    style = _ScrollBarStyle(floats=floats)
    # A widget does not own its style: the scroll bar keeps it alive.
    style.setParent(scroll_bar)
    scroll_bar.setStyle(style)


def _show_page(qtbot, scroll_area: QScrollArea) -> None:
    scroll_area.resize(_PAGE_WIDTH, _PAGE_HEIGHT)
    with qtbot.waitExposed(scroll_area):
        scroll_area.show()


def _set_content_height(qtbot, scroll_area: QScrollArea, content: QWidget, height: int) -> None:
    content.setMinimumHeight(height)
    scrolls = height > _PAGE_HEIGHT
    qtbot.waitUntil(lambda: scroll_area.verticalScrollBar().isVisible() == scrolls)


def test_page_content_keeps_its_width_when_the_scroll_bar_comes_and_goes(qtbot) -> None:
    scroll_area, content = _make_page(qtbot)
    scroll_bar = scroll_area.verticalScrollBar()
    _set_scroll_bar_style(scroll_bar, floats=False)
    _show_page(qtbot, scroll_area)
    narrow_width = _PAGE_WIDTH - scroll_bar.sizeHint().width()

    # Short content: no scroll bar, and its width stays free.
    assert not scroll_bar.isVisible()
    assert content.width() == narrow_width

    _set_content_height(qtbot, scroll_area, content, _TALL_CONTENT_HEIGHT)

    assert content.width() == narrow_width

    _set_content_height(qtbot, scroll_area, content, _SHORT_CONTENT_HEIGHT)

    assert content.width() == narrow_width


def test_page_reserves_nothing_for_a_scroll_bar_that_floats_over_the_content(qtbot) -> None:
    scroll_area, content = _make_page(qtbot)
    _set_scroll_bar_style(scroll_area.verticalScrollBar(), floats=True)
    _show_page(qtbot, scroll_area)

    assert content.width() == _PAGE_WIDTH

    _set_content_height(qtbot, scroll_area, content, _TALL_CONTENT_HEIGHT)

    assert content.width() == _PAGE_WIDTH


def test_page_follows_a_scroll_bar_style_set_after_it_was_built(qtbot) -> None:
    # napari's style sheet, which decides whether the scroll bar floats, reaches a dock widget
    # only once it is docked.
    scroll_area, content = _make_page(qtbot)
    scroll_bar = scroll_area.verticalScrollBar()
    _set_scroll_bar_style(scroll_bar, floats=True)
    _show_page(qtbot, scroll_area)
    assert content.width() == _PAGE_WIDTH

    _set_scroll_bar_style(scroll_bar, floats=False)

    qtbot.waitUntil(lambda: content.width() == _PAGE_WIDTH - scroll_bar.sizeHint().width())
