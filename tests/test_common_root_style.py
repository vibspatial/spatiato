import gc
import weakref
from collections.abc import Iterator

import pytest
from napari.settings import get_settings
from napari.utils.theme import decrease, increase
from qtpy.QtCore import QObject
from qtpy.QtWidgets import QLabel, QToolButton, QWidget

from spatiato.widgets.common.root_style import apply_widget_root_style, set_small_text


@pytest.fixture
def restore_napari_font_size() -> Iterator[None]:
    """Restore napari's font size setting after a test changes it."""
    appearance = get_settings().appearance
    previous_font_size = appearance.font_size
    try:
        yield
    finally:
        appearance.font_size = previous_font_size


def _type_scale_point_sizes(font_size: int) -> tuple[float, float]:
    """Return the point sizes of a tool button's text and of small text for napari's `font_size`.

    They are one napari step above and one below `font_size`.
    """
    napari_size = f"{font_size}pt"
    body_size = float(increase(napari_size, "1").removesuffix("pt"))
    small_size = float(decrease(napari_size, "1").removesuffix("pt"))
    return body_size, small_size


def test_widget_root_style_sizes_text_from_napari_font_size_and_follows_changes(
    qtbot, restore_napari_font_size: None
) -> None:
    root = QWidget()
    qtbot.addWidget(root)
    apply_widget_root_style(root)
    tool_button = QToolButton(root)
    tool_button.setText("Labels (2)")
    small_label = QLabel("1 colored layer", root)
    small_label.setStyleSheet("color: #aeb6c2; font-weight: 600;")
    set_small_text(small_label)
    tool_button.ensurePolished()
    small_label.ensurePolished()

    appearance = get_settings().appearance
    body_size, small_size = _type_scale_point_sizes(appearance.font_size)
    assert tool_button.font().pointSizeF() == pytest.approx(body_size)
    assert small_label.font().pointSizeF() == pytest.approx(small_size)

    # Nothing in Python refers to the root's follower: the root keeps it alive.
    gc.collect()
    appearance.font_size += 4

    body_size, small_size = _type_scale_point_sizes(appearance.font_size)
    assert tool_button.font().pointSizeF() == pytest.approx(body_size)
    assert small_label.font().pointSizeF() == pytest.approx(small_size)


def test_set_small_text_restyles_a_widget_that_is_already_styled(qtbot, restore_napari_font_size: None) -> None:
    appearance = get_settings().appearance
    # A size the label's default font does not have, so that the change shows.
    appearance.font_size = 20
    root = QWidget()
    qtbot.addWidget(root)
    apply_widget_root_style(root)
    label = QLabel("2 channels", root)
    label.ensurePolished()
    _body_size, small_size = _type_scale_point_sizes(appearance.font_size)
    assert label.font().pointSizeF() != pytest.approx(small_size)

    set_small_text(label)

    assert label.font().pointSizeF() == pytest.approx(small_size)


def test_widget_root_style_stops_following_napari_font_size_once_the_root_is_deleted(
    qtbot, restore_napari_font_size: None
) -> None:
    root = QWidget()
    apply_widget_root_style(root)
    follower = root.findChild(QObject)
    assert follower is not None
    follower_ref = weakref.ref(follower)
    del follower

    with qtbot.waitSignal(root.destroyed):
        root.deleteLater()
    del root
    gc.collect()

    # napari's event held the follower weakly, so a change no longer reaches the deleted root.
    assert follower_ref() is None
    get_settings().appearance.font_size += 1
