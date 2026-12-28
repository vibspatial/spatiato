from qtpy.QtGui import QPixmap

from spatiato._resources import get_combo_arrow_path
from spatiato.widgets.common.stylesheets import build_input_control_stylesheet
from spatiato.widgets.common.theme import WIDGET_TEXT_MUTED_COLOR


def test_build_input_control_stylesheet_suffixes_each_selector_individually() -> None:
    stylesheet = build_input_control_stylesheet("QComboBox, QLineEdit")

    assert "QComboBox:disabled, QLineEdit:disabled" in stylesheet
    assert "QComboBox:focus, QLineEdit:focus" in stylesheet
    assert "QComboBox, QLineEdit:disabled" not in stylesheet
    assert "QComboBox, QLineEdit:focus" not in stylesheet


def test_combo_box_style_draws_the_packaged_chevron_in_the_muted_text_color(qtbot) -> None:
    arrow_path = get_combo_arrow_path()

    assert f'QComboBox::down-arrow {{ image: url("{arrow_path.as_posix()}")' in build_input_control_stylesheet(
        "QComboBox"
    )
    # A style sheet that cannot load the image draws no arrow at all.
    assert not QPixmap(str(arrow_path)).isNull()
    # The chevron is a file, so the style sheet's colors do not reach it.
    assert WIDGET_TEXT_MUTED_COLOR in arrow_path.read_text(encoding="utf-8")
