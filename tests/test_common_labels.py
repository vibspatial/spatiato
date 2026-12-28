import pytest
from napari.qt import get_stylesheet
from qtpy.QtCore import QPoint
from qtpy.QtWidgets import QFormLayout, QLabel, QLineEdit, QVBoxLayout, QWidget

from spatiato.widgets.common.labels import align_form_label_widths, create_form_label, create_section_heading
from spatiato.widgets.common.root_style import TEXT_SIZE_PROPERTY, apply_widget_root_style
from spatiato.widgets.common.stylesheets import SECTION_HEADING_STYLESHEET
from spatiato.widgets.common.theme import WIDGET_BORDER_COLOR, WIDGET_TEXT_COLOR, WIDGET_TEXT_MUTED_COLOR


class _TwoForms(QWidget):
    """A page of two forms above each other.

    The second form is in a widget of its own, as the form of a tool is, and
    has a row that starts hidden.
    """

    def __init__(self) -> None:
        super().__init__()
        apply_widget_root_style(self)
        layout = QVBoxLayout(self)
        self.first_form = QFormLayout()
        self.first_field = QLineEdit()
        self.first_form.addRow(create_form_label("Name"), self.first_field)
        layout.addLayout(self.first_form)
        heading = create_section_heading("Section")
        heading.setObjectName("section_heading")
        layout.addWidget(heading)
        section = QWidget()
        self.second_form = QFormLayout(section)
        self.second_form.setContentsMargins(0, 0, 0, 0)
        self.second_field = QLineEdit()
        self.second_form.addRow(create_form_label("Table"), self.second_field)
        self.hidden_label = create_form_label("A much longer label")
        self.hidden_field = QLineEdit()
        self.second_form.addRow(self.hidden_label, self.hidden_field)
        self.hidden_label.setVisible(False)
        self.hidden_field.setVisible(False)
        layout.addWidget(section)

    def field_x(self) -> set[int]:
        fields = [self.first_field, self.second_field]
        if self.hidden_field.isVisible():
            fields.append(self.hidden_field)
        return {field.mapTo(self, QPoint(0, 0)).x() for field in fields}


def _show(qtbot, page: _TwoForms) -> None:
    qtbot.addWidget(page)
    page.resize(400, 300)
    with qtbot.waitExposed(page):
        page.show()


def test_section_heading_is_a_title_on_a_line_across_the_form(qtbot) -> None:
    heading = create_section_heading("Draw shapes")
    qtbot.addWidget(heading)

    assert heading.text() == "Draw shapes"
    assert heading.styleSheet() == SECTION_HEADING_STYLESHEET
    assert f"color: {WIDGET_TEXT_COLOR}" in SECTION_HEADING_STYLESHEET
    assert f"border-top: 1px solid {WIDGET_BORDER_COLOR}" in SECTION_HEADING_STYLESHEET
    # At the size of the form labels, not the small text of a subsection label.
    assert heading.property(TEXT_SIZE_PROPERTY) is None
    # It starts at the left edge of the form labels, which have no indent either.
    assert heading.indent() == 0


def test_section_heading_is_brighter_and_bolder_than_the_form_labels(qtbot) -> None:
    page = _TwoForms()
    _show(qtbot, page)
    heading = page.findChild(QLabel, "section_heading")
    assert heading is not None
    form_label = page.first_form.labelForField(page.first_field)

    assert heading.font().pointSizeF() == form_label.font().pointSizeF()
    assert heading.font().weight() > form_label.font().weight()
    assert heading.palette().color(heading.foregroundRole()).name() == WIDGET_TEXT_COLOR
    assert form_label.palette().color(form_label.foregroundRole()).name() == WIDGET_TEXT_MUTED_COLOR


def test_aligned_forms_start_their_fields_at_one_x_also_when_a_row_shows(qtbot) -> None:
    page = _TwoForms()
    align_form_label_widths(page, (page.first_form, page.second_form))
    _show(page=page, qtbot=qtbot)
    qtbot.waitUntil(lambda: len(page.field_x()) == 1)
    (field_x,) = page.field_x()
    # The hidden row's longer label sets the width, so showing it moves nothing.
    assert field_x > page.hidden_label.fontMetrics().horizontalAdvance("A much longer label")

    page.hidden_label.setVisible(True)
    page.hidden_field.setVisible(True)

    qtbot.waitUntil(lambda: page.hidden_field.mapTo(page, QPoint(0, 0)).x() == field_x)
    assert page.field_x() == {field_x}


def test_aligned_forms_measure_their_labels_again_when_napari_font_size_changes(qtbot) -> None:
    # napari's window style sheet sizes the text of a form label, as in the app.
    window = QWidget()
    window.setStyleSheet(get_stylesheet("dark", extra_variables={"font_size": "12pt"}))
    window_layout = QVBoxLayout(window)
    page = _TwoForms()
    window_layout.addWidget(page)
    align_form_label_widths(page, (page.first_form, page.second_form))
    qtbot.addWidget(window)
    window.resize(400, 300)
    with qtbot.waitExposed(window):
        window.show()
    qtbot.waitUntil(lambda: len(page.field_x()) == 1)
    (field_x,) = page.field_x()

    window.setStyleSheet(get_stylesheet("dark", extra_variables={"font_size": "20pt"}))

    qtbot.waitUntil(lambda: len(page.field_x()) == 1 and page.field_x() != {field_x})
    (larger_field_x,) = page.field_x()
    assert larger_field_x > field_x
    assert page.hidden_label.minimumWidth() == page.hidden_label.sizeHint().width()


def test_aligning_forms_without_labels_fails(qtbot) -> None:
    owner = QWidget()
    qtbot.addWidget(owner)
    form = QFormLayout(owner)
    form.addRow(QLabel("A row that spans the form"))

    with pytest.raises(ValueError, match="no labels"):
        align_form_label_widths(owner, (form,))
