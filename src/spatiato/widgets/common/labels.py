"""Labels that Spatiato's widgets share: the form label, the section heading, and a label that elides its text."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

from qtpy.QtCore import QEvent, QObject, Qt, QTimer
from qtpy.QtWidgets import QFormLayout, QLabel, QSizePolicy, QWidget

from spatiato.widgets.common.stylesheets import FORM_LABEL_STYLESHEET, SECTION_HEADING_STYLESHEET
from spatiato.widgets.common.text import format_tooltip


def create_form_label(text: str) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet(FORM_LABEL_STYLESHEET)
    label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
    # napari's style sheet gives a label a frame, and a label with a frame gets
    # an automatic indent of about one character. For a top-aligned label Qt
    # adds that indent to the height too, which would make every form line
    # taller than its field.
    label.setIndent(0)
    return label


def create_section_heading(text: str) -> QLabel:
    """Return the heading of a section of a form: its title on a line across the form.

    Give it a row of its own that spans the form, or the width of the page, so
    that the line does too.
    """
    heading = QLabel(text)
    heading.setStyleSheet(SECTION_HEADING_STYLESHEET)
    # Without the automatic indent of a framed label, as `create_form_label`,
    # the title starts at the left edge of the form labels below it.
    heading.setIndent(0)
    return heading


def align_form_label_widths(owner: QWidget, forms: Sequence[QFormLayout]) -> None:
    """Give the labels of `forms` one width, so that the fields of the forms start at one x."""
    _FormLabelWidthAligner(owner, forms)


class _FormLabelWidthAligner(QObject):
    """Give the labels of several forms the width of the widest of them.

    Each `QFormLayout` makes its label column as wide as its own widest label,
    so forms above each other, such as those of the sections of a widget, would
    start their fields at different x, and a form that shows and hides rows
    would move its fields. The widest label of all the forms, also of rows that
    are hidden, sets the minimum width of every label instead. The labels are
    measured again when their font changes, as it does with napari's font size.

    The aligner is a child of the owner, so it lives as long as the owner does.
    """

    def __init__(self, owner: QWidget, forms: Sequence[QFormLayout]) -> None:
        super().__init__(owner)
        self._labels = tuple(_form_labels(forms))
        if not self._labels:
            raise ValueError("The forms have no labels to align.")

        # The filter sees a font change before the label measures its new font,
        # so the labels are measured on the next turn, once for all of them.
        self._measure_timer = QTimer(self)
        self._measure_timer.setSingleShot(True)
        self._measure_timer.setInterval(0)
        self._measure_timer.timeout.connect(self._align)
        for label in self._labels:
            label.installEventFilter(self)
        self._align()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange, QEvent.Type.Polish):
            self._measure_timer.start()
        return False

    def _align(self) -> None:
        width = max(label.sizeHint().width() for label in self._labels)
        for label in self._labels:
            label.setMinimumWidth(width)


def _form_labels(forms: Sequence[QFormLayout]) -> Iterator[QWidget]:
    for form in forms:
        for row in range(form.rowCount()):
            item = form.itemAt(row, QFormLayout.ItemRole.LabelRole)
            if item is not None and item.widget() is not None:
                yield item.widget()


class _ElidedLabel(QLabel):
    """Single-line label that shows a tooltip only when the text is elided."""

    def __init__(self, text: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._full_text = text
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(0)
        self.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self._update_elided_text()

    def full_text(self) -> str:
        return self._full_text

    def set_full_text(self, text: str) -> None:
        self._full_text = text
        self._update_elided_text()

    def resizeEvent(self, event: object) -> None:
        super().resizeEvent(event)
        self._update_elided_text()

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        # The font follows napari's font size setting, so the text may fit differently.
        if event.type() == QEvent.Type.FontChange:
            self._update_elided_text()

    def _update_elided_text(self) -> None:
        available_width = max(0, self.contentsRect().width())
        elided_text = self.fontMetrics().elidedText(self._full_text, Qt.TextElideMode.ElideRight, available_width)
        super().setText(elided_text)
        self.setToolTip(format_tooltip(self._full_text) if elided_text != self._full_text else "")
