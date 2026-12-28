from __future__ import annotations

import pytest
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QApplication, QFormLayout, QWidget

from spatiato.widgets.common.choice_list import SearchableChoiceList
from spatiato.widgets.common.labels import create_form_label

_CHANNELS = ("DAPI", "CD3", "CD8")


class _Page(QWidget):
    """A form that lays a list out as an owner does, and records what the list emits.

    The field is next to its label, the list across the form under it. A test
    keeps the page: pytest-qt holds widgets weakly, and the page owns the list.
    """

    def __init__(self, choice_list: SearchableChoiceList) -> None:
        super().__init__()
        self.choice_list = choice_list
        form = QFormLayout(self)
        form.addRow(create_form_label("Channels"), choice_list.search_field)
        form.addRow(choice_list)
        self.emitted: list[tuple[tuple[str, ...], str | None]] = []
        choice_list.changed.connect(self._record)

    def _record(self, values: tuple[str, ...], selected: str | None) -> None:
        self.emitted.append((values, selected))


def _page(
    qtbot,
    choices: tuple[str, ...] = _CHANNELS,
    *,
    values: tuple[str, ...] = (),
    selectable: bool = False,
    selected: str | None = None,
    empty_placeholder_text: str | None = None,
    show: bool = False,
) -> _Page:
    choice_list = SearchableChoiceList(
        noun="channels",
        placeholder_text="Search and add channels",
        empty_placeholder_text=empty_placeholder_text,
        selectable=selectable,
    )
    choice_list.set_choices(choices, values=values, selected=selected)
    page = _Page(choice_list)
    qtbot.addWidget(page)
    if show:
        with qtbot.waitExposed(page):
            page.show()
    return page


def _offered(choice_list: SearchableChoiceList) -> list[str]:
    return choice_list.search_field.completer().model().stringList()


def _row_names(choice_list: SearchableChoiceList) -> list[str]:
    return [row.name_label.full_text() for row in choice_list.rows]


def _type_and_return(choice_list: SearchableChoiceList, text: str) -> None:
    choice_list.search_field.setText(text)
    choice_list.search_field.returnPressed.emit()


def _click(qtbot, choice_list: SearchableChoiceList, value: str) -> None:
    row = choice_list.row_for(value)
    qtbot.mouseClick(row, Qt.MouseButton.LeftButton, pos=row.name_label.geometry().center())


def test_choice_list_set_from_code_shows_the_values_in_the_order_of_the_choices_and_emits_nothing(qtbot) -> None:
    page = _page(qtbot, values=("CD8", "DAPI"))
    choice_list = page.choice_list

    assert choice_list.choices() == _CHANNELS
    assert choice_list.values() == ("DAPI", "CD8")
    assert _row_names(choice_list) == ["DAPI", "CD8"]
    assert _offered(choice_list) == ["CD3"]
    assert choice_list.count_label.full_text() == "2 of 3 channels"

    choice_list.set_values(("CD3",))
    choice_list.set_choices(("CD3", "CD4"), values=("CD3", "CD4"))

    assert choice_list.values() == ("CD3", "CD4")
    assert page.emitted == []


def test_choice_list_rejects_values_outside_the_choices_and_duplicates(qtbot) -> None:
    page = _page(qtbot)
    choice_list = page.choice_list

    with pytest.raises(ValueError, match="must be unique"):
        choice_list.set_choices(("DAPI", "DAPI"), values=())
    with pytest.raises(ValueError, match="must be unique"):
        choice_list.set_values(("DAPI", "DAPI"))
    with pytest.raises(ValueError, match="not one of the choices"):
        choice_list.set_values(("CD4",))
    with pytest.raises(ValueError, match="not one of the added choices"):
        choice_list.set_detail("DAPI", "detail")
    with pytest.raises(ValueError, match="has no selection"):
        choice_list.set_values(("DAPI",), selected="DAPI")
    with pytest.raises(ValueError, match="has no selection"):
        choice_list.set_selected_value(None)

    assert choice_list.values() == ()


def test_choice_list_adds_a_picked_choice_and_offers_the_others_again(qtbot) -> None:
    page = _page(qtbot, values=("CD8",))
    choice_list = page.choice_list
    field = choice_list.search_field
    field.setText("da")

    field.completer().activated[str].emit("DAPI")

    assert choice_list.values() == ("DAPI", "CD8")
    assert page.emitted == [(("DAPI", "CD8"), None)]
    assert _offered(choice_list) == ["CD3"]
    assert field.text() == ""

    # Match Cocoa Qt's write of the picked choice after the activated slots return.
    field.setText("DAPI")
    field._completion_clear_timer.timeout.emit()

    assert field.text() == ""


def test_choice_list_keeps_its_list_closed_after_a_pick_until_a_click(qtbot) -> None:
    page = _page(qtbot, show=True)
    choice_list = page.choice_list
    field = choice_list.search_field
    popup = field.completer().popup()
    with qtbot.waitActive(page):
        page.activateWindow()
    qtbot.mouseClick(field, Qt.MouseButton.LeftButton)

    assert popup.isVisible()

    cd3_center = popup.visualRect(popup.model().index(1, 0)).center()
    qtbot.mouseClick(popup.viewport(), Qt.MouseButton.LeftButton, pos=cd3_center)
    # The focus comes back to the field after the list closes.
    qtbot.wait(50)

    # The list stays closed, so that it does not cover the row just added.
    assert choice_list.values() == ("CD3",)
    assert not popup.isVisible()

    qtbot.mouseClick(field, Qt.MouseButton.LeftButton)

    assert popup.isVisible()
    assert popup.model().rowCount() == 2


@pytest.mark.parametrize(
    ("typed_text", "expected_values"),
    [("cd3", ("CD3",)), ("  DAPI ", ("DAPI",)), ("8", ("CD8",))],
    ids=["other case", "spaces at the ends", "part of one choice"],
)
def test_choice_list_adds_typed_text_that_names_one_remaining_choice_on_return(
    qtbot,
    typed_text: str,
    expected_values: tuple[str, ...],
) -> None:
    page = _page(qtbot)

    _type_and_return(page.choice_list, typed_text)

    assert page.choice_list.values() == expected_values
    assert page.emitted == [(expected_values, None)]
    assert page.choice_list.search_field.text() == ""


@pytest.mark.parametrize("typed_text", ["", "CD", "CD4", "DAPI"], ids=["empty", "several", "no match", "added"])
def test_choice_list_keeps_other_typed_text_on_return(qtbot, typed_text: str) -> None:
    page = _page(qtbot, values=("DAPI",))

    _type_and_return(page.choice_list, typed_text)

    assert page.choice_list.values() == ("DAPI",)
    assert page.choice_list.search_field.text() == typed_text
    assert page.emitted == []


def test_choice_list_adds_a_choice_once_when_return_reaches_the_field_before_the_completer(qtbot) -> None:
    page = _page(qtbot)

    _type_and_return(page.choice_list, "CD3")
    page.choice_list.search_field.completer().activated[str].emit("CD3")

    assert page.choice_list.values() == ("CD3",)
    assert page.emitted == [(("CD3",), None)]


def test_choice_list_removes_a_choice_with_its_remove_button(qtbot) -> None:
    page = _page(qtbot, values=_CHANNELS)
    choice_list = page.choice_list

    choice_list.row_for("CD3").remove_button.click()

    assert choice_list.values() == ("DAPI", "CD8")
    assert _row_names(choice_list) == ["DAPI", "CD8"]
    assert _offered(choice_list) == ["CD3"]
    assert page.emitted == [(("DAPI", "CD8"), None)]


def test_choice_list_keeps_the_focus_and_every_list_closed_when_its_last_row_is_removed(qtbot) -> None:
    channels = SearchableChoiceList(noun="channels", placeholder_text="Search and add channels")
    channels.set_choices(_CHANNELS, values=())
    features = SearchableChoiceList(noun="features", placeholder_text="Search and add features")
    features.set_choices(("area", "perimeter"), values=())
    page = QWidget()
    form = QFormLayout(page)
    form.addRow(create_form_label("Channels"), channels.search_field)
    form.addRow(channels)
    form.addRow(create_form_label("Features"), features.search_field)
    form.addRow(features)
    qtbot.addWidget(page)
    with qtbot.waitActive(page):
        page.show()
        page.activateWindow()
    channels.search_field.setFocus()
    _type_and_return(channels, "DAPI")

    qtbot.mouseClick(channels.row_for("DAPI").remove_button, Qt.MouseButton.LeftButton)

    # The list box hides with its last row. Had the click put the focus in it,
    # Qt would move the focus on as if Tab were pressed, and open a field's list.
    assert channels.values() == ()
    assert not channels.list_box.isVisible()
    assert QApplication.focusWidget() is channels.search_field
    assert not channels.search_field.completer().popup().isVisible()
    assert not features.search_field.completer().popup().isVisible()


def test_choice_list_shows_add_all_while_choices_are_left_and_remove_all_while_some_are_added(qtbot) -> None:
    page = _page(qtbot, show=True)
    choice_list = page.choice_list

    assert choice_list.count_label.full_text() == "No channels added"
    assert choice_list.add_all_button.isVisible()
    assert not choice_list.remove_all_button.isVisible()
    assert not choice_list.list_box.isVisible()

    choice_list.add_all_button.click()

    assert choice_list.values() == _CHANNELS
    assert choice_list.count_label.full_text() == "3 of 3 channels"
    assert not choice_list.add_all_button.isVisible()
    assert choice_list.remove_all_button.isVisible()
    assert choice_list.list_box.isVisible()

    choice_list.remove_all_button.click()

    assert choice_list.values() == ()
    assert page.emitted == [(_CHANNELS, None), ((), None)]


def test_choice_list_ends_its_count_with_the_note(qtbot) -> None:
    page = _page(qtbot, values=("DAPI",))
    choice_list = page.choice_list

    choice_list.set_count_note("1 to complete")

    assert choice_list.count_label.full_text() == "1 of 3 channels · 1 to complete"

    choice_list.set_count_note(None)

    assert choice_list.count_label.full_text() == "1 of 3 channels"


def test_choice_list_field_says_when_it_has_nothing_to_offer(qtbot) -> None:
    page = _page(qtbot, (), empty_placeholder_text="Choose an image first")
    choice_list = page.choice_list
    field = choice_list.search_field

    assert field.placeholderText() == "Choose an image first"

    choice_list.set_choices(_CHANNELS, values=("DAPI",))

    assert field.placeholderText() == "Search and add channels"

    choice_list.set_values(_CHANNELS)

    assert field.placeholderText() == "All channels added"


def test_choice_list_field_says_the_empty_text_its_owner_sets(qtbot) -> None:
    page = _page(qtbot, _CHANNELS, empty_placeholder_text="Choose an image first")
    choice_list = page.choice_list
    field = choice_list.search_field

    # The empty text waits while the list has choices.
    choice_list.set_empty_placeholder_text("No channels to add")

    assert field.placeholderText() == "Search and add channels"

    choice_list.set_choices((), values=())

    assert field.placeholderText() == "No channels to add"

    choice_list.set_empty_placeholder_text("Choose an image first")

    assert field.placeholderText() == "Choose an image first"


def test_choice_list_shows_eight_rows_and_scrolls_the_others(qtbot) -> None:
    choices = tuple(f"channel_{index:02d}" for index in range(12))
    page = _page(qtbot, choices, values=choices[:3], show=True)
    choice_list = page.choice_list
    row_height = choice_list.rows[0].sizeHint().height()
    spacing = 1

    assert choice_list.scroll_area.height() == 3 * row_height + 2 * spacing

    choice_list.set_values(choices)
    qtbot.waitUntil(lambda: choice_list.scroll_area.height() == 8 * row_height + 7 * spacing)

    assert choice_list.scroll_area.verticalScrollBar().maximum() > 0


def test_choice_list_shows_whole_names_in_rows_with_room(qtbot) -> None:
    choices = ("DAPI", "mean", "eccentricity", "illuminated_CD45RO")
    page = _page(qtbot, choices, values=choices)
    page.choice_list.set_detail("DAPI", "nuclei · cells")
    page.resize(430, page.sizeHint().height())
    with qtbot.waitExposed(page):
        page.show()

    shown_names = [row.name_label.text() for row in page.choice_list.rows]

    assert shown_names == list(choices)


def test_choice_list_details_follow_their_choice(qtbot) -> None:
    page = _page(qtbot, values=("DAPI", "CD3"))
    choice_list = page.choice_list

    choice_list.set_detail("DAPI", "nuclei")
    choice_list.set_detail("CD3", "Choose a labels element", next_step=True)

    assert choice_list.row_for("DAPI").detail == "nuclei"
    assert not choice_list.row_for("DAPI").detail_is_next_step
    assert choice_list.row_for("CD3").detail_is_next_step

    choice_list.row_for("DAPI").remove_button.click()
    choice_list.set_values(("DAPI", "CD3"))

    assert choice_list.row_for("DAPI").detail is None
    assert choice_list.row_for("CD3").detail == "Choose a labels element"


def test_choice_list_without_selection_ignores_a_click_on_a_row(qtbot) -> None:
    page = _page(qtbot, values=("DAPI",), show=True)

    _click(qtbot, page.choice_list, "DAPI")

    assert page.choice_list.selected_value() is None
    assert not page.choice_list.row_for("DAPI").is_selected
    assert page.emitted == []


def test_choice_list_selects_a_clicked_row(qtbot) -> None:
    page = _page(qtbot, values=("DAPI", "CD3"), selectable=True, selected="DAPI", show=True)
    choice_list = page.choice_list

    _click(qtbot, choice_list, "CD3")

    assert choice_list.selected_value() == "CD3"
    assert choice_list.row_for("CD3").is_selected
    assert not choice_list.row_for("DAPI").is_selected
    # Only the selection changed; the values are the same.
    assert page.emitted == [(("DAPI", "CD3"), "CD3")]


def test_choice_list_selects_a_choice_the_user_adds(qtbot) -> None:
    page = _page(qtbot, values=("DAPI",), selectable=True, selected="DAPI")

    _type_and_return(page.choice_list, "CD8")

    assert page.choice_list.selected_value() == "CD8"
    # One signal for the values and the selection, which changed together.
    assert page.emitted == [(("DAPI", "CD8"), "CD8")]


@pytest.mark.parametrize(
    ("removed", "expected_values", "expected_selection"),
    [("CD3", ("DAPI", "CD8"), "CD8"), ("CD8", ("DAPI", "CD3"), "CD3")],
    ids=["the next row", "the row before the last row"],
)
def test_choice_list_selects_a_neighbour_when_the_selected_choice_is_removed(
    qtbot,
    removed: str,
    expected_values: tuple[str, ...],
    expected_selection: str,
) -> None:
    page = _page(qtbot, values=_CHANNELS, selectable=True, selected=removed)

    page.choice_list.row_for(removed).remove_button.click()

    assert page.choice_list.selected_value() == expected_selection
    assert page.emitted == [(expected_values, expected_selection)]


def test_choice_list_keeps_the_selection_when_another_choice_is_removed(qtbot) -> None:
    page = _page(qtbot, values=_CHANNELS, selectable=True, selected="CD8")

    page.choice_list.row_for("DAPI").remove_button.click()

    assert page.choice_list.selected_value() == "CD8"
    assert page.emitted == [(("CD3", "CD8"), "CD8")]


def test_choice_list_add_all_keeps_the_selection_or_selects_the_first_choice(qtbot) -> None:
    page = _page(qtbot, values=("CD3",), selectable=True, selected="CD3")
    choice_list = page.choice_list

    choice_list.add_all_button.click()

    assert choice_list.selected_value() == "CD3"

    choice_list.remove_all_button.click()

    assert choice_list.selected_value() is None

    choice_list.add_all_button.click()

    assert choice_list.selected_value() == "DAPI"
    assert page.emitted == [(_CHANNELS, "CD3"), ((), None), (_CHANNELS, "DAPI")]


def test_choice_list_keeps_the_values_a_refusing_slot_puts_back(qtbot) -> None:
    page = _page(qtbot, values=("DAPI",), selectable=True, selected="DAPI")
    choice_list = page.choice_list
    choice_list.changed.connect(lambda _values, _selected: choice_list.set_values(("DAPI",), selected="DAPI"))

    _type_and_return(choice_list, "CD3")

    assert choice_list.values() == ("DAPI",)
    assert choice_list.selected_value() == "DAPI"
    assert _row_names(choice_list) == ["DAPI"]
    # The change the slot refused, and nothing for putting the values back.
    assert page.emitted == [(("DAPI", "CD3"), "CD3")]
