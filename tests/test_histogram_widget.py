from __future__ import annotations

from html import unescape
from types import SimpleNamespace

import numpy as np
import pytest
from _choice_input import choose
from _napari_fakes import ActiveLayerSelection, EventEmitter
from napari.components import ViewerModel
from napari.layers import Image
from napari.utils._proxies import PublicOnlyProxy
from qtpy.QtCore import QObject, Qt, Signal
from qtpy.QtWidgets import QAbstractSpinBox, QComboBox, QLabel, QSizePolicy, QWidget
from spatialdata import SpatialData

import spatiato.core.histogram as histogram_module
import spatiato.widgets.histogram.widget as histogram_widget_module
from spatiato._app_state import get_or_create_app_state
from spatiato.core.histogram import HistogramResult
from spatiato.core.spatialdata import get_spatialdata_image_options_for_coordinate_system_from_sdata
from spatiato.widgets.common.layer_row import _LoadLayerRow
from spatiato.widgets.common.scroll_area import _ScrollBarSpaceReserver
from spatiato.widgets.common.theme import WIDGET_MIN_WIDTH
from spatiato.widgets.histogram.controller import HistogramJob, HistogramJobResult
from spatiato.widgets.histogram.styles import HISTOGRAM_DEFAULT_CURVE_COLOR
from spatiato.widgets.histogram.widget import HistogramWidget


def test_histogram_overlay_match_rejects_unknown_state() -> None:
    with pytest.raises(ValueError, match="must be one of"):
        histogram_widget_module._HistogramOverlayMatch(state="stale")


class DummyMouseDragEvent:
    def __init__(self, button=Qt.MouseButton.LeftButton) -> None:
        self._button = button
        self.accepted = False

    def button(self):
        return self._button

    def accept(self) -> None:
        self.accepted = True


class DummyLayers(list):
    def __init__(self, layers: list[object] | None = None) -> None:
        super().__init__(layers or [])
        self.selection = ActiveLayerSelection()
        self.events = SimpleNamespace(
            inserted=EventEmitter(),
            removed=EventEmitter(),
            reordered=EventEmitter(),
        )

    def remove(self, layer: object) -> None:
        super().remove(layer)
        self.events.removed.emit(layer)


class LayerListDummyViewer:
    def __init__(self, layers: list[object] | None = None) -> None:
        self.layers = DummyLayers(layers)

    def add_layer(self, layer: object) -> object:
        self.layers.append(layer)
        self.layers.events.inserted.emit(layer)
        return layer


class _DeferredWorker(QObject):
    returned = Signal(object)
    errored = Signal(object)
    finished = Signal()

    def __init__(self, result: HistogramJobResult | None = None) -> None:
        super().__init__()
        self._result = result
        self.started = False
        self.quit_called = False

    def start(self) -> None:
        self.started = True

    def quit(self) -> None:
        self.quit_called = True

    def emit_returned(self) -> None:
        assert self._result is not None
        self.returned.emit(self._result)
        self.finished.emit()


def set_combo_data(combo: QComboBox, data: str) -> None:
    for index in range(combo.count()):
        if combo.itemData(index) == data:
            combo.setCurrentIndex(index)
            return
    raise AssertionError(f"Combo data {data!r} is not available.")


def accept_channel(card, channel_name: str) -> None:
    choose(card.channel_input, channel_name)
    assert card.channel_input.value() == channel_name


def tooltip_text(widget) -> str:
    return unescape(widget.toolTip()).replace("&#8203;", "").replace("\u200b", "")


def make_widget_with_sdata(qtbot, sdata: SpatialData) -> HistogramWidget:
    viewer = LayerListDummyViewer()
    get_or_create_app_state(viewer).set_sdata(sdata)
    widget = HistogramWidget(viewer)
    qtbot.addWidget(widget)
    return widget


def make_widget_with_viewer_and_sdata(qtbot, viewer: object, sdata: SpatialData) -> HistogramWidget:
    get_or_create_app_state(viewer).set_sdata(sdata)
    widget = HistogramWidget(viewer)
    qtbot.addWidget(widget)
    return widget


def add_valid_histogram_card(widget: HistogramWidget) -> tuple[str, object]:
    card_id = widget.add_histogram_card()
    card = widget._cards[card_id]
    choose(card.image_input, "blobs_image")
    accept_channel(card, "0")
    return card_id, card


def make_job_result(job: HistogramJob) -> HistogramJobResult:
    return HistogramJobResult(
        card_id=job.card_id,
        job_id=job.job_id,
        target=job.target,
        settings=job.settings,
        result=HistogramResult(
            target=job.target,
            settings=job.settings,
            counts=np.array([2, 1]),
            bin_edges=np.array([0.0, 0.5, 1.0]),
            data_range=(0.0, 1.0),
            percentile_values={},
            resolved_scale=job.settings.scale,
        ),
    )


def make_percentile_job_result(
    job: HistogramJob,
    *,
    percentile_values: dict[float, float] | None = None,
) -> HistogramJobResult:
    return HistogramJobResult(
        card_id=job.card_id,
        job_id=job.job_id,
        target=job.target,
        settings=job.settings,
        result=HistogramResult(
            target=job.target,
            settings=job.settings,
            counts=np.array([2, 1]),
            bin_edges=np.array([0.0, 0.5, 1.0]),
            data_range=(0.0, 1.0),
            percentile_values={10.0: 0.2, 90.0: 0.7} if percentile_values is None else percentile_values,
            resolved_scale=job.settings.scale,
        ),
    )


def calculate_card(widget: HistogramWidget, qtbot, card, result_factory=make_job_result) -> None:
    deferred_workers: list[_DeferredWorker] = []

    def capture_worker(job: HistogramJob) -> _DeferredWorker:
        worker = _DeferredWorker(result_factory(job))
        deferred_workers.append(worker)
        return worker

    widget._histogram_controller._create_histogram_worker = capture_worker  # type: ignore[method-assign]
    qtbot.mouseClick(card.calculate_button, Qt.MouseButton.LeftButton)
    deferred_workers[0].emit_returned()


def make_overlay_layer(*, name: str = "blobs_image[0]", contrast_limits: tuple[float, float] = (0.0, 1.0)) -> Image:
    layer = Image(np.zeros((4, 4), dtype=np.float32), name=name)
    layer.contrast_limits = contrast_limits
    return layer


def register_overlay_layer(
    widget: HistogramWidget,
    layer: Image,
    sdata: SpatialData,
    *,
    channel_name: str = "0",
) -> None:
    widget.app_state.viewer_adapter.register_image_layer(
        layer,
        sdata=sdata,
        image_name="blobs_image",
        coordinate_system="global",
        image_display_mode="overlay",
        channel_index=int(channel_name),
        channel_name=channel_name,
    )


def test_histogram_widget_instantiates_without_viewer(qtbot) -> None:
    widget = HistogramWidget()

    qtbot.addWidget(widget)

    assert widget.app_state.sdata is None
    # The page keeps one width whether or not it scrolls.
    assert widget.scroll_area.findChild(_ScrollBarSpaceReserver) is not None
    assert widget.card_count == 0
    assert not widget.empty_state_label.isHidden()
    assert widget.add_button.text() == "Add histogram"
    assert not widget.add_button.icon().isNull()
    assert widget.add_button.sizePolicy().horizontalPolicy() == QSizePolicy.Policy.Expanding
    assert widget.findChild(QLabel, "histogram_header_logo") is not None
    assert widget.findChild(QLabel, "histogram_title") is None
    content_layout = widget.scroll_content.layout()
    assert content_layout.indexOf(widget.add_button) < content_layout.indexOf(widget.cards_container)


def test_histogram_widget_attaches_to_shared_app_state(qtbot) -> None:
    viewer = LayerListDummyViewer()
    app_state = get_or_create_app_state(viewer)

    widget = HistogramWidget(viewer)
    qtbot.addWidget(widget)

    assert widget.app_state is app_state


def test_histogram_cards_can_be_added_and_removed_without_mutating_sdata(qtbot, sdata_blobs: SpatialData) -> None:
    widget = make_widget_with_sdata(qtbot, sdata_blobs)
    image_names_before = tuple(sdata_blobs.images)

    card_id = widget.add_histogram_card()
    card = widget._cards[card_id]

    assert widget.card_count == 1
    assert widget.empty_state_label.isHidden()
    assert widget.findChild(QLabel, f"histogram_card_title_{card_id}") is None
    assert "Remove histogram" in tooltip_text(card.remove_button)
    assert card.remove_button.accessibleName() == "Remove histogram"
    assert widget.findChild(QWidget, f"histogram_card_header_{card_id}").styleSheet() == (
        histogram_widget_module._CARD_SUBCONTAINER_STYLESHEET
    )
    assert widget.findChild(QWidget, f"histogram_action_row_{card_id}").styleSheet() == (
        histogram_widget_module._CARD_SUBCONTAINER_STYLESHEET
    )
    card_action_row = widget.findChild(QWidget, f"histogram_action_row_{card_id}")
    assert card_action_row.layout().itemAt(0).widget() is card.calculate_button
    assert card_action_row.layout().itemAt(1).widget() is card.sync_percentiles_button
    assert widget.findChild(QWidget, f"histogram_viewer_controls_{card_id}").styleSheet() == (
        histogram_widget_module._CARD_SUBCONTAINER_STYLESHEET
    )
    # As in the Viewer, a channel that is not loaded shows a row in the shape of its
    # layer row: "Not in viewer", the colour it will load in, and "Load".
    assert isinstance(card.overlay_load_row, _LoadLayerRow)
    assert card.overlay_load_row.status_label.full_text() == "Not in viewer"
    assert card.load_overlay_button is card.overlay_load_row.load_button
    assert card.load_overlay_button.text() == "Load"
    assert card.overlay_load_row.isAncestorOf(card.overlay_color_button)
    # The Tab key reaches the colour before "Load".
    next_focusable = card.overlay_color_button.nextInFocusChain()
    while next_focusable.focusPolicy() == Qt.FocusPolicy.NoFocus:
        next_focusable = next_focusable.nextInFocusChain()
    assert next_focusable is card.load_overlay_button
    assert card.calculate_button.text() == "Show histogram"
    assert card.sync_percentiles_button.text() == "Sync contrast limits"
    assert card.sync_percentiles_button.styleSheet() == histogram_widget_module.ACTION_BUTTON_STYLESHEET
    assert not card.sync_percentiles_button.isEnabled()

    card.remove_button.click()

    assert widget.card_count == 0
    assert not widget.empty_state_label.isHidden()
    assert tuple(sdata_blobs.images) == image_names_before


def test_histogram_widget_card_fits_the_minimum_dock_width(qtbot, sdata_blobs: SpatialData) -> None:
    viewer = LayerListDummyViewer()
    widget = make_widget_with_viewer_and_sdata(qtbot, viewer, sdata_blobs)
    _card_id, card = add_valid_histogram_card(widget)
    widget.resize(WIDGET_MIN_WIDTH, 1200)
    with qtbot.waitExposed(widget):
        widget.show()
    content = widget.scroll_area.widget()

    def content_fits() -> bool:
        return content.minimumSizeHint().width() <= widget.scroll_area.viewport().width()

    # The channel is not loaded: the card shows its "Not in viewer … Load" row, whose
    # text starts at the row's left margin, without an empty slot for the eye button.
    assert not card.overlay_load_row.isHidden()
    load_row = card.overlay_load_row
    assert load_row.status_label.x() == load_row.layout().contentsMargins().left()
    assert content_fits()
    card.settings_toggle.setChecked(True)
    assert content_fits()

    qtbot.mouseClick(card.load_overlay_button, Qt.MouseButton.LeftButton)

    assert card.overlay_row is not None
    assert content_fits()


def test_histogram_widget_populates_target_selectors_and_starts_controller_job(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    captured_jobs: list[HistogramJob] = []
    deferred_workers: list[_DeferredWorker] = []
    widget = make_widget_with_sdata(qtbot, sdata_blobs)

    card_id, card = add_valid_histogram_card(widget)

    def capture_worker(job: HistogramJob) -> _DeferredWorker:
        captured_jobs.append(job)
        worker = _DeferredWorker(make_job_result(job))
        deferred_workers.append(worker)
        return worker

    widget._histogram_controller._create_histogram_worker = capture_worker  # type: ignore[method-assign]

    assert card.coordinate_system_input.value() == "global"
    assert card.image_input.choices() == ("blobs_image", "blobs_multiscale_image")
    assert card.channel_input.choices() == ("0", "1", "2")
    assert card.calculate_button.isEnabled()
    assert card.calculate_button.styleSheet() == histogram_widget_module.MAIN_ACTION_BUTTON_STYLESHEET
    assert not card.sync_percentiles_button.isEnabled()

    qtbot.mouseClick(card.calculate_button, Qt.MouseButton.LeftButton)

    assert len(captured_jobs) == 1
    assert captured_jobs[0].card_id == card_id
    assert captured_jobs[0].sdata is sdata_blobs
    assert captured_jobs[0].target.coordinate_system == "global"
    assert captured_jobs[0].target.image_name == "blobs_image"
    assert captured_jobs[0].target.channel_name == "0"
    assert captured_jobs[0].settings.bins == 256
    assert captured_jobs[0].settings.scale == "scale0"
    assert captured_jobs[0].settings.percentiles == ()
    assert captured_jobs[0].settings.log_y is True
    assert deferred_workers[0].started is True
    assert "Calculating histogram." in card.status_label.text()

    deferred_workers[0].emit_returned()

    assert "Histogram calculated." in card.status_label.text()
    assert card.plot_widget._curve_item is not None
    curve_x, curve_y = card.plot_widget._curve_item.getData()
    np.testing.assert_allclose(curve_x, np.array([0.0, 0.5, 1.0]))
    # Log counts by default: the curve steps at log10 of the counts.
    np.testing.assert_allclose(curve_y, np.log10([2.0, 1.0]))


def test_histogram_widget_channel_selector_uses_persistent_substring_completion(
    qtbot,
    monkeypatch,
    sdata_blobs: SpatialData,
) -> None:
    monkeypatch.setattr(
        histogram_widget_module,
        "get_image_channel_names_from_sdata",
        lambda _sdata, _image_name: ["DAPI", "CD3", "PanCK"],
    )
    widget = make_widget_with_sdata(qtbot, sdata_blobs)
    card_id = widget.add_histogram_card()
    card = widget._cards[card_id]
    choose(card.image_input, "blobs_image")

    completer = card.channel_input.completer()
    completer.setCompletionPrefix("ap")
    assert completer.completionCount() == 1
    assert completer.currentCompletion() == "DAPI"

    completer.activated[str].emit("DAPI")

    assert card.channel_input.value() == "DAPI"
    assert card.channel_input.text() == "DAPI"


def test_histogram_widget_channel_target_changes_only_after_valid_acceptance(
    qtbot,
    monkeypatch,
    sdata_blobs: SpatialData,
) -> None:
    monkeypatch.setattr(
        histogram_widget_module,
        "get_image_channel_names_from_sdata",
        lambda _sdata, _image_name: ["DAPI", "dapi", "CD3"],
    )
    viewer = LayerListDummyViewer()
    widget = make_widget_with_viewer_and_sdata(qtbot, viewer, sdata_blobs)
    card_id = widget.add_histogram_card()
    card = widget._cards[card_id]
    choose(card.image_input, "blobs_image")
    accept_channel(card, "DAPI")

    card.channel_input.setText("CD3")
    resolution = widget._resolve_card_target(card)

    assert resolution.message is None
    assert resolution.target is not None
    assert resolution.target.channel_name == "DAPI"

    card.channel_input.editingFinished.emit()
    assert card.channel_input.text() == "DAPI"

    card.channel_input.setText("unknown")
    card.channel_input.returnPressed.emit()
    assert card.channel_input.value() == "DAPI"
    assert card.channel_input.text() == "DAPI"

    card.channel_input.setText("DaPi")
    card.channel_input.returnPressed.emit()
    assert card.channel_input.value() == "DAPI"
    assert card.channel_input.text() == "DAPI"

    card.channel_input.setText("cd3")
    card.channel_input.returnPressed.emit()
    assert card.channel_input.value() == "CD3"
    assert card.channel_input.text() == "CD3"
    assert list(viewer.layers) == []


def test_histogram_widget_passes_selected_multiscale_scale_to_controller_job(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    captured_jobs: list[HistogramJob] = []
    deferred_workers: list[_DeferredWorker] = []
    widget = make_widget_with_sdata(qtbot, sdata_blobs)

    card_id, card = add_valid_histogram_card(widget)
    choose(card.image_input, "blobs_multiscale_image")
    accept_channel(card, "0")
    set_combo_data(card.scale_combo, "scale1")

    def capture_worker(job: HistogramJob) -> _DeferredWorker:
        captured_jobs.append(job)
        worker = _DeferredWorker(make_job_result(job))
        deferred_workers.append(worker)
        return worker

    widget._histogram_controller._create_histogram_worker = capture_worker  # type: ignore[method-assign]

    qtbot.mouseClick(card.calculate_button, Qt.MouseButton.LeftButton)

    assert len(captured_jobs) == 1
    assert captured_jobs[0].card_id == card_id
    assert captured_jobs[0].target.image_name == "blobs_multiscale_image"
    assert captured_jobs[0].settings.scale == "scale1"
    assert deferred_workers[0].started is True


def test_histogram_widget_selects_automatic_multiscale_default_and_passes_it_to_controller(
    qtbot,
    monkeypatch,
    sdata_blobs: SpatialData,
) -> None:
    captured_jobs: list[HistogramJob] = []
    widget = make_widget_with_sdata(qtbot, sdata_blobs)
    monkeypatch.setattr(histogram_module, "HISTOGRAM_AUTO_SCALE_MAX_SPATIAL_SAMPLES", 256 * 256)

    card_id, card = add_valid_histogram_card(widget)
    choose(card.image_input, "blobs_multiscale_image")

    assert card.scale_combo.currentData() == "scale1"

    def capture_worker(job: HistogramJob) -> _DeferredWorker:
        captured_jobs.append(job)
        return _DeferredWorker(make_job_result(job))

    widget._histogram_controller._create_histogram_worker = capture_worker  # type: ignore[method-assign]
    qtbot.mouseClick(card.calculate_button, Qt.MouseButton.LeftButton)

    assert captured_jobs[0].card_id == card_id
    assert captured_jobs[0].settings.scale == "scale1"


def test_histogram_widget_preserves_manual_scale_until_image_change_or_reset(
    qtbot,
    monkeypatch,
    sdata_blobs: SpatialData,
) -> None:
    widget = make_widget_with_sdata(qtbot, sdata_blobs)
    monkeypatch.setattr(histogram_module, "HISTOGRAM_AUTO_SCALE_MAX_SPATIAL_SAMPLES", 256 * 256)

    card_id, card = add_valid_histogram_card(widget)
    choose(card.image_input, "blobs_multiscale_image")
    assert card.scale_combo.currentData() == "scale1"

    set_combo_data(card.scale_combo, "scale2")
    widget._refresh_card_scale_options(card)
    assert card.scale_combo.currentData() == "scale2"

    qtbot.mouseClick(card.reset_settings_button, Qt.MouseButton.LeftButton)
    assert card.scale_combo.currentData() == "scale1"

    set_combo_data(card.scale_combo, "scale2")
    choose(card.image_input, "blobs_image")
    assert card.scale_combo.currentData() == "scale0"

    choose(card.image_input, "blobs_multiscale_image")
    assert card.scale_combo.currentData() == "scale1"
    assert widget._histogram_controller.result_for_card(card_id) is None


def test_histogram_widget_reports_automatic_scale_resolution_error(
    qtbot,
    monkeypatch,
    sdata_blobs: SpatialData,
) -> None:
    widget = make_widget_with_sdata(qtbot, sdata_blobs)

    def reject_image(_image_element, *, image_name: str) -> str:
        raise ValueError(f"Image `{image_name}` has an invalid multiscale pyramid.")

    monkeypatch.setattr(histogram_widget_module, "resolve_default_histogram_scale", reject_image)
    card_id = widget.add_histogram_card()
    card = widget._cards[card_id]
    choose(card.image_input, "blobs_multiscale_image")

    assert card.scale_combo.currentIndex() == -1
    assert not card.scale_combo.isEnabled()
    assert not card.calculate_button.isEnabled()
    assert "invalid multiscale pyramid" in card.status_label.text()


def test_histogram_widget_shows_percentile_values_in_status_card(qtbot, sdata_blobs: SpatialData) -> None:
    widget = make_widget_with_sdata(qtbot, sdata_blobs)
    _card_id, card = add_valid_histogram_card(widget)
    card.percentile_min_edit.setText("1")
    card.percentile_max_edit.setText("99")

    def make_percentile_job_result(job: HistogramJob) -> HistogramJobResult:
        return HistogramJobResult(
            card_id=job.card_id,
            job_id=job.job_id,
            target=job.target,
            settings=job.settings,
            result=HistogramResult(
                target=job.target,
                settings=job.settings,
                counts=np.array([2, 1]),
                bin_edges=np.array([0.0, 0.5, 1.0]),
                data_range=(0.0, 1.0),
                percentile_values={1.0: -1.0, 99.0: 2.0},
                resolved_scale=job.settings.scale,
            ),
        )

    calculate_card(widget, qtbot, card, result_factory=make_percentile_job_result)

    assert "Percentiles: p1 = -1, p99 = 2" in card.status_label.text()
    assert card.plot_widget._percentile_marker_lines == []


def test_histogram_widget_reuses_current_result_and_resets_plot_on_repeated_show_click(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    deferred_workers: list[_DeferredWorker] = []
    reset_view_calls: list[bool] = []
    widget = make_widget_with_sdata(qtbot, sdata_blobs)
    _card_id, card = add_valid_histogram_card(widget)

    def capture_worker(job: HistogramJob) -> _DeferredWorker:
        worker = _DeferredWorker(make_job_result(job))
        deferred_workers.append(worker)
        return worker

    widget._histogram_controller._create_histogram_worker = capture_worker  # type: ignore[method-assign]

    qtbot.mouseClick(card.calculate_button, Qt.MouseButton.LeftButton)
    deferred_workers[0].emit_returned()
    first_curve_item = card.plot_widget._curve_item
    assert first_curve_item is not None
    card.plot_widget.reset_view = lambda: reset_view_calls.append(True)  # type: ignore[method-assign]

    qtbot.mouseClick(card.calculate_button, Qt.MouseButton.LeftButton)

    assert len(deferred_workers) == 1
    assert reset_view_calls == [True]
    assert "Histogram calculated." in card.status_label.text()
    assert card.plot_widget._curve_item is first_curve_item


def test_histogram_widget_reset_settings_does_not_refit_current_histogram(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    widget = make_widget_with_sdata(qtbot, sdata_blobs)
    card_id, card = add_valid_histogram_card(widget)

    calculate_card(widget, qtbot, card)

    rendered_result = widget._histogram_controller.result_for_card(card_id)
    assert rendered_result is not None
    assert card.plot_widget.is_showing_result(rendered_result)
    set_histogram_calls: list[HistogramResult] = []
    card.plot_widget.set_histogram = set_histogram_calls.append  # type: ignore[method-assign]

    qtbot.mouseClick(card.reset_settings_button, Qt.MouseButton.LeftButton)

    assert set_histogram_calls == []
    assert widget._histogram_controller.result_for_card(card_id) is rendered_result
    assert "Histogram calculated." in card.status_label.text()


def test_histogram_widget_refresh_preserves_valid_target_and_clears_invalid_downstream_selection(
    qtbot,
    monkeypatch,
    sdata_blobs: SpatialData,
) -> None:
    widget = make_widget_with_sdata(qtbot, sdata_blobs)
    _card_id, card = add_valid_histogram_card(widget)

    widget._on_sdata_changed(sdata_blobs)

    assert card.image_input.value() == "blobs_image"
    assert card.channel_input.value() == "0"
    assert card.channel_input.text() == "0"

    monkeypatch.setattr(
        histogram_widget_module,
        "get_spatialdata_image_options_for_coordinate_system_from_sdata",
        lambda *, sdata, coordinate_system: [
            option
            for option in get_spatialdata_image_options_for_coordinate_system_from_sdata(
                sdata=sdata,
                coordinate_system=coordinate_system,
            )
            if option.image_name == "blobs_multiscale_image"
        ],
    )

    widget._on_sdata_changed(sdata_blobs)

    assert card.image_input.value() is None
    assert card.channel_input.value() is None
    assert card.channel_input.text() == ""
    assert not card.calculate_button.isEnabled()


def test_histogram_widget_rejects_images_without_channel_names(
    qtbot,
    monkeypatch,
    sdata_blobs: SpatialData,
) -> None:
    monkeypatch.setattr(histogram_widget_module, "get_image_channel_names_from_sdata", lambda sdata, image_name: [])
    widget = make_widget_with_sdata(qtbot, sdata_blobs)

    card_id = widget.add_histogram_card()
    card = widget._cards[card_id]
    choose(card.image_input, "blobs_image")

    assert card.channel_input.choices() == ()
    assert not card.channel_input.isEnabled()
    assert not card.calculate_button.isEnabled()
    assert "does not expose channel names" in card.status_label.text()


def test_histogram_widget_settings_are_collapsed_optional_and_card_local(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    widget = make_widget_with_sdata(qtbot, sdata_blobs)
    _first_id, first_card = add_valid_histogram_card(widget)
    _second_id, second_card = add_valid_histogram_card(widget)

    assert first_card.settings_panel.isHidden()
    assert first_card.settings_toggle.text() == "Histogram settings"
    assert "scale: scale0" in tooltip_text(first_card.settings_toggle)
    assert "bins: 256" in tooltip_text(first_card.settings_toggle)

    first_card.bins_spin.setValue(512)
    first_card.value_range_low_edit.setText("0.1")
    first_card.value_range_high_edit.setText("0.9")
    first_card.percentile_min_edit.setText("1")
    first_card.percentile_max_edit.setText("99")
    first_card.density_checkbox.setChecked(True)
    first_card.exclude_zeros_checkbox.setChecked(True)
    first_card.log_y_checkbox.setChecked(False)
    second_card.bins_spin.setValue(128)

    first_settings = widget._build_settings(first_card)
    second_settings = widget._build_settings(second_card)

    assert first_settings.bins == 512
    assert first_settings.value_range == (0.1, 0.9)
    assert first_settings.percentiles == (1.0, 99.0)
    assert first_settings.density is True
    assert first_settings.exclude_zeros is True
    assert first_settings.log_y is False
    assert second_settings.bins == 128
    assert second_settings.value_range is None
    assert second_settings.percentiles == ()
    assert second_settings.log_y is True
    first_settings_tooltip = tooltip_text(first_card.settings_toggle)
    assert first_card.settings_toggle.text() == "Histogram settings"
    assert "value_range: (0.1, 0.9)" in first_settings_tooltip
    assert "density: True" in first_settings_tooltip
    assert "exclude_zeros: True" in first_settings_tooltip
    assert "log_y: False" in first_settings_tooltip
    assert "percentiles: 1, 99" in first_settings_tooltip

    first_card.reset_settings_button.click()

    reset_settings = widget._build_settings(first_card)
    assert reset_settings.bins == 256
    assert reset_settings.value_range is None
    assert reset_settings.percentiles == ()
    assert reset_settings.density is False
    assert reset_settings.exclude_zeros is False
    assert reset_settings.log_y is True
    assert reset_settings.scale == "scale0"
    second_settings = widget._build_settings(second_card)
    assert second_settings.bins == 128


def test_histogram_widget_settings_panel_stays_compact_at_dock_width(qtbot, sdata_blobs: SpatialData) -> None:
    widget = make_widget_with_sdata(qtbot, sdata_blobs)
    _card_id, card = add_valid_histogram_card(widget)

    closed_icon_key = card.settings_toggle.icon().cacheKey()
    assert card.settings_toggle.arrowType() == Qt.ArrowType.NoArrow
    assert not card.settings_toggle.icon().isNull()

    card.settings_toggle.setChecked(True)
    card.settings_panel.layout().activate()

    assert card.settings_toggle.icon().cacheKey() != closed_icon_key
    assert "QToolButton:checked" in card.settings_toggle.styleSheet()
    assert f"background-color: {histogram_widget_module.WIDGET_PANEL_COLOR}" in card.settings_toggle.styleSheet()
    assert "min-height: 26px" in card.settings_toggle.styleSheet()
    assert "padding: 3px 10px" in card.settings_toggle.styleSheet()
    assert card.settings_panel.sizeHint().width() <= 340

    with qtbot.waitExposed(widget):
        widget.show()
    for control in (
        card.scale_combo,
        card.bins_spin,
        card.value_range_low_edit,
        card.value_range_high_edit,
        card.percentile_min_edit,
        card.percentile_max_edit,
    ):
        assert control.width() == 112
    assert card.bins_spin.buttonSymbols() == QAbstractSpinBox.ButtonSymbols.NoButtons


def test_histogram_widget_invalid_optional_settings_disable_calculate(qtbot, sdata_blobs: SpatialData) -> None:
    widget = make_widget_with_sdata(qtbot, sdata_blobs)
    _card_id, card = add_valid_histogram_card(widget)

    card.value_range_low_edit.setText("0.1")

    assert not card.calculate_button.isEnabled()
    assert "requires both low and high values" in card.status_label.text()


def test_histogram_widget_load_overlay_calls_adapter_without_calculating(
    qtbot, monkeypatch, sdata_blobs: SpatialData
) -> None:
    viewer = LayerListDummyViewer()
    widget = make_widget_with_viewer_and_sdata(qtbot, viewer, sdata_blobs)
    card_id, card = add_valid_histogram_card(widget)
    layer = make_overlay_layer()
    recorded_calls: list[tuple[SpatialData, str, str, str, str]] = []

    def fake_load_overlay_channel(
        sdata: SpatialData,
        image_name: str,
        coordinate_system: str,
        *,
        channel: str,
        channel_color: str,
    ) -> object:
        recorded_calls.append((sdata, image_name, coordinate_system, channel, channel_color))
        return SimpleNamespace(primary_layer=layer, created=True)

    monkeypatch.setattr(
        widget.app_state.viewer_adapter, "ensure_image_overlay_channel_loaded", fake_load_overlay_channel
    )

    qtbot.mouseClick(card.load_overlay_button, Qt.MouseButton.LeftButton)

    assert recorded_calls == [(sdata_blobs, "blobs_image", "global", "0", "#00FFFF")]
    assert widget._histogram_controller.result_for_card(card_id) is None
    assert viewer.layers.selection.active is layer
    assert "Overlay loaded in viewer." in card.status_label.text()


def test_histogram_widget_load_overlay_binds_contrast_sync_after_calculation(qtbot, sdata_blobs: SpatialData) -> None:
    viewer = LayerListDummyViewer()
    widget = make_widget_with_viewer_and_sdata(qtbot, viewer, sdata_blobs)
    _card_id, card = add_valid_histogram_card(widget)
    card.overlay_color_button.set_color("#123456")
    calculate_card(widget, qtbot, card)

    assert "open this image in overlay mode" in card.status_label.text()

    qtbot.mouseClick(card.load_overlay_button, Qt.MouseButton.LeftButton)

    assert len(viewer.layers) == 1
    layer = viewer.layers[0]
    assert layer.name == "blobs_image[0]"
    assert layer.colormap.name == "#123456"
    assert viewer.layers.selection.active is layer
    assert card.overlay_row is not None
    assert card.overlay_row.binding.layer is layer
    assert card.overlay_load_row.isHidden()
    assert card.plot_widget._contrast_region is not None
    assert "Overlay loaded in viewer." in card.status_label.text()
    assert "Contrast synced to napari overlay layer." not in card.status_label.text()


def test_histogram_widget_syncs_viewer_color_from_matching_overlay_before_calculation(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    layer = make_overlay_layer()
    layer.colormap = "#ABCDEF"
    viewer = LayerListDummyViewer([layer])
    widget = make_widget_with_viewer_and_sdata(qtbot, viewer, sdata_blobs)
    register_overlay_layer(widget, layer, sdata_blobs)
    card_id, card = add_valid_histogram_card(widget)

    assert widget._histogram_controller.result_for_card(card_id) is None
    assert card.overlay_row is not None
    assert card.overlay_row.binding.layer is layer
    assert card.overlay_row.color_button.current_color == "#ABCDEF"
    assert card.overlay_load_row.isHidden()

    layer.colormap = "#123456"

    assert card.overlay_row.color_button.current_color == "#123456"
    assert widget._histogram_controller.result_for_card(card_id) is None


def test_histogram_widget_ignores_registered_overlay_that_is_not_loaded(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = LayerListDummyViewer()
    widget = make_widget_with_viewer_and_sdata(qtbot, viewer, sdata_blobs)
    unloaded_layer = make_overlay_layer()
    register_overlay_layer(widget, unloaded_layer, sdata_blobs)

    _card_id, card = add_valid_histogram_card(widget)

    assert card.overlay_row is None
    assert not card.overlay_load_row.isHidden()
    assert card.load_overlay_button.isEnabled()


def test_histogram_widget_keeps_viewer_color_for_duplicate_matching_overlay_layers(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    first_layer = make_overlay_layer(name="first")
    first_layer.colormap = "#ABCDEF"
    second_layer = make_overlay_layer(name="second")
    second_layer.colormap = "#123456"
    viewer = LayerListDummyViewer([first_layer, second_layer])
    widget = make_widget_with_viewer_and_sdata(qtbot, viewer, sdata_blobs)
    register_overlay_layer(widget, first_layer, sdata_blobs)
    register_overlay_layer(widget, second_layer, sdata_blobs)
    _card_id, card = add_valid_histogram_card(widget)

    assert card.overlay_row is None
    assert card.overlay_load_row.isHidden()
    assert not card.overlay_state_label.isHidden()
    assert "Multiple matching overlay layers" in card.overlay_state_label.text()
    assert card.overlay_color_button.current_color == "#00FFFF"


def test_histogram_widget_renders_complex_overlay_colormap_in_shared_row(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    layer = make_overlay_layer()
    layer.colormap = "viridis"
    viewer = LayerListDummyViewer([layer])
    widget = make_widget_with_viewer_and_sdata(qtbot, viewer, sdata_blobs)
    register_overlay_layer(widget, layer, sdata_blobs)
    _card_id, card = add_valid_histogram_card(widget)

    assert card.overlay_row is not None
    assert card.overlay_row.color_button.current_color == "#00FFFF"
    assert card.overlay_row.color_button.gradient_name == "viridis"
    assert "qlineargradient" in card.overlay_row.color_button.styleSheet()


def test_histogram_widget_shared_row_disconnects_when_target_changes(qtbot, sdata_blobs: SpatialData) -> None:
    layer = make_overlay_layer()
    layer.colormap = "#ABCDEF"
    viewer = LayerListDummyViewer([layer])
    widget = make_widget_with_viewer_and_sdata(qtbot, viewer, sdata_blobs)
    register_overlay_layer(widget, layer, sdata_blobs)
    _card_id, card = add_valid_histogram_card(widget)

    stale_row = card.overlay_row
    assert stale_row is not None

    accept_channel(card, "1")
    layer.colormap = "#123456"

    assert list(viewer.layers) == [layer]
    assert card.overlay_row is None
    assert not card.overlay_load_row.isHidden()
    assert stale_row.color_button.current_color == "#ABCDEF"
    assert card.overlay_color_button.current_color == "#FF00FF"


def test_histogram_widget_stale_row_intent_cannot_mutate_new_target(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    first_layer = make_overlay_layer()
    second_layer = make_overlay_layer(name="blobs_image[1]")
    viewer = LayerListDummyViewer([first_layer, second_layer])
    widget = make_widget_with_viewer_and_sdata(qtbot, viewer, sdata_blobs)
    register_overlay_layer(widget, first_layer, sdata_blobs)
    register_overlay_layer(widget, second_layer, sdata_blobs, channel_name="1")
    _card_id, card = add_valid_histogram_card(widget)
    stale_row = card.overlay_row
    assert stale_row is not None

    accept_channel(card, "1")

    assert card.overlay_row is not None
    assert card.overlay_row.binding.layer is second_layer
    assert list(viewer.layers) == [first_layer, second_layer]

    stale_row.visibility_change_requested.emit(False)
    stale_row.color_change_requested.emit("#123456")
    stale_row.activation_requested.emit()

    assert first_layer.visible is True
    assert second_layer.visible is True
    assert first_layer.colormap.name != "#123456"
    assert second_layer.colormap.name != "#123456"
    assert viewer.layers.selection.active is None


def test_histogram_widget_card_removal_disconnects_shared_row_callbacks(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    layer = make_overlay_layer()
    layer.colormap = "#ABCDEF"
    viewer = LayerListDummyViewer([layer])
    widget = make_widget_with_viewer_and_sdata(qtbot, viewer, sdata_blobs)
    register_overlay_layer(widget, layer, sdata_blobs)
    card_id, card = add_valid_histogram_card(widget)
    stale_row = card.overlay_row
    assert stale_row is not None

    widget.remove_histogram_card(card_id)
    layer.visible = False
    layer.colormap = "#123456"

    assert stale_row.visibility_button.isChecked()
    assert stale_row.color_button.current_color == "#ABCDEF"


def test_histogram_widget_shared_row_syncs_visibility_and_colormap_bidirectionally(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    layer = make_overlay_layer()
    layer.colormap = "#ABCDEF"
    viewer = LayerListDummyViewer([layer])
    widget = make_widget_with_viewer_and_sdata(qtbot, viewer, sdata_blobs)
    register_overlay_layer(widget, layer, sdata_blobs)
    _card_id, card = add_valid_histogram_card(widget)
    row = card.overlay_row
    assert row is not None

    row.visibility_button.click()

    assert layer.visible is False
    assert not row.visibility_button.isChecked()

    layer.visible = True

    assert row.visibility_button.isChecked()

    row.color_button.color_selected.emit("#123456")

    assert layer.colormap.name == "#123456"
    assert row.color_button.current_color == "#123456"

    layer.colormap = "viridis"

    assert row.color_button.gradient_name == "viridis"
    assert "qlineargradient" in row.color_button.styleSheet()


def _card_curve_color(card) -> str:
    curve = card.plot_widget._curve_item
    assert curve is not None
    return curve.opts["pen"].color().name().upper()


def test_histogram_widget_draws_the_histogram_in_the_pending_channel_color(qtbot, sdata_blobs: SpatialData) -> None:
    viewer = LayerListDummyViewer()
    widget = make_widget_with_viewer_and_sdata(qtbot, viewer, sdata_blobs)
    _card_id, card = add_valid_histogram_card(widget)
    calculate_card(widget, qtbot, card)

    # The channel is not loaded: the histogram takes the colour the channel would load in.
    assert card.overlay_row is None
    assert _card_curve_color(card) == card.overlay_color_button.current_color

    # What the colour picker does once the user picks a colour.
    card.overlay_color_button.set_color("#FF5050")

    assert _card_curve_color(card) == "#FF5050"


def test_histogram_widget_draws_the_histogram_in_the_loaded_layer_color(qtbot, sdata_blobs: SpatialData) -> None:
    layer = make_overlay_layer()
    layer.colormap = "#ABCDEF"
    viewer = LayerListDummyViewer([layer])
    widget = make_widget_with_viewer_and_sdata(qtbot, viewer, sdata_blobs)
    register_overlay_layer(widget, layer, sdata_blobs)
    _card_id, card = add_valid_histogram_card(widget)
    calculate_card(widget, qtbot, card)

    assert card.overlay_row is not None
    assert _card_curve_color(card) == "#ABCDEF"

    layer.colormap = "#123456"

    assert _card_curve_color(card) == "#123456"

    # A colormap of many colours has no single colour for the histogram to take.
    layer.colormap = "viridis"

    assert _card_curve_color(card) == HISTOGRAM_DEFAULT_CURVE_COLOR.upper()

    # Once the layer is gone, the histogram takes the pending swatch's colour again.
    viewer.layers.remove(layer)

    assert card.overlay_row is None
    assert _card_curve_color(card) == card.overlay_color_button.current_color


def test_histogram_widget_shared_row_skips_equal_property_assignments(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    layer = make_overlay_layer()
    layer.colormap = "#00FFFF"
    viewer = LayerListDummyViewer([layer])
    widget = make_widget_with_viewer_and_sdata(qtbot, viewer, sdata_blobs)
    register_overlay_layer(widget, layer, sdata_blobs)
    _card_id, card = add_valid_histogram_card(widget)
    row = card.overlay_row
    assert row is not None
    visible_events: list[object] = []
    colormap_events: list[object] = []
    layer.events.visible.connect(visible_events.append)
    layer.events.colormap.connect(colormap_events.append)

    row.visibility_change_requested.emit(True)
    row.color_change_requested.emit("#00FFFF")

    assert visible_events == []
    assert colormap_events == []


def test_histogram_widget_rejected_live_row_assignment_restores_authoritative_presentation(
    qtbot,
    monkeypatch,
    sdata_blobs: SpatialData,
) -> None:
    class RejectingLayer:
        def __init__(self, colormap: object) -> None:
            self._visible = True
            self._colormap = colormap

        @property
        def visible(self) -> bool:
            return self._visible

        @visible.setter
        def visible(self, value: bool) -> None:
            del value
            raise ValueError("visibility rejected")

        @property
        def colormap(self) -> object:
            return self._colormap

        @colormap.setter
        def colormap(self, value: str) -> None:
            del value
            raise ValueError("colormap rejected")

    layer = make_overlay_layer()
    layer.colormap = "#00FFFF"
    viewer = LayerListDummyViewer([layer])
    widget = make_widget_with_viewer_and_sdata(qtbot, viewer, sdata_blobs)
    register_overlay_layer(widget, layer, sdata_blobs)
    card_id, card = add_valid_histogram_card(widget)
    row = card.overlay_row
    assert row is not None
    rejecting_binding = SimpleNamespace(layer=RejectingLayer(layer.colormap))
    monkeypatch.setattr(
        widget,
        "_resolve_exact_card_overlay_binding",
        lambda histogram_card, expected_binding: rejecting_binding,
    )

    row.visibility_button.click()

    assert row.visibility_button.isChecked()
    assert "visibility rejected" in card.status_label.text()

    row.color_button.set_color("#123456")
    row.color_change_requested.emit("#123456")

    assert row.color_button.current_color == "#00FFFF"
    assert "colormap rejected" in card.status_label.text()
    assert widget._cards[card_id] is card


def test_histogram_widget_shared_row_removes_only_its_overlay_and_returns_to_pending(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    layer = make_overlay_layer()
    layer.colormap = "#ABCDEF"
    sibling_layer = make_overlay_layer(name="blobs_image[1]")
    viewer = LayerListDummyViewer([layer, sibling_layer])
    widget = make_widget_with_viewer_and_sdata(qtbot, viewer, sdata_blobs)
    register_overlay_layer(widget, layer, sdata_blobs)
    register_overlay_layer(widget, sibling_layer, sdata_blobs, channel_name="1")
    _card_id, card = add_valid_histogram_card(widget)
    row = card.overlay_row
    assert row is not None

    row.remove_button.click()

    assert list(viewer.layers) == [sibling_layer]
    assert card.overlay_row is None
    assert not card.overlay_load_row.isHidden()
    assert card.channel_input.value() == "0"
    assert card.channel_input.text() == "0"
    assert card.overlay_color_button.current_color == "#ABCDEF"
    assert "Overlay removed from viewer." in card.status_label.text()


def test_histogram_widget_napari_removal_returns_live_row_to_pending(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    layer = make_overlay_layer()
    layer.colormap = "#ABCDEF"
    viewer = LayerListDummyViewer([layer])
    widget = make_widget_with_viewer_and_sdata(qtbot, viewer, sdata_blobs)
    register_overlay_layer(widget, layer, sdata_blobs)
    _card_id, card = add_valid_histogram_card(widget)
    assert card.overlay_row is not None

    viewer.layers.remove(layer)

    assert card.overlay_row is None
    assert not card.overlay_load_row.isHidden()
    assert card.channel_input.value() == "0"
    assert card.channel_input.text() == "0"
    assert card.overlay_color_button.current_color == "#ABCDEF"


def test_histogram_widget_two_shared_rows_observe_one_layer_independently(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    layer = make_overlay_layer()
    viewer = LayerListDummyViewer([layer])
    widget = make_widget_with_viewer_and_sdata(qtbot, viewer, sdata_blobs)
    register_overlay_layer(widget, layer, sdata_blobs)
    _first_card_id, first_card = add_valid_histogram_card(widget)
    _second_card_id, second_card = add_valid_histogram_card(widget)
    first_row = first_card.overlay_row
    second_row = second_card.overlay_row
    assert first_row is not None
    assert second_row is not None
    assert first_row is not second_row

    first_row.visibility_button.click()
    layer.colormap = "#123456"

    assert layer.visible is False
    assert not first_row.visibility_button.isChecked()
    assert not second_row.visibility_button.isChecked()
    assert first_row.color_button.current_color == "#123456"
    assert second_row.color_button.current_color == "#123456"


def test_histogram_widget_row_click_activates_its_layer_and_highlights_the_active_row(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    layer = make_overlay_layer()
    sibling_layer = make_overlay_layer(name="blobs_image[1]")
    viewer = LayerListDummyViewer([layer, sibling_layer])
    widget = make_widget_with_viewer_and_sdata(qtbot, viewer, sdata_blobs)
    register_overlay_layer(widget, layer, sdata_blobs)
    register_overlay_layer(widget, sibling_layer, sdata_blobs, channel_name="1")
    _first_card_id, first_card = add_valid_histogram_card(widget)
    _second_card_id, second_card = add_valid_histogram_card(widget)
    accept_channel(second_card, "1")
    first_row = first_card.overlay_row
    second_row = second_card.overlay_row
    assert first_row is not None
    assert second_row is not None
    assert not first_row.is_active
    assert not second_row.is_active

    first_row.activation_requested.emit()

    assert viewer.layers.selection.active is layer
    assert first_row.is_active
    assert not second_row.is_active
    # A click changes nothing else.
    assert list(viewer.layers) == [layer, sibling_layer]
    assert layer.visible
    assert sibling_layer.visible

    # A layer made active in napari's layer list is highlighted too.
    viewer.layers.selection.select_only(sibling_layer)

    assert not first_row.is_active
    assert second_row.is_active


def test_histogram_widget_highlights_every_row_of_the_active_layer(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    layer = make_overlay_layer()
    viewer = LayerListDummyViewer([layer])
    widget = make_widget_with_viewer_and_sdata(qtbot, viewer, sdata_blobs)
    register_overlay_layer(widget, layer, sdata_blobs)
    _first_card_id, first_card = add_valid_histogram_card(widget)
    first_row = first_card.overlay_row
    assert first_row is not None

    first_row.activation_requested.emit()
    # The row of a card added while its layer is active is highlighted from the start.
    _second_card_id, second_card = add_valid_histogram_card(widget)
    second_row = second_card.overlay_row

    assert second_row is not None
    assert first_row.is_active
    assert second_row.is_active

    viewer.layers.selection.active = None

    assert not first_row.is_active
    assert not second_row.is_active


def test_histogram_widget_highlights_the_active_row_behind_napari_plugin_proxy(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    viewer = ViewerModel()
    # napari hands a plugin widget its viewer wrapped in a `PublicOnlyProxy`,
    # which wraps every napari object read through it, such as an image layer.
    widget = make_widget_with_viewer_and_sdata(qtbot, PublicOnlyProxy(viewer), sdata_blobs)
    _first_card_id, first_card = add_valid_histogram_card(widget)
    _second_card_id, second_card = add_valid_histogram_card(widget)
    accept_channel(second_card, "1")

    qtbot.mouseClick(first_card.load_overlay_button, Qt.MouseButton.LeftButton)
    qtbot.mouseClick(second_card.load_overlay_button, Qt.MouseButton.LeftButton)
    first_row = first_card.overlay_row
    second_row = second_card.overlay_row
    assert first_row is not None
    assert second_row is not None

    # The channel loaded last is active, and its row is highlighted.
    assert viewer.layers.selection.active is second_row.binding.layer
    assert not first_row.is_active
    assert second_row.is_active

    first_row.activation_requested.emit()

    assert viewer.layers.selection.active is first_row.binding.layer
    assert first_row.is_active
    assert not second_row.is_active


def test_histogram_widget_syncs_contrast_limits_with_unique_overlay_layer(qtbot, sdata_blobs: SpatialData) -> None:
    layer = make_overlay_layer(contrast_limits=(0.1, 0.8))
    viewer = LayerListDummyViewer([layer])
    widget = make_widget_with_viewer_and_sdata(qtbot, viewer, sdata_blobs)
    register_overlay_layer(widget, layer, sdata_blobs)
    _card_id, card = add_valid_histogram_card(widget)

    calculate_card(widget, qtbot, card)

    assert card.plot_widget._contrast_region is not None
    np.testing.assert_allclose(card.plot_widget._contrast_region.getRegion(), (0.1, 0.8))
    assert not card.plot_widget._contrast_region.movable
    assert all(line.movable for line in card.plot_widget._contrast_region.lines)
    assert all(
        line.hoverPen.width() > line.pen.width() and line.cursor().shape() == Qt.CursorShape.SizeHorCursor
        for line in card.plot_widget._contrast_region.lines
    )
    drag_event = DummyMouseDragEvent()
    card.plot_widget._contrast_region.mouseDragEvent(drag_event)
    assert not drag_event.accepted
    np.testing.assert_allclose(card.plot_widget._contrast_region.getRegion(), (0.1, 0.8))
    assert "Contrast synced to napari overlay layer." not in card.status_label.text()

    card.plot_widget.contrast_limits_dragged.emit(0.2, 0.7)
    np.testing.assert_allclose(layer.contrast_limits, (0.2, 0.7))

    layer.contrast_limits = (0.3, 0.6)
    np.testing.assert_allclose(card.plot_widget._contrast_region.getRegion(), (0.3, 0.6))


def test_histogram_widget_does_not_drag_contrast_limits_past_the_histogram(qtbot, sdata_blobs: SpatialData) -> None:
    layer = make_overlay_layer(contrast_limits=(0.1, 0.8))
    viewer = LayerListDummyViewer([layer])
    widget = make_widget_with_viewer_and_sdata(qtbot, viewer, sdata_blobs)
    register_overlay_layer(widget, layer, sdata_blobs)
    _card_id, card = add_valid_histogram_card(widget)
    calculate_card(widget, qtbot, card)
    region = card.plot_widget._contrast_region
    assert region is not None
    contrast_range_before = tuple(layer.contrast_limits_range)

    region.lines[0].setValue(-0.5)
    region.lines[1].setValue(1.5)

    np.testing.assert_allclose(layer.contrast_limits, (0.0, 1.0))
    np.testing.assert_allclose(region.getRegion(), (0.0, 1.0))
    # napari widens the contrast range to limits outside it; limits on the histogram leave it as it was.
    np.testing.assert_allclose(layer.contrast_limits_range, contrast_range_before)


def test_histogram_widget_keeps_napari_contrast_limits_outside_the_histogram(qtbot, sdata_blobs: SpatialData) -> None:
    layer = make_overlay_layer(contrast_limits=(0.1, 0.8))
    viewer = LayerListDummyViewer([layer])
    widget = make_widget_with_viewer_and_sdata(qtbot, viewer, sdata_blobs)
    register_overlay_layer(widget, layer, sdata_blobs)
    _card_id, card = add_valid_histogram_card(widget)
    calculate_card(widget, qtbot, card)
    region = card.plot_widget._contrast_region
    assert region is not None

    layer.contrast_limits = (-0.5, 0.8)

    np.testing.assert_allclose(region.getRegion(), (-0.5, 0.8))

    region.lines[0].setValue(0.2)

    np.testing.assert_allclose(layer.contrast_limits, (0.2, 0.8))
    np.testing.assert_allclose(region.getRegion(), (0.2, 0.8))


def test_histogram_widget_syncs_percentiles_to_contrast_limits_without_recalculating(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    layer = make_overlay_layer(contrast_limits=(0.1, 0.8))
    viewer = LayerListDummyViewer([layer])
    widget = make_widget_with_viewer_and_sdata(qtbot, viewer, sdata_blobs)
    register_overlay_layer(widget, layer, sdata_blobs)
    _card_id, card = add_valid_histogram_card(widget)
    card.percentile_min_edit.setText("10")
    card.percentile_max_edit.setText("90")
    deferred_workers: list[_DeferredWorker] = []

    def capture_worker(job: HistogramJob) -> _DeferredWorker:
        worker = _DeferredWorker(make_percentile_job_result(job))
        deferred_workers.append(worker)
        return worker

    widget._histogram_controller._create_histogram_worker = capture_worker  # type: ignore[method-assign]

    qtbot.mouseClick(card.calculate_button, Qt.MouseButton.LeftButton)
    deferred_workers[0].emit_returned()

    assert card.sync_percentiles_button.isEnabled()
    assert "Synchronize contrast limits to calculated percentile values" in tooltip_text(card.sync_percentiles_button)

    qtbot.mouseClick(card.sync_percentiles_button, Qt.MouseButton.LeftButton)

    assert len(deferred_workers) == 1
    np.testing.assert_allclose(layer.contrast_limits, (0.2, 0.7))
    assert card.plot_widget._contrast_region is not None
    np.testing.assert_allclose(card.plot_widget._contrast_region.getRegion(), (0.2, 0.7))


def test_histogram_widget_disables_percentile_sync_without_overlay_layer(qtbot, sdata_blobs: SpatialData) -> None:
    widget = make_widget_with_sdata(qtbot, sdata_blobs)
    _card_id, card = add_valid_histogram_card(widget)
    card.percentile_min_edit.setText("10")
    card.percentile_max_edit.setText("90")

    calculate_card(widget, qtbot, card, result_factory=make_percentile_job_result)

    assert not card.sync_percentiles_button.isEnabled()
    assert "open this image in overlay mode" in tooltip_text(card.sync_percentiles_button).lower()


def test_histogram_widget_disables_percentile_sync_for_invalid_percentile_order(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    layer = make_overlay_layer()
    viewer = LayerListDummyViewer([layer])
    widget = make_widget_with_viewer_and_sdata(qtbot, viewer, sdata_blobs)
    register_overlay_layer(widget, layer, sdata_blobs)
    _card_id, card = add_valid_histogram_card(widget)
    card.percentile_min_edit.setText("90")
    card.percentile_max_edit.setText("10")

    calculate_card(
        widget,
        qtbot,
        card,
        result_factory=lambda job: make_percentile_job_result(job, percentile_values={90.0: 0.7, 10.0: 0.2}),
    )

    assert not card.sync_percentiles_button.isEnabled()
    assert "Percentile min must be lower than Percentile max" in tooltip_text(card.sync_percentiles_button)


def test_histogram_widget_clamps_collapsed_histogram_contrast_handles(qtbot, sdata_blobs: SpatialData) -> None:
    layer = make_overlay_layer(contrast_limits=(15_000.0, 16_000.0))
    viewer = LayerListDummyViewer([layer])
    widget = make_widget_with_viewer_and_sdata(qtbot, viewer, sdata_blobs)
    register_overlay_layer(widget, layer, sdata_blobs)
    _card_id, card = add_valid_histogram_card(widget)

    def high_intensity_result(job: HistogramJob) -> HistogramJobResult:
        return HistogramJobResult(
            card_id=job.card_id,
            job_id=job.job_id,
            target=job.target,
            settings=job.settings,
            result=HistogramResult(
                target=job.target,
                settings=job.settings,
                counts=np.array([2, 1]),
                bin_edges=np.array([15_000.0, 15_500.0, 16_000.0]),
                data_range=(15_000.0, 16_000.0),
                percentile_values={},
                resolved_scale=job.settings.scale,
            ),
        )

    calculate_card(widget, qtbot, card, result_factory=high_intensity_result)

    assert card.plot_widget._contrast_region is not None
    card.plot_widget._contrast_region.setRegion((16_000.0, 16_000.0))

    low, high = layer.contrast_limits
    assert high - low >= 1.0
    np.testing.assert_allclose(card.plot_widget._contrast_region.getRegion(), (low, high))


def test_histogram_widget_disables_contrast_sync_for_duplicate_overlay_layers(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    first_layer = make_overlay_layer(name="first")
    second_layer = make_overlay_layer(name="second")
    viewer = LayerListDummyViewer([first_layer, second_layer])
    widget = make_widget_with_viewer_and_sdata(qtbot, viewer, sdata_blobs)
    register_overlay_layer(widget, first_layer, sdata_blobs)
    register_overlay_layer(widget, second_layer, sdata_blobs)
    _card_id, card = add_valid_histogram_card(widget)

    calculate_card(widget, qtbot, card)

    assert card.plot_widget._contrast_region is None
    assert card.plot_widget._curve_item is not None
    assert "multiple matching overlay layers" in card.status_label.text()


def test_histogram_widget_allows_two_cards_to_share_one_overlay_layer(qtbot, sdata_blobs: SpatialData) -> None:
    layer = make_overlay_layer()
    viewer = LayerListDummyViewer([layer])
    widget = make_widget_with_viewer_and_sdata(qtbot, viewer, sdata_blobs)
    register_overlay_layer(widget, layer, sdata_blobs)
    _first_card_id, first_card = add_valid_histogram_card(widget)
    _second_card_id, second_card = add_valid_histogram_card(widget)

    calculate_card(widget, qtbot, first_card)
    calculate_card(widget, qtbot, second_card)

    layer.contrast_limits = (0.25, 0.75)

    assert first_card.plot_widget._contrast_region is not None
    assert second_card.plot_widget._contrast_region is not None
    np.testing.assert_allclose(first_card.plot_widget._contrast_region.getRegion(), (0.25, 0.75))
    np.testing.assert_allclose(second_card.plot_widget._contrast_region.getRegion(), (0.25, 0.75))


def test_histogram_widget_does_not_duplicate_layer_callbacks_after_repeated_overlay_refreshes(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    layer = make_overlay_layer(contrast_limits=(0.1, 0.8))
    viewer = LayerListDummyViewer([layer])
    widget = make_widget_with_viewer_and_sdata(qtbot, viewer, sdata_blobs)
    register_overlay_layer(widget, layer, sdata_blobs)
    _card_id, card = add_valid_histogram_card(widget)
    calculate_card(widget, qtbot, card)

    for _ in range(3):
        widget.app_state.viewer_adapter.image_layers_changed.emit()

    contrast_updates: list[tuple[float, float] | None] = []
    original_set_contrast_limits = card.plot_widget.set_contrast_limits

    def record_contrast_limits(limits: tuple[float, float] | None) -> None:
        contrast_updates.append(limits)
        original_set_contrast_limits(limits)

    color_updates: list[str] = []
    assert card.overlay_row is not None
    original_set_color = card.overlay_row.color_button.set_color

    def record_color(color: str) -> None:
        color_updates.append(color)
        original_set_color(color)

    card.plot_widget.set_contrast_limits = record_contrast_limits  # type: ignore[method-assign]
    card.overlay_row.color_button.set_color = record_color  # type: ignore[method-assign]

    layer.contrast_limits = (0.2, 0.7)
    layer.colormap = "#123456"

    assert contrast_updates == [(0.2, 0.7)]
    assert color_updates == ["#123456"]


def test_histogram_widget_layer_removal_clears_contrast_sync_without_clearing_histogram(
    qtbot,
    sdata_blobs: SpatialData,
) -> None:
    layer = make_overlay_layer()
    viewer = LayerListDummyViewer([layer])
    widget = make_widget_with_viewer_and_sdata(qtbot, viewer, sdata_blobs)
    register_overlay_layer(widget, layer, sdata_blobs)
    _card_id, card = add_valid_histogram_card(widget)
    calculate_card(widget, qtbot, card)

    viewer.layers.remove(layer)

    assert card.contrast_sync_state is None
    assert card.plot_widget._contrast_region is None
    assert card.plot_widget._curve_item is not None
    assert "open this image in overlay mode" in card.status_label.text()


def test_histogram_widget_settings_change_clears_contrast_sync(qtbot, sdata_blobs: SpatialData) -> None:
    layer = make_overlay_layer()
    viewer = LayerListDummyViewer([layer])
    widget = make_widget_with_viewer_and_sdata(qtbot, viewer, sdata_blobs)
    register_overlay_layer(widget, layer, sdata_blobs)
    _card_id, card = add_valid_histogram_card(widget)
    calculate_card(widget, qtbot, card)

    card.bins_spin.setValue(512)

    assert card.contrast_sync_state is None
    assert card.plot_widget._contrast_region is None
    assert card.plot_widget._curve_item is None
    assert "Target or settings changed. Calculate again." in card.status_label.text()
