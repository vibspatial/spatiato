from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from qtpy.QtCore import QPoint, QPointF, Qt
from qtpy.QtGui import QNativeGestureEvent, QPalette, QPointingDevice, QWheelEvent
from qtpy.QtWidgets import QApplication, QLabel, QPushButton

from spatiato.core.histogram import HistogramResult, HistogramSettings, HistogramTarget
from spatiato.widgets.histogram import plot_widget as plot_widget_module
from spatiato.widgets.histogram.plot_widget import _HistogramPlotWidget, _ScientificYAxisItem
from spatiato.widgets.histogram.styles import (
    HISTOGRAM_BAR_FILL_COLOR,
    HISTOGRAM_CONTRAST_LINE_COLOR,
    HISTOGRAM_CONTRAST_REGION_ALPHA,
    HISTOGRAM_PERCENTILE_LINE_COLOR,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


def make_result(
    *,
    counts: np.ndarray | None = None,
    bin_edges: np.ndarray | None = None,
    settings: HistogramSettings | None = None,
    percentile_values: dict[float, float] | None = None,
) -> HistogramResult:
    target = HistogramTarget(coordinate_system="global", image_name="blobs_image", channel_name="0")
    resolved_settings = settings or HistogramSettings(scale="scale0")
    return HistogramResult(
        target=target,
        settings=resolved_settings,
        counts=np.array([2, 1]) if counts is None else counts,
        bin_edges=np.array([0.0, 0.25, 1.0]) if bin_edges is None else bin_edges,
        data_range=(0.0, 1.0),
        percentile_values={} if percentile_values is None else percentile_values,
        resolved_scale=resolved_settings.scale,
    )


def _view_axis_lower_limits(plot_widget: _HistogramPlotWidget) -> tuple[float, float]:
    limits = plot_widget._plot_item.getViewBox().state["limits"]
    return float(limits["xLimits"][0]), float(limits["yLimits"][0])


def test_histogram_plot_widget_renders_bars_from_bin_edges(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)

    plot_widget.set_histogram(make_result())

    bar_item = plot_widget._bar_item
    assert bar_item is not None
    np.testing.assert_allclose(bar_item.opts["x"], np.array([0.125, 0.625]))
    np.testing.assert_allclose(bar_item.opts["width"], np.array([0.25, 0.75]))
    np.testing.assert_allclose(bar_item.opts["height"], np.array([2.0, 1.0]))
    assert bar_item.opts["brush"].color().name().upper() == HISTOGRAM_BAR_FILL_COLOR.upper()
    assert plot_widget.findChild(QLabel, "histogram_plot_state_label") is None


def make_wide_result(*, log_y: bool = False) -> HistogramResult:
    """Return 40 bins of width 1 on [0, 40]: a peak of 10 bins, then a long low tail."""
    return make_result(
        counts=np.concatenate([np.full(10, 10_000.0), np.full(30, 30.0)]),
        bin_edges=np.linspace(0.0, 40.0, 41),
        settings=HistogramSettings(scale="scale0", log_y=log_y),
    )


def show_plot_widget(qtbot, plot_widget: _HistogramPlotWidget) -> None:
    plot_widget.resize(400, 240)
    plot_widget.show()
    qtbot.waitExposed(plot_widget)


class FakeWheelEvent:
    def __init__(
        self,
        *,
        delta: int,
        scene_pos: QPointF,
        orientation: Qt.Orientation = Qt.Orientation.Vertical,
        modifiers: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier,
        pixel_delta: QPoint | None = None,
        phase: Qt.ScrollPhase = Qt.ScrollPhase.NoScrollPhase,
    ) -> None:
        self._delta = delta
        self._scene_pos = scene_pos
        self._orientation = orientation
        self._modifiers = modifiers
        self._pixel_delta = QPoint(0, 0) if pixel_delta is None else pixel_delta
        self._phase = phase
        self.accepted: bool | None = None

    def phase(self) -> Qt.ScrollPhase:
        return self._phase

    def delta(self) -> int:
        return self._delta

    def scenePos(self) -> QPointF:
        return self._scene_pos

    def orientation(self) -> Qt.Orientation:
        return self._orientation

    def modifiers(self) -> Qt.KeyboardModifier:
        return self._modifiers

    def pixelDelta(self) -> QPoint:
        return self._pixel_delta

    def accept(self) -> None:
        self.accepted = True

    def ignore(self) -> None:
        self.accepted = False


def _view_x_range(plot_widget: _HistogramPlotWidget) -> np.ndarray:
    return np.asarray(plot_widget._view_box.viewRange()[0])


def _scene_position_at(plot_widget: _HistogramPlotWidget, x: float) -> QPointF:
    view_box = plot_widget._view_box
    y = float(np.mean(view_box.viewRange()[1]))
    return view_box.mapViewToScene(QPointF(x, y))


def test_histogram_plot_widget_limits_panning_and_zooming_to_the_histogram(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)

    plot_widget.set_histogram(make_wide_result())

    limits = plot_widget._view_box.state["limits"]
    np.testing.assert_allclose(limits["xLimits"], (-0.8, 40.8))
    assert limits["xRange"][0] == 10.0
    assert limits["yLimits"][0] == 0.0
    np.testing.assert_allclose(_view_x_range(plot_widget), (-0.8, 40.8))

    plot_widget._view_box.setXRange(-100.0, 10.0, padding=0.0)
    np.testing.assert_allclose(_view_x_range(plot_widget), (-0.8, 40.8))

    # A range narrower than 10 bins widens around its centre.
    plot_widget._view_box.setXRange(10.0, 11.0, padding=0.0)
    np.testing.assert_allclose(_view_x_range(plot_widget), (5.5, 15.5))


def test_histogram_plot_widget_widens_panning_to_reach_the_contrast_limits(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)
    plot_widget.set_histogram(make_wide_result())

    plot_widget.set_contrast_limits((-20.0, 30.0))

    np.testing.assert_allclose(plot_widget._view_box.state["limits"]["xLimits"], (-21.2, 41.2))
    # The whole histogram is still what the plot shows.
    np.testing.assert_allclose(_view_x_range(plot_widget), (-0.8, 40.8))

    plot_widget.set_contrast_limits(None)

    np.testing.assert_allclose(plot_widget._view_box.state["limits"]["xLimits"], (-0.8, 40.8))


def test_histogram_plot_widget_moves_intensity_only_and_only_with_a_histogram(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)
    assert plot_widget._view_box.state["mouseEnabled"] == [False, False]

    plot_widget.set_histogram(make_wide_result())
    assert plot_widget._view_box.state["mouseEnabled"] == [True, False]

    plot_widget.clear_histogram()
    assert plot_widget._view_box.state["mouseEnabled"] == [False, False]
    assert plot_widget._view_box.state["limits"]["xLimits"] == [None, None]


def test_histogram_plot_widget_fits_linear_counts_to_the_bars_in_view(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)
    plot_widget.set_histogram(make_wide_result())
    np.testing.assert_allclose(plot_widget._view_box.viewRange()[1], (0.0, 10_500.0))

    plot_widget._view_box.setXRange(15.0, 35.0, padding=0.0)

    np.testing.assert_allclose(plot_widget._view_box.viewRange()[1], (0.0, 31.5))


def test_histogram_plot_widget_fits_log_counts_to_the_bars_in_view(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)
    plot_widget.set_histogram(make_wide_result(log_y=True))
    np.testing.assert_allclose(plot_widget._view_box.viewRange()[1], (1.0, 4.0))

    plot_widget._view_box.setXRange(15.0, 35.0, padding=0.0)

    np.testing.assert_allclose(plot_widget._view_box.viewRange()[1], (1.0, 2.0))
    assert plot_widget._view_box.state["limits"]["yLimits"][0] == 1.0


def test_histogram_plot_widget_zooms_on_command_scroll_and_pans_on_sideways_scroll(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)
    show_plot_widget(qtbot, plot_widget)
    plot_widget.set_histogram(make_wide_result())
    view_box = plot_widget._view_box

    plain_scroll = FakeWheelEvent(delta=120, scene_pos=_scene_position_at(plot_widget, 20.0))
    view_box.wheelEvent(plain_scroll)
    assert plain_scroll.accepted is False
    np.testing.assert_allclose(_view_x_range(plot_widget), (-0.8, 40.8))

    zoom_scroll = FakeWheelEvent(
        delta=120,
        scene_pos=_scene_position_at(plot_widget, 20.0),
        modifiers=Qt.KeyboardModifier.ControlModifier,
    )
    view_box.wheelEvent(zoom_scroll)
    assert zoom_scroll.accepted is True
    factor = 1.02 ** (-120 / 8)
    np.testing.assert_allclose(_view_x_range(plot_widget), (20.0 - 20.8 * factor, 20.0 + 20.8 * factor), atol=0.05)

    view_box.setXRange(10.0, 20.0, padding=0.0)
    units_per_pixel = 10.0 / view_box.width()
    sideways_scroll = FakeWheelEvent(
        delta=40,
        scene_pos=_scene_position_at(plot_widget, 15.0),
        orientation=Qt.Orientation.Horizontal,
        pixel_delta=QPoint(40, 0),
    )
    view_box.wheelEvent(sideways_scroll)
    assert sideways_scroll.accepted is True
    np.testing.assert_allclose(_view_x_range(plot_widget), (10.0 - 40 * units_per_pixel, 20.0 - 40 * units_per_pixel))

    view_box.setXRange(10.0, 20.0, padding=0.0)
    shift_scroll = FakeWheelEvent(
        delta=-120,
        scene_pos=_scene_position_at(plot_widget, 15.0),
        modifiers=Qt.KeyboardModifier.ShiftModifier,
    )
    view_box.wheelEvent(shift_scroll)
    assert shift_scroll.accepted is True
    np.testing.assert_allclose(_view_x_range(plot_widget), (10.0 + 40 * units_per_pixel, 20.0 + 40 * units_per_pixel))


def test_histogram_plot_widget_leaves_a_plain_scroll_to_the_panel_around_it(qtbot) -> None:
    # Qt passes a wheel event that the plot leaves unaccepted on to the panel that holds the
    # plot. It never passes on an event sent from code, so this test checks the acceptance.
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)
    show_plot_widget(qtbot, plot_widget)
    plot_widget.set_histogram(make_wide_result())
    view_box = plot_widget._view_box
    graphics_view = plot_widget._plot_widget
    viewport = graphics_view.viewport()

    def send_wheel(scene_position: QPointF, *, modifiers: Qt.KeyboardModifier) -> bool:
        position = QPointF(graphics_view.mapFromScene(scene_position))
        event = QWheelEvent(
            position,
            QPointF(viewport.mapToGlobal(position.toPoint())),
            QPoint(0, 0),
            QPoint(0, -120),
            Qt.MouseButton.NoButton,
            modifiers,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        QApplication.sendEvent(viewport, event)
        return event.isAccepted()

    over_plot = view_box.sceneBoundingRect().center()
    over_axis = QPointF(over_plot.x(), view_box.sceneBoundingRect().bottom() + 12)
    for scene_position in (over_plot, over_axis):
        assert send_wheel(scene_position, modifiers=Qt.KeyboardModifier.NoModifier) is False
        np.testing.assert_allclose(_view_x_range(plot_widget), (-0.8, 40.8))

    view_box.setXRange(10.0, 30.0, padding=0.0)
    assert send_wheel(over_axis, modifiers=Qt.KeyboardModifier.ControlModifier) is True

    low, high = _view_x_range(plot_widget)
    assert high - low > 20.0


def test_histogram_plot_widget_says_how_to_zoom_after_a_plain_scroll(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)
    show_plot_widget(qtbot, plot_widget)
    hint = plot_widget.findChild(QLabel, "histogram_zoom_hint")
    assert hint is not None
    view_box = plot_widget._view_box
    scene_position = view_box.sceneBoundingRect().center()

    # Without a histogram, the plot leaves the wheel alone.
    view_box.wheelEvent(FakeWheelEvent(delta=-120, scene_pos=scene_position))
    assert hint.isHidden()

    plot_widget.set_histogram(make_wide_result())
    other_scrolls = (
        FakeWheelEvent(delta=-120, scene_pos=scene_position, modifiers=Qt.KeyboardModifier.ControlModifier),
        FakeWheelEvent(delta=-120, scene_pos=scene_position, modifiers=Qt.KeyboardModifier.ShiftModifier),
        FakeWheelEvent(delta=-40, scene_pos=scene_position, orientation=Qt.Orientation.Horizontal),
        FakeWheelEvent(delta=-120, scene_pos=scene_position, phase=Qt.ScrollPhase.ScrollMomentum),
    )
    for scroll in other_scrolls:
        view_box.wheelEvent(scroll)
        assert hint.isHidden()

    plain_scroll = FakeWheelEvent(delta=-120, scene_pos=scene_position)
    view_box.wheelEvent(plain_scroll)

    assert plain_scroll.accepted is False
    assert not hint.isHidden()
    expected_text = "Use ⌘ + scroll to zoom" if sys.platform == "darwin" else "Use Ctrl + scroll to zoom"
    assert hint.text() == expected_text
    assert hint.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    graphics_view = plot_widget._plot_widget
    plot_area_center = graphics_view.mapTo(plot_widget, graphics_view.mapFromScene(scene_position))
    assert abs(hint.geometry().center().x() - plot_area_center.x()) <= 1
    assert abs(hint.geometry().center().y() - plot_area_center.y()) <= 1


def test_histogram_plot_widget_zoom_hint_fades_out_until_the_next_plain_scroll(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)
    show_plot_widget(qtbot, plot_widget)
    plot_widget.set_histogram(make_wide_result())
    plot_widget._zoom_hint_timer.setInterval(10)
    hint = plot_widget._zoom_hint
    scene_position = plot_widget._view_box.sceneBoundingRect().center()

    plot_widget._view_box.wheelEvent(FakeWheelEvent(delta=-120, scene_pos=scene_position))
    assert not hint.isHidden()
    qtbot.waitUntil(hint.isHidden, timeout=2000)

    plot_widget._view_box.wheelEvent(FakeWheelEvent(delta=-120, scene_pos=scene_position))
    assert not hint.isHidden()
    assert plot_widget._zoom_hint_opacity.opacity() == 1.0

    plot_widget.clear_histogram()
    assert hint.isHidden()


def test_histogram_plot_widget_zooms_on_pinch(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)
    show_plot_widget(qtbot, plot_widget)
    plot_widget.set_histogram(make_wide_result())
    graphics_view = plot_widget._plot_widget
    position = QPointF(graphics_view.mapFromScene(_scene_position_at(plot_widget, 20.0)))

    pinch = QNativeGestureEvent(
        Qt.NativeGestureType.ZoomNativeGesture,
        QPointingDevice.primaryPointingDevice(),
        2,
        position,
        position,
        QPointF(graphics_view.viewport().mapToGlobal(position.toPoint())),
        0.25,
        QPointF(0.0, 0.0),
    )
    QApplication.sendEvent(graphics_view.viewport(), pinch)

    low, high = _view_x_range(plot_widget)
    np.testing.assert_allclose(high - low, 41.6 / 1.25, rtol=1e-6)
    assert low < 20.0 < high


def test_histogram_plot_widget_replaces_previous_bars(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)
    plot_widget.set_histogram(make_result())
    first_bar_item = plot_widget._bar_item

    plot_widget.set_histogram(make_result(counts=np.array([4, 3, 2]), bin_edges=np.array([0.0, 1.0, 2.0, 4.0])))

    assert first_bar_item is not plot_widget._bar_item
    assert first_bar_item not in plot_widget._plot_item.items
    assert sum(isinstance(item, pg.BarGraphItem) for item in plot_widget._plot_item.items) == 1
    assert plot_widget._bar_item is not None
    np.testing.assert_allclose(plot_widget._bar_item.opts["x"], np.array([0.5, 1.5, 3.0]))
    np.testing.assert_allclose(plot_widget._bar_item.opts["width"], np.array([1.0, 1.0, 2.0]))


def test_histogram_plot_widget_draws_unlabeled_percentile_markers(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)

    plot_widget.set_histogram(make_result(percentile_values={1.0: 0.1234, 99.0: 0.9876}))

    marker_lines = plot_widget._percentile_marker_lines
    assert len(marker_lines) == 2
    assert all(not line.movable for line in marker_lines)
    assert all(line.pen.style() == Qt.PenStyle.DashLine for line in marker_lines)
    assert all(line.pen.color().name().upper() == HISTOGRAM_PERCENTILE_LINE_COLOR.upper() for line in marker_lines)
    assert all(not hasattr(line, "label") for line in marker_lines)
    assert [line._tooltip_text for line in marker_lines] == ["p1 = 0.1234", "p99 = 0.9876"]
    assert all(line.toolTip() == "" for line in marker_lines)
    assert all(line.acceptHoverEvents() for line in marker_lines)
    assert all(line.hoverPen.width() > line.pen.width() for line in marker_lines)
    assert all(line.hoverPen.color().name().upper() == HISTOGRAM_PERCENTILE_LINE_COLOR.upper() for line in marker_lines)


def test_histogram_plot_widget_percentile_tooltip_uses_hover_event(qtbot, monkeypatch) -> None:
    shown_tooltips: list[tuple[QPoint, str]] = []
    hidden_tooltips: list[bool] = []
    applied_palettes: list[QPalette] = []

    class FakeToolTip:
        @staticmethod
        def palette() -> QPalette:
            return QPalette()

        @staticmethod
        def setPalette(palette: QPalette) -> None:
            applied_palettes.append(palette)

        @staticmethod
        def showText(pos: QPoint, text: str) -> None:
            shown_tooltips.append((pos, text))

        @staticmethod
        def hideText() -> None:
            hidden_tooltips.append(True)

    class FakeScreenPos:
        def toQPoint(self) -> QPoint:
            return QPoint(12, 34)

    class FakeHoverEvent:
        def __init__(self, *, exit_event: bool) -> None:
            self._exit_event = exit_event

        def isExit(self) -> bool:
            return self._exit_event

        def screenPos(self) -> FakeScreenPos:
            return FakeScreenPos()

    monkeypatch.setattr(plot_widget_module, "QToolTip", FakeToolTip)
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)
    plot_widget.set_histogram(make_result(percentile_values={50.0: 0.5}))
    marker_line = plot_widget._percentile_marker_lines[0]

    marker_line.hoverEvent(FakeHoverEvent(exit_event=False))

    assert marker_line.mouseHovering is True
    assert len(applied_palettes) == 1
    assert len(shown_tooltips) == 1
    assert shown_tooltips[0][0] == QPoint(12, 34)
    assert "p50 = 0.5" in shown_tooltips[0][1]
    assert "background-color: #343944" in shown_tooltips[0][1]
    assert "border: 1px solid #f0c36a" in shown_tooltips[0][1]

    marker_line.hoverEvent(FakeHoverEvent(exit_event=True))

    assert marker_line.mouseHovering is False
    assert hidden_tooltips == [True]


def test_histogram_plot_widget_omits_out_of_range_percentile_markers(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)

    plot_widget.set_histogram(make_result(percentile_values={1.0: -1.0, 50.0: 0.5, 99.0: 2.0}))

    marker_lines = plot_widget._percentile_marker_lines
    assert len(marker_lines) == 1
    np.testing.assert_allclose(marker_lines[0].value(), 0.5)
    assert not hasattr(marker_lines[0], "label")


def test_histogram_plot_widget_clears_percentile_markers(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)
    plot_widget.set_histogram(make_result(percentile_values={50.0: 0.5}))
    marker_line = plot_widget._percentile_marker_lines[0]

    plot_widget.set_histogram(make_result())

    assert plot_widget._percentile_marker_lines == []
    assert marker_line not in plot_widget._plot_item.items


def test_histogram_plot_widget_reset_view_restores_fitted_range(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)
    plot_widget.set_histogram(make_wide_result())
    fitted_range = plot_widget._plot_item.viewRange()

    plot_widget._plot_item.setXRange(20.0, 30.0, padding=0.0)
    plot_widget.reset_view()

    reset_range = plot_widget._plot_item.viewRange()
    np.testing.assert_allclose(reset_range[0], fitted_range[0])
    np.testing.assert_allclose(reset_range[1], fitted_range[1])


def test_histogram_plot_widget_double_click_shows_the_whole_histogram(qtbot) -> None:
    class FakeClickEvent:
        accepted = False

        def double(self) -> bool:
            return True

        def button(self) -> Qt.MouseButton:
            return Qt.MouseButton.LeftButton

        def accept(self) -> None:
            self.accepted = True

    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)
    plot_widget.set_histogram(make_wide_result())
    plot_widget._view_box.setXRange(20.0, 30.0, padding=0.0)
    click = FakeClickEvent()

    plot_widget._view_box.mouseClickEvent(click)

    assert click.accepted
    np.testing.assert_allclose(_view_x_range(plot_widget), (-0.8, 40.8))


def test_histogram_plot_widget_shows_a_reset_zoom_button_while_zoomed_in(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)
    show_plot_widget(qtbot, plot_widget)
    button = plot_widget.findChild(QPushButton, "histogram_reset_zoom_button")
    assert button is not None
    assert button.isHidden()

    plot_widget.set_histogram(make_wide_result())
    assert button.isHidden()

    plot_widget._view_box.setXRange(20.0, 30.0, padding=0.0)
    assert not button.isHidden()
    assert button.text() == "Reset zoom"
    assert button.geometry().right() < plot_widget.width()
    assert button.geometry().top() > 0

    qtbot.mouseClick(button, Qt.MouseButton.LeftButton)

    assert button.isHidden()
    np.testing.assert_allclose(_view_x_range(plot_widget), (-0.8, 40.8))

    plot_widget._view_box.setXRange(20.0, 30.0, padding=0.0)
    plot_widget.clear_histogram()
    assert button.isHidden()


def test_histogram_plot_widget_applies_log_y_and_density_label(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)
    settings = HistogramSettings(scale="scale0", density=True, log_y=True)

    plot_widget.set_histogram(make_result(settings=settings))

    assert plot_widget._plot_item.ctrl.logYCheck.isChecked()
    assert plot_widget._plot_item.getAxis("left").labelText == "Density"


def test_histogram_plot_widget_log_y_uses_positive_log_bar_coordinates(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)
    settings = HistogramSettings(scale="scale0", log_y=True)

    plot_widget.set_histogram(
        make_result(
            counts=np.array([0, 10, 100_000]),
            bin_edges=np.array([0.0, 1.0, 2.0, 3.0]),
            settings=settings,
        )
    )

    bar_item = plot_widget._bar_item
    assert bar_item is not None
    np.testing.assert_allclose(bar_item.opts["x"], np.array([1.5, 2.5]))
    np.testing.assert_allclose(bar_item.opts["width"], np.array([1.0, 1.0]))
    np.testing.assert_allclose(bar_item.opts["y0"], np.array([1.0, 1.0]))
    np.testing.assert_allclose(bar_item.opts["y1"], np.array([1.0, 5.0]))
    assert bar_item.opts["height"] is None
    np.testing.assert_allclose(plot_widget._plot_item.viewRange()[1], np.array([1.0, 5.0]))


def test_histogram_plot_widget_log_y_switch_avoids_axis_overflow_warning(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)
    plot_widget.set_histogram(
        make_result(
            counts=np.array([500_000]),
            bin_edges=np.array([0.0, 1.0]),
        )
    )

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always", RuntimeWarning)
        plot_widget.set_histogram(
            make_result(
                counts=np.array([10, 100_000]),
                bin_edges=np.array([0.0, 1.0, 2.0]),
                settings=HistogramSettings(scale="scale0", log_y=True),
            )
        )

    assert not any("overflow encountered in power" in str(warning.message) for warning in caught_warnings)


def test_histogram_plot_widget_uses_scientific_y_axis_for_large_counts(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)

    assert isinstance(plot_widget._plot_item.getAxis("left"), _ScientificYAxisItem)

    plot_widget.set_histogram(
        make_result(
            counts=np.array([250_000, 500_000]),
            bin_edges=np.array([0.0, 0.5, 1.0]),
        )
    )

    axis = plot_widget._plot_item.getAxis("left")
    assert axis.tickStrings([0, 100_000, 500_000], 1.0, 100_000) == ["0", "1e5", "5e5"]


def test_histogram_plot_widget_uses_scientific_ticks_for_small_density_values(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)

    plot_widget.set_histogram(
        make_result(
            counts=np.array([0.001, 0.00001]),
            bin_edges=np.array([0.0, 0.5, 1.0]),
            settings=HistogramSettings(scale="scale0", density=True),
        )
    )

    axis = plot_widget._plot_item.getAxis("left")
    assert axis.autoSIPrefix is False
    assert "(x" not in axis.labelString()
    assert axis.tickStrings([0.001, 0.00001], 1.0, 0.001) == ["1e-3", "1e-5"]


def test_histogram_plot_widget_uses_scientific_ticks_for_log_density_values(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)

    plot_widget.set_histogram(
        make_result(
            counts=np.array([0.0001, 0.000001, 0.00000001]),
            bin_edges=np.array([0.0, 1.0, 2.0, 3.0]),
            settings=HistogramSettings(scale="scale0", density=True, log_y=True),
        )
    )

    axis = plot_widget._plot_item.getAxis("left")
    x_lower_limit, y_lower_limit = _view_axis_lower_limits(plot_widget)
    assert x_lower_limit < 0.0
    assert y_lower_limit == -8.0
    assert axis.tickStrings([-4, -6, -8], 1.0, 1.0) == ["1e-4", "1e-6", "1e-8"]


def test_histogram_plot_widget_log_y_uses_sparse_readable_tick_labels(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)

    axis = plot_widget._plot_item.getAxis("left")
    axis.setLogMode(True)
    tick_levels = axis.tickValues(-8.8, -7.65, 280)

    label_ticks = tick_levels[0][1]
    assert axis.style["maxTextLevel"] == 0
    assert axis.tickStrings(label_ticks, 1.0, 1.0) == ["2e-9", "5e-9", "1e-8", "2e-8"]
    assert len(tick_levels) == 2
    assert len(tick_levels[1][1]) > len(label_ticks)


def test_histogram_plot_widget_clear_does_not_render_plot_messages(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)

    plot_widget.set_histogram(make_result(settings=HistogramSettings(scale="scale0", log_y=True)))
    plot_widget.clear_histogram()

    assert plot_widget._bar_item is None
    assert not plot_widget._plot_item.ctrl.logYCheck.isChecked()
    assert plot_widget.findChild(QLabel, "histogram_plot_state_label") is None

    plot_widget.set_histogram(make_result(settings=HistogramSettings(scale="scale0", log_y=True)))
    plot_widget.clear_histogram()

    assert plot_widget._bar_item is None
    assert not plot_widget._plot_item.ctrl.logYCheck.isChecked()
    assert plot_widget.findChild(QLabel, "histogram_plot_state_label") is None


def test_histogram_plot_widget_set_contrast_limits_creates_and_updates_region(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)

    plot_widget.set_contrast_limits((0.8, 0.2))

    region = plot_widget._contrast_region
    assert region is not None
    assert region in plot_widget._plot_item.items
    np.testing.assert_allclose(region.getRegion(), (0.2, 0.8))
    assert region.brush.color().alpha() == HISTOGRAM_CONTRAST_REGION_ALPHA
    assert region.lines[0].pen.color().name().upper() == HISTOGRAM_CONTRAST_LINE_COLOR.upper()

    plot_widget.set_contrast_limits((0.1, 0.9))

    assert plot_widget._contrast_region is region
    np.testing.assert_allclose(region.getRegion(), (0.1, 0.9))


def test_histogram_plot_widget_clear_contrast_limits_keeps_histogram_bars(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)
    plot_widget.set_histogram(make_result())
    bar_item = plot_widget._bar_item
    plot_widget.set_contrast_limits((0.1, 0.9))

    plot_widget.set_contrast_limits(None)

    assert plot_widget._bar_item is bar_item
    assert plot_widget._contrast_region is None
    assert bar_item in plot_widget._plot_item.items


def test_histogram_plot_widget_programmatic_contrast_update_does_not_emit(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)
    emitted_limits: list[tuple[float, float]] = []
    plot_widget.contrast_limits_dragged.connect(lambda low, high: emitted_limits.append((low, high)))

    plot_widget.set_contrast_limits((0.1, 0.9))
    plot_widget.set_contrast_limits((0.2, 0.8))

    assert emitted_limits == []


def test_histogram_plot_widget_changed_contrast_region_emits_limits(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)
    emitted_limits: list[tuple[float, float]] = []
    plot_widget.contrast_limits_dragged.connect(lambda low, high: emitted_limits.append((low, high)))
    plot_widget.set_contrast_limits((0.1, 0.9))
    assert plot_widget._contrast_region is not None

    plot_widget._contrast_region.setRegion((0.25, 0.75))

    assert emitted_limits == [(0.25, 0.75)]


def test_pyqtgraph_imports_stay_out_of_core_and_controller() -> None:
    core_source = (_REPO_ROOT / "src/spatiato/core/histogram.py").read_text()
    controller_source = (_REPO_ROOT / "src/spatiato/widgets/histogram/controller.py").read_text()

    assert "pyqtgraph" not in core_source
    assert "pyqtgraph" not in controller_source
