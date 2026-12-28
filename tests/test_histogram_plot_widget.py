from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from qtpy.QtCore import QPoint, QPointF, Qt
from qtpy.QtGui import QFont, QNativeGestureEvent, QPalette, QPointingDevice, QWheelEvent
from qtpy.QtWidgets import QApplication, QLabel, QPushButton

from spatiato.core.histogram import HistogramResult, HistogramSettings, HistogramTarget
from spatiato.widgets.histogram import plot_widget as plot_widget_module
from spatiato.widgets.histogram.plot_widget import _CountAxisItem, _HistogramPlotWidget
from spatiato.widgets.histogram.styles import (
    HISTOGRAM_CLIPPED_SHADE_ALPHA,
    HISTOGRAM_CONTRAST_LINE_COLOR,
    HISTOGRAM_CURVE_FILL_ALPHA_DARK,
    HISTOGRAM_CURVE_FILL_ALPHA_LIGHT,
    HISTOGRAM_DEFAULT_CURVE_COLOR,
    HISTOGRAM_PERCENTILE_LINE_COLOR,
    HISTOGRAM_PLOT_PANEL_COLOR,
    HISTOGRAM_PLOT_PANEL_PROPERTY,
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


def _curve_pen_color(plot_widget: _HistogramPlotWidget) -> str:
    assert plot_widget._curve_item is not None
    return plot_widget._curve_item.opts["pen"].color().name().upper()


def _curve_fill_color(plot_widget: _HistogramPlotWidget) -> tuple[str, int]:
    assert plot_widget._curve_item is not None
    color = plot_widget._curve_item.opts["brush"].color()
    return color.name().upper(), color.alpha()


def test_histogram_plot_widget_draws_a_filled_step_curve_over_the_bins(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)

    plot_widget.set_histogram(make_result())

    curve = plot_widget._curve_item
    assert curve is not None
    curve_x, curve_y = curve.getData()
    np.testing.assert_allclose(curve_x, np.array([0.0, 0.25, 1.0]))
    np.testing.assert_allclose(curve_y, np.array([2.0, 1.0]))
    assert curve.opts["stepMode"] == "center"
    assert curve.opts["fillLevel"] == 0.0
    assert _curve_pen_color(plot_widget) == HISTOGRAM_DEFAULT_CURVE_COLOR.upper()
    assert _curve_fill_color(plot_widget)[0] == HISTOGRAM_DEFAULT_CURVE_COLOR.upper()
    assert plot_widget.findChild(QLabel, "histogram_plot_state_label") is None


def test_histogram_plot_widget_is_a_dark_panel_of_its_own(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)
    # The card renames each plot, so the panel style keys on a property, not on the object name.
    plot_widget.setObjectName("histogram_plot_widget_card")
    show_plot_widget(qtbot, plot_widget)

    assert plot_widget.property(HISTOGRAM_PLOT_PANEL_PROPERTY) == "true"
    assert plot_widget.testAttribute(Qt.WidgetAttribute.WA_StyledBackground)
    # The middle of the panel, between the caption and the plot's axes, shows the panel color.
    caption = plot_widget.findChild(QLabel, "histogram_plot_caption")
    assert caption is not None
    image = plot_widget.grab().toImage()
    ratio = image.devicePixelRatio()
    probe_x = int((caption.geometry().right() + 20) * ratio)
    probe_y = int(caption.geometry().center().y() * ratio)
    assert image.pixelColor(probe_x, probe_y).name().upper() == HISTOGRAM_PLOT_PANEL_COLOR.upper()


def test_histogram_plot_widget_draws_the_curve_in_the_channel_color(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)

    # A colour set before the histogram is drawn applies to it.
    plot_widget.set_channel_color("#FF00FF")
    plot_widget.set_histogram(make_result())
    assert _curve_pen_color(plot_widget) == "#FF00FF"
    assert _curve_fill_color(plot_widget)[0] == "#FF00FF"

    # A colour set afterwards restyles the curve that is there.
    curve = plot_widget._curve_item
    plot_widget.set_channel_color("#00FFFF")
    assert plot_widget._curve_item is curve
    assert _curve_pen_color(plot_widget) == "#00FFFF"

    # And it stays for the next histogram.
    plot_widget.set_histogram(make_result(counts=np.array([4, 3])))
    assert _curve_pen_color(plot_widget) == "#00FFFF"

    plot_widget.set_channel_color(None)
    assert _curve_pen_color(plot_widget) == HISTOGRAM_DEFAULT_CURVE_COLOR.upper()


def test_histogram_plot_widget_fills_bright_channel_colors_more_lightly(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)
    plot_widget.set_histogram(make_result())

    fill_alphas: dict[str, int] = {}
    for color in ("#000000", "#1E90FF", "#00FFFF", "#FFFFFF"):
        plot_widget.set_channel_color(color)
        fill_alphas[color] = _curve_fill_color(plot_widget)[1]

    assert fill_alphas["#000000"] == HISTOGRAM_CURVE_FILL_ALPHA_DARK
    assert fill_alphas["#FFFFFF"] == HISTOGRAM_CURVE_FILL_ALPHA_LIGHT
    assert HISTOGRAM_CURVE_FILL_ALPHA_DARK > fill_alphas["#1E90FF"] > fill_alphas["#00FFFF"]
    assert fill_alphas["#00FFFF"] > HISTOGRAM_CURVE_FILL_ALPHA_LIGHT


def make_wide_result(*, log_y: bool = False) -> HistogramResult:
    """Return 40 bins of width 1 on [0, 40]: a peak of 10 bins, then a long low tail."""
    return make_result(
        counts=np.concatenate([np.full(10, 10_000.0), np.full(30, 30.0)]),
        bin_edges=np.linspace(0.0, 40.0, 41),
        settings=HistogramSettings(scale="scale0", log_y=log_y),
    )


def show_plot_widget(qtbot, plot_widget: _HistogramPlotWidget) -> None:
    plot_widget.resize(400, 240)
    with qtbot.waitExposed(plot_widget):
        plot_widget.show()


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
    # The highest visible count leaves 0.15 decades free above it.
    np.testing.assert_allclose(plot_widget._view_box.viewRange()[1], (1.0, 4.15))

    plot_widget._view_box.setXRange(15.0, 35.0, padding=0.0)

    np.testing.assert_allclose(plot_widget._view_box.viewRange()[1], (1.0, np.log10(30.0) + 0.15))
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


def test_histogram_plot_widget_replaces_previous_curve(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)
    plot_widget.set_histogram(make_result())
    first_curve_item = plot_widget._curve_item

    plot_widget.set_histogram(make_result(counts=np.array([4, 3, 2]), bin_edges=np.array([0.0, 1.0, 2.0, 4.0])))

    assert first_curve_item is not plot_widget._curve_item
    assert first_curve_item not in plot_widget._plot_item.items
    assert sum(isinstance(item, pg.PlotCurveItem) for item in plot_widget._plot_item.items) == 1
    assert plot_widget._curve_item is not None
    curve_x, curve_y = plot_widget._curve_item.getData()
    np.testing.assert_allclose(curve_x, np.array([0.0, 1.0, 2.0, 4.0]))
    np.testing.assert_allclose(curve_y, np.array([4.0, 3.0, 2.0]))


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

    plot_geometry = plot_widget._plot_widget.geometry()
    plot_widget._view_box.setXRange(20.0, 30.0, padding=0.0)
    assert not button.isHidden()
    assert button.text() == "Reset zoom"
    # The button sits in the caption row, right of the caption and above the plot, which does not move.
    caption = plot_widget.findChild(QLabel, "histogram_plot_caption")
    assert caption is not None
    assert button.geometry().left() > caption.geometry().right()
    assert button.geometry().right() <= plot_widget.width()
    assert button.geometry().bottom() < plot_widget._plot_widget.geometry().top()
    assert plot_widget._plot_widget.geometry() == plot_geometry

    qtbot.mouseClick(button, Qt.MouseButton.LeftButton)

    assert button.isHidden()
    np.testing.assert_allclose(_view_x_range(plot_widget), (-0.8, 40.8))

    plot_widget._view_box.setXRange(20.0, 30.0, padding=0.0)
    plot_widget.clear_histogram()
    assert button.isHidden()


def test_histogram_plot_widget_captions_the_count_axis(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)
    caption = plot_widget.findChild(QLabel, "histogram_plot_caption")
    assert caption is not None
    assert caption.text() == "Count"

    plot_widget.set_histogram(make_result(settings=HistogramSettings(scale="scale0", density=True, log_y=True)))

    assert plot_widget._plot_item.ctrl.logYCheck.isChecked()
    assert caption.text() == "Density, log scale"
    # The caption replaces the axis titles.
    assert not plot_widget._plot_item.getAxis("left").label.isVisible()
    assert not plot_widget._plot_item.getAxis("bottom").label.isVisible()

    plot_widget.set_histogram(make_result(settings=HistogramSettings(scale="scale0", log_y=True)))
    assert caption.text() == "Count, log scale"

    plot_widget.clear_histogram()
    assert caption.text() == "Count"


def test_histogram_plot_widget_log_y_steps_at_log_counts_from_the_base(qtbot) -> None:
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

    curve = plot_widget._curve_item
    assert curve is not None
    curve_x, curve_y = curve.getData()
    np.testing.assert_allclose(curve_x, np.array([0.0, 1.0, 2.0, 3.0]))
    # The empty bin drops to the base: the decade of the smallest count.
    np.testing.assert_allclose(curve_y, np.array([1.0, 1.0, 5.0]))
    assert curve.opts["fillLevel"] == 1.0
    np.testing.assert_allclose(plot_widget._plot_item.viewRange()[1], np.array([1.0, 5.15]))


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


def test_histogram_plot_widget_labels_large_counts_with_suffixes(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)

    assert isinstance(plot_widget._plot_item.getAxis("left"), _CountAxisItem)

    plot_widget.set_histogram(
        make_result(
            counts=np.array([250_000, 500_000]),
            bin_edges=np.array([0.0, 0.5, 1.0]),
        )
    )

    axis = plot_widget._plot_item.getAxis("left")
    assert axis.tickStrings([0, 100_000, 500_000], 1.0, 100_000) == ["0", "100k", "500k"]
    assert axis.tickStrings([1_000_000, 2_500_000], 1.0, 1_500_000) == ["1M", "2.5M"]


def test_histogram_plot_widget_labels_intensities_shortly(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)
    axis = plot_widget._plot_item.getAxis("bottom")

    assert axis.autoSIPrefix is False
    assert axis.tickStrings([0, 20_000, 40_000], 1.0, 20_000) == ["0", "20k", "40k"]
    # Zero comes out of the tick spacing as a rounding error, and is still labelled zero.
    assert axis.tickStrings([-0.1, 3 * 0.1 - 0.3, 0.1], 1.0, 0.1) == ["-0.1", "0", "0.1"]


def test_histogram_plot_widget_spaces_intensity_labels_by_the_axis_length(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)
    axis = plot_widget._plot_item.getAxis("bottom")

    # One step of labels only, at least 40 pixels apart: no finer step of 1k between them.
    assert axis.tickSpacing(0.0, 12_000.0, 340) == [(2000.0, 0.0)]
    assert axis.tickSpacing(0.0, 11_200.0, 272) == [(2000.0, 0.0)]
    assert axis.tickSpacing(0.0, 12_000.0, 700) == [(1000.0, 0.0)]
    assert axis.tickSpacing(0.0, 12_000.0, 120) == [(5000.0, 0.0)]
    assert axis.tickSpacing(0.0, 1.0, 340) == [(0.2, 0.0)]
    assert axis.tickSpacing(5.0, 5.0, 340) == []


def test_histogram_plot_widget_draws_tick_labels_smaller_than_its_font(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)
    font = QFont(plot_widget.font())
    font.setPointSizeF(14.0)

    plot_widget.setFont(font)

    for axis_name in ("bottom", "left"):
        assert plot_widget._plot_item.getAxis(axis_name).style["tickFont"].pointSizeF() == 12.5

    font.setPointSizeF(9.0)
    plot_widget.setFont(font)

    assert plot_widget._plot_item.getAxis("left").style["tickFont"].pointSizeF() == 8.0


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


def test_histogram_plot_widget_log_y_labels_every_decade_up_to_eight_decades(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)

    axis = plot_widget._plot_item.getAxis("left")
    axis.setLogMode(True)

    # Counts from 1 to a few million, as for a typical image: a label at every decade.
    label_ticks = axis.tickValues(0.0, 6.45, 216)[0][1]
    assert axis.tickStrings(label_ticks, 1.0, 1.0) == ["1", "10", "100", "1k", "10k", "100k", "1M"]
    # More than eight decades: a label at every second decade.
    label_ticks = axis.tickValues(0.0, 9.5, 216)[0][1]
    assert axis.tickStrings(label_ticks, 1.0, 1.0) == ["1", "100", "10k", "1M", "100M"]


def test_histogram_plot_widget_clear_does_not_render_plot_messages(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)

    plot_widget.set_histogram(make_result(settings=HistogramSettings(scale="scale0", log_y=True)))
    plot_widget.clear_histogram()

    assert plot_widget._curve_item is None
    assert not plot_widget._plot_item.ctrl.logYCheck.isChecked()
    assert plot_widget.findChild(QLabel, "histogram_plot_state_label") is None

    plot_widget.set_histogram(make_result(settings=HistogramSettings(scale="scale0", log_y=True)))
    plot_widget.clear_histogram()

    assert plot_widget._curve_item is None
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
    # The region is not filled: the histogram fades into the panel outside it instead.
    assert region.brush.style() == Qt.BrushStyle.NoBrush
    shade = plot_widget._clipped_shade
    assert shade is not None
    assert shade in plot_widget._plot_item.items
    np.testing.assert_allclose(shade.limits, (0.2, 0.8))
    shade_color = shade._brush.color()
    assert shade_color.name().upper() == HISTOGRAM_PLOT_PANEL_COLOR.upper()
    assert shade_color.alpha() == HISTOGRAM_CLIPPED_SHADE_ALPHA
    for line in region.lines:
        assert line.pen.color().name().upper() == HISTOGRAM_CONTRAST_LINE_COLOR.upper()
        # Thin lines only, without handle markers.
        assert line.markers == []

    plot_widget.set_contrast_limits((0.1, 0.9))

    assert plot_widget._contrast_region is region
    assert plot_widget._clipped_shade is shade
    np.testing.assert_allclose(region.getRegion(), (0.1, 0.9))
    np.testing.assert_allclose(shade.limits, (0.1, 0.9))


def test_histogram_plot_widget_clipped_shade_follows_a_dragged_contrast_limit(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)
    plot_widget.set_histogram(make_result())
    plot_widget.set_contrast_limits((0.1, 0.9))
    region = plot_widget._contrast_region
    shade = plot_widget._clipped_shade
    assert region is not None
    assert shade is not None

    region.lines[1].setValue(0.6)

    np.testing.assert_allclose(shade.limits, (0.1, 0.6))


def test_histogram_plot_widget_stops_dragged_contrast_lines_at_the_histogram_ends(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)
    emitted_limits: list[tuple[float, float]] = []
    plot_widget.contrast_limits_dragged.connect(lambda low, high: emitted_limits.append((low, high)))
    plot_widget.set_histogram(make_wide_result())
    plot_widget.set_contrast_limits((5.0, 30.0))
    region = plot_widget._contrast_region
    assert region is not None

    region.lines[0].setValue(-20.0)
    region.lines[1].setValue(100.0)

    np.testing.assert_allclose(region.getRegion(), (0.0, 40.0))
    np.testing.assert_allclose(emitted_limits[-1], (0.0, 40.0))
    assert min(low for low, _high in emitted_limits) == 0.0
    assert max(high for _low, high in emitted_limits) == 40.0
    # Panning still stops at the histogram, as the lines do not go past it.
    np.testing.assert_allclose(plot_widget._view_box.state["limits"]["xLimits"], (-0.8, 40.8))


def test_histogram_plot_widget_keeps_contrast_limits_set_outside_the_histogram(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)
    plot_widget.set_histogram(make_wide_result())

    plot_widget.set_contrast_limits((-20.0, 30.0))
    region = plot_widget._contrast_region
    assert region is not None

    np.testing.assert_allclose(region.getRegion(), (-20.0, 30.0))

    region.lines[0].setValue(-30.0)

    np.testing.assert_allclose(region.getRegion(), (-20.0, 30.0))

    region.lines[0].setValue(-10.0)

    np.testing.assert_allclose(region.getRegion(), (-10.0, 30.0))


def test_histogram_plot_widget_moves_the_contrast_line_ends_with_a_new_histogram(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)
    emitted_limits: list[tuple[float, float]] = []
    plot_widget.contrast_limits_dragged.connect(lambda low, high: emitted_limits.append((low, high)))
    plot_widget.set_histogram(make_result())
    plot_widget.set_contrast_limits((0.1, 0.9))
    region = plot_widget._contrast_region
    assert region is not None

    plot_widget.set_histogram(make_wide_result())

    np.testing.assert_allclose(region.getRegion(), (0.1, 0.9))
    assert emitted_limits == []

    region.lines[1].setValue(35.0)

    np.testing.assert_allclose(region.getRegion(), (0.1, 35.0))


def test_histogram_plot_widget_does_not_bound_contrast_lines_without_a_histogram(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)
    plot_widget.set_contrast_limits((0.1, 0.9))
    region = plot_widget._contrast_region
    assert region is not None

    region.lines[0].setValue(-5.0)

    np.testing.assert_allclose(region.getRegion(), (-5.0, 0.9))


def test_histogram_plot_widget_clear_contrast_limits_keeps_histogram_curve(qtbot) -> None:
    plot_widget = _HistogramPlotWidget()
    qtbot.addWidget(plot_widget)
    plot_widget.set_histogram(make_result())
    curve_item = plot_widget._curve_item
    plot_widget.set_contrast_limits((0.1, 0.9))
    shade = plot_widget._clipped_shade

    plot_widget.set_contrast_limits(None)

    assert plot_widget._curve_item is curve_item
    assert plot_widget._contrast_region is None
    assert plot_widget._clipped_shade is None
    assert shade not in plot_widget._plot_item.items
    assert curve_item in plot_widget._plot_item.items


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
