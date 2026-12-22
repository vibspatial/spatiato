"""The icons that Spatiato's widgets paint, and the header logo."""

from __future__ import annotations

from qtpy.QtCore import QByteArray, QPointF, QRectF, Qt
from qtpy.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from qtpy.QtSvg import QSvgRenderer
from qtpy.QtWidgets import QLabel

from spatiato._resources import get_logo_path
from spatiato.widgets.common.theme import WIDGET_SURFACE_COLOR, WIDGET_TEXT_COLOR, WIDGET_WARNING_TEXT_COLOR

DISCLOSURE_CHEVRON_SIZE = 14
PLUS_ICON_SIZE = 14
VISIBILITY_EYE_ICON_SIZE = 16
WARNING_ICON_SIZE = 16
HEADER_LOGO_WIDTH = 220
LOGO_NAVY_COLOR = "#10244B"
LOGO_DARK_SURFACE_COLOR = WIDGET_TEXT_COLOR


def create_disclosure_chevron_icon(*, expanded: bool, color: str = WIDGET_TEXT_COLOR) -> QIcon:
    pixmap = QPixmap(DISCLOSURE_CHEVRON_SIZE, DISCLOSURE_CHEVRON_SIZE)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(QColor(color))
    pen.setWidthF(2.0)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)

    if expanded:
        painter.drawLine(QPointF(3.5, 5.0), QPointF(7.0, 8.5))
        painter.drawLine(QPointF(7.0, 8.5), QPointF(10.5, 5.0))
    else:
        painter.drawLine(QPointF(5.0, 3.5), QPointF(8.5, 7.0))
        painter.drawLine(QPointF(8.5, 7.0), QPointF(5.0, 10.5))

    painter.end()
    return QIcon(pixmap)


def create_plus_icon(*, color: str = WIDGET_TEXT_COLOR) -> QIcon:
    """Return a plus sign, for a button that adds an item."""
    pixmap = QPixmap(PLUS_ICON_SIZE, PLUS_ICON_SIZE)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(QColor(color))
    pen.setWidthF(2.0)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)

    middle = PLUS_ICON_SIZE / 2
    painter.drawLine(QPointF(middle, 2.5), QPointF(middle, PLUS_ICON_SIZE - 2.5))
    painter.drawLine(QPointF(2.5, middle), QPointF(PLUS_ICON_SIZE - 2.5, middle))

    painter.end()
    return QIcon(pixmap)


def create_visibility_eye_icon(*, visible: bool, color: str = WIDGET_TEXT_COLOR) -> QIcon:
    """Return a compact open-eye or crossed-eye icon."""
    pixmap = QPixmap(VISIBILITY_EYE_ICON_SIZE, VISIBILITY_EYE_ICON_SIZE)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(QColor(color))
    pen.setWidthF(1.6)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)

    eye = QPainterPath()
    eye.moveTo(1.5, 8.0)
    eye.cubicTo(4.0, 3.4, 7.0, 2.8, 8.0, 2.8)
    eye.cubicTo(9.0, 2.8, 12.0, 3.4, 14.5, 8.0)
    eye.cubicTo(12.0, 12.6, 9.0, 13.2, 8.0, 13.2)
    eye.cubicTo(7.0, 13.2, 4.0, 12.6, 1.5, 8.0)
    painter.drawPath(eye)
    painter.drawEllipse(QPointF(8.0, 8.0), 2.1, 2.1)

    if not visible:
        outline_pen = QPen(QColor(WIDGET_SURFACE_COLOR))
        outline_pen.setWidthF(3.8)
        outline_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(outline_pen)
        painter.drawLine(QPointF(2.2, 2.2), QPointF(13.8, 13.8))
        painter.setPen(pen)
        painter.drawLine(QPointF(2.2, 2.2), QPointF(13.8, 13.8))

    painter.end()
    return QIcon(pixmap)


def create_warning_icon(*, color: str = WIDGET_WARNING_TEXT_COLOR) -> QIcon:
    """Return a compact warning triangle with an exclamation mark."""
    pixmap = QPixmap(WARNING_ICON_SIZE, WARNING_ICON_SIZE)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(QColor(color))
    pen.setWidthF(1.6)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)

    triangle = QPainterPath()
    triangle.moveTo(8.0, 1.8)
    triangle.lineTo(14.6, 13.8)
    triangle.lineTo(1.4, 13.8)
    triangle.closeSubpath()
    painter.drawPath(triangle)
    painter.drawLine(QPointF(8.0, 6.0), QPointF(8.0, 9.2))
    painter.drawPoint(QPointF(8.0, 11.5))

    painter.end()
    return QIcon(pixmap)


def _render_header_logo_pixmap(device_pixel_ratio: float) -> QPixmap | None:
    try:
        svg = get_logo_path().read_text(encoding="utf-8")
    except OSError:
        return None

    # The brand navy is unreadable on the dark widget surface, so draw it in a light color instead.
    renderer = QSvgRenderer(QByteArray(svg.replace(LOGO_NAVY_COLOR, LOGO_DARK_SURFACE_COLOR).encode("utf-8")))
    if not renderer.isValid():
        return None

    # Render at physical pixels so the logo stays sharp on high-DPI screens.
    default_size = renderer.defaultSize()
    width = round(HEADER_LOGO_WIDTH * device_pixel_ratio)
    height = round(default_size.height() * width / default_size.width())
    pixmap = QPixmap(width, height)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    renderer.render(painter, QRectF(0, 0, width, height))
    painter.end()

    pixmap.setDevicePixelRatio(device_pixel_ratio)
    return pixmap


def create_header_logo(object_name: str) -> QLabel:
    """Return the centered widget header logo, falling back to a text title."""
    logo_label = QLabel()
    logo_label.setObjectName(object_name)
    logo_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

    logo_pixmap = _render_header_logo_pixmap(logo_label.devicePixelRatioF())
    if logo_pixmap is not None:
        logo_label.setPixmap(logo_pixmap)
        return logo_label

    logo_label.setText("spatiato")
    # The text stands in for the logo, whose size is fixed, so its size does
    # not follow napari's font size as the type scale does.
    logo_label.setStyleSheet(f"color: {WIDGET_TEXT_COLOR}; font-size: 18px; font-weight: 600;")
    return logo_label
