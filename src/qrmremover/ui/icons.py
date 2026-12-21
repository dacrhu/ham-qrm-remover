"""Small toolbar icons, drawn in code (no image files)."""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF

SCALE = 2  # drawn at twice the size, so the icons stay sharp


def _icon(size: int, color: QColor, draw) -> QIcon:
    pixmap = QPixmap(size * SCALE, size * SCALE)
    pixmap.setDevicePixelRatio(SCALE)
    pixmap.fill(Qt.GlobalColor.transparent)
    p = QPainter(pixmap)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(color, size / 9)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    draw(p, size, color)
    p.end()
    return QIcon(pixmap)


def power_icon(color: QColor, size: int = 18) -> QIcon:
    """A ring open at the top, with a bar in the gap."""

    def draw(p: QPainter, s: int, c: QColor) -> None:
        centre, radius = s / 2, s * 0.32
        ring = QRectF(centre - radius, centre - radius, 2 * radius, 2 * radius)
        p.drawArc(ring, 120 * 16, 300 * 16)  # 60 degree gap on top
        p.drawLine(QPointF(centre, s * 0.1), QPointF(centre, centre))

    return _icon(size, color, draw)


def reset_icon(color: QColor, size: int = 18) -> QIcon:
    """A circular arrow."""

    def draw(p: QPainter, s: int, c: QColor) -> None:
        centre, radius = s / 2, s * 0.33
        ring = QRectF(centre - radius, centre - radius, 2 * radius, 2 * radius)
        start, sweep = 30, -290  # clockwise, ends at 100 degrees (top left)
        p.drawArc(ring, start * 16, sweep * 16)
        end = math.radians(start + sweep)
        tip = QPointF(centre + radius * math.cos(end), centre - radius * math.sin(end))
        direction = QPointF(math.sin(end), math.cos(end))  # clockwise tangent
        normal = QPointF(-direction.y(), direction.x())
        head = QPolygonF([
            tip + direction * (s * 0.16),
            tip + normal * (s * 0.13),
            tip - normal * (s * 0.13),
        ])
        p.setBrush(c)
        p.drawPolygon(head)

    return _icon(size, color, draw)


def devices_icon(color: QColor, size: int = 18) -> QIcon:
    """A loudspeaker with sound waves."""

    def draw(p: QPainter, s: int, c: QColor) -> None:
        k = s / 18
        speaker = QPolygonF([QPointF(x * k, y * k) for x, y in
                             ((2, 7), (5.5, 7), (10, 3.5), (10, 14.5), (5.5, 11), (2, 11))])
        p.setBrush(c)
        p.drawPolygon(speaker)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for radius in (3.2, 6.2):
            r = radius * k
            p.drawArc(QRectF(10 * k - r + 1.5 * k, 9 * k - r, 2 * r, 2 * r), -45 * 16, 90 * 16)

    return _icon(size, color, draw)
