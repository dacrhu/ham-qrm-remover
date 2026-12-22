"""Stereo-style level meter: input and output peak, LED segments, peak hold
and a clip lamp."""

from __future__ import annotations

import time

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPalette
from PySide6.QtWidgets import QWidget

DB_MIN = -60.0
SEGMENT_DB = 1.5
HOLD_S = 1.2  # the peak marker stays this long, then falls
FALL_DB_S = 24.0
CLIP_DB = -0.5
CLIP_S = 2.5  # the clip lamp stays lit this long
GREEN, YELLOW, RED = QColor("#3ddc84"), QColor("#ffc83d"), QColor("#ff5252")


def zone(db: float) -> QColor:
    return GREEN if db < -18 else YELLOW if db < -6 else RED


class Channel:
    """Level, peak hold and clip memory of one bar."""

    def __init__(self) -> None:
        self.level = DB_MIN
        self.hold = DB_MIN
        self._held_at = 0.0
        self._clip_at = -1e9

    def update(self, db: float, now: float) -> None:
        self.level = max(db, DB_MIN)
        if self.level >= self.hold:
            self.hold, self._held_at = self.level, now
        elif now - self._held_at > HOLD_S:
            self.hold = max(self.level, self.hold - FALL_DB_S * 0.05)
        if db >= CLIP_DB:
            self._clip_at = now

    def clipped(self, now: float) -> bool:
        return now - self._clip_at < CLIP_S

    def reset(self) -> None:
        self.level = self.hold = DB_MIN
        self._clip_at = -1e9


class LevelMeter(QWidget):
    """Two vertical bars around a shared dB scale: what comes in from the
    radio on the left, what goes out to the speakers on the right."""

    TITLES = (("IN", "IN"), ("OUT", "OUT"))

    def __init__(self) -> None:
        super().__init__()
        self.channels = {"IN": Channel(), "OUT": Channel()}
        self.setMinimumSize(120, 300)
        self.setToolTip("Peak level of the audio from the radio (IN) and of the cleaned "
                        "audio sent to the speakers (OUT). Keep the input around -10 dBFS, out of the red zone. "
                        "Click to clear the clip lamps.")

    def update_levels(self, input_db: float, output_db: float) -> None:
        now = time.monotonic()
        self.channels["IN"].update(input_db, now)
        self.channels["OUT"].update(output_db, now)
        self.update()

    def reset(self) -> None:
        for channel in self.channels.values():
            channel.reset()
        self.update()

    def mousePressEvent(self, event) -> None:
        for channel in self.channels.values():
            channel._clip_at = -1e9
        self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        ink = self.palette().color(QPalette.ColorRole.WindowText)
        small = QFont(self.font())
        small.setPointSizeF(small.pointSizeF() * 0.85)
        bold = QFont(self.font())
        bold.setBold(True)
        w, h = self.width(), self.height()

        unit_font = QFont(self.font())
        unit_font.setPointSizeF(unit_font.pointSizeF() * 0.75)
        # The scale column is as wide as the unit text needs, so it never
        # runs into the IN / OUT titles.
        bar_w = 24
        title_font = QFont(self.font())
        title_font.setBold(True)
        overhang = max(0, (QFontMetrics(title_font).horizontalAdvance("OUT") - bar_w) / 2)
        scale_w = max(32, round(QFontMetrics(unit_font).horizontalAdvance("dBFS")
                                + 2 * overhang + 10))
        total = 2 * bar_w + scale_w
        x_in = (w - total) / 2
        x_scale = x_in + bar_w
        x_out = x_scale + scale_w
        head_h, lamp_h, readout_h = 22, 12, 20
        top = head_h + lamp_h + 6
        bottom = h - readout_h - 4
        count = round(-DB_MIN / SEGMENT_DB)
        step = (bottom - top) / count
        now = time.monotonic()

        def y_of(db: float) -> float:
            return bottom - (db - DB_MIN) / -DB_MIN * (bottom - top)

        for x, (key, title) in zip((x_in, x_out), self.TITLES):
            channel = self.channels[key]
            centre = x + bar_w / 2
            p.setPen(ink)
            p.setFont(bold)
            p.drawText(QRectF(x - 6, 0, bar_w + 12, 18), Qt.AlignmentFlag.AlignCenter, title)
            lamp = QColor(RED)
            if not channel.clipped(now):
                lamp.setAlpha(45)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(lamp)
            p.drawRoundedRect(QRectF(x, head_h, bar_w, lamp_h), 3, 3)

            for i in range(count):
                low = DB_MIN + i * SEGMENT_DB
                color = QColor(zone(low + SEGMENT_DB))
                lit = channel.level >= low + SEGMENT_DB * 0.5
                held = channel.hold > DB_MIN and low <= channel.hold < low + SEGMENT_DB
                if not lit and not held:
                    color.setAlpha(45)
                elif held and not lit:
                    color = color.lighter(130)
                p.setBrush(color)
                y = bottom - (i + 1) * step
                p.drawRoundedRect(QRectF(x, y + 0.6, bar_w, step - 1.2), 1.5, 1.5)

            readout = "-∞" if channel.hold <= DB_MIN else f"{channel.hold:.0f}"
            p.setFont(self.font())
            p.setPen(ink)
            p.drawText(QRectF(x - 10, bottom + 4, bar_w + 20, readout_h),
                       Qt.AlignmentFlag.AlignCenter, readout)

        # Shared scale between the bars.
        p.setFont(small)
        tick = QColor(ink)
        tick.setAlpha(140)
        p.setPen(tick)
        for db in range(-60, 1, 10):
            y = y_of(db)
            p.drawLine(QPointF(x_scale + 3, y), QPointF(x_scale + 8, y))
            p.drawLine(QPointF(x_out - 8, y), QPointF(x_out - 3, y))
            p.drawText(QRectF(x_scale + 5, y - 8, scale_w - 10, 16), Qt.AlignmentFlag.AlignCenter,
                       f"{db}")
        # The unit sits at the top, between the IN / OUT titles.
        p.setFont(unit_font)
        p.drawText(QRectF(x_scale, 0, scale_w, 18), Qt.AlignmentFlag.AlignCenter, "dBFS")


class GainMeter(QWidget):
    """What the anti-fading leveler adds right now: a bar that fills from the
    bottom (0 dB) up, with a scale in dB."""

    MAX_DB = 30.0

    def __init__(self, accent: QColor) -> None:
        super().__init__()
        self.accent = accent
        self.gain = 0.0
        self.setMinimumSize(44, 260)
        self.setToolTip("Gain the leveler adds now (dB)")

    def set_gain(self, db: float) -> None:
        if abs(db - self.gain) > 0.05:
            self.gain = db
            self.update()

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        ink = self.palette().color(QPalette.ColorRole.WindowText)
        small = QFont(self.font())
        small.setPointSizeF(small.pointSizeF() * 0.85)
        p.setFont(small)
        top, bottom = 10, self.height() - 10
        x = self.width() / 2 - 11

        def y_of(db: float) -> float:
            return bottom - db / self.MAX_DB * (bottom - top)

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#5a5d63"))
        p.drawRoundedRect(QRectF(x, top - 3, 8, bottom - top + 6), 3, 3)
        p.setBrush(self.accent)
        p.drawRoundedRect(QRectF(x, y_of(self.gain), 8, bottom - y_of(self.gain) + 3), 3, 3)
        tick = QColor(ink)
        tick.setAlpha(140)
        p.setPen(tick)
        for db in range(0, int(self.MAX_DB) + 1, 6):
            y = y_of(db)
            p.drawLine(QPointF(x + 12, y), QPointF(x + 16, y))
            p.drawText(QRectF(x + 18, y - 8, 28, 16), Qt.AlignmentFlag.AlignVCenter
                       | Qt.AlignmentFlag.AlignLeft, f"{db}")
