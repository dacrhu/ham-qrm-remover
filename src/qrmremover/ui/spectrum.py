"""Input/output spectrum with the passband and active notches."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from qrmremover.dsp.pipeline import FRAME, Pipeline, eq_gain_db

F_MAX = 4000.0
DB_MIN, DB_MAX = -90.0, 0.0
INPUT_COLOR = QColor("#8a8a8a")
OUTPUT_COLOR = QColor("#3ddc84")
PROFILE_COLOR = QColor("#ffb300")
EQ_COLOR = QColor("#ffb300")


class SpectrumWidget(QWidget):
    def __init__(self, pipeline: Pipeline) -> None:
        super().__init__()
        self.pipeline = pipeline
        self.setMinimumSize(520, 80)
        self._smooth: dict[str, np.ndarray] = {}

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        frame = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        clip = QPainterPath()
        clip.addRoundedRect(frame, 6, 6)  # rounded like every other box
        p.setClipPath(clip)
        p.fillRect(self.rect(), QColor("#141414"))
        w, h = self.width(), self.height()
        pipe = self.pipeline
        x = pipe.freqs / F_MAX * w

        p.setPen(QColor("#333333"))
        for hz in range(500, int(F_MAX), 500):
            gx = int(hz / F_MAX * w)
            p.drawLine(gx, 0, gx, h)
            p.drawText(gx + 3, h - 4, f"{hz}")

        s = pipe.settings
        shade = QColor(0, 0, 0, 120)
        p.fillRect(0, 0, int(s.low_cut / F_MAX * w), h, shade)
        high_x = int(s.high_cut / F_MAX * w)
        p.fillRect(high_x, 0, w - high_x, h, shade)

        if s.auto_notch:
            for i in np.flatnonzero(pipe.notch.notched):
                p.fillRect(int(x[i]) - 2, 0, 4, 6, QColor("#ff5252"))

        def draw(power: np.ndarray, color: QColor) -> None:
            db = 10 * np.log10(power / (FRAME / 4) ** 2 + 1e-12)
            y = (DB_MAX - db) / (DB_MAX - DB_MIN) * h
            p.setPen(QPen(color, 1.3))
            p.drawPolyline(
                QPolygonF([QPointF(a, b) for a, b in zip(x, y) if a <= w])
            )

        for name, power, color in (
            ("in", pipe.input_power, INPUT_COLOR),
            ("out", pipe.output_power, OUTPUT_COLOR),
        ):
            old = self._smooth.get(name, power)
            self._smooth[name] = 0.6 * old + 0.4 * power
            draw(self._smooth[name], color)
        if s.use_profile and pipe.profile is not None:
            draw(pipe.profile, PROFILE_COLOR)

        self._draw_eq(p, w, h)

        for i, (label, color) in enumerate(
            (("input", INPUT_COLOR), ("output", OUTPUT_COLOR), ("profile", PROFILE_COLOR))
        ):
            p.setPen(color)
            p.drawText(w - 60, 18 + 15 * i, label)
        p.setClipping(False)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#3a3a3a"), 1))
        p.drawRoundedRect(frame, 6, 6)
        p.setPen(Qt.PenStyle.NoPen)

    def _draw_eq(self, p: QPainter, w: int, h: int) -> None:
        """Where and how much the tone controls work: a gain strip near the
        top (dashed line = 0 dB, 24 dB = 12 % of the height) and the
        contour's half-gain band shaded down the whole display."""
        s = self.pipeline.settings
        if not (s.contour_db or s.treble_db):
            return
        zero = 0.22 * h
        per_db = 0.12 * h / 24
        freqs = self.pipeline.freqs
        x = freqs / F_MAX * w
        db = eq_gain_db(freqs, s.contour_db, s.contour_hz, s.contour_width, s.treble_db)
        y = zero - np.clip(db, -30, 30) * per_db

        if s.contour_db:
            half = 0.589 * s.contour_width  # octaves to the half-gain points
            lo = s.contour_hz * 2**-half / F_MAX * w
            hi = s.contour_hz * 2**half / F_MAX * w
            p.fillRect(int(lo), 0, int(hi - lo), h, QColor(255, 179, 0, 28))
            p.setPen(QPen(EQ_COLOR, 1, Qt.PenStyle.DashLine))
            for edge in (lo, hi):
                p.drawLine(int(edge), 0, int(edge), h)

        area = QPolygonF(
            [QPointF(a, zero) for a in x[:1]] + [QPointF(a, b) for a, b in zip(x, y)]
            + [QPointF(a, zero) for a in x[-1:]]
        )
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 179, 0, 70))
        p.drawPolygon(area)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(255, 179, 0, 110), 1, Qt.PenStyle.DashLine))
        p.drawLine(0, int(zero), w, int(zero))
        p.setPen(QPen(EQ_COLOR, 1.6))
        p.drawPolyline(QPolygonF([QPointF(a, b) for a, b in zip(x, y)]))

        p.setPen(EQ_COLOR)
        if s.contour_db:
            cx = s.contour_hz / F_MAX * w
            up = s.contour_db > 0
            p.drawText(int(cx) - 40, int(zero - s.contour_db * per_db) + (-5 if up else 15),
                       f"{s.contour_db:+g} dB @ {s.contour_hz:g} Hz")
        if s.treble_db:
            up = s.treble_db > 0
            ty = zero - s.treble_db * per_db
            p.drawText(int(w * 0.8), int(ty) + (-5 if up else 15), f"treble {s.treble_db:+g} dB")
