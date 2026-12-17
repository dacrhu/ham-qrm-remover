"""Input/output spectrum with the passband and active notches."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from qrmremover.dsp.pipeline import FRAME, Pipeline

F_MAX = 4000.0
DB_MIN, DB_MAX = -90.0, 0.0
INPUT_COLOR = QColor("#8a8a8a")
OUTPUT_COLOR = QColor("#3ddc84")
PROFILE_COLOR = QColor("#ffb300")


class SpectrumWidget(QWidget):
    def __init__(self, pipeline: Pipeline) -> None:
        super().__init__()
        self.pipeline = pipeline
        self.setMinimumSize(520, 220)
        self._smooth: dict[str, np.ndarray] = {}

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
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

        for i, (label, color) in enumerate(
            (("input", INPUT_COLOR), ("output", OUTPUT_COLOR), ("profile", PROFILE_COLOR))
        ):
            p.setPen(color)
            p.drawText(w - 60, 18 + 15 * i, label)
        p.setPen(Qt.PenStyle.NoPen)
