"""Tiny pictograms next to the controls, showing what each one does.

Colours: green = what you hear, red = interference, amber = the value being
set. A glyph follows its setting live and dims while its feature is off.
Every glyph is named after the setting it illustrates."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPalette, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from qrmremover.dsp import passband
from qrmremover.dsp.pipeline import Settings, eq_gain_db

KEEP = QColor("#3ddc84")
CUT = QColor("#ff5252")
MARK = QColor("#ffb300")

_rng = np.random.default_rng(7)
N = 56
JAGGED = _rng.uniform(-1, 1, N)  # a fixed "random" trace, so glyphs do not flicker
EQ_F = np.geomspace(100, 5000, 100)
EQ_LOG = math.log(50)
EQ_RANGE = 30.0  # dB at the glyph's top/bottom edge


class Canvas:
    """Unit square with the origin at the bottom left."""

    def __init__(self, p: QPainter, rect: QRectF, ink: QColor) -> None:
        self.p, self.r, self.ink = p, rect, ink

    def pt(self, u: float, v: float) -> QPointF:
        return QPointF(self.r.left() + u * self.r.width(), self.r.bottom() - v * self.r.height())

    def line(self, pts, color: QColor | None = None, width: float = 1.3, dash: bool = False) -> None:
        pen = QPen(color or self.ink, width)
        if dash:
            pen.setStyle(Qt.PenStyle.DashLine)
        self.p.setPen(pen)
        self.p.drawPolyline(QPolygonF([self.pt(u, v) for u, v in pts]))

    def hline(self, v: float, color=None, dash: bool = False, u0: float = 0, u1: float = 1) -> None:
        self.line([(u0, v), (u1, v)], color, 1.0, dash)

    def vline(self, u: float, color=None, dash: bool = False, v0: float = 0, v1: float = 1) -> None:
        self.line([(u, v0), (u, v1)], color, 1.0, dash)

    def arrow(self, u: float, v0: float, v1: float, color: QColor) -> None:
        self.line([(u, v0), (u, v1)], color, 1.6)
        d = 0.09 if v1 > v0 else -0.09
        self.line([(u - 0.07, v1 - d), (u, v1), (u + 0.07, v1 - d)], color, 1.6)

    def shade(self, u0: float, u1: float, color: QColor) -> None:
        a, b = self.pt(u0, 0), self.pt(u1, 1)
        self.p.fillRect(QRectF(a, b).normalized(), color)

    def trace(self, env: Callable[[float], float], color=None, span=(0.0, 1.0)) -> None:
        """Noise-like waveform around the middle line with envelope `env`."""
        pts = []
        for i in range(N):
            u = i / (N - 1)
            if span[0] <= u <= span[1]:
                pts.append((u, min(max(0.5 + env(u) * JAGGED[i], 0.02), 0.98)))
        self.line(pts, color)


def _faded(color: QColor, alpha: int) -> QColor:
    out = QColor(color)
    out.setAlpha(alpha)
    return out


# -- time-domain interference -------------------------------------------------

def blanker(c: Canvas, s: Settings) -> None:
    c.trace(lambda u: 0.06)
    c.vline(0.55, CUT, v0=0.05, v1=0.95)


def blanker_threshold(c: Canvas, s: Settings) -> None:
    blanker(c, s)
    t = 0.03 * s.blanker_threshold  # in units of the noise level
    c.hline(0.5 + t, MARK, True)
    c.hline(0.5 - t, MARK, True)


def _crash(c: Canvas) -> None:
    c.trace(lambda u: 0.14 * abs(math.sin(2 * math.pi * 2.5 * u)), span=(0, 0.6))
    c.trace(lambda u: 0.42, CUT, span=(0.58, 0.86))
    c.trace(lambda u: 0.14 * abs(math.sin(2 * math.pi * 2.5 * u)), span=(0.84, 1))


def crash_limiter(c: Canvas, s: Settings) -> None:
    _crash(c)


def crash_threshold_db(c: Canvas, s: Settings) -> None:
    _crash(c)
    t = 0.14 * 10 ** (s.crash_threshold_db / 40)  # schematic, compressed scale
    c.hline(0.5 + t, MARK, True)
    c.hline(0.5 - t, MARK, True)


def periodic_gate(c: Canvas, s: Settings) -> None:
    c.trace(lambda u: 0.07 + 0.38 * max(0.0, math.cos(2 * math.pi * 4 * u)) ** 6, CUT)


# -- spectra ------------------------------------------------------------------

def _spectrum(c: Canvas, depth_db: float | None) -> None:
    """Noise floor with three speech peaks; green = after reduction."""
    u = np.linspace(0, 1, N)
    peaks = sum(0.3 * np.exp(-0.5 * ((u - m) / 0.03) ** 2) for m in (0.2, 0.45, 0.7))
    floor = 0.62 + 0.07 * JAGGED
    before = floor + peaks
    c.line(list(zip(u, before)))
    if depth_db is not None:
        drop = depth_db / 30 * 0.55
        after = np.minimum(before, np.maximum(floor - drop, 0.03) + 3 * peaks)
        c.line(list(zip(u, after)), KEEP)
        c.arrow(0.92, 0.62, max(0.62 - drop, 0.08), MARK)


def noise_reduction(c: Canvas, s: Settings) -> None:
    _spectrum(c, 15)


def reduction_db(c: Canvas, s: Settings) -> None:
    _spectrum(c, s.reduction_db)


def auto_notch(c: Canvas, s: Settings) -> None:
    u = np.linspace(0, 1, N)
    floor = 0.2 + 0.05 * JAGGED
    c.line(list(zip(u, floor + 0.7 * np.exp(-0.5 * ((u - 0.5) / 0.02) ** 2))))
    c.line([(0.47, 0.8), (0.5, 0.95), (0.53, 0.8)], CUT)
    c.line([(0.44, 0.22), (0.56, 0.22)], KEEP, 1.6)


def use_profile(c: Canvas, s: Settings) -> None:
    u = np.linspace(0, 1, N)
    smooth = 0.62 - 0.3 * u
    c.line(list(zip(u, np.clip(smooth + 0.1 * JAGGED, 0, 1))))
    c.line(list(zip(u, smooth)), MARK, 1.8)


def follow_level(c: Canvas, s: Settings) -> None:
    u = np.linspace(0, 1, N)
    c.line(list(zip(u, 0.42 - 0.3 * u)), MARK, 1.2, True)
    c.line(list(zip(u, 0.7 - 0.3 * u)), MARK, 1.8)
    c.arrow(0.9, 0.3, 0.55, MARK)


# -- passband -----------------------------------------------------------------

BAND_F = np.linspace(0, 5000, 250)


def _band(c: Canvas, s: Settings, edge: float, outside: tuple[float, float]) -> None:
    c.shade(*outside, _faded(CUT, 60))
    resp = np.minimum(passband.response(BAND_F, s.low_cut, s.high_cut, s.passband_link), 1)
    c.line(list(zip(BAND_F / 5000, 0.1 + 0.8 * resp)), KEEP, 1.6)
    c.vline(edge / 5000, MARK)


def low_cut(c: Canvas, s: Settings) -> None:
    _band(c, s, s.low_cut, (0, s.low_cut / 5000))


def high_cut(c: Canvas, s: Settings) -> None:
    _band(c, s, s.high_cut, (s.high_cut / 5000, 1))


def shift(c: Canvas, s: Settings) -> None:
    resp = np.minimum(passband.response(BAND_F, s.low_cut, s.high_cut, s.passband_link), 1)
    c.line(list(zip(BAND_F / 5000, 0.08 + 0.55 * resp)), KEEP, 1.6)
    c.line([(0.2, 0.86), (0.8, 0.86)], MARK, 1.6)
    for tip, back in ((0.2, 0.28), (0.8, 0.72)):
        c.line([(back, 0.96), (tip, 0.86), (back, 0.76)], MARK, 1.6)


# -- tone ---------------------------------------------------------------------

def _eq_curve(c: Canvas, contour_db: float, s: Settings, treble_db: float) -> None:
    db = eq_gain_db(EQ_F, contour_db, s.contour_hz, s.contour_width, treble_db)
    c.hline(0.5, dash=True)
    c.line([(i / (len(EQ_F) - 1), min(max(0.5 + v / EQ_RANGE * 0.45, 0.02), 0.98))
            for i, v in enumerate(db)], KEEP, 1.6)


def _u(hz: float) -> float:
    return min(max(math.log(max(hz, 1.0) / 100) / EQ_LOG, 0.0), 1.0)


def contour_db(c: Canvas, s: Settings) -> None:
    _eq_curve(c, s.contour_db, s, 0)
    if abs(s.contour_db) >= 0.5:
        c.arrow(_u(s.contour_hz), 0.5, 0.5 + s.contour_db / EQ_RANGE * 0.45, MARK)


def contour_hz(c: Canvas, s: Settings) -> None:
    _eq_curve(c, s.contour_db or 8, s, 0)
    c.vline(_u(s.contour_hz), MARK, True)


def contour_width(c: Canvas, s: Settings) -> None:
    demo = s.contour_db or 8
    _eq_curve(c, demo, s, 0)
    half = 0.589 * s.contour_width  # octaves either side of the half-height points
    v = 0.5 + demo / EQ_RANGE * 0.45 / 2
    c.line([(_u(s.contour_hz * 2**-half), v), (_u(s.contour_hz * 2**half), v)], MARK, 1.8)


def treble_db(c: Canvas, s: Settings) -> None:
    _eq_curve(c, 0, s, s.treble_db)
    if abs(s.treble_db) >= 0.5:
        c.arrow(0.93, 0.5, 0.5 + s.treble_db / EQ_RANGE * 0.45, MARK)


# -- output -------------------------------------------------------------------

def gain_db(c: Canvas, s: Settings) -> None:
    top = min(max(0.5 + 0.45 * s.gain_db / 20, 0.05), 0.95)
    c.p.fillRect(QRectF(c.pt(0.15, 0.5), c.pt(0.4, 0)).normalized(), _faded(c.ink, 110))
    c.p.fillRect(QRectF(c.pt(0.6, top), c.pt(0.85, 0)).normalized(), KEEP)
    c.hline(0.5, MARK, True)


def leveler(c: Canvas, s: Settings) -> None:
    """Fading envelope (red, left) becomes a steady one (green, right)."""
    us = np.linspace(0.0, 0.4, 24)
    for sign in (1, -1):
        c.line([(u, 0.5 + sign * (0.08 + 0.34 * abs(math.sin(math.pi * 2.5 * u)))) for u in us],
               CUT, 1.4)
        c.line([(0.6, 0.5 + sign * 0.25), (1.0, 0.5 + sign * 0.25)], KEEP, 1.8)
    c.line([(0.44, 0.5), (0.56, 0.5)], c.ink, 1.3)
    c.line([(0.52, 0.58), (0.56, 0.5), (0.52, 0.42)], c.ink, 1.3)


def leveler_strength(c: Canvas, s: Settings) -> None:
    """Arrows pulling towards the middle line; longer = stronger."""
    reach = 0.05 + 0.4 * s.leveler_strength / 100
    c.hline(0.5, MARK, True)
    c.arrow(0.3, 0.5 - reach, 0.5, MARK)
    c.arrow(0.7, 0.5 + reach, 0.5, MARK)


def bypass(c: Canvas, s: Settings) -> None:
    c.line([(0.0, 0.8), (1.0, 0.8)], KEEP, 1.8)
    c.line([(0.9, 0.9), (1.0, 0.8), (0.9, 0.7)], KEEP, 1.8)
    c.p.setPen(QPen(c.ink, 1.0, Qt.PenStyle.DashLine))
    c.p.drawRect(QRectF(c.pt(0.25, 0.4), c.pt(0.75, 0.05)).normalized())


def removed_only(c: Canvas, s: Settings) -> None:
    c.trace(lambda u: 0.28, CUT)


DRAWERS: dict[str, Callable[[Canvas, Settings], None]] = {
    f.__name__: f
    for f in (
        blanker, blanker_threshold, crash_limiter, crash_threshold_db, periodic_gate,
        auto_notch, noise_reduction, reduction_db, use_profile, follow_level,
        low_cut, high_cut, shift, contour_db, contour_hz, contour_width, treble_db,
        leveler, leveler_strength, gain_db, bypass, removed_only,
    )
}


class Glyph(QWidget):
    def __init__(self, kind: str, settings: Settings, gate: str | None = None) -> None:
        super().__init__()
        self.kind, self.settings, self.gate = kind, settings, gate
        self.setFixedSize(64, 34)

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        ink = self.palette().color(QPalette.ColorRole.WindowText)
        ink.setAlpha(150)
        p.setPen(QPen(_faded(ink, 60), 1))
        p.setBrush(self.palette().color(QPalette.ColorRole.Base))
        p.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 3, 3)
        if self.gate and not getattr(self.settings, self.gate):
            p.setOpacity(0.3)
        DRAWERS[self.kind](Canvas(p, QRectF(self.rect()).adjusted(4, 4, -4, -4), ink), self.settings)
