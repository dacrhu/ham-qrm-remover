"""The audio passband: a linear-phase FIR band-pass that can be narrowed down
to a single FT8 signal (50 Hz). The "sharp" one is twice as long: steeper
and deeper, for picking one signal out of a crowded band, at the price of more
delay."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from qrmremover.dsp.resample import PROCESS_RATE

TAPS = 1025  # edges about 45 Hz wide, stopband about -60 dB
SHARP_TAPS = 2049  # edges about 30 Hz wide, stopband about -80 dB
MIN_WIDTH = 50.0  # Hz
_GRID = 32768


def delay(sharp: bool) -> int:
    """Samples at PROCESS_RATE, the same for every low and high cut."""
    return (SHARP_TAPS if sharp else TAPS) // 2


@lru_cache(maxsize=16)
def design(low: float, high: float, sharp: bool = False) -> np.ndarray:
    """Band-pass with its -6 dB points at `low` and `high` Hz."""
    taps, beta = (SHARP_TAPS, 7.86) if sharp else (TAPS, 5.65)
    n = np.arange(taps) - delay(sharp)

    def lowpass(cutoff: float) -> np.ndarray:
        ratio = 2 * min(max(cutoff, 0.0), PROCESS_RATE / 2) / PROCESS_RATE
        return ratio * np.sinc(ratio * n)

    return (lowpass(high) - lowpass(low)) * np.kaiser(taps, beta)


@lru_cache(maxsize=16)
def _magnitude(low: float, high: float, sharp: bool) -> np.ndarray:
    return np.abs(np.fft.rfft(design(low, high, sharp), _GRID))


def response(freqs: np.ndarray, low: float, high: float,
             sharp: bool = False) -> np.ndarray:
    """Amplitude gain of the filter at `freqs`, for measurements and display."""
    grid = np.fft.rfftfreq(_GRID, 1 / PROCESS_RATE)
    return np.interp(freqs, grid, _magnitude(low, high, sharp))


class Passband:
    def __init__(self) -> None:
        self._history = np.zeros(SHARP_TAPS - 1)
        self._taps: np.ndarray | None = None

    def process(self, block: np.ndarray, low: float, high: float,
                sharp: bool = False) -> np.ndarray:
        taps = design(low, high, sharp)
        x = np.concatenate((self._history, block))
        self._history = x[len(block):]

        def filtered(h: np.ndarray) -> np.ndarray:
            return np.convolve(x[-(len(block) + len(h) - 1):], h, mode="valid")

        out = filtered(taps)
        if self._taps is not None and taps is not self._taps:
            # The setting moved: cross-fade, so tuning does not click.
            fade = np.linspace(0, 1, len(block))
            out = fade * out + (1 - fade) * filtered(self._taps)
        self._taps = taps
        return out
