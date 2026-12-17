"""Stateful 48 kHz <-> 12 kHz conversion for block-by-block processing.

SSB/AM voice from a receiver fits below 6 kHz, so all processing runs at
12 kHz: cheaper, and the linear-prediction model of the impulse blanker is
far better conditioned than at 48 kHz.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import firwin, lfilter

DEVICE_RATE = 48_000
FACTOR = 4
PROCESS_RATE = DEVICE_RATE // FACTOR

_TAPS = firwin(127, 5400, fs=DEVICE_RATE, window=("kaiser", 7.0))


class Decimator:
    def __init__(self) -> None:
        self._zi = np.zeros(len(_TAPS) - 1)

    def __call__(self, block: np.ndarray) -> np.ndarray:
        """`len(block)` must be a multiple of `FACTOR`."""
        out, self._zi = lfilter(_TAPS, 1.0, block, zi=self._zi)
        return out[::FACTOR]


class Interpolator:
    def __init__(self) -> None:
        self._zi = np.zeros(len(_TAPS) - 1)

    def __call__(self, block: np.ndarray) -> np.ndarray:
        up = np.zeros(len(block) * FACTOR)
        up[::FACTOR] = block
        out, self._zi = lfilter(_TAPS * FACTOR, 1.0, up, zi=self._zi)
        return out
