"""Impulse blanker for electrical clicks and short static spikes.

Speech is well predicted by a linear (AR) model, impulses are not. A sample
is flagged when both the forward and the backward prediction error are far
above their typical level; flagged samples are not muted but re-synthesised
from their neighbours (least-squares AR interpolation, Godsill & Rayner).

Output is delayed by one block, which serves as look-ahead.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve, solve_toeplitz

ORDER = 16
HISTORY = 384
MAX_RUN = 60  # 5 ms at 12 kHz; anything longer is not an impulse
MAX_FRACTION = 0.3
#: A hit must also exceed the recent peaks: voiced speech has a sharp pulse
#: every pitch period, which is periodic, not interference.
PEAK_FACTOR = 2.0
WIDEN = 5


def _fit_ar(x: np.ndarray) -> np.ndarray | None:
    w = x * np.hanning(len(x))
    r = np.array([np.dot(w[: len(w) - k], w[k:]) for k in range(ORDER + 1)])
    if r[0] <= 1e-12:
        return None
    r[0] *= 1.0 + 1e-4  # diagonal loading: the input is band limited
    a = solve_toeplitz(r[:-1], r[1:])
    return np.concatenate(([1.0], -a))


class ImpulseBlanker:
    def __init__(self, block: int) -> None:
        self.block = block
        self.threshold = 7.0  # multiples of the typical prediction error
        self.repaired = 0  # running count of replaced samples
        self._history = np.zeros(HISTORY)
        self._pending = np.zeros(block)

    def process(self, new: np.ndarray, enabled: bool = True) -> np.ndarray:
        x = np.concatenate((self._history, self._pending, new))
        if enabled:
            self._repair(x)
        out = x[HISTORY : HISTORY + self.block].copy()
        self._history = x[self.block : self.block + HISTORY]
        self._pending = x[HISTORY + self.block :]
        return out

    def _repair(self, x: np.ndarray) -> None:
        poly = _fit_ar(x[:HISTORY])
        if poly is None:
            return
        # Forward error at n uses x[n-ORDER..n], backward uses x[n..n+ORDER].
        forward = np.convolve(x, poly)[: len(x)]
        backward = np.convolve(x[::-1], poly)[: len(x)][::-1]
        detect = np.minimum(np.abs(forward), np.abs(backward))
        # The second median keeps speech onsets from looking like impulses.
        scale = 1.48 * max(
            np.median(detect[ORDER:HISTORY]), np.median(detect[HISTORY:-ORDER])
        )
        if scale <= 1e-9:
            return

        region = slice(HISTORY, HISTORY + self.block)
        bad = np.zeros(len(x), dtype=bool)
        recent_peak = detect[ORDER : HISTORY - ORDER].max()
        bad[region] = detect[region] > max(
            self.threshold * scale, PEAK_FACTOR * recent_peak
        )
        if not bad.any():
            return
        # Widen each hit: the skirts of an impulse fall under the threshold.
        bad = np.convolve(bad, np.ones(WIDEN), mode="same") > 0
        edges = np.flatnonzero(np.diff(np.concatenate(([0], bad.view(np.int8), [0]))))
        for start, stop in zip(edges[::2], edges[1::2]):
            if stop - start > MAX_RUN:
                bad[start:stop] = False
        count = int(bad.sum())
        if count == 0 or count > MAX_FRACTION * self.block:
            return
        self._interpolate(x, poly, np.flatnonzero(bad))
        self.repaired += count

    @staticmethod
    def _interpolate(x: np.ndarray, poly: np.ndarray, missing: np.ndarray) -> None:
        first = max(missing[0] - ORDER, 0)
        last = min(missing[-1] + ORDER + 1, len(x))
        segment = x[first:last].copy()
        idx = missing - first
        n = len(segment)
        # Matrix mapping the segment to its prediction error.
        a = np.zeros((n - ORDER, n))
        rows = np.arange(n - ORDER)
        for k in range(ORDER + 1):
            a[rows, rows + ORDER - k] = poly[k]
        segment[idx] = 0.0
        am = a[:, idx]
        gram = am.T @ am
        gram[np.diag_indices_from(gram)] += 1e-9
        x[missing] = solve(gram, -am.T @ (a @ segment), assume_a="pos")
