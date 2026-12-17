"""Frequency-domain stages. Each works on one frame's power spectrum."""

from __future__ import annotations

from collections import deque

import numpy as np
from scipy.ndimage import median_filter
from scipy.special import exp1

EPS = 1e-12


class NoiseTracker:
    """Continuous noise estimate from the live signal, weighted by speech
    presence probability (Gerkmann & Hendriks, 2012): bins that probably
    hold speech do not update the estimate, so no voice detector is needed."""

    XI = 10 ** (15 / 10)  # a priori SNR assumed when speech is present

    def __init__(self) -> None:
        self.noise: np.ndarray | None = None
        self._p_avg: np.ndarray | float = 0.0
        self._startup: list[np.ndarray] = []

    def update(self, power: np.ndarray) -> np.ndarray:
        if len(self._startup) < 12:
            self._startup.append(power)
            self.noise = np.mean(self._startup, axis=0) + EPS
            return self.noise
        gamma = np.minimum(power / self.noise, 1e3)
        p = 1.0 / (1.0 + (1.0 + self.XI) * np.exp(-gamma * self.XI / (1.0 + self.XI)))
        self._p_avg = 0.9 * self._p_avg + 0.1 * p
        # Stagnation guard: a permanently "present" bin is really louder noise.
        p = np.where(self._p_avg > 0.99, np.minimum(p, 0.99), p)
        estimate = (1.0 - p) * power + p * self.noise
        self.noise = 0.85 * self.noise + 0.15 * estimate + EPS
        return self.noise


class LogSpectralGain:
    """MMSE log-spectral amplitude estimator (Ephraim & Malah, 1985) with
    decision-directed a priori SNR; far less "musical noise" than plain
    spectral subtraction."""

    ALPHA = 0.97

    def __init__(self) -> None:
        self._clean_snr: np.ndarray | float = 1.0

    def __call__(self, power: np.ndarray, noise: np.ndarray, floor: float) -> np.ndarray:
        gamma = np.minimum(power / (noise + EPS), 1e3)
        xi = self.ALPHA * self._clean_snr + (1 - self.ALPHA) * np.maximum(gamma - 1, 0)
        xi = np.maximum(xi, 10 ** (-25 / 10))
        wiener = xi / (1 + xi)
        gain = wiener * np.exp(0.5 * exp1(np.maximum(wiener * gamma, 1e-8)))
        gain = np.minimum(gain, 1.0)
        self._clean_snr = gain**2 * gamma
        return np.maximum(gain, floor)


class AutoNotch:
    """Removes steady carriers, whistles and switching-supply harmonics.

    Speech has gaps and moving pitch, so the *minimum* of a bin's power over
    1.5 s stays low; a carrier keeps it high. A new notch also needs a narrow
    peak whose minimum is close to its average, i.e. a steady level."""

    SUB_FRAMES = 31  # 250 ms
    SUB_WINDOWS = 6
    MAX_WIDTH = 5  # bins (about 150 Hz); wider is not a carrier

    def __init__(self, bins: int) -> None:
        self.threshold_db = 12.0
        self.notched = np.zeros(bins, dtype=bool)
        self._smooth: np.ndarray | None = None
        self._current = np.full(bins, np.inf)
        self._total = np.zeros(bins)
        self._minima: deque[np.ndarray] = deque(maxlen=self.SUB_WINDOWS)
        self._totals: deque[np.ndarray] = deque(maxlen=self.SUB_WINDOWS)
        self._count = 0

    def __call__(self, power: np.ndarray) -> np.ndarray:
        self._smooth = power if self._smooth is None else 0.8 * self._smooth + 0.2 * power
        self._current = np.minimum(self._current, self._smooth)
        self._total = self._total + self._smooth
        self._count += 1
        if self._count == self.SUB_FRAMES:
            self._minima.append(self._current)
            self._totals.append(self._total)
            self._current = np.full_like(power, np.inf)
            self._total = np.zeros_like(power)
            self._count = 0
            if len(self._minima) == self.SUB_WINDOWS:
                self._decide()
        return np.where(self.notched, 0.03, 1.0)

    def _decide(self) -> None:
        low = np.min(self._minima, axis=0)
        mean = np.sum(self._totals, axis=0) / (self.SUB_FRAMES * self.SUB_WINDOWS)
        floor = median_filter(low, size=21, mode="nearest") + EPS
        peaks = low > floor * 10 ** (self.threshold_db / 10)
        edges = np.flatnonzero(np.diff(np.concatenate(([0], peaks.view(np.int8), [0]))))
        for start, stop in zip(edges[::2], edges[1::2]):
            steady = np.any(low[start:stop] > 0.3 * mean[start:stop])
            # An existing notch stays even while speech covers the carrier.
            known = np.any(self.notched[start:stop])
            if stop - start > self.MAX_WIDTH or not (steady or known):
                peaks[start:stop] = False
        self.notched = np.convolve(peaks, np.ones(3), mode="same") > 0


class CrashLimiter:
    """Ducks lightning crashes: frames that are both much louder than recent
    speech peaks and spectrally flat. A strong station is loud but not flat,
    so it passes."""

    def __init__(self, band: slice) -> None:
        self.band = band
        self.threshold_db = 6.0
        self._levels: deque[float] = deque(maxlen=375)  # 3 s

    def __call__(self, power: np.ndarray) -> float:
        p = power[self.band] + EPS
        level = float(p.sum())
        if len(self._levels) < 125:
            self._levels.append(level)
            return 1.0
        reference = float(np.percentile(self._levels, 95))
        flatness = float(np.exp(np.mean(np.log(p))) / np.mean(p))
        crash = level > reference * 10 ** (self.threshold_db / 10) and flatness > 0.2
        # A crash may raise the reference only slowly.
        self._levels.append(min(level, reference * 1.2) if crash else level)
        return float(np.sqrt(reference / level)) if crash else 1.0
