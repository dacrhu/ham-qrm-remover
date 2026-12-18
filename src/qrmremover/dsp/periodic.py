"""Gate for periodic noise bursts (mains-synchronous buzz, 50/60/100/120 Hz).

The STFT noise reduction sees 32 ms frames, so a 4 ms burst that repeats every
20 ms only raises the average noise estimate: the buzz gets quieter but stays.
This stage learns the period and the power envelope within one period, and
flattens the envelope in the time domain, before the STFT.
"""

from __future__ import annotations

import numpy as np

from qrmremover.dsp.resample import PROCESS_RATE

NBINS = 48  # envelope bins per period
MIN_HZ, MAX_HZ = 40.0, 130.0
ENV_DECIM = 12  # envelope kept at 1 kHz for the period search
HISTORY = 2 * PROCESS_RATE // ENV_DECIM  # 2 s of envelope
SEARCH_EVERY = PROCESS_RATE // 2  # samples
FOLD_SECONDS = 0.6  # time constant of the in-period envelope average


class PeriodicGate:
    def __init__(self) -> None:
        self.min_depth_db = 2.5  # burst depth below which the gate stays open
        self.max_cut_db = 20.0
        self.period: float | None = None  # samples at PROCESS_RATE
        self.depth_db = 0.0
        self._phase = 0.0
        self._fold = np.zeros(NBINS)
        self._known = np.zeros(NBINS, bool)
        self._env = np.zeros(HISTORY)
        self._acc = 0.0
        self._acc_n = 0
        self._since = 0

    # -- period search -------------------------------------------------------

    def _search(self) -> None:
        env = self._env - self._env.mean()
        n = len(env)
        spec = np.fft.rfft(env, 2 * n)
        ac = np.fft.irfft(np.abs(spec) ** 2)[:n]
        if ac[0] <= 0:
            return
        ac = ac / ac[0]
        rate = PROCESS_RATE / ENV_DECIM
        lo, hi = int(rate / MAX_HZ), int(rate / MIN_HZ) + 1
        seg = ac[lo:hi]
        if seg.max() < 0.3:
            self.period = None
            return
        # Smallest lag that is nearly as good as the best (skip multiples).
        i = int(np.argmax(seg >= 0.8 * seg.max()))
        while i + 1 < len(seg) and seg[i + 1] > seg[i]:  # climb to the peak top
            i += 1
        lag = lo + i
        # Refine on a high multiple of the period (the error shrinks by 1/k).
        k = max(1, int(0.25 * n // lag))
        c = lag * k
        w = max(2, lag // 4)
        win = ac[c - w : c + w + 1]
        j = int(np.argmax(win))
        pos = float(c - w + j)
        if 0 < j < len(win) - 1:
            a, b, d = win[j - 1], win[j], win[j + 1]
            if a - 2 * b + d != 0:
                pos += 0.5 * (a - d) / (a - 2 * b + d)
        period = pos / k * ENV_DECIM
        if self.period is None or abs(period - self.period) > 0.5:
            self._known[:] = False
        self.period = period

    # -- processing ----------------------------------------------------------

    def process(self, x: np.ndarray) -> np.ndarray:
        n = len(x)
        power = x * x

        usable = n // ENV_DECIM * ENV_DECIM
        blocks = power[:usable].reshape(-1, ENV_DECIM).mean(axis=1)
        self._env = np.concatenate((self._env[len(blocks) :], blocks))
        self._since += n
        if self._since >= SEARCH_EVERY:
            self._since = 0
            self._search()

        if self.period is None:
            self.depth_db = 0.0
            return x

        phase = (self._phase + np.arange(n) / self.period) % 1.0
        self._phase = (self._phase + n / self.period) % 1.0
        bins = (phase * NBINS).astype(int)
        cnt = np.bincount(bins, minlength=NBINS)
        mean = np.bincount(bins, power, NBINS) / np.maximum(cnt, 1)
        alpha = np.minimum(1.0, cnt * NBINS / (FOLD_SECONDS * PROCESS_RATE))
        seen = cnt > 0
        new = ~self._known & seen
        upd = self._known & seen
        self._fold[new] = mean[new]
        self._fold[upd] += alpha[upd] * (mean[upd] - self._fold[upd])
        self._known |= seen

        if not self._known.all():
            return x
        fold = np.convolve(np.tile(self._fold, 3), np.ones(3) / 3, "same")[NBINS : 2 * NBINS]
        floor = np.percentile(fold, 30) + 1e-14
        self.depth_db = 10 * np.log10(fold.max() / floor)
        if self.depth_db < self.min_depth_db:
            return x
        gain = np.clip(np.sqrt(floor / np.maximum(fold, 1e-14)), 10 ** (-self.max_cut_db / 20), 1.0)
        pos = phase * NBINS - 0.5
        i0 = np.floor(pos).astype(int)
        frac = pos - i0
        g = gain[i0 % NBINS] * (1 - frac) + gain[(i0 + 1) % NBINS] * frac
        return x * g
