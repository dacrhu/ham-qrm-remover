"""The whole processing chain, fed with fixed 8 ms blocks at 48 kHz."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from qrmremover.dsp.blanker import ImpulseBlanker
from qrmremover.dsp.periodic import PeriodicGate
from qrmremover.dsp.resample import FACTOR, PROCESS_RATE, Decimator, Interpolator
from qrmremover.dsp.spectral import AutoNotch, CrashLimiter, LogSpectralGain, NoiseTracker

HOP = 96  # 8 ms at 12 kHz
FRAME = 4 * HOP
BINS = FRAME // 2 + 1
BLOCK = HOP * FACTOR  # samples per call at 48 kHz

#: Resampler filters (2 x 63 samples), blanker look-ahead, STFT overlap.
LATENCY = 126 + (HOP + FRAME - HOP) * FACTOR


@dataclass
class Settings:
    """Plain attributes, so the UI thread can change them while audio runs."""

    bypass: bool = False
    removed_only: bool = False  # listen to what is being filtered out
    blanker: bool = True
    blanker_threshold: float = 7.0
    crash_limiter: bool = True
    crash_threshold_db: float = 6.0
    periodic_gate: bool = True  # flatten mains-synchronous noise bursts
    noise_reduction: bool = True
    reduction_db: float = 15.0
    use_profile: bool = False  # learned profile instead of the live tracker
    follow_level: bool = True  # scale the profile with the current noise level
    auto_notch: bool = True
    low_cut: float = 200.0
    high_cut: float = 3000.0
    gain_db: float = 0.0


class Pipeline:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.profile: np.ndarray | None = None
        self.freqs = np.fft.rfftfreq(FRAME, 1 / PROCESS_RATE)
        #: Power spectra of the latest frame, for the display.
        self.input_power = np.zeros(BINS)
        self.output_power = np.zeros(BINS)

        self._window = np.sqrt(np.hanning(FRAME + 1)[:-1])
        self._frame = np.zeros(FRAME)
        self._overlap = np.zeros(FRAME)
        self._down = Decimator()
        self._up = Interpolator()
        self._dry = np.zeros(LATENCY)

        self.blanker = ImpulseBlanker(HOP)
        self.periodic = PeriodicGate()
        self.tracker = NoiseTracker()
        self.gain = LogSpectralGain()
        self.notch = AutoNotch(BINS)
        voice = slice(*np.searchsorted(self.freqs, (300, 2700)))
        self.crash = CrashLimiter(voice)

        self._learn_left = 0
        self._learned: list[np.ndarray] = []

    # -- noise profile -----------------------------------------------------

    def start_learning(self, seconds: float = 2.0) -> None:
        """Collect the noise profile from the next `seconds` of live input.
        Call it while nobody is talking on the frequency."""
        self._learned = []
        self._learn_left = int(seconds * PROCESS_RATE / HOP)

    @property
    def learning(self) -> bool:
        return self._learn_left > 0

    def _learn(self, power: np.ndarray) -> None:
        self._learned.append(power)
        self._learn_left -= 1
        if self._learn_left:
            return
        frames = np.array(self._learned)
        # Drop the loudest tenth, so a crash during learning does not count.
        total = frames.sum(axis=1)
        frames = frames[total <= np.percentile(total, 90)]
        self.profile = frames.mean(axis=0) + 1e-12
        self.settings.use_profile = True
        self._learned = []

    def save_profile(self, path: Path) -> None:
        if self.profile is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as f:
                np.save(f, self.profile)

    def load_profile(self, path: Path) -> bool:
        try:
            profile = np.load(path, allow_pickle=False)
        except (OSError, ValueError):
            return False
        if profile.shape != (BINS,):
            return False
        self.profile = profile
        return True

    # -- processing --------------------------------------------------------

    def process(self, block: np.ndarray) -> np.ndarray:
        """Take `BLOCK` samples at 48 kHz, return `BLOCK` samples delayed by
        `LATENCY`."""
        s = self.settings
        dry = np.concatenate((self._dry, block))
        self._dry = dry[BLOCK:]

        self.blanker.threshold = s.blanker_threshold
        samples = self.blanker.process(self._down(block), s.blanker)
        if s.periodic_gate:
            samples = self.periodic.process(samples)
        wet = self._up(self._spectral(samples))

        if s.bypass:
            out = dry[:BLOCK]
        else:
            if s.removed_only:
                wet = dry[:BLOCK] - wet
            out = wet * 10 ** (s.gain_db / 20)
        return np.clip(out, -1.0, 1.0).astype(np.float32)

    def _spectral(self, samples: np.ndarray) -> np.ndarray:
        s = self.settings
        self._frame = np.concatenate((self._frame[HOP:], samples))
        spectrum = np.fft.rfft(self._frame * self._window)
        power = np.abs(spectrum) ** 2
        self.input_power = power

        if self.learning:
            self._learn(power)

        self.crash.threshold_db = s.crash_threshold_db
        duck = self.crash(power) if s.crash_limiter else 1.0

        # Keep crashes out of the noise estimate.
        if duck == 1.0 or self.tracker.noise is None:
            noise = self.tracker.update(power)
        else:
            noise = self.tracker.noise

        if s.use_profile and self.profile is not None:
            noise = self.profile
            if s.follow_level:
                ratio = np.median(self.tracker.noise / self.profile)
                noise = self.profile * np.clip(ratio, 0.25, 4.0)

        mask = self._bandpass(s.low_cut, s.high_cut) * duck
        if s.noise_reduction:
            mask = mask * self.gain(power, noise, 10 ** (-s.reduction_db / 20))
        notch = self.notch(power)  # always fed, so enabling it acts at once
        if s.auto_notch:
            mask = mask * notch

        spectrum *= mask
        self.output_power = np.abs(spectrum) ** 2
        # sqrt-Hann squared at 75 % overlap sums to 2.
        self._overlap += np.fft.irfft(spectrum, FRAME) * self._window / 2
        out = self._overlap[:HOP].copy()
        self._overlap = np.concatenate((self._overlap[HOP:], np.zeros(HOP)))
        return out

    def _bandpass(self, low: float, high: float) -> np.ndarray:
        """Audio passband with 100 Hz raised-cosine edges."""
        rise = np.clip((self.freqs - low) / 100 + 0.5, 0, 1)
        fall = np.clip((high - self.freqs) / 100 + 0.5, 0, 1)
        return np.sin(np.pi / 2 * rise) ** 2 * np.sin(np.pi / 2 * fall) ** 2
