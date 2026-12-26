"""The whole processing chain, fed with fixed 8 ms blocks at 48 kHz."""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from qrmremover.dsp.blanker import ImpulseBlanker
from qrmremover.dsp import passband
from qrmremover.dsp.leveler import Leveler
from qrmremover.dsp.periodic import PeriodicGate
from qrmremover.dsp.resample import FACTOR, PROCESS_RATE, Decimator, Interpolator
from qrmremover.dsp.spectral import AutoNotch, CrashLimiter, LogSpectralGain, NoiseTracker

#: QRM_LEVELER_DEBUG=1 prints what the leveler sees, twice a second, to stderr.
LEVELER_DEBUG = bool(os.environ.get("QRM_LEVELER_DEBUG"))

HOP = 96  # 8 ms at 12 kHz
FRAME = 4 * HOP
BINS = FRAME // 2 + 1
BLOCK = HOP * FACTOR  # samples per call at 48 kHz

#: Resampler filters (2 x 63 samples), blanker look-ahead, STFT overlap,
#: passband filter.
LATENCY = 126 + (FRAME + passband.delay(False)) * FACTOR
#: The same with the sharp passband filter (linked cuts).
SHARP_LATENCY = 126 + (FRAME + passband.delay(True)) * FACTOR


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
    passband_link: bool = False  # cuts move together, sharp filter
    leveler: bool = False  # anti-fading: hold the speech level steady
    leveler_strength: float = 100.0  # percent of the correction that is applied
    contour_db: float = 0.0  # peak (+) or dip (-) around contour_hz
    contour_hz: float = 1500.0
    contour_width: float = 1.5  # octaves
    treble_db: float = 0.0  # high shelf above about 1.5 kHz
    gain_db: float = 0.0


def eq_gain_db(freqs: np.ndarray, contour_db: float, contour_hz: float,
               contour_width: float, treble_db: float) -> np.ndarray:
    """Contour (Gaussian peak/dip on a log-frequency axis) plus a treble
    shelf, in dB."""
    f = np.maximum(freqs, 1.0)
    sigma = max(contour_width, 0.1) / 2
    peak = np.exp(-0.5 * (np.log2(f / max(contour_hz, 1.0)) / sigma) ** 2)
    shelf = f**4 / (f**4 + 1500.0**4)
    return contour_db * peak + treble_db * shelf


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
        self._dry = np.zeros(SHARP_LATENCY)

        self.blanker = ImpulseBlanker(HOP)
        self.periodic = PeriodicGate()
        self.passband = passband.Passband()
        self.tracker = NoiseTracker()
        self.gain = LogSpectralGain()
        self.notch = AutoNotch(BINS)
        self.leveler = Leveler()
        self.leveler_gain_db = 0.0  # what the leveler adds now, for the display
        self._leveler_on = False
        self.leveler_learning = False  # still settling on the station's level
        voice = slice(*np.searchsorted(self.freqs, (300, 2700)))
        self.crash = CrashLimiter(voice)

        self._eq_key: tuple | None = None
        self._eq = np.ones(BINS)

        self._learn_left = 0
        self._learn_total = 1
        self._learned: list[np.ndarray] = []

    # -- noise profile -----------------------------------------------------

    def start_learning(self, seconds: float = 2.0) -> None:
        """Collect the noise profile from the next `seconds` of live input.
        Call it while nobody is talking on the frequency."""
        self._learned = []
        self._learn_total = self._learn_left = int(seconds * PROCESS_RATE / HOP)

    @property
    def learning(self) -> bool:
        return self._learn_left > 0

    @property
    def learn_progress(self) -> float:
        """0 to 1 while the noise profile is being learned."""
        return 1.0 - self._learn_left / self._learn_total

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

    @property
    def latency(self) -> int:
        """Delay in samples at 48 kHz with the current settings."""
        return SHARP_LATENCY if self.settings.passband_link else LATENCY

    # -- processing --------------------------------------------------------

    def process(self, block: np.ndarray) -> np.ndarray:
        """Take `BLOCK` samples at 48 kHz, return `BLOCK` samples delayed by
        `latency`."""
        s = self.settings
        sharp = s.passband_link  # read once: the UI may change it meanwhile
        dry = np.concatenate((self._dry, block))
        self._dry = dry[BLOCK:]
        start = SHARP_LATENCY - (SHARP_LATENCY if sharp else LATENCY)
        dry = dry[start : start + BLOCK]  # as late as the filtered signal

        self.blanker.threshold = s.blanker_threshold
        samples = self.blanker.process(self._down(block), s.blanker)
        if s.periodic_gate:
            samples = self.periodic.process(samples)
        samples = self._spectral(samples)
        wet = self._up(self.passband.process(samples, s.low_cut, s.high_cut, sharp))

        if s.bypass:
            out = dry
        else:
            if s.removed_only:
                wet = dry - wet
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

        # The passband itself is filtered after this stage; here it only tells
        # the measurements what will be heard.
        band = passband.response(self.freqs, s.low_cut, s.high_cut, s.passband_link)
        if s.use_profile and self.profile is not None:
            noise = self.profile
            if s.follow_level:
                # Only the passband counts: out-of-band noise must not skew it.
                # A very narrow one is widened, too few bins measure badly.
                centre = (s.low_cut + s.high_cut) / 2
                half = max((s.high_cut - s.low_cut) / 2, 250.0)
                inside = np.abs(self.freqs - centre) <= half
                if inside.any():
                    ratio = np.median(self.tracker.noise[inside] / self.profile[inside])
                else:
                    ratio = 1.0
                noise = self.profile * np.clip(ratio, 0.25, 4.0)

        mask = np.full(BINS, duck)
        if s.noise_reduction:
            mask = mask * self.gain(power, noise, 10 ** (-s.reduction_db / 20))
        notch = self.notch(power)  # always fed, so enabling it acts at once
        if s.auto_notch:
            mask = mask * notch

        # Anti-fading: measure the cleaned speech before tone and gain.
        if not s.removed_only:
            mask = mask * self._level(s, power, noise, mask, band)

        # The EQ comes last, after the noise reduction, so it does not boost
        # what was just removed. Not in the removed-only monitor.
        if not s.removed_only:
            mask = mask * self._equalizer(s)

        spectrum *= mask
        self.output_power = np.abs(spectrum * band) ** 2
        # sqrt-Hann squared at 75 % overlap sums to 2.
        self._overlap += np.fft.irfft(spectrum, FRAME) * self._window / 2
        out = self._overlap[:HOP].copy()
        self._overlap = np.concatenate((self._overlap[HOP:], np.zeros(HOP)))
        return out

    def _level(self, s: Settings, power: np.ndarray, noise: np.ndarray,
               mask: np.ndarray, band: np.ndarray) -> float:
        inside = band > 0.5
        if not inside.any():
            return 1.0
        # Mean square of the frame's samples (Parseval, sqrt-Hann window), for
        # the cleaned signal and for the noise floor after the same cleaning.
        weight = (mask[inside] * band[inside]) ** 2
        level = 4 * float(np.sum(power[inside] * weight)) / FRAME**2
        floor = 4 * float(np.sum(noise[inside] * weight)) / FRAME**2
        if s.leveler and not self._leveler_on:
            self.leveler = Leveler()  # switched on: learn the station's level afresh
        self._leveler_on = s.leveler
        gain = self.leveler(10 * math.log10(level + 1e-12), 10 * math.log10(floor + 1e-12),
                            s.leveler_strength / 100)
        self.leveler_gain_db = self.leveler.applied_db if s.leveler else 0.0
        self.leveler_learning = s.leveler and self.leveler.learning
        if LEVELER_DEBUG:
            self._debug_frames = getattr(self, "_debug_frames", 0) + 1
            if self._debug_frames % 62 == 0:  # twice a second
                lv = self.leveler
                print(f"leveler: level {10 * math.log10(level + 1e-12):6.1f}"
                      f"  noise {10 * math.log10(floor + 1e-12):6.1f}"
                      f"  envelope {lv.envelope_db or 0:6.1f}  reference {lv.reference_db:6.1f}"
                      f"  gain {lv.gain_db:5.1f}  pause {lv._pause}", file=sys.stderr, flush=True)
        return gain if s.leveler else 1.0

    def _equalizer(self, s: Settings) -> np.ndarray:
        key = (s.contour_db, s.contour_hz, s.contour_width, s.treble_db)
        if key != self._eq_key:
            gain = eq_gain_db(self.freqs, *key)
            self._eq = 10 ** (gain / 20)
            self._eq_key = key
        return self._eq
