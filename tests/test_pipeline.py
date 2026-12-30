"""Synthetic-signal tests: speech-like harmonics with syllable gaps, plus
each interference type."""

import numpy as np
import pytest

from qrmremover.app import process_array
from qrmremover.audio.engine import BLOCK, LIMIT, PREFILL, OutputFifo
from qrmremover.dsp import blanker
from qrmremover.dsp.pipeline import LATENCY, Pipeline, Settings

FS = 48_000


def speech(seconds: float, start: float = 0.0) -> np.ndarray:
    t = np.arange(int(seconds * FS)) / FS
    f0 = 130 + 30 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(f0) / FS
    voice = sum(np.sin(k * phase) / k**0.7 for k in range(2, 18))
    syllables = np.clip(np.sin(2 * np.pi * 2.2 * t), 0, None) ** 0.5
    out = 0.06 * voice * syllables
    out[t < start] = 0
    return out


def noise(n: int, level: float = 0.03, seed: int = 1) -> np.ndarray:
    return level * np.random.default_rng(seed).standard_normal(n)


def only(**on) -> Pipeline:
    off = dict(blanker=False, crash_limiter=False, noise_reduction=False,
               auto_notch=False, periodic_gate=False, low_cut=0.0, high_cut=6000.0)
    return Pipeline(Settings(**{**off, **on}))


def snr_db(clean: np.ndarray, signal: np.ndarray) -> float:
    error = signal - clean
    return 10 * np.log10(np.sum(clean**2) / np.sum(error**2))


def band_limited(x: np.ndarray) -> np.ndarray:
    """What the chain can reproduce at best (everything off)."""
    return process_array(x, only())


def test_transparent_when_everything_is_off():
    x = speech(3)
    assert snr_db(x, band_limited(x)) > 30


def test_bypass_is_a_pure_delay():
    pipeline = Pipeline(Settings(bypass=True))
    x = noise(FS)
    y = process_array(x, pipeline)
    np.testing.assert_allclose(y[:-LATENCY], x[:-LATENCY], atol=1e-6)


def test_removed_only_is_the_difference():
    x = speech(3) + noise(3 * FS)
    kept = process_array(x, Pipeline())
    removed = process_array(x, Pipeline(Settings(removed_only=True)))
    np.testing.assert_allclose(kept + removed, x, atol=1e-5)


def noise_reduction_gain(learn: bool) -> tuple[float, float]:
    clean = speech(8, start=3)
    noisy = clean + noise(len(clean))
    pipeline = only(noise_reduction=True)
    if learn:
        pipeline.start_learning(2.0)
    out = process_array(noisy, pipeline)
    tail = slice(3 * FS, None)
    reference = band_limited(clean)[tail]
    before = snr_db(reference, band_limited(noisy)[tail])
    return before, snr_db(reference, out[tail])


@pytest.mark.parametrize("learn", [False, True])
def test_noise_reduction_improves_snr(learn):
    before, after = noise_reduction_gain(learn)
    assert after - before > 4


def test_learned_profile_is_saved_and_loaded(tmp_path):
    pipeline = Pipeline()
    pipeline.start_learning(1.0)
    process_array(noise(2 * FS), pipeline)
    assert pipeline.profile is not None and pipeline.settings.use_profile
    pipeline.save_profile(tmp_path / "p.npy")
    other = Pipeline()
    assert other.load_profile(tmp_path / "p.npy")
    np.testing.assert_array_equal(other.profile, pipeline.profile)


def test_blanker_removes_clicks():
    clean = speech(6)
    noisy = clean + noise(len(clean), 0.003)
    clicked = noisy.copy()
    for at in range(FS, 6 * FS - FS // 2, 5000):
        clicked[at : at + 12] += 0.8
    reference = band_limited(noisy)
    without = snr_db(reference, band_limited(clicked))
    with_blanker = snr_db(reference, process_array(clicked, only(blanker=True)))
    assert with_blanker - without > 8


def test_blanker_turns_down_pulse_bursts():
    hiss = noise(6 * FS, 0.01)
    pulses = np.zeros(len(hiss))
    for start in range(FS // 2, len(pulses) - FS // 10, FS // 5):
        for k in range(3):
            pulses[start + k * 126] = 2.0  # 2.6 ms apart, as heard on air
    x = band_limited(hiss + pulses)

    def peak(threshold):
        y = process_array(x, only(blanker=True, blanker_threshold=threshold))
        return np.percentile(np.abs(y[FS:]), 99.9)

    assert peak(4) < 0.6 * peak(7)


def test_pulse_limiter_spares_voice(monkeypatch):
    x = speech(5) + noise(5 * FS, 0.003)
    reference = band_limited(x)

    def quality():
        chain = only(blanker=True, blanker_threshold=4)
        return snr_db(reference, process_array(x, chain))

    with_limiter = quality()
    monkeypatch.setattr(blanker, "PULSE_MAX_THRESHOLD", 0.0)
    assert quality() - with_limiter < 1.0


def test_blanker_leaves_clean_speech_alone():
    x = speech(5) + noise(5 * FS, 0.003)
    assert snr_db(band_limited(x), process_array(x, only(blanker=True))) > 20


def test_auto_notch_removes_carrier():
    clean = speech(8)
    tone = 0.1 * np.sin(2 * np.pi * 1875 * np.arange(len(clean)) / FS)
    pipeline = only(auto_notch=True)
    out = process_array(clean + tone, pipeline)
    spectrum = np.abs(np.fft.rfft(out[4 * FS : 8 * FS]))
    before = np.abs(np.fft.rfft((clean + tone)[4 * FS : 8 * FS]))
    assert 20 * np.log10(before[1875 * 4] / spectrum[1875 * 4]) > 20


def test_crash_limiter_ducks_lightning_but_not_speech():
    x = speech(8) + noise(8 * FS, 0.005)
    burst = slice(6 * FS, 6 * FS + FS // 5)
    crashed = x.copy()
    crashed[burst] += noise(FS // 5, 0.6, seed=2)
    out = process_array(crashed, only(crash_limiter=True))
    plain = band_limited(crashed)
    assert np.std(out[burst]) < 0.5 * np.std(plain[burst])
    assert snr_db(band_limited(x)[: 5 * FS], out[: 5 * FS]) > 25


def test_output_fifo_prefills_and_trims():
    fifo = OutputFifo()
    block = np.ones(BLOCK, dtype=np.float32)
    fifo.write(block)
    assert not fifo.read(BLOCK).any()  # still filling
    for _ in range(PREFILL // BLOCK):
        fifo.write(block)
    assert fifo.read(BLOCK).all()
    for _ in range(LIMIT // BLOCK + 1):
        fifo.write(block)
    assert fifo.dropouts >= 1


def buzz(n: int, hz: float = 50.0, duty: float = 0.2, level: float = 0.1, seed: int = 3):
    """Noise that is only on for `duty` of every period."""
    t = np.arange(n) / FS
    on = (t * hz) % 1.0 < duty
    return level * on * np.random.default_rng(seed).standard_normal(n)


def test_periodic_gate_flattens_buzz() -> None:
    n = 6 * FS
    x = buzz(n) + noise(n, 0.01, seed=5)

    def modulation(y: np.ndarray) -> float:
        env = np.sqrt((y[2 * FS :][: 4 * FS // 48 * 48].reshape(-1, 48) ** 2).mean(1))
        return env.std() / env.mean()

    off = process_array(x, Pipeline(Settings(periodic_gate=False)))
    on = process_array(x, Pipeline(Settings(periodic_gate=True)))
    assert modulation(on) < 0.5 * modulation(off)


def tone_level_db(x: np.ndarray, hz: float) -> float:
    t = np.arange(len(x)) / FS
    tone = np.sin(2 * np.pi * hz * t)
    return 20 * np.log10(abs(np.mean(x[FS:] * tone[FS:])) * 2)


@pytest.mark.parametrize("hz, expected", [(1500, 9.0), (300, 0.0)])
def test_contour_boosts_around_its_frequency(hz, expected):
    t = np.arange(2 * FS) / FS
    x = 0.1 * np.sin(2 * np.pi * hz * t)
    flat = tone_level_db(process_array(x, only()), hz)
    boosted = tone_level_db(process_array(x, only(contour_db=9.0, contour_hz=1500.0)), hz)
    assert boosted - flat == pytest.approx(expected, abs=1.5)


def test_treble_shelf_lifts_highs_not_lows():
    t = np.arange(2 * FS) / FS
    for hz, expected in ((3000, 6.0), (200, 0.0)):
        x = 0.1 * np.sin(2 * np.pi * hz * t)
        flat = tone_level_db(process_array(x, only()), hz)
        lifted = tone_level_db(process_array(x, only(treble_db=6.0)), hz)
        assert lifted - flat == pytest.approx(expected, abs=1.0)


def fading(n: int, depth_db: float = 14.0) -> np.ndarray:
    """Slow QSB, about 1.5 dB/s at its steepest: a long swing and a shorter one."""
    t = np.arange(n) / FS
    swing = np.sin(2 * np.pi * t / 18 + 0.3) + 0.4 * np.sin(2 * np.pi * t / 7 + 1.2)
    swing = (swing - swing.max()) / (swing.max() - swing.min())  # 0 .. -1
    return 10 ** (depth_db * swing / 20)


def talk_bursts(n: int, seed: int = 5) -> np.ndarray:
    """1 while somebody talks: 3-10 s of speech, 1-4 s of silence."""
    rng = np.random.default_rng(seed)
    out, i = np.zeros(n), 0
    while i < n:
        on, off = int(rng.uniform(3, 10) * FS), int(rng.uniform(1, 4) * FS)
        out[i:i + on] = 1
        i += on + off
    return out


def talking_swing_db(y: np.ndarray, talking: np.ndarray) -> float:
    """Spread of the per-second peak level, over the seconds somebody talks all through."""
    peaks = np.abs(y[: len(y) // FS * FS]).reshape(-1, FS).max(axis=1)
    on = talking[: len(y) // FS * FS].reshape(-1, FS).min(axis=1) > 0  # whole seconds only
    on[:3] = False  # settling
    return float(np.std(20 * np.log10(peaks[on])))


def syllable_spread_db(x: np.ndarray) -> float:
    """How much the 25 ms level varies within speech, in dB."""
    rms = np.sqrt(np.mean(x[: len(x) // 1200 * 1200].reshape(-1, 1200) ** 2, axis=1))
    return float(np.std(20 * np.log10(rms[rms > 0.3 * rms.max()])))


@pytest.mark.parametrize("peak, noise_level, ratio", [
    (0.2, 0.004, 0.5),
    (0.1, 0.01, 0.5),  # about 10 dB above the noise
    (0.08, 0.02, 0.6),  # about 2 dB above it: a real, poor band
])
def test_leveler_restores_a_fading_station(peak, noise_level, ratio):
    n = 90 * FS
    talking = talk_bursts(n)
    x = speech(90) / 0.06 * peak * talking * fading(n) + noise(n, noise_level)
    off = process_array(x, only(noise_reduction=True, leveler=False))
    on = process_array(x, only(noise_reduction=True, leveler=True))
    assert talking_swing_db(on, talking) < ratio * talking_swing_db(off, talking)


def test_leveler_strength_scales_the_correction():
    n = 60 * FS
    talking = talk_bursts(n)
    x = speech(60) / 0.06 * 0.2 * talking * fading(n) + noise(n, 0.004)
    swing = {s: talking_swing_db(process_array(x, only(noise_reduction=True, leveler=True,
                                                       leveler_strength=s)), talking)
             for s in (0.0, 50.0, 100.0)}
    assert swing[100.0] < swing[50.0] < swing[0.0]


def test_leveler_keeps_the_syllables():
    """Only the slow fade is corrected, not the speech dynamics."""
    x = speech(20) / 0.06 * 0.2 + noise(20 * FS, 0.003)
    off = process_array(x, only(noise_reduction=True, leveler=False))
    on = process_array(x, only(noise_reduction=True, leveler=True))
    assert syllable_spread_db(on) > 0.8 * syllable_spread_db(off)


def test_leveler_never_cuts_a_steady_station():
    x = speech(20) / 0.06 * 0.2 + noise(20 * FS, 0.003)
    off = process_array(x, only(noise_reduction=True, leveler=False))
    on = process_array(x, only(noise_reduction=True, leveler=True))
    assert np.abs(on).max() < 1.5 * np.abs(off).max()


def test_leveler_lets_go_of_the_gain_in_a_long_pause():
    voice = speech(10) / 0.06 * 0.1 * fading(10 * FS, 25)
    x = np.concatenate((voice, np.zeros(10 * FS))) + noise(20 * FS, 0.004)
    pipeline = only(noise_reduction=True, leveler=True)
    process_array(x[:10 * FS], pipeline)
    assert pipeline.leveler.gain_db > 3  # it was working during the over
    process_array(x[10 * FS:], pipeline)
    assert pipeline.leveler.gain_db < 0.5  # and the hiss is not left pumped up


@pytest.mark.parametrize("width", [50.0, 80.0])
def test_passband_narrows_to_one_ft8_signal(width):
    pipeline = only(low_cut=1500 - width / 2, high_cut=1500 + width / 2)
    t = np.arange(3 * FS) / FS

    def gain_db(hz: float) -> float:
        x = 0.1 * np.sin(2 * np.pi * hz * t)
        return tone_level_db(process_array(x, pipeline), hz) + 20

    assert gain_db(1500) > -1
    for hz in (1400, 1600):  # the neighbouring signal
        assert gain_db(hz) < -40


def test_linked_passband_cuts_sharply():
    pipeline = only(low_cut=370.0, high_cut=450.0, passband_link=True)
    t = np.arange(3 * FS) / FS

    def gain_db(hz: float) -> float:
        x = 0.1 * np.sin(2 * np.pi * hz * t)
        # Leave out the end: the tone stopping short is a click, not leakage.
        return tone_level_db(process_array(x, pipeline)[:-FS // 2], hz) + 20

    assert gain_db(410) > -1
    for hz in (350, 470, 1500):  # 20 Hz outside the edges, and far away
        assert gain_db(hz) < -70


def test_linked_passband_keeps_bypass_and_removed_aligned():
    x = noise(FS)
    pipeline = Pipeline(Settings(bypass=True, passband_link=True))
    y = process_array(x, pipeline)
    np.testing.assert_allclose(y[:-pipeline.latency], x[:-pipeline.latency], atol=1e-6)
