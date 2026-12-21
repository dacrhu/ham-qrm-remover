"""Synthetic-signal tests: speech-like harmonics with syllable gaps, plus
each interference type."""

import numpy as np
import pytest

from qrmremover.app import process_array
from qrmremover.audio.engine import BLOCK, LIMIT, PREFILL, OutputFifo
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


def fading(n: int) -> np.ndarray:
    """Slow, irregular QSB: 25 dB deep, 0.15 Hz (a 7 s period)."""
    t = np.arange(n) / FS
    return 10 ** (-25 / 20 * (0.5 - 0.5 * np.sin(2 * np.pi * 0.15 * t)))


def level_swing_db(x: np.ndarray) -> float:
    """Spread of the per-second peak level (speech has gaps), in dB."""
    peaks = np.abs(x[: len(x) // FS * FS]).reshape(-1, FS).max(axis=1)[2:]  # skip settling
    return 20 * np.log10(peaks.max() / peaks.min())


def test_leveler_flattens_fading_without_lifting_noise():
    n = 20 * FS
    x = 2 * speech(20) * fading(n) + noise(n, 0.0005)
    off = process_array(x, only(leveler=False))
    on = process_array(x, only(leveler=True, leveler_db=24.0))
    assert level_swing_db(on) < 0.5 * level_swing_db(off)

    # A pause with nothing but noise must not be boosted.
    pause = noise(10 * FS, 0.003)
    quiet = process_array(np.concatenate((2 * speech(10), pause)), only(leveler=True))
    assert np.sqrt(np.mean(quiet[-3 * FS:] ** 2)) < 2 * 0.003
