"""Anti-fading leveler: rides the volume like an operator does."""

from __future__ import annotations

import math

FRAME_MS = 8.0  # one call per hop


def _coef(tau_ms: float) -> float:
    return 1.0 - math.exp(-FRAME_MS / tau_ms)


def _per_frame(db_per_second: float) -> float:
    return db_per_second * FRAME_MS / 1000


class Leveler:
    """Restores the speech level when the signal fades (QSB).

    What a person does with the volume knob: the station is heard at its
    usual level, it sinks, so turn up by as much as it sank; when it comes
    back, turn down again. In numbers:

    - the *envelope* is the peak speech level of the last moments: it rises
      quickly, is held for a short while and then falls slowly, so syllables
      and short pauses do not move it, only a fade does;
    - the *reference* is the best envelope of the last minute or so, falling
      very slowly (the station's usual level);
    - the gain is reference minus envelope, never negative: the leveler only
      fills in what the fading took away.

    No fading period is needed, and nothing is imposed on the overall
    loudness. Two more rules:
    - the envelope only moves in frames that stand clearly above the noise
      floor (after noise reduction), so a pause freezes it; the first seconds
      of speech after a pause follow faster, because the fade went on during
      the pause;
    - in a longer pause the gain eases back to zero, so the hiss is not
      pumped up between the overs; it is back within a fraction of a second
      when speech returns.

    There is deliberately no cap tied to the noise level: on a real band the
    speech is only a few dB above the noise, and the operator turning up the
    volume knob accepts the louder hiss as well. What is not worth lifting
    (speech buried in the noise) the gate leaves alone."""

    GATE_DB = 4.0  # a frame is speech when it is this far above the noise floor
    MAX_DB = 24.0  # largest boost
    RELAX_FRAMES = round(1500 / FRAME_MS)  # a pause this long takes the gain back
    RELAX = _coef(400)
    SMOOTHING = _coef(80)  # a single 8 ms frame jumps about; the level is its ~80 ms average
    ATTACK = _coef(30)
    HOLD_FRAMES = round(800 / FRAME_MS)
    DECAY_DB_FRAME = _per_frame(3.0)  # the envelope follows a fade of up to 3 dB/s
    FAST_DECAY_DB_FRAME = _per_frame(12.0)  # just after a pause
    PAUSE_FRAMES = round(1000 / FRAME_MS)  # this much silence counts as a pause
    REACQUIRE_FRAMES = round(2000 / FRAME_MS)  # speech frames that follow fast after it
    REFERENCE_DECAY_DB_FRAME = _per_frame(0.05)  # the usual level fades from memory very slowly
    LEARN_FRAMES = round(3000 / FRAME_MS)  # speech needed before the usual level can be trusted
    FORGET_FRAMES = round(30_000 / FRAME_MS)  # after this much silence: a new station
    GAIN_UP = _coef(100)
    GAIN_DOWN = _coef(40)  # cuts fast, so a returning signal does not blast

    def __init__(self) -> None:
        self.envelope_db: float | None = None
        self.reference_db = 0.0
        self.gain_db = 0.0  # what the leveler would add
        self.applied_db = 0.0  # what it adds at the chosen strength (for the display)
        self._hold = 0
        self._pause = 0
        self._fast = 0
        self._power: float | None = None
        self._speech_frames = 0

    def __call__(self, level_db: float, noise_db: float, strength: float = 1.0) -> float:
        """Return the linear gain for this frame. `level_db` is the level of
        the cleaned frame, `noise_db` that of the noise floor after the same
        cleaning, `strength` 0..1 how much of the correction is applied."""
        power = 10 ** (level_db / 10)
        self._power = power if self._power is None else (
            self._power + self.SMOOTHING * (power - self._power))
        level_db = 10 * math.log10(self._power + 1e-12)
        if level_db - noise_db >= self.GATE_DB:
            if self.envelope_db is None:
                self.envelope_db = self.reference_db = level_db
            if self._pause >= self.PAUSE_FRAMES:
                self._fast = self.REACQUIRE_FRAMES
            self._pause = 0
            self._speech_frames += 1
            self._follow(level_db)
            self.reference_db = max(self.envelope_db,
                                    self.reference_db - self.REFERENCE_DECAY_DB_FRAME)
        else:
            self._pause += 1
            if self._pause == self.FORGET_FRAMES:
                self.envelope_db = None  # the next speech sets the usual level afresh
                self._speech_frames = 0
        if self.envelope_db is None:
            return 1.0

        want = min(max(self.reference_db - self.envelope_db, 0.0), self.MAX_DB)
        rate = self.GAIN_UP if want > self.gain_db else self.GAIN_DOWN
        if self._pause >= self.RELAX_FRAMES:
            want, rate = 0.0, self.RELAX
        self.gain_db += rate * (want - self.gain_db)
        self.applied_db = strength * self.gain_db
        return 10 ** (self.applied_db / 20)

    @property
    def learning(self) -> bool:
        """True until a few seconds of speech have set the station's usual level.
        It already works meanwhile, but if the fade started before, the level
        it takes as usual is too low."""
        return self._speech_frames < self.LEARN_FRAMES

    def _follow(self, level_db: float) -> None:
        if level_db > self.envelope_db:
            self.envelope_db += self.ATTACK * (level_db - self.envelope_db)
            self._hold = self.HOLD_FRAMES
        elif self._hold > 0:
            self._hold -= 1
        else:
            fall = self.FAST_DECAY_DB_FRAME if self._fast > 0 else self.DECAY_DB_FRAME
            self.envelope_db -= min(fall, self.envelope_db - level_db)
        if self._fast > 0:
            self._fast -= 1
