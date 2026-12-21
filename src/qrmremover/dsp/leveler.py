"""Anti-fading leveler (a slow, noise-aware AGC working on the cleaned signal)."""

from __future__ import annotations

import math

FRAME_MS = 8.0  # one call per hop


def _coef(tau_ms: float) -> float:
    return 1.0 - math.exp(-FRAME_MS / tau_ms)


class Leveler:
    """Keeps the speech level constant while the signal fades (QSB).

    No fading period is needed: a peak follower with a fast attack and a slow
    release tracks the envelope, and the gain is the distance to the target.
    The follower and the gain only move while speech is clearly above the
    noise, so a fade into the noise or a pause is held instead of being
    pumped up (which would only raise the noise)."""

    TARGET_DB = -26.0  # speech level held at the output, dBFS (mean square)
    MIN_SNR_DB = 8.0
    ATTACK = _coef(40)  # envelope follower
    RELEASE = _coef(250)
    GAIN_UP = _coef(120)  # gain smoothing: boosts slowly...
    GAIN_DOWN = _coef(40)  # ...but cuts fast, so a returning signal does not blast

    def __init__(self) -> None:
        self.envelope_db: float | None = None
        self.gain_db = 0.0

    def __call__(self, level_db: float, snr_db: float, max_db: float) -> float:
        """Return the linear gain for this frame. `level_db` is the cleaned
        speech level of the frame, `snr_db` its signal-to-noise ratio."""
        if snr_db >= self.MIN_SNR_DB:
            if self.envelope_db is None:
                self.envelope_db = level_db
            rate = self.ATTACK if level_db > self.envelope_db else self.RELEASE
            self.envelope_db += rate * (level_db - self.envelope_db)
            want = min(max(self.TARGET_DB - self.envelope_db, -max_db), max_db)
            rate = self.GAIN_UP if want > self.gain_db else self.GAIN_DOWN
            self.gain_db += rate * (want - self.gain_db)
        return 10 ** (self.gain_db / 20)
