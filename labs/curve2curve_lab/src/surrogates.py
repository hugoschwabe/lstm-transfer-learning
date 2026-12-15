"""Surrogate battery (protocol §8, SPEC §8). All operate on the return array
and rebuild y the same way the loader does, so downstream code sees an
ordinary BarData-like object.
"""
from __future__ import annotations

import numpy as np

from .config import BARS_PER_SESSION
from .data import BarData


def _rebuild(bd: BarData, r_s: np.ndarray) -> BarData:
    y = np.zeros_like(bd.y)
    for s in np.unique(bd.sess):
        m = bd.sess == s
        y[m] = np.cumsum(r_s[m])
    return BarData(bd.asset + "_surr", bd.ts, y, r_s, bd.sess, bd.n)


def phase_randomized(bd: BarData, rng: np.random.Generator) -> BarData:
    """Preserve |FFT| of within-session returns, randomize phases."""
    r_s = np.zeros_like(bd.r)
    for s in np.unique(bd.sess):
        m = bd.sess == s
        x = bd.r[m]
        F = np.fft.rfft(x)
        phase = rng.uniform(0, 2 * np.pi, len(F))
        phase[0] = 0.0                       # keep mean
        if len(x) % 2 == 0:
            phase[-1] = 0.0                  # Nyquist stays real
        r_s[m] = np.fft.irfft(np.abs(F) * np.exp(1j * phase), n=len(x))
    return _rebuild(bd, r_s)


def block_bootstrap(bd: BarData, rng: np.random.Generator) -> BarData:
    """Resample contiguous 390-bar blocks from the flat return series and
    splice them into the original session layout. Session-level resampling
    would be a no-op for within-session metrics, so blocks cut across
    session boundaries (this also scrambles the session-start zero pattern,
    which is part of what the surrogate must destroy)."""
    L = BARS_PER_SESSION
    n = bd.n
    starts = rng.integers(0, max(1, n - L), size=n // L + 2)
    r_s = np.concatenate([bd.r[s:s + L] for s in starts])[:n]
    return _rebuild(bd, r_s)


def feature_row_shuffle(X: np.ndarray, sess: np.ndarray,
                        rng: np.random.Generator) -> np.ndarray:
    """Permute feature rows within each session (breaks feature->target
    linkage, preserves feature marginals and NaN pattern)."""
    out = X.copy()
    for s in np.unique(sess):
        m = np.where(sess == s)[0]
        out[m] = X[rng.permutation(m)]
    return out
