"""Target builder — the ONLY code path allowed to read bars > t (protocol §5).

Oracle fit over [t-W+1, t+x] (same family+knob as the feature fit, window
length W+x), future segment = oracle curve sampled at N_SAMPLES equispaced
points on (t, t+x]. Never call this from a feature path; the firewall test
asserts features.py never imports this module.
"""
from __future__ import annotations

import numpy as np

from .config import N_SAMPLES
from .curves import Fitter, sample_positions
from .data import BarData


def oracle_samples(bd: BarData, t: int, x: int, family: str, knob,
                   W: int) -> np.ndarray:
    """(N_SAMPLES,) oracle future-segment values, or NaN if window invalid."""
    lo, hi = t - W + 1, t + x
    if not bd.window_ok(lo, hi):
        return np.full(N_SAMPLES, np.nan)
    fo = Fitter(family, knob, W + x)
    c = fo.coefs(bd.y[lo:hi + 1])
    s = sample_positions(x, N_SAMPLES)                    # bars ahead of t
    pos = (W - 1) + s                                     # in fit coordinates
    dense = fo.curve(c)
    grid = np.arange(W + x, dtype=float)
    return np.interp(pos, grid, dense)


def target_matrix(bd: BarData, x: int, family: str, knob, W: int,
                  stride: int = 1) -> np.ndarray:
    out = np.full((bd.n, N_SAMPLES), np.nan)
    for t in range(W - 1, bd.n - x, stride):
        out[t] = oracle_samples(bd, t, x, family, knob, W)
    return out
