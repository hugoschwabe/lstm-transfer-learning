"""Feature builder — reads bars <= t ONLY (protocol §5, firewall).

This module must never import `targets` (tested). Features: the coefficient
vector of the causal fit plus the two window-integrated, edge-robust
quantities allowed by SPEC §3 (int |df|, int |d2f|). Raw endpoint
derivatives are NOT features anywhere in this package.
"""
from __future__ import annotations

import numpy as np

from .curves import Fitter
from .data import BarData


def feature_row(f: Fitter, ywin: np.ndarray) -> np.ndarray:
    c = f.coefs(ywin)
    curve = f.full_curve(c, ywin)
    d1 = np.abs(np.diff(curve)).sum()
    d2 = np.abs(np.diff(curve, 2)).sum() if len(curve) > 2 else 0.0
    return np.r_[c, d1, d2]


def feature_matrix(bd: BarData, family: str, knob, W: int,
                   stride: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """(n, ndim+2) feature matrix; rows NaN where the window is invalid.

    Returns (X, valid) with valid[t] True iff the window [t-W+1, t] lies in
    one session. Computed at `stride`, forward-filled only for the row
    index grid (invalid rows stay NaN).
    """
    f = Fitter(family, knob, W)
    X = np.full((bd.n, f.ndim + 2), np.nan)
    valid = np.zeros(bd.n, dtype=bool)
    for t in range(W - 1, bd.n, stride):
        lo = t - W + 1
        if not bd.window_ok(lo, t):
            continue
        valid[t] = True
        X[t] = feature_row(f, bd.y[lo:t + 1])
    return X, valid


def coefs_only(bd: BarData, family: str, knob, W: int,
               stride: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """(n, ndim) coefficient series for the M2 state (same validity rule)."""
    f = Fitter(family, knob, W)
    C = np.full((bd.n, f.ndim), np.nan)
    valid = np.zeros(bd.n, dtype=bool)
    for t in range(W - 1, bd.n, stride):
        lo = t - W + 1
        if not bd.window_ok(lo, t):
            continue
        valid[t] = True
        C[t] = f.coefs(bd.y[lo:t + 1])
    return C, valid
