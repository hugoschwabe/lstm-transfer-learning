"""Operator library over causal fits (SPEC §4).

Linear operators (O1-O5, O9) are diagnostics: by the linear-span theorem they
cannot beat the raw-lag control. Gate B candidates are the nonlinear ones:
O6, O7, O8a, O8b, O10, O11.

Every operator is read at the fit's reading position (the window edge unless a
diagnostic says otherwise) and referenced to `anchor`, the known price at the
decision time.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.signal import hilbert

from curves.fitting import FitResult, fit_window
import pcl_config as cfg

LINEAR_OPS = {"O1", "O2", "O3", "O4", "O5", "O9"}
NONLINEAR_OPS = ["O6", "O7", "O8a", "O8b", "O10", "O11"]
ALL_OPS = ["O1", "O2", "O3", "O4", "O5", "O6", "O7", "O8a", "O8b", "O10", "O11"]
# O9 (low-Fourier coefficient vector) is a vector-input diagnostic, not a scalar
# column; it is intentionally absent from ALL_OPS/feature_series.

_VECTOR_COLS = {"O10": ["O10_sin", "O10_cos"], "O11": ["O11_slope", "O11_resid"]}


def op_columns(op: str) -> list[str]:
    """Feature-matrix column names produced by one operator."""
    return _VECTOR_COLS.get(op, [op])


def gate_b_columns() -> list[str]:
    """All feature columns that Gate A's edge-stability rule must cover."""
    return [c for op in NONLINEAR_OPS for c in op_columns(op)]


def _o8a(fr: FitResult) -> float:
    """Bars since the last sign change of f' inside the window.

    Zeros are skipped (they carry the previous sign), and the count is measured
    from the first bar of the new regime. Vectorised: a Python loop over W bars
    per fit would dominate the whole feature grid.
    """
    d1c = fr.d1curve
    if d1c is None or len(d1c) < 3:
        return np.nan
    nz = np.flatnonzero(d1c != 0.0)
    if nz.size < 2:
        return np.nan
    s = np.sign(d1c[nz])
    changes = np.flatnonzero(s[1:] != s[:-1])
    if changes.size == 0:
        return float(len(d1c) - 1)          # no turn inside the window
    j = int(nz[changes[-1] + 1])            # first bar of the current regime
    return float(len(d1c) - 1 - j)


def _o8b(fr: FitResult) -> float:
    """Bars until the edge model predicts f' to cross zero (turning point).

    Uses the same local second-order model for every family,
        f'(pos + s) = d1 + d2 * s   ->   s* = -d1 / d2,
    so the prediction is comparable across families. Reading each family's own
    global tail instead would compare incommensurable objects: a natural cubic
    spline extrapolates as a diverging cubic (its f' essentially never turns)
    and a Fourier partial sum wraps periodically. No opposing curvature means no
    predicted turn (NaN), and a turn beyond min(2W, O8B_MAX_STEPS) is dropped.
    """
    if not (np.isfinite(fr.d1) and np.isfinite(fr.d2)):
        return np.nan
    if fr.d1 == 0.0 or fr.d2 == 0.0:
        return np.nan
    s = -float(fr.d1) / float(fr.d2)
    if not np.isfinite(s) or s <= 0.0:
        return np.nan
    return s if s <= min(2 * fr.W, cfg.O8B_MAX_STEPS) else np.nan


def _o10(fr: FitResult) -> tuple[float, float]:
    """Phase of the analytic signal of f' at the window edge (sin, cos)."""
    d1c = fr.d1curve
    if d1c is None or len(d1c) < 8:
        return np.nan, np.nan
    z = hilbert(d1c - d1c.mean())
    ph = float(np.angle(z[-1]))
    return float(np.sin(ph)), float(np.cos(ph))


def op_vector(fr: FitResult, ywin: np.ndarray, horizon: int,
              swin: Optional[np.ndarray] = None,
              anchor: Optional[float] = None,
              ops: Optional[list[str]] = None) -> dict[str, float]:
    """Operator features at the fit's reading position (all of them by default).

    `horizon` drives O5 (steps beyond the reading position). `anchor` is the
    known price at the decision time; it defaults to the last bar of the window
    and only differs when a diagnostic reads a window whose endpoint has been
    nudged (SPEC §2.3) while the decision time stays at t.

    `ops` restricts the computation to the named operators: each extra operator
    costs real time on a 170k-bar grid (O11 refits the family in warped time),
    so Exp C, which needs one operator at a time, must not pay for eleven.
    """
    want = set(ALL_OPS) if ops is None else set(ops)
    a = float(ywin[-1]) if anchor is None else float(anchor)
    out: dict[str, float] = {}
    if "O1" in want:
        out["O1"] = fr.value - a
    if "O2" in want:
        out["O2"] = fr.d1 * fr.W               # scaled for cross-W comparability
    if "O3" in want:
        out["O3"] = fr.d2 * fr.W ** 2
    if "O4" in want:
        out["O4"] = fr.d3 * fr.W ** 3
    if "O5" in want:
        out["O5"] = (float(np.asarray(fr.extrap(np.array([horizon])))[0]) - a
                     if fr.extrap is not None else np.nan)
    if "O6" in want:
        out["O6"] = (float(np.sum(np.abs(fr.d1curve)))
                     if fr.d1curve is not None else np.nan)
    if "O7" in want:
        out["O7"] = (float(np.sum(np.abs(fr.d2curve)))
                     if fr.d2curve is not None else np.nan)
    if "O8a" in want:
        out["O8a"] = _o8a(fr)
    if "O8b" in want:
        out["O8b"] = _o8b(fr)
    if {"O10_sin", "O10_cos"} & want or "O10" in want:
        s10, c10 = _o10(fr)
        out["O10_sin"], out["O10_cos"] = s10, c10
    if {"O11_slope", "O11_resid"} & want or "O11" in want:
        if swin is not None:
            try:
                out.update(_o11(fr, ywin, swin, fr.pos, a))
            except Exception:
                out["O11_slope"] = np.nan
                out["O11_resid"] = np.nan
        else:
            out["O11_slope"] = np.nan
            out["O11_resid"] = np.nan
    return out


def _o11(fr: FitResult, ywin: np.ndarray, swin: np.ndarray, pos: float,
         anchor: float) -> dict[str, float]:
    """SPEC §4 O11: the SAME family fit, evaluated on warped (trade-count) time.

    The time change has to change the fit, otherwise the operator is just a
    rescaled derivative of the clock-time one. What a time change does is
    redistribute the samples: a basis with a fixed scale (knot density, harmonic
    count, wavelet level, local-poly width) sees a different arrangement of data
    per unit of its own coordinate. So the window is re-expressed as y(s) on a
    uniform grid in warped time and refit with the caller's family and knob.

    Returns the slope dy/ds at the reading point (price per unit activity, so it
    does not confound with how busy the window was) and the fit residual at t.
    Warped time stops at the last bar of the window, so a reading position past
    the endpoint is clamped to the warped edge: no future activity is invented.
    """
    s = np.cumsum(np.maximum(np.asarray(swin, dtype=float), 0.5))   # increasing
    if s[-1] <= s[0]:
        raise ValueError("degenerate warped time")
    w = len(ywin)
    grid = np.linspace(s[0], s[-1], w)
    yg = np.interp(grid, s, ywin)                  # y as a function of activity
    i_pos = int(np.clip(np.floor(pos), 0, w - 1))
    p_warp = (s[i_pos] - s[0]) / (s[-1] - s[0]) * (w - 1)
    sub = fit_window(yg, fr.family, fr.knob, level=fr.level, pos=p_warp)
    ds_step = (s[-1] - s[0]) / (w - 1)             # warped units per grid step
    return {"O11_slope": float(sub.d1) / ds_step,
            "O11_resid": float(anchor - sub.value)}


# ------------------------------------------------------------- series runner
def feature_series(y: np.ndarray, sess: np.ndarray, family: str, knob, W: int,
                   horizon: int, stride: int, swin_src: Optional[np.ndarray] = None,
                   ops: list[str] | None = None,
                   level: int | None = None) -> tuple[np.ndarray, list[str]]:
    """Causal feature matrix (n x n_ops) for one (family, knob, W, horizon).

    Fits are computed every `stride` bars and forward-filled (causal).
    Windows crossing a session start are left NaN until the first valid fit.
    Returns (matrix, column_names).
    """
    n = len(y)
    names = [o for o in (ops or ALL_OPS)]
    cols: list[str] = []
    for o in names:
        cols += op_columns(o)
    mat = np.full((n, len(cols)), np.nan)

    def eligible(t: int) -> bool:
        if t < W - 1 or sess[t - W + 1] != sess[t]:
            return False
        return bool(np.isfinite(y[t - W + 1: t + 1]).all())

    for t in range(W - 1, n, stride):
        if not eligible(t):
            continue
        ywin = y[t - W + 1: t + 1]
        swin = swin_src[t - W + 1: t + 1] if swin_src is not None else None
        fr = fit_window(ywin, family, knob, level=level)
        vec = op_vector(fr, ywin, horizon, swin, ops=names)
        row = [vec.get(c, np.nan) for c in cols]
        # forward-fill until the next computed point
        end = min(t + stride, n)
        mat[t:end] = row
    return mat, cols
