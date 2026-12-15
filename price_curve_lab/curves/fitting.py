"""Causal near-interpolating function families (SPEC §3, protocol.md).

Every family fits ONLY the trailing window it is given and exposes value and
derivatives at a reading position `pos` (default: the window edge, index W-1),
the reconstructed curve over the window, and extrapolation beyond `pos`.
Nothing here sees future data: callers pass windows ending at (or before) the
decision time and read features AT the decision time.

`pos` exists for the SPEC §2.3 edge-stability diagnostic, which holds the
reading point fixed at t while nudging the window endpoint by +/-1, +/-2 bars:
  * endpoint moved right  -> window longer than W, pos = W-1 is interior
  * endpoint moved left   -> window shorter than W, pos > len(ywin)-1 means
    reading by extrapolation (families extrapolate locally from the edge).

Extrapolation convention: families with a genuine closed form beyond the edge
(F1 spline, F2 Fourier) use it. The discrete families (F3 wavelet, F4 SG) use
the local second-order Taylor expansion at the reading point,
    f(pos + s) = value + d1*s + d2*s^2/2,   f'(pos + s) = d1 + d2*s,
so a turning point can exist (O8b) instead of being structurally NaN. value,
d1, d2 are each (weakly) linear functionals of the window, so O5 stays inside
the linear span of SPEC §4.1.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pywt
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter


@dataclass
class FitResult:
    family: str
    knob: float
    W: int
    pos: float = np.nan                 # reading position in window coords
    level: Optional[int] = None         # effective wavelet level (F3 only)
    value: float = np.nan
    d1: float = np.nan
    d2: float = np.nan
    d3: float = np.nan
    curve: Optional[np.ndarray] = None      # reconstruction over window (len W)
    d1curve: Optional[np.ndarray] = None    # first derivative over window
    d2curve: Optional[np.ndarray] = None    # second derivative over window
    coeffs: Optional[np.ndarray] = None     # fixed-length coefficient vector
    extrap: Optional[Callable[[np.ndarray], np.ndarray]] = None      # steps->value
    d1extrap: Optional[Callable[[np.ndarray], np.ndarray]] = None    # steps->d1


def default_level(W: int) -> int:
    """Pre-registered wavelet level: floor(log2 W) - 2, minimum 1."""
    return max(1, int(np.floor(np.log2(W))) - 2)


def _read_pos(pos: Optional[float], W: int) -> float:
    return float(W - 1) if pos is None else float(pos)


def _grid_index(pos: float, W: int) -> tuple[int, float]:
    """Nearest grid index at/below pos and the fractional offset from it."""
    i = int(np.clip(int(np.floor(pos)), 0, W - 1))
    return i, float(pos) - i


def _taylor_read(arr: np.ndarray, d1a: np.ndarray, d2a: np.ndarray,
                 pos: float) -> tuple[float, float, float]:
    """Read value/d1/d2 of a discrete reconstruction at `pos` (extrapolating
     with the local second-order expansion when pos is past the last sample)."""
    W = len(arr)
    i, dx = _grid_index(pos, W)
    value = float(arr[i] + d1a[i] * dx + 0.5 * d2a[i] * dx ** 2)
    d1v = float(d1a[i] + d2a[i] * dx)
    return value, d1v, float(d2a[i])


def _taylor_extrap(value: float, d1v: float, d2v: float):
    """(extrap, d1extrap) closures from the local second-order expansion."""
    def extrap(s):
        s = np.asarray(s, dtype=float)
        return value + d1v * s + 0.5 * d2v * s ** 2

    def d1extrap(s):
        return d1v + d2v * np.asarray(s, dtype=float)

    return extrap, d1extrap


# ---------------------------------------------------------------- F1 spline
def _fit_spline(ywin: np.ndarray, rho: float, pos: float) -> FitResult:
    W = len(ywin)
    # rho = 1.0 -> knot at every bar -> true interpolation (SPEC §3)
    step = max(1, int(round(1.0 / rho)))
    k_idx = np.arange(0, W, step)
    if k_idx[-1] != W - 1:
        k_idx = np.append(k_idx, W - 1)     # window edge is always a knot
    idx = k_idx.astype(float)
    yk = ywin[k_idx]
    cs = CubicSpline(idx, yk, bc_type="natural", extrapolate=True)
    grid = np.arange(W, dtype=float)
    d1 = cs.derivative(1)
    d2 = cs.derivative(2)
    d3 = cs.derivative(3)
    # "natural" pins f'' = 0 exactly at the outer knots, so reading curvature at
    # the edge would make O3 a dead constant for every F1 fit. Take it from the
    # last interior segment (one bar inside the edge) whenever the reading point
    # sits on/past the edge; an interior pos is already genuine.
    if pos < W - 1:
        d2_edge = float(d2(pos))
    else:
        d2_edge = float(d2(max(min(pos, W - 1.0) - 1.0, 0.0)))
    return FitResult(
        "F1", 1.0 / step, W, pos=pos,
        value=float(cs(pos)), d1=float(d1(pos)),
        d2=d2_edge, d3=float(d3(min(pos, W - 1.0))),
        curve=cs(grid), d1curve=d1(grid), d2curve=d2(grid),
        coeffs=cs.c.ravel(),  # per-interval cubic coefficients -> flat vector
        extrap=lambda s: cs(pos + np.asarray(s, dtype=float)),
        d1extrap=lambda s: d1(pos + np.asarray(s, dtype=float)),
    )


# -------------------------------------------------------------- F2 Fourier
def _fit_fourier(ywin: np.ndarray, k: int, pos: float) -> FitResult:
    W = len(ywin)
    k = int(min(k, W // 2))
    Y = np.fft.rfft(ywin)
    Yk = np.zeros_like(Y)
    Yk[: k + 1] = Y[: k + 1]
    m = np.arange(len(Yk))
    w = 2.0 * np.pi * m / W

    def _eval(x, order):
        x = np.atleast_1d(np.asarray(x, dtype=float))
        # y(x) = sum_m (2/W) Re[Yk[m] e^{i w_m x}] + Yk[0]/W
        phase = np.exp(1j * np.outer(x, w))
        mult = (2.0 / W) * Yk.copy()
        mult[0] = Yk[0] / W
        if order == 1:
            mult = mult * (1j * w)
        elif order == 2:
            mult = mult * (-(w ** 2))
        elif order >= 3:
            mult = mult * (-1j * w ** 3)
        return (phase @ mult).real

    grid = np.arange(W, dtype=float)
    curve = _eval(grid, 0)
    d1curve = _eval(grid, 1)
    d2curve = _eval(grid, 2)
    coeffs = np.empty(16)
    head = np.concatenate([Yk[:8].real, Yk[:8].imag])
    coeffs[: len(head)] = head / W
    return FitResult(
        "F2", k, W, pos=pos,
        value=float(_eval(pos, 0)[0]), d1=float(_eval(pos, 1)[0]),
        d2=float(_eval(pos, 2)[0]), d3=float(_eval(pos, 3)[0]),
        curve=curve, d1curve=d1curve, d2curve=d2curve, coeffs=coeffs,
        extrap=lambda s: _eval(pos + np.asarray(s, dtype=float), 0),
        d1extrap=lambda s: _eval(pos + np.asarray(s, dtype=float), 1),
    )


# ------------------------------------------------------------- F3 wavelets
def _fit_wavelet(ywin: np.ndarray, m: int, level: int, pos: float) -> FitResult:
    W = len(ywin)
    coeffs = pywt.wavedec(ywin, "db4", mode="periodization", level=level)
    flat = pywt.ravel_coeffs(coeffs)[0]   # pywt>=1.6 returns (flat, slices, n)
    m_eff = int(min(m, len(flat)))
    keep = np.argsort(-np.abs(flat))[:m_eff]
    kept = np.zeros_like(flat)
    kept[keep] = flat[keep]
    rec = pywt.waverec(_unravel_like(coeffs, kept),
                       "db4", mode="periodization")[:W]
    if len(rec) < W:
        rec = np.pad(rec, (0, W - len(rec)), mode="edge")
    d1c = np.diff(rec, prepend=rec[0])
    d2c = np.diff(d1c, prepend=d1c[0])
    d3c = np.diff(d2c, prepend=d2c[0])
    v, d1v, d2v = _taylor_read(rec, d1c, d2c, pos)
    i_pos = int(np.clip(pos, 0, W - 1))
    top = np.zeros(256)
    n_copy = min(256, m_eff)
    top[:n_copy] = flat[keep[:n_copy]]
    extrap, d1extrap = _taylor_extrap(v, d1v, d2v)
    return FitResult(
        "F3", m_eff, W, pos=pos,
        value=v, d1=d1v, d2=d2v, d3=float(d3c[i_pos]),
        curve=rec, d1curve=d1c, d2curve=d2c, coeffs=top,
        extrap=extrap, d1extrap=d1extrap,
    )


def _unravel_like(coeffs, flat_kept):
    """Split a flat coefficient vector back using the structure of `coeffs`."""
    out, i = [], 0
    for c in coeffs:
        n = c.size
        out.append(flat_kept[i:i + n].reshape(c.shape))
        i += n
    return out


# --------------------------------------------------- F4 causal Savitzky-Golay
def _fit_sg(ywin: np.ndarray, w: int, deg: int, pos: float) -> FitResult:
    W = len(ywin)
    w = int(min(w, W if W % 2 == 1 else W - 1))
    if w < deg + 2:
        w = deg + 2 if (deg + 2) % 2 == 1 else deg + 3
    grid = np.arange(W, dtype=float)
    curve = savgol_filter(ywin, w, deg, mode="interp")
    d1c = savgol_filter(ywin, w, deg, deriv=1, mode="interp")
    d2c = savgol_filter(ywin, w, deg, deriv=2, mode="interp")
    d3c = savgol_filter(ywin, w, deg, deriv=3, mode="interp") if w > 3 else np.zeros(W)
    v, d1v, d2v = _taylor_read(curve, d1c, d2c, pos)
    i_pos = int(np.clip(pos, 0, W - 1))
    coeffs = np.zeros(16)
    coeffs[:4] = [v, d1v, d2v / 2.0, float(d3c[i_pos]) / 6.0]
    extrap, d1extrap = _taylor_extrap(v, d1v, d2v)
    return FitResult(
        "F4", w, W, pos=pos,
        value=v, d1=d1v, d2=d2v, d3=float(d3c[i_pos]),
        curve=curve, d1curve=d1c, d2curve=d2c, coeffs=coeffs,
        extrap=extrap, d1extrap=d1extrap,
    )


# ------------------------------------------------------------------ dispatch
def fit_window(ywin: np.ndarray, family: str, knob, level: int | None = None,
               pos: float | None = None) -> FitResult:
    """Fit the trailing window `ywin` and read the fit at `pos` (window coords).

    `pos` defaults to the window edge (index W-1 = the decision time). Values of
    pos beyond len(ywin)-1 read the fit by extrapolation; see the module
    docstring. This is a diagnostics affordance for SPEC §2.3 only - predictive
    features always use the default edge position.
    """
    p = _read_pos(pos, len(ywin))
    if family == "F1":
        return _fit_spline(ywin, knob, p)
    if family == "F2":
        return _fit_fourier(ywin, knob, p)
    if family == "F3":
        lvl = int(level) if level else default_level(len(ywin))
        fr = _fit_wavelet(ywin, knob, lvl, p)
        fr.level = lvl
        return fr
    if family == "F4":
        return _fit_sg(ywin, knob, 3, p)      # polyorder fixed by protocol
    raise ValueError(f"unknown family {family}")
