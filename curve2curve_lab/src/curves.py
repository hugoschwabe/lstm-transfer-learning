"""Fidelity layer: function families F1-F4 (protocol §3).

Every family maps a window LINEARLY to a coefficient vector, which lets
feature passes run as matrix multiplies (F1/F2/F4) or a single pywt call
(F3). Unified interface:

    f = Fitter(family, knob, length)
    f.coefs(ywin)        -> coefficient vector (fixed length for given f)
    f.curve(coefs)       -> dense curve values on positions 0..length-1
    f.full_curve(c,ywin) -> like curve() but F4 fills its past from ywin
    f.extrap(coefs, s)   -> curve value at (length-1) + s, s > 0
    f.end_slope(coefs)   -> df/dx at the last position

Extrapolation convention per family (frozen): F1 spline extension, F2
periodic wrap (its known pathology is part of the test), F3 constant,
F4 local-polynomial extension.
"""
from __future__ import annotations

import numpy as np
import pywt
from scipy.interpolate import BSpline


class Fitter:
    def __init__(self, family: str, knob, length: int):
        self.family, self.knob, self.L = family, knob, int(length)
        self.level = None
        x = np.arange(self.L, dtype=float)
        if family == "F1":
            n_int = int(round(knob * (self.L - 2) / 30.0))   # knots per 30/rho bars
            interior = np.quantile(x[1:-1], np.linspace(0, 1, n_int)) if n_int else np.array([])
            self.t = np.r_[[0.0] * 4, interior, [self.L - 1.0] * 4]
            self._B = np.asarray(BSpline.design_matrix(x, self.t, 3).todense())
            self._pinv = np.linalg.pinv(self._B)
            self.ndim = self._B.shape[1]
        elif family == "F2":
            k = int(min(knob, self.L // 2))
            cols = [np.ones_like(x)]
            for j in range(1, k + 1):
                cols += [np.cos(2 * np.pi * j * x / self.L),
                         np.sin(2 * np.pi * j * x / self.L)]
            self._B = np.stack(cols, 1)
            self._pinv = np.linalg.pinv(self._B)
            self.ndim, self._k = self._B.shape[1], k
        elif family == "F3":
            # protocol level, capped so no coefficient is pure boundary effect
            # (db4 needs ~7*2^level + 1 bars)
            self.level = max(1, min(int(np.log2(self.L)) - 2,
                                    int(np.log2(max(self.L - 1, 2) / 7.0))))
            dec = pywt.wavedec(np.zeros(self.L), "db4", level=self.level,
                               mode="symmetric")
            self._slices, i = [], 0
            for arr in dec:
                self._slices.append(slice(i, i + len(arr)))
                i += len(arr)
            self.ndim, self._m = i, int(min(knob, i))
        elif family == "F4":
            w = int(knob) if int(knob) % 2 == 1 else int(knob) - 1
            w = max(5, min(w, self.L if self.L % 2 == 1 else self.L - 1))
            self._w = w
            v = np.vander(np.arange(w, dtype=float) - (w - 1), 4)   # centered
            self._pinv4 = np.linalg.pinv(v)                          # 4 x w
            self.ndim = 4
        else:
            raise ValueError(family)

    # --- coefficients ---------------------------------------------------------
    def coefs(self, ywin: np.ndarray) -> np.ndarray:
        ywin = np.asarray(ywin, float)
        if self.family in ("F1", "F2"):
            return self._pinv @ ywin
        if self.family == "F3":
            dec = pywt.wavedec(ywin, "db4", level=self.level, mode="symmetric")
            return np.concatenate(dec)
        return self._pinv4 @ ywin[-self._w:]

    # --- dense curve ----------------------------------------------------------
    def curve(self, coefs: np.ndarray) -> np.ndarray:
        if self.family in ("F1", "F2"):
            return self._B @ coefs
        if self.family == "F3":
            keep = np.zeros_like(coefs)
            idx = np.argsort(-np.abs(coefs))[: self._m]
            keep[idx] = coefs[idx]
            rec = pywt.waverec([keep[s] for s in self._slices], "db4")
            return np.asarray(rec, float)[: self.L]
        out = np.zeros(self.L)
        xs = np.arange(-(self._w - 1), 1, dtype=float)
        out[-self._w:] = np.polyval(coefs, xs)
        return out

    def full_curve(self, coefs: np.ndarray, ywin: np.ndarray) -> np.ndarray:
        """Like curve() but F4 fills its pre-band past from ywin."""
        if self.family != "F4":
            return self.curve(coefs)
        out = np.asarray(ywin, float).copy()
        xs = np.arange(-(self._w - 1), 1, dtype=float)
        out[-self._w:] = np.polyval(coefs, xs)
        return out

    # --- extrapolation beyond the last position -------------------------------
    def extrap(self, coefs: np.ndarray, s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, float)
        if self.family == "F1":
            return self._spl(coefs)(self.L - 1 + s)
        if self.family == "F2":
            return self._eval_f2(coefs, (self.L - 1 + s) % self.L)
        if self.family == "F4":
            return np.polyval(np.atleast_1d(coefs), s)
        return np.full_like(s, self.curve(coefs)[-1])       # F3 constant

    def _spl(self, coefs, der: int = 0):
        sp = BSpline(self.t, np.asarray(coefs, float), 3, extrapolate=True)
        return sp.derivative(der) if der else sp

    def _eval_f2(self, coefs, u):
        out = np.full(len(u), coefs[0])
        for j in range(1, self._k + 1):
            out += coefs[2 * j - 1] * np.cos(2 * np.pi * j * u / self.L)
            out += coefs[2 * j] * np.sin(2 * np.pi * j * u / self.L)
        return out

    def end_slope(self, coefs: np.ndarray) -> float:
        if self.family == "F1":
            return float(self._spl(coefs, der=1)(self.L - 1))
        if self.family == "F2":
            u = np.array([self.L - 0.5, self.L - 1.5])
            e = self._eval_f2(coefs, u % self.L)
            return float((e[0] - e[1]))                     # central, step 1
        if self.family == "F4":
            return float(np.polyval(np.polyder(np.atleast_1d(coefs)), 0.0))
        c = self.curve(coefs)
        return float(c[-1] - c[-2])


def sample_positions(x: int, n: int) -> np.ndarray:
    """Protocol §5: n equispaced points on (t, t+x], as bars-ahead s."""
    return x * np.arange(1, n + 1) / n
