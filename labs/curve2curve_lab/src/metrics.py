"""Metrics (protocol §7-8): curve errors, gains, DM test, BH-FDR, PSR."""
from __future__ import annotations

import warnings

import numpy as np
from scipy.stats import norm


def row_errors(pred: np.ndarray, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row squared error (summed over the 16 samples) and max deviation."""
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN rows
        d = np.asarray(pred, float) - np.asarray(truth, float)
        return np.nansum(d**2, axis=1), np.nanmax(np.abs(d), axis=1)


def gain(err_model: np.ndarray, err_base: np.ndarray) -> float:
    m = np.isfinite(err_model) & np.isfinite(err_base)
    if m.sum() < 100 or np.mean(err_base[m]) <= 0:
        return np.nan
    return float(1.0 - np.mean(err_model[m]) / np.mean(err_base[m]))


def dm_test(err_a: np.ndarray, err_b: np.ndarray, h: int) -> tuple[float, float]:
    """Diebold-Mariano, Newey-West(h+1) HAC. Returns (stat, p_one_sided);
    negative stat with small p means model A (first) has lower loss."""
    m = np.isfinite(err_a) & np.isfinite(err_b)
    d = err_a[m] - err_b[m]
    T = len(d)
    if T < 100:
        return np.nan, np.nan
    mu = d.mean()
    d0 = d - mu
    lag = h + 1
    s = d0 @ d0 / T
    for k in range(1, lag + 1):
        s += 2.0 * (1.0 - k / (lag + 1)) * (d0[k:] @ d0[:-k]) / T
    var = max(s / T, 1e-300)
    stat = mu / np.sqrt(var)
    return float(stat), float(norm.cdf(stat))


def bh_fdr(pvals: np.ndarray, alpha: float) -> np.ndarray:
    """Benjamini-Hochberg rejection mask (NaN treated as non-rejection)."""
    p = np.asarray(pvals, float)
    ok = np.isfinite(p)
    out = np.zeros(len(p), dtype=bool)
    if not ok.any():
        return out
    order = np.argsort(p[ok])
    pv = p[ok][order]
    m = len(pv)
    thresh = alpha * np.arange(1, m + 1) / m
    rej = pv <= thresh
    k = np.where(rej)[0]
    if len(k):
        out_idx = order[: k[-1] + 1]
        flags = np.zeros(m, dtype=bool)
        flags[out_idx] = True
        out[ok] = flags
    return out


def psr(sharpe: float, n_obs: int, skew: float, kurt: float,
        sr0: float = 0.0) -> float:
    """Probabilistic Sharpe ratio (Bailey & Lopez de Prado), per-obs units."""
    if not np.isfinite(sharpe) or n_obs < 10:
        return np.nan
    denom = np.sqrt(max(1e-12, 1 - skew * sharpe + (kurt - 1) / 4 * sharpe**2))
    return float(norm.cdf((sharpe - sr0) * np.sqrt(n_obs - 1) / denom))


def ewma_var(r: np.ndarray, span: int) -> np.ndarray:
    """Causal EWMA of squared returns (bar variance), warmup NaN-free."""
    import pandas as pd
    return pd.Series(np.asarray(r, float) ** 2).ewm(span=span, adjust=False).mean().to_numpy()
