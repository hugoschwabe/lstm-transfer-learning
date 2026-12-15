"""Synthetic-truth test: the pipeline must find signal when signal exists
and find none when it does not.

A. Oracle recovery: on a smooth noiseless curve the oracle target equals the
   true future values (target builder is correct).
B. Learnable: AR(2) with complex roots (damped oscillation) -> the M1 ridge
   map beats the best M0 baseline and its predicted moves track actual moves.
C. No fake alpha: plain random walk -> M1 may still recover the smooth oracle
   curve, but its predicted endpoint moves must be uncorrelated with actual
   future moves.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as cfg                      # noqa: E402
from src.data import BarData                       # noqa: E402
from src.features import feature_matrix, coefs_only   # noqa: E402
from src.targets import target_matrix, oracle_samples   # noqa: E402
from src.curves import Fitter, sample_positions    # noqa: E402
from src.models import m0_predictions, m1_walk     # noqa: E402
from src.metrics import row_errors, gain           # noqa: E402


def make_bd(r, session=390, asset="SYN"):
    n = len(r)
    sess = np.arange(n) // session
    starts = sess != np.r_[0, sess[:-1]]
    r = r.copy()
    r[starts] = 0.0
    y = np.concatenate([[0.0], np.cumsum(r[1:])])
    y = y - pd.Series(y).groupby(sess).transform("first").to_numpy()
    return BarData(asset, np.arange(n).astype("datetime64[s]"), y, r, sess, n)


def test_oracle_recovery():
    # periods 24 and 72 divide the oracle window W+x = 62+10 = 72 exactly,
    # so the periodic F2 basis represents the signal without edge leakage
    t = np.arange(6000, dtype=float)
    y = (np.sin(2 * np.pi * t / 24.0) + 0.5 * np.sin(2 * np.pi * t / 72.0)) * 1e-3
    r = np.diff(y, prepend=y[0])
    bd = make_bd(r, session=6000)
    W, x = 62, 10
    s = sample_positions(x, cfg.N_SAMPLES)
    worst = 0.0
    for tt in range(200, 5000, 37):
        os_ = oracle_samples(bd, tt, x, "F2", 16, W)
        true = np.interp(tt + s, t, y)
        worst = max(worst, float(np.max(np.abs(os_ - true))))
    assert worst < 2e-4, f"oracle samples off latent curve: {worst}"
    print("A oracle recovery OK")


def run_m1(r, x=10, seedn=""):
    W = 60
    bd = make_bd(r)
    X, valid = feature_matrix(bd, "F2", 8, W, stride=1)
    C, _ = coefs_only(bd, "F2", 8, W, stride=1)
    T = target_matrix(bd, x, "F2", 8, W)
    n_eval = bd.n
    P = m1_walk(X, T, n_eval, x)
    f = Fitter("F2", 8, W)
    per = {k: np.full((bd.n, cfg.N_SAMPLES), np.nan) for k in ("M0a", "M0b", "M0c")}
    for t in np.where(valid)[0]:
        preds = m0_predictions(f, C[t], bd.y[t], x)
        for k in per:
            per[k][t] = preds[k]
    ok = valid & np.isfinite(T).all(axis=1)
    ev = np.zeros(bd.n, dtype=bool)
    ev[cfg.FIRST_TRAIN:n_eval] = True
    ev &= ok
    l2m, _ = row_errors(P, T)
    # control = best M0 variant on this series (protocol: effect floor is
    # measured against best{trend, self-extrap}, not a straw persistence)
    best, name = None, None
    for k, arr in per.items():
        l2b, _ = row_errors(arr, T)
        m = np.mean(l2b[ev])
        if best is None or m < best:
            best, name, l2c = m, k, l2b
    # directional relevance: does the predicted endpoint move predict the
    # ACTUAL future move? (oracle gain alone is not enough: even on noise the
    # oracle curve is smooth and predictable — Gate D economics is what
    # separates recovery from tradable information)
    ts = np.where(ev)[0]
    dm = bd.y[ts + x] - bd.y[ts]
    dp = P[ts, -1] - bd.y[ts]
    m2 = np.isfinite(dm) & np.isfinite(dp)
    corr = float(np.corrcoef(dp[m2], dm[m2])[0, 1])
    return gain(l2m[ev], l2c[ev]), name, corr


def main():
    # shrink validation geometry so the test runs in seconds, not hours
    cfg.FIRST_TRAIN = 20_000
    cfg.TEST_BLOCK = 20_000

    test_oracle_recovery()

    # B: damped-oscillation AR(2), |root|=0.975, period ~28 bars (< W=60)
    rng = np.random.default_rng(11)
    n = 60_000
    r = np.zeros(n)
    for i in range(2, n):
        r[i] = 1.90 * r[i - 1] - 0.95 * r[i - 2] + rng.normal(0, 1e-4)
    g, ctrl, corr = run_m1(r)
    assert g > 0.2, f"learnable series: M1 gain only {g:.3f} vs {ctrl}"
    assert corr > 0.15, f"learnable series: predicted moves uncorrelated with actual ({corr:.3f})"
    print(f"B learnable AR(2): gain {g:.3f} vs best-M0 '{ctrl}', move corr {corr:.3f} OK")

    # C: random walk — M1 may still 'recover' the smooth oracle (that is not
    # alpha), but its predicted moves must carry no directional information
    g, ctrl, corr = run_m1(rng.normal(0, 1e-3, 60_000))
    assert abs(corr) < 0.05, f"random walk: move corr {corr:.3f} (should be ~0)"
    print(f"C random walk: gain {g:.3f} vs best-M0 '{ctrl}' but move corr {corr:.3f} OK")
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
