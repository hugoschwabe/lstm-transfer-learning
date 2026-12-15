"""Metric unit tests: DM detects a loss shift, PSR sanity, BH-FDR control,
row_errors on a known case."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics import row_errors, gain, dm_test, bh_fdr, psr   # noqa: E402


def main():
    rng = np.random.default_rng(7)

    # row_errors: known case
    truth = np.zeros((3, 4))
    pred = np.array([[1.0, 0, 0, 0], [1.0, 1.0, 0, 0], [0, 0, 2.0, 0]])
    l2, li = row_errors(pred, truth)
    assert np.allclose(l2, [1, 2, 4]) and np.allclose(li, [1, 1, 2])

    # gain: model half the error of base
    g = gain(np.full(200, 0.5), np.full(200, 1.0))
    assert abs(g - 0.5) < 1e-12

    # DM: A better than B by a constant shift on correlated errors
    base = rng.normal(1.0, 1.0, 5000)
    base = np.convolve(base, np.ones(3) / 3, "same")          # mild HAC
    better = base - 0.05
    stat, p = dm_test(better, base, h=5)
    assert stat < 0 and p < 0.01, f"DM missed a real shift: stat={stat}, p={p}"

    # DM: identical errors must not reject
    _, p0 = dm_test(base, base, h=5)
    assert p0 > 0.2, f"DM rejected a null difference: p={p0}"

    # BH-FDR: classic example
    rej = bh_fdr([0.001, 0.002, 0.6], 0.05)
    assert list(rej) == [True, True, False]
    # NaN p-values never rejected
    rej = bh_fdr([np.nan, 0.001, 0.9], 0.05)
    assert list(rej) == [False, True, False]

    # PSR: at the benchmark it is 0.5; increasing in Sharpe and n
    assert abs(psr(0.3, 500, 0.0, 3.0, sr0=0.3) - 0.5) < 1e-9
    assert psr(0.5, 500, 0.0, 3.0, sr0=0.0) > psr(0.3, 500, 0.0, 3.0, sr0=0.0)
    assert psr(0.3, 1000, 0.0, 3.0, sr0=0.0) > psr(0.3, 250, 0.0, 3.0, sr0=0.0)

    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
