"""Firewall test (protocol §5): features must be invariant to future bars.

1. Perturbing every bar after t must leave all feature rows at t' < t
   bit-identical (and oracle targets at t' < t that end before the
   perturbation untouched).
2. features.py must not import the targets module (static check).
3. Oracle targets MUST change when the future changes (the perturbation
   actually reaches the target path).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import BarData                       # noqa: E402
from src.features import feature_matrix            # noqa: E402
from src.targets import target_matrix              # noqa: E402


def synth(n=4000, session=390, seed=3):
    rng = np.random.default_rng(seed)
    r = rng.normal(0, 2e-3, n)
    sess = np.arange(n) // session
    starts = sess != np.r_[0, sess[:-1]]
    r[starts] = 0.0
    y = np.concatenate([[0.0], np.cumsum(r[1:])])
    import pandas as pd
    y = y - pd.Series(y).groupby(sess).transform("first").to_numpy()
    return BarData("SYN", np.arange(n).astype("datetime64[s]"), y, r, sess, n)


def main():
    bd = synth()
    W, t_pert = 60, 2000
    X0 = feature_matrix(bd, "F2", 8, W)[0]
    T0 = target_matrix(bd, 10, "F2", 8, W)

    bd2 = BarData(bd.asset, bd.ts, bd.y.copy(), bd.r.copy(), bd.sess, bd.n)
    bd2.y[t_pert:] = bd.y[t_pert:] * 3.0 + 0.05
    bd2.r[t_pert:] = bd.r[t_pert:] * 3.0
    X1 = feature_matrix(bd2, "F2", 8, W)[0]
    T1 = target_matrix(bd2, 10, "F2", 8, W)

    # 1. features at t < t_pert bit-identical
    assert np.array_equal(X0[:t_pert], X1[:t_pert], equal_nan=True), \
        "feature rows changed when only future bars changed"
    # targets ending at or before t_pert-1 unchanged
    upto = t_pert - 11
    assert np.array_equal(T0[:upto], T1[:upto], equal_nan=True), \
        "oracle targets changed outside their window"
    # 3. targets inside the perturbed zone DO change (test has teeth)
    mid = slice(t_pert + W, t_pert + W + 500)
    assert not np.allclose(T0[mid], T1[mid], equal_nan=True), \
        "oracle targets ignored the perturbed future"

    # 2. static import check
    src = (Path(__file__).resolve().parents[1] / "src" / "features.py").read_text()
    for line in src.splitlines():
        if line.strip().startswith(("import ", "from ")):
            assert "targets" not in line, f"features.py imports targets: {line}"

    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
