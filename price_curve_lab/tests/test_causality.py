"""Causality + synthetic ground-truth tests (run: python tests/test_causality.py).

1. Future-shuffle invariance: perturbing bars after t must leave every
   feature at t bit-identical.
2. Synthetic known truth: on a clean sinusoid, O8b predicts the turning
   point within tolerance and O2 has the right sign.
3. Fidelity-layer regressions: rho=1 interpolates, edge curvature is alive,
   every family has a defined O8b, and `pos` reads at a fixed decision time.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pcl_paths  # noqa: F401,E402
from curves.fitting import fit_window  # noqa: E402
from curves.operators import (op_vector, feature_series, op_columns,  # noqa: E402
                              gate_b_columns, NONLINEAR_OPS)

FAMS = [("F1", 0.25), ("F2", 8), ("F3", 32), ("F4", 61)]


def _series(n=3000, seed=7):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    y = np.cumsum(rng.normal(0, 1e-3, n)) + 0.01 * np.sin(2 * np.pi * t / 200)
    y = np.log(np.exp(y))          # keep as log-price scale
    sess = np.zeros(n, dtype=int)
    return y, sess


def _sinusoid(n=600, period=240):
    t = np.arange(n)
    return np.sin(2 * np.pi * t / period)


def test_future_invariance():
    y, sess = _series()
    W, t = 60, 2500
    sw_full = np.full(len(y), 100.0)
    for family, knob in FAMS:
        base = op_vector(fit_window(y[t - W + 1: t + 1], family, knob),
                         y[t - W + 1: t + 1], horizon=30,
                         swin=sw_full[t - W + 1: t + 1])
        y2 = y.copy()
        rng = np.random.default_rng(99)
        y2[t + 1:] = y2[t + 1:] + rng.normal(0, 1.0, len(y) - t - 1)  # huge future change
        alt = op_vector(fit_window(y2[t - W + 1: t + 1], family, knob),
                        y2[t - W + 1: t + 1], horizon=30,
                        swin=sw_full[t - W + 1: t + 1])
        for k, v in base.items():
            v2 = alt[k]
            if np.isnan(v):
                assert np.isnan(v2), (family, k)
            else:
                assert v == v2, (family, k, v, v2)
    print("future-invariance: OK")


def test_series_stride_causality():
    """feature_series with stride must equal direct computation at t."""
    y, sess = _series()
    W = 60
    sw = np.full(len(y), 100.0)
    mat, cols = feature_series(y, sess, "F1", 0.25, W, horizon=30, stride=1,
                               swin_src=sw, ops=["O6"])
    direct = op_vector(fit_window(y[500 - W + 1: 501], "F1", 0.25),
                       y[500 - W + 1: 501], horizon=30, swin=sw[500 - W + 1: 501])
    assert mat[500, cols.index("O6")] == direct["O6"]
    print("stride==direct: OK")


def test_sinusoid_truth():
    y = _sinusoid()
    # just before the peak (phase 40 of the 240-bar cycle; peak at phase 60)
    tt = 40 + 240                          # same phase, window fully in-bounds
    fr = fit_window(y[tt - 59: tt + 1], "F4", 61)     # curvature-accurate family
    vec = op_vector(fr, y[tt - 59: tt + 1], horizon=10)
    assert np.isfinite(vec["O2"]) and vec["O2"] > 0, "velocity sign wrong"
    assert np.isfinite(vec["O8b"]), "SG must predict the upcoming turn"
    assert 5 <= vec["O8b"] <= 45, f"turning point estimate off: {vec['O8b']}"
    # A natural spline damps edge curvature, so it must still predict a turn but a
    # later one than the sharper family - the SPEC §2.3 edge-weakness, measured.
    v1 = op_vector(fit_window(y[tt - 59: tt + 1], "F1", 0.25),
                   y[tt - 59: tt + 1], horizon=10)
    assert np.isfinite(v1["O8b"]), "F1 O8b must be defined"
    assert v1["O8b"] > vec["O8b"], (v1["O8b"], vec["O8b"])
    print(f"sinusoid truth: OK (O2={vec['O2']:.4f}, O8b F4={vec['O8b']:.1f} "
          f"F1={v1['O8b']:.1f}, true turn = 20)")


def test_interpolation_at_rho_one():
    """SPEC §3: F1 is a true interpolator at knot density rho = 1."""
    y = _sinusoid()
    W = 60
    for tt in (150, 300, 450):
        yw = y[tt - W + 1: tt + 1]
        fr = fit_window(yw, "F1", 1.0)
        assert abs(fr.value - yw[-1]) < 1e-12, (tt, fr.value, yw[-1])
        resid = yw - fr.curve
        assert np.var(resid) / np.var(yw) < 1e-20, "rho=1 must reconstruct exactly"
    # and rho=1 must be distinguishable from rho=0.5 (step 2), not a duplicate knob
    a = fit_window(y[299 - 59: 300], "F1", 1.0).curve
    b = fit_window(y[299 - 59: 300], "F1", 0.5).curve
    assert not np.allclose(a, b), "rho=1.0 and rho=0.5 must not be the same fit"
    print("rho=1 interpolation: OK")


def test_edge_curvature_alive():
    """Natural BC pins f''(edge)=0; O3 must still carry real curvature for F1."""
    y = _sinusoid()
    W, tt = 60, 40 + 240            # rising, concave (true f'' < 0)
    true_d2 = -(2 * np.pi / 240) ** 2 * np.sin(2 * np.pi * tt / 240)
    fr = fit_window(y[tt - W + 1: tt + 1], "F1", 0.25)
    assert np.isfinite(fr.d2) and fr.d2 < 0, (fr.d2, true_d2)
    assert abs(fr.d2) > 0.05 * abs(true_d2), (fr.d2, true_d2)
    # the interpolating spline recovers the true curvature far better than the
    # sparse-knot one (both are damped by the natural boundary condition)
    dense = fit_window(y[tt - W + 1: tt + 1], "F1", 1.0).d2
    assert abs(dense - true_d2) < abs(fr.d2 - true_d2), (dense, fr.d2, true_d2)
    print(f"edge curvature (F1): OK (d2 rho.25={fr.d2:.3e}, rho1={dense:.3e}, "
          f"true={true_d2:.3e})")


def test_o8b_mechanism_per_family():
    """O8b must be computable for every family - never structurally NaN.

    Parabola turning 11 bars past the edge: the local quadratic model gives the
    exact answer, so any family that can track it must return ~11 bars. F2 is
    periodic, so it is tested on a window spanning exactly one cycle, read at an
    interior position (no wrap discontinuity at the reading point).
    """
    x = np.arange(60.0)
    para = -(x - 70.0) ** 2
    sw = np.full(60, 10.0)
    for fam, knob in [("F1", 1.0), ("F3", 32), ("F4", 61)]:
        fr = fit_window(para, fam, knob)
        v = op_vector(fr, para, horizon=5, swin=sw)
        assert np.isfinite(v["O8b"]), (fam, knob, fr.d1, fr.d2)
        assert abs(v["O8b"] - 11.0) <= 6.0, (fam, knob, v["O8b"])
    cycle = np.sin(2 * np.pi * np.arange(240) / 240.0)
    fr2 = fit_window(cycle, "F2", 8, pos=30.0)      # phase 45 deg: rising, concave
    v2 = op_vector(fr2, cycle[30], horizon=5, anchor=float(cycle[30]))
    assert np.isfinite(v2["O8b"]), (fr2.d1, fr2.d2)
    assert 10 <= v2["O8b"] <= 60, v2["O8b"]
    print(f"O8b mechanism (all families): OK (parabola 11 -> "
          f"F1/F3/F4 ok; F2 clean-period {v2['O8b']:.1f}, true 30)")


def test_anchor_semantics():
    """anchor overrides the window's last bar as the reference price."""
    y = _sinusoid()
    W, tt = 60, 300
    yw = y[tt - W + 1: tt + 1]
    fr = fit_window(yw, "F1", 0.25)
    v = op_vector(fr, yw, horizon=5, anchor=fr.value)
    assert abs(v["O1"]) < 1e-12, v["O1"]
    v2 = op_vector(fr, yw, horizon=5)
    assert abs(v2["O1"] - (fr.value - yw[-1])) < 1e-12
    print("anchor semantics: OK")


def test_pos_reads_fixed_decision_time():
    """SPEC §2.3: nudging the window endpoint must not move the reading point.

    On a smooth series the value read at pos=W-1 must stay near f(t) whether the
    window ends at t-1, t or t+1, and reading a window ending at t+1 at pos W-1
    must match reading a window ending at t extrapolated one step.
    """
    y = _sinusoid()
    W, tt = 60, 300
    base = fit_window(y[tt - W + 1: tt + 1], "F1", 0.25, pos=float(W - 1))
    right = fit_window(y[tt - W + 1: tt + 2], "F1", 0.25, pos=float(W - 1))
    left = fit_window(y[tt - W + 1: tt], "F1", 0.25, pos=float(W - 1))
    for name, fr in (("end+1", right), ("end-1", left)):
        assert abs(fr.value - base.value) < 5e-3, (name, fr.value, base.value)
    # `pos` is a window-coordinate bar index: an interpolating family read at
    # pos p must return exactly the bar at window offset p, for every p.
    for p in (0, 7, W // 2, W - 2, W - 1):
        interp = fit_window(y[tt - W + 1: tt + 1], "F1", 1.0, pos=float(p))
        assert abs(interp.value - y[tt - W + 1 + p]) < 1e-12, (p, interp.value)
        shifted = fit_window(y[tt - W + 2: tt + 2], "F1", 1.0, pos=float(p))
        assert abs(shifted.value - y[tt - W + 2 + p]) < 1e-12, (p, shifted.value)
    print(f"pos reads fixed t: OK (base={base.value:.5f}, "
          f"+1={right.value:.5f}, -1={left.value:.5f})")


def test_gate_b_column_coverage():
    """Edge stability must be measurable for every Gate-B operator."""
    cols = gate_b_columns()
    for op in NONLINEAR_OPS:
        for c in op_columns(op):
            assert c in cols, (op, c)
    assert "O10_sin" in cols and "O11_resid" in cols
    y, sess = _series()
    mat, names = feature_series(y, sess, "F1", 0.25, 60, horizon=30, stride=50,
                                swin_src=np.full(len(y), 100.0),
                                ops=NONLINEAR_OPS)
    assert names == cols, (names, cols)
    print(f"gate-B column coverage: OK ({len(cols)} columns)")


if __name__ == "__main__":
    test_future_invariance()
    test_series_stride_causality()
    test_sinusoid_truth()
    test_interpolation_at_rho_one()
    test_edge_curvature_alive()
    test_o8b_mechanism_per_family()
    test_anchor_semantics()
    test_pos_reads_fixed_decision_time()
    test_gate_b_column_coverage()
    print("ALL TESTS PASSED")
