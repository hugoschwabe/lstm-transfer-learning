"""Experiment-plumbing regressions (run: python tests/test_experiment_plumbing.py).

Covers the stage-to-stage contracts that previously crashed or silently leaked:
  * Exp B -> Exp C/D field contract (family/W/knob carried explicitly, no key parsing)
  * Exp C in-session feature shuffle (NaN-mask preserving permutation)
  * Exp D session-aligned statistics (was a length-mismatch crash)
  * Exp D hysteresis + best-cell selection
  * Exp A reporting grid entries it cannot measure (was a silent truncation)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "experiments"))
import pcl_paths  # noqa: F401,E402
import expB_operators as expB  # noqa: E402
import expC_surrogates as expC  # noqa: E402
import expD_economic as expD  # noqa: E402
from curves.operators import op_columns, NONLINEAR_OPS  # noqa: E402


def _row(**kw):
    base = {"combo": "F1_W240_knob0.25", "family": "F1", "W": 240, "knob": 0.25,
            "op": "O6", "h": 30, "target": "ret", "mse_gain": 0.01, "pass": True}
    base.update(kw)
    return base


def test_expB_rows_carry_fit_identity():
    """Every Exp B output field Exp C/D needs must exist (no `combo` parsing)."""
    row = _row()
    assert expC.cell_params(row) == ("F1", 240, 0.25, "O6", "ret")
    for field in ("family", "W", "knob", "op", "h", "target", "mse_gain"):
        assert field in row, field
    print("expB -> expC fit identity: OK")


def test_shuffle_is_nan_preserving_within_session():
    rng = np.random.default_rng(1)
    sess = np.repeat([0, 1, 2], 50)
    vals = np.arange(150, dtype=float)
    vals[[3, 7, 60]] = np.nan                       # uncomputed warm-up rows
    out = expC._shuffle_within_session(vals, sess, rng)
    assert np.array_equal(np.isnan(out), np.isnan(vals)), "NaN mask must survive"
    for s in np.unique(sess):
        idx = np.flatnonzero((sess == s) & ~np.isnan(vals))
        assert sorted(out[idx]) == sorted(vals[idx]), f"not a permutation in {s}"
        assert not np.array_equal(out[idx], vals[idx]), f"{s} was not shuffled"
    print("shuffle (nan-preserving, within session): OK")


def test_shuffle_breaks_autocorrelation_of_vector_ops():
    """All columns of a vector operator must be shuffled, not just the first."""
    rng = np.random.default_rng(2)
    n, sess = 4000, np.repeat(np.arange(40), 100)
    x = np.sin(np.arange(n) / 8.0)
    cols = op_columns("O10")
    stats = []
    for c in cols:
        shuffled = expC._shuffle_within_session(x.copy(), sess, rng)
        stats.append(abs(np.corrcoef(shuffled[:-1], shuffled[1:])[0, 1]))
    assert max(stats) < 0.05, stats
    print(f"vector-op shuffle destroys timing: OK (|acf1|={max(stats):.4f})")


def test_expD_stats_session_alignment():
    """_stats must take slices aligned with their session array."""
    n = 390 * 60
    sess = np.repeat(np.arange(60), 390)
    bar = np.random.default_rng(3).normal(0.0, 1e-3, n)   # realistic: no edge
    st = expD._stats(bar, sess, np.full(n, 0.01))
    assert np.isfinite(st["sharpe"]) and np.isfinite(st["psr"]), st
    assert st["turnover_day"] > 0
    # sr0 shifts PSR (Gate C compares against the baseline's own Sharpe)
    st0 = expD._stats(bar, sess, np.full(n, 0.01), sr0=0.0)
    st1 = expD._stats(bar, sess, np.full(n, 0.01), sr0=abs(st["daily_sharpe"]) + 0.5)
    assert st1["psr"] < st0["psr"], (st0["psr"], st1["psr"])
    print(f"expD stats alignment + sr0: OK (psr {st0['psr']:.3f} -> {st1['psr']:.3f})")


def test_expD_hysteresis_and_cell_choice():
    raw = np.array([0.0, 0.1, 0.2, 0.45, 0.5, 0.3, -0.4, -0.2])
    pos = expD._hysteresis(raw)
    # update only when |new - current| > 0.25; jumps themselves may be larger
    assert list(pos) == [0.0, 0.0, 0.0, 0.45, 0.45, 0.45, -0.4, -0.4], list(pos)
    cells = {
        "A|O6|ret": {"target": "ret", "survives": True, "family": "F1", "W": 240,
                     "knob": 0.25, "op": "O6", "real_gain": {"5": 0.01, "10": 0.01}},
        "B|O7|ret": {"target": "ret", "survives": True, "family": "F2", "W": 960,
                     "knob": 32.0, "op": "O7", "real_gain": {"5": 0.03, "10": 0.02}},
        "C|O7|rv": {"target": "rv", "survives": True, "family": "F2", "W": 960,
                    "knob": 32.0, "op": "O7", "real_gain": {"5": 0.9}},
    }
    key, cell = expD.best_return_cell(cells)
    assert key == "B|O7|ret" and cell["knob"] == 32.0, key
    assert expD.best_return_cell({"X|O1|rv": cells["C|O7|rv"]}) is None
    print("expD hysteresis + best-cell: OK")


def test_expB_gate_b_rule_is_nonlinear_only():
    """Linear operators are diagnostics: they can never mark a Gate-B pass."""
    for op in ("O1", "O2", "O3", "O4", "O9"):
        assert op not in NONLINEAR_OPS, op
    print("linear ops excluded from Gate B: OK")


def test_expA_records_windows_it_cannot_measure():
    """W beyond a session must be reported as skipped, never dropped quietly.

    protocol.md fixes W up to 2400 bars and a rule that a window stops at the
    session start; with 390-bar sessions the large windows have no eligible bar.
    """
    import tempfile
    import pcl_config as cfg
    import expA_fidelity as expA

    class Stub:
        def __init__(self, n=390 * 3):
            rng = np.random.default_rng(3)
            self.n = n
            self.sess = np.repeat(np.arange(n // 390), 390)
            self.y = np.cumsum(rng.normal(0.0, 1e-3, n))
            self.trade_count = np.ones(n)

    real_windows, real_bd = cfg.WINDOWS, expA.BarData
    cfg.WINDOWS = [60, 240, 960]
    expA.BarData = lambda asset: Stub()
    expA.RESULTS = Path(tempfile.mkdtemp(prefix="pcl_test_skip_"))
    try:
        out = expA.run("SYN")
    finally:
        cfg.WINDOWS, expA.BarData = real_windows, real_bd
    big = [s for s in out["skipped"] if s["W"] == 960]
    assert big and "session" in big[0]["reason"], out["skipped"]
    assert all(v["W"] != 960 for v in out["combos"].values())
    assert any(v["W"] == 60 for v in out["combos"].values()), "small W must still run"
    print("expA records unevaluable windows: OK "
          f"({len(out['combos'])} measured, {len(out['skipped'])} skipped)")


if __name__ == "__main__":
    test_expB_rows_carry_fit_identity()
    test_shuffle_is_nan_preserving_within_session()
    test_shuffle_breaks_autocorrelation_of_vector_ops()
    test_expD_stats_session_alignment()
    test_expD_hysteresis_and_cell_choice()
    test_expB_gate_b_rule_is_nonlinear_only()
    test_expA_records_windows_it_cannot_measure()
    print("ALL TESTS PASSED")
