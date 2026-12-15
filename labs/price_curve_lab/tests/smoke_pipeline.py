"""End-to-end smoke test of Exp A -> B -> C -> D on synthetic data (run:
python tests/smoke_pipeline.py).

Uses the real experiment modules with a stub BarData and shrunken protocol
numbers (structure preserved: FIRST_TRAIN is a multiple of TEST_BLOCK, the
holdout is excluded from every walk-forward). Results go to a temporary
directory, never to results/. Purpose: prove the four stages run and hand data
to each other; it says nothing about the gates on real data.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "experiments"))
import pcl_paths  # noqa: F401,E402
import pcl_config as cfg  # noqa: E402

SESSION, N_SESS = 390, 40
N = SESSION * N_SESS

cfg.WINDOWS = [240]
cfg.EXPB_WINDOWS = [240]
cfg.KNOBS = {"F1": [1.0, 0.05], "F2": [8], "F3": [32], "F4": [61]}
cfg.HORIZONS = [5, 15]
cfg.FIDELITY_SAMPLE_STRIDE = 200
cfg.SURR_DRAWS = 1
cfg.SURR_BLOCK = 48
cfg.FIRST_TRAIN = 7200
cfg.TEST_BLOCK = 3600
cfg.HOLDOUT = N - (cfg.FIRST_TRAIN + cfg.TEST_BLOCK)


def make_data(seed: int = 11):
    """Synthetic minute bars: a smooth dominant price shape plus heteroskedastic
    microstructure noise (intraday U-shape and volatility clustering, so the RV
    target has real structure). Smooth-dominant so that Gate A's fidelity and
    edge-stability rules can be satisfied; the gates themselves are not the point
    of a smoke test, the code paths are."""
    rng = np.random.default_rng(seed)
    sess = np.repeat(np.arange(N_SESS), SESSION)
    u_shape = np.exp(0.6 * np.sin(2 * np.pi * (np.arange(N) % SESSION) / SESSION))
    sig = np.empty(N)
    v = 1.0
    for i in range(N):
        v = 0.97 * v + 0.03 * (0.5 + rng.exponential(1.0))
        sig[i] = 1.5e-4 * np.sqrt(v) * u_shape[i]
    noise = rng.normal(0.0, 1.0, N) * sig
    # Correlated, not white. Edge stability asks how much a fit's operators move
    # when the window's last bar moves by one bar of real data; with white noise
    # that move is the same order as the curvature of a 240-bar fit, so no
    # smoother could ever be edge-stable and Gate A would reject everything.
    noise = np.convolve(noise, np.ones(25) / 25.0, mode="same")
    noise[sess == 0] = 0.0
    noise[np.flatnonzero(np.diff(sess, prepend=-1) != 0)] = 0.0
    t = np.arange(N)
    shape = (0.030 * np.sin(2 * np.pi * t / 1500.0)
             + 0.015 * np.sin(2 * np.pi * t / 400.0))
    x = shape + np.cumsum(noise)
    med = pd.Series(x).groupby(sess).transform(
        lambda s: s.rolling(390, min_periods=30).median())

    class Stub:
        def __init__(self):
            self.y = (x - med).to_numpy()
            self.sess, self.x = sess, x
            r = np.diff(x, prepend=x[0])
            r[sess == 0] = 0.0
            r[np.flatnonzero(np.diff(sess, prepend=-1) != 0)] = 0.0
            self.r = r
            self.trade_count = rng.integers(50, 400, N).astype(float)

        @property
        def n(self):
            return len(self.y)

        def rv(self, h: int) -> np.ndarray:
            """Same rule as BarData.rv: sum of r^2 over the next h bars in-session."""
            s = pd.Series(self.r ** 2).groupby(self.sess).cumsum().to_numpy()
            fwd = np.full(self.n, np.nan)
            idx = np.arange(self.n)
            valid = idx + h < self.n
            same = np.zeros(self.n, dtype=bool)
            same[valid] = self.sess[idx[valid] + h] == self.sess[idx[valid]]
            ii = idx[valid & same]
            fwd[ii] = s[ii + h] - s[ii]
            return fwd

    return Stub()


import doppler.data as ddata  # noqa: E402

ddata.BarData = lambda asset: make_data()      # stub before the modules bind it

import expA_fidelity as expA  # noqa: E402
import expB_operators as expB  # noqa: E402
import expC_surrogates as expC  # noqa: E402
import expD_economic as expD  # noqa: E402

RESULTS = Path(tempfile.mkdtemp(prefix="pcl_smoke_"))
for m in (expA, expB, expC, expD):
    m.RESULTS = RESULTS


def main() -> int:
    print(f"n={N}  n_eval={N - cfg.HOLDOUT}  FIRST_TRAIN={cfg.FIRST_TRAIN} "
          f"TEST_BLOCK={cfg.TEST_BLOCK}  HOLDOUT={cfg.HOLDOUT}  -> {RESULTS}\n")
    a = expA.run("SYN")
    print(f"Exp A: {len(a['combos'])} combos, gate-A pass {len(a['gate_a_pass'])}"
          f" ({a['seconds']}s)\n")
    assert a["combos"], "Exp A produced no combos"
    assert all({"family", "W", "knob", "edge_S", "edge_S_max", "edge_S_degenerate"}
               <= set(v) for v in a["combos"].values())
    # The pre-registered thresholds are strict and the smoke data is not there to
    # satisfy them (O10 phase and O8b of a 240-bar fit move by more than 10% of
    # their own spread when the endpoint moves one bar). Force the best combo
    # through so Exp B/C/D are exercised, and say so instead of hiding it.
    if not a["gate_a_pass"]:
        best = min(a["combos"], key=lambda k: a["combos"][k]["edge_S_max"])
        combo = a["combos"][best]
        combo["gate_a"] = True
        combo["gate_a_forced"] = True
        a["gate_a_pass"] = [best]
        with open(RESULTS / "expA_fidelity_SYN.json", "w") as f:
            json.dump(a, f, indent=2)
        print(f"NOTE: no combo cleared Gate A on synthetic data; forcing "
              f"'{best}' (S_max={combo['edge_S_max']}) so Exp B/C/D run.\n")

    b = expB.run("SYN")
    winners = [f"{t['combo']}|{t['op']}|{t['target']}" for t in b["tests"] if t["pass"]]
    print(f"Exp B: {len(b['tests'])} tests, gate_b={b['gate_b_pass']}, "
          f"passing={winners}\n")
    assert b["tests"], "Exp B produced no tests"
    assert all({"family", "W", "knob", "op", "h", "target"} <= set(t)
               for t in b["tests"]), "Exp B rows must carry fit identity"

    c = expC.run("SYN")
    print(f"Exp C: cells={sorted(c.get('cells', {}))} "
          f"survives={c.get('gate_c_survives')}\n")

    forced = False
    if not any(v.get("survives") for v in c.get("cells", {}).values()):
        # No cell cleared the surrogates on synthetic data (expected: the control
        # spans the linear span, and this data has no nonlinear structure). Give
        # Exp D one plausible cell so its trading / holdout path is executed too.
        forced = True
        c = json.loads((RESULTS / "expC_surrogates_SYN.json").read_text())
        cand = [t for t in b["tests"] if t["nonlinear"] and np.isfinite(t["mse_gain"])]
        if not cand:
            raise AssertionError("Exp B produced no usable nonlinear cells")
        t = max(cand, key=lambda x: (x["target"] == "ret", x["mse_gain"]))
        # Exp D only trades a return-target cell, so the fixture is one: the
        # point here is the trading/holdout plumbing, not a claim about this cell.
        c["cells"] = {f"{t['combo']}|{t['op']}|ret": {
            "family": t["family"], "W": t["W"], "knob": t["knob"], "op": t["op"],
            "target": "ret",
            "real_gain": {str(h): float(t["mse_gain"]) for h in cfg.HORIZONS},
            "best_surrogate_gain": {str(h): -1.0 for h in cfg.HORIZONS},
            "wins": len(cfg.HORIZONS), "n_h": len(cfg.HORIZONS), "survives": True}}
        c["gate_c_survives"] = True
        (RESULTS / "expC_surrogates_SYN.json").write_text(json.dumps(c, indent=1))
        print(f"(no surrogate survivor; forced cell {t['combo']}|{t['op']}|ret "
              f"so Exp D's trading path is exercised)\n")

    d = expD.run("SYN")
    print("Exp D:", json.dumps({k: d[k] for k in
                                ("cell", "op", "h", "gate_c_pass", "gate_d_pass")
                                if k in d}, default=float))
    if "eval" in d:
        print("  eval   :", {k: round(float(v), 4) for k, v in d["eval"].items()})
        print("  holdout:", {k: round(float(v), 4) for k, v in d["holdout"].items()})
        assert np.isfinite(d["eval"]["sharpe"]), d["eval"]
        assert np.isfinite(d["holdout"]["daily_sharpe"]), d["holdout"]
    for name, res in (("A", a), ("B", b), ("C", c), ("D", d)):
        assert res is not None, f"Exp {name} returned nothing"
    print("\nSMOKE OK: Exp A -> B -> C -> D ran end to end"
          + (" (Exp D on a forced cell)" if forced else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
