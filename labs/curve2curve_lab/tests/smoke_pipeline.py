"""End-to-end synthetic smoke: expA -> expB -> expC -> expD on two synthetic
assets with shrunken geometry. Verifies the chain runs and every JSON lands.
Never touches real data (the loader is patched before any experiment import).
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as cfg                          # noqa: E402

# --- shrink geometry BEFORE importing experiments (they read cfg at runtime)
cfg.FIRST_TRAIN, cfg.TEST_BLOCK, cfg.HOLDOUT = 3_000, 2_000, 2_000
cfg.DIAG_STRIDE = 50
cfg.SURR_DRAWS = 1
cfg.SURR_MIN_WINS = 1
cfg.HORIZONS = [10, 30, 60]
cfg.GRID = {"F1": [1.0, 2.0], "F2": [4, 8], "F3": [32], "F4": [121]}
# smoke goal is a LIVE pass through every stage, not the real Gate A bar:
# relax so at least one (family, W) cell enters B with its stable subset
cfg.STABLE_FRAC_MIN = 0.05

import src.data as data                                # noqa: E402


def synth(asset: str) -> data.BarData:
    """Damped-oscillation AR(2): predictable curve structure, 390-bar sessions."""
    # identical synthetic assets: smoke covers the code path through the
    # both-asset rules, not cross-asset generalization
    rng = np.random.default_rng(1234)
    n = 30_000
    r = np.zeros(n)
    for i in range(2, n):
        r[i] = 1.90 * r[i - 1] - 0.95 * r[i - 2] + rng.normal(0, 4e-5)
    sess = np.arange(n) // 390
    starts = sess != np.r_[0, sess[:-1]]
    r = r.copy()
    r[starts] = 0.0
    y = np.concatenate([[0.0], np.cumsum(r[1:])])
    y = y - pd.Series(y).groupby(sess).transform("first").to_numpy()
    return data.BarData(asset, np.arange(n).astype("datetime64[s]"), y, r, sess, n)


def main():
    data.load = synth                       # patch at the source ...
    from experiments import expA_fidelity as A, expB_recoverability as B
    from experiments import expC_surrogates as C, expD_economic as D
    for mod in (A, B, C, D):
        mod.load = synth                    # ... and where already imported

    tmp = Path(tempfile.mkdtemp(prefix="c2c_smoke_"))
    for mod in (A, B, C, D):
        mod.RESULTS = tmp
    print("smoke results dir:", tmp)

    A.run("SYN_A")
    A.run("SYN_B")
    assert (tmp / "expA_SYN_A.json").exists() and (tmp / "expA_SYN_B.json").exists()

    B.run(["SYN_A", "SYN_B"])
    summary = __import__("json").loads((tmp / "expB_summary.json").read_text())
    print("Gate B headline survivors:", summary["headline_survivors"])

    C.run(["SYN_A", "SYN_B"])
    c = __import__("json").loads((tmp / "expC_surrogates.json").read_text())
    print("Exp C final survivors:", c["final_survivors"])

    D.run(("SYN_A", "SYN_B"))
    assert (tmp / "expD_summary.json").exists() or not c["final_survivors"]
    print("SMOKE PASSED (chain complete)")


if __name__ == "__main__":
    main()
