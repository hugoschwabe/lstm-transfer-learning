"""Visual + numerical verification that curve fitting works (pre-run check).

Produces two figures in results/:
  verify_fit_SOXL.png   - close price with fitted curve overlay, 4 families x 2 windows
  verify_edge_SOXL.png  - detrended y, fit, extrapolation vs actual future (future
                          is drawn ONLY as reference; the fit never sees it)
and prints a fidelity/operator sanity table.

Usage: python tests/verify_curves.py SOXL
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import pcl_paths  # noqa: F401  (bootstrap sys.path)
import pcl_config as C
from doppler.data import BarData
from curves.fitting import fit_window
from curves.operators import op_vector, ALL_OPS

FAMS = [("F1", 0.1), ("F2", 16), ("F3", 64), ("F4", 61)]
WINS = (60, 240)
N_SAMPLES = 3


def pick_times(bd, W: int, rng) -> np.ndarray:
    bad = np.cumsum(np.r_[0, ~np.isfinite(bd.y)])
    ok = np.arange(W - 1, bd.n - 1)
    ok = ok[(bd.sess[ok - W + 1] == bd.sess[ok]) & (bad[ok + 1] == bad[ok - W + 1])]
    return rng.choice(ok, size=N_SAMPLES, replace=False)


def fidelity(ywin, curve):
    resid = ywin - curve
    ret = 1.0 - resid.std() / max(ywin.std(), 1e-16)
    return ret, float(np.max(np.abs(resid)))


def main(asset: str) -> None:
    bd = BarData(asset)
    rng = np.random.default_rng(C.SEED)
    med = bd.x - bd.y                      # log-price offset (detrend level)

    # ---- Fig 1: close price + fitted curve
    fig, axes = plt.subplots(len(WINS), len(FAMS),
                             figsize=(4 * len(FAMS), 3 * len(WINS)), squeeze=False)
    stats_rows = []
    for wi, W in enumerate(WINS):
        ts = pick_times(bd, W, rng)
        for fi, (fam, knob) in enumerate(FAMS):
            ax = axes[wi][fi]
            t0 = ts[0]                     # plot first sample window
            ywin = bd.y[t0 - W + 1: t0 + 1]
            fr = fit_window(ywin, fam, knob, level=C.WAV_LEVEL(W))
            ret, dev = fidelity(ywin, fr.curve)
            tt = np.arange(W)
            price = np.exp(bd.x[t0 - W + 1: t0 + 1])
            fit_price = np.exp(fr.curve + med[t0 - W + 1: t0 + 1])
            ax.plot(tt, price, lw=0.7, color="0.35", label="close")
            ax.plot(tt, fit_price, lw=1.4, color="crimson", label="fit")
            ax.set_title(f"{fam} knob={knob} W={W}\nret={ret:.3f} maxdev={dev:.2e}",
                         fontsize=9)
            if wi == fi == 0:
                ax.legend(fontsize=7, loc="best")
            # numerical check across all sampled windows
            for t in ts:
                yw = bd.y[t - W + 1: t + 1]
                f = fit_window(yw, fam, knob, level=C.WAV_LEVEL(W))
                r, d = fidelity(yw, f.curve)
                edge_err = abs(f.value - yw[-1])
                stats_rows.append((fam, knob, W, r, d, edge_err))
    fig.suptitle(f"{asset}: fitted curve vs actual closes (trailing windows only)")
    fig.tight_layout()
    out1 = Path("results") / f"verify_fit_{asset}.png"
    fig.savefig(out1, dpi=110)

    # ---- Fig 2: detrended y + extrapolation vs actual future (reference only)
    h = 30
    fig2, axes2 = plt.subplots(1, len(FAMS), figsize=(4.6 * len(FAMS), 3.4))
    W = 240
    t0 = pick_times(bd, W + h, rng)[0]
    for ax, (fam, knob) in zip(np.atleast_1d(axes2), FAMS):
        ywin = bd.y[t0 - W + 1: t0 + 1]
        fr = fit_window(ywin, fam, knob, level=C.WAV_LEVEL(W))
        fut = bd.y[t0 + 1: t0 + 1 + h]
        same = bd.sess[t0 + np.arange(1, h + 1)] == bd.sess[t0]
        tt = np.arange(-W + 1, 1)
        ax.plot(tt, ywin, lw=0.8, color="0.35", label="y (data)")
        ax.plot(tt, fr.curve, lw=1.4, color="crimson", label="fit")
        s = np.arange(1, h + 1)
        ax.plot(s, np.asarray(fr.extrap(s)), lw=1.4, ls=":", color="tab:blue",
                label="extrapolation (fit only)")
        ax.plot(s[same], fut[same], lw=1.2, ls="--", color="tab:green",
                label="ACTUAL future (never used)")
        ax.axvline(0, color="k", lw=0.8)
        ax.set_title(f"{fam} knob={knob} W={W}", fontsize=9)
        if ax is np.atleast_1d(axes2)[0]:
            ax.legend(fontsize=7, loc="best")
    fig2.suptitle(f"{asset}: edge behaviour — fit, extrapolation, actual future "
                  "(vertical line = decision time t)")
    fig2.tight_layout()
    out2 = Path("results") / f"verify_edge_{asset}.png"
    fig2.savefig(out2, dpi=110)

    # ---- numerical summary
    arr = {}
    for fam, knob, W_, r, d, e in stats_rows:
        arr.setdefault((fam, knob, W_), []).append((r, d, e))
    print(f"{'family':8s}{'knob':>6s}{'W':>6s}{'retention':>11s}{'maxdev':>11s}"
          f"{'edge_err':>11s}")
    for (fam, knob, W_), v in sorted(arr.items()):
        v = np.array(v)
        print(f"{fam:8s}{knob:>6}{W_:>6d}{v[:, 0].mean():>11.4f}"
              f"{v[:, 1].max():>11.2e}{v[:, 2].max():>11.2e}")

    # ---- operator sanity: every op returns finite values (O8b may be NaN)
    t = pick_times(bd, 240, rng)[0]
    ywin = bd.y[t - 239: t + 1]
    swin = np.maximum(bd.trade_count[t - 239: t + 1], 0.5)
    print("\nop_vector sanity (F1, W=240, h=30):")
    fr = fit_window(ywin, "F1", 0.1)
    ops = op_vector(fr, ywin, 30, swin)
    for k, val in ops.items():
        flag = "" if np.isfinite(val) else "  <- NaN (allowed for O8b)"
        print(f"  {k:12s} {val:>14.6g}{flag}")
    print(f"\nwrote {out1}\nwrote {out2}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "SOXL")
