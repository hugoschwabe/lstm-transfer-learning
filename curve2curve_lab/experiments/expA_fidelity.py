"""Exp A — fidelity + per-coefficient edge stability (protocol §4).

For every (family, knob, W): retention on sampled windows, and for each
coefficient j the edge-stability S_j = mean over sampled t and nudges k of
|c_j(end t) - c_j(end t+k)| / std_j (nudges k = ±1, ±2, window start fixed,
only same-session nudges). Knob per (family, W): among retention passers,
argmax (stable_frac, retention). Gate A: stable_frac >= 0.5.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as cfg          # noqa: E402
from src.data import BarData, load     # noqa: E402
from src.curves import Fitter          # noqa: E402
from src.features import feature_row   # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"


def _sample_ts(bd: BarData, W: int, stride: int) -> np.ndarray:
    ts = []
    for t in range(W - 1, bd.n - max(cfg.NUDGES) - 1, stride):
        lo = t - W + 1
        if bd.window_ok(lo, t + max(cfg.NUDGES) + 1):
            ts.append(t)
    return np.asarray(ts, int)


def combo_stats(bd: BarData, family: str, knob, W: int) -> dict:
    knob_e = cfg.clip_knob(family, knob, W)
    f = Fitter(family, knob_e, W)
    ts = _sample_ts(bd, W, cfg.DIAG_STRIDE)
    if len(ts) < 50:
        return {"family": family, "knob": knob, "knob_effective": knob_e, "W": W,
                "evaluable": False, "n_sampled": int(len(ts))}
    # feature row = coefficients + [int|f'|, int|f''|]; S is measured on all of it
    C = np.empty((len(ts), f.ndim + 2))
    rets = np.empty(len(ts))
    for i, t in enumerate(ts):
        yw = bd.y[t - W + 1:t + 1]
        c = f.coefs(yw)
        C[i] = feature_row(f, yw)
        resid = yw - f.full_curve(c, yw)
        rets[i] = 1.0 - resid.var() / max(yw.var(), 1e-30)
    retention = float(np.median(rets))
    # per-feature S from endpoint nudges: the window END moves ±1, ±2 while
    # its length stays W (the whole window shifts) — a fixed-length Fitter
    # cannot fit a stretched window, and a shifted window is the honest
    # "what if the trailing edge were one bar different" question
    deltas = []
    for k in cfg.NUDGES:
        for sign in (1, -1):
            ok = np.array([bd.window_ok(t + sign * k - W + 1, t + sign * k) for t in ts])
            if ok.sum() < 10:
                continue
            D = np.empty((int(ok.sum()), f.ndim + 2))
            for i, t in enumerate(ts[ok]):
                D[i] = feature_row(f, bd.y[t + sign * k - W + 1:t + sign * k + 1])
            deltas.append(np.abs(D - C[ok]))
    scale = C.std(axis=0)
    S = np.full(f.ndim + 2, np.nan)
    for j in range(f.ndim + 2):
        if scale[j] <= 1e-18:                      # constant feature: stable
            S[j] = 0.0
            continue
        if deltas:
            S[j] = float(np.mean([d[:, j].mean() / scale[j] for d in deltas]))
    stable = S[:f.ndim] <= cfg.S_MAX               # stable_frac: coefficients only
    return {"family": family, "knob": knob, "knob_effective": knob_e, "W": W,
            "evaluable": True, "n_sampled": int(len(ts)), "ndim": f.ndim,
            "retention": retention, "S": S.tolist(),
            "S_integrals": [float(S[f.ndim]), float(S[f.ndim + 1])],
            "stable_frac": float(stable.mean())}


def run(asset: str) -> dict:
    bd = load(asset)
    combos = {}
    for family, knobs in cfg.GRID.items():
        for W in cfg.WINDOWS:
            for knob in knobs:
                t0 = time.time()
                st = combo_stats(bd, family, knob, W)
                key = f"{family}_W{W}_knob{knob}"
                combos[key] = st
                if st["evaluable"]:
                    print(f"{key:22s} ret={st['retention']:.4f} "
                          f"stable={st['stable_frac']:.2f} [{time.time()-t0:.0f}s]",
                          flush=True)
    # knob choice per (family, W): max stable_frac, tie-break retention
    chosen = {}
    for family in cfg.GRID:
        for W in cfg.WINDOWS:
            cand = [c for c in combos.values()
                    if c["family"] == family and c["W"] == W and c["evaluable"]
                    and c["retention"] >= cfg.RETENTION_MIN]
            if not cand:
                continue
            best = max(cand, key=lambda c: (c["stable_frac"], c["retention"]))
            best["gate_a"] = bool(best["stable_frac"] >= cfg.STABLE_FRAC_MIN)
            chosen[f"{family}_W{W}"] = {"knob": best["knob_effective"],
                                        "retention": best["retention"],
                                        "stable_frac": best["stable_frac"],
                                        "gate_a": best["gate_a"]}
    out = {"asset": asset, "n": bd.n, "combos": combos, "chosen": chosen}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"expA_{asset}.json").write_text(json.dumps(out, indent=1))
    n_pass = sum(1 for v in chosen.values() if v["gate_a"])
    print(f"\nGate A pass: {n_pass}/{len(chosen)} (family, W) cells on {asset}")
    return out


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "SOXL")
