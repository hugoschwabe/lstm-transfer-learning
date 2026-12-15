"""Exp B — recoverability ladder (protocol §6-§7).

For each Gate-A cell: features = stable coefficients (+ integrals whose own
S passes), targets = 16 oracle samples of the future-window fit. Models M1
(ridge map) and M2 (coefficient-state Kalman) are compared with the three
M0 baselines on dual loss (row L2, row L∞). Control for the DM test = the
single M0 variant with the lowest mean L2 in the evaluation region (a
per-row-best control would reward the model for the baseline's worst cases).
Row pass: gain_L2 > 0, gain_L∞ > 0, effect floor vs best{M0b,M0c}, DM
p < 0.01, BH-FDR across the whole grid. Gate B per asset: >= 3/5 horizons
for a (model, family/W); headline: the same (model, family/W) on BOTH
headline assets.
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
from src.features import feature_matrix, coefs_only   # noqa: E402
from src.targets import target_matrix  # noqa: E402
from src.models import m0_predictions, m1_walk, m2_predictions   # noqa: E402
from src.metrics import row_errors, dm_test, bh_fdr, gain        # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
M0V = ("M0a", "M0b", "M0c")


def _cell_parts(bd: BarData, a: dict, famW: str, entry: dict):
    family, W = famW.split("_W")
    W = int(W)
    knob = entry["knob"]
    combo = next(c for c in a["combos"].values()
                 if c["family"] == family and c["W"] == W
                 and c["knob_effective"] == knob and c["evaluable"])
    S = np.asarray(combo["S"])
    ndim = combo["ndim"]
    stable = S[:ndim] <= cfg.S_MAX
    int_ok = S[ndim:] <= cfg.S_MAX
    keep = list(np.where(stable)[0])
    if int_ok[0]:
        keep.append(ndim)
    if int_ok[1]:
        keep.append(ndim + 1)
    if not keep:
        return None
    X_full, valid = feature_matrix(bd, family, knob, W, stride=1)
    C, _ = coefs_only(bd, family, knob, W, stride=1)
    return family, W, knob, stable, X_full[:, keep], C, valid


def _ev_mask(valid: np.ndarray, n_eval: int) -> np.ndarray:
    ev = np.zeros(len(valid), dtype=bool)
    ev[cfg.FIRST_TRAIN:n_eval] = True
    return ev & valid


def eval_cell(bd: BarData, famW: str, parts, n_eval: int) -> list[dict]:
    family, W, knob, stable, X, C, valid = parts
    f = Fitter(family, knob, W)
    rows = []
    for x in cfg.HORIZONS:
        T = target_matrix(bd, x, family, knob, W)
        ok = valid & np.isfinite(X).all(axis=1) & np.isfinite(T).all(axis=1)
        ev = np.zeros(bd.n, dtype=bool)
        ev[cfg.FIRST_TRAIN:n_eval] = True
        ev &= ok
        if ev.sum() < 2000:
            continue
        # M0 predictions on valid rows
        P = {m: np.full((bd.n, cfg.N_SAMPLES), np.nan) for m in M0V}
        vt = np.where(ok)[0]
        for t in vt:
            d = m0_predictions(f, C[t], bd.y[t], x)
            for m in M0V:
                P[m][t] = d[m]
        P["M1"] = np.full((bd.n, cfg.N_SAMPLES), np.nan)
        P["M1"][:n_eval] = m1_walk(X, T, n_eval, x)
        P["M2"] = m2_predictions(C, f, stable, n_eval, x)
        E = {m: row_errors(P[m], T) for m in P}          # (l2, linf) per row
        mean_l2 = {m: float(E[m][0][ev].mean()) for m in M0V}
        ctrl = min(M0V, key=lambda m: mean_l2[m])
        floor_set = [m for m in ("M0b", "M0c") if m in M0V]
        floor_ref = min(floor_set, key=lambda m: mean_l2[m])
        for m in ("M1", "M2"):
            l2, li = E[m]
            c2, ci = E[ctrl]
            fl2, _ = E[floor_ref]
            g_l2 = gain(l2[ev], c2[ev])
            g_li = gain(li[ev], ci[ev])
            g_fl = gain(l2[ev], fl2[ev])
            _, dmp = dm_test(l2[ev], c2[ev], h=x)
            rows.append({"asset": bd.asset, "cell": famW, "model": m, "x": x,
                         "n_eval": int(ev.sum()), "control": ctrl,
                         "gain_l2": g_l2, "gain_linf": g_li,
                         "floor_gain": g_fl, "dm_p": dmp})
        print(f"  {famW} x={x}: " + " | ".join(
            f"{r['model']} g2={r['gain_l2']:+.3f} p={r['dm_p']:.1e}"
            for r in rows[-2:]), flush=True)
    return rows


def run(assets: list[str]) -> dict:
    all_rows = []
    for asset in assets:
        bd = load(asset)
        a = json.loads((RESULTS / f"expA_{asset}.json").read_text())
        n_eval = bd.n - cfg.HOLDOUT
        for famW, entry in a["chosen"].items():
            if not entry.get("gate_a"):
                continue
            t0 = time.time()
            parts = _cell_parts(bd, a, famW, entry)
            if parts is None:
                print(f"{asset} {famW}: no stable features, skipped")
                continue
            print(f"{asset} {famW} knob={entry['knob']} [{time.time()-t0:.0f}s feats]")
            all_rows += eval_cell(bd, famW, parts, n_eval)
    # BH-FDR across the entire grid (both assets, all cells/models/horizons)
    ps = [r["dm_p"] for r in all_rows]
    sig = bh_fdr(ps, cfg.FDR)
    for r, s in zip(all_rows, sig):
        r["bh_pass"] = bool(s)
        r["pass"] = bool(r["gain_l2"] > 0 and r["gain_linf"] > 0
                         and r["floor_gain"] >= cfg.EFFECT_FLOOR
                         and r["dm_p"] < cfg.DM_ALPHA and s)
    by_asset = {}
    for asset in assets:
        (RESULTS / f"expB_{asset}.json").write_text(json.dumps(
            {"asset": asset, "rows": [r for r in all_rows if r["asset"] == asset]},
            indent=1))
        cnt = {}
        for r in all_rows:
            if r["asset"] == asset and r["pass"]:
                cnt[(r["model"], r["cell"])] = cnt.get((r["model"], r["cell"]), 0) + 1
        by_asset[asset] = {f"{k[0]}|{k[1]}": v for k, v in cnt.items()
                           if v >= cfg.SURR_MIN_WINS}
    headline = sorted(set.intersection(*(set(v) for v in by_asset.values()))
                      ) if all(by_asset.values()) else []
    summary = {"by_asset_horizon_pass": by_asset, "headline_survivors": headline,
               "rows": all_rows}
    (RESULTS / "expB_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"\nGATE B: per-asset >= {cfg.SURR_MIN_WINS}/5: {by_asset}")
    print(f"HEADLINE (same model+cell on both assets): {headline or 'NONE'}")
    return summary


if __name__ == "__main__":
    run(sys.argv[1:] or ["SOXL", "QQQ"])
