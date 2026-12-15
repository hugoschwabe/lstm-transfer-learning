"""Exp C — surrogate battery on Exp B headline survivors (protocol §8).

For each survivor (model, family/W) and each headline asset: recompute the
real per-horizon gain, then the same pipeline under phase-randomized returns,
block-bootstrap returns (3 draws each) and feature-row shuffle (3 draws).
The cell survives only if the real gain beats the BEST surrogate gain at
>= 3/5 horizons on BOTH assets. Expensive by design: each draw refits
features, oracle targets and the model walk.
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
from src.metrics import row_errors, gain             # noqa: E402
from src.surrogates import phase_randomized, block_bootstrap, feature_row_shuffle

RESULTS = Path(__file__).resolve().parents[1] / "results"
M0V = ("M0a", "M0b", "M0c")


def _keep_cols(S: np.ndarray, ndim: int) -> list[int]:
    """Same rule as Exp B: stable coefficients + integrals with own S <= S_MAX."""
    keep = list(np.where(S[:ndim] <= cfg.S_MAX)[0])
    if S[ndim] <= cfg.S_MAX:
        keep.append(ndim)
    if S[ndim + 1] <= cfg.S_MAX:
        keep.append(ndim + 1)
    return keep


def _gains(bd: BarData, family: str, knob, W: int, stable: np.ndarray,
           keep: list[int], n_eval: int, Xs: np.ndarray = None,
           Cs: np.ndarray = None, model: str = "M1") -> dict:
    """gain_L2(x) for one model on this (real or surrogate) data."""
    f = Fitter(family, knob, W)
    if Xs is None:
        X_full, valid = feature_matrix(bd, family, knob, W, stride=1)
        Xs = X_full[:, keep]
    else:
        valid = np.isfinite(Xs).all(axis=1)
    if Cs is None:
        Cs, _ = coefs_only(bd, family, knob, W, stride=1)
    out = {}
    for x in cfg.HORIZONS:
        T = target_matrix(bd, x, family, knob, W)
        ok = valid & np.isfinite(T).all(axis=1)
        ev = np.zeros(bd.n, dtype=bool)
        ev[cfg.FIRST_TRAIN:n_eval] = True
        ev &= ok
        if ev.sum() < 2000:
            out[x] = np.nan
            continue
        vt = np.where(ok)[0]
        P0 = {m: np.full((bd.n, cfg.N_SAMPLES), np.nan) for m in M0V}
        for t in vt:
            d = m0_predictions(f, Cs[t], bd.y[t], x)
            for m in M0V:
                P0[m][t] = d[m]
        if model == "M1":
            Pm = np.full((bd.n, cfg.N_SAMPLES), np.nan)
            Pm[:n_eval] = m1_walk(Xs, T, n_eval, x)
        else:
            Pm = m2_predictions(Cs, f, stable, n_eval, x)
        E0 = {m: row_errors(P0[m], T)[0] for m in M0V}
        ctrl = min(M0V, key=lambda m: float(np.nanmean(E0[m][ev])))
        out[x] = gain(row_errors(Pm, T)[0][ev], E0[ctrl][ev])
    return out


def run(assets: list[str] = None) -> dict:
    summary = json.loads((RESULTS / "expB_summary.json").read_text())
    survivors = summary["headline_survivors"]
    assets = assets or ["SOXL", "QQQ"]
    out = {"survivors": {}, "final_survivors": []}
    if not survivors:
        print("No Gate-B headline survivors: nothing to test.")
        (RESULTS / "expC_surrogates.json").write_text(json.dumps(out, indent=1))
        return out
    a_cache = {a: json.loads((RESULTS / f"expA_{a}.json").read_text()) for a in assets}
    for skey in survivors:
        model, famW = skey.split("|")
        per_asset, all_pass = {}, True
        for asset in assets:
            bd = load(asset)
            a = a_cache[asset]
            entry = a["chosen"][famW]
            family, W = famW.split("_W")
            W, knob = int(W), entry["knob"]
            combo = next(c for c in a["combos"].values()
                         if c["family"] == family and c["W"] == W
                         and c["knob_effective"] == knob and c["evaluable"])
            S = np.asarray(combo["S"])
            stable = S[:combo["ndim"]] <= cfg.S_MAX
            keep = _keep_cols(S, combo["ndim"])
            n_eval = bd.n - cfg.HOLDOUT
            t0 = time.time()
            real = _gains(bd, family, knob, W, stable, keep, n_eval, model=model)
            Xs0, _ = feature_matrix(bd, family, knob, W, stride=1)
            Xs0 = Xs0[:, keep]
            C0, _ = coefs_only(bd, family, knob, W, stride=1)
            best = {x: -np.inf for x in cfg.HORIZONS}
            for di, (kind, fn) in enumerate(
                    [("phase", phase_randomized), ("block", block_bootstrap)]):
                for draw in range(cfg.SURR_DRAWS):
                    rng = np.random.default_rng(10_000 * di + draw)
                    g = _gains(fn(bd, rng), family, knob, W, stable, keep,
                               n_eval, model=model)
                    for x in cfg.HORIZONS:
                        if np.isfinite(g[x]):
                            best[x] = max(best[x], g[x])
            for draw in range(cfg.SURR_DRAWS):     # feature-row shuffle
                rng = np.random.default_rng(90_000 + draw)
                g = _gains(bd, family, knob, W, stable, keep, n_eval,
                           Xs=feature_row_shuffle(Xs0, bd.sess, rng),
                           Cs=feature_row_shuffle(C0, bd.sess, rng), model=model)
                for x in cfg.HORIZONS:
                    if np.isfinite(g[x]):
                        best[x] = max(best[x], g[x])
            wins = sum(np.isfinite(real[x]) and real[x] > best[x]
                       for x in cfg.HORIZONS)
            per_asset[asset] = {"real": {str(k): v for k, v in real.items()},
                                "best_surrogate": {str(k): v for k, v in best.items()},
                                "wins": wins, "survives": wins >= cfg.SURR_MIN_WINS}
            all_pass &= wins >= cfg.SURR_MIN_WINS
            print(f"{skey} {asset}: wins {wins}/{cfg.SURR_MIN_WINS}+ "
                  f"[{time.time()-t0:.0f}s]", flush=True)
        out["survivors"][skey] = {"per_asset": per_asset, "survives": all_pass}
        if all_pass:
            out["final_survivors"].append(skey)
    (RESULTS / "expC_surrogates.json").write_text(json.dumps(out, indent=1))
    print(f"\nSURROGATE VERDICT: {out['final_survivors'] or 'ALL ARTIFACT'}")
    return out


if __name__ == "__main__":
    run(sys.argv[1:] or None)
