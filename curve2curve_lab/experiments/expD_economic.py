"""Exp D — economic conversion, Gates C & D (protocol §8).

Trades the predicted curve ENDPOINT (last of the 16 samples) at the cell's
best passing horizon: signal = clip((pred_end - y_t) / (3·sigma_x), -1, 1),
sigma_x = EWMA bar sd · sqrt(x); hysteresis 0.25; vol target 20% (cap 1);
flat over session gaps; 2.5 bps per unit turnover. Baseline: always-long
under the same vol target and rules. Gate C: daily PSR > 0.95 vs baseline's
daily Sharpe at 1.5x costs, training portion only. Gate D: single holdout
shot, only if Gate C passes; the runner refuses to re-evaluate a spent
holdout. Headline pass requires BOTH assets.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as cfg          # noqa: E402
from src.data import BarData, load     # noqa: E402
from src.curves import Fitter          # noqa: E402
from src.features import feature_matrix, coefs_only   # noqa: E402
from src.targets import target_matrix  # noqa: E402
from src.models import m1_walk, m2_predictions, ridge_pick   # noqa: E402
from src.metrics import psr, ewma_var  # noqa: E402
from experiments.expC_surrogates import _keep_cols    # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"


def _hysteresis(sig: np.ndarray) -> np.ndarray:
    out = np.zeros(len(sig))
    cur = 0.0
    for i, v in enumerate(np.nan_to_num(sig)):
        if abs(v - cur) > cfg.HYSTERESIS:
            cur = v
        out[i] = cur
    return out


def _simulate(bd: BarData, signal: np.ndarray, cost_mult: float = 1.0) -> dict:
    var = ewma_var(bd.r, cfg.EWMA_SPAN)
    scale = np.minimum(cfg.TARGET_VOL / np.sqrt(np.maximum(var, 1e-16)
                        * cfg.BARS_PER_YEAR), 1.0)
    pos = np.nan_to_num(signal) * scale
    new_sess = np.r_[True, bd.sess[1:] != bd.sess[:-1]]
    pos[np.r_[new_sess[1:], False]] = 0.0      # flat over the session gap
    dpos = np.abs(np.diff(pos, prepend=0.0))
    gross = np.roll(pos, 1) * bd.r
    gross[0] = 0.0
    return {"net": gross - cost_mult * cfg.COST * dpos, "gross": gross,
            "turnover": dpos}


def _stats(bar_ret: np.ndarray, sess: np.ndarray, turnover: np.ndarray,
           sr0: float = 0.0) -> dict:
    if len(bar_ret) == 0:
        return {"ann_ret": np.nan, "sharpe": np.nan, "daily_sharpe": np.nan,
                "psr": np.nan, "turnover_day": np.nan}
    mu, sd = np.nanmean(bar_ret), np.nanstd(bar_ret)
    sharpe = float(mu / sd * np.sqrt(cfg.BARS_PER_YEAR)) if sd > 0 else 0.0
    daily = pd.Series(bar_ret).groupby(sess).sum().to_numpy()
    dd = float(daily.mean() / daily.std(ddof=1) * np.sqrt(252)) if daily.std() > 0 else 0.0
    p = psr(dd, len(daily), float(pd.Series(daily).skew()),
            float(pd.Series(daily).kurt() + 3.0), sr0=sr0)
    return {"ann_ret": float(mu * cfg.BARS_PER_YEAR), "sharpe": sharpe,
            "daily_sharpe": dd, "psr": float(p),
            "turnover_day": float(pd.Series(turnover).groupby(sess).sum().mean())}


def _endpoint_pred(bd: BarData, family: str, knob, W: int, stable: np.ndarray,
                   keep: list[int], model: str, h: int, n_eval: int,
                   holdout: bool = False) -> np.ndarray:
    """Predicted curve value at t+h (walk-forward, or single holdout fit)."""
    f = Fitter(family, knob, W)
    X_full, _ = feature_matrix(bd, family, knob, W, stride=1)
    X = X_full[:, keep]
    T = target_matrix(bd, h, family, knob, W)
    if model == "M1":
        if not holdout:
            P = np.full((bd.n, cfg.N_SAMPLES), np.nan)
            P[:n_eval] = m1_walk(X, T, n_eval, h)
            return P[:, -1]
        ok = np.isfinite(X).all(axis=1) & np.isfinite(T).all(axis=1)
        tr = np.arange(n_eval - h)
        tr = tr[ok[tr]]
        te = np.arange(n_eval, bd.n)
        te = te[ok[te]]
        P = np.full(bd.n, np.nan)
        if len(tr) >= 1000 and len(te):
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
            w = ridge_pick((X[tr] - mu) / sd, T[tr])
            P[te] = (((X[te] - mu) / sd) @ w)[:, -1]
        return P
    P = m2_predictions(coefs_only(bd, family, knob, W, stride=1)[0], f, stable,
                       n_eval, h)
    return P[:, -1]


def run_cell(asset: str, model: str, famW: str, expB_rows: list, expA: dict) -> dict:
    out_path = RESULTS / f"expD_{asset}_{model}_{famW}.json"
    if out_path.exists() and json.loads(out_path.read_text()).get("holdout"):
        raise SystemExit(f"holdout already spent for {asset} {model} {famW}")
    rows = [r for r in expB_rows if r["cell"] == famW and r["model"] == model
            and r["pass"]]
    if not rows:
        return {"gate_c_pass": False, "gate_d_pass": None,
                "interpretation": "no passing horizons"}
    h = max(rows, key=lambda r: r["gain_l2"])["x"]
    bd = load(asset)
    entry = expA["chosen"][famW]
    family, W = famW.split("_W")
    W, knob = int(W), entry["knob"]
    combo = next(c for c in expA["combos"].values()
                 if c["family"] == family and c["W"] == W
                 and c["knob_effective"] == knob and c["evaluable"])
    S = np.asarray(combo["S"])
    stable = S[:combo["ndim"]] <= cfg.S_MAX
    keep = _keep_cols(S, combo["ndim"])
    n_eval = bd.n - cfg.HOLDOUT

    pred_end = _endpoint_pred(bd, family, knob, W, stable, keep, model, h, n_eval)
    sigma = np.sqrt(h * np.maximum(ewma_var(bd.r, cfg.EWMA_SPAN), 1e-18))
    sig = np.clip(np.nan_to_num(pred_end - bd.y) / (3.0 * sigma), -1.0, 1.0)
    s = _simulate(bd, _hysteresis(sig))
    base = _simulate(bd, np.ones(bd.n))
    ev = np.zeros(bd.n, dtype=bool)
    ev[cfg.FIRST_TRAIN + h:n_eval] = True
    ho = np.zeros(bd.n, dtype=bool)
    ho[n_eval:] = True

    base_st = _stats(base["net"][ev], bd.sess[ev], base["turnover"][ev])
    s15 = _stats((s["gross"] - 1.5 * cfg.COST * s["turnover"])[ev],
                 bd.sess[ev], s["turnover"][ev], sr0=base_st["daily_sharpe"])
    gate_c = bool(np.isfinite(s15["psr"]) and s15["psr"] > cfg.PSR_MIN
                  and s15["sharpe"] > base_st["sharpe"])
    out = {"asset": asset, "model": model, "cell": famW, "h": h,
           "eval": _stats(s["net"][ev], bd.sess[ev], s["turnover"][ev]),
           "cost_1_5x": s15, "baseline_vt_hold": base_st,
           "gate_c_pass": gate_c, "gate_d_pass": None, "holdout": None,
           "interpretation": "Gate C failed; holdout untouched."}
    if gate_c:
        pe_ho = _endpoint_pred(bd, family, knob, W, stable, keep, model, h,
                               n_eval, holdout=True)
        sig_ho = np.clip(np.nan_to_num(pe_ho - bd.y) / (3.0 * sigma), -1.0, 1.0)
        sho = _simulate(bd, _hysteresis(sig_ho))
        d_base = _stats(base["net"][ho], bd.sess[ho], base["turnover"][ho])
        d_st = _stats(sho["net"][ho], bd.sess[ho], sho["turnover"][ho],
                      sr0=d_base["daily_sharpe"])
        gate_d = bool(np.isfinite(d_st["psr"]) and d_st["psr"] > cfg.PSR_MIN
                      and d_st["sharpe"] > d_base["sharpe"])
        out.update(gate_d_pass=gate_d, holdout=d_st, holdout_baseline=d_base,
                   interpretation="Holdout evaluated exactly once.")
    out_path.write_text(json.dumps(out, indent=1))
    return out


def run(assets: tuple[str, ...] = ("SOXL", "QQQ")) -> dict:
    c = json.loads((RESULTS / "expC_surrogates.json").read_text())
    finals = c.get("final_survivors", [])
    if not finals:
        print("No surrogate-surviving cells: nothing to trade.")
        return {"headline_pass": False}
    summary = json.loads((RESULTS / "expB_summary.json").read_text())
    results = {}
    for skey in finals:
        model, famW = skey.split("|")
        per = {}
        for asset in assets:
            expB_rows = json.loads((RESULTS / f"expB_{asset}.json").read_text())["rows"]
            expA = json.loads((RESULTS / f"expA_{asset}.json").read_text())
            r = run_cell(asset, model, famW, expB_rows, expA)
            per[asset] = r
            print(f"{skey} {asset}: gate_c={r['gate_c_pass']} "
                  f"gate_d={r.get('gate_d_pass')}")
        results[skey] = per
    headline = any(all(r.get("gate_c_pass") and r.get("gate_d_pass")
                       for r in per.values()) for per in results.values())
    out = {"per_cell": {k: {a: {kk: v.get(kk) for kk in
                                ("gate_c_pass", "gate_d_pass", "h")}
                           for a, v in per.items()}
                        for k, per in results.items()},
           "headline_pass": headline}
    (RESULTS / "expD_summary.json").write_text(json.dumps(out, indent=1))
    print("HEADLINE ECONOMIC PASS:", headline)
    return out


if __name__ == "__main__":
    run()
