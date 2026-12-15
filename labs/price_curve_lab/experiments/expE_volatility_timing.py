"""Exp E — Amendment A3: volatility timing from the O8b·RV survivor cell.

Trades the one surrogate-clean survivor of the A-D gauntlet (O8b on
F3_W240_knob256, rv target) through exposure SIZING instead of direction:
scale down before predicted variance bursts, EWMA fallback where the feature
is NaN. Rules are frozen in protocol.md (Amendment log, A3); do not tune
them here. Gate C-E runs on the training OOS region; the untouched holdout
is evaluated at most once, and only if Gate C-E passes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import pcl_paths  # noqa: F401
import pcl_config as cfg
from curves.operators import feature_series, op_columns
from pcl_eval import ridge_fit_predict
from doppler.data import BarData
from doppler.volmodels import ewma_vol
from doppler.validation import walk_forward
from experiments.expD_economic import _hysteresis, _simulate, _stats

RESULTS = Path(__file__).resolve().parents[1] / "results"


def _survivor(asset: str) -> tuple[dict, int] | None:
    """The asset's Exp C-surviving rv cell and its A3 horizon."""
    cpath = RESULTS / f"expC_surrogates_{asset}.json"
    if not cpath.exists():
        return None
    surv = [v for v in json.loads(cpath.read_text()).get("cells", {}).values()
            if v.get("survives") and v.get("target") == "rv"]
    if not surv:
        return None
    cell = surv[0]
    bpath = RESULTS / f"expB_operators_{asset}.json"
    passed = {int(t["h"]) for t in json.loads(bpath.read_text())["tests"]
              if t["op"] == cell["op"] and t["target"] == "rv" and t["pass"]}
    if not passed:
        return None
    h = max(passed, key=lambda hh: float(cell["real_gain"][str(hh)]))
    return cell, h


def _ewma_scale(bd: BarData) -> np.ndarray:
    vol_ann = np.sqrt(np.maximum(ewma_vol(bd.r), 1e-16) * cfg.BARS_PER_YEAR)
    return np.minimum(cfg.TARGET_VOL / vol_ann, 1.0)


def _scale_from_pred(pred_rv: np.ndarray, h: int, base_scale: np.ndarray) -> np.ndarray:
    """A3 sizing: min(TARGET_VOL / predicted vol, 1); EWMA fallback on NaN."""
    vol_ann = np.sqrt(np.maximum(pred_rv, 1e-18) / h * cfg.BARS_PER_YEAR)
    s = np.minimum(cfg.TARGET_VOL / vol_ann, 1.0)
    return np.where(np.isfinite(pred_rv), s, base_scale)


def _simulate_scaled(bd: BarData, scale_raw: np.ndarray, cost_mult: float = 1.0) -> dict:
    """Like expD._simulate but the scale is already applied (no EWMA rescale)."""
    pos = np.nan_to_num(scale_raw)
    new_sess = np.r_[True, bd.sess[1:] != bd.sess[:-1]]
    pos[np.r_[new_sess[1:], False]] = 0.0      # flat over the session gap
    dpos = np.abs(np.diff(pos, prepend=0.0))
    gross = np.roll(pos, 1) * bd.r
    gross[0] = 0.0
    return {"net": gross - cost_mult * cfg.COST * dpos, "gross": gross,
            "turnover": dpos, "pos": pos}


def _predict(X: np.ndarray, tgt: np.ndarray, tr_rows: np.ndarray,
             te_rows: np.ndarray, h: int) -> np.ndarray:
    """Log-target ridge fit on tr_rows (target-embargoed), predict te_rows."""
    fx = np.all(np.isfinite(X), axis=1)
    ft = np.isfinite(tgt)
    trm = tr_rows[fx[tr_rows] & ft[tr_rows]]
    tem = te_rows[fx[te_rows]]
    pred = np.full(len(X), np.nan)
    if len(trm) >= 1000 and len(tem):
        pred[tem] = ridge_fit_predict(X[trm], tgt[trm], X[tem], log_target=True)
    return pred


def run(asset: str) -> dict:
    out_path = RESULTS / f"expE_volatility_timing_{asset}.json"
    if out_path.exists():
        prev = json.loads(out_path.read_text())
        if prev.get("holdout") is not None:
            raise SystemExit(
                f"A3 one-shot rule: the holdout was already evaluated for {asset} "
                f"(PSR={prev['holdout'].get('psr')}). Delete the JSON only knowingly.")
    got = _survivor(asset)
    if got is None:
        out = {"gate_c_pass": False, "gate_d_pass": None,
               "interpretation": "No surviving rv cell: nothing to time."}
        out_path.write_text(json.dumps(out, indent=1))
        return out
    cell, h = got
    fam, W, knob, op = cell["family"], int(cell["W"]), float(cell["knob"]), cell["op"]

    bd = BarData(asset)
    sw = np.nan_to_num(bd.trade_count.astype(float))
    level = cfg.WAV_LEVEL(W) if fam == "F3" else None
    mat, cols = feature_series(bd.y, bd.sess, fam, knob, W, horizon=h,
                               stride=cfg.stride_for(W), swin_src=sw,
                               ops=[op], level=level)
    X = mat[:, [cols.index(x) for x in op_columns(op)]]
    tgt = bd.rv(h)
    n_eval = bd.n - cfg.HOLDOUT

    # training-portion walk-forward predictions (same machinery as Gate B)
    pred = np.full(bd.n, np.nan)
    for tr, te in walk_forward(n_eval, cfg.FIRST_TRAIN, cfg.TEST_BLOCK, embargo=h):
        pred[te] = _predict(X, tgt, tr, te, h)[te]

    base_scale = _ewma_scale(bd)
    s = _simulate_scaled(bd, _hysteresis(_scale_from_pred(pred, h, base_scale)))
    base = _simulate(bd, np.ones(bd.n))
    ev = np.zeros(bd.n, dtype=bool)
    ev[:n_eval] = True
    ev[:cfg.FIRST_TRAIN + h] = False
    ho = ~ev

    base_st = _stats(base["net"][ev], bd.sess[ev], base["turnover"][ev])
    s15 = _stats((s["gross"] - 1.5 * cfg.COST * s["turnover"])[ev], bd.sess[ev],
                 s["turnover"][ev], sr0=base_st["daily_sharpe"])
    gate_c = bool(np.isfinite(s15["psr"]) and s15["psr"] > cfg.PSR_MIN
                  and s15["sharpe"] > base_st["sharpe"])

    out = {"cell": f"{fam}_W{W}_knob{knob} {op} rv h={h}", "family": fam, "W": W,
           "knob": knob, "op": op, "h": h,
           "eval": _stats(s["net"][ev], bd.sess[ev], s["turnover"][ev]),
           "cost_1_5x": s15, "baseline_vt_hold": base_st,
           "mean_scale": float(np.nanmean(s["pos"][ev])),
           "gate_c_pass": gate_c, "gate_d_pass": None, "holdout": None,
           "interpretation": "Gate C-E failed on the training portion; "
                             "the holdout was not touched."}

    if gate_c:  # the single earned holdout shot (A3)
        tr_rows = np.arange(n_eval - h)      # drop targets reaching into holdout
        te_rows = np.arange(n_eval, bd.n)
        pred_ho = _predict(X, tgt, tr_rows, te_rows, h)
        sho = _simulate_scaled(bd, _hysteresis(_scale_from_pred(pred_ho, h, base_scale)))
        d_base = _stats(base["net"][ho], bd.sess[ho], base["turnover"][ho])
        d_st = _stats(sho["net"][ho], bd.sess[ho], sho["turnover"][ho],
                      sr0=d_base["daily_sharpe"])
        gate_d = bool(np.isfinite(d_st["psr"]) and d_st["psr"] > cfg.PSR_MIN
                      and d_st["sharpe"] > d_base["sharpe"])
        out.update(gate_d_pass=gate_d, holdout=d_st, holdout_baseline=d_base,
                   interpretation="Holdout evaluated exactly once (A3 single shot).")
    out_path.write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    asset = sys.argv[1] if len(sys.argv) > 1 else "SOXL"
    res = run(asset)
    print(json.dumps(res, indent=1, default=float))
    print(res.get("interpretation", ""))
