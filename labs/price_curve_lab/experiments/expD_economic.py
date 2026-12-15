"""Exp D — economic conversion + untouched-holdout evaluation (Gates C & D).

Only runs on cells that survived Exp C. Position from the ridge prediction at
the cell's horizon (protocol.md rules): clip(pred/3sigma, -1, 1), hysteresis
0.25, vol-target 20% ann (cap 1), flatten at session ends, costs 2.5 bps on
turnover. Pass = PSR > 0.95 vs vol-targeted hold at 1.5x costs (PSR's sr0 is
the baseline's own Sharpe). The final 3-month holdout is evaluated exactly once.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import pcl_paths  # noqa: F401
import pcl_config as cfg
from curves.operators import feature_series, op_columns
from pcl_eval import ridge_fit_predict
from doppler.data import BarData
from doppler.volmodels import ewma_vol
from doppler.metrics import psr

RESULTS = Path(__file__).resolve().parents[1] / "results"


def _simulate(bd: BarData, pos_raw: np.ndarray, cost_mult: float = 1.0) -> dict:
    var_bar = ewma_vol(bd.r)
    vol_ann = np.sqrt(np.maximum(var_bar, 1e-16) * cfg.BARS_PER_YEAR)
    scale = np.minimum(cfg.TARGET_VOL / vol_ann, 1.0)
    pos = np.nan_to_num(pos_raw * scale)
    new_sess = np.r_[True, bd.sess[1:] != bd.sess[:-1]]
    pos[np.r_[new_sess[1:], False]] = 0.0      # flat over the session gap
    dpos = np.abs(np.diff(pos, prepend=0.0))
    gross = np.roll(pos, 1) * bd.r
    gross[0] = 0.0
    net = gross - cost_mult * cfg.COST * dpos
    return {"net": net, "gross": gross, "turnover": dpos, "pos": pos}


def _stats(bar_ret: np.ndarray, sess: np.ndarray, turnover: np.ndarray,
           sr0: float = 0.0) -> dict:
    """Bar returns / sessions / turnover must be aligned slices of the same range."""
    if len(bar_ret) == 0:
        return {"ann_ret": np.nan, "sharpe": np.nan, "daily_sharpe": np.nan,
                "psr": np.nan, "turnover_day": np.nan}
    mu, sd = np.nanmean(bar_ret), np.nanstd(bar_ret)
    sharpe = float(mu / sd * np.sqrt(cfg.BARS_PER_YEAR)) if sd > 0 else 0.0
    daily = pd.Series(bar_ret).groupby(sess).sum().to_numpy()
    dd_sh = float(daily.mean() / daily.std(ddof=1) * np.sqrt(252)) if daily.std() > 0 else 0.0
    p = psr(dd_sh, len(daily), float(pd.Series(daily).skew()),
            float(pd.Series(daily).kurt() + 3.0), sr0=sr0)
    return {"ann_ret": float(mu * cfg.BARS_PER_YEAR), "sharpe": sharpe,
            "daily_sharpe": dd_sh, "psr": float(p),
            "turnover_day": float(pd.Series(turnover).groupby(sess).sum().mean())}


def _hysteresis(pos_raw: np.ndarray) -> np.ndarray:
    out = np.zeros(len(pos_raw))
    cur = 0.0
    for i, v in enumerate(pos_raw):
        if abs(v - cur) > cfg.HYSTERESIS:
            cur = v
        out[i] = cur
    return out


def best_return_cell(cells: dict) -> tuple[str, dict] | None:
    """Highest mean real gain among surrogate-surviving return-target cells."""
    ret_cells = {k: v for k, v in cells.items() if v.get("target") == "ret"}
    if not ret_cells:
        return None
    return max(ret_cells.items(),
               key=lambda kv: float(np.mean(list(kv[1]["real_gain"].values()))))


def run(asset: str) -> dict:
    cpath = RESULTS / f"expC_surrogates_{asset}.json"
    if not cpath.exists():
        raise SystemExit("run expC first")
    c = json.loads(cpath.read_text())
    surviving = {k: v for k, v in c.get("cells", {}).items() if v.get("survives")}
    if not surviving:
        return {"gate_c_pass": False, "gate_d_pass": None,
                "interpretation": "No surrogate-surviving cells: nothing to trade."}
    best = best_return_cell(surviving)
    if best is None:
        return {"gate_c_pass": False, "gate_d_pass": None,
                "interpretation": "Survivors exist but none on the return target."}
    best_key, cell = best
    fam, W, knob, op = cell["family"], int(cell["W"]), float(cell["knob"]), cell["op"]
    h = int(max(cell["real_gain"], key=lambda x: float(cell["real_gain"][x])))

    bd = BarData(asset)
    sw = np.nan_to_num(bd.trade_count.astype(float))
    level = cfg.WAV_LEVEL(W) if fam == "F3" else None
    mat, cols = feature_series(bd.y, bd.sess, fam, knob, W, horizon=h,
                               stride=cfg.stride_for(W), swin_src=sw,
                               ops=[op], level=level)
    X = mat[:, [cols.index(x) for x in op_columns(op)]]

    idx = np.arange(bd.n - h)
    same = bd.sess[idx + h] == bd.sess[idx]
    tgt = np.full(bd.n, np.nan)
    tgt[idx[same]] = bd.y[idx[same] + h] - bd.y[idx[same]]

    n_eval = bd.n - cfg.HOLDOUT
    finite_X = np.all(np.isfinite(X), axis=1)
    finite_tgt = np.isfinite(tgt)

    pred = np.full(bd.n, np.nan)
    from doppler.validation import walk_forward
    for tr, te in walk_forward(n_eval, cfg.FIRST_TRAIN, cfg.TEST_BLOCK, embargo=h):
        trm = tr[finite_X[tr] & finite_tgt[tr]]
        tem = te[finite_X[te]]
        if len(trm) >= 1000 and len(tem):
            pred[tem] = ridge_fit_predict(X[trm], tgt[trm], X[tem])

    # single holdout evaluation: train on everything before the holdout, and drop
    # training rows whose target window reaches into the holdout (no embargo leak)
    ho_start = n_eval
    trm = np.arange(ho_start - h)
    trm = trm[finite_X[trm] & finite_tgt[trm]]
    tem = np.arange(ho_start, bd.n)
    tem = tem[finite_X[tem] & finite_tgt[tem]]
    pred_ho = np.full(bd.n, np.nan)
    if len(trm) >= 1000 and len(tem):
        pred_ho[tem] = ridge_fit_predict(X[trm], tgt[trm], X[tem])

    sigma = np.sqrt(np.maximum(h * ewma_vol(bd.r), 1e-18))
    pos = _hysteresis(np.clip(np.nan_to_num(pred) / (3.0 * sigma), -1.0, 1.0))
    pos_ho = _hysteresis(np.clip(np.nan_to_num(pred_ho) / (3.0 * sigma), -1.0, 1.0))

    s = _simulate(bd, pos)
    base = _simulate(bd, np.ones(bd.n))
    ev = np.zeros(bd.n, dtype=bool)
    ev[:n_eval] = True
    ev[:cfg.FIRST_TRAIN + h] = False
    ho = ~ev

    base_st = _stats(base["net"][ev], bd.sess[ev], base["turnover"][ev])
    net15 = s["gross"] - 1.5 * cfg.COST * s["turnover"]
    s15 = _stats(net15[ev], bd.sess[ev], s["turnover"][ev], sr0=base_st["daily_sharpe"])

    gate_c = bool(np.isfinite(s15["psr"]) and s15["psr"] > cfg.PSR_MIN
                  and s15["sharpe"] > base_st["sharpe"])

    # Gate D: holdout, evaluated once
    sho = _simulate(bd, pos_ho)
    d_base = _stats(base["net"][ho], bd.sess[ho], base["turnover"][ho])
    d_stats = _stats(sho["net"][ho], bd.sess[ho], sho["turnover"][ho],
                     sr0=d_base["daily_sharpe"])
    gate_d = bool(np.isfinite(d_stats["psr"]) and d_stats["psr"] > cfg.PSR_MIN
                  and d_stats["sharpe"] > d_base["sharpe"])

    out = {"cell": best_key, "family": fam, "W": W, "knob": knob, "op": op, "h": h,
           "eval": _stats(s["net"][ev], bd.sess[ev], s["turnover"][ev]),
           "gross": _stats(s["gross"][ev], bd.sess[ev], s["turnover"][ev]),
           "cost_1_5x": s15, "baseline_vt_hold": base_st,
           "holdout": d_stats, "holdout_baseline": d_base,
           "gate_c_pass": gate_c, "gate_d_pass": gate_d,
           "interpretation": (
               "Strategy beats vol-targeted hold net of 1.5x costs with PSR>0.95."
               if gate_c else
               "No economic value net of costs (or PSR below 0.95).")}
    (RESULTS / f"expD_economic_{asset}.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    asset = sys.argv[1] if len(sys.argv) > 1 else "SOXL"
    res = run(asset)
    print(json.dumps({k: v for k, v in res.items() if k != "interpretation"},
                     indent=1, default=float))
    print(res.get("interpretation", ""))
