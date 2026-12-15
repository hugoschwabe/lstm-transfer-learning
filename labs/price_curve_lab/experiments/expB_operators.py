"""Exp B — do NONLINEAR operators beat the raw-lag control? (Gate B)

Grid (Amendment A2): (family, W, operator) cells that passed Gate A per
operator; the knob per cell is the highest-retention one whose Gate-A pass
list covers every column of that operator, so different operators of one
family may run at different knobs. x horizons x {return, RV} targets. Ridge
walk-forward (train-only tuning), DM vs control, dual-loss rule, BH-FDR
across the grid, effect floor. Linear operators are recorded as diagnostics
only (SPEC §4.1).

Every test row carries family / W / knob explicitly so Exp C and Exp D can
rebuild the exact fit without parsing the display key.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

import pcl_paths  # noqa: F401
import pcl_config as cfg
from curves.operators import (feature_series, op_columns,
                              NONLINEAR_OPS, LINEAR_OPS)
from pcl_eval import (control_features, evaluate_control, evaluate_walk_forward,
                      dual_losses, bh_fdr)
from doppler.metrics import diebold_mariano
from doppler.data import BarData

RESULTS = Path(__file__).resolve().parents[1] / "results"


def best_cells(asset: str) -> dict:
    """Gate-A survivors per (family, W, operator) under Amendment A2.

    Returns {"{family}_W{W}": {"knob": float, "ops": [op, ...]}}. An operator
    is eligible at a knob only when EVERY column it expands to (O10 -> sin and
    cos, O11 -> slope and resid) passed Gate A there, so a vector operator is
    never admitted on the strength of one of its two columns. Among eligible
    knobs the highest-retention one is taken, independently per operator; ops
    that end up on different knobs are run as separate feature passes.
    """
    path = RESULTS / f"expA_fidelity_{asset}.json"
    if not path.exists():
        raise SystemExit("run expA_fidelity first (Gate A precedes Gate B)")
    data = json.loads(path.read_text())
    # op -> highest-retention eligible combo, per (family, W)
    pick: dict[str, dict] = {}
    for c in data["combos"].values():
        if c["W"] not in cfg.EXPB_WINDOWS or not c.get("gate_a_ops"):
            continue
        for op in NONLINEAR_OPS:
            cols = op_columns(op)
            if not all(col in c["gate_a_ops"] for col in cols):
                continue
            k = f"{c['family']}_W{c['W']}_{op}"
            if k not in pick or c["retention"] > pick[k][1]["retention"]:
                pick[k] = (op, c)
    grouped: dict[str, dict] = {}
    for op, c in pick.values():
        key = f"{c['family']}_W{c['W']}_knob{c['knob']}"
        g = grouped.setdefault(key, {"family": c["family"], "W": c["W"],
                                     "knob": c["knob"], "ops": []})
        g["ops"].append(op)
    for g in grouped.values():
        g["ops"].sort()
    return grouped


def ret_target(y: np.ndarray, sess: np.ndarray, h: int) -> np.ndarray:
    out = np.full(len(y), np.nan)
    idx = np.arange(len(y) - h)
    same = sess[idx + h] == sess[idx]
    out[idx[same]] = y[idx[same] + h] - y[idx[same]]
    return out


def run(asset: str) -> dict:
    bd = BarData(asset)
    n_eval = bd.n - cfg.HOLDOUT
    y, sess = bd.y[:n_eval], bd.sess[:n_eval]
    sw = np.nan_to_num(bd.trade_count.astype(float))[:n_eval]
    r = bd.r[:n_eval]
    combos = best_cells(asset)
    if not combos:
        unevaluable = [W for W in cfg.EXPB_WINDOWS if not cfg.session_fits(W)]
        raise SystemExit(
            f"no Gate-A cells for {asset}: every (family, knob, W, operator) in "
            f"EXPB_WINDOWS failed retention >= {cfg.RETENTION_MIN} or "
            f"edge-stability S <= {cfg.EDGE_STAB_MAX}. See "
            f"results/expA_fidelity_{asset}.json (per-column edge_S, gate_a_ops). "
            + (f"Note: W={unevaluable} never reached Gate A - they cannot fit a "
               f"{cfg.SESSION_BARS}-bar session (see the Exp A 'skipped' list). "
               if unevaluable else "")
            + "protocol.md: F5/GP is only considered when F1-F4 all fail Gate A.")

    tests: list[dict] = []
    t0 = time.time()
    for key, g in sorted(combos.items()):
        family, W, knob = g["family"], g["W"], g["knob"]
        level = cfg.WAV_LEVEL(W) if family == "F3" else None
        ops = g["ops"] + [o for o in LINEAR_OPS if o not in ("O5", "O9")]
        mat, cols = feature_series(y, sess, family, knob, W,
                                   horizon=30, stride=cfg.stride_for(W),
                                   swin_src=sw, ops=ops, level=level)
        print(f"[{asset}] {key} features done [{time.time() - t0:.0f}s]", flush=True)
        Xc = control_features(r, W)
        for h in cfg.HORIZONS:
            for kind in ("ret", "rv"):
                if kind == "ret":
                    tgt, log_t = ret_target(y, sess, h), False
                else:
                    tgt, log_t = bd.rv(h)[:n_eval], True
                pc = evaluate_control(Xc, tgt, n_eval, h, log_target=log_t)
                lc = dual_losses(pc, tgt, kind)
                for op in ops:
                    fc = [cols.index(x) for x in op_columns(op)]
                    pf = evaluate_walk_forward(mat[:, fc], tgt, n_eval, h,
                                               log_target=log_t)
                    lf = dual_losses(pf, tgt, kind)
                    if not (np.isfinite(lf["mse"]) and np.isfinite(lc["mse"])):
                        continue
                    e_op = (pf - tgt) ** 2 if kind == "ret" else _qlike_loss(pf, tgt)
                    e_ct = (pc - tgt) ** 2 if kind == "ret" else _qlike_loss(pc, tgt)
                    m = np.isfinite(e_op) & np.isfinite(e_ct)
                    dm = diebold_mariano(e_op[m], e_ct[m], h=h) if m.sum() > 500 else \
                        {"dm": np.nan, "p": 1.0}
                    tests.append({
                        "combo": key, "family": family, "W": W, "knob": knob,
                        "op": op, "h": h, "target": kind,
                        "nonlinear": op in NONLINEAR_OPS,
                        "mse_op": lf["mse"], "mse_ctrl": lc["mse"],
                        "l2_op": lf["l2"], "l2_ctrl": lc["l2"],
                        "mse_gain": 1.0 - lf["mse"] / lc["mse"],
                        "dm_p": dm["p"], "dm_stat": dm["dm"],
                    })
        del mat

    p = np.array([t["dm_p"] for t in tests])
    rej = bh_fdr(p, cfg.FDR_LEVEL)
    for t, r_ in zip(tests, rej):
        t["bh_reject"] = bool(r_)
        t["pass"] = bool(t["nonlinear"] and t["dm_p"] < cfg.DM_ALPHA and r_
                         and t["mse_gain"] >= cfg.EFFECT_FLOOR
                         and t["l2_op"] < t["l2_ctrl"])
    gate_b = any(t["pass"] for t in tests)
    out = {"seed": cfg.SEED, "n_eval": int(n_eval), "gate_b_pass": bool(gate_b),
           "tests": tests,
           "interpretation": (
               "At least one nonlinear operator beats the raw-lag control under "
               "the full rule stack on this asset." if gate_b else
               "No nonlinear operator beats the raw-lag control on this asset.")}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"expB_operators_{asset}.json").write_text(json.dumps(out, indent=1))
    return out


def _qlike_loss(pred, actual):
    p = np.maximum(np.asarray(pred, dtype=float), 1e-14)
    e = np.log(p) + np.maximum(np.asarray(actual, dtype=float), 1e-14) / p
    e[~np.isfinite(pred)] = np.nan
    return e


if __name__ == "__main__":
    asset = sys.argv[1] if len(sys.argv) > 1 else "SOXL"
    res = run(asset)
    winners = [t for t in res["tests"] if t["pass"]]
    print(f"\nGATE B ({asset}):", "PASS" if res["gate_b_pass"] else "FAIL",
          f"| {len(winners)} passing cells of {len(res['tests'])}")
    for t in winners[:12]:
        print(f"  {t['combo']} {t['op']} h={t['h']} {t['target']} "
              f"gain={t['mse_gain']:.4f} p={t['dm_p']:.2g}")
