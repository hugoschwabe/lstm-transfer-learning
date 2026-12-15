"""Exp C — surrogate battery on every Gate-B survivor cell (SPEC §6).

For each surviving (combo, op, target): recompute the full walk-forward gain
under phase-randomized returns, block-bootstrap returns, and feature-row
shuffle (3 draws each). The REAL gain must exceed the BEST surrogate gain at
>= 3/5 horizons, or the Gate-B cell is declared estimation artifact.

The real gain is evaluated over all horizons the cell was tested at (not only
the ones that passed Gate B), so the >=3/5 rule compares like with like.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import pcl_paths  # noqa: F401
import pcl_config as cfg
from curves.operators import feature_series, op_columns
from pcl_eval import control_features, evaluate_control, evaluate_walk_forward
from doppler.data import BarData
from doppler.surrogates import phase_randomized, block_bootstrap

RESULTS = Path(__file__).resolve().parents[1] / "results"


class SurrogateSeries:
    """Minimal y/sess/r bundle built from surrogate returns."""

    def __init__(self, bd: BarData, r_s: np.ndarray):
        self.sess = bd.sess
        self.r = r_s
        x = np.cumsum(r_s)
        med = pd.Series(x).groupby(bd.sess).transform(
            lambda s: s.rolling(390, min_periods=30).median())
        self.y = (x - med).to_numpy()
        self.trade_count = bd.trade_count


def ret_target(y, sess, h):
    out = np.full(len(y), np.nan)
    idx = np.arange(len(y) - h)
    same = sess[idx + h] == sess[idx]
    out[idx[same]] = y[idx[same] + h] - y[idx[same]]
    return out


def rv_target_proxy(bd: BarData, r_s: np.ndarray, h: int) -> np.ndarray:
    """Forward RV on surrogate returns, within session (same rule as BarData.rv)."""
    n = len(r_s)
    out = np.full(n, np.nan)
    idx = np.arange(n - h)
    same = bd.sess[idx + h] == bd.sess[idx]
    cs = np.concatenate([[0.0], np.cumsum(r_s ** 2)])
    out[idx[same]] = cs[idx[same] + h + 1] - cs[idx[same] + 1]
    return out


def _session_blocks(sess: np.ndarray) -> list[tuple[int, int]]:
    starts = np.flatnonzero(np.diff(sess) != 0) + 1
    bounds = np.concatenate([[0], starts, [len(sess)]])
    return [(int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:])]


def _shuffle_within_session(vals: np.ndarray, sess: np.ndarray, rng) -> np.ndarray:
    """Permute the finite values of one column inside each session (timing destroyed)."""
    out = vals.copy()
    for lo, hi in _session_blocks(sess):
        idx = np.arange(lo, hi)
        keep = idx[np.isfinite(vals[idx])]
        if len(keep) > 1:
            out[keep] = vals[keep][rng.permutation(len(keep))]
    return out


def _gain(mat, cols, op, tgt, r, W, n_eval, h, kind) -> float:
    """MSE gain of one operator feature set over the raw-lag control."""
    fc = [cols.index(x) for x in op_columns(op)]
    pc = evaluate_control(control_features(r, W), tgt, n_eval, h,
                          log_target=(kind == "rv"))
    pf = evaluate_walk_forward(mat[:, fc], tgt, n_eval, h,
                               log_target=(kind == "rv"))
    m = np.isfinite(pf) & np.isfinite(pc) & np.isfinite(tgt)
    if m.sum() < 500:
        return np.nan
    mse_op = float(np.mean((pf[m] - tgt[m]) ** 2))
    mse_ct = float(np.mean((pc[m] - tgt[m]) ** 2))
    return 1.0 - mse_op / mse_ct


def cell_params(row: dict) -> tuple[str, int, float, str, str]:
    """(family, W, knob, op, target) of an Exp B test row - no key parsing.

    Exp B writes these fields explicitly; the display key `combo` is only a
    label and must never be parsed to rebuild a fit.
    """
    return (row["family"], int(row["W"]), float(row["knob"]),
            row["op"], row["target"])


def run(asset: str) -> dict:
    path = RESULTS / f"expB_operators_{asset}.json"
    if not path.exists():
        raise SystemExit("run expB first")
    b = json.loads(path.read_text())
    bd = BarData(asset)
    n_eval = bd.n - cfg.HOLDOUT
    sess_e = bd.sess[:n_eval]
    sw_e = np.nan_to_num(bd.trade_count.astype(float))[:n_eval]

    cells_in: dict[tuple, list] = {}
    for t in b["tests"]:
        cells_in.setdefault((t["combo"], t["op"], t["target"]), []).append(t)
    survivors = {k: v for k, v in cells_in.items() if any(t["pass"] for t in v)}

    rng = np.random.default_rng(cfg.SEED)
    out = {"seed": cfg.SEED, "cells": {}, "gate_c_survives": False}
    if not survivors:
        out["interpretation"] = "No Gate-B survivors to surrogate-test."
        (RESULTS / f"expC_surrogates_{asset}.json").write_text(json.dumps(out, indent=1))
        return out

    for rows in survivors.values():
        combo = rows[0]["combo"]
        fam, W, knob, op, kind = cell_params(rows[0])
        level = cfg.WAV_LEVEL(W) if fam == "F3" else None
        real = {int(t["h"]): float(t["mse_gain"]) for t in rows}
        best_surr = {h: -np.inf for h in real}
        t0 = time.time()

        # --- return/target surrogates: features refit on surrogate prices
        for surr in ("phase_rand", "block_boot"):
            for _ in range(cfg.SURR_DRAWS):
                r_s = (phase_randomized(bd.r, rng) if surr == "phase_rand"
                       else block_bootstrap(bd.r, cfg.SURR_BLOCK, rng))
                ss = SurrogateSeries(bd, r_s)
                y_s, sess_s, r_s_e = ss.y[:n_eval], ss.sess[:n_eval], ss.r[:n_eval]
                mat, cols = feature_series(y_s, sess_s, fam, knob, W, horizon=30,
                                           stride=cfg.stride_for(W), swin_src=sw_e,
                                           ops=[op], level=level)
                for h in real:
                    tgt = (ret_target(y_s, sess_s, h) if kind == "ret"
                           else rv_target_proxy(bd, r_s, h))[:n_eval]
                    g = _gain(mat, cols, op, tgt, r_s_e, W, n_eval, h, kind)
                    if np.isfinite(g):
                        best_surr[h] = max(best_surr[h], g)

        # --- feature-row shuffle: real y/target, feature rows permuted in-session
        for _ in range(cfg.SURR_DRAWS):
            mat, cols = feature_series(bd.y[:n_eval], sess_e, fam, knob, W,
                                       horizon=30, stride=cfg.stride_for(W),
                                       swin_src=sw_e, ops=[op], level=level)
            for c in op_columns(op):
                mat[:, cols.index(c)] = _shuffle_within_session(
                    mat[:, cols.index(c)], sess_e, rng)
            for h in real:
                tgt = (ret_target(bd.y[:n_eval], sess_e, h) if kind == "ret"
                       else bd.rv(h)[:n_eval])
                g = _gain(mat, cols, op, tgt, bd.r[:n_eval], W, n_eval, h, kind)
                if np.isfinite(g):
                    best_surr[h] = max(best_surr[h], float(g))

        wins = int(sum(real[h] > best_surr[h] for h in real
                       if np.isfinite(best_surr[h])))
        n_h = int(sum(np.isfinite(best_surr[h]) for h in real))
        survives = bool(wins >= 3 and n_h >= 3)
        out["cells"][f"{combo}|{op}|{kind}"] = {
            "family": fam, "W": int(W), "knob": knob, "op": op, "target": kind,
            "real_gain": {str(h): float(v) for h, v in real.items()},
            # -inf means no surrogate ever produced a finite gain at that horizon
            "best_surrogate_gain": {str(h): (float(v) if np.isfinite(v) else None)
                                    for h, v in best_surr.items()},
            "wins": wins, "n_h": n_h, "survives": survives}
        print(f"[{asset}] {combo} {op} {kind}: wins {wins}/{n_h} "
              f"{'SURVIVES' if survives else 'artifact'} [{time.time()-t0:.0f}s]",
              flush=True)
    out["gate_c_survives"] = any(c["survives"] for c in out["cells"].values())
    out["interpretation"] = (
        "Gate-B gain survives surrogates on this asset."
        if out["gate_c_survives"] else
        "Surrogates match or beat the real gain: Gate-B cell is an estimation "
        "artifact on this asset.")
    (RESULTS / f"expC_surrogates_{asset}.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    asset = sys.argv[1] if len(sys.argv) > 1 else "SOXL"
    res = run(asset)
    print("\nSURROGATE VERDICT:", "SURVIVES" if res["gate_c_survives"] else "ARTIFACT")
