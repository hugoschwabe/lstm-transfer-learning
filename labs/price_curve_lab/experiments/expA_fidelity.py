"""Exp A — fidelity & edge-stability diagnostics (Gate A). No predictive testing.

For every (family, knob, W): variance retained, max deviation, residual lag-1
autocorrelation, edge-stability S of the Gate-B operator features, runtime.
Writes results/expA_fidelity_{asset}.json and lists Gate-A-passing combos.
Amendment A2: `gate_a_ops` lists the Gate-B columns with S <= threshold;
`gate_a` means the combo has at least one such column.

Edge stability follows SPEC §2.3 literally: the feature is always evaluated AT t
while the window endpoint is nudged to t +/- 1 and t +/- 2 bars. A nudge to the
right therefore fits a window that contains post-t bars and reads it at the
interior point t; a nudge to the left fits a shorter window and reads it by
extrapolation back to t. This is a diagnostic path only - Exp B features are
always produced by `feature_series` with the window ending at t.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

import pcl_paths  # noqa: F401  (path bootstrap; must precede doppler imports)
import pcl_config as cfg
from curves.fitting import fit_window
from curves.operators import op_vector, gate_b_columns
from doppler.data import BarData

RESULTS = Path(__file__).resolve().parents[1] / "results"


def _feature_vec(y, sw, t, win_end, family, knob, W, level, horizon=30):
    """Operator values AT t for a window starting at t-W+1 and ending at win_end."""
    ywin = y[t - W + 1: win_end + 1]
    fr = fit_window(ywin, family, knob, level=level, pos=float(W - 1))
    return op_vector(fr, ywin, horizon=horizon,
                     swin=sw[t - W + 1: win_end + 1], anchor=float(y[t]))


def _edge_stability(y, sess, sw, ts, family, knob, W, level) -> dict:
    """Per Gate-B feature: S when the window endpoint is nudged +/-1, +/-2 bars.

    The feature is always evaluated at t (see module docstring), so this measures
    pure edge sensitivity of the reconstruction, not a moving target.

    protocol.md freezes "S = mean relative change ... threshold 0.10" but not the
    denominator. Dividing by the value at each bar is unusable here: many features
    legitimately pass through zero (O1 of an interpolating fit is exactly 0), and
    the ratio then explodes on a set of measure zero. S is therefore the mean
    absolute change divided by the feature's OWN dispersion over the sampled bars
    (std of the base values) - i.e. how much the endpoint wobble moves the feature
    relative to how much the feature moves at all, which is the scale a downstream
    model actually sees. The per-bar ratio (median, robust to the zero crossings)
    is reported alongside as `S_pointwise`; a feature that is constant across bars
    has no defined relative change and is marked degenerate rather than failed.
    """
    acc: dict[str, dict] = {}
    for t in ts:
        lo = t - W + 1
        if lo < 0 or t + 2 >= len(y) or sess[lo] != sess[t + 2]:
            continue
        try:
            base = _feature_vec(y, sw, t, t, family, knob, W, level)
        except Exception:
            continue
        for k in (1, 2, -1, -2):
            try:
                alt = _feature_vec(y, sw, t, t + k, family, knob, W, level)
            except Exception:
                continue
            for op, v0 in base.items():
                v1 = alt.get(op, np.nan)
                if not (np.isfinite(v0) and np.isfinite(v1)):
                    continue
                e = acc.setdefault(op, {"base": [], "delta": []})
                e["base"].append(float(v0))
                e["delta"].append(abs(float(v1) - float(v0)))
    out: dict[str, dict] = {}
    for op, e in acc.items():
        base = np.asarray(e["base"], dtype=float)
        delta = np.asarray(e["delta"], dtype=float)
        scale = float(np.std(base))
        # numerically constant (e.g. an operator that reproduces its anchor):
        # relative change has no meaning, so it is reported, not failed
        floor = 1e-9 * max(1.0, abs(float(np.mean(base))))
        entry = {"n": int(delta.size), "scale": scale,
                 "S": np.nan, "S_pointwise": np.nan,
                 "degenerate": bool(delta.size == 0 or scale <= floor)}
        if not entry["degenerate"]:
            entry["S"] = float(np.mean(delta) / scale)
            with np.errstate(divide="ignore", invalid="ignore"):
                pw = delta / np.maximum(np.abs(base), 1e-12)
            entry["S_pointwise"] = float(np.nanmedian(pw))
        out[op] = entry
    return out


def edge_S_max(S: dict) -> tuple[float, list[str], list[str]]:
    """(max S over measurable Gate-B columns, measurable, degenerate)."""
    measurable, degenerate = [], []
    for col in gate_b_columns():
        e = S.get(col)
        if e is None:
            degenerate.append(col)
        elif e["degenerate"] or not np.isfinite(e["S"]):
            degenerate.append(col)
        else:
            measurable.append(col)
    s_max = float(max(S[c]["S"] for c in measurable)) if measurable else np.nan
    return s_max, measurable, degenerate


def run(asset: str) -> dict:
    bd = BarData(asset)
    y, sess = bd.y, bd.sess
    sw = np.nan_to_num(bd.trade_count.astype(float))
    sample_ts = np.arange(0, bd.n, cfg.FIDELITY_SAMPLE_STRIDE)
    edge_ts = np.arange(0, bd.n, cfg.EDGE_STAB_SAMPLE_STRIDE)
    out = {"seed": cfg.SEED, "combos": {}, "gate_a_pass": [], "skipped": []}
    t_start = time.time()
    for family, knobs in cfg.KNOBS.items():
        for W in cfg.WINDOWS:
            if not cfg.session_fits(W):
                # Not a fitting failure: no bar of this data has W bars of
                # same-session history, so the combo cannot be measured at all.
                out["skipped"].append(
                    {"family": family, "W": W, "knob": None,
                     "reason": f"W > {cfg.SESSION_BARS}-bar session"})
                continue
            level = cfg.WAV_LEVEL(W) if family == "F3" else None
            for knob in knobs:
                rets, maxdevs, acf1s = [], [], []
                eff_knob = float(knob)
                for t in sample_ts:
                    lo = t - W + 1
                    if lo < 0 or sess[lo] != sess[t]:
                        continue
                    ywin = y[lo: t + 1]
                    if not np.isfinite(ywin).all():
                        continue
                    try:
                        fr = fit_window(ywin, family, knob, level=level)
                    except Exception:
                        continue
                    rec = fr.curve
                    if rec is None or len(rec) != W:
                        continue
                    eff_knob = float(fr.knob)      # knob as the fitter applied it
                    var = np.var(ywin)
                    if var <= 0:
                        continue
                    rets.append(1.0 - np.var(ywin - rec) / var)
                    maxdevs.append(float(np.max(np.abs(rec - ywin))))
                    resid = ywin - rec
                    if np.std(resid) > 0 and np.std(resid[:-1]) > 0 \
                            and np.std(resid[1:]) > 0:
                        acf1s.append(float(np.corrcoef(resid[:-1], resid[1:])[0, 1]))
                if not rets:
                    out["skipped"].append(
                        {"family": family, "W": W, "knob": knob,
                         "reason": "no eligible sample bar"})
                    continue
                retention = float(np.mean(rets))
                key = f"{family}_W{W}_knob{knob}"
                # SPEC §2.3: the edge-stability score accompanies a fidelity
                # CLAIM, so it is only computed for combos that clear the
                # retention floor (combos below it cannot pass Gate A anyway).
                if retention >= cfg.RETENTION_MIN:
                    S = _edge_stability(y, sess, sw, edge_ts, family, knob, W, level)
                    s_max, measurable, degenerate = edge_S_max(S)
                else:
                    S, s_max, measurable, degenerate = {}, np.nan, [], []
                # Amendment A2: Gate A passes per (combo, operator); a combo is
                # Gate-A-relevant when at least one measurable operator holds
                # S <= threshold. Vector ops need all their columns (checked
                # per-column here; expB re-groups columns into operators).
                passed_ops = [c for c in measurable
                              if S[c]["S"] <= cfg.EDGE_STAB_MAX]
                passed = retention >= cfg.RETENTION_MIN and bool(passed_ops)
                out["combos"][key] = {
                    "family": family, "W": W, "knob": knob,
                    # some knobs saturate at short W (SG window, harmonics,
                    # coefficients): record what the fitter actually used so two
                    # saturated knobs are not read as two distinct settings
                    "knob_effective": eff_knob,
                    "knob_clipped": bool(eff_knob != float(knob)),
                    "retention": retention,
                    "max_dev": float(np.median(maxdevs)),
                    "resid_acf1": float(np.mean(acf1s)) if acf1s else np.nan,
                    "edge_S": S, "edge_S_max": s_max,
                    "edge_S_measurable": measurable,
                    "edge_S_degenerate": degenerate,
                    "gate_a_ops": passed_ops, "gate_a": bool(passed),
                }
                if passed:
                    out["gate_a_pass"].append(key)
                clip = f" knob->{eff_knob:g}" if eff_knob != float(knob) else ""
                print(f"{key:28s} ret={retention:.4f}{clip} S_max={s_max:.3f} "
                      f"ops_pass={len(passed_ops)} "
                      f"{'PASS' if passed else 'fail'}  "
                      f"[{time.time() - t_start:.0f}s]", flush=True)
                if time.time() - t_start > cfg.RUNTIME_BUDGET_S:
                    out["runtime_budget_exceeded"] = True
                    break
            if out.get("runtime_budget_exceeded"):
                break
        if out.get("runtime_budget_exceeded"):
            break
    out["seconds"] = round(time.time() - t_start, 1)
    if out["skipped"]:
        ws = sorted({s["W"] for s in out["skipped"]})
        print(f"\nWARNING: {len(out['skipped'])} grid entries could not be measured "
              f"(W={ws}). protocol.md fixes both these windows and a rule that a "
              f"window stops at the session start; with {cfg.SESSION_BARS}-bar "
              f"sessions they are unevaluable, so the fidelity grid is truncated. "
              f"Amend protocol.md before quoting a Gate-A verdict for the full grid.")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"expA_fidelity_{asset}.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    asset = sys.argv[1] if len(sys.argv) > 1 else "SOXL"
    res = run(asset)
    print(f"\nGate A pass: {len(res['gate_a_pass'])} combos on {asset}")
