# Curve-First Price Modeling — Gauntlet Results (Protocol v1.1 + A2 + A3)

Run date: 2026-11-28. Assets: SOXL, QQQ, NVDA (1-min Alpaca bars, ~500 sessions
from 2024-04-26; 170,430 evaluation bars after holdout exclusion). Protocol:
`protocol.md` v1.1 with Amendments A1 (drop W>390 grids) and A2 (per-operator
Gate A). Code frozen at commit `e1d6b8d` before Gate B; all result JSONs in
`results/` (commit `97f034f`).

## Executive verdict

**The SPEC hypothesis is rejected for directional intraday alpha.** Across
456 predictive tests (3 assets x 152), not one return-target test passed Gate B.
The single reproducible finding is a **volatility-timing edge**: operator O8b
(extrapolated turning point of the fitted curve) predicts forward realized
variance on 2 of 3 assets, surviving the full surrogate battery. The frozen
strategy spec (position = clip(pred/3sigma) from a *return* forecast) cannot
trade it. Amendment A3 (Exp E) pre-registered and tested exactly that
conversion — vol-timing by exposure scaling — and it **failed Gate C-E on the
training portion of both survivor assets**, so the holdout rule never fired.
**The 63-session holdout was never touched on any asset** — no strategy was
ever formed or evaluated on it.

| Gate | SOXL | QQQ | NVDA |
|---|---|---|---|
| A: fidelity + edge-stability (per-op) | 12/38 combos | 14/38 | 15/38 |
| B: beats raw-lag control | 1/152 (O8b·rv h5) | **0/152** | **4/152 (O8b·rv h=5/10/30/60)** |
| C: surrogates | survives 4/4 | — | survives 4/4 |
| C: economic (PSR>0.95, 1.5x costs) | no tradeable survivor | nothing to trade | no tradeable survivor |
| E: vol-timing (A3, 1.5x costs) | **FAIL** (Sharpe −3.6 vs −2.2) | n/a (no survivor) | **FAIL** (Sharpe −3.1 vs −2.9) |
| D: holdout | not spent | not spent | not spent |

## Exp A — fit fidelity + edge stability (Gate A)

Grid: F1 spline rho {0.05..1}, F2 Fourier k {4..64}, F3 wavelet m {16..256},
F4 Savitzky-Golay w {31..241} x W in {60, 240}; 38 evaluable combos per asset.

- Retention >= 0.97: 15-16 combos per asset; best W=240 fits reach retention
  1.0000 (F3 m=256 clipped to 241 — near-interpolating).
- Edge stability (window endpoint nudged +/-1, +/-2 bars; reading position
  fixed at t): **O6 (total variation) and O7 (total curvature) are stable
  everywhere (S ~ 0.01-0.06)**. O8a/O8b are unstable at most knobs
  (S ~ 0.4-3.9); O10/O11 mostly unstable or degenerate.
- Under v1.1 (all-operator rule) 0/38 combos passed → **Amendment A2** made
  Gate A per-operator (SPEC §2.3 wording; see protocol amendment log).
- Gate-A survivors entering Exp B (W=240): O6/O7 at F1_knob1.0, F2_knob64,
  F3_knob256; plus **O8b at F3_W240_knob256** (S=0.004 but only n=27
  measurable pairs — "stable but sparse", flagged at audit time).

## Exp B — predictive value (Gate B)

Per cell: ridge walk-forward (embargo=h) vs raw-240-lag ridge control; pass =
gain >= 0.005 AND DM p < 0.01 AND BH-FDR 5%. 152 tests per asset.

**Return target: 0 passes anywhere.** Best return-target gains (~0.26-0.29 at
h=10, NVDA) are *identical across all operators* with DM p ~ 0.5 — a structural
artifact: the 240-lag raw ridge control overfits returns, so even a constant
prediction beats it by ~27%. The DM test (which compares loss series, not
ratios) correctly rejected every one. **No operator carries directional
information beyond a mean forecast.**

**RV target: O8b on F3_W240_knob256 passes on SOXL (h=5) and NVDA
(h=5/10/30/60, gains 0.85-0.88, DM p <= 3.3e-6); fails on QQQ (the clean
negative asset).** O8b = "bars until the extrapolated parabola turns, within
the horizon" — finite at only ~17-19% of decision bars (SOXL median 1.0 bar,
NVDA median 0.1 bar). The 90% NaN pattern is itself causal (observable at t),
plausibly a high-curvature regime detector.

## Exp C — surrogate battery (pre-registered arbiter)

Phase-randomized returns, block bootstrap, row shuffle (3 draws each), full
rebuild of fits + walk-forward on surrogate data. Real must beat **best**
surrogate at >= 3/4 tested horizons.

| Asset | real gain (h=5/10/30/60) | best surrogate | verdict |
|---|---|---|---|
| SOXL | 0.78 / 0.78 / 0.80 / 0.78 | 0.020-0.034 | **survives 4/4** |
| NVDA | 0.86 / 0.87 / 0.88 / 0.85 | <= 0.03 | **survives 4/4** |

The surrogate ceiling (~0.03) calibrates the machinery: the weak-control
inflation cannot manufacture gains of 0.8. The RV edge is real on both assets
where Gate B found it.

## Exp D — economic conversion

Both assets: "survivors exist but none on the return target" → Gate C economic
FAIL, Gate D not evaluated. Holdout intact everywhere.

## Exp E — Amendment A3: volatility timing (the RV edge, converted)

The one legitimate way to trade the survivor: scale exposure by predicted
forward vol, `min(0.20 / σ̂, 1)`, EWMA fallback where O8b is NaN, hysteresis
0.25, session-end flat, vs the unchanged vol-targeted hold. Frozen in the
protocol (A3) at commit `052c64a` before running; horizon = Gate-B-pass horizon
with max Exp C real gain (SOXL h=5, NVDA h=30).

| Asset | strategy Sharpe (1.5x) | baseline Sharpe | turnover/day | Gate C-E |
|---|---|---|---|---|
| SOXL | −4.9 | −2.2 | 9.7 vs 5.5 | **FAIL** |
| NVDA | −4.2 | −2.9 | 6.9 vs 6.3 | **FAIL** |

A statistically real RV forecast (survival 4/4 on both) converts to **negative
economic value** under the frozen sizing rules. Diagnosis (observation, not a
new test): the strategy trades 1.75x the baseline's turnover on SOXL with mean
scale 0.39 — the hysteresis band makes the pred/EWMA fallback switch churn, and
dodging predicted-variance bursts forfeits intraday drift. Note both baselines
are themselves Sharpe-negative in this window (390-bar flattening + 2.5 bps on
a 20%-vol-targeted 3x ETF); the gate is relative, and the strategy is
relatively worse. Holdout never touched; the runner enforces the one-shot rule
even if re-run.

## Validity threats (documented, none change the verdict)

1. **Weak control on both targets.** log-RV: control worse than a naive mean
   forecast (-0.3%; smearing correction collapses predictions to a band around
   the mean). Returns: control overfits (-27% vs mean). Gate B's gain *levels*
   are inflated; the DM p and the surrogate ceiling are the trustworthy
   signals, and they agree.
2. **O6/O7 ridge on RV blew up** (MSE 1e-4 vs target variance 1e-8 —
   unstandardized curvature-sum features). All such rows failed Gate B —
   conservative direction, but those tests were uninformative.
3. **O8b sparsity**: ~80% NaN coverage means the RV win partly reflects a
   binary "turning point exists" regime signal; Exp C's shuffle preserves the
   NaN mechanism, so survival is not a selection artifact.
4. **A2 was decided after seeing Gate A failures** — but before any predictive
   test ran, thresholds/nudges/operator library were unchanged, and the
   amendment is recorded in the protocol log.

## Leads (not run — would need new pre-registration)

- ~~Amendment A3 candidate: volatility timing~~ — **run, failed** (Exp E above).
  Any re-attempt (e.g., hysteresis on the *signal* not the scale, cost-aware
  deadband, or trading the finite-flag alone) is a new hypothesis, not A3.
- Fix the control (standardized features, tuned ridge, or a mean-forecast
  floor) and re-run Gate B for cleaner gain accounting.
- O8b mechanism check: does the finite-flag carry the RV signal, the value,
  or both?

## Reproduction

```bash
cd price_curve_lab
../venv/bin/python -m experiments.expA_fidelity SOXL   # ~20 s
../venv/bin/python -m experiments.expB_operators SOXL  # ~4 min
../venv/bin/python -m experiments.expC_surrogates SOXL # ~1 min per survivor cell
../venv/bin/python -m experiments.expD_economic SOXL   # instant unless a return cell survived
../venv/bin/python -m experiments.expE_volatility_timing SOXL  # ~2 min; refuses to re-spend a holdout
# tests: ../venv/bin/python tests/test_causality.py && tests/test_experiment_plumbing.py
```
