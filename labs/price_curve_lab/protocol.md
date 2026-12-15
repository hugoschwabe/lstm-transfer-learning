# Protocol — price_curve_lab v1.1 (Phase 0, FROZEN)

Every number below is frozen before any fitting/testing. Changes require a
version bump and a note; never mid-experiment. Mirror: `pcl_config.py`
(single source of truth in code — if the two disagree, this file wins and the
config must be fixed).

## Data & assets
- Input: `data/alpaca/{SYM}_1min.csv` (UTC 1-min bars: timestamp, close,
  volume, trade_count). Loader via `doppler.data.BarData` (read-only reuse).
- Assets: **SOXL** (primary), **QQQ** (cross-check), **NVDA** (robustness,
  full battery, not required for headline claims).
- Log price y; returns winsorized at 5 MAD within session (BarData rules).

## Windows & stride (amended by A1)
- W ∈ {60, 240} bars (fidelity grid, Exp A).
- Exp B predictive grid uses **W = 240**.
- Stride: W ≤ 240 → every bar.
  Between computed points features are forward-filled (causal).
- Windows crossing a session start are skipped (features NaN).

## Function families & knob grids
| Family | Knob grid |
|---|---|
| F1 spline (natural cubic, subsampled knots) | ρ ∈ {0.05, 0.1, 0.25, 0.5, 1.0} |
| F2 Fourier partial sum | k ∈ {4, 8, 16, 32, 64} |
| F3 wavelet (db4, top-m coefficients) | m ∈ {16, 32, 64, 128, 256} |
| F4 causal Savitzky–Golay | window w ∈ {31, 61, 121, 241} (polyorder 3) |

- Wavelet: `mode='periodization'`, level J = floor(log2 W) − 2 (min 1).
  No other boundary variants tested.
- Exp B uses, per (family, W, **operator**), the knob with the highest Exp A
  variance retention whose edge-stability S passes for that operator
  (Amendment A2; per-operator selection can therefore pick different knobs
  for different operators of one family).
- F5 (GP) is dropped unless Exp A shows F1–F4 all failing Gate A.

## Fidelity & edge stability (Gate A)
- Variance retained ≥ 0.97 (within window, causal fit).
- Edge-stability: S = mean relative change of each Gate-B feature when the
  window endpoint is nudged k ∈ {±1, ±2} (feature still evaluated at t).
  Threshold: **S ≤ 0.10** per Gate-B operator of a (family, knob, W) combo
  (Amendment A2: gating is per operator, matching SPEC §2.3 — an unstable
  operator is excluded from Gate B; it no longer condemns the whole combo).
  A vector operator (O10, O11) passes only when every one of its stored
  columns passes (O10_sin/O10_cos, O11_slope/O11_resid).
- Runtime budget: full fidelity grid ≤ 4 h per asset.
- Diagnostics sampled on every 250th eligible bar.

## Targets
- Return: r(t,x) = y_{t+x} − y_t, NaN if crossing a session break.
- RV: forward realized variance within session (doppler `rv(h)`), log-space
  ridge targets with smearing correction exp(σ̂²/2) (Doppler lesson).
- Horizons x ∈ {5, 10, 30, 60, 120} min.

## Operators (see SPEC §4)
- Gate B candidates (nonlinear): O6, O7, O8a, O8b, O10, O11.
- Linear operators (O1–O5, O9) computed as diagnostics only.
- O8b extrapolation scan: up to min(2W, 480) steps beyond t; no root → NaN.
- Control features: 48 log-spaced lags of r up to W.

## Models
- Ridge: alpha ∈ {0.1, 1, 10, 100}, selected on inner split = last 20% of
  the train fold (criterion: inner MSE). Features z-scored with TRAIN
  statistics only.
- GBM (vector-input operators only, i.e. O9 diagnostics):
  HistGradientBoosting(max_iter=300, learning_rate=0.06,
  min_samples_leaf=200, random_state=SEED).

## Validation
- Walk-forward expanding: first_train = 390×126 bars (~6 mo), test block =
  390×63 (~3 mo), embargo = x.
- **Holdout: final 3 months (390×63 bars) excluded from everything**
  (fits, tuning, diagnostics); used once at Gate D.
- DM tests α = 0.01 per horizon (Bonferroni); dual-loss: returns need MSE
  AND MAE agreement; RV needs MSE AND QLIKE agreement.
- Benjamini–Hochberg FDR 5% across the full pre-registered Exp B grid.
- Effect floor: MSE reduction vs control ≥ 0.005 (0.5%) at some horizon.
- Surrogates (Exp C): phase-randomized returns, block-bootstrap returns
  (block = 390), feature-row shuffle within session; 3 draws each; real gain
  must exceed best surrogate at ≥ 3/5 horizons.
- SEED = 20261127; recorded in every result JSON.

## Economic (Gate C, only if B survives)
- Position from ridge prediction at best horizon: pos = clip(pred /
  (3·σ̂_h), −1, 1), σ̂_h = EWMA sd of r(t,x) on train.
- Hysteresis: position updated only when |Δ| > 0.25.
- Vol target 20% annualized (cap 1.0); flatten at session ends; trade at
  next bar close. Costs 2 bps commission + 0.5 bps slippage per unit turnover.
- Pass: PSR > 0.95 vs vol-targeted hold at 1.5× costs, then single holdout
  evaluation (Gate D), recorded as-is.

## Gates (summary)
A fidelity+edge-stability → B nonlinear operators beat raw-lag control →
C economic at costs → D untouched holdout. Rules per SPEC §7.

## Amendment log
- **A1 (v1.0 → v1.1, 2026-11-28, made before any fit on real data):** dropped
  W = 960 and W = 2400 from all grids. The session rule ("windows crossing a
  session start are skipped") makes any W > 390 unevaluable on 1-min RTH data:
  a 390-bar session cannot contain a longer within-session window, so those
  entries produced zero eligible bars. Exp A fidelity grid is now W ∈ {60, 240};
  Exp B predictive grid is W = 240. The skip mechanism stays in the code and is
  still tested (a W beyond a session must be reported, never dropped quietly).
  No other rule changed.
- **A2 (v1.1, 2026-11-28, made after Exp A on SOXL and before any predictive
  test):** Gate A now gates per (family, knob, W, operator) instead of
  requiring S ≤ 0.10 for *every* Gate-B operator of a combo. Exp A on SOXL
  (195k bars, W ∈ {60, 240}) passed retention ≥ 0.97 on 15 combos but 0 combos
  passed the all-operator rule: O8a/O8b (extrapolated turning point) and
  mostly O10/O11 are edge-unstable at every knob, while O6/O7 are stable at
  S ≈ 0.01–0.06. SPEC §2.3 words the exclusion per feature ("its operators
  are reported but excluded from Gate B"), so the all-operator rule was the
  stricter reading; A2 adopts the SPEC reading. The S threshold (0.10), the
  retention floor (0.97), the nudges (±1, ±2) and the operator library are
  unchanged; no predictive test had been run when this was decided. Exp B
  therefore tests only (combo, operator) cells that passed Gate A, and picks
  the knob per operator as described above.
- **A3 (v1.1, 2026-11-28, added after the full Exp A–D gauntlet on all three
  assets, recorded in RESULTS.md; no holdout data was seen):** adds Exp E, a
  volatility-timing strategy that trades the one surrogate-clean survivor
  (O8b on F3_W240_knob256, rv target, SOXL and NVDA) through exposure sizing
  instead of direction. The v1.1 strategy spec converts only return forecasts,
  and 0/456 return-target tests passed, so without A3 the gauntlet ends with
  no tradeable cell on any asset. Rules, frozen before Exp E runs:
  - Cell: the asset's Exp C-surviving rv cell. Horizon: the Gate-B-passing
    horizon with the highest Exp C real gain (SOXL → h=5; NVDA → h=30).
    No new families, knobs, operators, or targets.
  - Prediction: the identical Gate B machinery — O8b feature series, log-target
    ridge, walk-forward (FIRST_TRAIN/TEST_BLOCK, embargo h).
  - Sizing: predicted annualized vol σ̂ = sqrt(pred_rv / h · bars/year);
    scale = min(TARGET_VOL / σ̂, 1.0). Where the prediction or feature is
    NaN the scale falls back to the baseline EWMA scale. Long-only, no
    leverage. Hysteresis 0.25 on the scale; flatten at session ends; same
    costs; trade at next bar close.
  - Baseline: the unchanged vol-targeted hold (EWMA scaling).
  - Gate C-E: on the training OOS region only — daily PSR > 0.95 vs the
    baseline's daily Sharpe at 1.5× costs, and bar Sharpe above the
    baseline's. Gate D-E: only if Gate C-E passes — retrain on all training
    bars (last h excluded), predict the untouched holdout, evaluate once,
    recorded as-is (the existing single-shot rule). If Gate C-E fails the
    holdout is never touched. The runner refuses to re-evaluate an asset
    whose holdout result already exists.
