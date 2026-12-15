# SPEC — Approximation-Function Program ("curve-first price modeling")

Status: IMPLEMENTED. Code lives in `pcl_config.py`, `pcl_eval.py`, `curves/`,
`experiments/`, `tests/`; `protocol.md` (Phase 0) is the frozen decision log and
wins over the code on any conflict. Phases 3-6 (Exp A-D on real data) are still
to be run.

---

## 1. Objective and hypothesis

Build, for a given price series, a function **f** that approximates the data as
closely as possible — an *interpolating / reconstructing* function, not a
regression line: it must track the candles nearly point-for-point, with a
quantified fidelity guarantee (§3).

Then: apply a pre-registered library of mathematical operations to **f**
(derivatives, extrapolation, arc length, turning points, ...) and test which,
if any, give a genuine predictive edge for price at t+x.

**H1.** A near-interpolating causal fit of past prices exposes clean
differential-geometry features (velocity, curvature, turning-point timing,
self-extrapolation) that predict forward returns/RV beyond standard baselines.

**H0 (working null, from the Doppler program).** Every such feature is a
smoothed re-parameterization of momentum/volatility. The program must actively
try to prove this and report it if true.

---

## 2. The two traps - and the asymmetry you cannot remove

### 2.1 Trap 1: Look-ahead - avoidable, and we avoid it completely

Look-ahead depends **only on which bars enter the fit**, not on how the fitted
function behaves internally. If at time *t* the fit **f_t** uses only bars <= t,
then *any* function of that fit - value, derivatives, roots, extrapolation at
t+x - is causal, even though the spline solution couples all window points and
f_t(t+120) is a projection of purely past information.

| Practice | Causal? |
|---|---|
| Fit on trailing window [t-W, t], evaluate at t or beyond | YES |
| Fit on centered window [t-W/2, t+W/2] (what most smoothers do) | LEAKS |
| Fit once on the full series, then "read off" f at historical t | LEAKS - the single most common mistake in this genre |
| Choose the smoothness knob by looking at how well f predicted later data | LEAKS through **validation**, not the fit |

Hard rules: every fit is on a trailing window; walk-forward refitting only;
and an empirical **future-shuffle invariance test** on every operator -
perturbing bars after t must leave every feature at t bit-identical.

### 2.2 Trap 2: Fidelity vs. information

Perfect interpolation of 1-min closes *is* the data. The only thing a fit can
add is smoothness where data is rough - so the real object of study is the
**smoothness/bandwidth choice**, itself a parameter subject to walk-forward
validation, not a free lunch.

### 2.3 The asymmetry you cannot remove: the fit is weakest exactly where we need it

This is **not** a leakage problem (nothing from the future enters) - it is an
**accuracy** problem: f_t is pinned down by data on its left and unconstrained
on its right, so reconstruction error is largest at the trailing edge t.
Per family:

- **Splines** - no right-hand anchor; natural splines wiggle in the last
  segment and endpoint derivatives are high-variance.
- **Fourier partial sums** - window endpoints are a wrap-around discontinuity
  that corrupts reconstruction near t; tapers mitigate but destroy fidelity.
- **Wavelets** - trailing-edge boundary artifacts are the classic DWT failure mode.
- **Local polynomials** - stable at the edge only because low-order: they
  trade fidelity for edge stability.

Every family therefore faces a genuine **fidelity-across-window vs.
stability-at-the-edge** tradeoff. This tradeoff - not "can we fit closely"
(yes, trivially) - is the true scientific object of the program: *does shape
information in a close past fit survive boundary noise at t long enough to
matter?* O5 (self-extrapolation) and O8b (extrapolated turning point) both
require trusting the fit precisely where it is weakest; that is what makes
them the make-or-break operators.

**Edge-stability diagnostic (measured before any predictive testing, Phase 1):**
for each family and knob, compute the sensitivity of the feature vector at t
to nudging the window endpoint by +/-1 and +/-2 bars:
`S = mean |feat(t; window ends at t) - feat(t; window ends at t +/- k)| / |feat|`.
A family whose O5/O8 features have S above a pre-registered threshold
(frozen in `protocol.md`) is declared **edge-unstable** and its operators are
reported but excluded from Gate B - a feature that changes when nothing new
happened cannot be an edge.


---

## 3. Fidelity layer — candidate function families

Fit to log-price y on a causal rolling window of W ∈ {60, 240} bars (protocol
v1.1 Amendment A1 removed W = 960/2400: no 390-bar session can contain them):

| # | Family | Fidelity knob | Notes |
|---|--------|--------------|-------|
| F1 | Natural cubic spline through subsampled knots | knot density ρ | true interpolation at ρ=1 |
| F2 | Fourier partial sum (keep lowest k of W/2 harmonics) | k | band-limited near-exact reconstruction |
| F3 | Wavelet reconstruction, keep top-m coefficients by magnitude | m | adaptive resolution; PyWavelets available |
| F4 | Local polynomial (Savitzky–Golay / LOESS) | bandwidth | cheap baseline of the family |
| F5 | GP interpolation, Matérn kernel | length-scale | only if F1–F4 show promise (costly) |

**Fidelity metrics (diagnostics only, never alpha evidence):**
- L2: fraction of within-window variance retained (pre-registered target ≥ 97%)
- L∞: max |f_t(t') − y_t'| over past window (the "as close as possible" number)
- residual whiteness (lag-1 autocorrelation of y − f)
- **edge-stability score S** per §2.3 — reported alongside every fidelity number;
  a family may not claim fidelity without stating how unstable its edge is
- runtime per fit (must support the walk-forward grid)

---

## 4. Operator library (the experiment itself)

### 4.1 The linear-span theorem (read this before interpreting any result)

Many operators are **linear functionals of the past window**: f_t(t), f′(t),
f″(t), jerk, Fourier coefficients, and self-extrapolation f_t(t+x) are all
weighted sums of past prices. The raw-lag control (§5) is a linear model on
lagged returns — it **spans every linear functional of the window by
construction**. Therefore these operators are *provably unable* to beat the
control; they are re-parameterizations that add at most regularization
structure. Consequences:

- **Linear operators are diagnostics, not claims.** They are reported (what
  weights does the geometry put on lags? does the fitted basis regularize
  better than raw lags at equal n_features?) but are **barred from Gate B**.
- **Gate B candidates are only the genuinely nonlinear operators:** O6, O7,
  O8a/O8b, O10, O11. This sharpens the program's claim: *geometry pays only
  where it is nonlinear.*

### 4.2 Operators

All operators act on the causal fit **f_t** only:

| # | Operator | Linearity | Role |
|---|----------|-----------|------|
| O1 | f_t(t) level; O1′ f_t(t) − y_t (interpolation residual = "surprise") | linear | diagnostic |
| O2 | f′(t) velocity | linear | diagnostic |
| O3 | f″(t) curvature | linear | diagnostic |
| O4 | f‴(t) jerk | linear | diagnostic |
| O5 | Self-extrapolation f_t(t+x) | linear | flagship **diagnostic** (span-dominated; a "win" here means the control was underfit, nothing more) |
| O6 | arc length ∫\|f′\| over window | **nonlinear** | Gate B candidate |
| O7 | curvature integral ∫\|f″\| | **nonlinear** | Gate B candidate |
| O8a | time since last local extremum of f′ inside the past window | **nonlinear** | Gate B candidate (backward turning point) |
| O8b | extrapolated future root of f′ beyond t (predicted turning point) | **nonlinear** | Gate B candidate — the novel claim: *when* will it turn |
| O9 | low Fourier coefficients of f_t → vector input | linear | diagnostic |
| O10 | phase of analytic signal of f′ | **nonlinear** | Gate B candidate; surrogate-test mandatory (Doppler lesson) |
| O11 | f evaluated on warped (trade-count) time | **nonlinear** (data-dependent time change) | Gate B candidate |

Each operator → standardized feature(s) → two predictors (Ridge; GBM for
coefficient-vector inputs; GBM hyperparameters pinned: HistGradientBoosting,
max_iter=300, lr=0.06, min_samples_leaf=200, seeded) → targets: forward
return r(t,x) = y_{t+x} − y_t and forward RV (within-session only, §6).

---

## 5. Baselines — the bar is not zero

1. Zero / random walk
2. Matched-window momentum (past return over same W)
3. EWMA (vol target), HAR-RV (RV target)
4. **Raw-lag control (the crux):** Ridge/GBM on raw lagged returns over the
   same window, no function layer. By the linear-span theorem (§4.1) this
   control dominates every linear operator, so **the function layer can only
   earn its existence through the nonlinear operators** (O6–O8b, O10, O11).
   The control's hyperparameters get the same tuning budget as any model
   (an underfit control is a bug, not a feature).

---

## 6. Validation protocol (reuse `doppler_test/doppler/` machinery)

**Self-containment note (deliberate decision):** this lab imports `data`,
`validation`, `metrics`, `surrogates`, `volmodels`, `report` from the sibling
`doppler_test/doppler/` package — same battle-tested, bug-fixed code. All
outputs are written to `price_curve_lab/results/`; the Doppler package is
treated as a read-only library.

- **Walk-forward**, expanding: first_train 6 months, 3-month test blocks,
  embargo = x. Horizons x ∈ {5, 10, 30, 60, 120} min. Walk-forward **stops
  3 months before the end of the sample** — the final 3 months are the
  untouched Gate D holdout and appear in no fit, no tuning, no diagnostic.
- **Assets (decided):** SOXL primary, QQQ cross-check (both-asset rule for
  headline claims), NVDA as a third robustness asset — run through the full
  Gate B–D battery, reported separately, not required by headline rules.
- **Knob & hyperparameter selection:** every fidelity knob (ρ, k, m,
  bandwidth) and model hyperparameter (Ridge α, GBM settings) is selected on
  training data only — inner split = last 20% of the current train fold,
  criterion = target MSE on the inner split. Test-fold data is never used
  for any selection at any phase.
- **Targets:** r(t,x) and forward RV are defined **within session only**;
  any target crossing a session break is NaN and dropped (same rule as the
  Doppler `rv()` implementation).
- **Wavelet boundary mode (pre-registered):** `pywt.wavedec` with
  `mode='periodization'`, level J = floor(log2(W)) − 2; top-m coefficient
  selection by magnitude within the window (a causal, within-window
  operation). No other boundary handling variants are tested.
- **Compute / stride policy:** fits and features are computed every bar for
  W ≤ 240; every 5 bars for W = 960; every 15 bars for W = 2400. Between
  computed points, features are forward-filled from the most recent computed
  point (causal; no interpolation using future computed points). Gate A
  runtime budget: the full fidelity grid ≤ 4 h per asset on this machine;
  families that miss it are dropped, not silently downsampled further.
- **Randomness policy:** all surrogate draws and stochastic models use
  `np.random.default_rng` with the default seed 20261127; the exact seed is
  recorded in every result JSON. Surrogate batteries use 3 draws per
  surrogate type unless protocol.md raises it.
- **DM tests**, Bonferroni α = 0.01 per horizon; **dual-loss rule** — a gain
  must hold in MSE *and* (QLIKE for RV / MAE for returns). No single-metric
  wins accepted (Doppler Gate-3 lesson).
- **Surrogate battery mandatory before any claim:** phase-randomized returns,
  block-bootstrap (390), shuffled features; real gain must exceed the best
  surrogate at ≥ 3/5 horizons (Doppler Gate-4/7 lesson).
- **Multiple-testing budget:** the full grid is ~11 operators × 4 families ×
  2 predictors ≈ 90 tests. Pre-register the entire grid; apply Benjamini–
  Hochberg FDR 5% across the grid *in addition to* per-test DM.
- **Effect-size floor:** ≥ 0.5% R² gain over the raw-lag control at some
  horizon, or the result is declared "statistical, not economic" regardless
  of p-value.

---

## 7. Gates

- **Gate A — Fidelity (engineering).** ≥ 1 family reaches ≥ 97% variance
  retention causally, at runtime supporting the full walk-forward grid, **and**
  passes the §2.3 edge-stability threshold on its O5/O8 features (edge-unstable
  families are reported but may not enter Gate B).
- **Gate B — Information.** ≥ 1 **nonlinear (§4.1)** operator beats the
  **raw-lag control** at ≥ 3/5 horizons after BH-FDR, on both assets,
  surviving surrogates, above the effect-size floor. Linear operators cannot
  pass Gate B by construction, whatever their numbers show.
- **Gate C — Economic.** Signal → vol-targeted strategy (20% ann. vol),
  costs 2 bps + 0.5 bps slippage. **Turnover design pre-registered** (hysteresis
  band or rebalance-on-change; expected turnover ≤ 2/day) — Doppler Gate-6
  lesson: gross Sharpe must exceed projected cost drag by ≥ 2× before trading
  at 1-min cadence is even attempted. Pass = PSR > 0.95 at 1.5× costs vs
  vol-targeted hold.
- **Gate D — Holdout.** Final 3 months of data, excluded from all
  walk-forward blocks, tuning, and diagnostics (§6 rule); evaluated exactly
  once at the end, result recorded as-is either way.

---

## 8. Phases

| Phase | Deliverable | Gate |
|-------|-------------|------|
| 0 | `protocol.md` — freeze every choice above (window sizes, grid, floors) | — |
| 1 | `curves/fitting.py` + fidelity diagnostics report (no predictive testing) | A |
| 2 | `curves/operators.py` + causality unit tests (synthetic known-truth series; future-shuffle invariance) | — |
| 3 | `experiments/expB_operators.py` — predictive grid, DM + BH-FDR | B |
| 4 | `experiments/expC_surrogates.py` — surrogate battery on every Gate-B survivor | B′ |
| 5 | `experiments/expD_economic.py` — strategy, costs, PSR, holdout | C, D |
| 6 | `report.md` — honest ladder, artifacts documented either way | — |

Planned layout:

```
price_curve_lab/
  SPEC.md            (this file)
  protocol.md        (Phase 0)
  curves/            fitting.py, operators.py, tests/
  experiments/       expA_fidelity.py ... expD_economic.py
  results/
  report.md
```

---

## 9. Honest priors (written before any run)

- By the linear-span theorem (§4.1), O1–O5 and O9 are *mathematically*
  absorbed by the raw-lag control; their diagnostics are expected to confirm
  this. Any visible gap there indicates an implementation bug or an underfit
  control, not signal.
- The program lives or dies on the nonlinear five: O6, O7, O8a/O8b, O10, O11.
  Of these, O8b (extrapolated turning point) is the only genuinely novel
  claim; O10 must be read against the Doppler surrogate failure (phase gains
  reproduced on shuffled data); O6/O7 are volatility proxies in disguise and
  will likely be absorbed by the EWMA/HAR baselines.
- Prior probability of Gate C passing: **low (~10%)**, given the Doppler
  program's results and 1-min market efficiency. A clean negative with the
  fidelity artifacts documented is a success outcome for this program.
