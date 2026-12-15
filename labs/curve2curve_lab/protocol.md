# Protocol — curve2curve_lab v1.0 (Phase 0)

Status: DRAFT — pending user review. Becomes FROZEN at the commit that
approves it; wins over code and over SPEC.md on any conflict. Amendments only
via the dated log at the bottom (decision + date + what was known at the
time), same discipline as price_curve_lab.

Lessons imported from price_curve_lab *before* any run here (not amendments):
W>390 grids are unevaluable on 1-min RTH data (their A1); stability gating is
per-feature, not per-combo (their A2); gain numbers vs a weak control are
meaningless — baselines here are the M0 ladder and the effect floor is vs the
*best* baseline; the most-faithful knobs (retention ≈ 1.0) are
near-interpolating and their edge features are noise — knob choice therefore
prefers stability over retention (§4).

## 1. Data & assets (SPEC §4)

- `data/alpaca/{SOXL,QQQ}_1min.csv` — headline pair (both-asset rule).
  `data/alpaca/NVDA_1min.csv` — exploratory third; never supports a headline
  claim alone.
- Loader (self-contained `src/data.py`): validate monotonic UTC 1-min
  timestamps; session id increments on any gap ≥ 5 min; log-price `y`;
  bar returns winsorized at 5 MAD within session.
- Sample: ~500 sessions (390 bars each) from 2024-04-26.
- Windows straddling a session start are skipped (never zero-padded).

## 2. Windows & stride

- W ∈ {60, 240} bars (390-bar sessions make SPEC's 960/2400 unevaluable —
  the price_curve_lab A1 lesson, applied pre-run).
- Feature fits: stride 1 bar (every decision time) in Exp B onward;
  Exp A diagnostics may subsample stride 1000 for S estimates.

## 3. Families & knob grids (SPEC §5)

| F | family | knob grid |
|---|--------|-----------|
| F1 | natural cubic spline, subsampled knots | ρ ∈ {0.05, 0.1, 0.25, 0.5, 1.0} |
| F2 | Fourier partial sum | k ∈ {4, 8, 16, 32, 64} |
| F3 | wavelet top-m by magnitude | m ∈ {16, 32, 64, 128, 256}, clipped to ≤ W−1 |
| F4 | Savitzky–Golay, poly 3 | w ∈ {31, 61, 121, 241}, clipped to ≤ W−1 (odd) |

## 4. Gate A — fidelity & edge stability

- Retention (variance explained by fit) ≥ 0.97, else combo fails.
- Edge stability, per **coefficient** (not per combo): the fixed-length W
  window is shifted by ±1, ±2 bars (sliding, not stretching: the coefficient
  basis is defined for exactly W bars, so stretching would change the basis
  itself — the shift measures how coefficients react as the trailing edge
  advances or retreats);
  `S_j = mean|c_j(t) − c_j(t±k)| / std(c_j)` over sampled bars;
  coefficient stable iff S_j ≤ 0.10.
- **Knob choice per (family, W):** among retention-passing knobs, maximize
  (fraction of stable coefficients, then retention). The winning knob is used
  for BOTH the causal feature fit and the oracle target (SPEC §7).
- A (family, W) enters Gate B iff retention ≥ 0.97 AND stable-fraction ≥ 0.5.
- Runtime budget: full Exp A grid < 1 h wall clock; exceed → subsample
  diagnostics only, never the predictive grid.

## 5. Feature / target builders (the firewall, SPEC §2–3)

- **Feature builder** reads `[t−W, t]` only: the stable coefficients of the
  causal fit (§4 knob). Raw endpoint derivatives f′(t), f″(t) are forbidden as
  features. Window-integrated quantities (∫|f′|, ∫|f″| over the window) are
  allowed inputs and also gated by the same S ≤ 0.10 rule.
- **Target builder** reads `[t−W, t+x]` only: oracle fit (same family+knob),
  future segment = the oracle curve sampled at **16 equispaced points on
  (t, t+x]**. These 16 values are the prediction target for every model.
- Unit tests, both directions: (a) future-shuffle invariance — perturb every
  bar > t, every feature at t must be bit-identical; (b) the target builder is
  never called from the feature path (import-level separation in `src/`).

## 6. Models (SPEC §6, frozen)

- **M0a** persistence: flat at y(t). **M0b** trend: y(t) + f′(t)·s.
  **M0c** self-extrapolation: f_t(t+s). (Baselines may use the unstable
  endpoint slope — they are reference strategies, not feature claims.)
- **M1** ridge: stable feature vector → 16 target samples; α ∈
  {1e-2, 1e-1, 1, 10, 100, 1000} tuned on train portion only, per block.
- **M2** Kalman filter over the coefficient state (random-walk dynamics,
  observation noise from fit residuals); emits mean + variance of the 16
  samples. Advances to M3 only if M2 beats M1 at ≥ 1 (asset, horizon).
- **M3** GRU, ≤ 100k params, dropout 0.2, weight decay 1e-4, early stop on
  walk-forward train-loss plateau; **L1 (median) head**, multi-horizon.
  Runs only if M2 beat M1 somewhere.
- Forbidden (SPEC §6): transformers/deep CNNs, single-horizon models.

## 7. Validation & statistics (SPEC §8)

- Walk-forward expanding: FIRST_TRAIN = 390·126 (6 mo), TEST_BLOCK = 390·63
  (3 mo), embargo = x. Models and knobs refit per block; test never informs.
- Holdout: final 390·63 bars, evaluated exactly once, ever (§9 Gate D).
- Gain: `gain_x = 1 − err(model, oracle curve) / err(persistence, oracle)`.
- Dual loss: L2 = MSE over the 16 samples; L∞ = max deviation over them.
  Both must pass every threshold.
- DM test on per-bar squared errors vs **best M0 baseline**, α = 0.01
  (Bonferroni per horizon); BH-FDR 5% across the full pre-registered grid
  (2 assets × families × W × models × 5 horizons).
- Effect floor: gain ≥ 0.5% vs best of {M0b, M0c} at some horizon, else
  labeled "statistical, not economic".
- Horizons x ∈ {5, 10, 30, 60, 120} min.
- Known property (synthetic-truth test, 2026-11-29): positive oracle gain
  alone is NOT evidence of tradable information — on a pure random walk the
  oracle curve is still smooth and predictable from the current fit (gain
  ≈ 0.7 vs best M0 observed), because the target is a smoothing of the data
  itself. Gates B and C establish recoverability and non-artifact only;
  Gate D economics separates recovery from tradable information.

## 8. Gates

- **A** (§4 rules). **B**: ≥ 1 model beats best M0 at ≥ 3/5 horizons on
  BOTH SOXL and QQQ, dual-loss + DM + BH-FDR, effect floor cleared, AND
  surrogate battery beaten (phase-randomized |FFT| preserved, block-bootstrap
  1-session blocks, feature-row shuffle within session; 3 draws each; real
  gain > best surrogate at ≥ 3/5 horizons).
- **C** (only if B): position = clip((pred endpoint − y(t)) / (3·σ̂_x), −1, 1),
  σ̂_x = EWMA sd of returns × √x; hysteresis 0.25; vol target 20% ann (cap 1);
  flatten at session ends; costs 2 + 0.5 bps per unit turnover. Turnover is
  reported; SPEC's ≤ 2 trades/day is a design expectation, not a gate.
  Pass: PSR > 0.95 vs vol-targeted hold at 1.5× costs, on the training
  portion only.
- **D** (only if C): the untouched holdout, once. Runner refuses to re-run an
  asset whose holdout result exists.

## 9. Pre-registered grid (what BH-FDR counts)

Families {F1..F4} × W {60, 240} × Gate-A knobs (one per family/W) × models
{M1, M2, M3-if-run} × horizons {5, 10, 30, 60, 120} × assets {SOXL, QQQ}.
M0 rows are baselines, never claims. Nothing outside this grid may support a
headline claim.

## Amendment log

(none — this is the freeze draft)
