"""Frozen protocol constants — mirrors protocol.md (that file wins on conflict)."""
SEED = 20261127
ASSETS = ["SOXL", "QQQ", "NVDA"]

WINDOWS = [60, 240]                     # Exp A fidelity grid (protocol v1.1 / A1: W>390 impossible in-session)
EXPB_WINDOWS = [240]                    # Exp B predictive grid (protocol v1.1 / A1)
HORIZONS = [5, 10, 30, 60, 120]

SESSION_BARS = 390                      # US equity RTH minutes per session

def session_fits(W: int) -> bool:
    """Can a W-bar window lie inside one session at all?

    protocol.md fixes W up to 2400 bars AND requires every window to stop at a
    session start. With 390-bar sessions there is no eligible bar for W > 390,
    so those grid entries are unevaluable on this data. The experiments record
    them as skipped instead of dropping them silently.
    """
    return W <= SESSION_BARS

def stride_for(W: int) -> int:
    return 1 if W <= 240 else (5 if W == 960 else 15)

KNOBS = {
    "F1": [0.05, 0.1, 0.25, 0.5, 1.0],          # knot density rho
    "F2": [4, 8, 16, 32, 64],                    # kept harmonics k
    "F3": [16, 32, 64, 128, 256],                # kept wavelet coeffs m
    "F4": [31, 61, 121, 241],                    # SG window (polyorder 3)
}
SG_POLYORDER = 3
WAV_LEVEL = lambda W: max(1, int(W.bit_length() - 3))   # floor(log2 W) - 2

RETENTION_MIN = 0.97
EDGE_STAB_MAX = 0.10
FIDELITY_SAMPLE_STRIDE = 250
# Edge stability is the expensive diagnostic (5 fits per sampled bar), so it
# subsamples the protocol's 250-bar fidelity grid by 4. Computational choice
# only: the sampled bars are a subset of the protocol's diagnostic bars.
EDGE_STAB_SAMPLE_STRIDE = 1000
RUNTIME_BUDGET_S = 4 * 3600

FIRST_TRAIN = 390 * 126
TEST_BLOCK = 390 * 63
HOLDOUT = 390 * 63

DM_ALPHA = 0.01
FDR_LEVEL = 0.05
EFFECT_FLOOR = 0.005
SURR_DRAWS = 3
SURR_BLOCK = 390

RIDGE_ALPHAS = [0.1, 1.0, 10.0, 100.0]
N_CONTROL_LAGS = 48

O8B_MAX_STEPS = 480

COST = 0.0002 + 0.00005
TARGET_VOL = 0.20
HYSTERESIS = 0.25
BARS_PER_YEAR = 390 * 252
PSR_MIN = 0.95
