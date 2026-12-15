"""Frozen numbers — curve2curve_lab/protocol.md v1.0 is the authority.

Every constant here appears in the protocol; changing one here without an
amendment log entry is a protocol violation.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]
DATA_DIR = LAB.parent / "data" / "alpaca"
RESULTS = LAB / "results"

ASSETS_HEADLINE = ["SOXL", "QQQ"]     # both-asset rule (protocol §1)
ASSETS_EXPLORATORY = ["NVDA"]

# --- windows, horizons, sample layout (protocol §1-2, §7) -------------------
WINDOWS = [60, 240]                   # A1 lesson: 390-bar sessions
HORIZONS = [5, 10, 30, 60, 120]
BARS_PER_SESSION = 390
FIRST_TRAIN = 390 * 126               # 6 months
TEST_BLOCK = 390 * 63                 # 3 months
HOLDOUT = 390 * 63                    # final 3 months, one shot, ever
N_SAMPLES = 16                        # future segment = 16 equispaced oracle values

# --- Gate A (protocol §3-4) --------------------------------------------------
GRID: dict[str, list] = {
    "F1": [0.05, 0.1, 0.25, 0.5, 1.0],
    "F2": [4, 8, 16, 32, 64],
    "F3": [16, 32, 64, 128, 256],
    "F4": [31, 61, 121, 241],
}
RETENTION_MIN = 0.97
S_MAX = 0.10
STABLE_FRAC_MIN = 0.5
NUDGES = (1, 2)                       # window-end nudges, reading time fixed
DIAG_STRIDE = 1000                    # Exp A sampling

# --- statistics (protocol §7-8) ----------------------------------------------
DM_ALPHA = 0.01                       # Bonferroni per horizon
FDR = 0.05                            # Benjamini-Hochberg across the grid
EFFECT_FLOOR = 0.005                  # vs best of {trend, self-extrapolation}
SURR_DRAWS = 3                        # per surrogate family
SURR_MIN_WINS = 3                     # of 5 horizons

# --- models / economics (protocol §6, §8) ------------------------------------
RIDGE_ALPHAS = [1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]
M3_MAX_PARAMS = 100_000
COST = 0.0002 + 0.00005               # commission + slippage per unit turnover
TARGET_VOL = 0.20
HYSTERESIS = 0.25
PSR_MIN = 0.95
BARS_PER_YEAR = 390 * 252
EWMA_SPAN = 390


def wav_level(W: int) -> int:
    """Wavelet decomposition level for a W-bar window (protocol §3, F3).

    Matches Fitter's rule: protocol level capped so db4 coefficients are
    not all boundary effects (needs ~7*2^level + 1 bars).
    """
    return max(1, min(int(np.log2(W)) - 2, int(np.log2(max(W - 1, 2) / 7.0))))


def clip_knob(family: str, knob, W: int):
    """Protocol §3 clipping rules: m <= W-1; SG bandwidth odd and <= W-1."""
    if family == "F3":
        return min(int(knob), W - 1)
    if family == "F4":
        k = min(int(knob), W - 1)
        return k if k % 2 == 1 else k - 1
    return knob
