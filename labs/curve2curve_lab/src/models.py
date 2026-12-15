"""Model ladder M0-M3 (protocol §6).

M0  baselines from the causal fit: persistence / trend / self-extrapolation.
M1  ridge map stable-features -> 16 oracle samples; alpha per walk-forward
    block via inner tail validation; features standardized (pcl lesson:
    unstandardized curvature-scale features blow the ridge up).
M2  steady-state local-level Kalman per coefficient == adaptive EWMA with
    gain K from q/r identified off the differenced coefficient series
    (r = -autocov1, q = var(diff) - 2r); prediction = filtered state
    (random-walk propagation); unstable coefficients keep their current
    value when the curve is re-extrapolated. Causal by construction.
M3  gated stub: torch is not installed; protocol runs M3 only if M2 beat
    M1, so this raises loudly if ever reached.
"""
from __future__ import annotations

import numpy as np

from .config import FIRST_TRAIN, N_SAMPLES, RIDGE_ALPHAS, TEST_BLOCK
from .curves import Fitter, sample_positions
from .validation import walk_forward


# --- M0 -----------------------------------------------------------------------
def m0_predictions(f: Fitter, coefs: np.ndarray, y_t: float, x: int) -> dict:
    s = sample_positions(x, N_SAMPLES)
    return {
        "M0a": np.full(N_SAMPLES, y_t),
        "M0b": y_t + f.end_slope(coefs) * s,
        "M0c": f.extrap(coefs, s),
    }


# --- M1 -----------------------------------------------------------------------
def _ridge_solve(Xs: np.ndarray, Y: np.ndarray, alpha: float) -> np.ndarray:
    d = Xs.shape[1]
    A = Xs.T @ Xs + alpha * np.eye(d)
    return np.linalg.solve(A, Xs.T @ Y)


def ridge_pick(Xs: np.ndarray, Y: np.ndarray, alphas=RIDGE_ALPHAS,
               tail_frac: float = 0.2) -> np.ndarray:
    """Ridge weights; alpha chosen on the tail fraction of the rows."""
    cut = max(int(len(Xs) * (1 - tail_frac)), 100)
    best, best_a = None, alphas[len(alphas) // 2]
    for a in alphas:
        w = _ridge_solve(Xs[:cut], Y[:cut], a)
        mse = float(np.mean((Xs[cut:] @ w - Y[cut:])**2)) if len(Xs) > cut else np.nan
        if np.isfinite(mse) and (best is None or mse < best):
            best, best_a = mse, a
    return _ridge_solve(Xs, Y, best_a)


def m1_walk(X: np.ndarray, T: np.ndarray, n_eval: int, h: int) -> np.ndarray:
    """Walk-forward ridge predictions of the 16 samples (n_eval, N_SAMPLES)."""
    pred = np.full((n_eval, N_SAMPLES), np.nan)
    okX = np.isfinite(X).all(axis=1)
    for tr, te in walk_forward(n_eval, FIRST_TRAIN, TEST_BLOCK, embargo=h):
        tr = tr[okX[tr] & np.isfinite(T[tr]).all(axis=1)]
        te = te[okX[te]]
        if len(tr) < 1000 or len(te) == 0:
            continue
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
        Z = (X - mu) / sd
        w = ridge_pick(Z[tr], T[tr])
        pred[te] = Z[te] @ w
    return pred


# --- M2 -----------------------------------------------------------------------
def m2_predictions(C: np.ndarray, f: Fitter, stable: np.ndarray,
                   n_est: int, x: int) -> np.ndarray:
    """Causal adaptive-EWMA (steady-state Kalman) per stable coefficient.

    C: (n, ndim) coefficient series; `stable` masks which coefficients the
    filter updates. q/r identified on rows < n_est only. Returns predictions
    of the 16 samples using current (unfiltered) values for unstable slots.
    """
    n, d = C.shape
    ok = np.isfinite(C).all(axis=1)
    r = np.full(d, 1e-12)
    q = np.full(d, 1e-12)
    est = C[:n_est][ok[:n_est]]
    if len(est) > 100:
        dc = np.diff(est, axis=0)
        cov1 = np.mean(dc[1:] * dc[:-1], axis=0)
        r = np.maximum(-cov1, 1e-16)
        q = np.maximum(dc.var(axis=0) - 2 * r, 1e-16)
    rho = q / r
    K = (-rho + np.sqrt(rho**2 + 4 * rho)) / 2.0          # steady-state gain

    s = sample_positions(x, N_SAMPLES)
    pred = np.full((n, N_SAMPLES), np.nan)
    state = np.full(d, np.nan)
    for t in range(n):
        c = C[t]
        if ok[t]:
            if not np.isfinite(state).all():
                state = c.copy()
            else:
                upd = np.where(stable, c, state)
                state = state + K * (upd - state)
                state = np.where(stable, state, c)
        if not np.isfinite(state).any() or not ok[t]:
            continue
        full = np.where(stable, state, c)
        pred[t] = f.extrap(full, s)
    return pred


# --- M3 -----------------------------------------------------------------------
def m3_walk(*args, **kwargs):
    raise RuntimeError(
        "M3 (GRU, L1 head) is not installed: torch is absent. Protocol §6 "
        "runs M3 only if M2 beats M1 — if you are seeing this, either that "
        "condition triggered (install torch and implement) or it was called "
        "by mistake.")
