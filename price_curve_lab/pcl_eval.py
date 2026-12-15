"""Shared evaluation utilities: control features, walk-forward model eval,
dual-loss metrics, BH-FDR. All selection happens on train data only."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge

import pcl_config as cfg
from doppler.validation import walk_forward


def control_features(r: np.ndarray, W: int, n_lags: int = cfg.N_CONTROL_LAGS) -> np.ndarray:
    """Log-spaced lags of r up to W (causal; lag 1 = most recent bar)."""
    n = len(r)
    lags = np.unique(np.logspace(0, np.log10(W), n_lags).astype(int))
    X = np.full((n, len(lags)), np.nan)
    for j, L in enumerate(lags):
        X[L:, j] = r[:-L]
    return np.nan_to_num(X)


def ridge_cv_alpha(Xtr: np.ndarray, ytr: np.ndarray) -> float:
    """Pick Ridge alpha on inner split = last 20% of the train fold."""
    n = len(ytr)
    cut = int(n * 0.8)
    if cut < 50:
        return 1.0
    mu, sd = Xtr[:cut].mean(0), Xtr[:cut].std(0)
    sd[sd == 0] = 1.0
    best, best_a = np.inf, 1.0
    for a in cfg.RIDGE_ALPHAS:
        m = Ridge(alpha=a).fit((Xtr[:cut] - mu) / sd, ytr[:cut])
        p = m.predict((Xtr[cut:] - mu) / sd)
        e = float(np.mean((p - ytr[cut:]) ** 2))
        if e < best:
            best, best_a = e, a
    return best_a


def ridge_fit_predict(Xtr, ytr, Xte, log_target: bool = False):
    """Z-score with TRAIN stats; optional log target + smearing (Doppler lesson)."""
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    a = ridge_cv_alpha(Xtr, ytr)
    if log_target:
        yfit = np.log(np.maximum(ytr, 1e-14))
        m = Ridge(alpha=a).fit((Xtr - mu) / sd, yfit)
        res = yfit - m.predict((Xtr - mu) / sd)
        return np.exp(m.predict((Xte - mu) / sd) + res.var() / 2)
    m = Ridge(alpha=a).fit((Xtr - mu) / sd, ytr)
    return m.predict((Xte - mu) / sd)


def _row_mask(M: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """rows of M[idx] fully finite."""
    sub = M[idx]
    return np.all(np.isfinite(sub), axis=1) if sub.ndim > 1 else np.isfinite(sub)


def evaluate_walk_forward(feat: np.ndarray, target: np.ndarray, n_total: int,
                          h: int, log_target: bool = False) -> np.ndarray:
    """OOS predictions for one operator feature set (n,) or (n,k) vs a target.

    Walk-forward stops at n_total (holdout already excluded by caller).
    """
    feat = np.atleast_2d(feat)
    if feat.shape[0] != n_total and feat.shape[1] == n_total:
        feat = feat.T
    pred = np.full(n_total, np.nan)
    for train, test in walk_forward(n_total, cfg.FIRST_TRAIN, cfg.TEST_BLOCK, embargo=h):
        tr = train[_row_mask(feat, train) & np.isfinite(target[train])]
        te = test[_row_mask(feat, test)]
        if len(tr) < 1000 or len(te) == 0:
            continue
        pred[te] = ridge_fit_predict(feat[tr], target[tr],
                                     feat[te], log_target=log_target)
    return pred


def evaluate_control(X: np.ndarray, target: np.ndarray, n_total: int, h: int,
                     log_target: bool = False) -> np.ndarray:
    pred = np.full(n_total, np.nan)
    for train, test in walk_forward(n_total, cfg.FIRST_TRAIN, cfg.TEST_BLOCK, embargo=h):
        tr = train[np.isfinite(target[train])]
        if len(tr) < 1000:
            continue
        pred[test] = ridge_fit_predict(X[tr], target[tr], X[test], log_target=log_target)
    return pred


def dual_losses(pred, actual, kind: str) -> dict:
    """kind='ret' -> mse+mae ; kind='rv' -> mse+qlike (pred>0)."""
    m = np.isfinite(pred) & np.isfinite(actual)
    p, a = pred[m], actual[m]
    if len(p) < 100:
        return {"n": int(len(p)), "mse": np.nan, "l2": np.nan}
    out = {"n": int(len(p)), "mse": float(np.mean((p - a) ** 2))}
    if kind == "ret":
        out["l2"] = float(np.mean(np.abs(p - a)))
    else:
        p = np.maximum(p, 1e-14)
        out["l2"] = float(np.mean(np.log(p) + np.maximum(a, 1e-14) / p))
    return out


def bh_fdr(pvals: np.ndarray, level: float = cfg.FDR_LEVEL) -> np.ndarray:
    """Benjamini-Hochberg: boolean rejections at given FDR level."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    thresh = level * (np.arange(1, n + 1)) / n
    passed = p[order] <= thresh
    k = np.where(passed)[0]
    rej = np.zeros(n, dtype=bool)
    if len(k):
        rej[order[: k[-1] + 1]] = True
    return rej
