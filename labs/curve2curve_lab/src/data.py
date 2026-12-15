"""Data contract (protocol §1). Self-contained loader.

Session id increments on any gap >= 5 min. Bar returns winsorized at 5 MAD
within session. `y` is the session-anchored cumsum of winsorized returns
(y = 0 at each session start): all fits, features and targets are computed
within-session, so the overnight level offset is irrelevant by construction,
and r == diff(y) stays exactly consistent after winsorization.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import DATA_DIR


@dataclass
class BarData:
    asset: str
    ts: np.ndarray          # datetime64[s]
    y: np.ndarray           # session-anchored log-price
    r: np.ndarray           # winsorized 1-bar returns (0 at session starts)
    sess: np.ndarray        # int session id
    n: int

    def window_ok(self, lo: int, hi: int) -> bool:
        """[lo, hi] inclusive lies inside one session."""
        return lo >= 0 and hi < self.n and self.sess[lo] == self.sess[hi]


def _winsorize_within_session(r: np.ndarray, sess: np.ndarray, k: float = 5.0):
    out = r.copy()
    for s in np.unique(sess):
        m = sess == s
        x = r[m]
        med = np.median(x)
        mad = np.median(np.abs(x - med)) * 1.4826
        if mad > 0:
            out[m] = np.clip(x, med - k * mad, med + k * mad)
    return out


def load(asset: str) -> BarData:
    df = pd.read_csv(DATA_DIR / f"{asset}_1min.csv")
    ts = pd.to_datetime(df["timestamp"]).to_numpy("datetime64[s]")
    dts = np.diff(ts.astype("int64"))
    sess = np.r_[0, np.cumsum(dts >= 5 * 60)]
    close = df["close"].to_numpy(float)
    y_raw = np.log(close)
    r = np.diff(y_raw, prepend=y_raw[0])
    # zero the first bar of every session (overnight jump is not tradable shape)
    starts = np.r_[True, sess[1:] != sess[:-1]]
    r[starts] = 0.0
    r = _winsorize_within_session(r, sess)
    y = np.concatenate([[0.0], np.cumsum(r[1:])])
    # re-anchor per session so y == 0 at each session start
    base = pd.Series(y).groupby(sess).transform("first").to_numpy()
    y = y - base
    return BarData(asset, ts, y, r, sess, len(df))
