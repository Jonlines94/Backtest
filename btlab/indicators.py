"""Causal technical indicators (each value uses only data up to and including that bar)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def rma(s: pd.Series, n: int) -> pd.Series:
    """Wilder's smoothing (used by RSI/ATR)."""
    return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = rma(d.clip(lower=0), n)
    dn = rma(-d.clip(upper=0), n)
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def true_range(df: pd.DataFrame) -> pd.Series:
    pc = df["close"].shift(1)
    return pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    return rma(true_range(df), n)


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0):
    mid = sma(close, n)
    sd = close.rolling(n, min_periods=n).std(ddof=0)
    return mid - k * sd, mid, mid + k * sd


def donchian(df: pd.DataFrame, n: int):
    return df["low"].rolling(n, min_periods=n).min(), df["high"].rolling(n, min_periods=n).max()


def macd(close: pd.Series, fast=12, slow=26, signal=9):
    line = ema(close, fast) - ema(close, slow)
    sig = ema(line, signal)
    return line, sig, line - sig


def adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    up = df["high"].diff()
    dn = -df["low"].diff()
    plus_dm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    tr = rma(true_range(df), n)
    plus_di = 100 * rma(plus_dm, n) / tr
    minus_di = 100 * rma(minus_dm, n) / tr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return rma(dx, n)


def supertrend(df: pd.DataFrame, n: int = 10, mult: float = 3.0) -> pd.Series:
    """Returns direction: +1 uptrend, -1 downtrend (NaN during warm-up)."""
    a = atr(df, n).to_numpy()
    hl2 = ((df["high"] + df["low"]) / 2).to_numpy()
    close = df["close"].to_numpy()
    upper_basic, lower_basic = hl2 + mult * a, hl2 - mult * a
    upper, lower = upper_basic.copy(), lower_basic.copy()
    direction = np.full(len(df), np.nan)
    for i in range(1, len(df)):
        if np.isnan(a[i]):
            continue
        if not np.isnan(upper[i - 1]) and not np.isnan(a[i - 1]):
            upper[i] = upper_basic[i] if (upper_basic[i] < upper[i - 1] or close[i - 1] > upper[i - 1]) else upper[i - 1]
            lower[i] = lower_basic[i] if (lower_basic[i] > lower[i - 1] or close[i - 1] < lower[i - 1]) else lower[i - 1]
        prev = direction[i - 1] if not np.isnan(direction[i - 1]) else 1.0
        if prev == 1 and close[i] < lower[i]:
            direction[i] = -1
        elif prev == -1 and close[i] > upper[i]:
            direction[i] = 1
        else:
            direction[i] = prev
    return pd.Series(direction, index=df.index)


def _window_dot(s: pd.Series, w: np.ndarray) -> pd.Series:
    """sum(w[j] * s[t-n+1+j]) for each t, vectorised; NaN until the window is full or contains NaN."""
    n = len(w)
    x = s.to_numpy(dtype=float)
    bad = np.isnan(x)
    out = np.convolve(np.nan_to_num(x), w[::-1], mode="full")[: len(x)]
    nan_in_window = np.convolve(bad.astype(float), np.ones(n), mode="full")[: len(x)] > 0
    out[nan_in_window] = np.nan
    out[: n - 1] = np.nan
    return pd.Series(out, index=s.index)


def wma(s: pd.Series, n: int) -> pd.Series:
    w = np.arange(1, n + 1, dtype=float)
    return _window_dot(s, w / w.sum())


def hma(s: pd.Series, n: int) -> pd.Series:
    """Hull moving average."""
    return wma(2 * wma(s, max(n // 2, 1)) - wma(s, n), max(int(np.sqrt(n)), 1))


def kama(s: pd.Series, n: int = 10, fast: int = 2, slow: int = 30) -> pd.Series:
    """Kaufman adaptive moving average."""
    x = s.to_numpy(dtype=float)
    out = np.full(len(x), np.nan)
    fsc, ssc = 2 / (fast + 1), 2 / (slow + 1)
    for i in range(n, len(x)):
        change = abs(x[i] - x[i - n])
        vol = np.abs(np.diff(x[i - n:i + 1])).sum()
        er = change / vol if vol else 0.0
        sc = (er * (fsc - ssc) + ssc) ** 2
        prev = out[i - 1] if not np.isnan(out[i - 1]) else x[i - 1]
        out[i] = prev + sc * (x[i] - prev)
    return pd.Series(out, index=s.index)


def stochastic(df: pd.DataFrame, n: int = 14, d: int = 3):
    lo, hi = df["low"].rolling(n, min_periods=n).min(), df["high"].rolling(n, min_periods=n).max()
    k = 100 * (df["close"] - lo) / (hi - lo).replace(0, np.nan)
    return k, k.rolling(d, min_periods=d).mean()


def williams_r(df: pd.DataFrame, n: int = 14) -> pd.Series:
    lo, hi = df["low"].rolling(n, min_periods=n).min(), df["high"].rolling(n, min_periods=n).max()
    return -100 * (hi - df["close"]) / (hi - lo).replace(0, np.nan)


def cci(df: pd.DataFrame, n: int = 20) -> pd.Series:
    tp = (df["high"] + df["low"] + df["close"]) / 3
    ma = tp.rolling(n, min_periods=n).mean()
    md = tp.rolling(n, min_periods=n).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    return (tp - ma) / (0.015 * md.replace(0, np.nan))


def keltner(df: pd.DataFrame, n: int = 20, mult: float = 2.0, atr_n: int = 10):
    mid = ema(df["close"], n)
    a = atr(df, atr_n)
    return mid - mult * a, mid, mid + mult * a


def directional(df: pd.DataFrame, n: int = 14):
    up, dn = df["high"].diff(), -df["low"].diff()
    plus_dm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    tr = rma(true_range(df), n)
    return 100 * rma(plus_dm, n) / tr, 100 * rma(minus_dm, n) / tr


def aroon(df: pd.DataFrame, n: int = 25):
    up = df["high"].rolling(n + 1, min_periods=n + 1).apply(lambda x: x.argmax(), raw=True) / n * 100
    dn = df["low"].rolling(n + 1, min_periods=n + 1).apply(lambda x: x.argmin(), raw=True) / n * 100
    return up, dn


def obv(df: pd.DataFrame) -> pd.Series:
    return (np.sign(df["close"].diff()).fillna(0) * df["volume"]).cumsum()


def psar(df: pd.DataFrame, step: float = 0.02, max_step: float = 0.2) -> pd.Series:
    """Parabolic SAR direction: +1 / -1."""
    h, l = df["high"].to_numpy(float), df["low"].to_numpy(float)
    n = len(df)
    out = np.full(n, np.nan)
    if n < 3:
        return pd.Series(out, index=df.index)
    up, af, ep, sar = True, step, h[0], l[0]
    for i in range(1, n):
        sar = sar + af * (ep - sar)
        if up:
            sar = min(sar, l[i - 1], l[i - 2] if i > 1 else l[i - 1])
            if l[i] < sar:
                up, sar, ep, af = False, ep, l[i], step
            elif h[i] > ep:
                ep, af = h[i], min(af + step, max_step)
        else:
            sar = max(sar, h[i - 1], h[i - 2] if i > 1 else h[i - 1])
            if h[i] > sar:
                up, sar, ep, af = True, ep, h[i], step
            elif l[i] < ep:
                ep, af = l[i], min(af + step, max_step)
        out[i] = 1.0 if up else -1.0
    out[:2] = np.nan
    return pd.Series(out, index=df.index)


def heikin_ashi(df: pd.DataFrame) -> pd.DataFrame:
    ha_close = (df["open"] + df["high"] + df["low"] + df["close"]) / 4
    o = np.empty(len(df))
    o[0] = (df["open"].iloc[0] + df["close"].iloc[0]) / 2
    hc = ha_close.to_numpy()
    for i in range(1, len(df)):
        o[i] = (o[i - 1] + hc[i - 1]) / 2
    return pd.DataFrame({"open": o, "close": hc}, index=df.index)


def linreg_slope(s: pd.Series, n: int) -> pd.Series:
    x = np.arange(n, dtype=float)
    x = x - x.mean()
    return _window_dot(s, x / (x ** 2).sum())  # sum(x_c * y) == sum(x_c * (y - mean y)) since sum(x_c)=0
