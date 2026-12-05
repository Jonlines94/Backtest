"""Strategy library.

A strategy is a function `f(df, **params) -> pd.Series` returning the *desired*
position at each bar's close: +1 long, -1 short, 0 flat (NaN = flat). The engine
acts on it at the NEXT bar's open, so a strategy can never trade on information
it could not have had.

Register new strategies with @strategy(grid={...}, valid=lambda p: ...).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from . import indicators as ta


@dataclass
class Strategy:
    name: str
    fn: Callable[..., pd.Series]
    defaults: dict
    grid: dict
    valid: Callable[[dict], bool] = field(default=lambda p: True)
    doc: str = ""

    def __call__(self, df: pd.DataFrame, **params) -> pd.Series:
        p = {**self.defaults, **params}
        return self.fn(df, **p).reindex(df.index).astype(float)


REGISTRY: dict[str, Strategy] = {}


def strategy(grid: dict, valid: Callable[[dict], bool] | None = None):
    def deco(fn):
        import inspect
        defaults = {k: v.default for k, v in inspect.signature(fn).parameters.items()
                    if v.default is not inspect.Parameter.empty}
        REGISTRY[fn.__name__] = Strategy(fn.__name__, fn, defaults, grid, valid or (lambda p: True),
                                         (fn.__doc__ or "").strip().split("\n")[0])
        return fn
    return deco


def _state_machine(long_entry, long_exit, short_entry, short_exit) -> np.ndarray:
    """Turn entry/exit event arrays into a held position (+1/0/-1)."""
    le, lx, se, sx = (np.asarray(x, dtype=bool) for x in (long_entry, long_exit, short_entry, short_exit))
    pos = np.zeros(len(le))
    cur = 0.0
    for i in range(len(le)):
        if cur == 1 and lx[i]:
            cur = 0.0
        elif cur == -1 and sx[i]:
            cur = 0.0
        if le[i] and not se[i]:
            cur = 1.0
        elif se[i] and not le[i]:
            cur = -1.0
        pos[i] = cur
    return pos


# ----------------------------------------------------------------- trend following
@strategy(grid={"fast": [5, 10, 20, 50], "slow": [50, 100, 150, 200]}, valid=lambda p: p["fast"] < p["slow"])
def sma_cross(df, fast=20, slow=100):
    """Long when fast SMA > slow SMA, short when below."""
    f, s = ta.sma(df["close"], fast), ta.sma(df["close"], slow)
    return pd.Series(np.where(f > s, 1.0, -1.0), index=df.index).where(s.notna())


@strategy(grid={"fast": [8, 12, 21, 34], "slow": [55, 89, 144, 200]}, valid=lambda p: p["fast"] < p["slow"])
def ema_cross(df, fast=12, slow=55):
    """Long when fast EMA > slow EMA, short when below."""
    f, s = ta.ema(df["close"], fast), ta.ema(df["close"], slow)
    return pd.Series(np.where(f > s, 1.0, -1.0), index=df.index).where(s.notna())


@strategy(grid={"fast": [8, 12, 16], "slow": [21, 26, 34], "signal": [5, 9, 13]},
          valid=lambda p: p["fast"] < p["slow"])
def macd_trend(df, fast=12, slow=26, signal=9):
    """Long when MACD line > signal line and > 0; short when < signal and < 0."""
    line, sig, _ = ta.macd(df["close"], fast, slow, signal)
    out = np.where((line > sig) & (line > 0), 1.0, np.where((line < sig) & (line < 0), -1.0, 0.0))
    return pd.Series(out, index=df.index).where(sig.notna())


@strategy(grid={"entry": [20, 40, 55, 100], "exit": [10, 20, 30]}, valid=lambda p: p["exit"] < p["entry"])
def donchian_breakout(df, entry=55, exit=20):
    """Turtle-style channel breakout: enter on N-bar high/low, exit on M-bar opposite."""
    lo_e, hi_e = ta.donchian(df, entry)
    lo_x, hi_x = ta.donchian(df, exit)
    c = df["close"]
    pos = _state_machine(c > hi_e.shift(1), c < lo_x.shift(1), c < lo_e.shift(1), c > hi_x.shift(1))
    return pd.Series(pos, index=df.index)


@strategy(grid={"period": [7, 10, 14, 20], "mult": [2.0, 2.5, 3.0, 4.0]})
def supertrend(df, period=10, mult=3.0):
    """Follow SuperTrend direction (ATR trailing band flip)."""
    return ta.supertrend(df, period, mult)


@strategy(grid={"lookback": [20, 50, 100, 200, 300], "threshold": [0.0, 0.02, 0.05]})
def momentum(df, lookback=100, threshold=0.0):
    """Time-series momentum: long if return over lookback > threshold, short if < -threshold."""
    r = df["close"].pct_change(lookback)
    return pd.Series(np.where(r > threshold, 1.0, np.where(r < -threshold, -1.0, 0.0)), index=df.index).where(r.notna())


@strategy(grid={"fast": [10, 20, 50], "slow": [100, 200], "adx_min": [15, 20, 25, 30]},
          valid=lambda p: p["fast"] < p["slow"])
def adx_trend(df, fast=20, slow=100, adx_min=20, adx_period=14):
    """EMA trend direction, only traded while ADX shows a strong trend."""
    f, s = ta.ema(df["close"], fast), ta.ema(df["close"], slow)
    strong = ta.adx(df, adx_period) > adx_min
    out = np.where(strong & (f > s), 1.0, np.where(strong & (f < s), -1.0, 0.0))
    return pd.Series(out, index=df.index).where(s.notna())


# ----------------------------------------------------------------- mean reversion
@strategy(grid={"period": [2, 4, 7, 14], "lower": [10, 20, 30], "upper": [70, 80, 90]})
def rsi_reversion(df, period=14, lower=30, upper=70, exit_level=50, trend_filter=0):
    """Buy oversold RSI, sell overbought, exit at the midline. Optional SMA trend filter."""
    r = ta.rsi(df["close"], period)
    le, se = r < lower, r > upper
    if trend_filter:
        t = ta.sma(df["close"], trend_filter)
        le, se = le & (df["close"] > t), se & (df["close"] < t)
    pos = _state_machine(le, r > exit_level, se, r < exit_level)
    return pd.Series(pos, index=df.index).where(r.notna())


@strategy(grid={"period": [10, 20, 30, 50], "k": [1.5, 2.0, 2.5, 3.0]})
def bollinger_reversion(df, period=20, k=2.0):
    """Fade closes outside the Bollinger Bands, exit at the middle band."""
    lo, mid, hi = ta.bollinger(df["close"], period, k)
    c = df["close"]
    pos = _state_machine(c < lo, c > mid, c > hi, c < mid)
    return pd.Series(pos, index=df.index).where(mid.notna())


@strategy(grid={"period": [10, 20, 30, 50], "k": [1.0, 1.5, 2.0, 2.5]})
def bollinger_breakout(df, period=20, k=2.0):
    """Trade in the direction of a close outside the bands, exit at the middle band."""
    lo, mid, hi = ta.bollinger(df["close"], period, k)
    c = df["close"]
    pos = _state_machine(c > hi, c < mid, c < lo, c > mid)
    return pd.Series(pos, index=df.index).where(mid.notna())


# ----------------------------------------------------------------- benchmark
@strategy(grid={})
def buy_and_hold(df):
    """Always long (benchmark)."""
    return pd.Series(1.0, index=df.index)


def get(name: str) -> Strategy:
    if name not in REGISTRY:
        raise KeyError(f"unknown strategy {name!r}; available: {', '.join(REGISTRY)}")
    return REGISTRY[name]
