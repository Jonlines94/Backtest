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
    cfg_overrides: dict = field(default_factory=dict)  # e.g. a builder bot's own stops

    def config(self, cfg):
        """The engine config this strategy runs with: cfg plus the strategy's own settings (if any)."""
        from dataclasses import replace
        return replace(cfg, **self.cfg_overrides) if (cfg is not None and self.cfg_overrides) else cfg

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


# ----------------------------------------------------------------- more trend following
def _sig(cond_long, cond_short, valid, index):
    out = np.where(cond_long, 1.0, np.where(cond_short, -1.0, 0.0))
    return pd.Series(out, index=index).where(valid)


@strategy(grid={"fast": [5, 10, 20], "mid": [20, 50], "slow": [100, 200]},
          valid=lambda p: p["fast"] < p["mid"] < p["slow"])
def triple_ema(df, fast=10, mid=50, slow=200):
    """Long when fast > mid > slow EMA (all aligned), short when fully reversed, else flat."""
    f, m, sl = (ta.ema(df["close"], n) for n in (fast, mid, slow))
    return _sig((f > m) & (m > sl), (f < m) & (m < sl), sl.notna(), df.index)


@strategy(grid={"period": [9, 16, 25, 36, 55, 80]})
def hull_trend(df, period=25):
    """Hull moving average slope: long while it rises, short while it falls."""
    h = ta.hma(df["close"], period)
    d = h.diff()
    return _sig(d > 0, d < 0, d.notna(), df.index)


@strategy(grid={"period": [10, 20, 30], "slow": [20, 30, 50]})
def kama_trend(df, period=10, slow=30):
    """Kaufman adaptive MA: long when price is above it, short below."""
    k = ta.kama(df["close"], period, 2, slow)
    return _sig(df["close"] > k, df["close"] < k, k.notna(), df.index)


@strategy(grid={"tenkan": [7, 9, 12], "kijun": [22, 26, 34], "senkou": [44, 52, 60]},
          valid=lambda p: p["tenkan"] < p["kijun"] < p["senkou"])
def ichimoku(df, tenkan=9, kijun=26, senkou=52):
    """Ichimoku cloud: long above the cloud with tenkan > kijun, short below with tenkan < kijun."""
    mid = lambda n: (df["high"].rolling(n, min_periods=n).max() + df["low"].rolling(n, min_periods=n).min()) / 2
    t, k = mid(tenkan), mid(kijun)
    span_a, span_b = ((t + k) / 2).shift(kijun), mid(senkou).shift(kijun)  # cloud plotted forward = past data
    top, bot = np.maximum(span_a, span_b), np.minimum(span_a, span_b)
    c = df["close"]
    return _sig((c > top) & (t > k), (c < bot) & (t < k), span_b.notna(), df.index)


@strategy(grid={"step": [0.01, 0.02, 0.03], "max_step": [0.1, 0.2, 0.3]})
def parabolic_sar(df, step=0.02, max_step=0.2):
    """Parabolic SAR stop-and-reverse."""
    return ta.psar(df, step, max_step)


@strategy(grid={"period": [7, 14, 21, 28], "adx_min": [0, 20, 25]})
def dmi_cross(df, period=14, adx_min=20):
    """+DI / -DI crossover, optionally only when ADX confirms a trend."""
    p, m = ta.directional(df, period)
    ok = (ta.adx(df, period) > adx_min) if adx_min else pd.Series(True, index=df.index)
    return _sig((p > m) & ok, (m > p) & ok, m.notna(), df.index)


@strategy(grid={"period": [14, 25, 50], "level": [50, 70]})
def aroon_trend(df, period=25, level=70):
    """Aroon: long when Aroon-up is strong and above Aroon-down, short for the reverse."""
    up, dn = ta.aroon(df, period)
    return _sig((up > dn) & (up >= level), (dn > up) & (dn >= level), dn.notna(), df.index)


@strategy(grid={"period": [20, 50, 100, 200], "min_slope": [0.0, 0.0005, 0.001]})
def linreg_trend(df, period=50, min_slope=0.0):
    """Linear-regression slope of log price over N bars: long if rising faster than min_slope."""
    sl = ta.linreg_slope(np.log(df["close"]), period)
    return _sig(sl > min_slope, sl < -min_slope, sl.notna(), df.index)


@strategy(grid={"confirm": [1, 2, 3, 4]})
def heikin_ashi_trend(df, confirm=2):
    """Heikin-Ashi: long after N green HA candles in a row, short after N red ones."""
    ha = ta.heikin_ashi(df)
    green = (ha["close"] > ha["open"]).astype(int)
    red = (ha["close"] < ha["open"]).astype(int)
    g = green.rolling(confirm, min_periods=confirm).sum() == confirm
    r = red.rolling(confirm, min_periods=confirm).sum() == confirm
    return pd.Series(_state_machine(g, r, r, g), index=df.index)


@strategy(grid={"fast": [10, 20], "slow": [50, 100, 200], "trend": [0, 200]},
          valid=lambda p: p["fast"] < p["slow"])
def obv_trend(df, fast=20, slow=100, trend=0):
    """On-balance volume: follow OBV fast/slow average cross (volume confirms price)."""
    o = ta.obv(df)
    f, sl = ta.ema(o, fast), ta.ema(o, slow)
    lng, sht = f > sl, f < sl
    if trend:
        t = ta.sma(df["close"], trend)
        lng, sht = lng & (df["close"] > t), sht & (df["close"] < t)
    return _sig(lng, sht, sl.notna(), df.index)


@strategy(grid={"period": [10, 20, 50], "mult": [1.0, 1.5, 2.0, 3.0]})
def keltner_breakout(df, period=20, mult=2.0):
    """Close outside the Keltner channel -> trade that way, exit at the middle line."""
    lo, mid, hi = ta.keltner(df, period, mult)
    c = df["close"]
    return pd.Series(_state_machine(c > hi, c < mid, c < lo, c > mid), index=df.index).where(mid.notna())


@strategy(grid={"k": [0.3, 0.5, 0.7, 1.0], "hold": [1, 3, 5, 10]})
def range_breakout(df, k=0.5, hold=3):
    """Volatility breakout (Larry Williams style): a bar closing k x prior range above its open -> hold N bars."""
    prev_range = (df["high"] - df["low"]).shift(1)
    move = df["close"] - df["open"]
    le, se = (move > k * prev_range).to_numpy(), (move < -k * prev_range).to_numpy()
    pos = np.zeros(len(df))
    cur, left = 0.0, 0
    for i in range(len(df)):
        if le[i]:
            cur, left = 1.0, hold
        elif se[i]:
            cur, left = -1.0, hold
        elif left > 0:
            left -= 1
            if left == 0:
                cur = 0.0
        pos[i] = cur
    return pd.Series(pos, index=df.index).where(prev_range.notna())


# ----------------------------------------------------------------- more mean reversion
@strategy(grid={"period": [5, 9, 14, 21], "lower": [10, 20], "upper": [80, 90]})
def stochastic_reversion(df, period=14, lower=20, upper=80):
    """Stochastic %K: buy oversold crossing back up, sell overbought crossing down, exit at 50."""
    k, d = ta.stochastic(df, period)
    le = (k > d) & (k < lower)
    se = (k < d) & (k > upper)
    return pd.Series(_state_machine(le, k > 50, se, k < 50), index=df.index).where(d.notna())


@strategy(grid={"period": [7, 14, 21], "lower": [-95, -90, -80], "upper": [-20, -10, -5]})
def williams_r_reversion(df, period=14, lower=-90, upper=-10):
    """Williams %R: buy deep oversold, sell overbought, exit at -50."""
    w = ta.williams_r(df, period)
    return pd.Series(_state_machine(w < lower, w > -50, w > upper, w < -50), index=df.index).where(w.notna())


@strategy(grid={"period": [14, 20, 40], "level": [100, 150, 200]})
def cci_reversion(df, period=20, level=100):
    """Commodity Channel Index: fade extremes beyond +/-level, exit at 0."""
    x = ta.cci(df, period)
    return pd.Series(_state_machine(x < -level, x > 0, x > level, x < 0), index=df.index).where(x.notna())


@strategy(grid={"period": [10, 20, 50, 100], "entry": [1.5, 2.0, 2.5], "exit_z": [0.0, 0.5]})
def zscore_reversion(df, period=20, entry=2.0, exit_z=0.0):
    """Z-score of price vs its mean: buy below -entry, sell above +entry, exit near the mean."""
    m = df["close"].rolling(period, min_periods=period)
    z = (df["close"] - m.mean()) / m.std(ddof=0).replace(0, np.nan)
    return pd.Series(_state_machine(z < -entry, z > -exit_z, z > entry, z < exit_z),
                     index=df.index).where(z.notna())


@strategy(grid={"trend": [100, 200], "buy_below": [5, 10, 15], "exit_ma": [5, 10]})
def connors_rsi2(df, trend=200, buy_below=10, exit_ma=5):
    """Connors RSI(2): in an uptrend buy when RSI(2) is very low, sell on a close above the short MA."""
    r = ta.rsi(df["close"], 2)
    t, x = ta.sma(df["close"], trend), ta.sma(df["close"], exit_ma)
    c = df["close"]
    le = (c > t) & (r < buy_below)
    se = (c < t) & (r > 100 - buy_below)
    return pd.Series(_state_machine(le, c > x, se, c < x), index=df.index).where(t.notna())


# ----------------------------------------------------------------- combination
_ENSEMBLE_EXCLUDE = {"buy_and_hold", "ensemble_vote"}


@strategy(grid={"threshold": [0.0, 0.2, 0.4, 0.6]})
def ensemble_vote(df, threshold=0.2):
    """Every other strategy votes (default settings): trade with the majority if it exceeds the threshold."""
    sigs = [REGISTRY[n](df).fillna(0.0) for n in REGISTRY
            if n not in _ENSEMBLE_EXCLUDE and not n.startswith("bot_")]  # built-ins only: stable vote
    avg = pd.concat(sigs, axis=1).mean(axis=1)
    return pd.Series(np.where(avg > threshold, 1.0, np.where(avg < -threshold, -1.0, 0.0)), index=df.index)


# ----------------------------------------------------------------- benchmark
@strategy(grid={})
def buy_and_hold(df):
    """Always long (benchmark)."""
    return pd.Series(1.0, index=df.index)


def get(name: str) -> Strategy:
    if name not in REGISTRY:
        raise KeyError(f"unknown strategy {name!r}; available: {', '.join(REGISTRY)}")
    return REGISTRY[name]


# ----------------------------------------------------------------- user bots (bots/*.yaml, made in the app)
def _load_user_bots():
    import sys
    if f"{__package__}.builder" in sys.modules:
        return  # the builder is being imported right now and registers the bots itself when done
    try:
        from . import builder  # noqa: F401  (registers bots/*.yaml)
    except Exception as e:  # a broken bot file must never stop btlab starting
        print(f"  user bots not loaded: {e}")


_load_user_bots()
