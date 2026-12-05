"""Stocks/ETFs/indices via Yahoo Finance (yfinance).

Depth limits imposed by Yahoo:
  * 1d / 1w : full history since listing (decades for large caps) - best for stock backtests
  * 1h      : last ~730 days only
  * 5m-30m  : last ~60 days;  1m: last ~7 days
For deeper intraday stock history use MT5 (if your broker has stock CFDs) or
TradingView CSV exports. Prices are split/dividend adjusted (auto_adjust=True).

Caveat: Yahoo only lists tickers that exist today -> survivorship bias when
scanning a universe (delisted losers are missing).
"""
from __future__ import annotations

import pandas as pd

from .store import TF_PANDAS, cache_path, load_cache, merge, normalize, resample, save_cache

YF_INTERVAL = {"1m": "1m", "5m": "5m", "15m": "15m", "30m": "30m", "1h": "60m", "1d": "1d", "1w": "1wk"}
MAX_DAYS = {"1m": 7, "5m": 59, "15m": 59, "30m": 59, "1h": 729}


def _base_timeframe(timeframe: str) -> str:
    """Yahoo serves only a few bar sizes; any other one is built by resampling the nearest finer one."""
    if timeframe in YF_INTERVAL:
        return timeframe
    if timeframe not in TF_PANDAS:
        raise ValueError(f"unknown timeframe {timeframe!r}; use one of {list(TF_PANDAS)}")
    step = pd.Timedelta(TF_PANDAS[timeframe]) if timeframe != "1w" else pd.Timedelta("7D")
    for tf in ("1d", "1h", "30m", "15m", "5m", "1m"):
        if step >= pd.Timedelta(TF_PANDAS[tf]) and step % pd.Timedelta(TF_PANDAS[tf]) == pd.Timedelta(0):
            return tf
    return "1m"


def download(symbol: str, timeframe: str = "1d", start: str | None = None, end: str | None = None,
             use_cache: bool = True, verbose: bool = True) -> pd.DataFrame:
    try:
        import yfinance as yf
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("pip install yfinance") from e

    base_tf = _base_timeframe(timeframe)
    path = cache_path("yahoo", symbol, base_tf)
    cached = load_cache(path) if use_cache else None

    kw = dict(interval=YF_INTERVAL[base_tf], auto_adjust=True, actions=False)
    if base_tf in MAX_DAYS:
        kw["start"] = (pd.Timestamp.now() - pd.Timedelta(days=MAX_DAYS[base_tf])).strftime("%Y-%m-%d")
    elif start:
        kw["start"] = start
    else:
        kw["period"] = "max"
    if end:
        kw["end"] = end
    raw = yf.Ticker(symbol).history(**kw)
    if raw.empty and cached is None:
        raise RuntimeError(f"Yahoo returned no data for {symbol}")
    raw = raw.rename(columns=str.lower)
    new = normalize(raw) if not raw.empty else None
    # intraday history rolls off Yahoo - caching keeps accumulating it across runs
    out = merge(cached, new)
    if use_cache:
        save_cache(out, path, requested_start=out.index[0].tz_localize(None))
    if verbose:
        print(f"  yahoo {symbol} {base_tf}: {len(out)} bars {out.index[0]} -> {out.index[-1]}", flush=True)
    if timeframe != base_tf:
        out = resample(out, timeframe)
    if start:
        out = out[out.index >= pd.Timestamp(start, tz="UTC")]
    return out
