"""Unified data access: get_data(source, symbol, timeframe, ...)."""
from __future__ import annotations

import pandas as pd

from .store import quality_report, resample, synthetic  # noqa: F401


def get_data(source: str, symbol: str = "", timeframe: str = "1h", start: str | None = None,
             end: str | None = None, **kw) -> pd.DataFrame:
    """
    source: binance | binance-um | binance-cm | mt5 | yahoo | csv | synthetic
      - csv: `symbol` is the file path (e.g. a TradingView export); optional resample to `timeframe`
      - binance with `build_from="1m"` downloads 1m and resamples (one download -> every timeframe)
    """
    source = source.lower()
    if source.startswith("binance"):
        from . import binance
        market = {"binance": "spot", "binance-um": "um", "binance-cm": "cm"}[source]
        build_from = kw.pop("build_from", None)
        if build_from and build_from != timeframe:
            df = binance.download(symbol, build_from, start or "2017-01-01", end, market=market, **kw)
            return resample(df, timeframe)
        return binance.download(symbol, timeframe, start or "2017-01-01", end, market=market, **kw)
    if source == "mt5":
        from . import mt5
        return mt5.download(symbol, timeframe, start or "1990-01-01", end, **kw)
    if source == "yahoo":
        from . import yahoo
        return yahoo.download(symbol, timeframe, start, end, **kw)
    if source in ("csv", "tradingview"):
        from . import tradingview
        df = tradingview.load(symbol, **{k: v for k, v in kw.items() if k in ("tz", "sep")})
        if timeframe and kw.get("resample", True):
            step = df.index.to_series().diff().median()
            from .store import tf_to_timedelta
            if tf_to_timedelta(timeframe) > step * 1.5:
                df = resample(df, timeframe)
        if start:
            df = df[df.index >= pd.Timestamp(start, tz="UTC")]
        if end:
            df = df[df.index <= pd.Timestamp(end, tz="UTC")]
        return df
    if source == "synthetic":
        import zlib
        kw.setdefault("seed", zlib.crc32(symbol.encode()) % 10_000)
        return synthetic(timeframe=timeframe, **{k: v for k, v in kw.items() if k in ("bars", "seed")})
    raise ValueError(f"unknown source {source!r}")
