"""MetaTrader 5 history (forex, indices, metals, stock CFDs - whatever your broker offers).

Requirements: Windows, the MT5 terminal installed and logged in, `pip install MetaTrader5`.

Getting the MOST history out of MT5:
  * Tools > Options > Charts > "Max bars in chart" -> set to "Unlimited".
    copy_rates_* can never return more bars than this setting.
  * The terminal downloads history from the broker's server on demand; we request
    in yearly chunks so the server is asked for everything back to `start`.
  * Different brokers keep very different depths (some M1 back to 2000s, some only a few years).

Times: MT5 returns *broker server time*. Pass `server_utc_offset` (hours, e.g. 2 or 3
for most EET brokers) to convert to UTC so bars line up with Binance/Yahoo data.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from .store import cache_path, history_complete, load_cache, merge, normalize, save_cache

TF_NAMES = {
    "1m": "TIMEFRAME_M1", "5m": "TIMEFRAME_M5", "15m": "TIMEFRAME_M15", "30m": "TIMEFRAME_M30",
    "1h": "TIMEFRAME_H1", "2h": "TIMEFRAME_H2", "4h": "TIMEFRAME_H4", "6h": "TIMEFRAME_H6",
    "8h": "TIMEFRAME_H8", "12h": "TIMEFRAME_H12", "1d": "TIMEFRAME_D1", "1w": "TIMEFRAME_W1",
}


def _connect(path=None, login=None, password=None, server=None):
    try:
        import MetaTrader5 as mt5
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("MetaTrader5 package not installed (Windows only): pip install MetaTrader5") from e
    kwargs = {k: v for k, v in dict(path=path, login=login, password=password, server=server).items() if v}
    if not mt5.initialize(**kwargs):
        raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")
    return mt5


def download(symbol: str, timeframe: str = "1h", start: str = "1990-01-01", end: str | None = None,
             server_utc_offset: float = 0.0, use_cache: bool = True, verbose: bool = True,
             volume: str = "tick_volume", **login) -> pd.DataFrame:
    mt5 = _connect(**login)
    try:
        if not mt5.symbol_select(symbol, True):
            raise RuntimeError(f"Symbol {symbol!r} not found in Market Watch: {mt5.last_error()}")
        tf = getattr(mt5, TF_NAMES[timeframe])
        path = cache_path("mt5", symbol, timeframe)
        cached = load_cache(path) if use_cache else None

        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end) if end else pd.Timestamp.now(tz="UTC").tz_localize(None) + pd.Timedelta(days=1)
        if history_complete(path, cached, start_ts):
            start_ts = max(start_ts, cached.index[-1].tz_localize(None) - pd.Timedelta(days=2))

        frames = []
        chunk_start = start_ts
        while chunk_start < end_ts:
            chunk_end = min(chunk_start + pd.DateOffset(years=1), end_ts)
            rates = mt5.copy_rates_range(symbol, tf,
                                         chunk_start.to_pydatetime().replace(tzinfo=timezone.utc),
                                         chunk_end.to_pydatetime().replace(tzinfo=timezone.utc))
            if rates is not None and len(rates):
                f = pd.DataFrame(rates)
                f.index = pd.to_datetime(f["time"], unit="s", utc=True) - pd.Timedelta(hours=server_utc_offset)
                f["volume"] = f[volume] if volume in f else f["tick_volume"]
                frames.append(f)
                if verbose:
                    print(f"  mt5 {symbol} {timeframe} {chunk_start:%Y}: {len(f)} bars", flush=True)
            chunk_start = chunk_end
        if not frames and cached is None:
            raise RuntimeError(f"MT5 returned no data for {symbol}: {mt5.last_error()} - "
                               "check 'Max bars in chart' and that history exists at your broker.")
        new = normalize(pd.concat(frames)) if frames else None
        out = merge(cached, new)
        if use_cache:
            save_cache(out, path, requested_start=pd.Timestamp(start))
        return out[out.index >= pd.Timestamp(start, tz="UTC")]
    finally:
        mt5.shutdown()


def symbols(group: str = "*") -> list[str]:
    """List the symbols your broker offers, e.g. symbols('*USD*')."""
    mt5 = _connect()
    try:
        return [s.name for s in (mt5.symbols_get(group=group) or [])]
    finally:
        mt5.shutdown()
