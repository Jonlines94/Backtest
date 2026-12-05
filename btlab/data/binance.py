"""Binance historical klines - full history back to each pair's listing.

Strategy (fast and complete):
  1. Monthly zip archives from data.binance.vision for every complete month
     (no API key, no rate limit, goes back to 2017 for spot).
  2. Daily zip archives for the days of the current month.
  3. The REST API (/klines) for the last day or so.

Results are cached to parquet; re-running only fetches what is new.
Markets: "spot", "um" (USDT-M futures), "cm" (COIN-M futures).
"""
from __future__ import annotations

import io
import time
import zipfile
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

from .store import cache_path, history_complete, load_cache, merge, normalize, save_cache

VISION = "https://data.binance.vision/data"
REST = {  # tried in order; data-api.binance.vision is Binance's public market-data mirror,
    # which also answers where api.binance.com is blocked (HTTP 451 "restricted location")
    "spot": ["https://api.binance.com/api/v3/klines", "https://data-api.binance.vision/api/v3/klines"],
    "um": ["https://fapi.binance.com/fapi/v1/klines"],
    "cm": ["https://dapi.binance.com/dapi/v1/klines"],
}
INTERVALS = {"1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "6h", "8h", "12h", "1d", "1w"}
KLINE_COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
              "quote_volume", "trades", "taker_base", "taker_quote", "ignore"]

_session = requests.Session()
_session.headers["User-Agent"] = "btlab-backtester"


def _vision_prefix(market: str) -> str:
    return {"spot": "spot", "um": "futures/um", "cm": "futures/cm"}[market]


def _to_datetime(ms) -> pd.DatetimeIndex:
    """Binance switched spot archives to microseconds in 2025; handle both."""
    s = pd.to_numeric(ms).astype("int64")
    s = s.where(s < 10**14, s // 1000)  # microseconds -> milliseconds
    return pd.DatetimeIndex(pd.to_datetime(s, unit="ms", utc=True))


def _parse_csv(raw: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(raw), header=None, names=KLINE_COLS)
    # some futures archives include a header row
    df = df[pd.to_numeric(df["open_time"], errors="coerce").notna()]
    df.index = _to_datetime(df["open_time"].astype("int64"))
    return df


def _get_zip(url: str, retries: int = 4) -> bytes | None:
    for attempt in range(retries):
        try:
            r = _session.get(url, timeout=60)
            if r.status_code == 404:
                return None  # not listed yet / not published yet
            r.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                return z.read(z.namelist()[0])
        except (requests.RequestException, zipfile.BadZipFile):
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    return None


def _months(start: datetime, end: datetime):
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def _rest_klines(market: str, symbol: str, interval: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    """Latest bars from the REST API, trying each endpoint for the market until one answers."""
    err = None
    for url in REST[market]:
        try:
            return _rest_klines_from(url, market, symbol, interval, start_ms, end_ms)
        except requests.RequestException as e:
            err = e
    raise err


def _rest_klines_from(url: str, market: str, symbol: str, interval: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    limit = 1000 if market == "spot" else 1500
    rows = []
    while start_ms < end_ms:
        r = _session.get(url, params={"symbol": symbol, "interval": interval, "startTime": start_ms,
                                      "endTime": end_ms, "limit": limit}, timeout=30)
        if r.status_code in (418, 429):
            time.sleep(int(r.headers.get("Retry-After", 5)))
            continue
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows.extend(batch)
        start_ms = batch[-1][0] + 1
        time.sleep(0.1)
    if not rows:
        return pd.DataFrame(columns=KLINE_COLS)
    df = pd.DataFrame(rows, columns=KLINE_COLS)
    df.index = _to_datetime(df["open_time"].astype("int64"))
    return df


def download(symbol: str, interval: str = "1h", start: str = "2017-01-01", end: str | None = None,
             market: str = "spot", use_cache: bool = True, verbose: bool = True) -> pd.DataFrame:
    symbol = symbol.upper().replace("/", "")
    if interval not in INTERVALS:
        raise ValueError(f"interval must be one of {sorted(INTERVALS)}")
    path = cache_path("binance", symbol, interval, market)
    cached = load_cache(path) if use_cache else None

    now = datetime.now(timezone.utc)
    start_dt = pd.Timestamp(start, tz="UTC").to_pydatetime()
    end_dt = pd.Timestamp(end, tz="UTC").to_pydatetime() if end else now
    fetch_from = start_dt
    if history_complete(path, cached, start_dt.replace(tzinfo=None)):
        # only fetch what is new since the last run
        fetch_from = max(start_dt, (cached.index[-1] - pd.Timedelta(days=1)).to_pydatetime())

    prefix = _vision_prefix(market)
    frames = []
    this_month = (now.year, now.month)
    for y, m in _months(fetch_from, min(end_dt, now)):
        if (y, m) == this_month:
            continue
        url = f"{VISION}/{prefix}/monthly/klines/{symbol}/{interval}/{symbol}-{interval}-{y}-{m:02d}.zip"
        raw = _get_zip(url)
        if raw is None:
            # month archive not published yet (it appears a few days into next month) -> use daily files
            if (y, m) >= ((now - timedelta(days=40)).year, (now - timedelta(days=40)).month):
                frames.extend(_daily_range(prefix, symbol, interval, datetime(y, m, 1, tzinfo=timezone.utc),
                                           min(end_dt, now)))
            continue
        frames.append(_parse_csv(raw))
        if verbose:
            print(f"  binance {symbol} {interval} {y}-{m:02d}: {len(frames[-1])} bars", flush=True)

    if end_dt >= datetime(*this_month, 1, tzinfo=timezone.utc):
        month_start = datetime(*this_month, 1, tzinfo=timezone.utc)
        frames.extend(_daily_range(prefix, symbol, interval, max(month_start, fetch_from), end_dt))
        # last ~2 days are not yet in the archives: use the REST API
        tail_from = now - timedelta(days=2)
        try:
            frames.append(_rest_klines(market, symbol, interval, int(tail_from.timestamp() * 1000),
                                       int(end_dt.timestamp() * 1000)))
        except requests.RequestException as e:
            if verbose:
                code = getattr(getattr(e, "response", None), "status_code", None)
                why = {451: "Binance blocks its API in your country", 403: "access refused"}.get(code, "")
                detail = f"HTTP {code}" + (f" - {why}" if why else "") if code else e.__class__.__name__
                print(f"  latest 1-2 days skipped ({detail}); using archives up to yesterday", flush=True)

    new = normalize(pd.concat(frames)) if frames else None
    out = merge(cached, new)
    if use_cache and len(out):
        save_cache(out, path, requested_start=start_dt.replace(tzinfo=None))
    out = out[(out.index >= pd.Timestamp(start_dt)) & (out.index <= pd.Timestamp(end_dt))]
    # drop the still-forming last bar
    if len(out) and end is None:
        out = out.iloc[:-1]
    return out


def _daily_range(prefix, symbol, interval, start: datetime, end: datetime):
    frames = []
    day = start.replace(hour=0, minute=0, second=0, microsecond=0)
    while day.date() < end.date():
        url = (f"{VISION}/{prefix}/daily/klines/{symbol}/{interval}/"
               f"{symbol}-{interval}-{day:%Y-%m-%d}.zip")
        raw = _get_zip(url)
        if raw is not None:
            frames.append(_parse_csv(raw))
        day += timedelta(days=1)
    return frames
