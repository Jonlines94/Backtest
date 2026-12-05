"""Local parquet cache + shared helpers for OHLCV data.

Every loader returns the same shape: a DataFrame indexed by a UTC
DatetimeIndex named "time" with float columns open, high, low, close, volume.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["open", "high", "low", "close", "volume"]
from ..paths import CACHE as CACHE_DIR

# canonical timeframe -> pandas offset alias
TF_PANDAS = {
    "1m": "1min", "3m": "3min", "5m": "5min", "15m": "15min", "30m": "30min",
    "1h": "1h", "2h": "2h", "4h": "4h", "6h": "6h", "8h": "8h", "12h": "12h",
    "1d": "1D", "1w": "W-MON",
}


def tf_to_timedelta(tf: str) -> pd.Timedelta:
    if tf == "1w":
        return pd.Timedelta(days=7)
    return pd.Timedelta(TF_PANDAS[tf])


def cache_path(source: str, symbol: str, timeframe: str, extra: str = "") -> Path:
    safe = symbol.replace("/", "-").replace("^", "_").replace("=", "_")
    name = f"{source}{('_' + extra) if extra else ''}_{safe}_{timeframe}.parquet"
    return CACHE_DIR / name


def load_cache(path: Path) -> pd.DataFrame | None:
    if path.exists():
        return pd.read_parquet(path)
    return None


def save_cache(df: pd.DataFrame, path: Path, requested_start=None) -> None:
    """Write the cache. Never shrinks it: new data is always merged into what exists."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp)
    tmp.replace(path)  # atomic: a crash mid-write never corrupts the history
    if requested_start is not None:
        meta = load_meta(path)
        old = meta.get("requested_start")
        new = str(pd.Timestamp(requested_start).date())
        meta["requested_start"] = min(old, new) if old else new
        meta["bars"] = len(df)
        meta["first"], meta["last"] = (str(df.index[0]), str(df.index[-1])) if len(df) else (None, None)
        path.with_suffix(".json").write_text(json.dumps(meta, indent=1))


def load_meta(path: Path) -> dict:
    m = path.with_suffix(".json")
    return json.loads(m.read_text()) if m.exists() else {}


def history_complete(path: Path, cached: pd.DataFrame | None, start) -> bool:
    """True when the cache already covers everything from `start` (or from listing, if later)."""
    if cached is None or not len(cached):
        return False
    req = load_meta(path).get("requested_start")
    if req and pd.Timestamp(req) <= pd.Timestamp(start):
        return True
    return cached.index[0].tz_localize(None) <= pd.Timestamp(start) + pd.Timedelta(days=31)


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Sort, de-duplicate, coerce types, drop impossible bars."""
    df = df[COLUMNS].astype(float)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    df.index.name = "time"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df[(df["high"] >= df["low"]) & (df["close"] > 0)]
    return df


def merge(old: pd.DataFrame | None, new: pd.DataFrame | None) -> pd.DataFrame:
    parts = [d for d in (old, new) if d is not None and len(d)]
    if not parts:
        return pd.DataFrame(columns=COLUMNS, index=pd.DatetimeIndex([], tz="UTC", name="time"))
    return normalize(pd.concat(parts))


def resample(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Build higher timeframes from lower ones (e.g. 1m -> 4h) to keep full history."""
    rule = TF_PANDAS[timeframe]
    out = df.resample(rule, label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    )
    return out.dropna(subset=["open"])


def quality_report(df: pd.DataFrame, timeframe: str | None = None) -> dict:
    """Quick sanity check: gaps, flat bars, duplicates."""
    rep = {
        "bars": len(df),
        "start": str(df.index[0]) if len(df) else None,
        "end": str(df.index[-1]) if len(df) else None,
    }
    if len(df) > 1:
        deltas = df.index.to_series().diff().dropna()
        step = tf_to_timedelta(timeframe) if timeframe else deltas.median()
        gaps = deltas[deltas > step * 1.5]
        rep["expected_step"] = str(step)
        rep["gaps"] = int(len(gaps))
        rep["largest_gap"] = str(gaps.max()) if len(gaps) else "0"
        rep["zero_volume_bars"] = int((df["volume"] == 0).sum())
        rep["flat_bars"] = int((df["high"] == df["low"]).sum())
    return rep


def synthetic(bars: int = 20_000, timeframe: str = "1h", seed: int = 7,
              start: str = "2018-01-01") -> pd.DataFrame:
    """Regime-switching random walk, used for tests and demos (no network needed)."""
    rng = np.random.default_rng(seed)
    regime = np.repeat(rng.choice([-1, 0, 1], size=bars // 500 + 1), 500)[:bars]
    drift = regime * 0.0004
    vol = 0.006 + 0.004 * (rng.random(bars // 1000 + 1).repeat(1000)[:bars])
    rets = drift + vol * rng.standard_normal(bars)
    close = 100 * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[100.0], close[:-1]])
    spread = np.abs(rng.standard_normal(bars)) * vol * close
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    idx = pd.date_range(start, periods=bars, freq=TF_PANDAS[timeframe], tz="UTC", name="time")
    vol_ = rng.integers(100, 10_000, bars).astype(float)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol_}, index=idx)
