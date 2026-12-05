"""Load CSVs exported from TradingView (chart menu > "Export chart data...").

TradingView exports only the bars currently loaded on the chart, so scroll back
(or use "Go to date" / bar replay) to load as much history as your plan allows
before exporting. Both export time formats work: UNIX timestamps and ISO strings.

Also works for any generic OHLCV CSV (MT5 History Center exports, Dukascopy, etc.)
"""
from __future__ import annotations

import pandas as pd

from .store import normalize

ALIASES = {
    "time": ["time", "date", "datetime", "timestamp", "<date>", "open_time", "gmt time", "local time"],
    "open": ["open", "<open>", "o"],
    "high": ["high", "<high>", "h"],
    "low": ["low", "<low>", "l"],
    "close": ["close", "<close>", "c", "adj close"],
    "volume": ["volume", "<vol>", "<tickvol>", "vol", "tick_volume", "v"],
}


def load(path: str, tz: str = "UTC", sep: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(path, sep=sep, engine="python")
    lower = {c.lower().strip(): c for c in df.columns}
    cols = {}
    for key, names in ALIASES.items():
        for n in names:
            if n in lower:
                cols[key] = lower[n]
                break
    # MT5 exports split <DATE> and <TIME>
    if "<date>" in lower and "<time>" in lower:
        df["__t"] = df[lower["<date>"]].astype(str) + " " + df[lower["<time>"]].astype(str)
        cols["time"] = "__t"
    missing = {"time", "open", "high", "low", "close"} - cols.keys()
    if missing:
        raise ValueError(f"CSV {path} is missing columns {missing}; found {list(df.columns)}")

    t = df[cols["time"]]
    if pd.api.types.is_numeric_dtype(t):
        first = float(t.iloc[0])
        unit = "ns" if first > 1e17 else "us" if first > 1e14 else "ms" if first > 1e11 else "s"
        idx = pd.to_datetime(t, unit=unit, utc=True)
    else:
        idx = pd.to_datetime(t, utc=False, format="mixed")
        idx = idx.dt.tz_localize(tz) if idx.dt.tz is None else idx
    out = pd.DataFrame({k: pd.to_numeric(df[cols[k]], errors="coerce") for k in ["open", "high", "low", "close"]})
    out["volume"] = pd.to_numeric(df[cols["volume"]], errors="coerce").fillna(0) if "volume" in cols else 0.0
    out.index = pd.DatetimeIndex(idx)
    return normalize(out)
