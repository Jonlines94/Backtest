"""The growing log.

Every update/scan run APPENDS to files in logs/ (nothing is ever overwritten):

  btlab.log            - human-readable activity log (what ran, what was downloaded, errors)
  data_log.csv         - per run, per market: bars held, first/last bar -> proves history keeps growing
  results_history.csv  - per run, per market x strategy: walk-forward (out-of-sample) stats, the
                         parameters currently chosen, the strategy's CURRENT signal and price
  history.html         - dashboard built from the above, including a FORWARD paper-trading record:
                         the signals logged at each run, scored against the prices that came after.
                         That is the only test no backtest can fake - it is genuinely unseen data.
"""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

import numpy as np
import pandas as pd

from . import paths

RESULTS = paths.LOGS / "results_history.csv"
DATA = paths.LOGS / "data_log.csv"
HISTORY_HTML = paths.LOGS / "history.html"

_log: logging.Logger | None = None


def log() -> logging.Logger:
    global _log
    if _log is None:
        paths.ensure()
        _log = logging.getLogger("btlab")
        _log.setLevel(logging.INFO)
        h = RotatingFileHandler(paths.LOGS / "btlab.log", maxBytes=5_000_000, backupCount=10, encoding="utf-8")
        h.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-7s %(message)s", "%Y-%m-%d %H:%M:%S"))
        _log.addHandler(h)
    return _log


def _append(path, rows: list[dict]) -> None:
    if not rows:
        return
    paths.ensure()
    new = pd.DataFrame(rows)
    if path.exists():
        old_cols = pd.read_csv(path, nrows=0).columns.tolist()
        if old_cols != new.columns.tolist():  # schema changed -> rewrite with union of columns
            merged = pd.concat([pd.read_csv(path), new], ignore_index=True)
            merged.to_csv(path, index=False)
            return
    new.to_csv(path, mode="a", header=not path.exists(), index=False)


def append_data(rows: list[dict]) -> None:
    _append(DATA, rows)


def append_results(rows: list[dict]) -> None:
    _append(RESULTS, rows)


# ----------------------------------------------------------------- forward (paper) record
def forward_record(results: pd.DataFrame) -> pd.DataFrame:
    """Score each logged signal against the next logged price for the same market/strategy.

    Between run k and run k+1 the strategy was (per its log) holding `signal_k`, so the
    forward return over that interval is signal_k * (price_{k+1} / price_k - 1).
    """
    if results.empty or "signal" not in results:
        return pd.DataFrame()
    r = results.dropna(subset=["signal", "last_price"]).copy()
    r["run_time"] = pd.to_datetime(r["run_time"], utc=True)
    out = []
    for (mkt, tf, strat), g in r.sort_values("run_time").groupby(["market", "timeframe", "strategy"]):
        g = g.drop_duplicates("run_time")
        if len(g) < 2:
            continue
        price = g["last_price"].to_numpy(float)
        sig = g["signal"].to_numpy(float)
        rets = sig[:-1] * (price[1:] / price[:-1] - 1)
        eq = np.cumprod(1 + rets)
        bh = price[-1] / price[0] - 1
        peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))
        out.append({"market": mkt, "timeframe": tf, "strategy": strat,
                    "tracking_since": g["run_time"].iloc[0].strftime("%Y-%m-%d"),
                    "runs_logged": len(g), "forward_return_%": round(100 * (eq[-1] - 1), 2),
                    "forward_max_dd_%": round(100 * float((np.concatenate([[1.0], eq]) / peak - 1).min()), 2),
                    "buy_hold_same_period_%": round(100 * bh, 2), "current_signal": int(sig[-1]),
                    "_times": g["run_time"].iloc[1:].tolist(), "_eq": eq.tolist()})
    return pd.DataFrame(out).sort_values("forward_return_%", ascending=False) if out else pd.DataFrame()


def build_history_report() -> str | None:
    if not RESULTS.exists():
        return None
    import plotly.graph_objects as go

    res = pd.read_csv(RESULTS)
    res["run_time"] = pd.to_datetime(res["run_time"], utc=True)
    last_run = res["run_time"].max()
    latest = res[res["run_time"] == last_run].sort_values("oos_sharpe", ascending=False)
    parts = []

    fwd = forward_record(res)
    if not fwd.empty:
        fig = go.Figure()
        for row in fwd.head(12).to_dict("records"):
            fig.add_trace(go.Scatter(x=row["_times"], y=(np.array(row["_eq"]) - 1) * 100, mode="lines+markers",
                                     name=f"{row['market']} {row['timeframe']} {row['strategy']}"))
        fig.update_layout(title="Forward (live, unseen) paper record - top 12, return %", height=460,
                          template="plotly_white", margin=dict(l=50, r=20, t=50, b=30))
        parts.append(fig.to_html(full_html=False, include_plotlyjs=True))
        parts.append("<h2>Forward paper-trading record (signals logged at each run, scored on later prices)</h2>"
                     + fwd.drop(columns=["_times", "_eq"]).to_html(index=False, border=0))
    js = not parts

    key = res["market"] + " " + res["timeframe"] + " " + res["strategy"]
    top = latest.head(10)
    top_keys = set(top["market"] + " " + top["timeframe"] + " " + top["strategy"])
    fig = go.Figure()
    for k, g in res[key.isin(top_keys)].groupby(key[key.isin(top_keys)]):
        fig.add_trace(go.Scatter(x=g["run_time"], y=g["oos_sharpe"], mode="lines+markers", name=k))
    fig.update_layout(title="Walk-forward (out-of-sample) Sharpe at each run - is the edge holding up?",
                      height=420, template="plotly_white", margin=dict(l=50, r=20, t=50, b=30))
    parts.append(fig.to_html(full_html=False, include_plotlyjs=js))

    if DATA.exists():
        d = pd.read_csv(DATA)
        d["run_time"] = pd.to_datetime(d["run_time"], utc=True)
        fig = go.Figure()
        for (m, tf), g in d.groupby(["market", "timeframe"]):
            fig.add_trace(go.Scatter(x=g["run_time"], y=g["bars"], mode="lines+markers", name=f"{m} {tf}"))
        fig.update_layout(title="History size (bars) per market - grows every run", height=360,
                          template="plotly_white", margin=dict(l=50, r=20, t=50, b=30))
        parts.append(fig.to_html(full_html=False, include_plotlyjs=False))

    cols = ["market", "timeframe", "strategy", "oos_sharpe", "oos_cagr_%", "oos_max_dd_%", "oos_trades",
            "profit_factor", "wf_efficiency", "signal", "last_price", "data_from", "data_to", "params"]
    latest_tbl = latest[[c for c in cols if c in latest]].to_html(index=False, border=0)
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>btlab history</title>
<style>body{{font-family:system-ui,Segoe UI,sans-serif;max-width:1400px;margin:24px auto;padding:0 16px;color:#111827}}
table{{border-collapse:collapse;font-size:12.5px}}td,th{{padding:4px 9px;border-bottom:1px solid #eee;text-align:right}}
h2{{font-size:17px;margin-top:28px}}</style></head><body>
<h1>btlab - running log</h1><p>{res['run_time'].nunique()} runs logged since {res['run_time'].min():%Y-%m-%d %H:%M} UTC.
Last run {last_run:%Y-%m-%d %H:%M} UTC. Signal: 1 = long, -1 = short, 0 = flat.</p>
<h2>Latest run - walk-forward leaderboard</h2>{latest_tbl}
{''.join(parts)}</body></html>"""
    HISTORY_HTML.write_text(page, encoding="utf-8")
    return str(HISTORY_HTML)
