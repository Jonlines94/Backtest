"""Performance statistics."""
from __future__ import annotations

import numpy as np
import pandas as pd


def periods_per_year(index: pd.DatetimeIndex) -> float:
    """Empirical bars/year - works for 24/7 crypto and 252-day stock calendars alike."""
    if len(index) < 3:
        return 252.0
    years = (index[-1] - index[0]).total_seconds() / (365.25 * 86400)
    return (len(index) - 1) / years if years > 0 else 252.0


def max_drawdown(equity: pd.Series) -> tuple[float, pd.Timedelta]:
    peak = equity.cummax()
    dd = equity / peak - 1
    # longest time spent below a previous peak
    underwater = dd < 0
    longest = pd.Timedelta(0)
    if underwater.any():
        groups = (~underwater).cumsum()
        for _, g in equity[underwater].groupby(groups[underwater]):
            longest = max(longest, g.index[-1] - g.index[0])
    return float(dd.min()), longest


def drawdown_series(equity: pd.Series) -> pd.Series:
    return equity / equity.cummax() - 1


def compute(result) -> dict:
    eq = result.equity
    tr = result.trades
    rets = eq.pct_change().dropna()
    ppy = periods_per_year(eq.index)
    years = max((eq.index[-1] - eq.index[0]).total_seconds() / (365.25 * 86400), 1e-9)
    total = eq.iloc[-1] / eq.iloc[0] - 1
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1 if eq.iloc[-1] > 0 else -1.0
    vol = rets.std() * np.sqrt(ppy)
    sharpe = rets.mean() / rets.std() * np.sqrt(ppy) if rets.std() > 0 else 0.0
    downside = rets[rets < 0].std()
    sortino = rets.mean() / downside * np.sqrt(ppy) if downside and downside > 0 else 0.0
    mdd, mdd_dur = max_drawdown(eq)
    bench = result.benchmark
    b_total = bench.iloc[-1] / bench.iloc[0] - 1
    b_mdd, _ = max_drawdown(bench)

    n = len(tr)
    wins = tr[tr["pnl"] > 0] if n else tr
    losses = tr[tr["pnl"] <= 0] if n else tr
    gross_win = wins["pnl"].sum() if n else 0.0
    gross_loss = -losses["pnl"].sum() if n else 0.0
    out = {
        "start": str(eq.index[0].date()),
        "end": str(eq.index[-1].date()),
        "years": round(years, 2),
        "bars": len(eq),
        "final_equity": round(float(eq.iloc[-1]), 2),
        "total_return_%": round(100 * float(total), 2),
        "cagr_%": round(100 * float(cagr), 2),
        "volatility_%": round(100 * float(vol), 2),
        "sharpe": round(float(sharpe), 3),
        "sortino": round(float(sortino), 3),
        "max_drawdown_%": round(100 * mdd, 2),
        "longest_drawdown_days": round(mdd_dur.total_seconds() / 86400, 1),
        "calmar": round(float(cagr) / abs(mdd), 3) if mdd < 0 else 0.0,
        "trades": n,
        "trades_per_year": round(n / years, 1),
        "win_rate_%": round(100 * len(wins) / n, 2) if n else 0.0,
        "profit_factor": round(gross_win / gross_loss, 3) if gross_loss > 0 else (float("inf") if gross_win > 0 else 0.0),
        "avg_trade_%": round(100 * tr["return_pct"].mean(), 3) if n else 0.0,
        "avg_win_%": round(100 * wins["return_pct"].mean(), 3) if len(wins) else 0.0,
        "avg_loss_%": round(100 * losses["return_pct"].mean(), 3) if len(losses) else 0.0,
        "best_trade_%": round(100 * tr["return_pct"].max(), 2) if n else 0.0,
        "worst_trade_%": round(100 * tr["return_pct"].min(), 2) if n else 0.0,
        "expectancy": round(float(tr["pnl"].mean()), 2) if n else 0.0,
        "avg_bars_held": round(float(tr["bars_held"].mean()), 1) if n else 0.0,
        "exposure_%": round(100 * float((result.position != 0).mean()), 2),
        "fees_paid": round(float(tr["fees"].sum()), 2) if n else 0.0,
        "buy_hold_return_%": round(100 * float(b_total), 2),
        "buy_hold_max_dd_%": round(100 * b_mdd, 2),
    }
    return out


def monthly_returns(equity: pd.Series) -> pd.DataFrame:
    m = equity.resample("ME").last().pct_change()
    first = equity.resample("ME").last().iloc[0] / equity.iloc[0] - 1
    m.iloc[0] = first
    t = pd.DataFrame({"year": m.index.year, "month": m.index.month, "ret": m.to_numpy() * 100})
    table = t.pivot(index="year", columns="month", values="ret")
    yearly = equity.resample("YE").last()
    yr = yearly.pct_change()
    yr.iloc[0] = yearly.iloc[0] / equity.iloc[0] - 1
    table["Year"] = yr.to_numpy() * 100
    return table.round(2)
