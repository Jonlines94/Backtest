"""Bar-by-bar execution engine.

Realism rules:
  * Signals are computed on bar t's close and filled at bar t+1's OPEN (no look-ahead).
  * Commission (per side, fraction of notional) and slippage (fraction of price,
    against you) are charged on every fill. Use slippage to model the spread too.
  * Stop-loss / take-profit are checked intrabar against high/low. If the bar gaps
    through the stop, the fill is at the open (worse). If SL and TP are both touched
    in one bar, the stop is assumed to hit first (pessimistic).
  * After a stop/target exit the strategy must give a new signal before re-entering.
  * Optional funding/swap cost per bar held (crypto perpetuals, CFD overnight swaps).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field

import numpy as np
import pandas as pd

from . import indicators as ta


@dataclass
class Config:
    initial_capital: float = 10_000.0
    commission: float = 0.001        # per side, 0.001 = 0.1% (Binance spot taker)
    slippage: float = 0.0005         # per fill, fraction of price
    allow_short: bool = True
    position_size: float = 1.0       # fraction of equity per trade when risk_per_trade is 0
    risk_per_trade: float = 0.0      # e.g. 0.01 = risk 1% of equity to the stop (needs a stop)
    max_leverage: float = 1.0        # cap on notional / equity
    fractional: bool = True          # False -> whole units only (stocks)
    sl_pct: float = 0.0              # stop-loss as fraction of entry, 0 = off
    tp_pct: float = 0.0
    sl_atr: float = 0.0              # stop-loss in ATR multiples, 0 = off
    tp_atr: float = 0.0
    trail_atr: float = 0.0           # trailing stop in ATR multiples, 0 = off
    atr_period: int = 14
    funding_per_bar: float = 0.0     # cost per bar held, fraction of notional

    def to_dict(self):
        return asdict(self)


@dataclass
class Result:
    equity: pd.Series
    position: pd.Series
    trades: pd.DataFrame
    benchmark: pd.Series
    config: Config
    params: dict = field(default_factory=dict)
    _stats: dict | None = None

    @property
    def stats(self) -> dict:
        if self._stats is None:
            from .metrics import compute
            self._stats = compute(self)
        return self._stats

    @property
    def returns(self) -> pd.Series:
        return self.equity.pct_change().fillna(0.0)


TRADE_COLS = ["entry_time", "exit_time", "side", "entry_price", "exit_price", "units", "pnl",
              "return_pct", "equity_return", "fees", "bars_held", "exit_reason"]


def run(df: pd.DataFrame, signal: pd.Series, cfg: Config | None = None, params: dict | None = None) -> Result:
    cfg = cfg or Config()
    n = len(df)
    o, h, l, c = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    sig = np.nan_to_num(np.sign(signal.reindex(df.index).to_numpy(dtype=float)), nan=0.0)
    if not cfg.allow_short:
        sig[sig < 0] = 0.0
    desired = np.concatenate([[0.0], sig[:-1]])  # decided at close t-1, executed at open t

    need_atr = cfg.sl_atr or cfg.tp_atr or cfg.trail_atr
    atr_prev = (np.concatenate([[np.nan], ta.atr(df, cfg.atr_period).to_numpy()[:-1]])
                if need_atr else np.full(n, np.nan))

    cash = cfg.initial_capital
    units = 0.0
    entry_px = stop = target = 0.0
    entry_i = 0
    entry_fees = 0.0
    entry_equity = 0.0
    blocked = 0.0
    bust = False
    equity = np.empty(n)
    pos_arr = np.zeros(n)
    trades = []
    slip, comm = cfg.slippage, cfg.commission

    def fill_price(px, buying):
        return px * (1 + slip) if buying else px * (1 - slip)

    def close_position(i, raw_px, reason):
        nonlocal cash, units, entry_fees
        side = 1.0 if units > 0 else -1.0
        px = fill_price(raw_px, buying=units < 0)
        fee = abs(units) * px * comm
        cash += units * px - fee
        pnl = units * (px - entry_px) - entry_fees - fee
        trades.append((df.index[entry_i], df.index[i], "long" if side > 0 else "short", entry_px, px,
                       abs(units), pnl, side * (px / entry_px - 1), pnl / entry_equity if entry_equity else 0.0,
                       entry_fees + fee, i - entry_i, reason))
        units = 0.0
        entry_fees = 0.0

    def open_position(i, direction):
        nonlocal cash, units, entry_px, stop, target, entry_i, entry_fees, entry_equity
        eq = cash
        if eq <= 0:
            return
        px = fill_price(o[i], buying=direction > 0)
        a = atr_prev[i]
        stop_dist = 0.0
        if cfg.sl_atr and not np.isnan(a):
            stop_dist = cfg.sl_atr * a
        elif cfg.sl_pct:
            stop_dist = cfg.sl_pct * px
        if cfg.risk_per_trade and stop_dist > 0:
            qty = eq * cfg.risk_per_trade / stop_dist
        else:
            qty = eq * cfg.position_size / px
        qty = min(qty, eq * cfg.max_leverage / px)
        if not cfg.fractional:
            qty = np.floor(qty)
        if qty <= 0:
            return
        fee = qty * px * comm
        units = direction * qty
        cash -= units * px + fee
        entry_px, entry_i, entry_fees, entry_equity = px, i, fee, eq
        stop = px - direction * stop_dist if stop_dist > 0 else (0.0 if direction > 0 else np.inf)
        tp_dist = (cfg.tp_atr * a) if (cfg.tp_atr and not np.isnan(a)) else (cfg.tp_pct * px if cfg.tp_pct else 0.0)
        target = px + direction * tp_dist if tp_dist > 0 else (np.inf if direction > 0 else 0.0)

    for i in range(n):
        want = desired[i]
        if blocked and want != blocked:
            blocked = 0.0
        if blocked:
            want = 0.0
        if bust:
            want = 0.0
        cur = np.sign(units)

        # 1) act on the previous bar's signal at this bar's open
        if want != cur:
            if cur != 0:
                close_position(i, o[i], "signal")
            if want != 0:
                open_position(i, want)

        # 2) intrabar stop-loss / take-profit
        if units > 0:
            if l[i] <= stop:
                close_position(i, min(o[i], stop), "stop"); blocked = 1.0
            elif h[i] >= target:
                close_position(i, max(o[i], target), "target"); blocked = 1.0
        elif units < 0:
            if h[i] >= stop:
                close_position(i, max(o[i], stop), "stop"); blocked = -1.0
            elif l[i] <= target:
                close_position(i, min(o[i], target), "target"); blocked = -1.0

        # 3) holding costs + trailing stop update (applies from next bar)
        if units != 0:
            if cfg.funding_per_bar:
                cost = abs(units) * c[i] * cfg.funding_per_bar
                cash -= cost
                entry_fees += cost
            if cfg.trail_atr:
                a_now = atr_prev[i + 1] if i + 1 < n else np.nan
                if not np.isnan(a_now):
                    if units > 0:
                        stop = max(stop, c[i] - cfg.trail_atr * a_now)
                    else:
                        stop = min(stop, c[i] + cfg.trail_atr * a_now)

        equity[i] = cash + units * c[i]
        pos_arr[i] = np.sign(units)
        if equity[i] <= 0 and not bust:
            bust = True
            if units != 0:
                close_position(i, c[i], "liquidated")
            equity[i] = cash

    if units != 0:
        close_position(n - 1, c[-1], "end")
        equity[-1] = cash

    eq = pd.Series(equity, index=df.index, name="equity")
    bench = pd.Series(cfg.initial_capital * c / o[0], index=df.index, name="buy_hold")
    tr = pd.DataFrame(trades, columns=TRADE_COLS)
    return Result(eq, pd.Series(pos_arr, index=df.index, name="position"), tr, bench, cfg, params or {})


def backtest(df: pd.DataFrame, strategy, params: dict | None = None, cfg: Config | None = None) -> Result:
    """Convenience: build signals from a registered strategy (name or object) and run."""
    from .strategies import get
    strat = get(strategy) if isinstance(strategy, str) else strategy
    params = {**strat.defaults, **(params or {})}
    return run(df, strat(df, **params), strat.config(cfg or Config()), params)
