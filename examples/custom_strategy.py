"""Write your own strategy and test it the same way as the built-ins.

Run:  python examples/custom_strategy.py
"""
import numpy as np
import pandas as pd

from btlab import indicators as ta
from btlab import montecarlo, report
from btlab.data import get_data
from btlab.engine import Config, backtest
from btlab.optimize import walk_forward
from btlab.strategies import strategy


@strategy(grid={"trend": [100, 200], "rsi_len": [2, 3, 5], "buy_below": [5, 10, 20]})
def trend_pullback(df, trend=200, rsi_len=2, buy_below=10, sell_above=70):
    """Buy short-term dips (low RSI) only while price is above its long-term trend."""
    up = df["close"] > ta.sma(df["close"], trend)
    r = ta.rsi(df["close"], rsi_len)
    pos = pd.Series(np.nan, index=df.index)
    pos[up & (r < buy_below)] = 1.0          # entry
    pos[(r > sell_above) | ~up] = 0.0        # exit
    return pos.ffill().fillna(0.0)           # hold between entry and exit


if __name__ == "__main__":
    # swap for: get_data("binance", "BTCUSDT", "4h")  |  get_data("yahoo", "SPY", "1d")
    #           get_data("mt5", "XAUUSD", "1h", server_utc_offset=2)  |  get_data("csv", "my_tv_export.csv", "1h")
    df = get_data("synthetic", "DEMO", "1h")
    cfg = Config(commission=0.001, slippage=0.0005, allow_short=False, sl_atr=3.0)

    res = backtest(df, "trend_pullback", cfg=cfg)
    print("Full-history backtest:", {k: res.stats[k] for k in ("cagr_%", "sharpe", "max_drawdown_%", "trades")})

    wf = walk_forward(df, "trend_pullback", cfg, folds=5)
    print("Walk-forward OOS:", {k: wf["oos"].stats[k] for k in ("cagr_%", "sharpe", "max_drawdown_%", "trades")})

    mc = montecarlo.simulate(wf["oos"].trades)
    print(report.build(wf["oos"], "trend_pullback walk-forward", "reports/trend_pullback_wf.html",
                       price=df, mc=mc if "error" not in mc else None, wf=wf))
