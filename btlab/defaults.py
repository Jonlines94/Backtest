"""Default btlab_config.yaml, written next to the EXE on first run."""

DEFAULT_CONFIG = """\
# btlab settings - edit freely (menu option 8 opens this file).
#
# MAXIMUM HISTORY: leave out `start` and every source pulls everything it has:
#   Binance -> since the pair was listed (2017+), MT5 -> as far back as your broker's server goes,
#   Yahoo   -> since the stock listed (daily). Downloaded data is cached and only ever appended to,
#   so the history keeps growing every time btlab runs (even Yahoo intraday, which normally
#   only offers ~2 years).

engine:                    # defaults for every market (override per market below)
  initial_capital: 10000
  position_size: 1.0       # fraction of equity per trade
  allow_short: true

walk_forward:              # the honest test: optimise on the past, trade the unseen future
  folds: 6
  train_ratio: 0.7
  anchored: false
  metric: sharpe           # sharpe | sortino | calmar | cagr_% | profit_factor
  min_trades: 5

auto:
  every_hours: 24          # how often auto mode refreshes data + re-tests + appends to the log

update:                    # in-app updates from GitHub Releases
  repo: Jonlines94/backtest
  check_on_start: true     # menu tells you when a new version is out (press U to install)
  auto_install: true       # auto mode / scheduled runs install new versions by themselves

portfolio:                 # Portfolio page / `btlab portfolio`: one pot of money across all these assets
  name: main
  capital: 10000
  strategy: best           # best | compare | any strategy name (see Backtest Lab list)
  mode: walkforward        # walkforward (honest) | backtest (in-sample)
  rebalance: monthly       # none | weekly | monthly | quarterly | yearly
  in_auto: true            # auto mode / schedule also re-tests the portfolio and logs it
  assets:                  # weight in % (leave out = share the rest equally)
    - {symbol: SPY,     source: yahoo,   timeframe: 1d, weight: 30, allow_short: false}
    - {symbol: NVDA,    source: yahoo,   timeframe: 1d, weight: 15, allow_short: false}
    - {symbol: AAPL,    source: yahoo,   timeframe: 1d, weight: 15, allow_short: false}
    - {symbol: BTCUSDT, source: binance, timeframe: 4h, weight: 25}
    - {symbol: ETHUSDT, source: binance, timeframe: 4h, weight: 15}

strategies: all            # or a list: [sma_cross, donchian_breakout, rsi_reversion]

markets:
  # ---------------- crypto (Binance, no API key needed)
  - {source: binance, symbol: BTCUSDT, timeframe: 4h}
  - {source: binance, symbol: ETHUSDT, timeframe: 4h}
  - {source: binance, symbol: BNBUSDT, timeframe: 4h}
  - {source: binance, symbol: SOLUSDT, timeframe: 4h}
  - {source: binance, symbol: XRPUSDT, timeframe: 1d}
  # USDT-M perpetual futures: lower fees, add funding (~0.01% per 8h = 0.00005 per 4h bar)
  - {source: binance-um, symbol: BTCUSDT, timeframe: 4h, funding_per_bar: 0.00005}

  # ---------------- stocks / ETFs (Yahoo, split & dividend adjusted)
  - {source: yahoo, symbol: SPY,  timeframe: 1d, allow_short: false}
  - {source: yahoo, symbol: QQQ,  timeframe: 1d, allow_short: false}
  - {source: yahoo, symbol: AAPL, timeframe: 1d, allow_short: false}
  - {source: yahoo, symbol: NVDA, timeframe: 1d, allow_short: false}
  - {source: yahoo, symbol: MSFT, timeframe: 1d, allow_short: false}

  # ---------------- MT5 (set enabled: true; MT5 terminal must be installed & logged in)
  # In MT5 first set Tools > Options > Charts > Max bars in chart = Unlimited.
  # server_utc_offset = your broker's server time minus UTC (often 2 or 3).
  # Costs on MT5 are mostly spread -> put it in slippage (EURUSD 1 pip ~ 0.0001).
  - {source: mt5, symbol: EURUSD, timeframe: 1h, server_utc_offset: 2, commission: 0.0, slippage: 0.00005, enabled: false}
  - {source: mt5, symbol: XAUUSD, timeframe: 1h, server_utc_offset: 2, commission: 0.0, slippage: 0.0001, enabled: false}
  - {source: mt5, symbol: US500,  timeframe: 1h, server_utc_offset: 2, commission: 0.0, slippage: 0.0001, enabled: false}

  # ---------------- TradingView exports (chart menu > Export chart data). symbol = file path
  # - {source: csv, symbol: "C:/btlab/exports/BINANCE_BTCUSDT, 60.csv", timeframe: 4h}
"""
