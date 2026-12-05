# btlab: backtesting lab for stocks, FX/CFDs and crypto

One engine, several data sources, and an honest testing workflow:

| Source | What you get | Depth |
|---|---|---|
| **Binance** (`binance`, `binance-um`, `binance-cm`) | Spot / USDT-M / COIN-M futures, 1m to 1w | **Full history since listing** (2017+), downloaded from Binance's public bulk archive. No API key needed. |
| **MT5** (`mt5`) | Forex, gold, indices, stock CFDs: whatever your broker offers | As deep as your broker's server holds (often 10–20+ yrs of H1/D1) |
| **Yahoo** (`yahoo`) | Stocks / ETFs / indices, split- and dividend-adjusted | Daily: decades. Hourly: 2 yrs. Minutes: days. |
| **TradingView** (`csv`) | Any chart you can export | Whatever is loaded on the chart when you export |

All data is cached in `data_cache/` as parquet. Re-runs only download new bars.

---

## 0. The EXE (recommended)

You can build `btlab.exe` in either of two ways:

* **On your PC:** install Python 3.10+ from python.org once, ticking *"Add python.exe to PATH"*. Then double-click **`build_exe.bat`**. After a few minutes you get `dist\btlab.exe`.
* **No Python at all:** push this folder to a GitHub repo, open **Actions → Build btlab.exe → Run workflow**, and download the `btlab-exe` artifact from the finished run. The workflow also runs the tests and a smoke test of the EXE.

Put `btlab.exe` in its own folder, for example `C:\btlab\`, and double-click it. The **btlab desktop app** opens with these pages:

| Page | What it does |
|---|---|
| **Dashboard** | Update all data, run the full walk-forward test, start or stop auto mode, set the Windows schedule, and see the latest leaderboard with what each strategy says to do *now* (LONG/SHORT/FLAT). An update banner appears when a new version is released. |
| **Portfolio** | Start with a set amount (e.g. $10,000), add stocks and crypto (type `AAPL, NVDA, BTCUSDT:20`), set weights, and test the whole portfolio at once. Choose **Best per asset** (walk-forward picks the best strategy for each asset), **Compare ALL strategies** (every strategy run as the whole portfolio, ranked and charted together), or one strategy. You get a portfolio value chart against buy & hold, a drawdown chart, per-asset results and what each asset says to do now. Rebalancing can be monthly, quarterly, weekly, yearly or off. |
| **Markets** | Add, remove, or switch on/off the markets to download and test (Binance, Yahoo, MT5, TradingView CSV). Saved to `btlab_config.yaml`. |
| **Backtest Lab** | Test one market and strategy: walk-forward, optimise or single backtest, with costs, stops and Monte Carlo. The interactive report opens in your browser. |
| **Forward Record** | The live paper-trading record built up run after run. |
| **Log** | Live output of everything btlab is doing. |

The same EXE also works as a command-line tool, for scheduled runs or scripting: for example `btlab.exe auto --once`, `btlab.exe scan`, or `btlab.exe backtest ...`. When started from a command prompt it prints there. Otherwise it writes to `logs\console.log`.

Everything lives next to the EXE and only ever grows:

```
C:\btlab\btlab.exe
C:\btlab\btlab_config.yaml        markets & settings (created on first run)
C:\btlab\data_cache\              all downloaded history; new bars are appended, never trimmed
C:\btlab\reports\                 HTML reports + latest leaderboard
C:\btlab\logs\btlab.log           activity log (what ran, what downloaded, errors)
C:\btlab\logs\data_log.csv        bars held per market at every run, showing the history growing
C:\btlab\logs\results_history.csv every run's walk-forward results + each strategy's signal and price at that moment
C:\btlab\logs\history.html        dashboard: leaderboard, edge-over-time, FORWARD paper-trading record
```

### Updates (built into the app)
btlab updates itself from this repo's GitHub Releases:
* **App:** at startup btlab checks for a new version and shows a blue *New version available* banner. Click **Install update**, or use **Check for updates** on the Dashboard.
* **Auto mode / scheduled runs:** a new version is installed automatically before the next run.
* **Command line:** `btlab.exe self-update` installs a new version, and `btlab.exe self-update --check` only checks. `btlab.exe --version` shows the installed version.

An update replaces **only btlab.exe**. Your data cache, logs, reports and `btlab_config.yaml` are kept. The download is verified with the SHA-256 checksum published with the release. If anything fails, the old EXE stays in place.

**To publish an update:** in the repo on GitHub, go to **Actions → Build btlab.exe → Run workflow**, type the new version (for example `0.2.0`) and click **Run**. Alternatively, push a version tag:
```bash
git tag v0.2.0
```
```bash
git push origin v0.2.0
```
GitHub Actions builds and tests the EXE stamped with that version and publishes it as a Release. Every running copy of btlab picks it up. Update settings are under `update:` in `btlab_config.yaml`. If you make the repo private, add a read-only `token` there.

### The log that builds over time
Every run of options 2, 3 or 4 appends to `results_history.csv`. Over weeks and months this gives you:
1. **More history:** each run fetches the newest bars. Yahoo intraday data, which normally only covers ~2 years, keeps accumulating in the cache past that limit.
2. **Edge-over-time:** a chart of each strategy's out-of-sample Sharpe at every run, so you can see whether an edge is holding up or decaying.
3. **A forward paper-trading record:** each run logs what every strategy says to do *right now* (long/flat/short) and the price. The next run scores that call against what the price actually did. This is the one test that can't be curve-fitted, because the data didn't exist when the call was made.

For a regular, continuous record, use **option 4**, which creates a Windows scheduled task running `btlab.exe auto --once` daily or every N hours. You can also leave **option 3** running.

The same functions are available from the command line: `btlab.exe scan`, `btlab.exe update`, `btlab.exe auto --every-hours 6`, `btlab.exe schedule --at 07:00`, `btlab.exe history --open`. All the commands below also work as `btlab.exe <command>` in place of `python -m btlab <command>`.

**MT5 markets** are in `btlab_config.yaml` with `enabled: false`. Set them to `true` once your MT5 terminal is installed and logged in.

---

## 1. Install from source (alternative to the EXE)

```bash
cd backtester
python -m venv .venv
```

```bash
.venv\Scripts\activate
```

```bash
pip install -e ".[stocks,mt5,gui]"
```

Check it works with no internet or accounts:

```bash
python -m btlab backtest --source synthetic -s sma_cross --mc
```

## 2. Get as much data as possible

```bash
# Binance: every 1m bar of BTC since 2017 (~4.5M bars, a few minutes, cached)
python -m btlab download --source binance --symbol BTCUSDT -t 1m --start 2017-01-01
```

```bash
# ...then any higher timeframe is built from that 1m cache, no re-download
python -m btlab backtest --source binance --symbol BTCUSDT -t 4h --build-from 1m -s donchian_breakout
```

```bash
# MT5 (terminal open and logged in). FIRST set Tools > Options > Charts > Max bars in chart = Unlimited
python -m btlab download --source mt5 --symbol XAUUSD -t 1h --start 2005-01-01 --utc-offset 2
```

```bash
# Stocks
python -m btlab download --source yahoo --symbol SPY -t 1d
```

```bash
# TradingView: chart menu > Export chart data... (scroll back first to load more bars)
python -m btlab backtest --source csv --symbol "C:\exports\BINANCE_ETHUSDT, 60.csv" -t 4h -s supertrend
```

`download` prints a data-quality report (gaps, flat bars, zero volume). Check it before you trust a result.

**MT5 tips:** `--utc-offset` is your broker's server-time offset to UTC (most are +2 in winter and +3 in summer). Many brokers hold far more H1/D1 history than M1. If history looks short, open that chart in MT5 and press Home to scroll back, which forces the terminal to download it.

## 3. The workflow

```bash
python -m btlab strategies
```

**a) Single backtest** gives an HTML report with equity, drawdown, trades, monthly returns and Monte Carlo:
```bash
python -m btlab backtest --source binance --symbol ETHUSDT -t 4h -s ema_cross --params fast=21 slow=89 --sl-atr 3 --mc
```

**b) Optimise** runs a grid search over parameters. These results are *in-sample*, so they are always too optimistic:
```bash
python -m btlab optimize --source binance --symbol BTCUSDT -t 4h -s sma_cross --metric sharpe
```

**c) Walk-forward** is the number to trust. It optimises on a window, trades the next *unseen* window, rolls forward and stitches together only the unseen results:
```bash
python -m btlab walkforward --source binance --symbol BTCUSDT -t 4h -s donchian_breakout --folds 8
```

**d) Scan** updates the data, walk-forwards every strategy on every market in `btlab_config.yaml`, ranks the results by out-of-sample Sharpe, and appends them to the running log:
```bash
python -m btlab scan
```

Reports go to `reports/`. Open the `.html` files in your browser.

### Engine options (all commands)
| Flag | Meaning |
|---|---|
| `--commission 0.001` | per side, fraction of notional (defaults per source: Binance spot 0.1%, futures 0.05%, MT5 0) |
| `--slippage 0.0005` | per fill, against you. **On MT5 put the spread here**, e.g. EURUSD 1 pip ≈ 0.0001 |
| `--long-only` | stocks / spot without margin |
| `--sl-atr 2 --tp-atr 4 --trail-atr 3` | stops/targets/trailing in ATR multiples (`--sl-pct`, `--tp-pct` for %) |
| `--risk 0.01 --leverage 3` | risk 1% of equity per trade to the stop, notional capped at 3× |
| `--funding 0.00005` | holding cost per bar (perp funding / CFD swap) |
| `--whole-units` | no fractional shares |

## 4. Built-in strategies (29)
| Family | Strategies |
|---|---|
| Trend following | `sma_cross`, `ema_cross`, `triple_ema`, `macd_trend`, `hull_trend`, `kama_trend`, `ichimoku`, `supertrend`, `parabolic_sar`, `adx_trend`, `dmi_cross`, `aroon_trend`, `linreg_trend`, `heikin_ashi_trend`, `obv_trend`, `momentum` |
| Breakout | `donchian_breakout` (Turtle), `bollinger_breakout`, `keltner_breakout`, `range_breakout` (volatility breakout) |
| Mean reversion | `rsi_reversion`, `connors_rsi2`, `bollinger_reversion`, `stochastic_reversion`, `williams_r_reversion`, `cci_reversion`, `zscore_reversion` |
| Combination | `ensemble_vote`: every strategy votes and the portfolio trades with the majority |
| Benchmark | `buy_and_hold` |

Every strategy has a parameter grid for optimisation and walk-forward testing, and an automated test checks that none of them can see future prices. To add your own, see `examples/custom_strategy.py`.

### Portfolio from the command line
```bash
python -m btlab portfolio --assets SPY:40 NVDA:20 BTCUSDT:25 ETHUSDT:15 --strategy compare
```
Without `--assets`, the command uses the `portfolio:` section of `btlab_config.yaml`, which the app's **Save portfolio** button writes. Auto mode and scheduled runs also re-test the saved portfolio and append the results to `logs/portfolio_history.csv`.

## 5. How the engine avoids fooling you
- A signal on bar *t*'s close is filled at bar *t+1*'s **open**, so there is no look-ahead. A test changes future prices and checks that no past signal changes.
- Fees and slippage are charged on every fill.
- Stops that gap are filled at the (worse) open. If a stop and a target are both hit in one bar, the stop is assumed to hit first.
- Walk-forward computes indicators only from data available at the time.
- Monte Carlo resamples the trade list to show the *range* of returns and drawdowns the same edge could produce. Size positions for the 95th-percentile drawdown, not the backtest's single drawdown.

## 6. Reading results
- **Judge strategies on walk-forward (OOS) numbers only.** A large drop from in-sample to OOS Sharpe means the strategy is curve-fitted.
- **Walk-forward efficiency** (OOS CAGR ÷ IS CAGR) above ~0.5 is encouraging. Near 0 or negative means the optimiser found noise.
- **Stable parameters** across folds are a good sign. Parameters that jump around every fold are not.
- Fewer than ~30 OOS trades is not enough to conclude anything.
- Compare against `buy_hold_return_%`. Many crypto strategies don't beat simply holding.
- More history helps the test cover more market regimes (2018 and 2022 crypto bear markets, 2020 crash). It doesn't guarantee the future will look like the past.

## Known limitations
- Single-asset backtests. There is no portfolio rebalancing across assets yet.
- Bar-level simulation: the order of events *inside* a bar is unknown. Very tight stops on high timeframes are approximate, so test those on a lower timeframe.
- Yahoo lists only tickers that exist today, which creates survivorship bias when you scan stock universes.
- Each walk-forward fold starts flat, so a fold boundary can add one extra round-trip of fees.

## Tests
```bash
pip install pytest
```

```bash
python -m pytest -q
```
