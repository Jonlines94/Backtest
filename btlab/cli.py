"""Command line interface:  python -m btlab <command> ...   (run with -h for help)"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

from . import montecarlo, report
from .data import get_data, quality_report
from .engine import Config, backtest
from .optimize import grid_search, walk_forward, _params_from_row
from .strategies import REGISTRY, get

from . import journal, paths, runner
from .runner import SOURCE_COSTS

OUT = paths.REPORTS


def _num(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(v.lower(), v)


def _kv(items, multi=False) -> dict:
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k] = [_num(x) for x in v.split(",")] if multi else _num(v)
    return out


def _add_data_args(p):
    p.add_argument("--source", default="binance",
                   help="binance | binance-um | binance-cm | mt5 | yahoo | csv | synthetic")
    p.add_argument("--symbol", required=False, default="BTCUSDT", help="ticker, or CSV path for --source csv")
    p.add_argument("--timeframe", "-t", default="1h")
    p.add_argument("--start", default=None)
    p.add_argument("--end", default=None)
    p.add_argument("--build-from", default=None, help="binance: download this tf (e.g. 1m) and resample")
    p.add_argument("--utc-offset", type=float, default=0.0, help="mt5: broker server time offset to UTC (hours)")
    p.add_argument("--no-cache", action="store_true")


def _add_engine_args(p):
    g = p.add_argument_group("engine")
    g.add_argument("--capital", type=float, default=10_000)
    g.add_argument("--commission", type=float, default=None, help="per side fraction, e.g. 0.001")
    g.add_argument("--slippage", type=float, default=None, help="per fill fraction of price")
    g.add_argument("--long-only", action="store_true")
    g.add_argument("--size", type=float, default=1.0, help="fraction of equity per position")
    g.add_argument("--risk", type=float, default=0.0, help="risk per trade (fraction) - needs --sl-atr/--sl-pct")
    g.add_argument("--leverage", type=float, default=1.0)
    g.add_argument("--whole-units", action="store_true", help="no fractional shares")
    g.add_argument("--sl-pct", type=float, default=0.0)
    g.add_argument("--tp-pct", type=float, default=0.0)
    g.add_argument("--sl-atr", type=float, default=0.0)
    g.add_argument("--tp-atr", type=float, default=0.0)
    g.add_argument("--trail-atr", type=float, default=0.0)
    g.add_argument("--funding", type=float, default=0.0, help="holding cost per bar (fraction of notional)")


def _cfg(a, source: str) -> Config:
    comm, slip = SOURCE_COSTS.get(source, (0.001, 0.0005))
    return Config(initial_capital=a.capital, commission=comm if a.commission is None else a.commission,
                  slippage=slip if a.slippage is None else a.slippage, allow_short=not a.long_only,
                  position_size=a.size, risk_per_trade=a.risk, max_leverage=a.leverage,
                  fractional=not a.whole_units, sl_pct=a.sl_pct, tp_pct=a.tp_pct, sl_atr=a.sl_atr,
                  tp_atr=a.tp_atr, trail_atr=a.trail_atr, funding_per_bar=a.funding)


def _load(a) -> pd.DataFrame:
    kw = {}
    if a.source.startswith("binance"):
        kw["build_from"] = a.build_from
        kw["use_cache"] = not a.no_cache
    elif a.source == "mt5":
        kw["server_utc_offset"] = a.utc_offset
        kw["use_cache"] = not a.no_cache
    elif a.source == "yahoo":
        kw["use_cache"] = not a.no_cache
    print(f"Loading {a.source}:{a.symbol} {a.timeframe} ...", flush=True)
    df = get_data(a.source, a.symbol, a.timeframe, a.start, a.end, **kw)
    if df.empty:
        sys.exit("No data returned.")
    print(f"  {len(df):,} bars  {df.index[0]} -> {df.index[-1]}", flush=True)
    return df


def _name(a, extra=""):
    sym = Path(a.symbol).stem if a.source in ("csv", "tradingview") else a.symbol
    return f"{a.source}_{sym}_{a.timeframe}{('_' + extra) if extra else ''}".replace("/", "-")


def _print_stats(stats: dict):
    keys = ["start", "end", "total_return_%", "cagr_%", "sharpe", "sortino", "max_drawdown_%", "calmar",
            "trades", "win_rate_%", "profit_factor", "avg_trade_%", "exposure_%", "fees_paid", "buy_hold_return_%"]
    for k in keys:
        print(f"  {k:<20} {stats[k]}")


def cmd_strategies(a):
    for name, s in REGISTRY.items():
        print(f"{name:<22} {s.doc}\n{'':<22} defaults={s.defaults}\n{'':<22} grid={s.grid}")


def cmd_download(a):
    df = _load(a)
    print(json.dumps(quality_report(df, a.timeframe), indent=2))


def cmd_backtest(a):
    df = _load(a)
    cfg = _cfg(a, a.source)
    res = backtest(df, a.strategy, _kv(a.params), cfg)
    print(f"\n{a.strategy} {res.params}")
    _print_stats(res.stats)
    mc = montecarlo.simulate(res.trades) if a.mc else None
    if mc and "error" not in mc:
        print(f"  MC p5 return {mc['final_return_%']['p5']}%  | p95 max DD {mc['max_drawdown_%']['p95']}%")
    if a.csv:
        res.trades.to_csv(OUT / f"{_name(a, a.strategy)}_trades.csv", index=False)
    path = report.build(res, f"{a.strategy} on {a.symbol} {a.timeframe}", OUT / f"{_name(a, a.strategy)}.html",
                        price=df, mc=mc)
    print(f"\nReport: {path.resolve()}")


def cmd_optimize(a):
    df = _load(a)
    cfg = _cfg(a, a.source)
    grid = _kv(a.grid, multi=True) or None
    t0 = time.time()
    table = grid_search(df, a.strategy, cfg, grid, a.metric, a.min_trades, a.jobs)
    print(f"\n{len(table)} combinations in {time.time() - t0:.1f}s - top 10 by {a.metric} (IN-SAMPLE, optimistic):")
    cols = [c for c in table.columns if c.startswith("p_")] + ["sharpe", "cagr_%", "max_drawdown_%", "trades",
                                                               "profit_factor"]
    print(table[cols].head(10).to_string(index=False))
    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT / f"{_name(a, a.strategy)}_grid.csv", index=False)
    best = _params_from_row(table.iloc[0])
    res = backtest(df, a.strategy, best, cfg)
    path = report.build(res, f"{a.strategy} OPTIMISED (in-sample) on {a.symbol} {a.timeframe}",
                        OUT / f"{_name(a, a.strategy)}_optimised.html", price=df, grid=table)
    print(f"\nReport: {path.resolve()}\nNext: run `walkforward` to see how these settings hold up on unseen data.")


def cmd_walkforward(a):
    df = _load(a)
    cfg = _cfg(a, a.source)
    grid = _kv(a.grid, multi=True) or None
    wf = walk_forward(df, a.strategy, cfg, grid, a.folds, a.train_ratio, a.anchored, a.metric, a.min_trades, a.jobs)
    oos = wf["oos"]
    print(f"\nOUT-OF-SAMPLE (stitched) results for {a.strategy}:")
    _print_stats(oos.stats)
    print(f"  walk-forward efficiency {wf['wf_efficiency']:.2f}  (OOS CAGR / IS CAGR)")
    mc = montecarlo.simulate(oos.trades)
    if "error" not in mc:
        print(f"  Monte Carlo: 5th pct return {mc['final_return_%']['p5']}%, "
              f"95th pct max DD {mc['max_drawdown_%']['p95']}%, P(loss) {mc['prob_loss_%']}%")
    else:
        mc = None
    path = report.build(oos, f"{a.strategy} WALK-FORWARD (out-of-sample) on {a.symbol} {a.timeframe}",
                        OUT / f"{_name(a, a.strategy)}_walkforward.html", price=df.loc[oos.equity.index], mc=mc, wf=wf)
    print(f"\nReport: {path.resolve()}")


def cmd_scan(a):
    """Walk-forward every strategy on every market -> leaderboard, appended to the running log."""
    runner.scan(runner.load_config(a.config), a.jobs, OUT)


def cmd_portfolio(a):
    from .portfolio import PortfolioSpec, guess_source, run_portfolio
    conf = runner.load_config(a.config)
    spec = PortfolioSpec.from_config(conf)
    if a.assets:  # e.g. AAPL:30 BTCUSDT:20 ETHUSDT
        spec.assets = []
        for item in a.assets:
            sym, _, w = item.partition(":")
            src = guess_source(sym)
            spec.assets.append({"symbol": sym, "source": src, "timeframe": "1d" if src == "yahoo" else a.timeframe,
                                "weight": float(w) if w else 0, **({"allow_short": False} if src == "yahoo" else {})})
    for k in ("strategy", "mode", "rebalance", "capital"):
        if getattr(a, k) is not None:
            setattr(spec, k, getattr(a, k))
    out = run_portfolio(spec, a.jobs)
    print("\n" + out.ranking.to_string(index=False))
    print("\n" + out.portfolios[out.primary]["sleeves"].drop(columns=["params"]).to_string(index=False))
    print(f"\nReport: {out.report}")


def cmd_update(a):
    runner.update_data(runner.load_config(a.config))
    print(f"\nData log: {journal.DATA}")


def cmd_auto(a):
    runner.auto(a.config, once=a.once, every_hours=a.every_hours, jobs=a.jobs)


def cmd_schedule(a):
    runner.schedule(a.at, a.every_hours, a.remove)


def cmd_self_update(a):
    from . import updater
    print(f"btlab {updater.__version__}")
    st = updater.check_status(runner.load_config())
    print(st["message"])
    rel = st["release"] if st["status"] == "update" else None
    if not rel:
        return
    print(f"New version available: {rel['version']}\n{rel['notes'][:800]}")
    if not a.check:
        updater.install(rel, runner.load_config())


def cmd_history(a):
    p = journal.build_history_report()
    print(p or "No runs logged yet - run a scan first.")
    if p and a.open:
        runner.open_path(p)


def cmd_ea(a):
    """MT5 Expert Advisors: run one in MT5's Strategy Tester, or import a report you made in MT5."""
    from . import mt5_tester
    conf = runner.load_config()
    if a.action == "import":
        doc = mt5_tester.import_report(a.target, a.name)
        print(f"Imported {doc['name']}: {doc['summary']}")
        return
    if a.action == "list":
        for e in conf.get("eas") or []:
            doc = mt5_tester.load_result(e["name"])
            last = f"{doc['summary']['return_%']}% (tested {doc['run_time'][:10]})" if doc else "not tested yet"
            print(f"  {e['name']:<24} {e.get('symbol', ''):<12} {e.get('timeframe', ''):<4} {last}")
        return
    eas = {e["name"]: e for e in conf.get("eas") or []}
    names = list(eas) if a.target in (None, "all") else [a.target]
    for n in names:
        if n not in eas:
            raise SystemExit(f"no EA called {n!r} - add it on the Bots page (have: {', '.join(eas) or 'none'})")
        mt5_tester.run_tester(mt5_tester.job_from_entry(eas[n]), conf, close_running=a.close_mt5)


def cmd_bot(a):
    """Bot builder bots: list / export to MQL5."""
    from . import builder
    if a.action == "list":
        for d in builder.list_saved():
            b = builder.from_dict(d)
            print(f"  {b.key:<28} {b.description}  tunable: {b.grid or '-'}  stops: {b.stops or '-'}")
        return
    d = next((d for d in builder.list_saved() if d.get("name") == builder.safe_name(a.name or "")), None)
    if d is None:
        raise SystemExit(f"no saved bot called {a.name!r}")
    print(builder.export_mql5(builder.from_dict(d)))


def launch_gui(selftest: bool = False):
    try:
        from .gui import run_gui
    except ImportError as e:  # PySide6 missing (source install without the gui extra)
        print(f"Desktop app unavailable ({e}); pip install PySide6-Essentials. Falling back to the text menu.")
        from .menu import menu
        return menu()
    return run_gui(selftest)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="btlab", description="Backtesting lab for stocks, FX/CFDs and crypto")
    from .version import __version__
    ap.add_argument("--version", action="version", version=f"btlab {__version__}")
    ap.add_argument("--out", default=None, help="output folder for reports (default: reports/ next to btlab)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("strategies", help="list strategies, defaults and grids").set_defaults(fn=cmd_strategies)

    p = sub.add_parser("download", help="download/cache history and print a data-quality report")
    _add_data_args(p); p.set_defaults(fn=cmd_download)

    p = sub.add_parser("backtest", help="single backtest -> HTML report")
    _add_data_args(p); _add_engine_args(p)
    p.add_argument("--strategy", "-s", default="sma_cross")
    p.add_argument("--params", nargs="*", help="e.g. fast=20 slow=100")
    p.add_argument("--mc", action="store_true", help="add Monte Carlo analysis")
    p.add_argument("--csv", action="store_true", help="also export trades CSV")
    p.set_defaults(fn=cmd_backtest)

    for name, fn, hlp in (("optimize", cmd_optimize, "grid search (in-sample)"),
                          ("walkforward", cmd_walkforward, "walk-forward optimisation (out-of-sample)")):
        p = sub.add_parser(name, help=hlp)
        _add_data_args(p); _add_engine_args(p)
        p.add_argument("--strategy", "-s", default="sma_cross")
        p.add_argument("--grid", nargs="*", help="override grid, e.g. fast=5,10,20 slow=50,100,200")
        p.add_argument("--metric", default="sharpe", help="sharpe | sortino | calmar | cagr_% | profit_factor ...")
        p.add_argument("--min-trades", type=int, default=10 if name == "optimize" else 5)
        p.add_argument("--jobs", type=int, default=None, help="parallel processes (default: CPUs-1)")
        if name == "walkforward":
            p.add_argument("--folds", type=int, default=6)
            p.add_argument("--train-ratio", type=float, default=0.7)
            p.add_argument("--anchored", action="store_true", help="expanding train window from the start")
        p.set_defaults(fn=fn)

    p = sub.add_parser("scan", help="update data + walk-forward all strategies x markets, append to the log")
    p.add_argument("config", nargs="?", default=None, help=f"YAML settings (default {paths.CONFIG.name})")
    p.add_argument("--jobs", type=int, default=None)
    p.set_defaults(fn=cmd_scan)

    p = sub.add_parser("portfolio", help="backtest a whole portfolio (stocks + crypto) from one pot of money")
    p.add_argument("config", nargs="?", default=None)
    p.add_argument("--assets", nargs="*", help="override assets, e.g. SPY:40 AAPL:20 BTCUSDT:40")
    p.add_argument("--strategy", default=None, help="best | compare | a strategy name")
    p.add_argument("--mode", default=None, choices=["walkforward", "backtest"])
    p.add_argument("--rebalance", default=None, choices=["none", "weekly", "monthly", "quarterly", "yearly"])
    p.add_argument("--capital", type=float, default=None)
    p.add_argument("--timeframe", default="4h", help="timeframe for crypto assets given with --assets")
    p.add_argument("--jobs", type=int, default=None)
    p.set_defaults(fn=cmd_portfolio)

    p = sub.add_parser("update", help="bring every market's history up to date (full history on first run)")
    p.add_argument("config", nargs="?", default=None)
    p.set_defaults(fn=cmd_update)

    p = sub.add_parser("auto", help="keep updating + re-testing on a timer, growing the log")
    p.add_argument("config", nargs="?", default=None)
    p.add_argument("--once", action="store_true", help="one run then exit (for Task Scheduler)")
    p.add_argument("--every-hours", type=float, default=None)
    p.add_argument("--jobs", type=int, default=None)
    p.set_defaults(fn=cmd_auto)

    p = sub.add_parser("schedule", help="register a Windows scheduled task that runs `auto --once`")
    p.add_argument("--at", default="07:00", help="start time HH:MM")
    p.add_argument("--every-hours", type=int, default=0, help="0 = daily, otherwise every N hours")
    p.add_argument("--remove", action="store_true")
    p.set_defaults(fn=cmd_schedule)

    p = sub.add_parser("self-update", help="check GitHub for a newer btlab.exe and install it")
    p.add_argument("--check", action="store_true", help="only check, don't install")
    p.set_defaults(fn=cmd_self_update)

    p = sub.add_parser("gui", help="open the desktop app (default when started with no arguments)")
    p.add_argument("--selftest", action="store_true", help=argparse.SUPPRESS)
    p.set_defaults(fn=lambda a: launch_gui(a.selftest))

    p = sub.add_parser("menu", help="text menu (for consoles without a display)")
    p.set_defaults(fn=lambda a: __import__("btlab.menu", fromlist=["menu"]).menu())

    p = sub.add_parser("ea", help="MT5 Expert Advisors: run in MT5's Strategy Tester / import a report / list")
    p.add_argument("action", choices=["run", "import", "list"])
    p.add_argument("target", nargs="?", default=None, help="run: EA name or 'all'; import: path to the report")
    p.add_argument("--name", default=None, help="import: name to store it under (default: the report's Expert)")
    p.add_argument("--close-mt5", action="store_true", help="close MetaTrader 5 first if it's open")
    p.set_defaults(fn=cmd_ea)

    p = sub.add_parser("bot", help="bot builder bots: list, or export one to MQL5 (.mq5)")
    p.add_argument("action", choices=["list", "export"])
    p.add_argument("name", nargs="?", default=None)
    p.set_defaults(fn=cmd_bot)

    p = sub.add_parser("history", help="rebuild logs/history.html from the running log")
    p.add_argument("--open", action="store_true")
    p.set_defaults(fn=cmd_history)

    from . import updater
    updater.cleanup_old()
    if argv is None and len(sys.argv) == 1:
        return launch_gui()
    a = ap.parse_args(argv)
    global OUT
    OUT = Path(a.out) if a.out else paths.REPORTS
    OUT.mkdir(parents=True, exist_ok=True)
    journal.log().info("command: " + " ".join(sys.argv[1:] if argv is None else argv))
    a.fn(a)


if __name__ == "__main__":
    main()
