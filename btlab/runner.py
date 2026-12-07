"""Batch jobs: update all data, scan all markets x strategies, auto mode, Windows scheduling."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yaml

from . import journal, paths, report
from .data import get_data
from .defaults import DEFAULT_CONFIG
from .engine import Config
from .optimize import walk_forward
from .strategies import REGISTRY, get

SOURCE_COSTS = {
    "binance": (0.001, 0.0005), "binance-um": (0.0005, 0.0003), "binance-cm": (0.0005, 0.0003),
    "yahoo": (0.0005, 0.0005), "mt5": (0.0, 0.0002), "csv": (0.001, 0.0005),
    "tradingview": (0.001, 0.0005), "synthetic": (0.001, 0.0005),
}
LOAD_KEYS = ("build_from", "server_utc_offset", "tz", "bars", "seed")


def load_config(path=None) -> dict:
    p = paths.CONFIG if path is None else path
    paths.ensure()
    if path is None and not paths.CONFIG.exists():
        paths.CONFIG.write_text(DEFAULT_CONFIG, encoding="utf-8")
        print(f"Created default settings: {paths.CONFIG}")
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_config(conf: dict, note: str = "") -> None:
    """Write btlab_config.yaml (previous version kept as btlab_config.yaml.bak)."""
    import shutil
    if paths.CONFIG.exists():
        shutil.copy(paths.CONFIG, paths.CONFIG.with_suffix(".yaml.bak"))
    with open(paths.CONFIG, "w", encoding="utf-8") as f:
        f.write("# btlab settings (saved from the app; previous version in btlab_config.yaml.bak)\n")
        yaml.safe_dump(conf, f, sort_keys=False, default_flow_style=None, width=140)


def _markets(conf):
    """Yield (label, source, symbol, timeframe, start, end, load_kw, cfg) for each enabled market."""
    eng = conf.get("engine", {}) or {}
    for m in conf.get("markets", []):
        m = dict(m)
        if not m.pop("enabled", True):
            continue
        src, sym, tf = m.pop("source"), str(m.pop("symbol")), m.pop("timeframe", "1h")
        start, end = m.pop("start", None), m.pop("end", None)
        load_kw = {k: m.pop(k) for k in list(m) if k in LOAD_KEYS}
        comm, slip = SOURCE_COSTS.get(src, (0.001, 0.0005))
        cfg = Config(**{"commission": comm, "slippage": slip, **eng, **m})
        label = f"{src}:{os.path.basename(sym) if src in ('csv', 'tradingview') else sym}"
        yield label, src, sym, tf, start, end, load_kw, cfg


def _load_market(src, sym, tf, start, end, load_kw):
    return get_data(src, sym, tf, start, end, **load_kw)


def update_data(conf) -> list[dict]:
    """Bring every market's history up to the latest bar (full history on first run)."""
    lg = journal.log()
    run_time = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = []
    for label, src, sym, tf, start, end, load_kw, _ in _markets(conf):
        print(f"\n=== {label} {tf} ===", flush=True)
        try:
            df = _load_market(src, sym, tf, start, end, load_kw)
        except Exception as e:
            print(f"  data error: {e}")
            lg.error(f"data {label} {tf}: {e}")
            continue
        print(f"  {len(df):,} bars  {df.index[0]} -> {df.index[-1]}")
        lg.info(f"data {label} {tf}: {len(df):,} bars {df.index[0]} -> {df.index[-1]}")
        rows.append({"run_time": run_time, "market": label, "timeframe": tf, "bars": len(df),
                     "first_bar": str(df.index[0]), "last_bar": str(df.index[-1])})
    journal.append_data(rows)
    return rows


def _wf_task(args):
    """One market x strategy walk-forward (runs in a worker process)."""
    df, name, cfg, wfc = args
    try:
        wf = walk_forward(df, name, cfg, None, wfc["folds"], wfc["train_ratio"], wfc["anchored"],
                          wfc["metric"], wfc["min_trades"], n_jobs=1, verbose=False)
    except Exception as e:
        return name, None, str(e)
    params = {k[2:]: (v.item() if isinstance(v, np.generic) else v)
              for k, v in wf["folds"].filter(like="p_").iloc[-1].items()}
    # what the strategy says to do RIGHT NOW with its latest walk-forward parameters
    sig = get(name)(df, **params).iloc[-1]
    sig = 0.0 if pd.isna(sig) else float(np.sign(sig))
    if not cfg.allow_short and sig < 0:
        sig = 0.0
    s = wf["oos"].stats
    return name, {"stats": s, "wfe": wf["wf_efficiency"], "params": params, "signal": sig}, None


def scan(conf, jobs: int | None = None, out_dir=None) -> pd.DataFrame | None:
    """Update data, walk-forward every strategy on every market, APPEND everything to the log."""
    lg = journal.log()
    out_dir = out_dir or paths.REPORTS
    wfc = {"folds": 6, "train_ratio": 0.7, "metric": "sharpe", "anchored": False, "min_trades": 5,
           **(conf.get("walk_forward") or {})}
    names = conf.get("strategies", "all")
    names = [n for n in REGISTRY if n != "buy_and_hold"] if names in (None, "all") else names
    jobs = jobs or max(1, (os.cpu_count() or 2) - 1)
    run_time = datetime.now(timezone.utc).isoformat(timespec="seconds")
    lg.info(f"scan started: {len(names)} strategies, walk-forward {wfc}")
    t0 = time.time()
    rows, data_rows = [], []
    pool = ProcessPoolExecutor(jobs) if jobs > 1 else None
    try:
        for label, src, sym, tf, start, end, load_kw, cfg in _markets(conf):
            print(f"\n=== {label} {tf} ===", flush=True)
            try:
                df = _load_market(src, sym, tf, start, end, load_kw)
            except Exception as e:
                print(f"  data error: {e}")
                lg.error(f"data {label} {tf}: {e}")
                continue
            print(f"  {len(df):,} bars {df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d %H:%M}", flush=True)
            data_rows.append({"run_time": run_time, "market": label, "timeframe": tf, "bars": len(df),
                              "first_bar": str(df.index[0]), "last_bar": str(df.index[-1])})
            tasks = [(df, n, cfg, wfc) for n in names]
            results = pool.map(_wf_task, tasks) if pool else map(_wf_task, tasks)
            for name, r, err in results:
                if err:
                    print(f"  {name:<20} skipped: {err}")
                    lg.warning(f"{label} {tf} {name}: {err}")
                    continue
                s = r["stats"]
                print(f"  {name:<20} OOS sharpe {s['sharpe']:>6}  CAGR {s['cagr_%']:>7}%  maxDD {s['max_drawdown_%']:>7}%"
                      f"  trades {s['trades']:>4}  now: {['SHORT', 'FLAT', 'LONG'][int(r['signal']) + 1]}", flush=True)
                rows.append({
                    "run_time": run_time, "market": label, "timeframe": tf, "strategy": name,
                    "data_from": str(df.index[0].date()), "data_to": str(df.index[-1]), "bars": len(df),
                    "oos_from": s["start"], "oos_sharpe": s["sharpe"], "oos_sortino": s["sortino"],
                    "oos_cagr_%": s["cagr_%"], "oos_return_%": s["total_return_%"],
                    "oos_max_dd_%": s["max_drawdown_%"], "oos_calmar": s["calmar"], "oos_trades": s["trades"],
                    "win_rate_%": s["win_rate_%"], "profit_factor": s["profit_factor"],
                    "wf_efficiency": round(r["wfe"], 2) if pd.notna(r["wfe"]) else None,
                    "buy_hold_%": s["buy_hold_return_%"], "params": json.dumps(r["params"]),
                    "signal": r["signal"], "last_price": float(df["close"].iloc[-1]),
                })
    finally:
        if pool:
            pool.shutdown()

    journal.append_data(data_rows)
    if not rows:
        lg.error("scan produced no results")
        print("\nNothing to report.")
        return None
    journal.append_results(rows)
    board = pd.DataFrame(rows).sort_values("oos_sharpe", ascending=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    board.to_csv(out_dir / "leaderboard.csv", index=False)
    (out_dir / "leaderboard.html").write_text(
        "<html><head><meta charset='utf-8'><style>body{font-family:system-ui;margin:24px}table{border-collapse:"
        "collapse;font-size:13px}td,th{padding:4px 10px;border-bottom:1px solid #eee;text-align:right}</style>"
        f"</head><body><h1>Walk-forward leaderboard (out-of-sample) - {run_time} UTC</h1>"
        + board.to_html(index=False, border=0) + "</body></html>", encoding="utf-8")
    hist = journal.build_history_report()
    lg.info(f"scan finished in {time.time() - t0:.0f}s: {len(rows)} results; best "
            f"{board.iloc[0]['market']} {board.iloc[0]['strategy']} sharpe {board.iloc[0]['oos_sharpe']}")
    show = ["market", "timeframe", "strategy", "oos_sharpe", "oos_cagr_%", "oos_max_dd_%", "oos_trades", "signal"]
    print("\n" + board[show].head(20).to_string(index=False))
    print(f"\nLeaderboard : {out_dir / 'leaderboard.html'}")
    print(f"Running log : {hist}")
    return board


def auto(conf_path=None, once: bool = False, every_hours: float | None = None, jobs: int | None = None):
    """Keep the history and the log growing: update + scan, then sleep, forever (or once)."""
    lg = journal.log()
    from . import updater
    while True:
        conf = load_config(conf_path)
        updater.auto_update(conf)  # installs a newer btlab.exe and restarts into it, if one is published
        hours = every_hours or (conf.get("auto") or {}).get("every_hours", 24)
        lg.info("auto run started")
        try:
            scan(conf, jobs)
        except Exception as e:  # never let one bad run kill the loop
            lg.exception(f"auto run failed: {e}")
            print(f"Run failed: {e}")
        run_configured_eas(conf)
        run_configured_portfolio(conf, jobs)
        if once:
            return
        nxt = datetime.now() + pd.Timedelta(hours=hours)
        print(f"\nNext run at {nxt:%Y-%m-%d %H:%M} (every {hours}h). Leave this window open, or press Ctrl+C to stop.")
        lg.info(f"auto sleeping {hours}h")
        time.sleep(hours * 3600)


def run_configured_eas(conf):
    """Re-test MT5 EAs marked 'auto' in the Strategy Tester (history up to today), so their log keeps growing."""
    eas = [e for e in (conf.get("eas") or []) if e.get("auto")]
    if not eas:
        return
    from . import mt5_tester
    for e in eas:
        try:
            print(f"\n=== MT5 EA {e.get('name')} ===")
            mt5_tester.run_tester(mt5_tester.job_from_entry(e), conf, close_running=bool(e.get("close_mt5")))
        except Exception as ex:
            journal.log().exception(f"EA {e.get('name')} failed: {ex}")
            print(f"EA {e.get('name')} failed: {ex}")


def run_configured_portfolio(conf, jobs=None):
    """Re-test the saved portfolio (if any, and in_auto) so its history log keeps growing."""
    p = conf.get("portfolio") or {}
    if not p.get("assets") or not p.get("in_auto", True):
        return None
    from .portfolio import PortfolioSpec, run_portfolio
    try:
        print("\n=== Portfolio ===")
        out = run_portfolio(PortfolioSpec.from_config(conf), jobs)
        print(out.ranking.head(10).to_string(index=False))
        print(f"Portfolio report: {out.report}")
        return out
    except Exception as e:
        journal.log().exception(f"portfolio run failed: {e}")
        print(f"Portfolio run failed: {e}")
        return None


# ----------------------------------------------------------------- Windows Task Scheduler
TASK_NAME = "btlab auto update"


def _command_line() -> str:
    if getattr(sys, "frozen", False):
        return f'"{sys.executable}" auto --once'
    return f'cmd /c cd /d "{paths.APP}" && "{sys.executable}" -m btlab auto --once'


def schedule(at: str = "07:00", every_hours: int = 0, remove: bool = False) -> None:
    """Register btlab with Windows Task Scheduler so the log keeps growing even when btlab is closed."""
    if os.name != "nt":
        print("Scheduling uses Windows Task Scheduler. On this OS use cron, e.g.:\n"
              f"  0 7 * * *  cd {paths.APP} && {sys.executable} -m btlab auto --once")
        return
    if remove:
        r = subprocess.run(["schtasks", "/Delete", "/TN", TASK_NAME, "/F"], capture_output=True, text=True)
    else:
        sched = ["/SC", "HOURLY", "/MO", str(every_hours)] if every_hours else ["/SC", "DAILY"]
        r = subprocess.run(["schtasks", "/Create", "/TN", TASK_NAME, "/TR", _command_line(), *sched,
                            "/ST", at, "/F"], capture_output=True, text=True)
    print((r.stdout or r.stderr).strip())
    journal.log().info(f"schedule {'removed' if remove else 'set'}: {r.returncode} {r.stdout.strip()}")


def open_path(p) -> None:
    p = str(p)
    if os.name == "nt":
        os.startfile(p)  # noqa: S606 - opens a local folder/file in Explorer / the default app
    else:
        print(p)
