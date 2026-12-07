"""Portfolio backtesting: one pot of money split across stocks, crypto, FX..., each asset traded by a strategy.

Modes for the strategy setting:
  "<strategy name>"  every asset uses that strategy (assets can override it individually)
  "best"             walk-forward picks, per asset and per fold, whichever strategy scored best on the
                     training data - an honest "use the best strategy" test (the choice never sees the future)
  "compare"          runs the portfolio once for EVERY strategy (+ best + buy & hold) and ranks them

Test modes:
  "walkforward"  (default, honest) each asset's results are out-of-sample walk-forward results
  "backtest"     one full-history backtest per asset with default parameters (in-sample, optimistic)

Each asset is a "sleeve" given weight x capital. Sleeves are combined on a daily calendar (stocks and
crypto trade on different days). An asset whose history starts later sits in cash until it starts,
so every asset uses its full history. Optional periodic rebalancing back to target weights.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import journal, paths
from .data import get_data
from .engine import Config, Result, run
from .optimize import _params_from_row, grid_search
from .strategies import REGISTRY, get

REBALANCE = {"none": None, "weekly": "W", "monthly": "ME", "quarterly": "QE", "yearly": "YE"}
CRYPTO_QUOTES = ("USDT", "USDC", "BUSD", "FDUSD", "BTC", "ETH", "BNB", "TUSD")
HISTORY = paths.LOGS / "portfolio_history.csv"


def guess_source(symbol: str) -> str:
    """'BTCUSDT' -> binance, 'AAPL' -> yahoo, a .csv path -> csv."""
    s = symbol.strip().upper()
    if s.lower().endswith((".csv", ".txt")):
        return "csv"
    if any(s.endswith(q) and len(s) > len(q) + 1 for q in CRYPTO_QUOTES) and "-" not in s and "." not in s:
        return "binance"
    return "yahoo"


def all_strategy_names(include_benchmark=False) -> list[str]:
    return [n for n in REGISTRY if include_benchmark or n != "buy_and_hold"]


@dataclass
class PortfolioSpec:
    assets: list[dict]                      # {source, symbol, timeframe, weight(%), strategy?, cfg overrides...}
    capital: float = 10_000.0
    strategy: str = "best"                  # name | "best" | "compare"
    mode: str = "walkforward"               # "walkforward" | "backtest"
    rebalance: str = "monthly"
    rebalance_cost: float = 0.001
    folds: int = 6
    train_ratio: float = 0.7
    metric: str = "sharpe"
    min_trades: int = 5
    engine: dict = field(default_factory=dict)
    name: str = "portfolio"

    @classmethod
    def from_config(cls, conf: dict) -> "PortfolioSpec":
        p = dict(conf.get("portfolio") or {})
        wf = conf.get("walk_forward") or {}
        return cls(assets=p.get("assets", []), capital=float(p.get("capital", 10_000)),
                   strategy=p.get("strategy", "best"), mode=p.get("mode", "walkforward"),
                   rebalance=p.get("rebalance", "monthly"), rebalance_cost=float(p.get("rebalance_cost", 0.001)),
                   folds=int(wf.get("folds", 6)), train_ratio=float(wf.get("train_ratio", 0.7)),
                   metric=wf.get("metric", "sharpe"), min_trades=int(wf.get("min_trades", 5)),
                   engine=conf.get("engine") or {}, name=p.get("name", "portfolio"))

    def to_config(self) -> dict:
        return {"name": self.name, "capital": self.capital, "strategy": self.strategy, "mode": self.mode,
                "rebalance": self.rebalance, "rebalance_cost": self.rebalance_cost, "assets": self.assets}


# ------------------------------------------------------------------ per asset x strategy work
def fold_bounds(n: int, folds: int, train_ratio: float):
    seg = n / (folds * (1 - train_ratio) + train_ratio)
    test_len, train_len = int(seg * (1 - train_ratio)), int(seg * train_ratio)
    if test_len < 30 or train_len < 100:
        raise ValueError(f"only {n} bars - not enough history for {folds} walk-forward folds")
    out = []
    for k in range(folds):
        ts = train_len + k * test_len
        out.append((ts - train_len, ts, n if k == folds - 1 else ts + test_len))
    return out


def _asset_strategy_task(args):
    """Walk-forward (or plain backtest) of one strategy on one asset. Runs in a worker process."""
    key, df, name, cfg, spec = args
    strat = get(name)
    cfg = strat.config(cfg)
    try:
        if spec["mode"] == "backtest":
            params = dict(strat.defaults)
            sig = strat(df, **params)
            res = run(df, sig, cfg, params)
            s = res.stats
            now = float(np.nan_to_num(np.sign(sig.iloc[-1])))
            return key, name, {"folds": [{"score": s[spec["metric"]] if s["trades"] >= spec["min_trades"]
                                          else -np.inf, "params": params, "rets": res.returns,
                                          "trades": res.trades, "pos": res.position}], "signal": now}, None
        out = []
        now = 0.0
        for tr0, ts, te in fold_bounds(len(df), spec["folds"], spec["train_ratio"]):
            table = grid_search(df.iloc[tr0:ts], name, cfg, None, spec["metric"], spec["min_trades"], n_jobs=1)
            row = table.iloc[0]
            params = _params_from_row(row)
            sig = strat(df.iloc[:te], **params).iloc[ts:]
            res = run(df.iloc[ts:te], sig, cfg, params)
            now = float(np.nan_to_num(np.sign(sig.iloc[-1])))
            out.append({"score": float(row["score"]), "params": params, "rets": res.returns,
                        "trades": res.trades, "pos": res.position})
        return key, name, {"folds": out, "signal": now}, None
    except Exception as e:
        return key, name, None, f"{type(e).__name__}: {e}"


def _sleeve(fold_list, names, cfg_capital):
    """Stitch folds into one sleeve. `names[k]` = strategy used in fold k."""
    rets = pd.concat([f["rets"] for f in fold_list])
    equity = cfg_capital * (1 + rets).cumprod()
    trades = pd.concat([f["trades"].assign(strategy=n) for f, n in zip(fold_list, names)], ignore_index=True)
    pos = pd.concat([f["pos"] for f in fold_list])
    return equity, trades, pos


def build_sleeve(per_strategy: dict, choice: str, allow_short: bool):
    """choice = a strategy name or 'best'. Returns (equity, trades, pos, label, params, signal)."""
    if choice != "best":
        r = per_strategy[choice]
        eq, tr, pos = _sleeve(r["folds"], [choice] * len(r["folds"]), 1.0)
        sig = r["signal"] if allow_short or r["signal"] >= 0 else 0.0
        return eq, tr, pos, choice, r["folds"][-1]["params"], sig
    names = [n for n in per_strategy if n != "buy_and_hold"]
    nfold = len(per_strategy[names[0]]["folds"])
    picked, folds = [], []
    for k in range(nfold):
        best = max(names, key=lambda n: per_strategy[n]["folds"][k]["score"])
        picked.append(best)
        folds.append(per_strategy[best]["folds"][k])
    eq, tr, pos = _sleeve(folds, picked, 1.0)
    last = picked[-1]
    sig = per_strategy[last]["signal"]
    sig = sig if allow_short or sig >= 0 else 0.0
    counts = pd.Series(picked).value_counts()
    label = f"best (now {last})" + (f"; used {', '.join(counts.index[:3])}" if len(counts) > 1 else "")
    return eq, tr, pos, label, {"strategy": last, **folds[-1]["params"]}, sig


# ------------------------------------------------------------------ combining sleeves
def _daily(series: pd.Series, how="last") -> pd.Series:
    d = series.resample("1D").last() if how == "last" else series.resample("1D").mean()
    return d.dropna()


def combine(sleeves: list[dict], capital: float, rebalance: str = "monthly", cost: float = 0.001):
    """sleeves: [{key, weight, equity (any start value), pos, close}] -> (equity, benchmark, exposure)."""
    starts = [s["equity"].index[0] for s in sleeves]
    start = min(starts)
    end = max(s["equity"].index[-1] for s in sleeves)
    idx = pd.date_range(start.normalize(), end.normalize(), freq="1D", tz="UTC")
    n = len(sleeves)
    W = np.array([s["weight"] for s in sleeves], float)
    W = W / W.sum()
    R = np.zeros((len(idx), n))   # strategy daily returns
    B = np.zeros((len(idx), n))   # buy & hold daily returns (same window)
    X = np.zeros((len(idx), n))   # exposure
    for j, s in enumerate(sleeves):
        eq = _daily(s["equity"] / s["equity"].iloc[0]).reindex(idx).ffill()
        first = eq.first_valid_index()
        r = eq.pct_change()
        r.loc[first] = eq.loc[first] - 1.0
        R[:, j] = r.fillna(0.0).to_numpy()
        px = _daily(s["close"].loc[s["equity"].index[0]:]).reindex(idx).ffill()
        b = px.pct_change().fillna(0.0)
        B[:, j] = b.to_numpy()
        X[:, j] = _daily(s["pos"].abs()).reindex(idx).ffill().fillna(0.0).to_numpy()
    rule = REBALANCE.get(rebalance)
    period = idx.tz_localize(None).to_period({"W": "W", "ME": "M", "QE": "Q", "YE": "Y"}[rule]) if rule else None

    def simulate(rets, charge):
        h = W * capital
        out = np.empty(len(idx))
        for t in range(len(idx)):
            if rule and t > 0 and period[t] != period[t - 1]:
                total = h.sum()
                target = W * total
                if charge:
                    total -= np.abs(h - target).sum() * cost
                    target = W * total
                h = target
            h = h * (1 + rets[t])
            out[t] = h.sum()
        return out

    eq = pd.Series(simulate(R, True), index=idx, name="equity")
    bench = pd.Series(simulate(B, False), index=idx, name="buy_hold")
    exposure = pd.Series(X @ W, index=idx, name="exposure")
    return eq, bench, exposure


# ------------------------------------------------------------------ main entry
@dataclass
class PortfolioRun:
    portfolios: dict           # label -> {"result": Result, "sleeves": DataFrame}
    primary: str
    ranking: pd.DataFrame
    errors: list
    report: str | None = None


def run_portfolio(spec: PortfolioSpec, jobs: int | None = None, log=print, data: dict | None = None) -> PortfolioRun:
    from .runner import SOURCE_COSTS
    if not spec.assets:
        raise ValueError("the portfolio has no assets - add some first")
    lg = journal.log()
    run_time = datetime.now(timezone.utc).isoformat(timespec="seconds")
    errors = []

    # 1) data - full history for every asset
    assets = []
    for a in spec.assets:
        a = dict(a)
        sym = str(a.get("symbol", "")).strip()
        if not sym or a.get("enabled", True) is False:
            continue
        src = a.get("source") or guess_source(sym)
        if src == "ea":  # an MT5 Expert Advisor: its latest Strategy Tester result is the sleeve
            from .mt5_tester import load_result
            key = f"ea:{sym}"
            doc = load_result(sym)
            if doc is None:
                errors.append(f"{key}: no tester result yet - run it on the Bots page first")
                log(f"  {key}: no tester result yet - run it on the Bots page first")
                continue
            log(f"Loading {key} (MT5 Strategy Tester result from {doc['run_time'][:10]}) ...")
            eq = doc["equity"]
            assets.append({"key": key, "df": pd.DataFrame({"close": eq}), "cfg": Config(initial_capital=1.0),
                           "weight": float(a.get("weight") or 0), "strategy": None,
                           "fixed": {"equity": eq / eq.iloc[0], "pos": doc["position"], "trades": doc["trades"],
                                     "label": f"MT5 EA {sym}"}})
            continue
        tf = a.get("timeframe") or ("1d" if src == "yahoo" else "4h")
        key = f"{src}:{os.path.basename(sym) if src == 'csv' else sym} {tf}"
        load_kw = {k: a[k] for k in ("build_from", "server_utc_offset", "tz", "bars", "seed") if k in a}
        log(f"Loading {key} ...")
        try:
            df = data[key] if data and key in data else get_data(src, sym, tf, a.get("start"), a.get("end"), **load_kw)
        except Exception as e:
            errors.append(f"{key}: {e}")
            log(f"  data error: {e}")
            lg.error(f"portfolio data {key}: {e}")
            continue
        log(f"  {len(df):,} bars {df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d}")
        comm, slip = SOURCE_COSTS.get(src, (0.001, 0.0005))
        overrides = {k: v for k, v in a.items() if k in Config.__dataclass_fields__}
        cfg = Config(**{"commission": comm, "slippage": slip, **spec.engine, **overrides, "initial_capital": 1.0})
        assets.append({"key": key, "df": df, "cfg": cfg, "weight": float(a.get("weight") or 0),
                       "strategy": a.get("strategy") or None})
    if not assets:
        raise RuntimeError("no asset data could be loaded: " + "; ".join(errors))
    given = [x["weight"] for x in assets]
    if sum(given) <= 0:
        for x in assets:
            x["weight"] = 1.0
    else:
        for x in assets:
            x["weight"] = x["weight"] or (100 - sum(given)) / max(1, sum(1 for g in given if not g)) or 1.0

    # 2) which strategies each asset needs
    every = all_strategy_names()
    if spec.strategy in ("best", "compare"):
        needed = {x["key"]: set(every) | ({"buy_and_hold"} if spec.strategy == "compare" else set()) for x in assets}
    else:
        needed = {x["key"]: {spec.strategy} for x in assets}
    for x in assets:
        if x.get("fixed"):
            needed[x["key"]] = set()
        elif x["strategy"] == "best":
            needed[x["key"]] |= set(every)
        elif x["strategy"]:
            needed[x["key"]].add(x["strategy"])

    wf = {"mode": spec.mode, "folds": spec.folds, "train_ratio": spec.train_ratio, "metric": spec.metric,
          "min_trades": spec.min_trades}
    tasks = [(x["key"], x["df"], n, x["cfg"], wf) for x in assets for n in sorted(needed[x["key"]])]
    log(f"\nTesting {len(tasks)} asset x strategy combinations "
        f"({'walk-forward, out-of-sample' if spec.mode == 'walkforward' else 'full-history backtest'}) ...")
    results: dict = {x["key"]: {} for x in assets}
    jobs = jobs or max(1, (os.cpu_count() or 2) - 1)
    done = 0
    if jobs > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(jobs) as ex:
            for key, name, r, err in ex.map(_asset_strategy_task, tasks):
                done += 1
                _collect(results, key, name, r, err, errors, log, done, len(tasks))
    else:
        for t in tasks:
            key, name, r, err = _asset_strategy_task(t)
            done += 1
            _collect(results, key, name, r, err, errors, log, done, len(tasks))

    # 3) assemble portfolio(s)
    if spec.strategy == "compare":
        labels = ["best"] + every + ["buy_and_hold"]
    else:
        labels = [spec.strategy]
    portfolios = {}
    for label in labels:
        built = _assemble(label, assets, results, spec, override=(spec.strategy != "compare"))
        if built:
            portfolios[label] = built
    if not portfolios:
        raise RuntimeError("no strategy produced results: " + "; ".join(errors[:5]))

    rows = []
    for label, p in portfolios.items():
        s = p["result"].stats
        rows.append({"strategy": label, "final_value": s["final_equity"], "cagr_%": s["cagr_%"],
                     "sharpe": s["sharpe"], "max_drawdown_%": s["max_drawdown_%"], "calmar": s["calmar"],
                     "trades": s["trades"], "buy_hold_%": s["buy_hold_return_%"],
                     "total_return_%": s["total_return_%"]})
    ranking = pd.DataFrame(rows).sort_values("sharpe", ascending=False).reset_index(drop=True)
    primary = ranking.iloc[0]["strategy"] if spec.strategy == "compare" else labels[0]
    out = PortfolioRun(portfolios, primary, ranking, errors)
    _log_history(spec, out, run_time)
    try:
        out.report = write_report(spec, out)
    except Exception as e:  # a report problem must not lose the results
        lg.exception(f"portfolio report failed: {e}")
    lg.info(f"portfolio '{spec.name}' ({spec.strategy}, {spec.mode}): {len(assets)} assets, "
            f"best {ranking.iloc[0]['strategy']} sharpe {ranking.iloc[0]['sharpe']}")
    return out


def _collect(results, key, name, r, err, errors, log, done, total):
    if err:
        errors.append(f"{key} {name}: {err}")
    else:
        results[key][name] = r
    if done % max(1, total // 20) == 0 or done == total:
        log(f"  {done}/{total} done")


def _assemble(label, assets, results, spec, override):
    sleeves, rows, all_trades = [], [], []
    for x in assets:
        if x.get("fixed"):  # MT5 EA: same tested equity curve in every strategy variant
            f = x["fixed"]
            sleeves.append({"key": x["key"], "weight": x["weight"], "equity": f["equity"], "pos": f["pos"],
                            "close": f["equity"]})
            res = Result(f["equity"], f["pos"], f["trades"], f["equity"], x["cfg"])
            st = res.stats
            rows.append({"asset": x["key"], "weight_%": x["weight"], "strategy": f["label"], "now": "-",
                         "from": str(f["equity"].index[0].date()), "return_%": st["total_return_%"],
                         "cagr_%": st["cagr_%"], "sharpe": st["sharpe"], "max_dd_%": st["max_drawdown_%"],
                         "trades": st["trades"], "win_rate_%": st["win_rate_%"], "buy_hold_%": np.nan,
                         "params": "{}"})
            all_trades.append(f["trades"].assign(asset=x["key"]))
            continue
        choice = (x["strategy"] if (override and x["strategy"]) else label)
        per = results[x["key"]]
        if choice == "best":
            if not any(n != "buy_and_hold" for n in per):
                continue
        elif choice not in per:
            continue
        eq, tr, pos, used, params, sig = build_sleeve(per, choice, x["cfg"].allow_short)
        sleeves.append({"key": x["key"], "weight": x["weight"], "equity": eq, "pos": pos,
                        "close": x["df"]["close"]})
        res = Result(eq * x["cfg"].initial_capital, pos, tr, eq, x["cfg"])
        st = res.stats
        b = x["df"]["close"].loc[eq.index[0]:]
        rows.append({"asset": x["key"], "weight_%": x["weight"], "strategy": used,
                     "now": {1.0: "LONG", -1.0: "SHORT"}.get(sig, "FLAT"), "from": str(eq.index[0].date()),
                     "return_%": st["total_return_%"], "cagr_%": st["cagr_%"], "sharpe": st["sharpe"],
                     "max_dd_%": st["max_drawdown_%"], "trades": st["trades"], "win_rate_%": st["win_rate_%"],
                     "buy_hold_%": round(100 * (b.iloc[-1] / b.iloc[0] - 1), 2), "params": json.dumps(params)})
        all_trades.append(tr.assign(asset=x["key"]))
    if not sleeves:
        return None
    tot = sum(s["weight"] for s in sleeves)
    for r in rows:
        r["weight_%"] = round(100 * r["weight_%"] / tot, 1)
    eq, bench, exposure = combine(sleeves, spec.capital, spec.rebalance, spec.rebalance_cost)
    trades = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
    cfg = Config(initial_capital=spec.capital)
    result = Result(eq, exposure, trades, bench, cfg,
                    {"strategy": label, "mode": spec.mode, "rebalance": spec.rebalance,
                     "assets": len(sleeves)})
    return {"result": result, "sleeves": pd.DataFrame(rows)}


def _log_history(spec, out: PortfolioRun, run_time):
    rows = [{"run_time": run_time, "portfolio": spec.name, "mode": spec.mode, "rebalance": spec.rebalance,
             "assets": ";".join(a.get("symbol", "") for a in spec.assets), **r.to_dict()}
            for _, r in out.ranking.iterrows()]
    journal._append(HISTORY, rows)


def write_report(spec: PortfolioSpec, out: PortfolioRun) -> str:
    import plotly.graph_objects as go
    from . import report
    p = out.portfolios[out.primary]
    extra = [f"<h2>Assets ({out.primary})</h2>" + p["sleeves"].to_html(index=False, border=0)]
    if len(out.portfolios) > 1:
        fig = go.Figure()
        for label, q in out.portfolios.items():
            e = q["result"].equity
            fig.add_trace(go.Scattergl(x=e.index, y=e, name=label, line=dict(width=2 if label == out.primary else 1)))
        fig.update_layout(title="Every strategy run as the whole portfolio", height=560, yaxis_type="log",
                          template="plotly_white", margin=dict(l=50, r=20, t=50, b=30))
        extra.insert(0, fig.to_html(full_html=False, include_plotlyjs=False))
        extra.insert(1, "<h2>Strategy ranking (portfolio level)</h2>" + out.ranking.to_html(index=False, border=0))
    if out.errors:
        extra.append("<h2>Skipped</h2><ul>" + "".join(f"<li>{e}</li>" for e in out.errors[:50]) + "</ul>")
    name = f"portfolio_{spec.name}_{spec.strategy}_{spec.mode}".replace(" ", "_")
    path = report.build(p["result"], f"Portfolio '{spec.name}' - {out.primary} ({spec.mode}, rebalance {spec.rebalance})",
                        paths.REPORTS / f"{name}.html", extra_html="".join(extra))
    return str(path)
