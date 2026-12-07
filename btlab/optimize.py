"""Parameter search and walk-forward analysis.

Grid search on ALL the data tells you what *would have* worked - it is curve-fitted
by construction. Walk-forward analysis is the honest test: optimise on a training
window, trade the next unseen window with those parameters, roll forward, and
stitch the unseen windows together. Judge a strategy on its walk-forward (OOS) results.
"""
from __future__ import annotations

import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .engine import Config, Result, run
from .metrics import compute
from .strategies import get

_G: dict = {}


def param_grid(strat, grid: dict | None = None) -> list[dict]:
    grid = grid if grid is not None else strat.grid
    if not grid:
        return [dict(strat.defaults)]
    keys = list(grid)
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]
    return [{**strat.defaults, **p} for p in combos if strat.valid({**strat.defaults, **p})]


def score(stats: dict, metric: str, min_trades: int) -> float:
    if stats["trades"] < min_trades:
        return -np.inf
    v = stats[metric]
    if metric.startswith("max_drawdown"):
        return v  # closer to 0 is better (values are negative)
    return v if np.isfinite(v) else -np.inf


def _init(df, strat_name, cfg):
    strat = get(strat_name)
    _G.update(df=df, strat=strat, cfg=strat.config(cfg))


def _eval(params):
    df, strat, cfg = _G["df"], _G["strat"], _G["cfg"]
    res = run(df, strat(df, **params), cfg, params)
    return params, res.stats


def grid_search(df: pd.DataFrame, strategy: str, cfg: Config | None = None, grid: dict | None = None,
                metric: str = "sharpe", min_trades: int = 10, n_jobs: int | None = None) -> pd.DataFrame:
    cfg = cfg or Config()
    strat = get(strategy)
    combos = param_grid(strat, grid)
    n_jobs = n_jobs if n_jobs is not None else max(1, (os.cpu_count() or 2) - 1)
    if n_jobs > 1 and len(combos) > 4:
        with ProcessPoolExecutor(n_jobs, initializer=_init, initargs=(df, strategy, cfg)) as ex:
            results = list(ex.map(_eval, combos, chunksize=max(1, len(combos) // (n_jobs * 4))))
    else:
        _init(df, strategy, cfg)
        results = [_eval(p) for p in combos]
    rows = [{**{f"p_{k}": v for k, v in p.items()}, **s, "score": score(s, metric, min_trades)} for p, s in results]
    return pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)


def _params_from_row(row: pd.Series) -> dict:
    out = {}
    for k, v in row.items():
        if k.startswith("p_"):
            out[k[2:]] = v.item() if isinstance(v, np.generic) else v
    return out


def walk_forward(df: pd.DataFrame, strategy: str, cfg: Config | None = None, grid: dict | None = None,
                 folds: int = 6, train_ratio: float = 0.7, anchored: bool = False, metric: str = "sharpe",
                 min_trades: int = 5, n_jobs: int | None = None, verbose: bool = True) -> dict:
    """
    Splits the data into `folds` consecutive out-of-sample (OOS) windows. Each is
    preceded by a training window (rolling, or anchored at the start of the data).
    train_ratio = share of each (train+test) segment used for training when rolling.
    """
    cfg = cfg or Config()
    strat = get(strategy)
    n = len(df)
    # size the windows so that `folds` test windows tile the data after the first train window
    seg = n / (folds * (1 - train_ratio) + train_ratio)
    test_len = int(seg * (1 - train_ratio))
    train_len = int(seg * train_ratio)
    if test_len < 50 or train_len < 100:
        raise ValueError("not enough data for this many folds - use fewer folds or more history")

    fold_rows, oos_rets, oos_trades, oos_pos = [], [], [], []
    for k in range(folds):
        test_start = train_len + k * test_len
        test_end = n if k == folds - 1 else test_start + test_len
        train_start = 0 if anchored else test_start - train_len
        train = df.iloc[train_start:test_start]
        table = grid_search(train, strategy, cfg, grid, metric, min_trades, n_jobs)
        best_row = table.iloc[0]
        best = _params_from_row(best_row)
        # indicators need warm-up: compute signals on history up to test_end (all causal), trade only the test window
        hist = df.iloc[:test_end]
        sig = strat(hist, **best).iloc[test_start:]
        test = df.iloc[test_start:test_end]
        res = run(test, sig, strat.config(cfg), best)
        s = res.stats
        fold_rows.append({"fold": k + 1, "train_from": train.index[0].date(), "test_from": test.index[0].date(),
                          "test_to": test.index[-1].date(), **{f"p_{a}": b for a, b in best.items()},
                          f"is_{metric}": best_row[metric], f"oos_{metric}": s[metric],
                          "is_cagr_%": best_row["cagr_%"], "oos_cagr_%": s["cagr_%"],
                          "oos_return_%": s["total_return_%"], "oos_max_dd_%": s["max_drawdown_%"],
                          "oos_trades": s["trades"]})
        oos_rets.append(res.returns)
        oos_trades.append(res.trades)
        oos_pos.append(res.position)
        if verbose:
            print(f"  fold {k + 1}/{folds}: best {best} | IS {metric}={best_row[metric]:.2f} "
                  f"-> OOS {metric}={s[metric]:.2f}, return {s['total_return_%']:.1f}%", flush=True)

    rets = pd.concat(oos_rets)
    equity = cfg.initial_capital * (1 + rets).cumprod()
    oos_df = df.loc[equity.index]
    bench = pd.Series(cfg.initial_capital * oos_df["close"].to_numpy() / oos_df["open"].iloc[0], index=equity.index)
    trades = pd.concat(oos_trades, ignore_index=True)
    pos = pd.concat(oos_pos)
    oos = Result(equity, pos, trades, bench, cfg, {"walk_forward": True})
    folds_df = pd.DataFrame(fold_rows)
    is_cagr = folds_df["is_cagr_%"].mean()
    wfe = folds_df["oos_cagr_%"].mean() / is_cagr if is_cagr > 0 else np.nan
    return {"oos": oos, "folds": folds_df, "wf_efficiency": wfe,
            "params_stable": folds_df.filter(like="p_").nunique().to_dict()}
