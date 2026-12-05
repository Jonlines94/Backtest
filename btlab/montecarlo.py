"""Monte Carlo robustness tests on the trade list.

A single backtest is one path through history. Resampling the trades shows the
range of outcomes the same edge could plausibly produce - especially how deep
drawdowns can get - which is what you should size positions on.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def simulate(trades: pd.DataFrame, n_sims: int = 5000, method: str = "bootstrap", seed: int = 42,
             ruin_dd: float = 0.5, skip_prob: float = 0.0) -> dict:
    """
    method: "bootstrap" (draw trades with replacement - varies the outcome)
            "shuffle"   (reorder the same trades - same final return, varies drawdown)
    skip_prob: randomly drop this share of trades (missed fills, downtime).
    ruin_dd:   drawdown treated as "ruin" for the risk-of-ruin estimate.
    """
    r = trades["equity_return"].to_numpy(dtype=float)
    if len(r) < 5:
        return {"error": "need at least 5 trades for Monte Carlo"}
    rng = np.random.default_rng(seed)
    n = len(r)
    finals = np.empty(n_sims)
    mdds = np.empty(n_sims)
    for k in range(n_sims):
        seq = rng.choice(r, n, replace=True) if method == "bootstrap" else rng.permutation(r)
        if skip_prob:
            seq = seq[rng.random(n) >= skip_prob]
        curve = np.cumprod(1 + seq)
        finals[k] = curve[-1] - 1 if len(curve) else 0.0
        peak = np.maximum.accumulate(np.concatenate([[1.0], curve]))
        mdds[k] = (np.concatenate([[1.0], curve]) / peak - 1).min()
    pct = [5, 25, 50, 75, 95]
    return {
        "method": method,
        "sims": n_sims,
        "trades_per_sim": n,
        "final_return_%": {f"p{p}": round(100 * float(np.percentile(finals, p)), 2) for p in pct},
        "max_drawdown_%": {f"p{p}": round(100 * float(np.percentile(mdds, 100 - p)), 2) for p in pct},
        "prob_loss_%": round(100 * float((finals < 0).mean()), 2),
        f"prob_dd_worse_than_{int(ruin_dd * 100)}%": round(100 * float((mdds <= -ruin_dd).mean()), 2),
        "_finals": finals,
        "_mdds": mdds,
    }
