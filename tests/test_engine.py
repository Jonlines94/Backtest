import numpy as np
import pandas as pd
import pytest

from btlab.data import synthetic
from btlab.data.store import resample
from btlab.data.tradingview import load as load_csv
from btlab.engine import Config, backtest, run
from btlab.optimize import grid_search, walk_forward
from btlab.strategies import REGISTRY
from btlab import montecarlo


def bars(prices_open, prices_close, highs=None, lows=None):
    idx = pd.date_range("2024-01-01", periods=len(prices_open), freq="1D", tz="UTC")
    o, c = np.array(prices_open, float), np.array(prices_close, float)
    h = np.array(highs, float) if highs is not None else np.maximum(o, c)
    l = np.array(lows, float) if lows is not None else np.minimum(o, c)
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": 1.0}, index=idx)


NOCOST = Config(commission=0, slippage=0)


def test_fills_at_next_open_no_lookahead():
    df = bars([100, 110, 120, 130], [105, 115, 125, 135])
    sig = pd.Series([1, 1, 1, 1], index=df.index)
    res = run(df, sig, NOCOST)
    t = res.trades.iloc[0]
    assert t.entry_price == 110          # signal at bar0 close -> fill at bar1 open
    assert t.entry_time == df.index[1]
    assert res.equity.iloc[0] == 10_000  # flat on bar 0


def test_pnl_and_costs():
    df = bars([100, 100, 110], [100, 100, 110])
    sig = pd.Series([1, 0, 0], index=df.index)  # long at bar1 open (100), exit at bar2 open (110)
    res = run(df, sig, Config(commission=0.001, slippage=0))
    t = res.trades.iloc[0]
    units = 10_000 / 100
    expected = units * 10 - units * 100 * 0.001 - units * 110 * 0.001
    assert t.pnl == pytest.approx(expected)
    assert res.equity.iloc[-1] == pytest.approx(10_000 + expected)


def test_short_profit():
    df = bars([100, 100, 90], [100, 100, 90])
    res = run(df, pd.Series([-1, 0, 0], index=df.index), NOCOST)
    assert res.trades.iloc[0].pnl == pytest.approx(1000)


def test_long_only_ignores_shorts():
    df = bars([100, 100, 90], [100, 100, 90])
    res = run(df, pd.Series([-1, 0, 0], index=df.index), Config(commission=0, slippage=0, allow_short=False))
    assert len(res.trades) == 0


def test_stop_loss_gap_fills_at_open():
    # entry at 100, 5% stop at 95; next bar gaps down to open 90 -> fill at 90, not 95
    df = bars([100, 100, 90, 90], [100, 100, 91, 91], highs=[100, 101, 92, 92], lows=[100, 99, 89, 89])
    res = run(df, pd.Series(1, index=df.index), Config(commission=0, slippage=0, sl_pct=0.05))
    t = res.trades.iloc[0]
    assert t.exit_reason == "stop" and t.exit_price == 90
    assert len(res.trades) == 1  # no re-entry while the signal stays long


def test_stop_before_target_same_bar():
    df = bars([100, 100, 100], [100, 100, 100], highs=[100, 100, 120], lows=[100, 100, 80])
    res = run(df, pd.Series(1, index=df.index), Config(commission=0, slippage=0, sl_pct=0.05, tp_pct=0.05))
    assert res.trades.iloc[0].exit_reason == "stop"


def test_signals_are_causal():
    """Changing future data must not change past signals for any strategy."""
    df = synthetic(3000, "1h")
    cut = 2000
    future_changed = df.copy()
    future_changed.iloc[cut:, :4] *= 1.5
    for name, s in REGISTRY.items():
        a = s(df).iloc[:cut]
        b = s(future_changed).iloc[:cut]
        pd.testing.assert_series_equal(a, b, check_names=False, obj=name)


def test_all_strategies_run():
    df = synthetic(4000, "1h")
    for name in REGISTRY:
        res = backtest(df, name)
        assert np.isfinite(res.equity.iloc[-1]), name
        assert "sharpe" in res.stats


def test_grid_and_walkforward():
    df = synthetic(6000, "1h")
    table = grid_search(df, "sma_cross", grid={"fast": [10, 20], "slow": [50, 100]}, n_jobs=1)
    assert len(table) == 4
    wf = walk_forward(df, "sma_cross", grid={"fast": [10, 20], "slow": [50, 100]}, folds=3, n_jobs=1, verbose=False)
    assert len(wf["folds"]) == 3
    assert wf["oos"].equity.index.is_monotonic_increasing
    # OOS period must not overlap the first training window
    assert wf["oos"].equity.index[0] > df.index[0]


def test_montecarlo():
    df = synthetic(6000, "1h")
    res = backtest(df, "sma_cross")
    mc = montecarlo.simulate(res.trades, n_sims=200)
    assert mc["final_return_%"]["p5"] <= mc["final_return_%"]["p95"]


def test_resample_and_csv(tmp_path):
    df = synthetic(600, "1h")
    r = resample(df, "4h")
    assert r["high"].iloc[0] == df["high"].iloc[:4].max() and r["volume"].iloc[0] == df["volume"].iloc[:4].sum()
    p = tmp_path / "tv.csv"
    out = df.reset_index()
    out["time"] = [int(t.timestamp()) for t in out["time"]]  # TradingView UNIX export
    out.rename(columns={"volume": "Volume"}).to_csv(p, index=False)
    loaded = load_csv(str(p))
    assert len(loaded) == len(df) and loaded.index[0] == df.index[0]


def test_journal_forward_record_and_history(tmp_path, monkeypatch):
    from btlab import journal
    monkeypatch.setattr(journal, "RESULTS", tmp_path / "results_history.csv")
    monkeypatch.setattr(journal, "DATA", tmp_path / "data_log.csv")
    monkeypatch.setattr(journal, "HISTORY_HTML", tmp_path / "history.html")
    base = {"market": "binance:BTCUSDT", "timeframe": "4h", "strategy": "sma_cross", "oos_sharpe": 1.0}
    runs = [("2026-01-01T00:00:00+00:00", 1, 100.0), ("2026-01-02T00:00:00+00:00", -1, 110.0),
            ("2026-01-03T00:00:00+00:00", 0, 99.0)]
    for t, sig, px in runs:  # appended run by run, like real scans
        journal.append_results([{**base, "run_time": t, "signal": sig, "last_price": px}])
        journal.append_data([{"run_time": t, "market": "binance:BTCUSDT", "timeframe": "4h", "bars": 100}])
    fwd = journal.forward_record(pd.read_csv(journal.RESULTS)).iloc[0]
    # long 100->110 (+10%), then short 110->99 (+10%) => 1.1 * 1.1 - 1 = 21%
    assert fwd["forward_return_%"] == pytest.approx(21.0)
    assert fwd["runs_logged"] == 3
    assert journal.build_history_report().endswith("history.html")


def test_updater_versions_and_swap(tmp_path, monkeypatch):
    from btlab import updater
    assert updater.is_newer("0.2.0", "0.1.9") and updater.is_newer("v1.0", "0.9.9")
    assert not updater.is_newer("0.1.0", "0.1.0") and not updater.is_newer("0.0.9", "0.1.0")

    # full install path against a fake release, on a fake "exe"
    exe, payload = tmp_path / "btlab.exe", b"NEW-EXE-BYTES" * 1000
    exe.write_bytes(b"old")
    import hashlib
    digest = hashlib.sha256(payload).hexdigest()

    def fake_download(url, dest, token="", progress=True):
        dest.write_bytes(payload if url == "exe" else f"{digest}  btlab.exe".encode())
    monkeypatch.setattr(updater, "_download", fake_download)
    rel = {"version": "9.9.9", "url": "exe", "sha256_url": "sha", "size": len(payload), "notes": ""}
    assert updater.install(rel, restart=False, exe=exe)
    assert exe.read_bytes() == payload and (tmp_path / "btlab.exe.old").read_bytes() == b"old"

    # a corrupted download must leave the current exe untouched
    def bad_download(url, dest, token="", progress=True):
        dest.write_bytes(b"garbage" if url == "exe" else f"{digest}  btlab.exe".encode())
    monkeypatch.setattr(updater, "_download", bad_download)
    assert not updater.install({**rel, "size": None}, restart=False, exe=exe)
    assert exe.read_bytes() == payload and not (tmp_path / "btlab.exe.new").exists()


def test_gui_builds(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    import sys
    from PySide6.QtWidgets import QApplication
    from btlab import gui
    app = QApplication.instance() or QApplication([])
    out, err = sys.stdout, sys.stderr
    try:
        w = gui.MainWindow()
        assert w.stack.count() == 5 and w.f_strategy.count() == len(gui.REGISTRY)
        w.close()
    finally:
        sys.stdout, sys.stderr = out, err
