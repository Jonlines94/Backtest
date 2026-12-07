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
        assert w.stack.count() == 7 and w.f_strategy.count() == len(gui.REGISTRY)
        w.close()
    finally:
        sys.stdout, sys.stderr = out, err


def test_portfolio_combine_math():
    from btlab.portfolio import combine
    idx = pd.date_range("2024-01-01", periods=60, freq="1D", tz="UTC")
    a = pd.Series(np.linspace(1, 2, 60), index=idx)            # doubles
    b = pd.Series(np.linspace(1, 0.5, 60), index=idx)          # halves
    pos = pd.Series(1.0, index=idx)
    sleeves = [{"weight": 1, "equity": a, "pos": pos, "close": a}, {"weight": 1, "equity": b, "pos": pos, "close": b}]
    eq, bench, expo = combine(sleeves, 1000, rebalance="none", cost=0)
    assert eq.iloc[-1] == pytest.approx(500 * 2 + 500 * 0.5)   # no rebalancing = sum of sleeves
    assert bench.iloc[-1] == pytest.approx(eq.iloc[-1]) and expo.iloc[-1] == pytest.approx(1.0)
    eq_m, _, _ = combine(sleeves, 1000, rebalance="weekly", cost=0)
    assert eq_m.iloc[-1] != pytest.approx(eq.iloc[-1])          # rebalancing changes the path


def test_portfolio_compare_and_best():
    from btlab.portfolio import PortfolioSpec, guess_source, run_portfolio
    assert guess_source("BTCUSDT") == "binance" and guess_source("AAPL") == "yahoo" and guess_source("x.csv") == "csv"
    data = {"synthetic:A 4h": synthetic(4000, "4h", seed=1), "synthetic:B 1d": synthetic(1500, "1d", seed=2)}
    spec = PortfolioSpec(assets=[{"source": "synthetic", "symbol": "A", "timeframe": "4h", "weight": 60},
                                 {"source": "synthetic", "symbol": "B", "timeframe": "1d", "allow_short": False}],
                         strategy="compare", folds=3, capital=10_000)
    out = run_portfolio(spec, jobs=1, log=lambda m: None, data=data)
    assert {"best", "buy_and_hold", "sma_cross", "ensemble_vote"} <= set(out.portfolios)
    sl = out.portfolios["best"]["sleeves"]
    assert list(sl["weight_%"]) == [60.0, 40.0]
    assert sl.loc[1, "now"] in ("LONG", "FLAT")                  # long-only asset never shows SHORT
    eq = out.portfolios["best"]["result"].equity
    assert eq.iloc[0] == pytest.approx(10_000, rel=0.05) and np.isfinite(eq.iloc[-1])


def test_yahoo_any_timeframe_and_current_yfinance_api(tmp_path, monkeypatch):
    """yfinance 1.x rejects unknown keywords (e.g. progress=); 6h etc. must be built from 1h bars."""
    import sys
    import types
    from btlab.data import yahoo
    seen = {}

    class Ticker:
        def __init__(self, symbol):
            pass

        def history(self, period="1mo", interval="1d", start=None, end=None, prepost=False, actions=True,
                    auto_adjust=True, back_adjust=False, repair=False, keepna=False, rounding=False,
                    timeout=10, raise_errors=False):  # exact yfinance 1.8 signature: no **kwargs
            seen["interval"] = interval
            df = synthetic(300, "1h").rename(columns=str.title)
            return df.tz_convert("America/New_York")

    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(Ticker=Ticker))
    monkeypatch.setattr(yahoo, "cache_path", lambda *a: tmp_path / "spy.parquet")
    out = yahoo.download("SPY", "6h", verbose=False)
    assert seen["interval"] == "60m" and len(out) > 40
    assert (out.index.to_series().diff().dropna() >= pd.Timedelta("6h")).all()


# ------------------------------------------------------------------ bot builder
def test_builder_bot_equals_handwritten_strategy(tmp_path, monkeypatch):
    from btlab import builder, paths
    from btlab.strategies import REGISTRY
    monkeypatch.setattr(paths, "APP", tmp_path)
    df = synthetic(3000, "4h")
    bot = builder.save({"name": "My EMA", "long_entry": {"rules": ["EMA(12) > EMA(55)"]},
                        "short_entry": {"rules": ["EMA(12) < EMA(55)"]}})
    assert bot.key == "bot_my_ema" and "bot_my_ema" in REGISTRY
    ours = REGISTRY["bot_my_ema"](df)
    ref = REGISTRY["ema_cross"](df, fast=12, slow=55).fillna(0.0)
    assert (ours.iloc[100:] == ref.iloc[100:]).mean() > 0.999       # same positions as the built-in strategy
    builder.delete("My EMA")
    assert "bot_my_ema" not in REGISTRY and not (tmp_path / "bots" / "my_ema.yaml").exists()


def test_builder_tunables_stops_walkforward_and_mql5(tmp_path, monkeypatch):
    from btlab import builder, paths
    monkeypatch.setattr(paths, "APP", tmp_path)
    bot = builder.save({"name": "pullback", "long_entry": {"rules": ["close > SMA(trend=100|200)",
                                                                      "RSI(2) crosses above 10|20"]},
                        "long_exit": {"match": "any", "rules": ["RSI(2) > lvl=70|90", "close < SMA(trend)"]},
                        "short_entry": {"rules": ["close < LOWEST(20)", "ADX(14) > 20"]},
                        "stops": {"sl_atr": 2.5}})
    assert bot.grid == {"trend": [100, 200], "p1": [10, 20], "lvl": [70, 90]}
    df = synthetic(6000, "4h")
    res = backtest(df, bot.key)
    assert res.config.sl_atr == 2.5 and "stop" in set(res.trades.exit_reason)   # the bot's own stop is used
    wf = walk_forward(df, bot.key, Config(), folds=3, n_jobs=1, verbose=False)
    assert set(wf["folds"].filter(like="p_").columns) == {"p_trend", "p_p1", "p_lvl"}
    src = builder.export_mql5(bot).read_text()
    assert "input int    Inp_trend" in src and "InpSL_ATR       = 2.5" in src and "EXTREME(L, (int)20, false" in src
    assert src.count("{") == src.count("}") and src.count("(") == src.count(")")
    for bad in ("close >", "FOO(3) > 1", "EMA(x) > 1", "MACD.zzz(1,2,3) > 0", "RSI(14) 30"):
        with pytest.raises(builder.RuleError):
            builder.from_dict({"name": "x", "long_entry": [bad]})


# ------------------------------------------------------------------ MT5 Strategy Tester reports
SAMPLE_REPORT = __import__("pathlib").Path(__file__).parent / "data" / "mt5_report_sample.htm"


def _xml_report(path):
    """Same report as SpreadsheetML (MT5's 'Report > XML')."""
    from btlab.mt5_tester import _read_text, _rows
    rows = _rows(_read_text(SAMPLE_REPORT))
    body = "".join("<Row>" + "".join(f'<Cell><Data ss:Type="String">{c}</Data></Cell>' for c in r) + "</Row>"
                   for r in rows)
    path.write_text('<?xml version="1.0"?><Workbook xmlns="urn:schemas-microsoft-com:office:spreadsheet" '
                    f'xmlns:ss="urn:schemas-microsoft-com:office:spreadsheet"><Worksheet><Table>{body}</Table>'
                    '</Worksheet></Workbook>', encoding="utf-8")
    return path


def test_mt5_report_parsing_reconciles(tmp_path):
    from btlab import mt5_tester
    for path in (SAMPLE_REPORT, _xml_report(tmp_path / "r.xml")):
        rep = mt5_tester.parse_report(path)
        assert rep.info["Expert"] == "EdgeLabEA" and rep.initial_deposit == 10_000
        assert len(rep.trades) == 4 and list(rep.trades.side) == ["long", "short", "long", "long"]  # in/out reversal
        # every cent of the balance change is in the trade list (profit + swap + commission)
        assert rep.trades.pnl.sum() == pytest.approx(rep.balance.iloc[-1] - rep.initial_deposit)
        res = mt5_tester.to_result(rep)
        assert res.equity.iloc[0] == 10_000 and res.equity.iloc[-1] == pytest.approx(11_533.8)


def test_mt5_ea_in_portfolio_and_ini(tmp_path, monkeypatch):
    from btlab import journal, mt5_tester, paths
    from btlab.portfolio import PortfolioSpec, run_portfolio
    monkeypatch.setattr(paths, "APP", tmp_path)
    monkeypatch.setattr(mt5_tester, "HISTORY", tmp_path / "bot_history.csv")
    monkeypatch.setattr(journal, "log", lambda: __import__("logging").getLogger("t"))
    doc = mt5_tester.import_report(SAMPLE_REPORT)
    assert doc["name"] == "EdgeLabEA" and mt5_tester.history()["bot"].tolist() == ["EdgeLabEA"]
    data = {"synthetic:A 1d": synthetic(3000, "1d", seed=3)}
    spec = PortfolioSpec(assets=[{"source": "ea", "symbol": "EdgeLabEA", "weight": 50},
                                 {"source": "synthetic", "symbol": "A", "timeframe": "1d", "weight": 50}],
                         strategy="sma_cross", mode="backtest", capital=10_000)
    monkeypatch.setattr("btlab.portfolio.HISTORY", tmp_path / "ph.csv")
    out = run_portfolio(spec, jobs=1, log=lambda m: None, data=data)
    sl = out.portfolios["sma_cross"]["sleeves"]
    assert list(sl["asset"]) == ["ea:EdgeLabEA", "synthetic:A 1d"] and sl.loc[0, "strategy"] == "MT5 EA EdgeLabEA"
    job = mt5_tester.job_from_entry({"name": "e", "file": "x.ex5", "symbol": "XAUUSD", "timeframe": "4h",
                                     "inputs": {"Lots": 0.1, "UseTrail": True}})
    ini = mt5_tester.write_ini(job, "btlab\\x.ex5", "rep", tmp_path / "t.ini").read_text(encoding="utf-16")
    for line in ("Expert=btlab\\x.ex5", "Symbol=XAUUSD", "Period=H4", "Model=1", "FromDate=1971.01.01",
                 "ShutdownTerminal=1", "Report=rep", "[TesterInputs]", "UseTrail=true"):
        assert line in ini
