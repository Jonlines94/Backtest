"""Portfolio page: build a portfolio of stocks + crypto, test it from one pot of money, chart it."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFrame, QGridLayout, QHBoxLayout, QHeaderView,
    QLabel, QLineEdit, QMessageBox, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from . import runner
from .metrics import drawdown_series
from .portfolio import PortfolioSpec, guess_source, run_portfolio
from .strategies import REGISTRY

SOURCES = ["yahoo", "binance", "binance-um", "mt5", "csv", "ea", "synthetic"]  # ea = MT5 EA test result
TIMEFRAMES = ["1h", "2h", "4h", "6h", "12h", "1d", "1w"]
LINE_COLORS = ["#3b82f6", "#22c55e", "#f59e0b", "#ec4899", "#a855f7", "#14b8a6", "#ef4444", "#eab308",
               "#06b6d4", "#84cc16", "#f97316", "#8b5cf6"]

pg.setConfigOptions(antialias=True, background="#020617", foreground="#94a3b8")


def strategy_choices(include_modes=True):
    out = []
    if include_modes:
        out += [("Best per asset (walk-forward picks the best strategy)", "best"),
                ("Compare ALL strategies (runs every one, ranks them)", "compare")]
    out += [(f"{n}  -  {s.doc}", n) for n, s in REGISTRY.items()]
    return out


class PortfolioPage(QWidget):
    def __init__(self, win):
        super().__init__()
        from .gui import button, card, fill, label, sign_color, table
        self._fill, self._sign_color = fill, sign_color
        self.win = win
        self.run_out = None
        self.setObjectName("page")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 22, 28, 16)
        lay.setSpacing(10)
        lay.addWidget(label("Portfolio", "title"))
        lay.addWidget(label("One pot of money split across stocks and crypto, each traded by a strategy. "
                            "Assets that list later sit in cash until their history starts.", "subtitle"))

        # ---- settings row
        row = QHBoxLayout()
        self.capital = QDoubleSpinBox()
        self.capital.setRange(100, 1e9)
        self.capital.setDecimals(0)
        self.capital.setSingleStep(1000)
        self.capital.setPrefix("$ ")
        self.strategy = QComboBox()
        for text, val in strategy_choices():
            self.strategy.addItem(text, val)
        self.strategy.setMinimumWidth(330)
        self.mode = QComboBox()
        self.mode.addItem("Walk-forward (honest)", "walkforward")
        self.mode.addItem("Backtest (in-sample)", "backtest")
        self.rebalance = QComboBox()
        for r in ("monthly", "quarterly", "weekly", "yearly", "none"):
            self.rebalance.addItem(f"Rebalance {r}" if r != "none" else "No rebalancing", r)
        for w, t in ((QLabel("Start with"), None), (self.capital, None), (QLabel("Strategy"), None),
                     (self.strategy, None), (self.mode, None), (self.rebalance, None)):
            row.addWidget(w)
        row.addStretch(1)
        self.btn_run = button("Run portfolio", "primary", self.run)
        row.addWidget(self.btn_run)
        lay.addLayout(row)

        # ---- add assets row
        add = QHBoxLayout()
        self.quick = QLineEdit()
        self.quick.setPlaceholderText("Add stocks & crypto, e.g.  AAPL, MSFT, TSLA, BTCUSDT, ETHUSDT, SOLUSDT   "
                                      "(add :20 for a 20% weight, e.g. SPY:40)")
        self.quick.returnPressed.connect(self.quick_add)
        add.addWidget(self.quick, 1)
        add.addWidget(button("Add", None, self.quick_add))
        add.addWidget(button("Add all from Markets", None, self.add_from_markets))
        add.addWidget(button("Equal weights", None, self.equal_weights))
        add.addWidget(button("Remove selected", None, self.remove_selected))
        add.addWidget(button("Save portfolio", None, self.save))
        lay.addLayout(add)

        # ---- main split: assets | chart
        split = QSplitter(Qt.Vertical)
        top = QSplitter(Qt.Horizontal)
        self.assets = QTableWidget(0, 6)
        self.assets.setHorizontalHeaderLabels(["Symbol", "Source", "TF", "Weight %", "Strategy", "Shorts"])
        self.assets.verticalHeader().setVisible(False)
        self.assets.setSelectionBehavior(QAbstractItemView.SelectRows)
        hh = self.assets.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.Interactive)
        hh.setStretchLastSection(False)
        for i, wdt in enumerate((88, 92, 56, 62, 132, 50)):
            self.assets.setColumnWidth(i, wdt)
        top.addWidget(self.assets)

        chart_box = QWidget()
        cv = QVBoxLayout(chart_box)
        cv.setContentsMargins(6, 0, 0, 0)
        cards = QGridLayout()
        cards.setSpacing(8)
        self.cards = {}
        for i, (k, t) in enumerate((("end", "Portfolio value"), ("cagr", "CAGR"), ("sharpe", "Sharpe"),
                                    ("dd", "Max drawdown"), ("bh", "Buy & hold same assets"))):
            f, v = card(t)
            v.setStyleSheet("font-size:17px")
            self.cards[k] = v
            cards.addWidget(f, 0, i)
        cv.addLayout(cards)
        self.plot = pg.PlotWidget(axisItems={"bottom": pg.DateAxisItem()})
        self.plot.setLogMode(y=True)
        self.plot.showGrid(x=True, y=True, alpha=0.15)
        self.plot.setLabel("left", "Portfolio value ($, log)")
        self.legend = self.plot.addLegend(offset=(10, 10), labelTextColor="#e2e8f0", brush=pg.mkBrush("#0f172a99"))
        self.legend.setLabelTextSize("8pt")
        self.dd = pg.PlotWidget(axisItems={"bottom": pg.DateAxisItem()})
        self.dd.setXLink(self.plot)
        self.dd.setMaximumHeight(130)
        self.dd.showGrid(x=True, y=True, alpha=0.15)
        self.dd.setLabel("left", "Drawdown %")
        cv.addWidget(self.plot, 3)
        cv.addWidget(self.dd, 1)
        top.addWidget(chart_box)
        top.setSizes([540, 860])
        split.addWidget(top)

        self.tabs = QTabWidget()
        self.t_sleeves = table(["Asset", "Weight %", "Strategy used", "Now", "Tested from", "Return %", "CAGR %",
                                "Sharpe", "Max DD %", "Trades", "Win %", "Buy & hold %"])
        sh = self.t_sleeves.horizontalHeader()
        sh.setSectionResizeMode(QHeaderView.ResizeToContents)
        sh.setSectionResizeMode(2, QHeaderView.Stretch)
        self.t_rank = table(["Strategy", "Final value", "CAGR %", "Sharpe", "Max DD %", "Calmar", "Trades",
                             "Total return %"])
        self.t_rank.itemSelectionChanged.connect(self.rank_selected)
        res_tab = QWidget()
        rl = QVBoxLayout(res_tab)
        rl.setContentsMargins(0, 6, 0, 0)
        rl.addWidget(self.t_sleeves)
        rank_tab = QWidget()
        kl = QVBoxLayout(rank_tab)
        kl.setContentsMargins(0, 6, 0, 0)
        kl.addWidget(label("Every strategy run as the whole portfolio. Click a row to chart it.", "subtitle"))
        kl.addWidget(self.t_rank)
        self.tabs.addTab(res_tab, "Assets")
        self.tabs.addTab(rank_tab, "Strategy ranking")
        split.addWidget(self.tabs)
        split.setSizes([470, 260])
        lay.addWidget(split, 1)

        foot = QHBoxLayout()
        self.info = label("", "subtitle")
        foot.addWidget(self.info, 1)
        self.btn_report = button("Open full report", None, self.open_report)
        self.btn_report.setDisabled(True)
        foot.addWidget(self.btn_report)
        lay.addLayout(foot)
        self.load()

    def refresh_strategies(self):
        cur = self.strategy.currentData()
        self.strategy.clear()
        for text, val in strategy_choices():
            self.strategy.addItem(text, val)
        self.strategy.setCurrentIndex(max(self.strategy.findData(cur), 0))
        for r in range(self.assets.rowCount()):
            st = self.assets.cellWidget(r, 4)
            keep = st.currentData()
            st.clear()
            st.addItem("(portfolio setting)", "")
            st.addItem("best", "best")
            for n in REGISTRY:
                st.addItem(n, n)
            st.setCurrentIndex(max(st.findData(keep), 0))

    # ------------------------------------------------------------ assets table
    def add_asset(self, a: dict):
        r = self.assets.rowCount()
        self.assets.insertRow(r)
        sym = str(a.get("symbol", ""))
        self.assets.setItem(r, 0, QTableWidgetItem(sym))
        src = QComboBox()
        src.addItems(SOURCES)
        src.setCurrentText(a.get("source") or guess_source(sym))
        self.assets.setCellWidget(r, 1, src)
        tf = QComboBox()
        tf.addItems(TIMEFRAMES)
        tf.setCurrentText(a.get("timeframe") or ("1d" if src.currentText() == "yahoo" else "4h"))
        self.assets.setCellWidget(r, 2, tf)
        w = a.get("weight")
        self.assets.setItem(r, 3, QTableWidgetItem("" if not w else f"{float(w):g}"))
        st = QComboBox()
        st.addItem("(portfolio setting)", "")
        st.addItem("best", "best")
        for n in REGISTRY:
            st.addItem(n, n)
        idx = st.findData(a.get("strategy") or "")
        st.setCurrentIndex(max(idx, 0))
        self.assets.setCellWidget(r, 4, st)
        sh = QCheckBox()
        sh.setChecked(bool(a.get("allow_short", src.currentText() != "yahoo")))
        holder = QWidget()
        hl = QHBoxLayout(holder)
        hl.setContentsMargins(18, 0, 0, 0)
        hl.addWidget(sh)
        self.assets.setCellWidget(r, 5, holder)
        # keep any other per-asset settings (bars, server_utc_offset, slippage...) with the row
        self.assets.item(r, 0).setData(Qt.UserRole, {k: v for k, v in a.items()
                                                     if k not in ("symbol", "source", "timeframe", "weight",
                                                                  "strategy", "allow_short")})

    def read_assets(self) -> list[dict]:
        out = []
        for r in range(self.assets.rowCount()):
            sym = (self.assets.item(r, 0).text() if self.assets.item(r, 0) else "").strip()
            if not sym:
                continue
            w = (self.assets.item(r, 3).text() if self.assets.item(r, 3) else "").strip().rstrip("%")
            a = {"symbol": sym, "source": self.assets.cellWidget(r, 1).currentText(),
                 "timeframe": self.assets.cellWidget(r, 2).currentText(), "weight": float(w) if w else 0}
            st = self.assets.cellWidget(r, 4).currentData()
            if st:
                a["strategy"] = st
            a["allow_short"] = self.assets.cellWidget(r, 5).findChild(QCheckBox).isChecked()
            a.update(self.assets.item(r, 0).data(Qt.UserRole) or {})
            out.append(a)
        return out

    def quick_add(self):
        for tok in self.quick.text().replace(";", ",").replace(" ", ",").split(","):
            tok = tok.strip()
            if not tok:
                continue
            sym, _, w = tok.partition(":")
            src = guess_source(sym)
            self.add_asset({"symbol": sym.upper() if src != "csv" else sym, "source": src,
                            "weight": float(w) if w else 0, "allow_short": src != "yahoo"})
        self.quick.clear()

    def add_from_markets(self):
        have = {(a["source"], a["symbol"]) for a in self.read_assets()}
        for label_, src, sym, tf, *_ in runner._markets(runner.load_config()):
            if (src, sym) not in have:
                self.add_asset({"symbol": sym, "source": src, "timeframe": tf})

    def equal_weights(self):
        n = self.assets.rowCount()
        for r in range(n):
            self.assets.setItem(r, 3, QTableWidgetItem(f"{100 / n:.4g}" if n else ""))

    def remove_selected(self):
        for r in sorted({i.row() for i in self.assets.selectedIndexes()}, reverse=True):
            self.assets.removeRow(r)

    def spec(self) -> PortfolioSpec:
        conf = runner.load_config()
        spec = PortfolioSpec.from_config(conf)
        spec.assets = self.read_assets()
        spec.capital = self.capital.value()
        spec.strategy = self.strategy.currentData()
        spec.mode = self.mode.currentData()
        spec.rebalance = self.rebalance.currentData()
        return spec

    def load(self):
        spec = PortfolioSpec.from_config(runner.load_config())
        self.capital.setValue(spec.capital)
        self.strategy.setCurrentIndex(max(self.strategy.findData(spec.strategy), 0))
        self.mode.setCurrentIndex(max(self.mode.findData(spec.mode), 0))
        self.rebalance.setCurrentIndex(max(self.rebalance.findData(spec.rebalance), 0))
        self.assets.setRowCount(0)
        for a in spec.assets:
            self.add_asset(a)

    def save(self):
        import shutil
        import yaml
        from . import paths
        conf = runner.load_config()
        keep = (conf.get("portfolio") or {}).get("in_auto", True)
        conf["portfolio"] = {**self.spec().to_config(), "in_auto": keep}
        shutil.copy(paths.CONFIG, paths.CONFIG.with_suffix(".yaml.bak"))
        with open(paths.CONFIG, "w", encoding="utf-8") as f:
            f.write("# btlab settings (saved from the app; previous version in btlab_config.yaml.bak)\n")
            yaml.safe_dump(conf, f, sort_keys=False, default_flow_style=None, width=140)
        self.win.statusBar().showMessage("Portfolio saved - auto mode will keep re-testing and logging it.", 6000)

    # ------------------------------------------------------------ running
    def run(self):
        spec = self.spec()
        if not spec.assets:
            QMessageBox.information(self, "No assets", "Add some stocks or crypto first (top box).")
            return
        if spec.strategy == "compare" or spec.strategy == "best":
            note = (f"This walk-forward tests all {len(REGISTRY) - 1} strategies on {len(spec.assets)} assets. "
                    "With full history that can take several minutes. Continue?")
            if spec.mode == "walkforward" and QMessageBox.question(self, "Run portfolio", note) != QMessageBox.Yes:
                return
        if self.win.start(run_portfolio, spec, what=f"Portfolio ({spec.strategy}, {spec.mode})",
                          on_done=self.show_result):
            self.btn_run.setDisabled(True)
            self.win.job.finished.connect(lambda: self.btn_run.setDisabled(False))

    def show_result(self, out):
        if out is None:
            return
        self.run_out = out
        self._fill(self.t_rank, pd.DataFrame({
            "Strategy": out.ranking["strategy"], "Final value": out.ranking["final_value"],
            "CAGR %": out.ranking["cagr_%"], "Sharpe": out.ranking["sharpe"],
            "Max DD %": out.ranking["max_drawdown_%"], "Calmar": out.ranking["calmar"],
            "Trades": out.ranking["trades"], "Total return %": out.ranking["total_return_%"]}),
            {"CAGR %": self._sign_color, "Sharpe": self._sign_color, "Total return %": self._sign_color})
        self.tabs.setTabEnabled(1, len(out.portfolios) > 1)
        if len(out.portfolios) > 1:
            self.tabs.setCurrentIndex(1)
        self.btn_report.setDisabled(not out.report)
        self.select(out.primary)
        if out.errors:
            self.info.setText(f"{len(out.errors)} item(s) skipped - see Log page. " + out.errors[0][:120])

    def rank_selected(self):
        rows = {i.row() for i in self.t_rank.selectedIndexes()}
        if rows and self.run_out:
            self.select(self.t_rank.item(min(rows), 0).text())

    def select(self, label_):
        out = self.run_out
        p = out.portfolios[label_]
        res = p["result"]
        s = res.stats
        self.cards["end"].setText(f"${s['final_equity']:,.0f}")
        self.cards["cagr"].setText(f"{s['cagr_%']:+.1f}%")
        self.cards["sharpe"].setText(f"{s['sharpe']:.2f}")
        self.cards["dd"].setText(f"{s['max_drawdown_%']:.1f}%")
        self.cards["bh"].setText(f"{s['buy_hold_return_%']:+.0f}%")
        for k in ("cagr", "sharpe"):
            self.cards[k].setStyleSheet(f"font-size:17px; color:{'#22c55e' if s['cagr_%'] > 0 else '#ef4444'}")
        sl = p["sleeves"]
        self._fill(self.t_sleeves, pd.DataFrame({
            "Asset": sl["asset"], "Weight %": sl["weight_%"], "Strategy used": sl["strategy"], "Now": sl["now"],
            "Tested from": sl["from"], "Return %": sl["return_%"], "CAGR %": sl["cagr_%"], "Sharpe": sl["sharpe"],
            "Max DD %": sl["max_dd_%"], "Trades": sl["trades"], "Win %": sl["win_rate_%"],
            "Buy & hold %": sl["buy_hold_%"]}),
            {"Now": self._sign_color, "Return %": self._sign_color, "Sharpe": self._sign_color})
        self.draw(label_)
        self.info.setText(f"Showing: {label_}   |   {s['start']} -> {s['end']}   |   {s['trades']} trades   |   "
                          f"started with ${out.portfolios[label_]['result'].config.initial_capital:,.0f}")

    def draw(self, selected):
        out = self.run_out
        self.plot.clear()
        self.dd.clear()
        self.legend.clear()

        others = [k for k in out.portfolios if k not in (selected, "buy_and_hold")]
        ranked = list(out.ranking["strategy"])
        others.sort(key=lambda k: ranked.index(k) if k in ranked else 999)
        for i, k in enumerate(others):
            e = out.portfolios[k]["result"].equity
            pen = pg.mkPen(LINE_COLORS[(i + 1) % len(LINE_COLORS)], width=1)
            pen.setColor(pg.mkColor(LINE_COLORS[(i + 1) % len(LINE_COLORS)] + ("aa" if i < 6 else "44")))
            item = self.plot.plot(_ts(e), e.to_numpy(), pen=pen, name=k if i < 6 else None)
            item.setZValue(1)
        res = out.portfolios[selected]["result"]
        bench = res.benchmark
        self.plot.plot(_ts(bench), bench.to_numpy(), pen=pg.mkPen("#94a3b8", width=1.5, style=Qt.DashLine),
                       name="Buy & hold (same assets & weights)")
        main = self.plot.plot(_ts(res.equity), res.equity.to_numpy(), pen=pg.mkPen("#3b82f6", width=3),
                              name=f"{selected}")
        main.setZValue(10)
        dd = drawdown_series(res.equity) * 100
        self.dd.plot(_ts(dd), dd.to_numpy(), pen=pg.mkPen("#ef4444", width=1.2), fillLevel=0,
                     brush=pg.mkBrush("#ef444455"))
        bdd = drawdown_series(bench) * 100
        self.dd.plot(_ts(bdd), bdd.to_numpy(), pen=pg.mkPen("#94a3b8", width=1, style=Qt.DashLine))
        self.plot.enableAutoRange()

    def open_report(self):
        if self.run_out and self.run_out.report:
            runner.open_path(self.run_out.report)


def _ts(series: pd.Series) -> np.ndarray:
    return np.array([t.timestamp() for t in series.index], dtype=float)
