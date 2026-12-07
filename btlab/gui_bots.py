"""Bots page: your MT5 Expert Advisors (tested in MT5's own Strategy Tester) + a no-code bot builder."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDateEdit, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame,
    QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QMessageBox, QScrollArea,
    QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from . import builder, mt5_tester, paths, runner
from .metrics import drawdown_series

TIMEFRAMES = list(mt5_tester.PERIODS)
TEST_SOURCES = ["binance", "yahoo", "mt5", "binance-um", "csv", "synthetic"]
GROUP_TITLES = {"long_entry": "Go LONG when", "long_exit": "Exit long when",
                "short_entry": "Go SHORT when", "short_exit": "Exit short when"}
BUILDER_HELP = (
    "Each rule: <b>left</b> &nbsp;<b>condition</b>&nbsp; <b>right</b>, e.g. <i>EMA(20) crosses above EMA(100)</i>, "
    "<i>RSI(14) &lt; 30</i>, <i>close &gt; HIGHEST(20)</i> (breakout of the last 20 bars), "
    "<i>close &gt; SMA(200)*1.02</i>.<br>"
    "Let btlab tune a number: write choices with <b>|</b> &nbsp;e.g. <i>EMA(10|20|50)</i> - walk-forward picks the best "
    "one on past data only. Name it to reuse it: <i>EMA(fast=10|20)</i> ... <i>EMA(fast)</i>.<br>"
    "Signals are taken at the bar's close and traded at the next bar's open. Saved bots appear in every strategy list "
    "(Backtest Lab, Portfolio, full test) as <b>bot_&lt;name&gt;</b>.")


def _ts(s: pd.Series) -> np.ndarray:
    return s.index.tz_convert("UTC").tz_localize(None).values.astype("datetime64[s]").astype(np.int64).astype(float)


# ====================================================================== rule editor widgets
class RuleRow(QWidget):
    def __init__(self, text: str = "", on_remove=None):
        super().__init__()
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        self.left, self.right = QComboBox(), QComboBox()
        for c in (self.left, self.right):
            c.setEditable(True)
            c.addItems(builder.EXAMPLES)
            c.setMinimumWidth(190)
            c.setInsertPolicy(QComboBox.NoInsert)
        self.op = QComboBox()
        self.op.addItems(builder.OPS)
        self.op.setMinimumWidth(130)
        rm = QLabel("<a href='x' style='color:#ef4444;text-decoration:none'>remove</a>")
        rm.linkActivated.connect(lambda _: on_remove(self) if on_remove else None)
        h.addWidget(self.left, 2)
        h.addWidget(self.op, 1)
        h.addWidget(self.right, 2)
        h.addWidget(rm)
        self.set_text(text)

    def set_text(self, text: str):
        if not text:
            self.left.setCurrentText("close")
            self.op.setCurrentText(">")
            self.right.setCurrentText("SMA(200)")
            return
        try:
            r = builder.parse_rule(text, [0])
            self.left.setCurrentText(r.left.text)
            self.op.setCurrentText(r.op)
            self.right.setCurrentText(r.right.text)
        except builder.RuleError:
            self.left.setCurrentText(text)

    def text(self) -> str:
        return f"{self.left.currentText().strip()} {self.op.currentText()} {self.right.currentText().strip()}"


class RuleGroup(QFrame):
    def __init__(self, key: str):
        super().__init__()
        self.key = key
        self.setObjectName("card")
        v = QVBoxLayout(self)
        v.setContentsMargins(12, 8, 12, 10)
        top = QHBoxLayout()
        t = QLabel(GROUP_TITLES[key])
        t.setStyleSheet("font-weight:600; background:transparent")
        self.match = QComboBox()
        self.match.addItem("ALL of these are true", "all")
        self.match.addItem("ANY of these is true", "any")
        top.addWidget(t)
        top.addWidget(self.match)
        top.addStretch(1)
        add = QLabel("<a href='x' style='color:#60a5fa;text-decoration:none'>+ add rule</a>")
        add.linkActivated.connect(lambda _: self.add(""))
        top.addWidget(add)
        v.addLayout(top)
        self.rows_box = QVBoxLayout()
        v.addLayout(self.rows_box)
        self.rows: list[RuleRow] = []

    def add(self, text: str):
        r = RuleRow(text, self.remove)
        self.rows.append(r)
        self.rows_box.addWidget(r)

    def remove(self, row):
        self.rows.remove(row)
        row.setParent(None)
        row.deleteLater()

    def set(self, spec):
        for r in list(self.rows):
            self.remove(r)
        spec = spec or {}
        if isinstance(spec, list):
            spec = {"rules": spec}
        self.match.setCurrentIndex(max(self.match.findData(spec.get("match", "all" if self.key.endswith("entry")
                                                                         else "any")), 0))
        for t in spec.get("rules") or []:
            self.add(t)

    def get(self) -> dict:
        return {"match": self.match.currentData(), "rules": [r.text() for r in self.rows]}


# ====================================================================== the page
class BotsPage(QWidget):
    def __init__(self, win):
        super().__init__()
        from .gui import button, card, fill, label, sign_color, table
        self._button, self._card, self._fill, self._sign, self._table = button, card, fill, sign_color, table
        self.win = win
        self.setObjectName("page")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 22, 28, 16)
        lay.setSpacing(10)
        lay.addWidget(label("Bots", "title"))
        lay.addWidget(label("Your MetaTrader 5 EAs, tested in MT5's own Strategy Tester with maximum history, and a "
                            "builder for new bots that run in btlab and export to MT5.", "subtitle"))
        self.tabs = tabs = QTabWidget()
        tabs.addTab(self.build_ea_tab(), "MT5 Expert Advisors")
        tabs.addTab(self.build_builder_tab(), "Bot builder")
        lay.addWidget(tabs, 1)
        self.load_eas()
        self.load_bots()

    # ================================================================= EA tab
    def build_ea_tab(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 10, 0, 0)
        split = QSplitter(Qt.Vertical)

        top = QSplitter(Qt.Horizontal)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        self.t_eas = QTableWidget(0, 6)
        self.t_eas.setHorizontalHeaderLabels(["EA", "Symbol", "TF", "Return %", "Max DD %", "Last test"])
        self.t_eas.verticalHeader().setVisible(False)
        self.t_eas.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.t_eas.setSelectionMode(QAbstractItemView.SingleSelection)
        self.t_eas.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.t_eas.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.t_eas.itemSelectionChanged.connect(self.ea_selected)
        lv.addWidget(self.t_eas, 1)
        b = QHBoxLayout()
        b.addWidget(self._button("Add EA (.ex5 / .mq5)...", "primary", self.add_ea))
        b.addWidget(self._button("Import MT5 report...", None, self.import_report))
        b.addWidget(self._button("Remove", None, self.remove_ea))
        lv.addLayout(b)
        top.addWidget(left)

        form_w = QWidget()
        form = QFormLayout(form_w)
        form.setLabelAlignment(Qt.AlignRight)
        self.e_name = QLineEdit()
        self.e_file = QLineEdit()
        self.e_file.setReadOnly(True)
        self.e_symbol = QLineEdit()
        self.e_symbol.setPlaceholderText("exactly as in MT5 Market Watch, e.g. XAUUSD or EURUSD.r")
        self.e_tf = QComboBox()
        self.e_tf.addItems(TIMEFRAMES)
        self.e_max = QCheckBox("Maximum history (from the first bar your broker has)")
        self.e_max.setChecked(True)
        self.e_from = QDateEdit()
        self.e_from.setCalendarPopup(True)
        self.e_from.setDisplayFormat("yyyy-MM-dd")
        self.e_from.setEnabled(False)
        self.e_max.toggled.connect(lambda on: self.e_from.setEnabled(not on))
        hist = QHBoxLayout()
        hist.addWidget(self.e_max)
        hist.addWidget(self.e_from)
        self.e_model = QComboBox()
        for k, t in mt5_tester.MODEL_NAMES.items():
            self.e_model.addItem(t, k)
        self.e_deposit = QDoubleSpinBox()
        self.e_deposit.setRange(10, 1e9)
        self.e_deposit.setDecimals(0)
        self.e_deposit.setValue(10_000)
        self.e_currency = QLineEdit("USD")
        self.e_currency.setMaximumWidth(70)
        self.e_lev = QSpinBox()
        self.e_lev.setRange(1, 3000)
        self.e_lev.setValue(100)
        self.e_lev.setPrefix("1:")
        money = QHBoxLayout()
        money.addWidget(self.e_deposit)
        money.addWidget(self.e_currency)
        money.addWidget(QLabel("Leverage"))
        money.addWidget(self.e_lev)
        self.e_set = QLineEdit()
        self.e_set.setPlaceholderText("EA's default inputs (optional: a .set file saved from MT5's Inputs tab)")
        sets = QHBoxLayout()
        sets.addWidget(self.e_set, 1)
        sets.addWidget(self._button("Browse...", None, self.browse_set))
        self.e_auto = QCheckBox("Re-test in auto mode (keeps its log growing)")
        self.e_close = QCheckBox("Close MT5 for me if it's open")
        self.e_close.setChecked(True)
        form.addRow("Name", self.e_name)
        form.addRow("EA file", self.e_file)
        form.addRow("Symbol", self.e_symbol)
        form.addRow("Timeframe", self.e_tf)
        form.addRow("History", hist)
        form.addRow("Tick model", self.e_model)
        form.addRow("Deposit", money)
        form.addRow("Inputs", sets)
        form.addRow("", self.e_auto)
        form.addRow("", self.e_close)
        btns = QHBoxLayout()
        self.btn_ea_run = self._button("Run in MT5 Strategy Tester", "primary", self.run_ea)
        btns.addWidget(self.btn_ea_run)
        btns.addWidget(self._button("Save settings", None, self.save_ea))
        btns.addWidget(self._button("Add to portfolio", None, self.ea_to_portfolio))
        form.addRow("", btns)
        top.addWidget(form_w)
        top.setSizes([430, 620])
        split.addWidget(top)

        bottom = QWidget()
        bv = QVBoxLayout(bottom)
        bv.setContentsMargins(0, 6, 0, 0)
        cards = QGridLayout()
        cards.setSpacing(8)
        self.ea_cards = {}
        for i, (k, t) in enumerate((("net", "Net profit"), ("ret", "Return / CAGR"), ("sharpe", "Sharpe"),
                                    ("dd", "Max DD (balance)"), ("eqdd", "MT5 equity DD"),
                                    ("trades", "Trades / win rate"))):
            f, val = self._card(t)
            val.setStyleSheet("font-size:16px")
            self.ea_cards[k] = val
            cards.addWidget(f, 0, i)
        bv.addLayout(cards)
        inner = QTabWidget()
        self.ea_plot = pg.PlotWidget(axisItems={"bottom": pg.DateAxisItem()})
        self.ea_plot.showGrid(x=True, y=True, alpha=0.15)
        self.ea_plot.setLabel("left", "Balance")
        self.ea_dd = pg.PlotWidget(axisItems={"bottom": pg.DateAxisItem()})
        self.ea_dd.setMaximumHeight(130)
        self.ea_dd.setXLink(self.ea_plot)
        self.ea_dd.setLabel("left", "DD %")
        chart = QWidget()
        cvl = QVBoxLayout(chart)
        cvl.setContentsMargins(0, 0, 0, 0)
        cvl.addWidget(self.ea_plot, 3)
        cvl.addWidget(self.ea_dd, 1)
        inner.addTab(chart, "Balance curve")
        self.t_mt5 = self._table(["MT5 report", "Value"])
        inner.addTab(self.t_mt5, "MT5 summary")
        self.t_trades = self._table(["Entry", "Exit", "Side", "Lots", "Entry price", "Exit price", "P/L"])
        inner.addTab(self.t_trades, "Trades")
        self.t_hist = self._table(["Tested at", "From", "To", "Return %", "CAGR %", "Sharpe", "Max DD %", "Trades",
                                   "Profit factor"])
        inner.addTab(self.t_hist, "Test log")
        bv.addWidget(inner, 1)
        split.addWidget(bottom)
        split.setSizes([330, 470])
        v.addWidget(split, 1)
        return w

    # ---------------------------------------------------------------- EA list
    def eas(self) -> list[dict]:
        return list(runner.load_config().get("eas") or [])

    def load_eas(self, select: str | None = None):
        eas = self.eas()
        self.t_eas.blockSignals(True)
        self.t_eas.setRowCount(0)
        for e in eas:
            r = self.t_eas.rowCount()
            self.t_eas.insertRow(r)
            doc = mt5_tester.load_result(e["name"])
            s = (doc or {}).get("summary", {})
            vals = [e["name"], e.get("symbol", ""), e.get("timeframe", ""),
                    s.get("return_%", ""), s.get("max_drawdown_%", ""), (doc or {}).get("run_time", "never")[:16]]
            for c, v in enumerate(vals):
                it = QTableWidgetItem(f"{v:,.2f}" if isinstance(v, float) else str(v).replace("T", " "))
                if c in (3, 4) and isinstance(v, float):
                    it.setForeground(pg.mkColor("#22c55e" if v > 0 else "#ef4444"))
                self.t_eas.setItem(r, c, it)
        self.t_eas.blockSignals(False)
        names = [e["name"] for e in eas]
        if names:
            self.t_eas.selectRow(names.index(select) if select in names else 0)
        self.ea_selected()

    def current_ea(self) -> dict | None:
        rows = {i.row() for i in self.t_eas.selectedIndexes()}
        eas = self.eas()
        if not rows or min(rows) >= len(eas):
            return None
        return eas[min(rows)]

    def ea_selected(self):
        e = self.current_ea()
        for wdg in (self.e_name, self.e_file, self.e_symbol, self.e_set):
            wdg.setText("")
        if not e:
            self.show_ea_result(None)
            return
        self.e_name.setText(e["name"])
        self.e_file.setText(str(e.get("file", "")))
        self.e_symbol.setText(str(e.get("symbol", "")))
        self.e_tf.setCurrentText(e.get("timeframe", "1h"))
        self.e_max.setChecked(not e.get("from_date"))
        if e.get("from_date"):
            self.e_from.setDate(pd.Timestamp(e["from_date"]).date())
        self.e_model.setCurrentIndex(max(self.e_model.findData(e.get("model", "ohlc_1m")), 0))
        self.e_deposit.setValue(float(e.get("deposit", 10_000)))
        self.e_currency.setText(e.get("currency", "USD"))
        self.e_lev.setValue(int(e.get("leverage", 100)))
        self.e_set.setText(str(e.get("set_file", "") or ""))
        self.e_auto.setChecked(bool(e.get("auto")))
        self.e_close.setChecked(bool(e.get("close_mt5", True)))
        self.show_ea_result(mt5_tester.load_result(e["name"]))

    def form_entry(self) -> dict:
        e = {"name": self.e_name.text().strip() or Path(self.e_file.text()).stem, "file": self.e_file.text().strip(),
             "symbol": self.e_symbol.text().strip(), "timeframe": self.e_tf.currentText(),
             "model": self.e_model.currentData(), "deposit": self.e_deposit.value(),
             "currency": self.e_currency.text().strip() or "USD", "leverage": self.e_lev.value(),
             "auto": self.e_auto.isChecked(), "close_mt5": self.e_close.isChecked()}
        if not self.e_max.isChecked():
            e["from_date"] = self.e_from.date().toString("yyyy-MM-dd")
        if self.e_set.text().strip():
            e["set_file"] = self.e_set.text().strip()
        return e

    def _write_eas(self, eas):
        conf = runner.load_config()
        conf["eas"] = eas
        runner.save_config(conf)

    def save_ea(self, quiet=False) -> dict | None:
        cur = self.current_ea()
        if not cur:
            return None
        e = {k: v for k, v in cur.items() if k not in mt5_tester.EA_KEYS}  # keep extra keys (inputs...)
        e.update(self.form_entry())
        if "inputs" in cur:
            e["inputs"] = cur["inputs"]
        eas = [x if x["name"] != cur["name"] else e for x in self.eas()]
        self._write_eas(eas)
        if not quiet:
            self.win.statusBar().showMessage(f"Saved EA settings for {e['name']}", 5000)
        self.load_eas(select=e["name"])
        return e

    def add_ea(self):
        f, _ = QFileDialog.getOpenFileName(self, "Choose your Expert Advisor", str(Path.home()),
                                           "MT5 Expert Advisor (*.ex5 *.mq5)")
        if not f:
            return
        dest = mt5_tester.add_ea_file(f)
        name = Path(f).stem
        existing = {e["name"] for e in self.eas()}
        base, k = name, 2
        while name in existing:
            name, k = f"{base}_{k}", k + 1
        e = {"name": name, "file": str(dest), "symbol": "", "timeframe": "1h", "model": "ohlc_1m",
             "deposit": 10_000, "currency": "USD", "leverage": 100, "auto": False, "close_mt5": True}
        self._write_eas(self.eas() + [e])
        self.load_eas(select=name)
        self.e_symbol.setFocus()
        QMessageBox.information(self, "EA added", f"{name} was added (a copy is kept in {dest.parent}).\n\n"
                                "Set the symbol and timeframe you run it on, then click 'Run in MT5 Strategy "
                                "Tester'. If you use non-default inputs, save them in MT5 (Strategy Tester > Inputs "
                                "> right-click > Save) and choose that .set file here.")

    def remove_ea(self):
        e = self.current_ea()
        if not e or QMessageBox.question(self, "Remove EA", f"Remove {e['name']} from btlab? "
                                         "(Its past results stay in the log.)") != QMessageBox.Yes:
            return
        self._write_eas([x for x in self.eas() if x["name"] != e["name"]])
        self.load_eas()

    def browse_set(self):
        f, _ = QFileDialog.getOpenFileName(self, "EA inputs saved from MT5", str(Path.home()), "MT5 inputs (*.set)")
        if f:
            self.e_set.setText(f)

    def run_ea(self):
        e = self.save_ea(quiet=True)
        if not e:
            QMessageBox.information(self, "No EA", "Add your EA first (Add EA).")
            return
        if not e["symbol"]:
            QMessageBox.information(self, "Symbol needed", "Type the symbol exactly as MT5 shows it in Market Watch.")
            return
        self.win.show_page("Log")
        self.win.start(mt5_tester.run_tester, mt5_tester.job_from_entry(e), runner.load_config(),
                       close_running=e.get("close_mt5", True), what=f"MT5 Strategy Tester: {e['name']}",
                       on_done=lambda _: (self.win.show_page("Bots"), self.load_eas(select=e["name"])))

    def import_report(self):
        f, _ = QFileDialog.getOpenFileName(self, "MT5 Strategy Tester report", str(Path.home()),
                                           "MT5 report (*.htm *.html *.xml)")
        if not f:
            return
        cur = self.current_ea()
        try:
            doc = mt5_tester.import_report(f)
        except Exception as ex:
            QMessageBox.warning(self, "Couldn't read report", str(ex))
            return
        names = {e["name"] for e in self.eas()}
        if doc["name"] not in names:
            meta = doc.get("meta", {})
            period = str(meta.get("period", "")).split(" ")[0]
            tf = {v: k for k, v in mt5_tester.PERIODS.items()}.get(period, "1h")
            self._write_eas(self.eas() + [{"name": doc["name"], "file": "", "symbol": meta.get("symbol", ""),
                                           "timeframe": tf, "model": "ohlc_1m", "deposit": doc["summary"]["deposit"],
                                           "currency": "USD", "leverage": 100, "auto": False, "close_mt5": True}])
        self.load_eas(select=doc["name"] or (cur or {}).get("name"))
        s = doc["summary"]
        QMessageBox.information(self, "Report imported", f"{doc['name']}: {s['return_%']}% over {s['years']} years, "
                                f"{s['trades']} trades. It's now in the log and can be added to a portfolio.")

    def ea_to_portfolio(self):
        e = self.current_ea()
        if not e:
            return
        if mt5_tester.load_result(e["name"]) is None:
            QMessageBox.information(self, "Test it first", "Run the EA in the Strategy Tester (or import a report) "
                                    "first - the portfolio uses its tested balance curve.")
            return
        page = self.win.pages["Portfolio"]
        page.add_asset({"symbol": e["name"], "source": "ea", "timeframe": e.get("timeframe", "1h"), "weight": 0})
        self.win.show_page("Portfolio")
        self.win.statusBar().showMessage(f"{e['name']} added to the portfolio - set its weight, then Save portfolio",
                                         8000)

    def show_ea_result(self, doc):
        self.ea_plot.clear()
        self.ea_dd.clear()
        for k in self.ea_cards.values():
            k.setText("-")
        empty = pd.DataFrame()
        if not doc:
            self._fill(self.t_mt5, empty)
            self._fill(self.t_trades, empty)
            self._fill(self.t_hist, empty)
            return
        s = doc["summary"]
        c = self.ea_cards
        c["net"].setText(f"{s['net_profit']:+,.0f}")
        c["ret"].setText(f"{s['return_%']:+.1f}% / {s['cagr_%']:+.1f}%")
        c["sharpe"].setText(f"{s['sharpe']:.2f}")
        c["dd"].setText(f"{s['max_drawdown_%']:.1f}%")
        c["eqdd"].setText(str(s.get("mt5_equity_drawdown_relative", "-")).split(" ")[0])
        c["trades"].setText(f"{s['trades']} / {s['win_rate_%']:.0f}%")
        eq = doc["equity"]
        self.ea_plot.plot(_ts(eq), eq.to_numpy(), pen=pg.mkPen("#3b82f6", width=2))
        dd = drawdown_series(eq) * 100
        self.ea_dd.plot(_ts(dd), dd.to_numpy(), pen=pg.mkPen("#ef4444", width=1), fillLevel=0,
                        brush=pg.mkBrush("#ef444455"))
        self._fill(self.t_mt5, pd.DataFrame({"MT5 report": list(doc.get("mt5", {})),
                                             "Value": list(doc.get("mt5", {}).values())}))
        tr = doc["trades"]
        if len(tr):
            tr = tr.iloc[::-1].head(2000)
            self._fill(self.t_trades, pd.DataFrame({
                "Entry": tr["entry_time"].astype(str).str[:16], "Exit": tr["exit_time"].astype(str).str[:16],
                "Side": tr["side"], "Lots": tr["units"], "Entry price": tr["entry_price"],
                "Exit price": tr["exit_price"], "P/L": tr["pnl"]}), {"P/L": self._sign})
        else:
            self._fill(self.t_trades, empty)
        h = mt5_tester.history()
        if len(h):
            h = h[h["bot"] == doc["name"]].iloc[::-1]
            self._fill(self.t_hist, pd.DataFrame({
                "Tested at": h["run_time"].astype(str).str[:16].str.replace("T", " "), "From": h["from"],
                "To": h["to"], "Return %": h["return_%"], "CAGR %": h["cagr_%"], "Sharpe": h["sharpe"],
                "Max DD %": h["max_drawdown_%"], "Trades": h["trades"], "Profit factor": h["profit_factor"]}),
                {"Return %": self._sign, "CAGR %": self._sign})

    # ================================================================= builder tab
    def build_builder_tab(self):
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 10, 0, 0)
        left = QVBoxLayout()
        left.addWidget(QLabel("Saved bots"))
        self.l_bots = QListWidget()
        self.l_bots.setMaximumWidth(230)
        self.l_bots.currentTextChanged.connect(self.bot_selected)
        left.addWidget(self.l_bots, 1)
        left.addWidget(self._button("New bot", "primary", self.new_bot))
        left.addWidget(self._button("Example: trend + pullback", None, self.example_bot))
        left.addWidget(self._button("Delete bot", None, self.delete_bot))
        h.addLayout(left)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        body = QWidget()
        v = QVBoxLayout(body)
        v.setContentsMargins(10, 0, 10, 0)
        top = QFormLayout()
        self.b_name = QLineEdit()
        self.b_name.setPlaceholderText("e.g. gold_breakout")
        self.b_desc = QLineEdit()
        self.b_desc.setPlaceholderText("what the idea is (optional)")
        top.addRow("Name", self.b_name)
        top.addRow("Description", self.b_desc)
        v.addLayout(top)
        helptext = QLabel(BUILDER_HELP)
        helptext.setWordWrap(True)
        helptext.setObjectName("subtitle")
        v.addWidget(helptext)
        self.groups = {k: RuleGroup(k) for k in builder.GROUPS}
        grid = QGridLayout()
        grid.setSpacing(10)
        for i, k in enumerate(builder.GROUPS):
            grid.addWidget(self.groups[k], i, 0)
        v.addLayout(grid)

        stops = QHBoxLayout()
        self.b_stops = {}
        for key, txt in (("sl_atr", "Stop-loss"), ("tp_atr", "Take-profit"), ("trail_atr", "Trailing stop")):
            sb = QDoubleSpinBox()
            sb.setRange(0, 50)
            sb.setSingleStep(0.5)
            sb.setSpecialValueText("off")
            self.b_stops[key] = sb
            stops.addWidget(QLabel(txt))
            stops.addWidget(sb)
        stops.addWidget(QLabel("x ATR(14)   (the bot's own stops - they override the Backtest Lab's)"))
        stops.addStretch(1)
        v.addLayout(stops)

        test = QHBoxLayout()
        test.addWidget(QLabel("Test on"))
        self.b_source = QComboBox()
        self.b_source.addItems(TEST_SOURCES)
        self.b_symbol = QLineEdit("BTCUSDT")
        self.b_symbol.setMaximumWidth(160)
        self.b_tf = QComboBox()
        self.b_tf.addItems(TIMEFRAMES)
        self.b_tf.setCurrentText("4h")
        for wdg in (self.b_source, self.b_symbol, self.b_tf):
            test.addWidget(wdg)
        test.addStretch(1)
        v.addLayout(test)

        btns = QHBoxLayout()
        btns.addWidget(self._button("Save bot", None, self.save_bot))
        btns.addWidget(self._button("Walk-forward test (honest)", "primary", lambda: self.test_bot("walkforward")))
        btns.addWidget(self._button("Backtest", None, lambda: self.test_bot("backtest")))
        btns.addWidget(self._button("Export to MT5 (.mq5)", None, self.export_bot))
        btns.addWidget(self._button("Test export in MT5 tester", None, self.bot_to_tester))
        btns.addStretch(1)
        v.addLayout(btns)
        v.addStretch(1)
        scroll.setWidget(body)
        h.addWidget(scroll, 1)
        return w

    def load_bots(self, select: str | None = None):
        self.l_bots.blockSignals(True)
        self.l_bots.clear()
        names = [d.get("name") for d in builder.list_saved() if d.get("name")]
        self.l_bots.addItems(names)
        self.l_bots.blockSignals(False)
        if names:
            self.l_bots.setCurrentRow(names.index(select) if select in names else 0)
        else:
            self.example_bot()

    def bot_selected(self, name):
        for d in builder.list_saved():
            if d.get("name") == name:
                self.fill_bot(d)
                return

    def fill_bot(self, d: dict):
        self.b_name.setText(d.get("name", ""))
        self.b_desc.setText(d.get("description", ""))
        for k, g in self.groups.items():
            g.set(d.get(k))
        for k, sb in self.b_stops.items():
            sb.setValue(float((d.get("stops") or {}).get(k, 0) or 0))
        if d.get("test_source"):
            self.b_source.setCurrentText(d["test_source"])
            self.b_symbol.setText(d.get("test_symbol", ""))
            self.b_tf.setCurrentText(d.get("test_timeframe", "4h"))

    def new_bot(self):
        self.l_bots.clearSelection()
        self.fill_bot({"name": "", "long_entry": {"rules": ["close > SMA(200)"]}, "long_exit": {"rules": []}})
        self.b_name.setFocus()

    def example_bot(self):
        self.fill_bot({"name": "trend_pullback", "description": "Trend filter + RSI pullback entries",
                       "long_entry": {"match": "all", "rules": ["close > SMA(trend=100|200)",
                                                                "RSI(2) crosses above 10|20"]},
                       "long_exit": {"match": "any", "rules": ["RSI(2) > 70|90", "close < SMA(trend)"]},
                       "short_entry": {"match": "all", "rules": []}, "short_exit": {"match": "any", "rules": []},
                       "stops": {"sl_atr": 3.0}})

    def bot_dict(self) -> dict:
        return {"name": self.b_name.text().strip(), "description": self.b_desc.text().strip(),
                **{k: g.get() for k, g in self.groups.items()},
                "stops": {k: sb.value() for k, sb in self.b_stops.items() if sb.value()},
                "test_source": self.b_source.currentText(), "test_symbol": self.b_symbol.text().strip(),
                "test_timeframe": self.b_tf.currentText()}

    def save_bot(self, quiet=False):
        try:
            bot = builder.save(self.bot_dict())
        except builder.RuleError as e:
            QMessageBox.warning(self, "Bot not saved", str(e))
            return None
        self.load_bots(select=bot.name)
        self.win.refresh_strategy_lists()
        if not quiet:
            tun = f" Tunable: {bot.grid}." if bot.grid else ""
            self.win.statusBar().showMessage(f"Saved {bot.key} - it's now in every strategy list.{tun}", 8000)
        return bot

    def delete_bot(self):
        name = self.b_name.text().strip()
        if not name or QMessageBox.question(self, "Delete bot", f"Delete bot {name}?") != QMessageBox.Yes:
            return
        builder.delete(name)
        self.load_bots()
        self.win.refresh_strategy_lists()

    def test_bot(self, mode):
        bot = self.save_bot(quiet=True)
        if not bot:
            return
        from .cli import main
        import time
        src, sym, tf = self.b_source.currentText(), self.b_symbol.text().strip(), self.b_tf.currentText()
        args = [mode, "--source", src, "--symbol", sym, "-t", tf, "-s", bot.key]
        if mode == "backtest":
            args.append("--mc")
        t0 = time.time()

        def open_report(_):
            reports = sorted(paths.REPORTS.glob("*.html"), key=lambda p: p.stat().st_mtime)
            if reports and reports[-1].stat().st_mtime >= t0 - 1:
                runner.open_path(reports[-1])

        self.win.show_page("Log")
        self.win.start(main, args, what=f"{mode} {sym} {bot.key}", on_done=open_report)

    def export_bot(self, quiet=False):
        bot = self.save_bot(quiet=True)
        if not bot:
            return None
        path = builder.export_mql5(builder.from_dict(self.bot_dict()))
        msg = f"Saved {path}"
        try:
            t = mt5_tester.terminal(runner.load_config())
            expert = mt5_tester.install_ea(t, path)
            msg += f"\n\nInstalled and compiled in MetaTrader 5 as Experts\\{expert}. It's ready to run in MT5."
        except Exception as e:
            msg += (f"\n\nCouldn't install it into MT5 automatically ({e}).\nCopy it to MT5's MQL5\\Experts "
                    "folder and compile it in MetaEditor (F7).")
        if not quiet:
            QMessageBox.information(self, "Exported to MQL5", msg)
        return path

    def bot_to_tester(self):
        path = self.export_bot(quiet=True)
        if not path:
            return
        name = f"{path.stem}_mt5"
        eas = [e for e in self.eas() if e["name"] != name]
        sym = self.b_symbol.text().strip() if self.b_source.currentText() == "mt5" else ""
        eas.append({"name": name, "file": str(path), "symbol": sym, "timeframe": self.b_tf.currentText(),
                    "model": "ohlc_1m", "deposit": 10_000, "currency": "USD", "leverage": 100, "auto": False,
                    "close_mt5": True})
        self._write_eas(eas)
        self.load_eas(select=name)
        self.tabs.setCurrentIndex(0)
        if not sym:
            QMessageBox.information(self, "Choose the MT5 symbol", f"{name} is on the MT5 Expert Advisors tab. Type "
                                    "the MT5 symbol to test it on, then click 'Run in MT5 Strategy Tester'.")
        else:
            self.run_ea()
