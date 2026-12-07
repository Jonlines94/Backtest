"""btlab desktop application (Qt / PySide6).

Pages: Dashboard | Portfolio | Bots | Markets | Backtest Lab | Forward Record | Log
Long jobs run in a background thread; their printed output streams into the Log page.
"""
from __future__ import annotations

import io
import os
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path

import pandas as pd
import yaml
from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPalette, QTextCursor
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem,
    QMainWindow, QMessageBox, QPlainTextEdit, QPushButton, QSpinBox, QStackedWidget, QTableWidget,
    QTableWidgetItem, QTimeEdit, QVBoxLayout, QWidget,
)

from . import journal, paths, runner, updater
from .strategies import REGISTRY
from .version import __version__

SOURCES = ["binance", "binance-um", "binance-cm", "yahoo", "mt5", "csv"]
TIMEFRAMES = ["1m", "5m", "15m", "30m", "1h", "2h", "4h", "6h", "12h", "1d", "1w"]
GREEN, RED, MUTED, ACCENT = "#22c55e", "#ef4444", "#94a3b8", "#3b82f6"

STYLE = """
QWidget { background:#0f172a; color:#e2e8f0; font-size:13px; }
QMainWindow, #page { background:#0f172a; }
#sidebar { background:#020617; border:none; outline:none; padding-top:8px; }
#sidebar::item { padding:12px 18px; border-radius:6px; margin:2px 8px; color:#cbd5e1; }
#sidebar::item:selected { background:#1e293b; color:#ffffff; }
#title { font-size:22px; font-weight:600; }
#subtitle { color:#94a3b8; }
#card { background:#1e293b; border-radius:10px; }
#cardValue { font-size:22px; font-weight:600; background:transparent; }
#cardLabel { color:#94a3b8; background:transparent; }
#banner { background:#1d4ed8; border-radius:8px; }
#banner QLabel { background:transparent; color:white; font-weight:600; }
QPushButton { background:#1e293b; border:1px solid #334155; border-radius:6px; padding:8px 14px; }
QPushButton:hover { background:#273449; }
QPushButton:disabled { color:#475569; border-color:#1e293b; }
QPushButton#primary { background:#2563eb; border:none; color:white; font-weight:600; }
QPushButton#primary:hover { background:#1d4ed8; }
QPushButton#danger { background:#7f1d1d; border:none; color:white; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTimeEdit, QPlainTextEdit {
  background:#020617; border:1px solid #334155; border-radius:6px; padding:5px; }
QTableWidget { background:#020617; gridline-color:#1e293b; border:1px solid #1e293b; border-radius:6px;
  alternate-background-color:#0b1224; selection-background-color:#1e40af; }
QHeaderView::section { background:#1e293b; color:#cbd5e1; padding:6px; border:none; font-weight:600; }
QTabWidget::pane { border:none; }
QTabBar::tab { background:#1e293b; color:#94a3b8; padding:7px 16px; border-top-left-radius:6px;
  border-top-right-radius:6px; margin-right:2px; }
QTabBar::tab:selected { background:#2563eb; color:white; }
QSplitter::handle { background:#0f172a; }
QPlainTextEdit { font-family:Consolas,'Cascadia Mono',monospace; font-size:12px; }
QStatusBar { background:#020617; color:#94a3b8; }
QCheckBox { background:transparent; spacing:6px; }
QCheckBox::indicator { width:16px; height:16px; border:1px solid #64748b; border-radius:4px; background:#020617; }
QCheckBox::indicator:checked { background:#2563eb; border-color:#3b82f6; }
"""


# ------------------------------------------------------------------ background jobs
class Stream(QObject):
    text = Signal(str)


class TeeWriter(io.TextIOBase):
    """Sends everything printed (from any thread) to the Log page and the log file."""

    def __init__(self, stream: Stream, fallback):
        self.stream, self.fallback = stream, fallback

    def write(self, s):
        if s:
            self.stream.text.emit(s)
            if self.fallback:
                try:
                    self.fallback.write(s)
                except Exception:
                    pass
        return len(s)

    def flush(self):
        pass


class Job(QThread):
    done = Signal(object, object)  # result, error-text

    def __init__(self, fn, *args, **kw):
        super().__init__()
        self.fn, self.args, self.kw = fn, args, kw

    def run(self):
        try:
            self.done.emit(self.fn(*self.args, **self.kw), None)
        except SystemExit as e:
            self.done.emit(None, None if not e.code else str(e.code))
        except Exception as e:
            traceback.print_exc()
            self.done.emit(None, str(e))


# ------------------------------------------------------------------ helpers
def label(text, name=None):
    w = QLabel(text)
    if name:
        w.setObjectName(name)
    return w


def button(text, kind=None, slot=None):
    b = QPushButton(text)
    if kind:
        b.setObjectName(kind)
    if slot:
        b.clicked.connect(slot)
    b.setCursor(Qt.PointingHandCursor)
    return b


def card(title):
    f = QFrame()
    f.setObjectName("card")
    lay = QVBoxLayout(f)
    lay.setContentsMargins(16, 12, 16, 12)
    v = label("-", "cardValue")
    lay.addWidget(v)
    lay.addWidget(label(title, "cardLabel"))
    return f, v


def table(headers):
    t = QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.setAlternatingRowColors(True)
    t.verticalHeader().setVisible(False)
    t.setEditTriggers(QAbstractItemView.NoEditTriggers)
    t.setSelectionBehavior(QAbstractItemView.SelectRows)
    hh = t.horizontalHeader()
    hh.setSectionResizeMode(QHeaderView.Stretch)
    hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
    hh.setSectionResizeMode(2, QHeaderView.ResizeToContents)
    return t


def fill(t: QTableWidget, df: pd.DataFrame, colors: dict | None = None):
    t.setRowCount(0)
    for _, row in df.iterrows():
        r = t.rowCount()
        t.insertRow(r)
        for c, col in enumerate(df.columns):
            v = row[col]
            txt = "" if pd.isna(v) else (f"{v:,.2f}" if isinstance(v, float) else str(v))
            it = QTableWidgetItem(txt)
            if isinstance(v, (int, float)):
                it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            if colors and col in colors:
                color = colors[col](v)
                if color:
                    it.setForeground(QColor(color))
            t.setItem(r, c, it)


def signal_word(v):
    try:
        return {1: "LONG", -1: "SHORT", 0: "FLAT"}[int(float(v))]
    except Exception:
        return ""


def sign_color(v):
    try:
        return GREEN if float(v) > 0 else RED if float(v) < 0 else None
    except Exception:
        return {"LONG": GREEN, "SHORT": RED}.get(v)


def page(title, subtitle):
    w = QWidget()
    w.setObjectName("page")
    lay = QVBoxLayout(w)
    lay.setContentsMargins(28, 22, 28, 22)
    lay.setSpacing(14)
    lay.addWidget(label(title, "title"))
    lay.addWidget(label(subtitle, "subtitle"))
    return w, lay


# ------------------------------------------------------------------ main window
class MainWindow(QMainWindow):
    # results of background update checks are delivered to the GUI thread through this signal
    update_status = Signal(object, bool)  # status dict, interactive?

    def __init__(self):
        super().__init__()
        paths.ensure()
        self.conf = runner.load_config()
        self.job: Job | None = None
        self.pending_update = None
        self.auto_timer = QTimer(self)
        self.auto_timer.timeout.connect(self.auto_tick)

        self.setWindowTitle(f"btlab {__version__} - Backtesting Lab")
        self.resize(1320, 820)
        icon = Path(getattr(sys, "_MEIPASS", Path(__file__).parent.parent)) / "assets" / "btlab.ico"
        if icon.exists():
            self.setWindowIcon(QIcon(str(icon)))

        self.stream = Stream()
        self.stream.text.connect(self.append_log)
        sys.stdout = TeeWriter(self.stream, sys.__stdout__)
        sys.stderr = TeeWriter(self.stream, sys.__stderr__)

        root = QWidget()
        h = QHBoxLayout(root)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        self.nav = QListWidget()
        self.nav.setObjectName("sidebar")
        self.nav.setFixedWidth(210)
        self.stack = QStackedWidget()
        h.addWidget(self.nav)
        h.addWidget(self.stack, 1)
        self.setCentralWidget(root)

        from .gui_bots import BotsPage
        from .gui_portfolio import PortfolioPage
        self.pages = {}
        for name, builder in (("Dashboard", self.build_dashboard), ("Portfolio", lambda: PortfolioPage(self)),
                              ("Bots", lambda: BotsPage(self)),
                              ("Markets", self.build_markets),
                              ("Backtest Lab", self.build_lab), ("Forward Record", self.build_forward),
                              ("Log", self.build_log)):
            self.nav.addItem(QListWidgetItem(name))
            self.pages[name] = builder()
            self.stack.addWidget(self.pages[name])
        self.nav.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.nav.currentRowChanged.connect(lambda _: self.refresh())
        self.nav.setCurrentRow(0)
        self.statusBar().showMessage(f"Home folder: {paths.APP}")
        self.update_status.connect(self.update_checked)
        self.refresh()
        QTimer.singleShot(800, self.check_updates_quietly)

    # ---------------------------------------------------------------- pages
    def show_page(self, name):
        self.nav.setCurrentRow(list(self.pages).index(name))

    def build_dashboard(self):
        w, lay = page("Dashboard", "Full-history data, walk-forward testing and a log that grows every run.")
        self.banner = QFrame()
        self.banner.setObjectName("banner")
        bl = QHBoxLayout(self.banner)
        self.banner_text = QLabel("")
        bl.addWidget(self.banner_text, 1)
        bl.addWidget(button("Install update", "primary", self.install_update))
        self.banner.hide()
        lay.addWidget(self.banner)

        grid = QGridLayout()
        grid.setSpacing(12)
        c1, self.v_markets = card("Markets enabled")
        c2, self.v_bars = card("Bars of history")
        c3, self.v_runs = card("Test runs logged")
        c4, self.v_last = card("Last run (UTC)")
        for i, c in enumerate((c1, c2, c3, c4)):
            grid.addWidget(c, 0, i)
        lay.addLayout(grid)

        row = QHBoxLayout()
        self.btn_update = button("Update all data", None, self.run_update)
        self.btn_scan = button("Run full test", "primary", self.run_scan)
        self.btn_auto = button("Start auto mode", None, self.toggle_auto)
        self.auto_hours = QSpinBox()
        self.auto_hours.setRange(1, 168)
        self.auto_hours.setValue(int((self.conf.get("auto") or {}).get("every_hours", 24)))
        self.auto_hours.setSuffix(" h")
        row.addWidget(self.btn_update)
        row.addWidget(self.btn_scan)
        row.addSpacing(18)
        row.addWidget(self.btn_auto)
        row.addWidget(QLabel("every"))
        row.addWidget(self.auto_hours)
        row.addStretch(1)
        row.addWidget(button("Running log (charts)", None, self.open_history))
        row.addWidget(button("Check for updates", None, self.check_updates))
        lay.addLayout(row)

        sched = QHBoxLayout()
        sched.addWidget(QLabel("Windows schedule (runs even when btlab is closed):  daily at"))
        self.sched_time = QTimeEdit()
        self.sched_time.setDisplayFormat("HH:mm")
        self.sched_time.setTime(self.sched_time.time().fromString("07:00", "HH:mm"))
        sched.addWidget(self.sched_time)
        sched.addWidget(button("Set schedule", None, self.set_schedule))
        sched.addWidget(button("Remove schedule", None, lambda: self.start(runner.schedule, remove=True)))
        sched.addStretch(1)
        lay.addLayout(sched)

        lay.addWidget(label("Latest walk-forward results (out-of-sample) - sorted by Sharpe. "
                            "'Now' = what each strategy says to do at the latest bar.", "subtitle"))
        self.t_board = table(["Market", "TF", "Strategy", "OOS Sharpe", "OOS CAGR %", "Max DD %",
                              "Trades", "Profit factor", "WF eff.", "Now", "Data from"])
        lay.addWidget(self.t_board, 1)
        return w

    def build_markets(self):
        w, lay = page("Markets", "What gets downloaded and tested. Leave dates out = maximum history. "
                                 "Options examples:  allow_short: false   |   server_utc_offset: 2, slippage: 0.0001")
        self.t_markets = QTableWidget(0, 5)
        self.t_markets.setHorizontalHeaderLabels(["On", "Source", "Symbol / CSV file", "Timeframe", "Options"])
        hh = self.t_markets.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.Interactive)
        hh.setStretchLastSection(True)
        for i, wdt in enumerate((50, 140, 300, 110)):
            self.t_markets.setColumnWidth(i, wdt)
        self.t_markets.verticalHeader().setVisible(False)
        lay.addWidget(self.t_markets, 1)
        row = QHBoxLayout()
        row.addWidget(button("Add market", None, lambda: self.add_market_row({"source": "binance",
                                                                               "symbol": "", "timeframe": "4h"})))
        row.addWidget(button("Remove selected", None, self.remove_market))
        row.addStretch(1)
        row.addWidget(button("Open settings file", None, lambda: runner.open_path(paths.CONFIG)))
        row.addWidget(button("Reload", None, self.load_markets))
        row.addWidget(button("Save markets", "primary", self.save_markets))
        lay.addLayout(row)
        self.load_markets()
        return w

    def build_lab(self):
        w, lay = page("Backtest Lab", "Test one market and strategy. Results open as an interactive report "
                                      "in your browser.")
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignRight)
        form.setHorizontalSpacing(16)
        self.f_source = QComboBox()
        self.f_source.addItems(SOURCES + ["synthetic"])
        self.f_symbol = QLineEdit("BTCUSDT")
        browse = button("Browse CSV...", None, self.browse_csv)
        sym_row = QHBoxLayout()
        sym_row.addWidget(self.f_symbol, 1)
        sym_row.addWidget(browse)
        self.f_tf = QComboBox()
        self.f_tf.addItems(TIMEFRAMES)
        self.f_tf.setCurrentText("4h")
        self.f_strategy = QComboBox()
        for name, s in REGISTRY.items():
            self.f_strategy.addItem(f"{name}  -  {s.doc}", name)
        self.f_mode = QComboBox()
        self.f_mode.addItems(["Walk-forward (honest, out-of-sample)", "Optimise (in-sample)", "Single backtest"])
        self.f_folds = QSpinBox()
        self.f_folds.setRange(2, 30)
        self.f_folds.setValue(6)
        self.f_comm = QLineEdit()
        self.f_comm.setPlaceholderText("default for source (Binance 0.001 = 0.1%)")
        self.f_slip = QLineEdit()
        self.f_slip.setPlaceholderText("default for source - put MT5 spread here")
        self.f_long = QCheckBox("Long only")
        self.f_mc = QCheckBox("Monte Carlo")
        self.f_mc.setChecked(True)
        stops = QHBoxLayout()
        self.f_sl, self.f_tp, self.f_trail = (QDoubleSpinBox() for _ in range(3))
        for sb, nm in ((self.f_sl, "Stop"), (self.f_tp, "Target"), (self.f_trail, "Trailing")):
            sb.setRange(0, 20)
            sb.setSingleStep(0.5)
            sb.setSpecialValueText("off")
            stops.addWidget(QLabel(nm))
            stops.addWidget(sb)
        stops.addWidget(QLabel("(x ATR)"))
        stops.addStretch(1)
        self.f_utc = QDoubleSpinBox()
        self.f_utc.setRange(-12, 14)
        self.f_utc.setValue(2)
        form.addRow("Source", self.f_source)
        form.addRow("Symbol", sym_row)
        form.addRow("Timeframe", self.f_tf)
        form.addRow("Strategy", self.f_strategy)
        form.addRow("Test", self.f_mode)
        form.addRow("Walk-forward folds", self.f_folds)
        form.addRow("Commission", self.f_comm)
        form.addRow("Slippage", self.f_slip)
        form.addRow("Stops", stops)
        form.addRow("MT5 server UTC offset", self.f_utc)
        opts = QHBoxLayout()
        opts.addWidget(self.f_long)
        opts.addWidget(self.f_mc)
        opts.addStretch(1)
        form.addRow("", opts)
        lay.addLayout(form)
        row = QHBoxLayout()
        self.btn_lab = button("Run test", "primary", self.run_lab)
        row.addWidget(self.btn_lab)
        row.addWidget(button("Open reports folder", None, lambda: runner.open_path(paths.REPORTS)))
        row.addStretch(1)
        lay.addLayout(row)
        lay.addStretch(1)
        return w

    def build_forward(self):
        w, lay = page("Forward Record", "Live paper-trading record: the signal logged at each run, scored on "
                                        "the prices that came AFTER it. Unseen data - this can't be curve-fitted.")
        self.t_fwd = table(["Market", "TF", "Strategy", "Tracking since", "Runs", "Forward return %",
                            "Forward max DD %", "Buy & hold %", "Now"])
        lay.addWidget(self.t_fwd, 1)
        lay.addWidget(button("Open charts (history.html)", None, self.open_history))
        return w

    def build_log(self):
        w, lay = page("Log", f"Live output. Everything is also saved in {paths.LOGS}")
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumBlockCount(20000)
        lay.addWidget(self.log_box, 1)
        row = QHBoxLayout()
        row.addWidget(button("Open logs folder", None, lambda: runner.open_path(paths.LOGS)))
        row.addWidget(button("Open data folder", None, lambda: runner.open_path(paths.CACHE)))
        row.addWidget(button("Clear view", None, lambda: self.log_box.clear()))
        row.addStretch(1)
        lay.addLayout(row)
        return w

    def refresh_strategy_lists(self):
        """After a bot is saved/deleted: rebuild every strategy drop-down."""
        cur = self.f_strategy.currentData()
        self.f_strategy.clear()
        for name, s in REGISTRY.items():
            self.f_strategy.addItem(f"{name}  -  {s.doc}", name)
        self.f_strategy.setCurrentIndex(max(self.f_strategy.findData(cur), 0))
        self.pages["Portfolio"].refresh_strategies()

    # ---------------------------------------------------------------- data refresh
    def refresh(self):
        self.conf = runner.load_config()
        self.v_markets.setText(str(sum(1 for _ in runner._markets(self.conf))))
        if journal.DATA.exists():
            d = pd.read_csv(journal.DATA)
            last = d.sort_values("run_time").groupby(["market", "timeframe"]).tail(1)
            self.v_bars.setText(f"{int(last['bars'].sum()):,}")
        if journal.RESULTS.exists():
            r = pd.read_csv(journal.RESULTS)
            self.v_runs.setText(str(r["run_time"].nunique()))
            last_run = r["run_time"].max()
            self.v_last.setText(str(last_run)[:16].replace("T", " "))
            b = r[r["run_time"] == last_run].sort_values("oos_sharpe", ascending=False)
            view = pd.DataFrame({
                "Market": b["market"], "TF": b["timeframe"], "Strategy": b["strategy"],
                "OOS Sharpe": b["oos_sharpe"], "OOS CAGR %": b["oos_cagr_%"], "Max DD %": b["oos_max_dd_%"],
                "Trades": b["oos_trades"], "Profit factor": b["profit_factor"], "WF eff.": b["wf_efficiency"],
                "Now": b["signal"].map(signal_word), "Data from": b["data_from"]})
            fill(self.t_board, view, {"OOS Sharpe": sign_color, "OOS CAGR %": sign_color, "Now": sign_color})
            fwd = journal.forward_record(r)
            if not fwd.empty:
                fv = pd.DataFrame({
                    "Market": fwd["market"], "TF": fwd["timeframe"], "Strategy": fwd["strategy"],
                    "Tracking since": fwd["tracking_since"], "Runs": fwd["runs_logged"],
                    "Forward return %": fwd["forward_return_%"], "Forward max DD %": fwd["forward_max_dd_%"],
                    "Buy & hold %": fwd["buy_hold_same_period_%"], "Now": fwd["current_signal"].map(signal_word)})
                fill(self.t_fwd, fv, {"Forward return %": sign_color, "Now": sign_color})

    # ---------------------------------------------------------------- markets editing
    def load_markets(self):
        self.t_markets.setRowCount(0)
        for m in (runner.load_config().get("markets") or []):
            self.add_market_row(m)

    def add_market_row(self, m: dict):
        m = dict(m)
        r = self.t_markets.rowCount()
        self.t_markets.insertRow(r)
        on = QCheckBox()
        on.setChecked(bool(m.pop("enabled", True)))
        holder = QWidget()
        hl = QHBoxLayout(holder)
        hl.setContentsMargins(14, 0, 0, 0)
        hl.addWidget(on)
        self.t_markets.setCellWidget(r, 0, holder)
        src = QComboBox()
        src.addItems(SOURCES + ["synthetic"])
        src.setCurrentText(m.pop("source", "binance"))
        self.t_markets.setCellWidget(r, 1, src)
        self.t_markets.setItem(r, 2, QTableWidgetItem(str(m.pop("symbol", ""))))
        tf = QComboBox()
        tf.addItems(TIMEFRAMES)
        tf.setCurrentText(m.pop("timeframe", "4h"))
        self.t_markets.setCellWidget(r, 3, tf)
        opts = ", ".join(f"{k}: {v}" for k, v in m.items())
        self.t_markets.setItem(r, 4, QTableWidgetItem(opts))

    def remove_market(self):
        for r in sorted({i.row() for i in self.t_markets.selectedIndexes()}, reverse=True):
            self.t_markets.removeRow(r)

    def save_markets(self):
        markets = []
        for r in range(self.t_markets.rowCount()):
            sym = (self.t_markets.item(r, 2).text() if self.t_markets.item(r, 2) else "").strip()
            if not sym:
                continue
            m = {"source": self.t_markets.cellWidget(r, 1).currentText(), "symbol": sym,
                 "timeframe": self.t_markets.cellWidget(r, 3).currentText()}
            opts = (self.t_markets.item(r, 4).text() if self.t_markets.item(r, 4) else "").strip()
            if opts:
                try:
                    extra = yaml.safe_load("{" + opts + "}") or {}
                except yaml.YAMLError as e:
                    QMessageBox.warning(self, "Options not understood", f"Row {r + 1}: {e}")
                    return
                m.update(extra)
            if not self.t_markets.cellWidget(r, 0).findChild(QCheckBox).isChecked():
                m["enabled"] = False
            markets.append(m)
        conf = runner.load_config()
        conf["markets"] = markets
        shutil.copy(paths.CONFIG, paths.CONFIG.with_suffix(".yaml.bak"))
        with open(paths.CONFIG, "w", encoding="utf-8") as f:
            f.write("# btlab settings (saved from the app; previous version in btlab_config.yaml.bak)\n")
            yaml.safe_dump(conf, f, sort_keys=False, default_flow_style=None, width=140)
        self.statusBar().showMessage(f"Saved {len(markets)} markets to {paths.CONFIG}", 6000)
        self.refresh()

    # ---------------------------------------------------------------- jobs
    def busy(self, on: bool, what: str = ""):
        for b in (self.btn_update, self.btn_scan, self.btn_lab):
            b.setDisabled(on)
        self.statusBar().showMessage(f"Working: {what} ... (see Log page)" if on else "Ready")

    def start(self, fn, *args, what="task", on_done=None, **kw):
        if self.job and self.job.isRunning():
            QMessageBox.information(self, "Busy", "Another task is still running - see the Log page.")
            return False
        print(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')}  {what} =====")
        self.job = Job(fn, *args, **kw)
        self.job.done.connect(lambda res, err: self.finished(what, res, err, on_done))
        self.busy(True, what)
        self.job.start()
        return True

    def finished(self, what, res, err, on_done):
        self.busy(False)
        if err:
            print(f"\n{what} failed: {err}")
            self.statusBar().showMessage(f"{what} failed: {err}", 15000)
        else:
            self.statusBar().showMessage(f"{what} finished", 8000)
        self.refresh()
        if on_done and not err:
            on_done(res)

    def run_update(self):
        self.start(runner.update_data, runner.load_config(), what="Update all data")

    def run_scan(self):
        self.start(runner.scan, runner.load_config(), what="Full walk-forward test")

    def toggle_auto(self):
        if self.auto_timer.isActive():
            self.auto_timer.stop()
            self.btn_auto.setText("Start auto mode")
            self.btn_auto.setObjectName("")
            print("Auto mode stopped.")
        else:
            hours = self.auto_hours.value()
            self.auto_timer.start(hours * 3600 * 1000)
            self.btn_auto.setText(f"Stop auto mode (every {hours} h)")
            self.btn_auto.setObjectName("danger")
            print(f"Auto mode on: update + full test now and every {hours} h while btlab is open.")
            self.auto_tick()
        self.btn_auto.style().unpolish(self.btn_auto)
        self.btn_auto.style().polish(self.btn_auto)

    def auto_tick(self):
        conf = runner.load_config()
        if updater.settings(conf)["auto_install"] and updater.frozen():
            rel = updater.check(conf)
            if rel:
                print(f"Auto mode: installing update {rel['version']} first.")
                self.start(updater.install, rel, conf, what=f"Update to {rel['version']}")
                return
        self.run_scan()

    def set_schedule(self):
        self.start(runner.schedule, self.sched_time.time().toString("HH:mm"), what="Windows schedule")

    def open_history(self):
        p = journal.build_history_report()
        if p:
            runner.open_path(p)
        else:
            QMessageBox.information(self, "No runs yet", "Run a full test first - the log starts with it.")

    def browse_csv(self):
        f, _ = QFileDialog.getOpenFileName(self, "TradingView / OHLCV CSV", str(paths.APP), "CSV (*.csv *.txt)")
        if f:
            self.f_source.setCurrentText("csv")
            self.f_symbol.setText(f)

    def run_lab(self):
        from .cli import main
        mode = ["walkforward", "optimize", "backtest"][self.f_mode.currentIndex()]
        src = self.f_source.currentText()
        args = [mode, "--source", src, "--symbol", self.f_symbol.text().strip(), "-t", self.f_tf.currentText(),
                "-s", self.f_strategy.currentData()]
        if mode == "walkforward":
            args += ["--folds", str(self.f_folds.value())]
        for flag, box in (("--commission", self.f_comm), ("--slippage", self.f_slip)):
            if box.text().strip():
                args += [flag, box.text().strip()]
        for flag, sb in (("--sl-atr", self.f_sl), ("--tp-atr", self.f_tp), ("--trail-atr", self.f_trail)):
            if sb.value():
                args += [flag, str(sb.value())]
        if self.f_long.isChecked():
            args.append("--long-only")
        if mode == "backtest" and self.f_mc.isChecked():
            args.append("--mc")
        if src == "mt5":
            args += ["--utc-offset", str(self.f_utc.value())]
        t0 = time.time()

        def open_report(_):
            reports = sorted(paths.REPORTS.glob("*.html"), key=lambda p: p.stat().st_mtime)
            if reports and reports[-1].stat().st_mtime >= t0 - 1:
                runner.open_path(reports[-1])

        self.show_page("Log")
        self.start(main, args, what=f"{mode} {self.f_symbol.text()} {self.f_strategy.currentData()}",
                   on_done=open_report)

    # ---------------------------------------------------------------- updates
    def check_updates_quietly(self):
        if not updater.settings(self.conf)["check_on_start"]:
            return
        conf = self.conf
        threading.Thread(target=lambda: self.update_status.emit(updater.check_status(conf), False),
                         daemon=True).start()

    def show_banner(self):
        rel = self.pending_update
        self.banner_text.setText(f"New version {rel['version']} is available (you have {__version__}).")
        self.banner.show()

    def check_updates(self):
        """Dashboard button: check in the background (no frozen window), then say exactly what happened."""
        self.statusBar().showMessage("Checking GitHub for updates...")

        conf = runner.load_config()
        threading.Thread(target=lambda: self.update_status.emit(updater.check_status(conf), True),
                         daemon=True).start()

    def update_checked(self, st: dict, interactive: bool = True):
        print(f"Update check: {st['message']}")
        if st["status"] == "update":
            self.pending_update = st["release"]
            self.show_banner()
            if interactive:
                self.install_update()
            return
        if not interactive:  # quiet start-up check: no pop-ups
            return
        self.statusBar().showMessage(st["message"].split("\n")[0], 10000)
        if st["status"] == "error":
            QMessageBox.warning(self, "Update check failed", st["message"])
        else:
            QMessageBox.information(self, "No update available" if st["status"] == "no_releases" else "Up to date",
                                    st["message"])

    def install_update(self):
        rel = self.pending_update
        if not rel:
            return
        notes = (rel["notes"] or "(no release notes)")[:1500]
        ok = QMessageBox.question(self, f"Install btlab {rel['version']}?",
                                  f"{notes}\n\nYour data, logs and settings are kept. btlab will restart.")
        if ok != QMessageBox.Yes:
            return
        if not updater.frozen():
            QMessageBox.information(self, "Running from source", "Update with: git pull")
            return
        self.show_page("Log")
        self.start(updater.install, rel, runner.load_config(), what=f"Update to {rel['version']}",
                   on_done=lambda ok: None if ok else QMessageBox.warning(
                       self, "Update failed", "The update could not be installed - details on the Log page. "
                                              "Your current version is unchanged."))

    # ---------------------------------------------------------------- log
    def append_log(self, s: str):
        self.log_box.moveCursor(QTextCursor.End)
        self.log_box.insertPlainText(s)
        self.log_box.moveCursor(QTextCursor.End)

    def closeEvent(self, e):
        if self.job and self.job.isRunning():
            if QMessageBox.question(self, "Task running", "A task is still running. Quit anyway?") != QMessageBox.Yes:
                e.ignore()
                return
            os._exit(0)
        super().closeEvent(e)


def dark_palette(app: QApplication):
    app.setStyle("Fusion")
    p = QPalette()
    for role, c in ((QPalette.Window, "#0f172a"), (QPalette.WindowText, "#e2e8f0"), (QPalette.Base, "#020617"),
                    (QPalette.AlternateBase, "#0b1224"), (QPalette.Text, "#e2e8f0"), (QPalette.Button, "#1e293b"),
                    (QPalette.ButtonText, "#e2e8f0"), (QPalette.Highlight, "#2563eb"),
                    (QPalette.HighlightedText, "#ffffff"), (QPalette.ToolTipBase, "#1e293b"),
                    (QPalette.ToolTipText, "#e2e8f0")):
        p.setColor(role, QColor(c))
    app.setPalette(p)


def run_gui(selftest: bool = False):
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("btlab")
    dark_palette(app)
    app.setStyleSheet(STYLE)
    f = QFont("Segoe UI", 10)
    app.setFont(f)
    win = MainWindow()
    win.show()
    journal.log().info(f"GUI started, version {__version__}")
    if selftest:  # CI: prove the window builds inside the EXE, then quit cleanly
        def done():
            journal.log().info("GUI selftest OK")
            app.quit()
        QTimer.singleShot(3000, done)
    return app.exec()
