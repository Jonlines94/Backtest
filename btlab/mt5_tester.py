"""Run MetaTrader 5 Expert Advisors (.ex5) in MT5's own Strategy Tester and bring the results into btlab.

Compiled EAs can't be read or re-implemented, so btlab drives the real thing:
  1. copies the EA into  <MT5 data folder>/MQL5/Experts/btlab/
  2. writes a tester config (.ini) and starts terminal64.exe /config:<ini> - MT5 runs the test with the
     broker's history (maximum range by default) and closes itself,
  3. reads the report MT5 saved (HTML or XML) -> deals -> balance curve, trades, statistics,
  4. stores the result in bots/results/ and appends it to logs/bot_history.csv (the running log).

Reports you made yourself in MT5 (Strategy Tester > Backtest tab > right-click > Report > HTML/XML)
can be imported with import_report() - no automation needed.
"""
from __future__ import annotations

import glob
import html as htmllib
import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pandas as pd

from . import journal, paths
from .engine import TRADE_COLS, Config, Result

MODELS = {"every_tick": 0, "ohlc_1m": 1, "open_prices": 2, "real_ticks": 4}
MODEL_NAMES = {"ohlc_1m": "1 minute OHLC (fast, good for bar-close EAs)",
               "every_tick": "Every tick (generated from M1)",
               "real_ticks": "Every tick based on real ticks (most accurate, slow)",
               "open_prices": "Open prices only (fastest, bar-open EAs only)"}
PERIODS = {"1m": "M1", "5m": "M5", "15m": "M15", "30m": "M30", "1h": "H1", "2h": "H2", "4h": "H4", "6h": "H6",
           "8h": "H8", "12h": "H12", "1d": "D1", "1w": "W1"}
EARLIEST = "1971.01.01"   # "maximum history": MT5 starts at the first bar the broker has
HISTORY = paths.LOGS / "bot_history.csv"


def results_dir() -> Path:
    d = paths.APP / "bots" / "results"
    d.mkdir(parents=True, exist_ok=True)
    return d


def ea_dir() -> Path:
    d = paths.APP / "bots" / "ea"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ------------------------------------------------------------------ finding MT5
@dataclass
class Terminal:
    exe: Path            # ...\terminal64.exe
    data: Path           # data folder (contains MQL5\, Tester\, logs\)

    @property
    def metaeditor(self) -> Path:
        return self.exe.with_name("metaeditor64.exe")


def _appdata_terminals() -> dict[Path, Path]:
    """install folder -> data folder, from %APPDATA%/MetaQuotes/Terminal/<id>/origin.txt"""
    out = {}
    root = Path(os.environ.get("APPDATA", "")) / "MetaQuotes" / "Terminal"
    for origin in root.glob("*/origin.txt"):
        try:
            raw = origin.read_bytes()
            txt = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8", "ignore")
            out[Path(txt.strip().strip("\x00")).resolve()] = origin.parent
        except Exception:
            continue
    return out


def find_terminals() -> list[Terminal]:
    seen, out = set(), []
    data_by_install = _appdata_terminals()
    candidates = []
    for base in (os.environ.get("ProgramFiles", r"C:\Program Files"), os.environ.get("ProgramFiles(x86)", ""),
                 os.environ.get("LOCALAPPDATA", "")):
        if base:
            candidates += glob.glob(os.path.join(base, "*", "terminal64.exe"))
            candidates += glob.glob(os.path.join(base, "Programs", "*", "terminal64.exe"))
    candidates += [str(p / "terminal64.exe") for p in data_by_install]
    for c in candidates:
        exe = Path(c)
        if not exe.exists() or exe.resolve() in seen:
            continue
        seen.add(exe.resolve())
        inst = exe.parent.resolve()
        data = data_by_install.get(inst) or (inst if (inst / "MQL5").exists() else None)
        if data:
            out.append(Terminal(exe, data))
    return out


def terminal(conf: dict | None = None) -> Terminal:
    """The MT5 terminal to use: btlab_config.yaml mt5: {terminal: ...} or the first one found."""
    m = (conf or {}).get("mt5") or {}
    if m.get("terminal"):
        exe = Path(m["terminal"])
        if exe.is_dir():
            exe = exe / "terminal64.exe"
        if not exe.exists():
            raise FileNotFoundError(f"MT5 terminal not found at {exe} (mt5: terminal in btlab_config.yaml)")
        data = Path(m["data_folder"]) if m.get("data_folder") else _appdata_terminals().get(exe.parent.resolve())
        if not data:
            data = exe.parent if (exe.parent / "MQL5").exists() else None
        if not data:
            raise FileNotFoundError("couldn't find that terminal's data folder - set mt5: data_folder "
                                    "(MT5: File > Open Data Folder)")
        return Terminal(exe, Path(data))
    found = find_terminals()
    if not found:
        raise FileNotFoundError("MetaTrader 5 isn't installed on this PC (no terminal64.exe found). If it is, put "
                                "its path in btlab_config.yaml under  mt5: {terminal: 'C:\\...\\terminal64.exe'}")
    return found[0]


def terminal_running(t: Terminal) -> bool:
    if os.name != "nt":
        return False
    ps = ("Get-Process terminal64 -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq '%s' } | "
          "Measure-Object | Select-Object -ExpandProperty Count") % str(t.exe).replace("'", "''")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return r.stdout.strip() not in ("", "0")


def close_terminal(t: Terminal, wait: float = 30) -> bool:
    """Ask the running terminal to close (like clicking X - it saves its settings)."""
    ps = ("Get-Process terminal64 -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq '%s' } | "
          "ForEach-Object { $_.CloseMainWindow() | Out-Null }") % str(t.exe).replace("'", "''")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    end = time.time() + wait
    while time.time() < end:
        if not terminal_running(t):
            return True
        time.sleep(1)
    return False


# ------------------------------------------------------------------ installing EAs
def install_ea(t: Terminal, src: Path) -> str:
    """Copy an .ex5 (or .mq5 + compile it) into MQL5/Experts/btlab/. Returns the tester 'Expert=' value."""
    src = Path(src)
    dest_dir = t.data / "MQL5" / "Experts" / "btlab"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name
    if src.resolve() != dest.resolve():
        shutil.copy2(src, dest)
    if src.suffix.lower() == ".mq5":
        compile_mq5(t, dest)
        dest = dest.with_suffix(".ex5")
    return f"btlab\\{dest.name}"


def compile_mq5(t: Terminal, mq5: Path) -> Path:
    if not t.metaeditor.exists():
        raise FileNotFoundError(f"MetaEditor not found next to {t.exe} - open {mq5.name} in MetaEditor and press F7")
    log = mq5.with_suffix(".log")
    subprocess.run([str(t.metaeditor), f"/compile:{mq5}", f"/log:{log}"], capture_output=True, timeout=300)
    ex5 = mq5.with_suffix(".ex5")
    text = _read_text(log) if log.exists() else ""
    m = re.search(r"(\d+)\s+errors?,\s*(\d+)\s+warnings?", text)
    if not ex5.exists() or (m and int(m.group(1)) > 0):
        lines = [ln for ln in text.splitlines() if "error" in ln.lower()][:15]
        raise RuntimeError(f"MetaEditor could not compile {mq5.name}:\n" + "\n".join(lines))
    print(f"  compiled {mq5.name} -> {ex5.name}" + (f" ({m.group(0)})" if m else ""))
    return ex5


# ------------------------------------------------------------------ running the tester
@dataclass
class TesterJob:
    ea: str                         # path to .ex5/.mq5 (copied into MT5) or an Experts-relative name
    symbol: str
    timeframe: str = "1h"
    from_date: str = ""             # "" = maximum history
    to_date: str = ""               # "" = today
    model: str = "ohlc_1m"
    deposit: float = 10_000
    currency: str = "USD"
    leverage: int = 100
    set_file: str = ""              # inputs saved from MT5 (.set); empty = the EA's defaults
    inputs: dict = field(default_factory=dict)  # or inputs given here: {"Lots": 0.1, ...}
    delay_ms: int = 0               # execution delay to simulate
    name: str = ""

    def label(self) -> str:
        return self.name or Path(self.ea).stem


EA_KEYS = ("name", "file", "symbol", "timeframe", "from_date", "to_date", "model", "deposit", "currency",
           "leverage", "set_file", "inputs", "delay_ms", "auto", "close_mt5")


def job_from_entry(e: dict) -> TesterJob:
    """btlab_config.yaml  eas: [{name, file, symbol, timeframe, ...}]  ->  TesterJob"""
    if not e.get("file") or not e.get("symbol"):
        raise ValueError(f"EA {e.get('name')!r} needs a file and a symbol")
    return TesterJob(ea=str(e["file"]), symbol=str(e["symbol"]), timeframe=e.get("timeframe", "1h"),
                     from_date=str(e.get("from_date") or ""), to_date=str(e.get("to_date") or ""),
                     model=e.get("model", "ohlc_1m"), deposit=float(e.get("deposit", 10_000)),
                     currency=e.get("currency", "USD"), leverage=int(e.get("leverage", 100)),
                     set_file=str(e.get("set_file") or ""), inputs=dict(e.get("inputs") or {}),
                     delay_ms=int(e.get("delay_ms", 0)), name=e.get("name") or Path(e["file"]).stem)


def add_ea_file(path: str | Path) -> Path:
    """Keep a copy of the EA next to btlab (bots/ea/) so it survives moves of the original."""
    src = Path(path)
    dest = ea_dir() / src.name
    if src.resolve() != dest.resolve():
        shutil.copy2(src, dest)
    return dest


def _mt5_date(s: str, default: str) -> str:
    if not s:
        return default
    return pd.Timestamp(s).strftime("%Y.%m.%d")


def _read_text(p: Path) -> str:
    raw = Path(p).read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    if len(raw) > 3 and raw[1:2] == b"\x00" and raw[3:4] == b"\x00":
        return raw.decode("utf-16-le", "ignore")
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")


def write_ini(job: TesterJob, expert: str, report_name: str, path: Path, set_name: str = "") -> Path:
    lines = ["[Tester]", f"Expert={expert}", f"Symbol={job.symbol}", f"Period={PERIODS[job.timeframe]}",
             f"Model={MODELS[job.model]}", f"ExecutionMode={int(job.delay_ms)}", "Optimization=0",
             f"FromDate={_mt5_date(job.from_date, EARLIEST)}",
             f"ToDate={_mt5_date(job.to_date, datetime.now().strftime('%Y.%m.%d'))}",
             "ForwardMode=0", f"Report={report_name}", "ReplaceReport=1", "ShutdownTerminal=1",
             f"Deposit={job.deposit:g}", f"Currency={job.currency}", f"Leverage={int(job.leverage)}",
             "UseLocal=1", "UseRemote=0", "UseCloud=0", "Visual=0"]
    if set_name:
        lines.insert(2, f"ExpertParameters={set_name}")
    if job.inputs:
        lines += ["", "[TesterInputs]"] + [f"{k}={_set_value(v)}" for k, v in job.inputs.items()]
    path.write_text("\r\n".join(lines) + "\r\n", encoding="utf-16")
    return path


def _set_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def run_tester(job: TesterJob, conf: dict | None = None, timeout_h: float = 12, close_running: bool = False,
               log=print) -> dict:
    """Run one EA backtest in MT5 and return the stored result (see load_result)."""
    t = terminal(conf)
    log(f"MT5 terminal: {t.exe}")
    if terminal_running(t):
        if not close_running:
            raise RuntimeError("MetaTrader 5 is open. MT5 can only run a btlab test when it's closed - "
                               "close MT5 (or tick 'Close MT5 for me') and run again.")
        log("  closing MetaTrader 5 so the tester can start ...")
        if not close_terminal(t):
            raise RuntimeError("MetaTrader 5 didn't close - close it yourself and run again.")
    src = Path(job.ea)
    expert = install_ea(t, src) if src.suffix.lower() in (".ex5", ".mq5") and src.exists() else job.ea
    set_name = ""
    if job.set_file:
        sdir = t.data / "MQL5" / "Profiles" / "Tester"
        sdir.mkdir(parents=True, exist_ok=True)
        set_name = f"btlab_{Path(job.set_file).name}"
        shutil.copy2(job.set_file, sdir / set_name)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_name = f"btlab_{re.sub(r'[^A-Za-z0-9_]+', '_', job.label())}_{stamp}"
    ini = write_ini(job, expert, report_name, t.data / f"{report_name}.ini", set_name)
    log(f"  testing {job.label()} on {job.symbol} {job.timeframe} "
        f"({MODEL_NAMES.get(job.model, job.model).split(' (')[0]}, "
        f"{'max history' if not job.from_date else job.from_date} -> {job.to_date or 'today'}) ...")
    log("  MT5 is running the test - it closes by itself when done (long histories can take a while)")
    t0 = time.time()
    proc = subprocess.Popen([str(t.exe), f"/config:{ini}"], cwd=str(t.exe.parent))
    while proc.poll() is None:
        time.sleep(5)
        mins = (time.time() - t0) / 60
        if int(mins) and int(time.time() - t0) % 300 < 5:
            log(f"  ... still testing ({mins:.0f} min)")
        if mins > timeout_h * 60:
            proc.kill()
            raise TimeoutError(f"MT5 test still running after {timeout_h} h - stopped")
    report = _find_report(t, report_name, t0)
    if report is None:
        tail = _tester_log_tail(t)
        raise RuntimeError("MT5 finished but saved no report. Usual causes: no history for the symbol on this "
                           "account, wrong symbol name (it must match MT5's Market Watch, e.g. 'XAUUSD.r'), "
                           "or the EA failed to start.\nTester log:\n" + tail)
    keep = results_dir() / "reports" / report.name
    keep.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(report, keep)
    for extra in report.parent.glob(f"{report_name}*.png"):
        shutil.copy2(extra, keep.parent / extra.name)
    log(f"  report saved: {keep}  ({(time.time() - t0) / 60:.1f} min)")
    try:
        ini.unlink()
    except OSError:
        pass
    return store(parse_report(keep), job.label(), meta={"symbol": job.symbol, "timeframe": job.timeframe,
                                                         "model": job.model, "source": "mt5_tester"})


def _find_report(t: Terminal, name: str, since: float) -> Path | None:
    cands = [p for d in (t.data, t.exe.parent, t.data / "MQL5" / "Files")
             for p in d.glob(f"{name}*") if p.suffix.lower() in (".htm", ".html", ".xml")]
    cands = [p for p in cands if p.stat().st_mtime >= since - 5]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def _tester_log_tail(t: Terminal, n: int = 25) -> str:
    logs = sorted((t.data / "Tester" / "logs").glob("*.log"), key=lambda p: p.stat().st_mtime) \
        or sorted((t.data / "logs").glob("*.log"), key=lambda p: p.stat().st_mtime)
    if not logs:
        return "(no tester log found)"
    return "\n".join(_read_text(logs[-1]).splitlines()[-n:])


# ------------------------------------------------------------------ report parsing
class _Rows(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows, self.row, self.cell, self.depth = [], None, None, 0

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        elif tag in ("td", "th") and self.row is not None:
            self.cell = []
            span = dict(attrs).get("colspan")
            self._span = int(span) if span and span.isdigit() else 1

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.row is not None and self.cell is not None:
            self.row.append(" ".join("".join(self.cell).split()))
            self.row.extend([""] * (self._span - 1))
            self.cell = None
        elif tag == "tr" and self.row is not None:
            if any(self.row):
                self.rows.append(self.row)
            self.row = None

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)


def _rows(text: str) -> list[list[str]]:
    if "<Workbook" in text[:2000] or "urn:schemas-microsoft-com:office:spreadsheet" in text[:3000]:
        rows = []
        for row in re.findall(r"<Row[^>]*>(.*?)</Row>", text, flags=re.S | re.I):
            cells = []
            for cell in re.finditer(r"<Cell([^>]*)>(.*?)</Cell>|<Cell([^>]*)/>", row, flags=re.S | re.I):
                attrs = cell.group(1) or cell.group(3) or ""
                m = re.search(r'ss:Index="(\d+)"', attrs)
                if m:
                    cells.extend([""] * (int(m.group(1)) - 1 - len(cells)))
                inner = re.sub(r"<[^>]+>", "", cell.group(2) or "")
                cells.append(" ".join(htmllib.unescape(inner).split()))
            if any(cells):
                rows.append(cells)
        return rows
    p = _Rows()
    p.feed(text)
    return p.rows


def _num(s) -> float:
    if s is None:
        return np.nan
    t = str(s).replace("\xa0", "").replace(" ", "").replace("\u202f", "")
    m = re.match(r"^[-+]?\d+(?:[.,]\d+)?", t)
    if not m:
        return np.nan
    return float(m.group(0).replace(",", "."))


_TIME = re.compile(r"^\d{4}\.\d{2}\.\d{2}( \d{2}:\d{2}(:\d{2})?)?$")
_DEAL_HEADER = {"time", "deal", "symbol", "type", "direction", "volume", "price", "order", "commission",
                "swap", "profit", "balance", "comment", "fee"}


@dataclass
class Report:
    info: dict                    # MT5's own summary (label -> value text)
    deals: pd.DataFrame           # time, deal, symbol, type, direction, volume, price, commission, swap, profit, balance
    trades: pd.DataFrame          # btlab TRADE_COLS (+ symbol)
    balance: pd.Series            # balance after every deal
    initial_deposit: float


def parse_report(path: str | Path) -> Report:
    text = _read_text(Path(path))
    rows = _rows(text)
    if not rows:
        raise ValueError(f"{Path(path).name}: not an MT5 tester report (no tables found)")
    info = {}
    for r in rows:
        for i in range(len(r) - 1):
            k = r[i].strip()
            if k.endswith(":") and len(k) < 60:
                nxt = next((c.strip() for c in r[i + 1:] if c.strip()), "")
                if nxt and not nxt.endswith(":"):
                    info.setdefault(k[:-1].strip(), nxt)
    # locate the Deals table
    cols, start = None, None
    for i, r in enumerate(rows):
        low = [c.strip().lower() for c in r]
        if "deal" in low and "balance" in low and "time" in low:
            cols, start = low, i + 1  # the last such header is the Deals table (Orders has no balance)
    deals = []
    for r in rows[(start or 0):]:
        if not r or not _TIME.match(r[0].strip()):
            if start is not None and deals and len([c for c in r if c]) <= 6:
                break  # totals row / end of table
            continue
        if cols is not None:
            if len(r) < len(cols) - 1:
                continue
            d = {cols[j]: r[j] for j in range(min(len(cols), len(r)))}
        else:
            if len(r) < 13:
                continue
            d = {"time": r[0], "deal": r[1], "symbol": r[2], "type": r[3], "direction": r[4], "volume": r[5],
                 "price": r[6], "commission": r[8], "swap": r[-4], "profit": r[-3], "balance": r[-2],
                 "comment": r[-1]}
        deals.append(d)
    if not deals:
        raise ValueError(f"{Path(path).name}: no deals found - the EA made no trades in this test, or this "
                         "isn't a Strategy Tester report")
    df = pd.DataFrame(deals)
    iso = df["time"].str.strip().str.replace(r"^(\d{4})\.(\d{2})\.(\d{2})", r"\1-\2-\3", regex=True)
    df["time"] = pd.to_datetime(iso, format="mixed", utc=True)
    for c in ("volume", "price", "commission", "fee", "swap", "profit", "balance"):
        if c in df:
            df[c] = df[c].map(_num)
        elif c != "fee":
            df[c] = 0.0
    if "fee" not in df:
        df["fee"] = 0.0
    df[["commission", "fee", "swap", "profit"]] = df[["commission", "fee", "swap", "profit"]].fillna(0.0)
    for c in ("type", "direction", "symbol"):
        df[c] = df.get(c, "").astype(str).str.strip().str.lower() if c != "symbol" else df.get(c, "").astype(str).str.strip()
    df = df[df["balance"].notna()].reset_index(drop=True)
    first_bal = df[df["type"].str.startswith("balance")]
    deposit = float(first_bal["profit"].iloc[0]) if len(first_bal) else float(
        df["balance"].iloc[0] - df["profit"].iloc[0] - df["commission"].iloc[0] - df["swap"].iloc[0] - df["fee"].iloc[0])
    if not np.isfinite(deposit) or deposit <= 0:
        deposit = _num(info.get("Initial Deposit")) or float(df["balance"].iloc[0])
    balance = pd.Series(df["balance"].to_numpy(float), index=df["time"], name="balance")
    trades = _pair_trades(df)
    return Report(info, df, trades, balance, deposit)


def _pair_trades(df: pd.DataFrame) -> pd.DataFrame:
    """FIFO-match entry and exit deals per symbol into round-trip trades (net of commission and swap)."""
    open_lots: dict[str, list] = {}
    out = []
    for _, d in df.iterrows():
        if d["type"] not in ("buy", "sell"):
            continue
        cost = d["commission"] + d["fee"]
        direction = d["direction"]
        sym = d["symbol"]
        q = open_lots.setdefault(sym, [])
        if direction == "in":
            q.append({"time": d["time"], "price": d["price"], "vol": d["volume"],
                      "side": "long" if d["type"] == "buy" else "short", "cost": cost, "bal": d["balance"] - cost})
            continue
        # out / in/out / out by: closes earlier volume
        open_vol = sum(e["vol"] for e in q)
        closing_vol = min(d["volume"], open_vol) if direction == "in/out" else d["volume"]
        vol_left = closing_vol
        # the deal's profit and swap belong to the closed part; its commission is split by volume
        exit_cost = cost * (closing_vol / d["volume"] if d["volume"] else 1.0) + d["swap"]
        pnl_total = d["profit"]
        while vol_left > 1e-12 and q:
            e = q[0]
            take = min(vol_left, e["vol"])
            share = take / closing_vol if closing_vol else 1.0
            entry_cost = e["cost"] * (take / e["vol"]) if e["vol"] else 0.0
            pnl = pnl_total * share + exit_cost * share + entry_cost
            before = e["bal"] if e["bal"] else d["balance"] - pnl
            side = e["side"]
            ret = (d["price"] / e["price"] - 1) * (1 if side == "long" else -1) if e["price"] else 0.0
            out.append((e["time"], d["time"], side, e["price"], d["price"], take, pnl, ret,
                        pnl / before if before else 0.0, -(entry_cost + exit_cost * share), 0, "mt5", sym))
            e["vol"] -= take
            e["cost"] -= entry_cost
            vol_left -= take
            if e["vol"] <= 1e-12:
                q.pop(0)
        rest = d["volume"] - closing_vol
        if direction == "in/out" and rest > 1e-12:  # reversal: the rest opens a new position
            q.append({"time": d["time"], "price": d["price"], "vol": rest,
                      "side": "long" if d["type"] == "buy" else "short", "cost": cost * rest / d["volume"],
                      "bal": d["balance"]})
    tr = pd.DataFrame(out, columns=TRADE_COLS + ["symbol"])
    if len(tr):
        tr["bars_held"] = ((tr["exit_time"] - tr["entry_time"]).dt.total_seconds() / 3600).round(1)
    return tr


def to_result(rep: Report, end: pd.Timestamp | None = None) -> Result:
    """Daily balance curve as a btlab Result (balance, not floating equity - see MT5's equity drawdown)."""
    bal = rep.balance.groupby(level=0).last()
    start = bal.index[0].normalize()
    stop = max(bal.index[-1], end) if end is not None else bal.index[-1]
    idx = pd.date_range(start, stop.normalize(), freq="1D", tz="UTC")
    daily = bal.resample("1D").last().reindex(idx).ffill().fillna(rep.initial_deposit)
    daily.iloc[0] = rep.initial_deposit
    daily.name = "equity"
    pos = pd.Series(0.0, index=idx, name="position")
    for _, t in rep.trades.iterrows():
        pos.loc[t["entry_time"].normalize():t["exit_time"].normalize()] = 1.0 if t["side"] == "long" else -1.0
    bench = pd.Series(rep.initial_deposit, index=idx, name="buy_hold")
    return Result(daily, pos, rep.trades[TRADE_COLS].copy(), bench, Config(initial_capital=rep.initial_deposit))


KEY_FIGURES = ["Expert", "Symbol", "Period", "Model", "Initial Deposit", "Total Net Profit", "Profit Factor",
               "Expected Payoff", "Recovery Factor", "Sharpe Ratio", "Balance Drawdown Maximal",
               "Equity Drawdown Maximal", "Equity Drawdown Relative", "Total Trades", "Profit Trades (% of total)",
               "Loss Trades (% of total)", "Largest profit trade", "Largest loss trade", "History Quality", "Bars",
               "Ticks", "Symbols", "Company", "Currency", "Leverage"]


def summary(rep: Report, res: Result) -> dict:
    s = res.stats
    out = {"from": s["start"], "to": s["end"], "years": s["years"], "deposit": round(rep.initial_deposit, 2),
           "final_balance": round(float(rep.balance.iloc[-1]), 2), "net_profit": round(float(rep.balance.iloc[-1] - rep.initial_deposit), 2),
           "return_%": s["total_return_%"], "cagr_%": s["cagr_%"], "sharpe": s["sharpe"], "sortino": s["sortino"],
           "max_drawdown_%": s["max_drawdown_%"], "calmar": s["calmar"], "trades": s["trades"],
           "win_rate_%": s["win_rate_%"], "profit_factor": s["profit_factor"]}
    for k in ("Equity Drawdown Relative", "Equity Drawdown Maximal", "History Quality", "Model"):
        if k in rep.info:
            out["mt5_" + k.lower().replace(" ", "_")] = rep.info[k]
    return out


# ------------------------------------------------------------------ storage + running log
def store(rep: Report, name: str, meta: dict | None = None) -> dict:
    res = to_result(rep)
    summ = summary(rep, res)
    meta = dict(meta or {})
    for k, key in (("symbol", "Symbol"), ("expert", "Expert"), ("period", "Period")):
        if key in rep.info and not meta.get(k):
            meta[k] = rep.info[key]
    run_time = datetime.now(timezone.utc).isoformat(timespec="seconds")
    base = results_dir() / re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
    res.equity.to_frame().to_parquet(f"{base}_equity.parquet")
    res.position.to_frame().to_parquet(f"{base}_position.parquet")
    rep.trades.to_csv(f"{base}_trades.csv", index=False)
    rep.deals.to_csv(f"{base}_deals.csv", index=False)
    doc = {"name": name, "run_time": run_time, "meta": meta, "summary": summ,
           "mt5": {k: rep.info[k] for k in KEY_FIGURES if k in rep.info}}
    Path(f"{base}.json").write_text(json.dumps(doc, indent=2, default=str), encoding="utf-8")
    journal._append(HISTORY, [{"run_time": run_time, "bot": name, **{k: v for k, v in meta.items()
                                                                       if isinstance(v, (str, int, float))},
                               **summ}])
    journal.log().info(f"EA result stored: {name} {summ['return_%']}% over {summ['years']} y, "
                       f"{summ['trades']} trades, max DD {summ['max_drawdown_%']}%")
    print(f"  {name}: {summ['net_profit']:+,.2f} ({summ['return_%']}%) over {summ['years']} years, "
          f"{summ['trades']} trades, Sharpe {summ['sharpe']}, max DD {summ['max_drawdown_%']}%")
    return load_result(name)


def import_report(path: str | Path, name: str | None = None, meta: dict | None = None) -> dict:
    rep = parse_report(path)
    name = name or Path(rep.info.get("Expert", Path(path).stem)).stem or Path(path).stem
    keep = results_dir() / "reports" / Path(path).name
    keep.parent.mkdir(parents=True, exist_ok=True)
    if Path(path).resolve() != keep.resolve():
        shutil.copy2(path, keep)
    return store(rep, name, {"source": "imported report", **(meta or {})})


def load_result(name: str) -> dict | None:
    base = results_dir() / re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
    if not Path(f"{base}.json").exists():
        return None
    doc = json.loads(Path(f"{base}.json").read_text(encoding="utf-8"))
    doc["equity"] = pd.read_parquet(f"{base}_equity.parquet")["equity"]
    pos_p = Path(f"{base}_position.parquet")
    doc["position"] = pd.read_parquet(pos_p)["position"] if pos_p.exists() else doc["equity"] * 0
    tp = Path(f"{base}_trades.csv")
    doc["trades"] = pd.read_csv(tp, parse_dates=["entry_time", "exit_time"]) if tp.exists() else pd.DataFrame()
    return doc


def history() -> pd.DataFrame:
    return pd.read_csv(HISTORY) if HISTORY.exists() else pd.DataFrame()
