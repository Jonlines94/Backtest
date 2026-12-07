"""Bot builder: rule-based trading bots made from indicator conditions, without writing code.

A bot is a YAML file in bots/ :

    name: ema_pullback
    description: Trend + RSI pullback
    long_entry:  {match: all, rules: ["EMA(fast=20|50) crosses above EMA(slow=100|200)", "RSI(14) < 70"]}
    long_exit:   {match: any, rules: ["close crosses below EMA(slow=100|200)"]}
    short_entry: {match: all, rules: []}
    short_exit:  {match: any, rules: []}
    stops: {sl_atr: 2, tp_atr: 0, trail_atr: 3}

Rule = <operand> <op> <operand>, op one of:  crosses above | crosses below | > | < | >= | <=
Operand = a number, a price (open high low close volume) or an indicator:
    SMA(n) EMA(n) WMA(n) RSI(n) ATR(n) CCI(n) ADX(n) DI.plus(n) DI.minus(n) ROC(n)
    MACD.line|signal|hist(fast,slow,signal)  BB.upper|mid|lower(n,k)  STOCH.k|d(n,d)
    HIGHEST(n) LOWEST(n)   (highest high / lowest low of the PREVIOUS n bars - for breakouts)
  optionally followed by  *number  (e.g. "close > SMA(200)*1.02").
Numbers can be tunable too: "RSI(2) < 10|20|30", or named "RSI(14) > level=50|60" ... "RSI(14) < level".
Arguments can be tunable:  20|50|100  (walk-forward picks the best value per window) and can be named,
  e.g. EMA(fast=10|20) ... EMA(fast) re-uses the same value elsewhere.

Bots behave exactly like built-in strategies (Backtest Lab, full test, portfolio, walk-forward) and
can be exported to an MQL5 Expert Advisor (export_mql5) that trades the same rules in MetaTrader 5.
"""
from __future__ import annotations

import re
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import indicators as ta
from . import paths
from .strategies import REGISTRY, Strategy, _state_machine

PREFIX = "bot_"
OPS = ["crosses above", "crosses below", ">", "<", ">=", "<="]
PRICES = ["close", "open", "high", "low", "volume"]
# name -> (fields, default args)
INDICATORS = {
    "SMA": ((), [20]), "EMA": ((), [20]), "WMA": ((), [20]), "RSI": ((), [14]), "ATR": ((), [14]),
    "CCI": ((), [20]), "ADX": ((), [14]), "ROC": ((), [10]), "DI": (("plus", "minus"), [14]),
    "MACD": (("line", "signal", "hist"), [12, 26, 9]), "BB": (("upper", "mid", "lower"), [20, 2]),
    "STOCH": (("k", "d"), [14, 3]), "HIGHEST": ((), [20]), "LOWEST": ((), [20]),
}
# suggestions shown in the app's rule editor
EXAMPLES = ["close", "EMA(20)", "EMA(50)", "EMA(200)", "SMA(50)", "SMA(200)", "RSI(14)", "MACD.line(12,26,9)",
            "MACD.signal(12,26,9)", "MACD.hist(12,26,9)", "BB.upper(20,2)", "BB.lower(20,2)", "BB.mid(20,2)",
            "STOCH.k(14,3)", "STOCH.d(14,3)", "ADX(14)", "DI.plus(14)", "DI.minus(14)", "CCI(20)", "ATR(14)",
            "ROC(10)", "HIGHEST(20)", "LOWEST(20)", "high", "low", "open", "30", "50", "70", "0"]
STOP_KEYS = ("sl_atr", "tp_atr", "trail_atr", "sl_pct", "tp_pct")


class RuleError(ValueError):
    pass


@dataclass
class Arg:
    param: str | None          # parameter name if tunable/named, else None
    values: list               # one value = fixed


@dataclass
class Operand:
    kind: str                  # "num" | "price" | "ind"
    name: str = ""
    fld: str = ""
    args: list = field(default_factory=list)
    mult: float = 1.0
    value: float = 0.0
    text: str = ""


@dataclass
class Rule:
    left: Operand
    op: str
    right: Operand
    text: str


_NUM = r"[-+]?\d+(?:\.\d+)?"
_OPERAND = re.compile(rf"^\s*(?:(?P<num>{_NUM})|(?P<name>[A-Za-z_]+)(?:\.(?P<field>[A-Za-z]+))?"
                      rf"(?:\((?P<args>[^)]*)\))?)\s*(?:\*\s*(?P<mult>{_NUM}))?\s*$")


def _num(s: str):
    v = float(s)
    return int(v) if v.is_integer() and "." not in s else v


_TUNABLE_NUM = re.compile(rf"^\s*(?:(?P<p>[A-Za-z_]\w*)\s*=\s*)?(?P<v>{_NUM}(?:\s*\|\s*{_NUM})*)\s*$")


def parse_operand(text: str, counter: list) -> Operand:
    t = _TUNABLE_NUM.match(text or "")
    if t and ("|" in t["v"] or t["p"]):  # tunable / named threshold, e.g. 20|30|40 or level=30|40
        vals = [_num(v.strip()) for v in t["v"].split("|")]
        pname = t["p"]
        if pname is None:
            counter[0] += 1
            pname = f"p{counter[0]}"
        return Operand("num", args=[Arg(pname, vals)], value=float(vals[0]), text=text.strip())
    ref = re.fullmatch(r"\s*([A-Za-z_]\w*)\s*", text or "")
    if ref and ref.group(1).lower() not in PRICES and ref.group(1).upper() not in INDICATORS:
        return Operand("num", args=[Arg(ref.group(1), [])], text=text.strip())  # re-use a named threshold
    m = _OPERAND.match(text or "")
    if not m:
        raise RuleError(f"can't read {text!r} - use a number, a price or e.g. EMA(20)")
    mult = float(m["mult"]) if m["mult"] else 1.0
    if m["num"] is not None:
        return Operand("num", value=float(m["num"]) * mult, text=text.strip())
    name = m["name"]
    if name.lower() in PRICES and m["args"] is None and not m["field"]:
        return Operand("price", name=name.lower(), mult=mult, text=text.strip())
    up = name.upper()
    if up not in INDICATORS:
        raise RuleError(f"unknown indicator {name!r}; available: {', '.join(PRICES + list(INDICATORS))}")
    fields, defaults = INDICATORS[up]
    fld = (m["field"] or (fields[0] if fields else "")).lower()
    if fields and fld not in fields:
        raise RuleError(f"{up} has {', '.join(fields)} (e.g. {up}.{fields[0]}(...)), not {fld!r}")
    if not fields and m["field"]:
        raise RuleError(f"{up} has no .{m['field']}")
    raw = [a.strip() for a in (m["args"] or "").split(",") if a.strip()]
    if len(raw) > len(defaults):
        raise RuleError(f"{up} takes at most {len(defaults)} numbers")
    args = []
    for i, d in enumerate(defaults):
        if i >= len(raw):
            args.append(Arg(None, [d]))
            continue
        tok = raw[i]
        pname = None
        if "=" in tok:
            pname, tok = (x.strip() for x in tok.split("=", 1))
            if not re.fullmatch(r"[A-Za-z_]\w*", pname):
                raise RuleError(f"bad parameter name {pname!r}")
        elif re.fullmatch(r"[A-Za-z_]\w*", tok):
            args.append(Arg(tok, []))  # reference to a named parameter defined elsewhere
            continue
        try:
            vals = [_num(v.strip()) for v in tok.split("|") if v.strip()]
        except ValueError:
            raise RuleError(f"{tok!r} in {text!r} is not a number (use e.g. 20 or 10|20|50)") from None
        if not vals:
            raise RuleError(f"missing number in {text!r}")
        if len(vals) > 1 and pname is None:
            counter[0] += 1
            pname = f"p{counter[0]}"
        args.append(Arg(pname, vals))
    return Operand("ind", name=up, fld=fld, args=args, mult=mult, text=text.strip())


def parse_rule(text: str, counter: list) -> Rule:
    t = " ".join(str(text).split())
    for op in sorted(OPS, key=len, reverse=True):
        idx = t.lower().find(f" {op} ") if " " in op else t.find(op)
        if idx > 0:
            ln = len(op) + (2 if " " in op else 0)
            left, right = t[:idx], t[idx + ln:]
            if op in (">", "<") and right.startswith("="):
                continue
            return Rule(parse_operand(left, counter), op, parse_operand(right, counter), t)
    raise RuleError(f"rule {text!r} needs one of: {', '.join(OPS)}")


# ------------------------------------------------------------------ the bot
@dataclass
class Bot:
    name: str
    description: str = ""
    groups: dict = field(default_factory=dict)   # long_entry/... -> {"match": all|any, "rules": [Rule]}
    stops: dict = field(default_factory=dict)
    defaults: dict = field(default_factory=dict)
    grid: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)

    @property
    def key(self) -> str:
        return PREFIX + self.name

    def operands(self):
        for g in self.groups.values():
            for r in g["rules"]:
                yield r.left
                yield r.right


GROUPS = ("long_entry", "long_exit", "short_entry", "short_exit")


def safe_name(name: str) -> str:
    n = re.sub(r"[^A-Za-z0-9_]+", "_", str(name).strip()).strip("_").lower()
    if not n:
        raise RuleError("give the bot a name")
    return n[:40]


def from_dict(d: dict) -> Bot:
    counter = [0]
    bot = Bot(safe_name(d.get("name", "")), str(d.get("description", "") or ""), raw=dict(d))
    for g in GROUPS:
        spec = d.get(g) or {}
        if isinstance(spec, list):
            spec = {"rules": spec}
        match = str(spec.get("match", "all" if g.endswith("entry") else "any")).lower()
        if match not in ("all", "any"):
            raise RuleError(f"{g}: match must be 'all' or 'any'")
        rules = [parse_rule(r, counter) for r in (spec.get("rules") or []) if str(r).strip()]
        bot.groups[g] = {"match": match, "rules": rules}
    if not bot.groups["long_entry"]["rules"] and not bot.groups["short_entry"]["rules"]:
        raise RuleError("add at least one long or short entry rule")
    bot.stops = {k: float(v) for k, v in (d.get("stops") or {}).items() if k in STOP_KEYS and v}
    # collect parameters
    for op in bot.operands():
        for a in op.args:
            if a.param and a.values:
                if a.param in bot.defaults and bot.grid.get(a.param, [bot.defaults[a.param]]) != a.values:
                    raise RuleError(f"parameter {a.param!r} is given two different value lists")
                bot.defaults[a.param] = a.values[0]
                if len(a.values) > 1:
                    bot.grid[a.param] = a.values
    for op in bot.operands():
        for a in op.args:
            if a.param and not a.values and a.param not in bot.defaults:
                raise RuleError(f"{a.param!r} is used but never given a value (write e.g. {a.param}=20)")
    return bot


# ------------------------------------------------------------------ evaluation (Python)
def _arg_values(op: Operand, params: dict) -> list:
    return [params[a.param] if a.param else a.values[0] for a in op.args]


def _indicator(df: pd.DataFrame, name: str, fld: str, a: list) -> pd.Series:
    c = df["close"]
    if name == "SMA":
        return ta.sma(c, int(a[0]))
    if name == "EMA":
        return ta.ema(c, int(a[0]))
    if name == "WMA":
        return ta.wma(c, int(a[0]))
    if name == "RSI":
        return ta.rsi(c, int(a[0]))
    if name == "ATR":
        return ta.atr(df, int(a[0]))
    if name == "CCI":
        return ta.cci(df, int(a[0]))
    if name == "ADX":
        return ta.adx(df, int(a[0]))
    if name == "ROC":
        return 100 * (c / c.shift(int(a[0])) - 1)
    if name == "DI":
        p, m = ta.directional(df, int(a[0]))
        return p if fld == "plus" else m
    if name == "MACD":
        line, sig, hist = ta.macd(c, int(a[0]), int(a[1]), int(a[2]))
        return {"line": line, "signal": sig, "hist": hist}[fld]
    if name == "BB":
        lo, mid, hi = ta.bollinger(c, int(a[0]), float(a[1]))
        return {"upper": hi, "mid": mid, "lower": lo}[fld]
    if name == "STOCH":
        k, d = ta.stochastic(df, int(a[0]), int(a[1]))
        return k if fld == "k" else d
    if name == "HIGHEST":
        return df["high"].rolling(int(a[0]), min_periods=int(a[0])).max().shift(1)
    if name == "LOWEST":
        return df["low"].rolling(int(a[0]), min_periods=int(a[0])).min().shift(1)
    raise RuleError(name)


def _operand_series(op: Operand, df, params, cache) -> pd.Series:
    if op.kind == "num":
        v = params[op.args[0].param] if op.args else op.value
        return pd.Series(float(v), index=df.index)
    if op.kind == "price":
        s = df[op.name]
    else:
        a = _arg_values(op, params)
        k = (op.name, op.fld, tuple(a))
        if k not in cache:
            cache[k] = _indicator(df, op.name, op.fld, a)
        s = cache[k]
    return s * op.mult if op.mult != 1.0 else s


def _rule_mask(r: Rule, df, params, cache) -> np.ndarray:
    a = _operand_series(r.left, df, params, cache)
    b = _operand_series(r.right, df, params, cache)
    valid = a.notna() & b.notna()
    if r.op == "crosses above":
        m = (a > b) & (a.shift(1) <= b.shift(1)) & valid & valid.shift(1, fill_value=False)
    elif r.op == "crosses below":
        m = (a < b) & (a.shift(1) >= b.shift(1)) & valid & valid.shift(1, fill_value=False)
    else:
        m = {">": a > b, "<": a < b, ">=": a >= b, "<=": a <= b}[r.op] & valid
    return m.to_numpy(dtype=bool)


def signals(bot: Bot, df: pd.DataFrame, **params) -> pd.Series:
    p = {**bot.defaults, **params}
    cache: dict = {}
    n = len(df)
    ev = {}
    for g, spec in bot.groups.items():
        masks = [_rule_mask(r, df, p, cache) for r in spec["rules"]]
        if not masks:
            ev[g] = np.zeros(n, bool)
        elif spec["match"] == "all":
            ev[g] = np.logical_and.reduce(masks)
        else:
            ev[g] = np.logical_or.reduce(masks)
    pos = _state_machine(ev["long_entry"], ev["long_exit"], ev["short_entry"], ev["short_exit"])
    return pd.Series(pos, index=df.index)


# ------------------------------------------------------------------ storage + registry
def bots_dir() -> Path:
    d = paths.APP / "bots"
    d.mkdir(parents=True, exist_ok=True)
    return d


def bot_file(name: str) -> Path:
    return bots_dir() / f"{safe_name(name)}.yaml"


def make_strategy(bot: Bot) -> Strategy:
    fn = lambda df, **p: signals(bot, df, **p)  # noqa: E731
    s = Strategy(bot.key, fn, dict(bot.defaults), dict(bot.grid), lambda p: True,
                 bot.description or f"custom bot ({len(list(bot.operands())) // 2} rules)")
    s.cfg_overrides = dict(bot.stops)
    return s


def register(bot: Bot) -> Strategy:
    s = make_strategy(bot)
    REGISTRY[bot.key] = s
    return s


def list_saved() -> list[dict]:
    out = []
    for p in sorted(bots_dir().glob("*.yaml")):
        try:
            out.append(yaml.safe_load(p.read_text(encoding="utf-8")) or {})
        except Exception:
            pass
    return out


def register_saved() -> list[str]:
    """Load every bot in bots/ into the strategy registry (called on import, also in worker processes)."""
    names = []
    for d in list_saved():
        try:
            names.append(register(from_dict(d)).name)
        except Exception as e:
            print(f"  bot {d.get('name')!r} skipped: {e}")
    return names


def save(d: dict) -> Bot:
    bot = from_dict(d)  # validates
    clean = {"name": bot.name, "description": bot.description}
    for g in GROUPS:
        spec = d.get(g) or {}
        if isinstance(spec, list):
            spec = {"rules": spec}
        clean[g] = {"match": bot.groups[g]["match"], "rules": [r.text for r in bot.groups[g]["rules"]]}
    clean["stops"] = dict(bot.stops)
    for k in ("test_source", "test_symbol", "test_timeframe"):
        if d.get(k):
            clean[k] = d[k]
    bot_file(bot.name).write_text(yaml.safe_dump(clean, sort_keys=False, width=140), encoding="utf-8")
    register(bot)
    return bot


def delete(name: str) -> None:
    p = bot_file(name)
    if p.exists():
        p.unlink()
    REGISTRY.pop(PREFIX + safe_name(name), None)


# ------------------------------------------------------------------ MQL5 export
TF_MT5 = {"1m": "PERIOD_M1", "5m": "PERIOD_M5", "15m": "PERIOD_M15", "30m": "PERIOD_M30", "1h": "PERIOD_H1",
          "2h": "PERIOD_H2", "4h": "PERIOD_H4", "6h": "PERIOD_H6", "8h": "PERIOD_H8", "12h": "PERIOD_H12",
          "1d": "PERIOD_D1", "1w": "PERIOD_W1"}

_MQL_LIB = r"""
//--- indicator maths: identical formulas to btlab (computed on the last InpLookback closed bars)
bool ok(double x) { return x != EMPTY_VALUE && MathIsValidNumber(x); }
void Fill(double &a[], int n) { ArrayResize(a, n); ArrayInitialize(a, EMPTY_VALUE); }
void SMA(const double &x[], int p, double &o[]) {
   int n = ArraySize(x); Fill(o, n); double s = 0; int cnt = 0;
   for(int i = 0; i < n; i++) {
      if(!ok(x[i])) { s = 0; cnt = 0; continue; }
      s += x[i]; cnt++;
      if(cnt > p) { s -= x[i - p]; cnt = p; }
      if(cnt == p) o[i] = s / p;
   }
}
void EWM(const double &x[], double alpha, int minp, double &o[]) {   // pandas ewm(adjust=False)
   int n = ArraySize(x); Fill(o, n); double v = 0; int cnt = 0;
   for(int i = 0; i < n; i++) {
      if(!ok(x[i])) { if(cnt > 0 && cnt >= minp) o[i] = v; continue; }
      v = (cnt == 0) ? x[i] : alpha * x[i] + (1 - alpha) * v; cnt++;
      if(cnt >= minp) o[i] = v;
   }
}
void EMA(const double &x[], int p, double &o[]) { EWM(x, 2.0 / (p + 1.0), p, o); }
void RMA(const double &x[], int p, double &o[]) { EWM(x, 1.0 / p, p, o); }
void WMA(const double &x[], int p, double &o[]) {
   int n = ArraySize(x); Fill(o, n); double den = p * (p + 1) / 2.0;
   for(int i = p - 1; i < n; i++) {
      double s = 0; bool good = true;
      for(int j = 0; j < p; j++) { if(!ok(x[i - j])) { good = false; break; } s += x[i - j] * (p - j); }
      if(good) o[i] = s / den;
   }
}
void RSI(const double &c[], int p, double &o[]) {
   int n = ArraySize(c); double up[], dn[], au[], ad[]; Fill(up, n); Fill(dn, n); Fill(o, n);
   for(int i = 1; i < n; i++) { double d = c[i] - c[i - 1]; up[i] = MathMax(d, 0); dn[i] = MathMax(-d, 0); }
   RMA(up, p, au); RMA(dn, p, ad);
   for(int i = 0; i < n; i++) if(ok(au[i]) && ok(ad[i]) && ad[i] != 0) o[i] = 100 - 100 / (1 + au[i] / ad[i]);
}
void TR(const double &h[], const double &l[], const double &c[], double &o[]) {
   int n = ArraySize(c); Fill(o, n);
   for(int i = 0; i < n; i++) {
      double r = h[i] - l[i];
      if(i > 0) r = MathMax(r, MathMax(MathAbs(h[i] - c[i - 1]), MathAbs(l[i] - c[i - 1])));
      o[i] = r;
   }
}
void ATR(const double &h[], const double &l[], const double &c[], int p, double &o[]) { double t[]; TR(h, l, c, t); RMA(t, p, o); }
void DI(const double &h[], const double &l[], const double &c[], int p, double &plus[], double &minus[]) {
   int n = ArraySize(c); double pdm[], mdm[], t[], tr[], sp[], sm[]; Fill(pdm, n); Fill(mdm, n); Fill(plus, n); Fill(minus, n);
   for(int i = 0; i < n; i++) {
      if(i == 0) { pdm[i] = 0; mdm[i] = 0; continue; }
      double up = h[i] - h[i - 1], dn = l[i - 1] - l[i];
      pdm[i] = (up > dn && up > 0) ? up : 0; mdm[i] = (dn > up && dn > 0) ? dn : 0;
   }
   TR(h, l, c, t); RMA(t, p, tr); RMA(pdm, p, sp); RMA(mdm, p, sm);
   for(int i = 0; i < n; i++) if(ok(tr[i]) && ok(sp[i]) && ok(sm[i]) && tr[i] != 0) { plus[i] = 100 * sp[i] / tr[i]; minus[i] = 100 * sm[i] / tr[i]; }
}
void ADX(const double &h[], const double &l[], const double &c[], int p, double &o[]) {
   int n = ArraySize(c); double pl[], mi[], dx[]; DI(h, l, c, p, pl, mi); Fill(dx, n);
   for(int i = 0; i < n; i++) if(ok(pl[i]) && ok(mi[i]) && pl[i] + mi[i] != 0) dx[i] = 100 * MathAbs(pl[i] - mi[i]) / (pl[i] + mi[i]);
   RMA(dx, p, o);
}
void CCI(const double &h[], const double &l[], const double &c[], int p, double &o[]) {
   int n = ArraySize(c); double tp[]; Fill(tp, n); Fill(o, n);
   for(int i = 0; i < n; i++) tp[i] = (h[i] + l[i] + c[i]) / 3;
   for(int i = p - 1; i < n; i++) {
      double m = 0; for(int j = 0; j < p; j++) m += tp[i - j]; m /= p;
      double md = 0; for(int j = 0; j < p; j++) md += MathAbs(tp[i - j] - m); md /= p;
      if(md != 0) o[i] = (tp[i] - m) / (0.015 * md);
   }
}
void ROC(const double &c[], int p, double &o[]) {
   int n = ArraySize(c); Fill(o, n);
   for(int i = p; i < n; i++) if(c[i - p] != 0) o[i] = 100 * (c[i] / c[i - p] - 1);
}
void MACD(const double &c[], int f, int s, int sg, int which, double &o[]) {
   int n = ArraySize(c); double ef[], es[], line[], sig[]; EMA(c, f, ef); EMA(c, s, es); Fill(line, n); Fill(o, n);
   for(int i = 0; i < n; i++) if(ok(ef[i]) && ok(es[i])) line[i] = ef[i] - es[i];
   EMA(line, sg, sig);
   for(int i = 0; i < n; i++) {
      if(which == 0) o[i] = line[i];
      else if(which == 1) o[i] = sig[i];
      else if(ok(line[i]) && ok(sig[i])) o[i] = line[i] - sig[i];
   }
}
void BB(const double &c[], int p, double k, int which, double &o[]) {
   int n = ArraySize(c); double mid[]; SMA(c, p, mid); Fill(o, n);
   for(int i = p - 1; i < n; i++) {
      if(!ok(mid[i])) continue;
      double v = 0; for(int j = 0; j < p; j++) v += MathPow(c[i - j] - mid[i], 2);
      double sd = MathSqrt(v / p);
      o[i] = which == 0 ? mid[i] + k * sd : (which == 1 ? mid[i] : mid[i] - k * sd);
   }
}
void STOCH(const double &h[], const double &l[], const double &c[], int p, int d, int which, double &o[]) {
   int n = ArraySize(c); double k[]; Fill(k, n);
   for(int i = p - 1; i < n; i++) {
      double hi = h[i], lo = l[i];
      for(int j = 1; j < p; j++) { hi = MathMax(hi, h[i - j]); lo = MathMin(lo, l[i - j]); }
      if(hi - lo != 0) k[i] = 100 * (c[i] - lo) / (hi - lo);
   }
   if(which == 0) { ArrayCopy(o, k); return; }
   SMA(k, d, o);
}
void EXTREME(const double &x[], int p, bool highest, double &o[]) {   // previous p bars, current bar excluded
   int n = ArraySize(x); Fill(o, n);
   for(int i = p; i < n; i++) {
      double v = x[i - 1];
      for(int j = 2; j <= p; j++) v = highest ? MathMax(v, x[i - j]) : MathMin(v, x[i - j]);
      o[i] = v;
   }
}
"""


def _mql_operand(op: Operand, var: str, params_mql: dict) -> str:
    a = [params_mql[x.param] if x.param else repr(x.values[0]) for x in op.args]
    if op.kind == "num":
        v = params_mql[op.args[0].param] if op.args else repr(op.value)
        return f"   double {var}[]; Fill({var}, n); ArrayInitialize({var}, (double){v});\n"
    if op.kind == "price":
        src = {"close": "C", "open": "O", "high": "H", "low": "L", "volume": "V"}[op.name]
        code = f"   double {var}[]; ArrayCopy({var}, {src});\n"
    else:
        nm, f = op.name, op.fld
        i = lambda x: f"(int){x}"  # noqa: E731
        a = a + ["0"] * 3
        which = {"MACD": ["line", "signal", "hist"], "BB": ["upper", "mid", "lower"], "STOCH": ["k", "d"]}
        w = which[nm].index(f) if nm in which else 0
        calls = {
            "SMA": f"SMA(C, {i(a[0])}, {var})", "EMA": f"EMA(C, {i(a[0])}, {var})",
            "WMA": f"WMA(C, {i(a[0])}, {var})", "RSI": f"RSI(C, {i(a[0])}, {var})",
            "ATR": f"ATR(H, L, C, {i(a[0])}, {var})", "CCI": f"CCI(H, L, C, {i(a[0])}, {var})",
            "ADX": f"ADX(H, L, C, {i(a[0])}, {var})", "ROC": f"ROC(C, {i(a[0])}, {var})",
            "MACD": f"MACD(C, {i(a[0])}, {i(a[1])}, {i(a[2])}, {w}, {var})",
            "BB": f"BB(C, {i(a[0])}, {a[1]}, {w}, {var})",
            "STOCH": f"STOCH(H, L, C, {i(a[0])}, {i(a[1])}, {w}, {var})",
            "HIGHEST": f"EXTREME(H, {i(a[0])}, true, {var})", "LOWEST": f"EXTREME(L, {i(a[0])}, false, {var})",
        }
        if nm == "DI":
            code = (f"   double {var}[], {var}_x[]; "
                    + (f"DI(H, L, C, {i(a[0])}, {var}, {var}_x);\n" if f == "plus"
                       else f"DI(H, L, C, {i(a[0])}, {var}_x, {var});\n"))
        else:
            code = f"   double {var}[]; {calls[nm]};\n"
    if op.mult != 1.0:
        code += f"   for(int k = 0; k < n; k++) if(ok({var}[k])) {var}[k] *= {op.mult!r};\n"
    return code


def _mql_rule(r: Rule, a: str, b: str) -> str:
    now = f"ok({a}[t]) && ok({b}[t])"
    prev = f"ok({a}[t-1]) && ok({b}[t-1])"
    if r.op == "crosses above":
        return f"({now} && {prev} && {a}[t] > {b}[t] && {a}[t-1] <= {b}[t-1])"
    if r.op == "crosses below":
        return f"({now} && {prev} && {a}[t] < {b}[t] && {a}[t-1] >= {b}[t-1])"
    return f"({now} && {a}[t] {r.op} {b}[t])"


def export_mql5(bot: Bot, params: dict | None = None, out_dir: Path | None = None) -> Path:
    """Write <bot>.mq5: an Expert Advisor trading the same rules (signal on bar close, fill on next bar open)."""
    params = {**bot.defaults, **(params or {})}
    stops = {k: bot.stops.get(k, 0.0) for k in STOP_KEYS}
    inputs = ["input double InpLots        = 0.10;   // Lots per trade (used when InpRiskPct = 0)",
              "input double InpRiskPct     = 0.0;    // Risk % of equity to the stop (needs a stop)",
              f"input double InpSL_ATR       = {stops['sl_atr']};   // Stop-loss, ATR multiples (0 = off)",
              f"input double InpTP_ATR       = {stops['tp_atr']};   // Take-profit, ATR multiples (0 = off)",
              f"input double InpTrail_ATR    = {stops['trail_atr']};   // Trailing stop, ATR multiples (0 = off)",
              f"input double InpSL_Pct       = {stops['sl_pct'] * 100};   // Stop-loss % of price (0 = off)",
              f"input double InpTP_Pct       = {stops['tp_pct'] * 100};   // Take-profit % of price (0 = off)",
              "input int    InpATRPeriod   = 14;",
              "input bool   InpAllowShort  = true;",
              "input int    InpLookback    = 1500;   // closed bars used to compute indicators",
              f"input long   InpMagic       = {zlib.crc32(bot.name.encode()) % 900000 + 100000};"]
    params_mql = {}
    for p, v in params.items():
        nm = "Inp_" + p
        params_mql[p] = nm
        typ = "int   " if isinstance(v, (int, np.integer)) and not isinstance(v, bool) else "double"
        inputs.append(f"input {typ} {nm:<15}= {v};   // tunable parameter '{p}'")

    calc, conds, seen = [], {}, {}
    for g, spec in bot.groups.items():
        parts = []
        for r in spec["rules"]:
            vs = []
            for op in (r.left, r.right):
                k = op.text if (op.kind != "num" or op.args) else f"num{op.value}"
                if k not in seen:
                    seen[k] = f"v{len(seen)}"
                    calc.append(f"   // {op.text}\n" + _mql_operand(op, seen[k], params_mql))
                vs.append(seen[k])
            parts.append(_mql_rule(r, *vs))
        joiner = " && " if spec["match"] == "all" else " || "
        conds[g] = joiner.join(parts) if parts else "false"

    rules_doc = "\n".join(f"//   {g:<11} ({s['match']}): " + ("; ".join(r.text for r in s["rules"]) or "-")
                          for g, s in bot.groups.items())
    src = f"""//+------------------------------------------------------------------+
//| {bot.name}.mq5 - generated by btlab bot builder                    |
//| {bot.description[:64]:<64} |
//+------------------------------------------------------------------+
// Rules:
{rules_doc}
// Signals are evaluated on the last CLOSED bar and traded at the open of the next bar,
// exactly like the btlab backtest. Run it in the MT5 Strategy Tester (or from btlab's Bots page).
#property copyright "btlab"
#property version   "1.00"
#include <Trade\\Trade.mqh>
CTrade trade;

{chr(10).join(inputs)}

datetime lastBar = 0;
int      state = 0;      // desired position from the rules: 1 long, -1 short, 0 flat
int      blocked = 0;    // after a stop/target exit: wait for a new signal before re-entering
int      lastPos = 0;
{_MQL_LIB}
int CurrentPos() {{
   for(int i = PositionsTotal() - 1; i >= 0; i--) {{
      ulong tk = PositionGetTicket(i);
      if(PositionSelectByTicket(tk) && PositionGetString(POSITION_SYMBOL) == _Symbol && PositionGetInteger(POSITION_MAGIC) == InpMagic)
         return PositionGetInteger(POSITION_TYPE) == POSITION_TYPE_BUY ? 1 : -1;
   }}
   return 0;
}}

void CloseAll() {{
   for(int i = PositionsTotal() - 1; i >= 0; i--) {{
      ulong tk = PositionGetTicket(i);
      if(PositionSelectByTicket(tk) && PositionGetString(POSITION_SYMBOL) == _Symbol && PositionGetInteger(POSITION_MAGIC) == InpMagic)
         trade.PositionClose(tk);
   }}
}}

double LotsFor(double stopDist) {{
   double lots = InpLots;
   if(InpRiskPct > 0 && stopDist > 0) {{
      double tv = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_VALUE), ts = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_SIZE);
      if(tv > 0 && ts > 0) lots = AccountInfoDouble(ACCOUNT_EQUITY) * InpRiskPct / 100.0 / (stopDist / ts * tv);
   }}
   double step = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP), mn = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN),
          mx = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX);
   lots = MathFloor(lots / step) * step;
   return MathMax(mn, MathMin(mx, lots));
}}

void Open(int dir, double atr) {{
   double px = dir > 0 ? SymbolInfoDouble(_Symbol, SYMBOL_ASK) : SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double sd = 0, td = 0;
   if(InpSL_ATR > 0 && ok(atr)) sd = InpSL_ATR * atr; else if(InpSL_Pct > 0) sd = px * InpSL_Pct / 100.0;
   if(InpTP_ATR > 0 && ok(atr)) td = InpTP_ATR * atr; else if(InpTP_Pct > 0) td = px * InpTP_Pct / 100.0;
   double sl = sd > 0 ? NormalizeDouble(px - dir * sd, _Digits) : 0, tp = td > 0 ? NormalizeDouble(px + dir * td, _Digits) : 0;
   double lots = LotsFor(sd);
   if(dir > 0) trade.Buy(lots, _Symbol, 0, sl, tp, "{bot.name}"); else trade.Sell(lots, _Symbol, 0, sl, tp, "{bot.name}");
}}

void Trail(double atr, double close) {{
   if(InpTrail_ATR <= 0 || !ok(atr)) return;
   for(int i = PositionsTotal() - 1; i >= 0; i--) {{
      ulong tk = PositionGetTicket(i);
      if(!PositionSelectByTicket(tk) || PositionGetString(POSITION_SYMBOL) != _Symbol || PositionGetInteger(POSITION_MAGIC) != InpMagic) continue;
      double sl = PositionGetDouble(POSITION_SL), tp = PositionGetDouble(POSITION_TP);
      if(PositionGetInteger(POSITION_TYPE) == POSITION_TYPE_BUY) {{
         double ns = NormalizeDouble(close - InpTrail_ATR * atr, _Digits);
         if(ns > sl && ns < SymbolInfoDouble(_Symbol, SYMBOL_BID)) trade.PositionModify(tk, ns, tp);
      }} else {{
         double ns = NormalizeDouble(close + InpTrail_ATR * atr, _Digits);
         if((sl == 0 || ns < sl) && ns > SymbolInfoDouble(_Symbol, SYMBOL_ASK)) trade.PositionModify(tk, ns, tp);
      }}
   }}
}}

int OnInit() {{ trade.SetExpertMagicNumber(InpMagic); return INIT_SUCCEEDED; }}

void OnTick() {{
   datetime bar = iTime(_Symbol, _Period, 0);
   if(bar == lastBar) return;
   lastBar = bar;
   MqlRates r[];
   ArraySetAsSeries(r, false);
   int n = CopyRates(_Symbol, _Period, 1, InpLookback, r);   // closed bars only, oldest first
   if(n < 3) return;
   double O[], H[], L[], C[], V[];
   ArrayResize(O, n); ArrayResize(H, n); ArrayResize(L, n); ArrayResize(C, n); ArrayResize(V, n);
   for(int i = 0; i < n; i++) {{ O[i] = r[i].open; H[i] = r[i].high; L[i] = r[i].low; C[i] = r[i].close; V[i] = (double)r[i].tick_volume; }}
   int t = n - 1;
{''.join(calc)}
   bool le = {conds['long_entry']};
   bool lx = {conds['long_exit']};
   bool se = {conds['short_entry']};
   bool sx = {conds['short_exit']};
   if(state == 1 && lx) state = 0; else if(state == -1 && sx) state = 0;
   if(le && !se) state = 1; else if(se && !le) state = -1;
   int want = state;
   if(!InpAllowShort && want < 0) want = 0;

   double atrArr[]; ATR(H, L, C, InpATRPeriod, atrArr);
   double atr = atrArr[t];
   int cur = CurrentPos();
   if(lastPos != 0 && cur == 0) blocked = lastPos;      // closed by stop-loss / take-profit
   if(blocked != 0 && want != blocked) blocked = 0;
   if(blocked != 0) want = 0;
   if(want != cur) {{
      if(cur != 0) CloseAll();
      if(want != 0) Open(want, atr);
   }} else if(cur != 0) Trail(atr, C[t]);
   lastPos = CurrentPos();
}}
"""
    out_dir = out_dir or (bots_dir() / "mql5")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{bot.name}.mq5"
    path.write_text(src, encoding="utf-8")
    return path


register_saved()  # importing the builder makes every saved bot available as a strategy
