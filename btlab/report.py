"""Self-contained HTML reports (plotly)."""
from __future__ import annotations

import html
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import drawdown_series, monthly_returns

MAX_POINTS = 20_000


def _thin(s: pd.Series) -> pd.Series:
    if len(s) <= MAX_POINTS:
        return s
    step = int(np.ceil(len(s) / MAX_POINTS))
    return s.iloc[::step]


def _table(d: dict | pd.DataFrame, cls="kv") -> str:
    if isinstance(d, dict):
        rows = "".join(f"<tr><th>{html.escape(str(k))}</th><td>{html.escape(str(v))}</td></tr>" for k, v in d.items())
        return f'<table class="{cls}">{rows}</table>'
    return d.to_html(classes=cls, border=0, index=False, float_format=lambda x: f"{x:,.2f}")


def build(result, title: str, out_path: str | Path, price: pd.DataFrame | None = None,
          mc: dict | None = None, wf: dict | None = None, grid: pd.DataFrame | None = None,
          extra_html: str = "") -> Path:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    eq, bench = _thin(result.equity), _thin(result.benchmark)
    dd = _thin(drawdown_series(result.equity) * 100)
    bdd = _thin(drawdown_series(result.benchmark) * 100)

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.04,
                        subplot_titles=("Equity (log scale)", "Drawdown %"))
    fig.add_trace(go.Scattergl(x=eq.index, y=eq, name="Strategy", line=dict(color="#2563eb", width=1.6)), 1, 1)
    fig.add_trace(go.Scattergl(x=bench.index, y=bench, name="Buy & hold", line=dict(color="#9ca3af", width=1.2)), 1, 1)
    fig.add_trace(go.Scattergl(x=dd.index, y=dd, name="Strategy DD", fill="tozeroy",
                               line=dict(color="#dc2626", width=1)), 2, 1)
    fig.add_trace(go.Scattergl(x=bdd.index, y=bdd, name="Buy & hold DD", line=dict(color="#9ca3af", width=1)), 2, 1)
    fig.update_yaxes(type="log", row=1, col=1)
    fig.update_layout(height=640, margin=dict(l=50, r=20, t=40, b=30), template="plotly_white",
                      legend=dict(orientation="h", y=1.06))
    parts = [fig.to_html(full_html=False, include_plotlyjs=True)]

    if price is not None and len(result.trades) and len(price) <= 200_000:
        p = _thin(price["close"])
        f2 = go.Figure(go.Scattergl(x=p.index, y=p, name="close", line=dict(color="#374151", width=1)))
        t = result.trades.tail(2000)
        longs, shorts = t[t.side == "long"], t[t.side == "short"]
        f2.add_trace(go.Scattergl(x=longs.entry_time, y=longs.entry_price, mode="markers", name="long entry",
                                  marker=dict(symbol="triangle-up", color="#16a34a", size=7)))
        f2.add_trace(go.Scattergl(x=shorts.entry_time, y=shorts.entry_price, mode="markers", name="short entry",
                                  marker=dict(symbol="triangle-down", color="#dc2626", size=7)))
        f2.add_trace(go.Scattergl(x=t.exit_time, y=t.exit_price, mode="markers", name="exit",
                                  marker=dict(symbol="x", color="#111827", size=5)))
        f2.update_layout(title="Price & trades (last 2000 trades)", height=420, template="plotly_white",
                         margin=dict(l=50, r=20, t=40, b=30), yaxis_type="log")
        parts.append(f2.to_html(full_html=False, include_plotlyjs=False))

    mr = monthly_returns(result.equity)
    if len(mr):
        names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        months = [names[m - 1] if isinstance(m, (int, np.integer)) else str(m) for m in mr.columns]
        text = np.where(mr.isna().to_numpy(), "", mr.round(1).astype(str).to_numpy())
        f3 = go.Figure(go.Heatmap(z=mr.to_numpy(), x=months, y=[str(y) for y in mr.index], colorscale="RdYlGn",
                                  zmid=0, text=text, texttemplate="%{text}",
                                  hovertemplate="%{y}-%{x}: %{z:.2f}%<extra></extra>"))
        f3.update_layout(title="Monthly returns %", height=max(260, 28 * len(mr) + 100), template="plotly_white",
                         margin=dict(l=50, r=20, t=40, b=30), yaxis_autorange="reversed")
        parts.append(f3.to_html(full_html=False, include_plotlyjs=False))

    if mc and "_finals" in mc:
        f4 = make_subplots(rows=1, cols=2, subplot_titles=("Final return % across simulations",
                                                           "Max drawdown % across simulations"))
        f4.add_trace(go.Histogram(x=mc["_finals"] * 100, nbinsx=60, marker_color="#2563eb", name="return"), 1, 1)
        f4.add_trace(go.Histogram(x=mc["_mdds"] * 100, nbinsx=60, marker_color="#dc2626", name="drawdown"), 1, 2)
        f4.update_layout(height=340, template="plotly_white", showlegend=False, margin=dict(l=50, r=20, t=40, b=30))
        parts.append(f4.to_html(full_html=False, include_plotlyjs=False))

    sections = [f"<h2>Statistics</h2>{_table(result.stats)}",
                f"<h2>Parameters</h2>{_table(result.params or {'-': '-'})}",
                f"<h2>Engine settings</h2>{_table(result.config.to_dict())}"]
    if wf:
        sections.append(f"<h2>Walk-forward folds</h2><p>Walk-forward efficiency (OOS CAGR / IS CAGR): "
                        f"<b>{wf['wf_efficiency']:.2f}</b> - above ~0.5 suggests the edge survives on unseen data."
                        f"</p>{_table(wf['folds'])}")
    if mc and "_finals" in mc:
        sections.append(f"<h2>Monte Carlo ({mc['sims']} sims, {mc['method']})</h2>"
                        f"{_table({k: v for k, v in mc.items() if not k.startswith('_')})}")
    if grid is not None:
        sections.append(f"<h2>Top parameter sets (in-sample)</h2>{_table(grid.head(25))}")
    if len(result.trades):
        sections.append(f"<h2>Last 200 trades</h2>{_table(result.trades.tail(200).iloc[::-1])}")

    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{font-family:system-ui,-apple-system,Segoe UI,sans-serif;max-width:1300px;margin:24px auto;padding:0 16px;color:#111827}}
h1{{font-size:22px}} h2{{font-size:17px;margin-top:28px;border-bottom:1px solid #e5e7eb;padding-bottom:4px}}
table{{border-collapse:collapse;font-size:12.5px;margin:6px 0}} th,td{{padding:3px 10px;border-bottom:1px solid #f1f5f9;text-align:right}}
table.kv th{{text-align:left;color:#4b5563;font-weight:500}} .grid{{display:grid;grid-template-columns:1fr 1fr 1fr;gap:18px}}
@media(max-width:900px){{.grid{{grid-template-columns:1fr}}}}</style></head><body>
<h1>{html.escape(title)}</h1>{''.join(parts[:1])}<div class="grid">{''.join(f"<div>{x}</div>" for x in sections[:3])}</div>
{extra_html}{''.join(parts[1:])}{''.join(sections[3:])}</body></html>"""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out
