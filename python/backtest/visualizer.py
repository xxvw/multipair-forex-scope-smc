"""バックテスト結果のビジュアライゼーション。

マルチペアエクイティカーブ、ドローダウン、トレード分布等をHTML出力。
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False
    logger.warning("plotly not installed. Visualization disabled.")


def plot_equity_curves(
    pair_equity: dict[str, list[tuple]],
    portfolio_equity: list[tuple] | None = None,
    initial_balance: float = 10_000,
    title: str = "Equity Curves",
) -> "go.Figure | None":
    """マルチペア + ポートフォリオのエクイティカーブ。"""
    if not HAS_PLOTLY:
        return None

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=("Equity", "Drawdown %"),
        row_heights=[0.7, 0.3],
    )

    colors = ["#2196F3", "#FF9800", "#4CAF50", "#E91E63", "#9C27B0", "#00BCD4"]

    for i, (symbol, eq_data) in enumerate(pair_equity.items()):
        if not eq_data:
            continue
        times = [t[0] for t in eq_data]
        values = [t[1] for t in eq_data]
        color = colors[i % len(colors)]

        fig.add_trace(
            go.Scatter(x=times, y=values, name=symbol, line=dict(color=color, width=1)),
            row=1, col=1,
        )

        # ドローダウン
        eq_arr = np.array(values)
        peak = np.maximum.accumulate(eq_arr)
        dd_pct = (peak - eq_arr) / peak * 100
        fig.add_trace(
            go.Scatter(x=times, y=-dd_pct, name=f"{symbol} DD", fill="tozeroy",
                       line=dict(color=color, width=0.5), opacity=0.3, showlegend=False),
            row=2, col=1,
        )

    # ポートフォリオ
    if portfolio_equity:
        times = [t[0] for t in portfolio_equity]
        values = [t[1] for t in portfolio_equity]
        fig.add_trace(
            go.Scatter(x=times, y=values, name="Portfolio",
                       line=dict(color="white", width=2.5, dash="dot")),
            row=1, col=1,
        )

    fig.add_hline(y=initial_balance, line_dash="dash", line_color="gray",
                  opacity=0.5, row=1, col=1)

    fig.update_layout(
        title=title,
        template="plotly_dark",
        height=700,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    fig.update_yaxes(title_text="Equity ($)", row=1, col=1)
    fig.update_yaxes(title_text="DD %", row=2, col=1)

    return fig


def plot_trade_distribution(
    trades_df: pd.DataFrame,
    title: str = "Trade PnL Distribution",
) -> "go.Figure | None":
    """トレードPnLの分布。"""
    if not HAS_PLOTLY or trades_df.empty:
        return None

    fig = make_subplots(rows=1, cols=2, subplot_titles=("PnL (USD)", "PnL (Pips)"))

    fig.add_trace(
        go.Histogram(x=trades_df["pnl_usd"], nbinsx=50, name="USD",
                     marker_color="#2196F3"),
        row=1, col=1,
    )
    fig.add_trace(
        go.Histogram(x=trades_df["pnl_pips"], nbinsx=50, name="Pips",
                     marker_color="#FF9800"),
        row=1, col=2,
    )

    fig.update_layout(title=title, template="plotly_dark", height=400, showlegend=False)
    return fig


def plot_monthly_returns(
    trades_df: pd.DataFrame,
    initial_balance: float = 10_000,
    title: str = "Monthly Returns",
) -> "go.Figure | None":
    """月次リターンヒートマップ。"""
    if not HAS_PLOTLY or trades_df.empty:
        return None

    df = trades_df.copy()
    df["close_time"] = pd.to_datetime(df["close_time"])
    df["year"] = df["close_time"].dt.year
    df["month"] = df["close_time"].dt.month

    monthly = df.groupby(["year", "month"])["pnl_usd"].sum().unstack(fill_value=0)
    monthly_pct = monthly / initial_balance * 100

    fig = go.Figure(data=go.Heatmap(
        z=monthly_pct.values,
        x=[f"{m:02d}" for m in monthly_pct.columns],
        y=[str(y) for y in monthly_pct.index],
        colorscale=[[0, "#E91E63"], [0.5, "#1a1a2e"], [1, "#4CAF50"]],
        zmid=0,
        text=np.round(monthly_pct.values, 1),
        texttemplate="%{text}%",
        colorbar=dict(title="Return %"),
    ))

    fig.update_layout(title=title, template="plotly_dark", height=300)
    return fig


def _resample_ohlc(m1_df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """M1データを指定周期にリサンプル。"""
    return m1_df.resample(rule).agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
    }).dropna()


TF_RULES = {
    "M1": "1min",
    "M5": "5min",
    "M15": "15min",
    "H1": "1h",
    "H4": "4h",
    "D1": "1D",
}


def generate_trade_chart_html(
    m1_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    symbol: str,
    output_path: str | Path,
):
    """タイムフレーム切替 + 期間切替UIつきトレードチャートをHTML出力。

    - M1/M5/M15: 月単位で分割して格納。選択月のみ描画。
    - H1/H4/D1: 全期間格納（データ量が少ないため）。
    - トレード/PnLは全期間保持し、JS側で表示期間をフィルタ。
    """
    if not HAS_PLOTLY or trades_df.empty:
        logger.warning(f"No trades or plotly missing for {symbol}")
        return

    import json

    output_path = Path(output_path)

    tdf = trades_df.copy()
    tdf["entry_time"] = pd.to_datetime(tdf["entry_time"])
    tdf["close_time"] = pd.to_datetime(tdf["close_time"])

    # --- 月リスト ---
    months = sorted(m1_df.resample("MS").first().index)
    month_keys = [m.strftime("%Y-%m") for m in months]

    # --- 分割TF (M5/M15): 月ごとに格納 (M1は除外=重すぎる) ---
    chunked_tf = {}  # {"M5": {"2024-03": {x,open,high,low,close}, ...}, ...}
    for tf_name in ["M5", "M15"]:
        rule = TF_RULES[tf_name]
        chunked_tf[tf_name] = {}
        for mk, month_start in zip(month_keys, months):
            month_end = month_start + pd.offsets.MonthEnd(1) + pd.Timedelta(days=1)
            chunk = m1_df[(m1_df.index >= month_start) & (m1_df.index < month_end)]
            if chunk.empty:
                continue
            ohlc = _resample_ohlc(chunk, rule)
            chunked_tf[tf_name][mk] = {
                "x": [t.isoformat() for t in ohlc.index],
                "open": ohlc["open"].round(6).tolist(),
                "high": ohlc["high"].round(6).tolist(),
                "low": ohlc["low"].round(6).tolist(),
                "close": ohlc["close"].round(6).tolist(),
            }

    # --- 全期間TF (H1/H4/D1) ---
    full_tf = {}
    for tf_name in ["H1", "H4", "D1"]:
        rule = TF_RULES[tf_name]
        ohlc = _resample_ohlc(m1_df, rule)
        full_tf[tf_name] = {
            "x": [t.isoformat() for t in ohlc.index],
            "open": ohlc["open"].round(6).tolist(),
            "high": ohlc["high"].round(6).tolist(),
            "low": ohlc["low"].round(6).tolist(),
            "close": ohlc["close"].round(6).tolist(),
        }

    # --- トレードデータ ---
    def _trades_json(sub: pd.DataFrame) -> dict:
        return {
            "entry_x": [t.isoformat() for t in sub["entry_time"]],
            "entry_y": sub["entry_price"].tolist(),
            "exit_x": [t.isoformat() for t in sub["close_time"]],
            "exit_y": sub["close_price"].tolist(),
            "pnl": sub["pnl_usd"].tolist(),
            "text": [f"PnL: ${p:.2f}  Pips: {pp:.1f}  {r}"
                     for p, pp, r in zip(sub["pnl_usd"], sub["pnl_pips"], sub["close_reason"])],
        }

    all_trades_json = {
        "buy_win":  _trades_json(tdf[(tdf["direction"] == 1) & (tdf["pnl_usd"] > 0)]),
        "buy_loss": _trades_json(tdf[(tdf["direction"] == 1) & (tdf["pnl_usd"] <= 0)]),
        "sell_win":  _trades_json(tdf[(tdf["direction"] == -1) & (tdf["pnl_usd"] > 0)]),
        "sell_loss": _trades_json(tdf[(tdf["direction"] == -1) & (tdf["pnl_usd"] <= 0)]),
    }

    # 累積PnL（全期間）
    tdf_sorted = tdf.sort_values("close_time")
    cum_pnl = tdf_sorted["pnl_usd"].cumsum()
    pnl_json = {
        "x": [t.isoformat() for t in tdf_sorted["close_time"]],
        "y": cum_pnl.tolist(),
    }

    # 接続線（全件）
    lines_json = []
    for _, t in tdf.iterrows():
        lines_json.append({
            "x0": t["entry_time"].isoformat(),
            "x1": t["close_time"].isoformat(),
            "y0": float(t["entry_price"]),
            "y1": float(t["close_price"]),
            "win": bool(t["pnl_usd"] > 0),
        })

    # 統計
    n_wins = len(tdf[tdf["pnl_usd"] > 0])
    n_losses = len(tdf[tdf["pnl_usd"] <= 0])
    total_pnl = tdf["pnl_usd"].sum()
    win_sum = tdf[tdf["pnl_usd"] > 0]["pnl_usd"].sum()
    loss_sum = abs(tdf[tdf["pnl_usd"] <= 0]["pnl_usd"].sum())
    wr = n_wins / len(tdf) if len(tdf) > 0 else 0
    pf = win_sum / max(loss_sum, 0.01)

    default_month = month_keys[-1] if month_keys else ""

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>{symbol} Trade Chart</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
body {{ background: #0d1117; color: #c9d1d9; font-family: monospace; margin: 0; padding: 10px; }}
.controls {{ padding: 6px 12px; display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }}
.controls label {{ color: #8b949e; }}
.tf-btn, .nav-btn {{
    background: #21262d; color: #c9d1d9; border: 1px solid #30363d;
    padding: 5px 12px; cursor: pointer; font-family: monospace; font-size: 13px;
}}
.tf-btn:hover, .nav-btn:hover {{ background: #30363d; }}
.tf-btn.active {{ background: #1f6feb; border-color: #1f6feb; color: #fff; }}
.sep {{ border-left: 1px solid #30363d; height: 24px; }}
select {{
    background: #21262d; color: #c9d1d9; border: 1px solid #30363d;
    padding: 5px 8px; font-family: monospace; font-size: 13px;
}}
.toggle {{ margin-left: 4px; }}
.toggle input {{ margin-right: 3px; }}
#chart {{ width: 100%; }}
.stats {{
    display: flex; gap: 16px; padding: 4px 12px; font-size: 12px; color: #8b949e;
}}
.stats .win {{ color: #00BCD4; }} .stats .loss {{ color: #FF6FF2; }}
#periodStats {{ color: #58a6ff; }}
</style>
</head>
<body>
<div class="controls">
    <label>TF:</label>
    <button class="tf-btn" onclick="switchTF('M5')">M5</button>
    <button class="tf-btn active" onclick="switchTF('M15')">M15</button>
    <button class="tf-btn" onclick="switchTF('H1')">H1</button>
    <button class="tf-btn" onclick="switchTF('H4')">H4</button>
    <button class="tf-btn" onclick="switchTF('D1')">D1</button>
    <span class="sep"></span>
    <label>Period:</label>
    <button class="nav-btn" onclick="prevMonth()">&lt;</button>
    <select id="monthSelect" onchange="onMonthChange()"></select>
    <button class="nav-btn" onclick="nextMonth()">&gt;</button>
    <span class="sep"></span>
    <span class="toggle">
        <input type="checkbox" id="showLines" onchange="render()">
        <label for="showLines">Lines</label>
    </span>
    <span class="toggle">
        <input type="checkbox" id="showExits" checked onchange="render()">
        <label for="showExits">Exits</label>
    </span>
</div>
<div class="stats">
    <span>Total: {len(tdf)}</span>
    <span class="win">Win: {n_wins}</span>
    <span class="loss">Loss: {n_losses}</span>
    <span>WR: {wr:.1%}</span>
    <span>PnL: ${total_pnl:.2f}</span>
    <span>PF: {pf:.2f}</span>
    <span id="periodStats"></span>
</div>
<div id="chart"></div>

<script>
const CHUNKED = {json.dumps(chunked_tf)};
const FULL = {json.dumps(full_tf)};
const TRADES = {json.dumps(all_trades_json)};
const PNL = {json.dumps(pnl_json)};
const LINES = {json.dumps(lines_json)};
const MONTHS = {json.dumps(month_keys)};
const CHUNKED_TFS = new Set(['M5','M15']);

let currentTF = 'M15';
let currentMonth = '{default_month}';

// month selector
const sel = document.getElementById('monthSelect');
MONTHS.forEach(m => {{
    const o = document.createElement('option');
    o.value = m; o.textContent = m;
    sel.appendChild(o);
}});
sel.value = currentMonth;

function onMonthChange() {{ currentMonth = sel.value; render(); }}
function prevMonth() {{
    const i = MONTHS.indexOf(currentMonth);
    if (i > 0) {{ currentMonth = MONTHS[i-1]; sel.value = currentMonth; render(); }}
}}
function nextMonth() {{
    const i = MONTHS.indexOf(currentMonth);
    if (i < MONTHS.length-1) {{ currentMonth = MONTHS[i+1]; sel.value = currentMonth; render(); }}
}}
function switchTF(tf) {{
    currentTF = tf;
    document.querySelectorAll('.tf-btn').forEach(b => b.classList.remove('active'));
    event.target.classList.add('active');
    render();
}}

function getOHLC() {{
    if (CHUNKED_TFS.has(currentTF)) {{
        const chunk = (CHUNKED[currentTF] || {{}})[currentMonth];
        return chunk || {{x:[],open:[],high:[],low:[],close:[]}};
    }}
    return FULL[currentTF] || {{x:[],open:[],high:[],low:[],close:[]}};
}}

// period range for filtering trades/lines
function getPeriodRange() {{
    if (CHUNKED_TFS.has(currentTF)) {{
        const start = currentMonth + '-01T00:00:00';
        const parts = currentMonth.split('-');
        let y = parseInt(parts[0]), m = parseInt(parts[1]) + 1;
        if (m > 12) {{ m = 1; y++; }}
        const end = y + '-' + String(m).padStart(2,'0') + '-01T00:00:00';
        return [start, end];
    }}
    return [null, null];
}}

function filterByPeriod(xs, ys, texts) {{
    const [start, end] = getPeriodRange();
    if (!start) return {{x: xs, y: ys, text: texts}};
    const fx=[], fy=[], ft=[];
    for (let i=0; i<xs.length; i++) {{
        if (xs[i] >= start && xs[i] < end) {{ fx.push(xs[i]); fy.push(ys[i]); if(texts) ft.push(texts[i]); }}
    }}
    return {{x: fx, y: fy, text: ft}};
}}

function render() {{
    const d = getOHLC();
    const showLn = document.getElementById('showLines').checked;
    const showEx = document.getElementById('showExits').checked;
    const traces = [];

    traces.push({{
        type:'candlestick', x:d.x, open:d.open, high:d.high, low:d.low, close:d.close,
        increasing:{{line:{{color:'#26a69a'}}}}, decreasing:{{line:{{color:'#ef5350'}}}},
        name:'Price', xaxis:'x', yaxis:'y',
    }});

    const groups = [
        ['buy_win',  'triangle-up',   '#00BCD4', 'Buy Win'],
        ['buy_loss', 'triangle-up',   '#FF6FF2', 'Buy Loss'],
        ['sell_win', 'triangle-down', '#00BCD4', 'Sell Win'],
        ['sell_loss','triangle-down', '#FF6FF2', 'Sell Loss'],
    ];

    let periodWins = 0, periodLosses = 0, periodPnl = 0;

    for (const [key, sym, color, name] of groups) {{
        const t = TRADES[key];
        const f = filterByPeriod(t.entry_x, t.entry_y, t.text);
        traces.push({{
            type:'scatter', mode:'markers', x:f.x, y:f.y,
            marker:{{symbol:sym, size:10, color:color, line:{{width:1, color:'#fff'}}}},
            text:f.text, hoverinfo:'text+x', name:name, xaxis:'x', yaxis:'y',
        }});
        // count
        const fp = filterByPeriod(t.entry_x, t.pnl, null);
        fp.y.forEach(p => {{ if(p>0) periodWins++; else periodLosses++; periodPnl+=p; }});

        if (showEx) {{
            const fe = filterByPeriod(t.exit_x, t.exit_y, null);
            traces.push({{
                type:'scatter', mode:'markers', x:fe.x, y:fe.y,
                marker:{{symbol:'x', size:7, color:color}},
                showlegend:false, hoverinfo:'skip', xaxis:'x', yaxis:'y',
            }});
        }}
    }}

    // period stats
    const ps = document.getElementById('periodStats');
    const [start, end] = getPeriodRange();
    if (start) {{
        const total = periodWins + periodLosses;
        const pwr = total > 0 ? (periodWins/total*100).toFixed(1) : '0.0';
        ps.textContent = `[${{currentMonth}}] ${{total}} trades, WR ${{pwr}}%, PnL $${{periodPnl.toFixed(2)}}`;
    }} else {{
        ps.textContent = '';
    }}

    if (showLn) {{
        const [s, e] = getPeriodRange();
        for (const ln of LINES) {{
            if (s && (ln.x0 < s || ln.x0 >= e)) continue;
            traces.push({{
                type:'scatter', mode:'lines',
                x:[ln.x0, ln.x1], y:[ln.y0, ln.y1],
                line:{{color: ln.win ? 'rgba(0,188,212,0.4)' : 'rgba(255,111,242,0.4)', width:0.8, dash:'dot'}},
                showlegend:false, hoverinfo:'skip', xaxis:'x', yaxis:'y',
            }});
        }}
    }}

    // PnL subplot — filter by period
    const pf = filterByPeriod(PNL.x, PNL.y, null);
    traces.push({{
        type:'scatter', x:pf.x, y:pf.y,
        line:{{color:'#2196F3', width:1.5}},
        fill:'tozeroy', fillcolor:'rgba(33,150,243,0.1)',
        name:'Cum PnL', xaxis:'x2', yaxis:'y2',
    }});

    const layout = {{
        template:'plotly_dark', paper_bgcolor:'#0d1117', plot_bgcolor:'#0d1117',
        height: Math.max(700, window.innerHeight - 100),
        margin:{{l:60, r:20, t:30, b:40}},
        xaxis:{{domain:[0,1], rangeslider:{{visible:false}}, anchor:'y'}},
        yaxis:{{domain:[0.28,1], title:'Price', anchor:'x'}},
        xaxis2:{{domain:[0,1], anchor:'y2', matches:'x'}},
        yaxis2:{{domain:[0,0.22], title:'PnL ($)', anchor:'x2'}},
        legend:{{orientation:'h', y:1.02, yanchor:'bottom'}},
    }};
    Plotly.react('chart', traces, layout, {{responsive: true}});
}}

render();
</script>
</body>
</html>"""

    output_path.write_text(html, encoding="utf-8")
    logger.info(f"Trade chart saved to {output_path}")


def generate_html_report(
    pair_equity: dict[str, list[tuple]],
    pair_trades: dict[str, pd.DataFrame],
    metrics: dict,
    output_path: str | Path = "backtest_report.html",
    initial_balance: float = 10_000,
):
    """バックテスト結果をHTML形式で出力。"""
    if not HAS_PLOTLY:
        logger.error("plotly required for HTML report generation")
        return

    output_path = Path(output_path)

    # 全トレード結合
    all_trades_list = [df for df in pair_trades.values() if not df.empty]
    all_trades = pd.concat(all_trades_list).sort_values("close_time") if all_trades_list else pd.DataFrame()

    # ポートフォリオエクイティ計算
    portfolio_equity = None
    if not all_trades.empty:
        cum_pnl = all_trades["pnl_usd"].cumsum()
        portfolio_equity = list(zip(
            all_trades["close_time"].values,
            (initial_balance + cum_pnl).values,
        ))

    # 各チャート生成
    fig_equity = plot_equity_curves(pair_equity, portfolio_equity, initial_balance)
    fig_dist = plot_trade_distribution(all_trades)
    fig_monthly = plot_monthly_returns(all_trades, initial_balance)

    # メトリクス表
    port_metrics = metrics.get("portfolio", {})
    metrics_html = "<table class='metrics'>"
    metrics_html += "<tr><th>Metric</th><th>Value</th></tr>"
    for key, val in port_metrics.items():
        if isinstance(val, float):
            metrics_html += f"<tr><td>{key}</td><td>{val:.4f}</td></tr>"
        else:
            metrics_html += f"<tr><td>{key}</td><td>{val}</td></tr>"
    metrics_html += "</table>"

    # ペア別サマリー
    per_pair = metrics.get("per_pair", {})
    pair_table = "<table class='metrics'>"
    pair_table += "<tr><th>Pair</th><th>Trades</th><th>Win%</th><th>PnL</th><th>PF</th><th>Sharpe</th><th>MaxDD%</th></tr>"
    for sym, pm in per_pair.items():
        if isinstance(pm, dict) and pm.get("total_trades", 0) > 0:
            pair_table += (
                f"<tr><td>{sym}</td>"
                f"<td>{pm.get('total_trades', 0)}</td>"
                f"<td>{pm.get('win_rate', 0):.1%}</td>"
                f"<td>${pm.get('total_pnl', 0):.2f}</td>"
                f"<td>{pm.get('profit_factor', 0):.2f}</td>"
                f"<td>{pm.get('sharpe_ratio', 0):.2f}</td>"
                f"<td>{pm.get('max_drawdown_pct', 0):.1f}%</td></tr>"
            )
    pair_table += "</table>"

    # HTML組み立て
    charts_html = ""
    for fig in [fig_equity, fig_dist, fig_monthly]:
        if fig:
            charts_html += fig.to_html(full_html=False, include_plotlyjs=False)

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>FX MultiStyle Backtest Report</title>
<script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
<style>
body {{ background: #0d1117; color: #c9d1d9; font-family: monospace; padding: 20px; }}
h1, h2 {{ color: #58a6ff; }}
.metrics {{ border-collapse: collapse; margin: 10px 0; }}
.metrics th, .metrics td {{ border: 1px solid #30363d; padding: 6px 12px; text-align: right; }}
.metrics th {{ background: #161b22; color: #58a6ff; }}
.metrics tr:nth-child(even) {{ background: #161b22; }}
</style>
</head>
<body>
<h1>FX MultiStyle Backtest Report</h1>
<h2>Portfolio Summary</h2>
{metrics_html}
<h2>Per-Pair Summary</h2>
{pair_table}
{charts_html}
</body>
</html>"""

    output_path.write_text(html, encoding="utf-8")
    logger.info(f"Report saved to {output_path}")
