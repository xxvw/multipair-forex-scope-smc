"""過学習検証: In-Sample vs Out-of-Sample 比較レポート。"""

import logging

import numpy as np
import pandas as pd

from python.backtest.metrics import (
    compute_pair_metrics,
    compute_portfolio_metrics,
    profit_factor,
    sharpe_ratio,
)

logger = logging.getLogger(__name__)


def compare_is_oos(
    is_trades: dict[str, pd.DataFrame],
    oos_trades: dict[str, pd.DataFrame],
    initial_balance: float,
    train_end_date: str,
) -> dict:
    """IS vs OOS のメトリクスを比較してレポートを生成。

    Returns:
        比較結果の辞書
    """
    is_metrics = compute_portfolio_metrics(is_trades, initial_balance)
    oos_metrics = compute_portfolio_metrics(oos_trades, initial_balance)

    is_port = is_metrics.get("portfolio", {})
    oos_port = oos_metrics.get("portfolio", {})

    # 劣化率の計算
    def degradation(is_val, oos_val):
        if is_val == 0:
            return 0.0
        return (is_val - oos_val) / abs(is_val) * 100

    comparison = {
        "train_end_date": train_end_date,
        "in_sample": is_port,
        "out_of_sample": oos_port,
        "degradation": {},
    }

    # 主要指標の劣化率
    for key in ["win_rate", "sharpe_ratio", "profit_factor", "total_return_pct"]:
        is_val = is_port.get(key, 0)
        oos_val = oos_port.get(key, 0)
        comparison["degradation"][key] = degradation(is_val, oos_val)

    # ペア別比較
    per_pair = {}
    all_symbols = set(list(is_metrics.get("per_pair", {}).keys()) +
                      list(oos_metrics.get("per_pair", {}).keys()))
    for sym in sorted(all_symbols):
        is_pair = is_metrics.get("per_pair", {}).get(sym, {})
        oos_pair = oos_metrics.get("per_pair", {}).get(sym, {})
        per_pair[sym] = {
            "is": {
                "trades": is_pair.get("total_trades", 0),
                "win_rate": is_pair.get("win_rate", 0),
                "sharpe": is_pair.get("sharpe_ratio", 0),
                "pf": is_pair.get("profit_factor", 0),
                "pnl": is_pair.get("total_pnl", 0),
            },
            "oos": {
                "trades": oos_pair.get("total_trades", 0),
                "win_rate": oos_pair.get("win_rate", 0),
                "sharpe": oos_pair.get("sharpe_ratio", 0),
                "pf": oos_pair.get("profit_factor", 0),
                "pnl": oos_pair.get("total_pnl", 0),
            },
        }
    comparison["per_pair"] = per_pair

    # 過学習判定
    comparison["verdict"] = _judge_overfitting(is_port, oos_port)

    return comparison


def _judge_overfitting(is_port: dict, oos_port: dict) -> dict:
    """過学習の度合いを判定。"""
    issues = []
    severity = "OK"

    is_wr = is_port.get("win_rate", 0)
    oos_wr = oos_port.get("win_rate", 0)
    is_sharpe = is_port.get("sharpe_ratio", 0)
    oos_sharpe = oos_port.get("sharpe_ratio", 0)
    is_pf = is_port.get("profit_factor", 0)
    oos_pf = oos_port.get("profit_factor", 0)
    oos_trades = oos_port.get("total_trades", 0)

    # WR劣化 > 10pt
    if is_wr - oos_wr > 0.10:
        issues.append(f"Win rate dropped {(is_wr - oos_wr)*100:.1f}pp (IS={is_wr:.1%} → OOS={oos_wr:.1%})")
        severity = "WARNING"

    # Sharpe劣化 > 50%
    if is_sharpe > 0 and oos_sharpe / is_sharpe < 0.5:
        issues.append(f"Sharpe dropped {(1 - oos_sharpe/is_sharpe)*100:.0f}% (IS={is_sharpe:.2f} → OOS={oos_sharpe:.2f})")
        severity = "WARNING"

    # PF < 1.0 (OOS)
    if oos_pf < 1.0 and oos_trades > 10:
        issues.append(f"OOS profit factor below 1.0 ({oos_pf:.2f})")
        severity = "OVERFITTING"

    # OOS Sharpe < 0
    if oos_sharpe < 0 and oos_trades > 10:
        issues.append(f"OOS Sharpe negative ({oos_sharpe:.2f})")
        severity = "OVERFITTING"

    # OOS WR < 50%
    if oos_wr < 0.50 and oos_trades > 10:
        issues.append(f"OOS win rate below 50% ({oos_wr:.1%})")
        severity = "OVERFITTING"

    # IS Sharpe > 5 は非現実的
    if is_sharpe > 5.0:
        issues.append(f"IS Sharpe suspiciously high ({is_sharpe:.2f}) — likely overfitting")
        if severity != "OVERFITTING":
            severity = "WARNING"

    # OOS取引数が少なすぎ
    if oos_trades < 10:
        issues.append(f"Too few OOS trades ({oos_trades}) for reliable evaluation")
        severity = "INSUFFICIENT_DATA"

    if not issues:
        issues.append("OOS performance is consistent with IS — no clear sign of overfitting")

    return {
        "severity": severity,
        "issues": issues,
    }


def print_validation_report(comparison: dict):
    """検証レポートをログ出力。"""
    is_p = comparison["in_sample"]
    oos_p = comparison["out_of_sample"]
    verdict = comparison["verdict"]

    logger.info("\n" + "=" * 70)
    logger.info("   OVERFITTING VALIDATION REPORT")
    logger.info(f"   Train cutoff: {comparison['train_end_date']}")
    logger.info("=" * 70)

    # ポートフォリオ比較テーブル
    header = f"{'Metric':<25} {'In-Sample':>12} {'Out-of-Sample':>14} {'Degradation':>12}"
    logger.info(header)
    logger.info("-" * 70)

    rows = [
        ("Trades", "total_trades", "{:.0f}", False),
        ("Win Rate", "win_rate", "{:.1%}", True),
        ("Sharpe Ratio", "sharpe_ratio", "{:.2f}", True),
        ("Sortino Ratio", "sortino_ratio", "{:.2f}", True),
        ("Profit Factor", "profit_factor", "{:.2f}", True),
        ("Total PnL ($)", "total_pnl", "{:.2f}", True),
        ("Total Return (%)", "total_return_pct", "{:.1f}", True),
        ("Max Drawdown (%)", "max_drawdown_pct", "{:.1f}", False),
    ]

    for label, key, fmt, show_deg in rows:
        is_val = is_p.get(key, 0)
        oos_val = oos_p.get(key, 0)
        is_str = fmt.format(is_val)
        oos_str = fmt.format(oos_val)
        if show_deg and is_val != 0:
            deg = (is_val - oos_val) / abs(is_val) * 100
            deg_str = f"{deg:+.0f}%"
        else:
            deg_str = ""
        logger.info(f"{label:<25} {is_str:>12} {oos_str:>14} {deg_str:>12}")

    # ペア別
    logger.info("\n--- Per Pair ---")
    per_pair = comparison.get("per_pair", {})
    for sym, data in per_pair.items():
        is_d = data["is"]
        oos_d = data["oos"]
        logger.info(f"  {sym}: IS({is_d['trades']}t, WR={is_d['win_rate']:.1%}, PF={is_d['pf']:.2f}) "
                    f"→ OOS({oos_d['trades']}t, WR={oos_d['win_rate']:.1%}, PF={oos_d['pf']:.2f})")

    # 判定
    logger.info(f"\n{'=' * 70}")
    sev = verdict["severity"]
    icon = {"OK": "[OK]", "WARNING": "[WARN]", "OVERFITTING": "[NG]", "INSUFFICIENT_DATA": "[?]"}.get(sev, "[?]")
    logger.info(f"  VERDICT: {icon} {sev}")
    for issue in verdict["issues"]:
        logger.info(f"    - {issue}")
    logger.info("=" * 70)
