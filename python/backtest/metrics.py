"""バックテスト指標計算。

ペア別 + ポートフォリオレベルのパフォーマンス指標。
"""

import numpy as np
import pandas as pd


def sharpe_ratio(returns: np.ndarray, periods_per_year: float = 252) -> float:
    """年率シャープレシオ。"""
    if len(returns) < 2 or np.std(returns) == 0:
        return 0.0
    return np.mean(returns) / np.std(returns) * np.sqrt(periods_per_year)


def sortino_ratio(returns: np.ndarray, periods_per_year: float = 252) -> float:
    """年率ソルティノレシオ。"""
    if len(returns) < 2:
        return 0.0
    downside = returns[returns < 0]
    if len(downside) == 0 or np.std(downside) == 0:
        return float("inf") if np.mean(returns) > 0 else 0.0
    return np.mean(returns) / np.std(downside) * np.sqrt(periods_per_year)


def calmar_ratio(total_return_pct: float, max_dd_pct: float) -> float:
    """カルマーレシオ。"""
    if max_dd_pct == 0:
        return float("inf") if total_return_pct > 0 else 0.0
    return total_return_pct / max_dd_pct


def profit_factor(pnls: np.ndarray) -> float:
    """プロフィットファクター。"""
    wins = pnls[pnls > 0].sum()
    losses = abs(pnls[pnls <= 0].sum())
    if losses == 0:
        return float("inf") if wins > 0 else 0.0
    return wins / losses


def max_consecutive(results: np.ndarray) -> tuple[int, int]:
    """最大連勝・連敗数。"""
    max_wins = max_losses = 0
    cur_wins = cur_losses = 0
    for r in results:
        if r > 0:
            cur_wins += 1
            cur_losses = 0
            max_wins = max(max_wins, cur_wins)
        else:
            cur_losses += 1
            cur_wins = 0
            max_losses = max(max_losses, cur_losses)
    return max_wins, max_losses


def expectancy(pnls: np.ndarray) -> float:
    """1トレード当たりの期待値。"""
    if len(pnls) == 0:
        return 0.0
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]
    if len(pnls) == 0:
        return 0.0
    win_rate = len(wins) / len(pnls)
    avg_win = wins.mean() if len(wins) > 0 else 0.0
    avg_loss = abs(losses.mean()) if len(losses) > 0 else 0.0
    return win_rate * avg_win - (1 - win_rate) * avg_loss


def compute_drawdown_series(equity: np.ndarray) -> tuple[np.ndarray, float, float]:
    """ドローダウン系列、最大DD額、最大DD%を返す。"""
    peak = np.maximum.accumulate(equity)
    dd = peak - equity
    max_dd = dd.max()
    max_dd_pct = (max_dd / peak.max() * 100) if peak.max() > 0 else 0.0
    return dd, max_dd, max_dd_pct


def compute_pair_metrics(trades_df: pd.DataFrame, initial_balance: float = 10_000) -> dict:
    """シングルペアの詳細指標。"""
    if trades_df.empty:
        return {"total_trades": 0}

    pnls = trades_df["pnl_usd"].values
    pnl_pips = trades_df["pnl_pips"].values

    # エクイティ系列
    equity = initial_balance + np.cumsum(pnls)
    _, max_dd, max_dd_pct = compute_drawdown_series(equity)

    # 日次リターン
    if "close_time" in trades_df.columns:
        trades_df = trades_df.copy()
        trades_df["date"] = pd.to_datetime(trades_df["close_time"]).dt.date
        daily_pnl = trades_df.groupby("date")["pnl_usd"].sum()
        daily_returns = daily_pnl.values / initial_balance
    else:
        daily_returns = pnls / initial_balance

    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]
    max_wins, max_losses = max_consecutive(pnls)

    # 決済理由別の集計
    reason_stats = {}
    if "close_reason" in trades_df.columns:
        for reason in trades_df["close_reason"].unique():
            mask = trades_df["close_reason"] == reason
            reason_stats[reason] = {
                "count": int(mask.sum()),
                "pnl": float(trades_df.loc[mask, "pnl_usd"].sum()),
                "win_rate": float((trades_df.loc[mask, "pnl_usd"] > 0).mean()),
            }

    total_return_pct = (equity[-1] - initial_balance) / initial_balance * 100

    return {
        "total_trades": len(pnls),
        "winning_trades": len(wins),
        "losing_trades": len(losses),
        "win_rate": len(wins) / len(pnls),
        "total_pnl": float(pnls.sum()),
        "total_pnl_pips": float(pnl_pips.sum()),
        "avg_pnl": float(pnls.mean()),
        "avg_win": float(wins.mean()) if len(wins) > 0 else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) > 0 else 0.0,
        "max_win": float(wins.max()) if len(wins) > 0 else 0.0,
        "max_loss": float(losses.min()) if len(losses) > 0 else 0.0,
        "profit_factor": profit_factor(pnls),
        "expectancy": expectancy(pnls),
        "max_consecutive_wins": max_wins,
        "max_consecutive_losses": max_losses,
        "total_return_pct": total_return_pct,
        "max_drawdown_usd": float(max_dd),
        "max_drawdown_pct": float(max_dd_pct),
        "sharpe_ratio": sharpe_ratio(daily_returns),
        "sortino_ratio": sortino_ratio(daily_returns),
        "calmar_ratio": calmar_ratio(total_return_pct, max_dd_pct),
        "final_balance": float(equity[-1]),
        "close_reason_stats": reason_stats,
    }


def compute_portfolio_metrics(
    pair_trades: dict[str, pd.DataFrame],
    initial_balance: float = 10_000,
) -> dict:
    """ポートフォリオレベルの指標。"""
    all_dfs = [df for df in pair_trades.values() if not df.empty]
    if not all_dfs:
        return {"total_trades": 0}

    combined = pd.concat(all_dfs).sort_values("close_time").reset_index(drop=True)
    pnls = combined["pnl_usd"].values

    equity = initial_balance + np.cumsum(pnls)
    _, max_dd, max_dd_pct = compute_drawdown_series(equity)

    # 日次リターン
    combined_c = combined.copy()
    combined_c["date"] = pd.to_datetime(combined_c["close_time"]).dt.date
    daily_pnl = combined_c.groupby("date")["pnl_usd"].sum()
    daily_returns = daily_pnl.values / initial_balance

    total_return_pct = (equity[-1] - initial_balance) / initial_balance * 100

    # ペア別指標
    per_pair = {}
    for sym, df in pair_trades.items():
        per_pair[sym] = compute_pair_metrics(df, initial_balance)

    return {
        "portfolio": {
            "initial_balance": initial_balance,
            "final_equity": float(equity[-1]),
            "total_pnl": float(pnls.sum()),
            "total_trades": len(pnls),
            "win_rate": float((pnls > 0).mean()),
            "profit_factor": profit_factor(pnls),
            "total_return_pct": total_return_pct,
            "max_drawdown_usd": float(max_dd),
            "max_drawdown_pct": float(max_dd_pct),
            "sharpe_ratio": sharpe_ratio(daily_returns),
            "sortino_ratio": sortino_ratio(daily_returns),
            "calmar_ratio": calmar_ratio(total_return_pct, max_dd_pct),
        },
        "per_pair": per_pair,
    }
