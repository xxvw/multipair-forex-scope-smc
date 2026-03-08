"""トレード診断・分析。

レジーム別/セッション別/曜日別のパフォーマンス分析。
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def analyze_by_session(trades_df: pd.DataFrame) -> pd.DataFrame:
    """セッション別パフォーマンス。"""
    if trades_df.empty:
        return pd.DataFrame()

    df = trades_df.copy()
    df["entry_hour"] = pd.to_datetime(df["entry_time"]).dt.hour

    def classify_session(hour: int) -> str:
        if 0 <= hour < 7:
            return "Asian"
        elif 7 <= hour < 13:
            return "London"
        elif 13 <= hour < 22:
            return "NY"
        else:
            return "Late"

    df["session"] = df["entry_hour"].apply(classify_session)
    return _group_stats(df, "session")


def analyze_by_weekday(trades_df: pd.DataFrame) -> pd.DataFrame:
    """曜日別パフォーマンス。"""
    if trades_df.empty:
        return pd.DataFrame()

    df = trades_df.copy()
    df["weekday"] = pd.to_datetime(df["entry_time"]).dt.day_name()
    return _group_stats(df, "weekday")


def analyze_by_direction(trades_df: pd.DataFrame) -> pd.DataFrame:
    """方向別パフォーマンス。"""
    if trades_df.empty:
        return pd.DataFrame()

    df = trades_df.copy()
    df["dir_label"] = df["direction"].map({1: "Long", -1: "Short"})
    return _group_stats(df, "dir_label")


def analyze_by_close_reason(trades_df: pd.DataFrame) -> pd.DataFrame:
    """決済理由別パフォーマンス。"""
    if trades_df.empty:
        return pd.DataFrame()
    return _group_stats(trades_df, "close_reason")


def analyze_mfe_mae(trades_df: pd.DataFrame) -> dict:
    """MFE/MAE分析。

    勝ちトレードのMAE分布 → SLが適切か
    負けトレードのMFE分布 → TPが早すぎないか
    """
    if trades_df.empty or "mfe" not in trades_df.columns:
        return {}

    wins = trades_df[trades_df["pnl_usd"] > 0]
    losses = trades_df[trades_df["pnl_usd"] <= 0]

    result = {}
    if not wins.empty:
        result["winning_mae"] = {
            "mean": float(wins["mae"].mean()),
            "median": float(wins["mae"].median()),
            "p75": float(wins["mae"].quantile(0.75)),
            "p95": float(wins["mae"].quantile(0.95)),
        }
        result["winning_mfe"] = {
            "mean": float(wins["mfe"].mean()),
            "median": float(wins["mfe"].median()),
        }

    if not losses.empty:
        result["losing_mfe"] = {
            "mean": float(losses["mfe"].mean()),
            "median": float(losses["mfe"].median()),
            "p75": float(losses["mfe"].quantile(0.75)),
            "p95": float(losses["mfe"].quantile(0.95)),
        }
        result["losing_mae"] = {
            "mean": float(losses["mae"].mean()),
            "median": float(losses["mae"].median()),
        }

    return result


def analyze_holding_time(trades_df: pd.DataFrame) -> dict:
    """保有時間の分析。"""
    if trades_df.empty:
        return {}

    df = trades_df.copy()
    df["entry_time"] = pd.to_datetime(df["entry_time"])
    df["close_time"] = pd.to_datetime(df["close_time"])
    df["hold_minutes"] = (df["close_time"] - df["entry_time"]).dt.total_seconds() / 60

    wins = df[df["pnl_usd"] > 0]
    losses = df[df["pnl_usd"] <= 0]

    return {
        "all": {
            "mean_min": float(df["hold_minutes"].mean()),
            "median_min": float(df["hold_minutes"].median()),
            "max_min": float(df["hold_minutes"].max()),
        },
        "winners": {
            "mean_min": float(wins["hold_minutes"].mean()) if not wins.empty else 0,
            "median_min": float(wins["hold_minutes"].median()) if not wins.empty else 0,
        },
        "losers": {
            "mean_min": float(losses["hold_minutes"].mean()) if not losses.empty else 0,
            "median_min": float(losses["hold_minutes"].median()) if not losses.empty else 0,
        },
    }


def full_diagnostics(
    trades_df: pd.DataFrame,
    symbol: str = "",
) -> dict:
    """全診断を実行。"""
    logger.info(f"Running diagnostics for {symbol or 'portfolio'}...")
    return {
        "symbol": symbol,
        "by_session": analyze_by_session(trades_df).to_dict("index"),
        "by_weekday": analyze_by_weekday(trades_df).to_dict("index"),
        "by_direction": analyze_by_direction(trades_df).to_dict("index"),
        "by_close_reason": analyze_by_close_reason(trades_df).to_dict("index"),
        "mfe_mae": analyze_mfe_mae(trades_df),
        "holding_time": analyze_holding_time(trades_df),
    }


def _group_stats(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """グループ別の基本統計。"""
    stats = df.groupby(group_col).agg(
        trades=("pnl_usd", "count"),
        total_pnl=("pnl_usd", "sum"),
        avg_pnl=("pnl_usd", "mean"),
        win_rate=("pnl_usd", lambda x: (x > 0).mean()),
        avg_pips=("pnl_pips", "mean"),
    ).round(4)
    return stats
