"""Stage 2: バックテスト + 取引コンテキスト収集。

Stage1のOOS予測でバックテストを実行し、
各トレードにコンテキスト特徴量を付与してStage3のメタモデル学習データとする。
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from python.backtest.pair_engine import PairBacktestEngine
from python.config_loader import load_pair_config
from python.models.model_registry import ModelRegistry
from python.strategy.meta_strategy import compute_rolling_atr_pips

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent.parent / "data"

# セッション定義 (UTC)
SESSION_HOURS = {
    "asian": range(0, 8),       # 00:00-08:00 UTC
    "london": range(8, 16),     # 08:00-16:00 UTC
    "newyork": range(13, 22),   # 13:00-22:00 UTC (overlap with london 13-16)
}


def get_session(hour: int) -> str:
    """UTC時刻からセッションを判定。"""
    if hour in SESSION_HOURS["newyork"] and hour >= 16:
        return "newyork"
    if hour in SESSION_HOURS["london"]:
        return "london"
    if hour in SESSION_HOURS["asian"]:
        return "asian"
    return "off_hours"


def compute_trade_context(
    trades_df: pd.DataFrame,
    features_df: pd.DataFrame,
    signals_df: pd.DataFrame,
    pip_size: float,
) -> pd.DataFrame:
    """各トレードにコンテキスト特徴量を付与。

    Args:
        trades_df: バックテスト結果のトレードDF
        features_df: M1特徴量データ
        signals_df: シグナルDF (direction, confidence, style)
        pip_size: ピップサイズ

    Returns:
        コンテキスト付きトレードDF
    """
    if trades_df.empty:
        return pd.DataFrame()

    trades = trades_df.copy()
    n_trades = len(trades)

    # ATR計算（M15リサンプル済み、M1にffill）
    atr_pips = compute_rolling_atr_pips(features_df, pip_size)
    atr_mean = atr_pips.mean()
    atr_std = atr_pips.std()

    context_rows = []

    # 連勝/連敗カウンタ
    consecutive_wins = 0
    consecutive_losses = 0
    cumulative_pnl = 0.0
    peak_equity = 0.0
    daily_counts: dict[str, int] = {}

    for i in range(n_trades):
        row = trades.iloc[i]
        entry_time = row["entry_time"]
        ctx = {}

        # --- Stage1出力 ---
        if entry_time in signals_df.index:
            sig = signals_df.loc[entry_time]
            if isinstance(sig, pd.DataFrame):
                sig = sig.iloc[0]
            ctx["s1_confidence"] = sig.get("confidence", 0.5)
            ctx["s1_direction"] = sig.get("direction", 0)
            style = sig.get("style", "daytrading")
        else:
            # 最近接のシグナルを検索
            idx = signals_df.index.get_indexer([entry_time], method="ffill")[0]
            if idx >= 0:
                sig = signals_df.iloc[idx]
                ctx["s1_confidence"] = sig.get("confidence", 0.5)
                ctx["s1_direction"] = sig.get("direction", 0)
                style = sig.get("style", "daytrading")
            else:
                ctx["s1_confidence"] = 0.5
                ctx["s1_direction"] = 0
                style = "daytrading"

        # スタイルone-hot
        ctx["style_scalp"] = 1 if style == "scalp" else 0
        ctx["style_daytrading"] = 1 if style == "daytrading" else 0
        ctx["style_swing"] = 1 if style == "swing" else 0

        # --- 時間特徴量 ---
        if isinstance(entry_time, pd.Timestamp):
            hour = entry_time.hour
            dow = entry_time.dayofweek
        else:
            entry_time = pd.Timestamp(entry_time)
            hour = entry_time.hour
            dow = entry_time.dayofweek

        ctx["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        ctx["hour_cos"] = np.cos(2 * np.pi * hour / 24)
        ctx["dow_sin"] = np.sin(2 * np.pi * dow / 5)
        ctx["dow_cos"] = np.cos(2 * np.pi * dow / 5)

        session = get_session(hour)
        ctx["session_asian"] = 1 if session == "asian" else 0
        ctx["session_london"] = 1 if session == "london" else 0
        ctx["session_newyork"] = 1 if session == "newyork" else 0

        # --- 市場状態 ---
        if entry_time in atr_pips.index:
            current_atr = atr_pips.loc[entry_time]
        else:
            idx = atr_pips.index.get_indexer([entry_time], method="ffill")[0]
            current_atr = atr_pips.iloc[idx] if idx >= 0 else atr_mean

        ctx["atr_percentile"] = (current_atr - atr_mean) / max(atr_std, 0.001) if not np.isnan(current_atr) else 0

        # features_dfから市場状態を取得
        if entry_time in features_df.index:
            feat_row = features_df.loc[entry_time]
            if isinstance(feat_row, pd.DataFrame):
                feat_row = feat_row.iloc[0]
        else:
            idx = features_df.index.get_indexer([entry_time], method="ffill")[0]
            feat_row = features_df.iloc[idx] if idx >= 0 else None

        if feat_row is not None:
            ctx["bb_width"] = feat_row.get("bb_width_20", 0)
            # 直近リターン
            ctx["recent_return_5"] = feat_row.get("return_5", 0)
            ctx["recent_return_15"] = feat_row.get("return_15", 0)
            ctx["recent_range_5"] = feat_row.get("range_5", 0)
            ctx["recent_range_15"] = feat_row.get("range_15", 0)
        else:
            ctx["bb_width"] = 0
            ctx["recent_return_5"] = 0
            ctx["recent_return_15"] = 0
            ctx["recent_range_5"] = 0
            ctx["recent_range_15"] = 0

        # --- 取引状態（前のトレードから計算） ---
        ctx["consecutive_wins"] = consecutive_wins
        ctx["consecutive_losses"] = consecutive_losses
        ctx["cumulative_pnl"] = cumulative_pnl

        # ドローダウン
        peak_equity = max(peak_equity, cumulative_pnl)
        drawdown = peak_equity - cumulative_pnl
        ctx["current_drawdown_pct"] = (drawdown / max(peak_equity, 1.0)) * 100 if peak_equity > 0 else 0

        # 当日取引数
        day_key = str(entry_time.date())
        daily_counts[day_key] = daily_counts.get(day_key, 0) + 1
        ctx["daily_trade_count"] = daily_counts[day_key]

        # --- ラベル ---
        ctx["win"] = 1 if row["pnl_usd"] > 0 else 0
        ctx["pnl_usd"] = row["pnl_usd"]
        ctx["pnl_pips"] = row["pnl_pips"]
        ctx["entry_time"] = entry_time
        ctx["symbol"] = row.get("symbol", "")

        context_rows.append(ctx)

        # 状態更新（次のトレード用）
        if row["pnl_usd"] > 0:
            consecutive_wins += 1
            consecutive_losses = 0
        else:
            consecutive_losses += 1
            consecutive_wins = 0
        cumulative_pnl += row["pnl_usd"]

    return pd.DataFrame(context_rows)


class Stage2Collector:
    """Stage 2: バックテスト + コンテキスト収集オーケストレータ。"""

    def __init__(self, pairs: list[str], initial_balance: float = 1000):
        self.pairs = pairs
        self.initial_balance = initial_balance

    def run(
        self,
        all_features: dict[str, pd.DataFrame],
        all_m1: dict[str, pd.DataFrame],
        registry: ModelRegistry | None = None,
    ) -> pd.DataFrame:
        """全ペアでバックテスト実行 + コンテキスト収集。

        Returns:
            全ペア統合のコンテキスト付きトレードDF
        """
        registry = registry or ModelRegistry()
        all_context = []

        # スタイル別SL/TP倍率
        style_multipliers = {
            "scalp": {"sl": 1.0, "tp": 1.5},
            "daytrading": {"sl": 1.5, "tp": 2.0},
            "swing": {"sl": 2.5, "tp": 4.0},
        }

        for symbol in self.pairs:
            if symbol not in all_features:
                continue

            logger.info(f"Stage 2: {symbol} - backtest + context collection")
            features_df = all_features[symbol]
            config = load_pair_config(symbol)
            pip_size = config.get("instrument", {}).get("pip_size", 0.0001)

            # シグナル生成
            from python.strategy.meta_strategy import MetaStrategy
            strategy = MetaStrategy(symbol, registry)
            signals = strategy.generate_signals(features_df, pip_size=pip_size)

            # SL/TP計算（スタイル別）
            sl_model = registry.get_sl_model(symbol)
            base_sl_pips = sl_model.predict(features_df)

            sl_pips = np.copy(base_sl_pips)
            tp_pips = np.copy(base_sl_pips)
            for style, mults in style_multipliers.items():
                mask = (signals["style"] == style).values
                if mask.any():
                    sl_pips[mask] = base_sl_pips[mask] * mults["sl"]
                    tp_pips[mask] = base_sl_pips[mask] * mults["tp"]

            # バックテスト
            if "risk" not in config:
                config["risk"] = {}
            config["risk"]["initial_balance"] = self.initial_balance

            engine = PairBacktestEngine(symbol, config)
            trades_df = engine.run(
                features_df,
                signals["direction"].values.astype(np.int32),
                signals["confidence"].values.astype(np.float64),
                sl_pips, tp_pips,
            )

            if trades_df.empty:
                logger.info(f"  {symbol}: no trades")
                continue

            # コンテキスト付与
            ctx_df = compute_trade_context(trades_df, features_df, signals, pip_size)
            if not ctx_df.empty:
                all_context.append(ctx_df)
                logger.info(f"  {symbol}: {len(ctx_df)} trades with context "
                            f"(WR={ctx_df['win'].mean():.1%})")

        if not all_context:
            logger.warning("Stage 2: no trades collected across all pairs")
            return pd.DataFrame()

        combined = pd.concat(all_context, ignore_index=True)
        combined = combined.sort_values("entry_time").reset_index(drop=True)

        # 保存
        output_dir = DATA_DIR / "stage2_trades"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "all_trade_context.parquet"
        combined.to_parquet(output_path)
        logger.info(f"Stage 2: saved {len(combined)} trades to {output_path}")
        logger.info(f"  Overall WR: {combined['win'].mean():.1%}, "
                     f"Features: {len([c for c in combined.columns if c not in ('win', 'pnl_usd', 'pnl_pips', 'entry_time', 'symbol')])} context features")

        return combined
