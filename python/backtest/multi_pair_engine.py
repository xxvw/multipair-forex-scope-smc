"""マルチペア バックテストオーケストレータ。

全ペアの個別バックテストを実行し、ポートフォリオレベルで集計。
"""

import logging

import numpy as np
import pandas as pd

from python.backtest.pair_engine import PairBacktestEngine
from python.config_loader import load_pair_config
from python.strategy.meta_strategy import MetaStrategy
from python.models.model_registry import ModelRegistry

logger = logging.getLogger(__name__)


class MultiPairBacktestEngine:
    """マルチペア バックテスト。"""

    def __init__(self, pairs: list[str], initial_balance: float = 10_000):
        self.pairs = pairs
        self.initial_balance = initial_balance
        self.pair_results: dict[str, dict] = {}
        self.pair_trades: dict[str, pd.DataFrame] = {}
        self.pair_equity: dict[str, list] = {}

    def run(
        self,
        all_features: dict[str, pd.DataFrame],
        all_m1: dict[str, pd.DataFrame],
        all_m15: dict[str, pd.DataFrame] | None = None,
        registry: ModelRegistry | None = None,
        use_meta_filter: bool = False,
    ) -> dict:
        """全ペアのバックテスト実行。

        Args:
            all_features: {"EURUSD": features_df, ...}
            all_m1: {"EURUSD": m1_df, ...}（SL/TP計算に使用）
            all_m15: {"EURUSD": m15_df, ...}（レジーム分類に使用）
            registry: モデルレジストリ
            use_meta_filter: メタモデルフィルタを使用するか
        """
        registry = registry or ModelRegistry()

        # メタモデルロード
        meta_model = None
        if use_meta_filter:
            meta_model = registry.get_meta_model()
            if meta_model.is_trained:
                logger.info(f"Meta filter enabled (min_quality={meta_model.min_quality_score})")
            else:
                logger.info("Meta filter requested but no model available, disabled")
                meta_model = None

        # スタイル別SL/TP倍率
        STYLE_MULTIPLIERS = {
            "scalp": {"sl": 1.0, "tp": 1.5},
            "daytrading": {"sl": 1.5, "tp": 2.0},
            "swing": {"sl": 2.5, "tp": 4.0},
        }

        for symbol in self.pairs:
            if symbol not in all_features:
                logger.warning(f"{symbol}: no features data, skipping")
                continue

            logger.info(f"=== Backtesting {symbol} ===")
            features_df = all_features[symbol]
            m15_df = all_m15.get(symbol) if all_m15 else None

            config = load_pair_config(symbol)
            pip_size = config.get("instrument", {}).get("pip_size", 0.0001)

            # シグナル生成（ATRベース3スタイル選択）
            strategy = MetaStrategy(symbol, registry)
            signals = strategy.generate_signals(features_df, m15_df, pip_size=pip_size)

            # メタフィルタ適用
            if meta_model is not None:
                filtered = self._apply_meta_filter(
                    signals, features_df, meta_model, pip_size,
                )
                n_before = (signals["direction"] != 0).sum()
                n_after = (filtered["direction"] != 0).sum()
                logger.info(f"  Meta filter: {n_before} → {n_after} signals ({n_before - n_after} filtered)")
                signals = filtered

            # SL/TP計算（スタイル別倍率を適用）
            sl_model = registry.get_sl_model(symbol)
            base_sl_pips = sl_model.predict(features_df)

            sl_pips = np.copy(base_sl_pips)
            tp_pips = np.copy(base_sl_pips)
            for style, mults in STYLE_MULTIPLIERS.items():
                mask = (signals["style"] == style).values
                if mask.any():
                    sl_pips[mask] = base_sl_pips[mask] * mults["sl"]
                    tp_pips[mask] = base_sl_pips[mask] * mults["tp"]

            # initial_balanceをconfigに反映
            if "risk" not in config:
                config["risk"] = {}
            config["risk"]["initial_balance"] = self.initial_balance

            # バックテスト実行
            engine = PairBacktestEngine(symbol, config)
            trades_df = engine.run(
                features_df,
                signals["direction"].values.astype(np.int32),
                signals["confidence"].values.astype(np.float64),
                sl_pips,
                tp_pips,
            )

            summary = engine.get_summary()
            self.pair_results[symbol] = summary
            self.pair_trades[symbol] = trades_df
            self.pair_equity[symbol] = engine.equity_curve

            logger.info(f"  {symbol}: {summary.get('total_trades', 0)} trades, "
                       f"PnL: ${summary.get('total_pnl', 0):.2f}, "
                       f"WR: {summary.get('win_rate', 0):.1%}, "
                       f"DD: {summary.get('max_drawdown_pct', 0):.1f}%, "
                       f"Spread(avg/min/max): {summary.get('spread_avg', 0):.2f}/{summary.get('spread_min', 0):.2f}/{summary.get('spread_max', 0):.2f} pips")

        return self.get_portfolio_summary()

    def get_portfolio_summary(self) -> dict:
        """ポートフォリオレベルの集計。"""
        if not self.pair_results:
            return {"total_trades": 0}

        total_trades = sum(r.get("total_trades", 0) for r in self.pair_results.values())
        total_pnl = sum(r.get("total_pnl", 0) for r in self.pair_results.values())
        total_wins = sum(r.get("winning_trades", 0) for r in self.pair_results.values())

        # ポートフォリオエクイティカーブ（全ペアのPnLを時系列結合）
        all_trades = []
        for sym, tdf in self.pair_trades.items():
            if not tdf.empty:
                all_trades.append(tdf)

        if all_trades:
            combined = pd.concat(all_trades).sort_values("close_time")
            cum_pnl = combined["pnl_usd"].cumsum()
            portfolio_equity = self.initial_balance + cum_pnl
            peak = portfolio_equity.cummax()
            drawdown = peak - portfolio_equity
            max_dd = drawdown.max()
            max_dd_pct = (max_dd / peak.max() * 100) if peak.max() > 0 else 0
        else:
            max_dd = 0.0
            max_dd_pct = 0.0

        return {
            "portfolio": {
                "initial_balance": self.initial_balance,
                "final_equity": self.initial_balance + total_pnl,
                "total_pnl": total_pnl,
                "total_trades": total_trades,
                "win_rate": total_wins / total_trades if total_trades > 0 else 0,
                "max_drawdown_usd": max_dd,
                "max_drawdown_pct": max_dd_pct,
            },
            "per_pair": self.pair_results,
        }

    def _apply_meta_filter(
        self,
        signals: pd.DataFrame,
        features_df: pd.DataFrame,
        meta_model,
        pip_size: float,
    ) -> pd.DataFrame:
        """メタモデルフィルタを適用。低品質シグナルをdirection=0に。"""
        from python.strategy.meta_strategy import compute_rolling_atr_pips

        result = signals.copy()
        signal_mask = result["direction"] != 0
        if not signal_mask.any():
            return result

        signal_indices = result.index[signal_mask]
        atr_pips = compute_rolling_atr_pips(features_df, pip_size)
        atr_mean = atr_pips.mean()
        atr_std = max(atr_pips.std(), 0.001)

        # コンテキスト特徴量をバッチ構築
        contexts = []
        for ts in signal_indices:
            sig = result.loc[ts]
            hour = ts.hour
            dow = ts.dayofweek
            style = sig["style"]
            current_atr = atr_pips.get(ts, atr_mean)

            ctx = {
                "s1_confidence": sig["confidence"],
                "s1_direction": sig["direction"],
                "style_scalp": 1 if style == "scalp" else 0,
                "style_daytrading": 1 if style == "daytrading" else 0,
                "style_swing": 1 if style == "swing" else 0,
                "hour_sin": np.sin(2 * np.pi * hour / 24),
                "hour_cos": np.cos(2 * np.pi * hour / 24),
                "dow_sin": np.sin(2 * np.pi * dow / 5),
                "dow_cos": np.cos(2 * np.pi * dow / 5),
                "session_asian": 1 if hour < 8 else 0,
                "session_london": 1 if 8 <= hour < 16 else 0,
                "session_newyork": 1 if hour >= 16 else 0,
                "atr_percentile": (current_atr - atr_mean) / atr_std if not np.isnan(current_atr) else 0,
                "bb_width": 0,
                "recent_return_5": 0,
                "recent_return_15": 0,
                "recent_range_5": 0,
                "recent_range_15": 0,
                "consecutive_wins": 0,
                "consecutive_losses": 0,
                "cumulative_pnl": 0,
                "current_drawdown_pct": 0,
                "daily_trade_count": 0,
            }

            # features_dfから追加情報取得
            if ts in features_df.index:
                row = features_df.loc[ts]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[0]
                ctx["bb_width"] = row.get("bb_width_20", 0)
                ctx["recent_return_5"] = row.get("return_5", 0)
                ctx["recent_return_15"] = row.get("return_15", 0)
                ctx["recent_range_5"] = row.get("range_5", 0)
                ctx["recent_range_15"] = row.get("range_15", 0)

            contexts.append(ctx)

        ctx_df = pd.DataFrame(contexts, index=signal_indices)
        quality_scores = meta_model.predict(ctx_df)

        # 閾値以下のシグナルを除去
        low_quality = quality_scores < meta_model.min_quality_score
        result.loc[signal_indices[low_quality], "direction"] = 0

        return result

    def get_all_trades(self) -> pd.DataFrame:
        """全ペアのトレードを結合。"""
        dfs = [df for df in self.pair_trades.values() if not df.empty]
        if not dfs:
            return pd.DataFrame()
        return pd.concat(dfs).sort_values("close_time").reset_index(drop=True)
