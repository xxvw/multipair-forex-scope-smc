"""Stage 3: メタモデル（取引品質フィルタ）学習。

Stage2で収集したコンテキスト付き取引データを使い、
勝ちトレードと負けトレードを分類するメタモデルをWalk-Forwardで学習。
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from python.models.meta_model import TradeQualityModel

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent.parent / "data"
MODELS_DIR = DATA_DIR / "models"

# メタモデルのコンテキスト特徴量（ラベル・メタ情報を除く）
CONTEXT_FEATURES = [
    "s1_confidence", "s1_direction",
    "style_scalp", "style_daytrading", "style_swing",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    "session_asian", "session_london", "session_newyork",
    "atr_percentile", "bb_width",
    "recent_return_5", "recent_return_15",
    "recent_range_5", "recent_range_15",
    "consecutive_wins", "consecutive_losses",
    "cumulative_pnl", "current_drawdown_pct",
    "daily_trade_count",
]


class Stage3Trainer:
    """Stage 3 メタモデル学習オーケストレータ。"""

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        self.results: list[dict] = []

    def run(
        self,
        trade_context: pd.DataFrame | None = None,
        n_folds: int = 3,
    ) -> dict:
        """Walk-Forwardでメタモデル学習。

        Args:
            trade_context: Stage2のコンテキスト付きトレードDF。Noneなら保存済みをロード。
            n_folds: Walk-Forwardのフォールド数

        Returns:
            学習結果サマリー
        """
        if trade_context is None:
            trade_context = self._load_trade_context()

        if trade_context is None or trade_context.empty:
            logger.error("Stage 3: no trade context data available")
            return {"error": "no_data"}

        logger.info(f"=== Stage 3: Meta-Model Training ===")
        logger.info(f"  Total trades: {len(trade_context)}")
        logger.info(f"  Win rate: {trade_context['win'].mean():.1%}")

        # 使用する特徴量
        feature_cols = [c for c in CONTEXT_FEATURES if c in trade_context.columns]
        missing = [c for c in CONTEXT_FEATURES if c not in trade_context.columns]
        if missing:
            logger.warning(f"  Missing features: {missing}")

        X = trade_context[feature_cols]
        y = trade_context["win"]

        if len(X) < 50:
            logger.warning(f"Stage 3: too few trades ({len(X)}) for walk-forward. Training on all data.")
            return self._train_single(X, y, trade_context)

        # Walk-Forward（時系列分割）
        return self._walk_forward_train(X, y, trade_context, n_folds)

    def _walk_forward_train(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        trade_context: pd.DataFrame,
        n_folds: int,
    ) -> dict:
        """Walk-Forward学習。"""
        n = len(X)
        fold_size = n // (n_folds + 1)

        logger.info(f"  Walk-Forward: {n_folds} folds, ~{fold_size} trades per fold")

        self.results = []
        oos_predictions = []
        final_model = None

        for fold in range(n_folds):
            # Expanding window
            train_end = fold_size * (fold + 1)
            val_start = train_end
            val_end = min(train_end + fold_size, n)

            if val_start >= n:
                break

            X_train = X.iloc[:train_end]
            y_train = y.iloc[:train_end]
            X_val = X.iloc[val_start:val_end]
            y_val = y.iloc[val_start:val_end]

            if len(X_train) < 30 or len(X_val) < 10:
                logger.debug(f"  fold {fold}: skip (train={len(X_train)}, val={len(X_val)})")
                continue

            model = TradeQualityModel(self.config.get("meta_model", {}))
            result = model.train(X_train, y_train, X_val, y_val)

            result["fold"] = fold
            result["train_size"] = len(X_train)
            result["val_size"] = len(X_val)
            self.results.append(result)

            # OOS予測
            scores = model.predict(X_val)
            oos_predictions.extend(scores.tolist())

            final_model = model
            logger.info(f"  fold {fold}: train={len(X_train)}, val={len(X_val)}, "
                        f"acc={result.get('accuracy', 0):.3f}, prec={result.get('precision', 0):.3f}")

        if final_model is None:
            logger.warning("Stage 3: no valid folds, training on all data")
            return self._train_single(X, y, trade_context)

        # 最終モデルを保存
        model_path = MODELS_DIR / "meta_model_latest.joblib"
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        final_model.save(model_path)

        # 結果集約
        accs = [r.get("accuracy", 0) for r in self.results]
        precs = [r.get("precision", 0) for r in self.results]
        f1s = [r.get("f1", 0) for r in self.results]

        summary = {
            "n_folds": len(self.results),
            "avg_accuracy": float(np.mean(accs)) if accs else 0,
            "avg_precision": float(np.mean(precs)) if precs else 0,
            "avg_f1": float(np.mean(f1s)) if f1s else 0,
            "total_trades": len(X),
            "fold_results": self.results,
        }

        logger.info(f"\nStage 3 Summary:")
        logger.info(f"  Avg Accuracy: {summary['avg_accuracy']:.3f}")
        logger.info(f"  Avg Precision: {summary['avg_precision']:.3f}")
        logger.info(f"  Avg F1: {summary['avg_f1']:.3f}")

        # 特徴量重要度
        imp = final_model.feature_importances
        if imp is not None:
            logger.info(f"  Top features: {dict(imp.head(10))}")

        return summary

    def _train_single(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        trade_context: pd.DataFrame,
    ) -> dict:
        """全データで1回学習（フォールバック）。"""
        model = TradeQualityModel(self.config.get("meta_model", {}))
        result = model.train(X, y)

        model_path = MODELS_DIR / "meta_model_latest.joblib"
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model.save(model_path)

        return {
            "n_folds": 0,
            "single_train": True,
            "total_trades": len(X),
            **result,
        }

    def _load_trade_context(self) -> pd.DataFrame | None:
        """保存済みのStage2トレードコンテキストをロード。"""
        path = DATA_DIR / "stage2_trades" / "all_trade_context.parquet"
        if not path.exists():
            logger.error(f"Stage 2 trade context not found: {path}")
            return None
        df = pd.read_parquet(path)
        logger.info(f"Loaded {len(df)} trades from {path}")
        return df
