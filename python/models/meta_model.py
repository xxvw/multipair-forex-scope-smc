"""メタモデル: 取引品質フィルタ。

Stage1のエントリーシグナルに対し、取引コンテキストから
勝率の高いトレードだけを通すフィルタとして機能。
"""

import logging
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class TradeQualityModel:
    """取引品質分類器（勝ち/負け binary）。

    Stage1のシグナル + 取引コンテキスト → quality score (0-1)。
    """

    def __init__(self, config: dict | None = None):
        config = config or {}
        self.model = lgb.LGBMClassifier(
            objective="binary",
            max_depth=config.get("max_depth", 3),
            n_estimators=config.get("n_estimators", 100),
            num_leaves=config.get("num_leaves", 7),
            min_child_samples=config.get("min_child_samples", 20),
            reg_alpha=config.get("reg_alpha", 0.5),
            reg_lambda=config.get("reg_lambda", 2.0),
            learning_rate=config.get("learning_rate", 0.05),
            subsample=0.8,
            colsample_bytree=0.8,
            verbose=-1,
        )
        self.early_stopping_rounds = config.get("early_stopping_rounds", 15)
        self.min_quality_score = config.get("min_quality_score", 0.5)
        self.feature_cols: list[str] = []
        self.is_trained = False

    def train(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        eval_X: pd.DataFrame | None = None,
        eval_y: pd.Series | None = None,
    ) -> dict:
        """学習。

        Args:
            X: コンテキスト特徴量
            y: ラベル (1=win, 0=loss)
            eval_X: 評価データ
            eval_y: 評価ラベル
        """
        self.feature_cols = list(X.columns)

        # NaN/Inf除去
        X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

        if len(X) < 30:
            logger.warning(f"Too few trades for meta model training ({len(X)})")
            return {"error": "insufficient_data", "n_samples": len(X)}

        # 評価セット
        if eval_X is not None and eval_y is not None:
            eval_X = eval_X[self.feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
            X_train, y_train = X, y
        else:
            split = int(len(X) * 0.8)
            X_train, X_val = X.iloc[:split], X.iloc[split:]
            y_train, y_val = y.iloc[:split], y.iloc[split:]
            eval_X, eval_y = X_val, y_val

        callbacks = [lgb.log_evaluation(0)]
        if self.early_stopping_rounds > 0:
            callbacks.append(lgb.early_stopping(self.early_stopping_rounds, verbose=False))

        self.model.fit(
            X_train, y_train,
            eval_set=[(eval_X, eval_y)],
            callbacks=callbacks,
        )
        self.is_trained = True

        # 評価
        y_pred = self.model.predict(eval_X)
        y_proba = self.model.predict_proba(eval_X)[:, 1]

        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        acc = accuracy_score(eval_y, y_pred)
        prec = precision_score(eval_y, y_pred, zero_division=0)
        rec = recall_score(eval_y, y_pred, zero_division=0)
        f1 = f1_score(eval_y, y_pred, zero_division=0)

        logger.info(f"Meta model: acc={acc:.3f}, prec={prec:.3f}, rec={rec:.3f}, f1={f1:.3f}")

        return {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "val_size": len(eval_y),
            "win_rate_val": float(eval_y.mean()),
        }

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """品質スコアを予測。

        Returns:
            quality_scores: 0-1の品質スコア（1=高品質トレード）
        """
        if not self.is_trained:
            return np.full(len(X), 0.5)

        cols = [c for c in self.feature_cols if c in X.columns]
        missing = [c for c in self.feature_cols if c not in X.columns]
        X_pred = X[cols].copy()
        for c in missing:
            X_pred[c] = 0
        X_pred = X_pred[self.feature_cols]
        X_pred = X_pred.replace([np.inf, -np.inf], np.nan).fillna(0)

        return self.model.predict_proba(X_pred)[:, 1]

    def predict_single(self, context: dict) -> float:
        """単一トレードの品質スコアを予測（ライブ推論用）。"""
        if not self.is_trained:
            return 0.5
        df = pd.DataFrame([context])
        scores = self.predict(df)
        return float(scores[0])

    @property
    def feature_importances(self) -> pd.Series | None:
        if not self.is_trained:
            return None
        return pd.Series(
            self.model.feature_importances_,
            index=self.feature_cols,
        ).sort_values(ascending=False)

    def save(self, path: str | Path):
        joblib.dump({
            "model": self.model,
            "feature_cols": self.feature_cols,
            "min_quality_score": self.min_quality_score,
        }, path)
        logger.info(f"Saved meta model to {path}")

    def load(self, path: str | Path):
        data = joblib.load(path)
        self.model = data["model"]
        self.feature_cols = data["feature_cols"]
        self.min_quality_score = data.get("min_quality_score", 0.5)
        self.is_trained = True
