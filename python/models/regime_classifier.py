"""マーケットレジーム分類器。

M15バーデータから市場状態を3クラスに分類:
- 0: Trending（トレンド）
- 1: Ranging（レンジ）
- 2: Volatile（高ボラ）

LightGBMマルチクラス分類。Walk-forward学習対応。
"""

import logging
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report

logger = logging.getLogger(__name__)

REGIME_FEATURE_COLS = [
    "regime_adx", "regime_adx_roc", "regime_di_plus", "regime_di_minus",
    "regime_di_ratio", "regime_atr", "regime_atr_percentile", "regime_atr_ratio",
    "regime_bb_width", "regime_bb_width_roc", "regime_direction_changes",
    "regime_vol_ratio", "regime_range_ratio", "regime_ma_slope",
]


class RegimeClassifier:
    def __init__(self, config: dict | None = None):
        config = config or {}
        self.early_stopping_rounds = config.get("early_stopping_rounds", 20)
        self.model = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=3,
            max_depth=config.get("max_depth", 4),
            num_leaves=config.get("num_leaves", 15),
            n_estimators=config.get("n_estimators", 150),
            learning_rate=config.get("learning_rate", 0.05),
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=config.get("min_child_samples", 30),
            reg_alpha=config.get("reg_alpha", 0.1),
            reg_lambda=config.get("reg_lambda", 1.0),
            verbose=-1,
        )
        self.feature_cols = REGIME_FEATURE_COLS
        self.is_trained = False

    def train(self, df: pd.DataFrame, labels: pd.Series) -> dict:
        """学習。dfにはregime_*特徴量が含まれている必要がある。"""
        available = [c for c in self.feature_cols if c in df.columns]
        if not available:
            raise ValueError("No regime features found in DataFrame")

        X = df[available].dropna()
        y = labels.loc[X.index]

        mask = ~y.isna()
        X = X[mask]
        y = y[mask].astype(int)

        if len(X) < 100:
            logger.warning("Too few samples for regime training")
            return {}

        split = int(len(X) * 0.8)
        X_train, X_val = X.iloc[:split], X.iloc[split:]
        y_train, y_val = y.iloc[:split], y.iloc[split:]

        callbacks = [lgb.log_evaluation(0)]
        if self.early_stopping_rounds > 0:
            callbacks.append(lgb.early_stopping(self.early_stopping_rounds, verbose=False))

        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=callbacks,
        )
        self.feature_cols = available
        self.is_trained = True

        y_pred = self.model.predict(X_val)
        report = classification_report(y_val, y_pred, output_dict=True,
                                       target_names=["trending", "ranging", "volatile"],
                                       zero_division=0)
        logger.info(f"Regime classifier accuracy: {report['accuracy']:.3f}")
        return report

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """予測。"""
        if not self.is_trained:
            return np.ones(len(df), dtype=int)  # デフォルト: ranging

        available = [c for c in self.feature_cols if c in df.columns]
        X = df[available].fillna(0)
        return self.model.predict(X)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """確率予測。"""
        if not self.is_trained:
            return np.full((len(df), 3), 1.0 / 3)

        available = [c for c in self.feature_cols if c in df.columns]
        X = df[available].fillna(0)
        return self.model.predict_proba(X)

    def save(self, path: str | Path):
        joblib.dump({"model": self.model, "feature_cols": self.feature_cols}, path)

    def load(self, path: str | Path):
        data = joblib.load(path)
        self.model = data["model"]
        self.feature_cols = data["feature_cols"]
        self.is_trained = True
