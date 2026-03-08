"""SL距離予測モデル。ATRベースのLightGBM回帰。

最適なSL距離（pips）を予測。
ラベル: ポジションオープン後のMAE（最大逆行幅）をベースに算出。
"""

import logging
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

EXCLUDE_COLS = {"open", "high", "low", "close", "volume", "label", "label_dir", "regime_label", "sl_label"}


class SLModel:
    def __init__(self, config: dict | None = None):
        config = config or {}
        self.early_stopping_rounds = config.get("early_stopping_rounds", 20)
        self.model = lgb.LGBMRegressor(
            max_depth=config.get("max_depth", 4),
            n_estimators=config.get("n_estimators", 150),
            learning_rate=config.get("learning_rate", 0.05),
            subsample=0.8,
            min_child_samples=config.get("min_child_samples", 50),
            reg_alpha=config.get("reg_alpha", 0.1),
            reg_lambda=config.get("reg_lambda", 1.0),
            verbose=-1,
        )
        self.feature_cols: list[str] = []
        self.is_trained = False

    def create_labels(self, df: pd.DataFrame, pip_size: float, horizon: int = 60) -> pd.Series:
        """将来N分間の最大逆行幅（pips）をラベルとして生成。

        buy方向: (entry - future_low) / pip_size
        売り方向は考慮せず、絶対値ベースの最大逆行幅を使用。
        """
        labels = pd.Series(np.nan, index=df.index)

        for i in range(len(df) - horizon):
            future = df.iloc[i:i + horizon]
            entry = df["close"].iloc[i]
            max_adverse_up = (entry - future["low"].min()) / pip_size
            max_adverse_down = (future["high"].max() - entry) / pip_size
            # 両方向の最大逆行幅の大きい方
            labels.iloc[i] = max(max_adverse_up, max_adverse_down)

        return labels

    def get_feature_cols(self, df: pd.DataFrame) -> list[str]:
        return [c for c in df.columns if c not in EXCLUDE_COLS and df[c].dtype in ("float64", "float32", "int64", "int32")]

    def train(self, df: pd.DataFrame, labels: pd.Series) -> dict:
        feature_cols = self.get_feature_cols(df)
        X = df[feature_cols]
        y = labels

        mask = ~y.isna() & (y > 0)
        X = X[mask].replace([np.inf, -np.inf], np.nan).fillna(0)
        y = y[mask]

        if len(X) < 200:
            logger.warning("Too few samples for SL model training")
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
        self.feature_cols = feature_cols
        self.is_trained = True

        y_pred = self.model.predict(X_val)
        mae = np.mean(np.abs(y_val - y_pred))
        logger.info(f"SL model MAE: {mae:.2f} pips")
        return {"mae": mae, "val_size": len(X_val)}

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """SL距離（pips）を予測。"""
        if not self.is_trained:
            return np.full(len(df), 15.0)  # デフォルト15pips

        cols = [c for c in self.feature_cols if c in df.columns]
        X = df[cols].replace([np.inf, -np.inf], np.nan).fillna(0)
        pred = self.model.predict(X)
        return np.clip(pred, 5.0, 100.0)  # 5〜100pipsにクリップ

    def save(self, path: str | Path):
        joblib.dump({"model": self.model, "feature_cols": self.feature_cols}, path)

    def load(self, path: str | Path):
        data = joblib.load(path)
        self.model = data["model"]
        self.feature_cols = data["feature_cols"]
        self.is_trained = True
