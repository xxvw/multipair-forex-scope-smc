"""エントリーモデル。ペア x スタイル別のLightGBM方向予測。

ラベル: 将来N分後の価格変動方向
- +1: 上昇（buy signal）
- -1: 下降（sell signal）
-  0: 変動が小さい（no signal）

model_type:
- "multiclass": 3クラス分類（従来方式）
- "binary_pair": 2つのバイナリモデル（buy/sell別）— クラス不均衡解消
"""

import logging
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# 特徴量から除外するカラム
EXCLUDE_COLS = {"open", "high", "low", "close", "volume", "label", "label_dir", "regime_label"}


class EntryModel:
    def __init__(self, style: str = "daytrading", config: dict | None = None):
        config = config or {}
        self.style = style

        style_defaults = {
            "scalp": {"max_depth": 3, "num_leaves": 7, "n_estimators": 80, "horizon": 5, "min_move": 1.5},
            "daytrading": {"max_depth": 3, "num_leaves": 15, "n_estimators": 100, "horizon": 15, "min_move": 3.0},
            "swing": {"max_depth": 3, "num_leaves": 15, "n_estimators": 100, "horizon": 120, "min_move": 6.0},
        }
        defaults = style_defaults.get(style, style_defaults["daytrading"])

        self.label_horizon_minutes = config.get("label_horizon_minutes", defaults["horizon"])
        self.early_stopping_rounds = config.get("early_stopping_rounds", 15)

        self.model = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=3,
            is_unbalance=True,
            max_depth=config.get("max_depth", defaults["max_depth"]),
            num_leaves=config.get("num_leaves", defaults["num_leaves"]),
            n_estimators=config.get("n_estimators", defaults["n_estimators"]),
            learning_rate=config.get("learning_rate", 0.05),
            subsample=config.get("subsample", 0.7),
            colsample_bytree=config.get("colsample_bytree", 0.7),
            min_child_samples=config.get("min_child_samples", 100),
            reg_alpha=config.get("reg_alpha", 0.5),
            reg_lambda=config.get("reg_lambda", 5.0),
            verbose=-1,
        )
        self.min_move_pips = config.get("min_move_pips", defaults["min_move"])
        self.feature_cols: list[str] = []
        self.is_trained = False

    def create_labels(self, df: pd.DataFrame, pip_size: float) -> pd.Series:
        """将来の価格変動からラベル生成。"""
        horizon = self.label_horizon_minutes
        future_close = df["close"].shift(-horizon)
        move = future_close - df["close"]
        move_pips = move / pip_size

        labels = pd.Series(0, index=df.index, dtype=int)
        labels[move_pips > self.min_move_pips] = 1   # buy
        labels[move_pips < -self.min_move_pips] = 2   # sell
        # 0 = no signal

        # 末尾のlookahead分をNaNに
        labels.iloc[-horizon:] = np.nan
        return labels

    def get_feature_cols(self, df: pd.DataFrame) -> list[str]:
        """使用する特徴量カラムを返す。"""
        return [c for c in df.columns if c not in EXCLUDE_COLS and df[c].dtype in ("float64", "float32", "int64", "int32")]

    def train(
        self,
        df: pd.DataFrame,
        labels: pd.Series,
        eval_df: pd.DataFrame | None = None,
        eval_labels: pd.Series | None = None,
        selected_features: list[str] | None = None,
    ) -> dict:
        """学習。

        Args:
            df: 学習データ
            labels: ラベル
            eval_df: 評価データ（Walk-Forward用。Noneなら内部80/20分割）
            eval_labels: 評価ラベル
            selected_features: 使用する特徴量リスト（Noneなら全特徴量）
        """
        if selected_features:
            feature_cols = [c for c in selected_features if c in df.columns]
        else:
            feature_cols = self.get_feature_cols(df)

        X = df[feature_cols]
        y = labels

        mask = ~y.isna()
        X = X[mask].copy()
        y = y[mask].astype(int)

        # NaN/Inf除去
        X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

        if len(X) < 200:
            logger.warning("Too few samples for entry model training")
            return {}

        # 評価セット
        if eval_df is not None and eval_labels is not None:
            X_train, y_train = X, y
            X_val = eval_df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
            eval_mask = ~eval_labels.isna()
            X_val = X_val[eval_mask]
            y_val = eval_labels[eval_mask].astype(int)
        else:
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
        from sklearn.metrics import accuracy_score
        acc = accuracy_score(y_val, y_pred)
        logger.info(f"Entry model ({self.style}) accuracy: {acc:.3f}")

        return {"accuracy": acc, "val_size": len(X_val)}

    @property
    def feature_importances(self) -> pd.Series | None:
        """学習済みモデルのfeature importanceを返す。"""
        if not self.is_trained:
            return None
        return pd.Series(
            self.model.feature_importances_,
            index=self.feature_cols,
        ).sort_values(ascending=False)

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """予測。(directions, confidences)を返す。

        Returns:
            directions: 1=buy, -1=sell, 0=no signal
            confidences: 最大クラスの確率
        """
        if not self.is_trained:
            n = len(df)
            return np.zeros(n, dtype=np.int32), np.full(n, 0.5)

        cols = [c for c in self.feature_cols if c in df.columns]
        X = df[cols].replace([np.inf, -np.inf], np.nan).fillna(0)

        proba = self.model.predict_proba(X)
        pred_class = proba.argmax(axis=1)
        confidences = proba.max(axis=1)

        # class 0=no signal, 1=buy, 2=sell → direction mapping
        directions = np.zeros(len(pred_class), dtype=np.int32)
        directions[pred_class == 1] = 1
        directions[pred_class == 2] = -1

        return directions, confidences.astype(np.float64)

    def save(self, path: str | Path):
        joblib.dump({
            "model": self.model,
            "feature_cols": self.feature_cols,
            "style": self.style,
            "label_horizon_minutes": self.label_horizon_minutes,
        }, path)

    def load(self, path: str | Path):
        data = joblib.load(path)
        self.model = data["model"]
        self.feature_cols = data["feature_cols"]
        self.style = data["style"]
        self.label_horizon_minutes = data["label_horizon_minutes"]
        self.is_trained = True


class BinaryEntryModel:
    """バイナリペアモデル: buy/sell各々を独立したバイナリ分類器で予測。

    3クラスモデルのクラス不均衡問題（70-80%がno-signal）を解消。
    2クラスなら50/50に近づき、確率が校正されやすく、シグナル数が大幅増加。
    """

    def __init__(self, style: str = "daytrading", config: dict | None = None):
        config = config or {}
        self.style = style

        style_defaults = {
            "scalp": {"max_depth": 3, "num_leaves": 7, "n_estimators": 80, "horizon": 5, "min_move": 1.5},
            "daytrading": {"max_depth": 3, "num_leaves": 15, "n_estimators": 100, "horizon": 15, "min_move": 3.0},
            "swing": {"max_depth": 3, "num_leaves": 15, "n_estimators": 100, "horizon": 120, "min_move": 6.0},
        }
        defaults = style_defaults.get(style, style_defaults["daytrading"])

        self.label_horizon_minutes = config.get("label_horizon_minutes", defaults["horizon"])
        self.early_stopping_rounds = config.get("early_stopping_rounds", 15)
        self.min_move_pips = config.get("min_move_pips", defaults["min_move"])

        model_params = dict(
            objective="binary",
            is_unbalance=True,
            max_depth=config.get("max_depth", defaults["max_depth"]),
            num_leaves=config.get("num_leaves", defaults["num_leaves"]),
            n_estimators=config.get("n_estimators", defaults["n_estimators"]),
            learning_rate=config.get("learning_rate", 0.05),
            subsample=config.get("subsample", 0.7),
            colsample_bytree=config.get("colsample_bytree", 0.7),
            min_child_samples=config.get("min_child_samples", 100),
            reg_alpha=config.get("reg_alpha", 0.5),
            reg_lambda=config.get("reg_lambda", 5.0),
            verbose=-1,
        )
        self.buy_model = lgb.LGBMClassifier(**model_params)
        self.sell_model = lgb.LGBMClassifier(**model_params)

        self.feature_cols: list[str] = []
        self.is_trained = False

    def create_labels(self, df: pd.DataFrame, pip_size: float) -> pd.Series:
        """multiclassと同じラベル生成（互換性のため）。"""
        horizon = self.label_horizon_minutes
        future_close = df["close"].shift(-horizon)
        move = future_close - df["close"]
        move_pips = move / pip_size

        labels = pd.Series(0, index=df.index, dtype=int)
        labels[move_pips > self.min_move_pips] = 1
        labels[move_pips < -self.min_move_pips] = 2

        labels.iloc[-horizon:] = np.nan
        return labels

    def _create_binary_labels(self, labels: pd.Series) -> tuple[pd.Series, pd.Series]:
        """3クラスラベルからバイナリラベルを生成。"""
        buy_labels = (labels == 1).astype(int)
        sell_labels = (labels == 2).astype(int)
        # NaN伝播
        buy_labels[labels.isna()] = np.nan
        sell_labels[labels.isna()] = np.nan
        return buy_labels, sell_labels

    def get_feature_cols(self, df: pd.DataFrame) -> list[str]:
        return [c for c in df.columns if c not in EXCLUDE_COLS and df[c].dtype in ("float64", "float32", "int64", "int32")]

    def train(
        self,
        df: pd.DataFrame,
        labels: pd.Series,
        eval_df: pd.DataFrame | None = None,
        eval_labels: pd.Series | None = None,
        selected_features: list[str] | None = None,
    ) -> dict:
        """Buy/Sellモデルを各々学習。"""
        if selected_features:
            feature_cols = [c for c in selected_features if c in df.columns]
        else:
            feature_cols = self.get_feature_cols(df)

        X = df[feature_cols]
        mask = ~labels.isna()
        X = X[mask].copy().replace([np.inf, -np.inf], np.nan).fillna(0)
        y = labels[mask].astype(int)

        if len(X) < 200:
            logger.warning("Too few samples for binary entry model training")
            return {}

        buy_y, sell_y = self._create_binary_labels(y)

        # 評価セット準備
        if eval_df is not None and eval_labels is not None:
            X_train, y_train_buy, y_train_sell = X, buy_y, sell_y
            X_val = eval_df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
            eval_mask = ~eval_labels.isna()
            X_val = X_val[eval_mask]
            y_val = eval_labels[eval_mask].astype(int)
            val_buy_y, val_sell_y = self._create_binary_labels(y_val)
        else:
            split = int(len(X) * 0.8)
            X_train, X_val = X.iloc[:split], X.iloc[split:]
            y_train_buy, val_buy_y = buy_y.iloc[:split], buy_y.iloc[split:]
            y_train_sell, val_sell_y = sell_y.iloc[:split], sell_y.iloc[split:]

        callbacks = [lgb.log_evaluation(0)]
        if self.early_stopping_rounds > 0:
            callbacks.append(lgb.early_stopping(self.early_stopping_rounds, verbose=False))

        # Buyモデル学習
        self.buy_model.fit(
            X_train, y_train_buy,
            eval_set=[(X_val, val_buy_y)],
            callbacks=callbacks,
        )

        # Sellモデル学習（callbacksを再作成）
        callbacks_sell = [lgb.log_evaluation(0)]
        if self.early_stopping_rounds > 0:
            callbacks_sell.append(lgb.early_stopping(self.early_stopping_rounds, verbose=False))

        self.sell_model.fit(
            X_train, y_train_sell,
            eval_set=[(X_val, val_sell_y)],
            callbacks=callbacks_sell,
        )

        self.feature_cols = feature_cols
        self.is_trained = True

        # 検証精度
        buy_pred = self.buy_model.predict(X_val)
        sell_pred = self.sell_model.predict(X_val)
        from sklearn.metrics import accuracy_score
        buy_acc = accuracy_score(val_buy_y, buy_pred)
        sell_acc = accuracy_score(val_sell_y, sell_pred)
        logger.info(f"Binary entry ({self.style}) buy_acc: {buy_acc:.3f}, sell_acc: {sell_acc:.3f}")

        return {"buy_accuracy": buy_acc, "sell_accuracy": sell_acc, "val_size": len(X_val)}

    @property
    def feature_importances(self) -> pd.Series | None:
        if not self.is_trained:
            return None
        buy_imp = self.buy_model.feature_importances_
        sell_imp = self.sell_model.feature_importances_
        combined = (buy_imp + sell_imp) / 2
        return pd.Series(combined, index=self.feature_cols).sort_values(ascending=False)

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """予測。(directions, confidences)を返す。

        Buy/Sellの確率を比較し、高い方を採用。
        信頼度は方向性バイアスの強さを[0.5, 1.0]に正規化:
          confidence = max(P_buy, P_sell) / (P_buy + P_sell)
        0.5=方向性なし、1.0=完全に一方向。
        """
        if not self.is_trained:
            n = len(df)
            return np.zeros(n, dtype=np.int32), np.full(n, 0.5)

        cols = [c for c in self.feature_cols if c in df.columns]
        X = df[cols].replace([np.inf, -np.inf], np.nan).fillna(0)

        buy_proba = self.buy_model.predict_proba(X)[:, 1]   # P(buy)
        sell_proba = self.sell_model.predict_proba(X)[:, 1]  # P(sell)

        n = len(X)
        directions = np.zeros(n, dtype=np.int32)
        confidences = np.full(n, 0.5)

        for i in range(n):
            total = buy_proba[i] + sell_proba[i]
            if total < 1e-10:
                continue

            if buy_proba[i] > sell_proba[i]:
                directions[i] = 1
                confidences[i] = buy_proba[i] / total
            elif sell_proba[i] > buy_proba[i]:
                directions[i] = -1
                confidences[i] = sell_proba[i] / total

        return directions, confidences.astype(np.float64)

    def save(self, path: str | Path):
        joblib.dump({
            "buy_model": self.buy_model,
            "sell_model": self.sell_model,
            "feature_cols": self.feature_cols,
            "style": self.style,
            "label_horizon_minutes": self.label_horizon_minutes,
            "model_type": "binary_pair",
        }, path)

    def load(self, path: str | Path):
        data = joblib.load(path)
        self.buy_model = data["buy_model"]
        self.sell_model = data["sell_model"]
        self.feature_cols = data["feature_cols"]
        self.style = data["style"]
        self.label_horizon_minutes = data["label_horizon_minutes"]
        self.is_trained = True


def create_entry_model(style: str = "daytrading", config: dict | None = None) -> EntryModel | BinaryEntryModel:
    """設定に応じたエントリーモデルを生成するファクトリ。

    config["model_type"] == "binary_pair" → BinaryEntryModel
    それ以外 → EntryModel (multiclass)
    """
    config = config or {}
    model_type = config.get("model_type", "multiclass")

    if model_type == "binary_pair":
        return BinaryEntryModel(style, config)
    return EntryModel(style, config)
