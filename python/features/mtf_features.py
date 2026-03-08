"""マルチタイムフレーム(MTF)特徴量。上位足の指標をM1に結合。"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import ta

logger = logging.getLogger(__name__)

TF_MAP = {
    "M5": "5min",
    "M15": "15min",
    "H1": "1h",
    "H4": "4h",
}


def compute_htf_features(htf_df: pd.DataFrame, tf_suffix: str) -> pd.DataFrame:
    """上位足バーデータにテクニカル指標を計算。"""
    df = htf_df.copy()
    features = pd.DataFrame(index=df.index)

    # RSI
    features[f"rsi_14_{tf_suffix}"] = ta.momentum.rsi(df["close"], window=14)

    # MACD
    macd = ta.trend.MACD(df["close"])
    features[f"macd_hist_{tf_suffix}"] = macd.macd_diff()

    # ADX
    adx = ta.trend.ADXIndicator(df["high"], df["low"], df["close"], window=14)
    features[f"adx_14_{tf_suffix}"] = adx.adx()

    # MA乖離
    ma20 = df["close"].rolling(20).mean()
    features[f"ma_dev_20_{tf_suffix}"] = (df["close"] - ma20) / ma20.replace(0, np.nan)

    # トレンド方向
    features[f"trend_dir_{tf_suffix}"] = np.where(df["close"] > ma20, 1, -1)

    # ATR
    features[f"atr_14_{tf_suffix}"] = ta.volatility.average_true_range(
        df["high"], df["low"], df["close"], window=14
    )

    return features


def merge_htf_to_m1(m1_df: pd.DataFrame, htf_features: pd.DataFrame) -> pd.DataFrame:
    """HTF特徴量をM1にマージ（lookahead防止のためshift(1)）。"""
    # 完成済みバーのみ使用（1バーシフト）
    shifted = htf_features.shift(1)

    # M1インデックスにffillでアライン
    aligned = shifted.reindex(m1_df.index, method="ffill")

    for col in aligned.columns:
        m1_df[col] = aligned[col]

    return m1_df


def add_all_mtf_features(
    m1_df: pd.DataFrame,
    htf_data: dict[str, pd.DataFrame] | None = None,
    symbol: str | None = None,
) -> pd.DataFrame:
    """全MTF特徴量をM1に追加。

    Args:
        m1_df: M1データ
        htf_data: {"M5": df, "M15": df, "H1": df, "H4": df}
        symbol: ペア名（htf_data未指定時にparquetからロード）
    """
    m1_df = m1_df.copy()

    if htf_data is None and symbol:
        from python.data.preprocessor import load_processed
        htf_data = {}
        for tf_name in TF_MAP:
            try:
                htf_data[tf_name] = load_processed(symbol, tf_name)
            except FileNotFoundError:
                logger.warning(f"{symbol} {tf_name}: not found, skipping")

    if not htf_data:
        logger.warning("No HTF data available for MTF features")
        return m1_df

    for tf_name, tf_df in htf_data.items():
        if tf_name == "M1":
            continue
        suffix = tf_name.lower()
        features = compute_htf_features(tf_df, suffix)
        m1_df = merge_htf_to_m1(m1_df, features)
        logger.info(f"Merged {tf_name} features: {len(features.columns)} columns")

    return m1_df
