"""キャンドルパターン検出。scalping-mlから移植。"""

import numpy as np
import pandas as pd


def detect_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """主要キャンドルパターンを検出。"""
    body = (df["close"] - df["open"]).abs()
    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    body_ratio = body / bar_range
    upper_shadow = df["high"] - df[["open", "close"]].max(axis=1)
    lower_shadow = df[["open", "close"]].min(axis=1) - df["low"]
    direction = np.sign(df["close"] - df["open"])

    # 同時線
    df["pattern_doji"] = (body_ratio < 0.1).astype(int)

    # ハンマー
    df["pattern_hammer"] = (
        (lower_shadow > body * 2) & (upper_shadow < body * 0.5) & (body_ratio < 0.4)
    ).astype(int)

    # 包み足（陽線）
    prev_body = body.shift(1)
    prev_dir = direction.shift(1)
    df["pattern_engulfing_bull"] = (
        (direction == 1) & (prev_dir == -1) & (body > prev_body)
    ).astype(int)

    # 包み足（陰線）
    df["pattern_engulfing_bear"] = (
        (direction == -1) & (prev_dir == 1) & (body > prev_body)
    ).astype(int)

    # ピンバー
    df["pattern_pin_bar_bull"] = (
        (lower_shadow > bar_range * 0.6) & (body_ratio < 0.3)
    ).astype(int)
    df["pattern_pin_bar_bear"] = (
        (upper_shadow > bar_range * 0.6) & (body_ratio < 0.3)
    ).astype(int)

    # インサイドバー
    df["pattern_inside_bar"] = (
        (df["high"] < df["high"].shift(1)) & (df["low"] > df["low"].shift(1))
    ).astype(int)

    return df


def add_candle_sequence(df: pd.DataFrame) -> pd.DataFrame:
    """連続キャンドル特徴量。"""
    direction = np.sign(df["close"] - df["open"])
    body = (df["close"] - df["open"]).abs()
    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    body_ratio = body / bar_range

    for i in range(1, 4):
        df[f"candle_dir_{i}"] = direction.shift(i)
        df[f"candle_body_ratio_{i}"] = body_ratio.shift(i)

    return df


def add_pattern_counts(df: pd.DataFrame) -> pd.DataFrame:
    """ローリングパターンカウント。"""
    bull_cols = [c for c in df.columns if c.startswith("pattern_") and "bull" in c]
    bear_cols = [c for c in df.columns if c.startswith("pattern_") and "bear" in c]

    if bull_cols:
        df["pattern_count_bull_5"] = df[bull_cols].sum(axis=1).rolling(5).sum()
    if bear_cols:
        df["pattern_count_bear_5"] = df[bear_cols].sum(axis=1).rolling(5).sum()

    return df


def add_all_candle_features(df: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    """全キャンドル特徴量。"""
    df = df.copy()
    df = detect_patterns(df)
    df = add_candle_sequence(df)
    df = add_pattern_counts(df)
    return df
