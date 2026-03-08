"""ピボットポイント特徴量。scalping-mlから移植。"""

import numpy as np
import pandas as pd


def calculate_daily_pivots(df: pd.DataFrame, ny_close_hour: int = 22) -> pd.DataFrame:
    """前日のH/L/Cからデイリーピボットを計算。"""
    # NYクローズ基準でデイリー区切り
    shifted = df.index - pd.Timedelta(hours=ny_close_hour)
    daily_groups = df.groupby(shifted.date)

    daily = daily_groups.agg(
        prev_high=("high", "max"),
        prev_low=("low", "min"),
        prev_close=("close", "last"),
    )
    daily["prev_range"] = daily["prev_high"] - daily["prev_low"]

    # 前日にシフト
    prev = daily.shift(1)

    # ピボット計算
    prev["pivot"] = (prev["prev_high"] + prev["prev_low"] + prev["prev_close"]) / 3
    prev["r1"] = 2 * prev["pivot"] - prev["prev_low"]
    prev["s1"] = 2 * prev["pivot"] - prev["prev_high"]
    prev["r2"] = prev["pivot"] + prev["prev_range"]
    prev["s2"] = prev["pivot"] - prev["prev_range"]
    prev["r3"] = prev["prev_high"] + 2 * (prev["pivot"] - prev["prev_low"])
    prev["s3"] = prev["prev_low"] - 2 * (prev["prev_high"] - prev["pivot"])

    # M1にマッピング
    date_series = pd.Series(shifted.date, index=df.index)
    for col in ["pivot", "r1", "r2", "r3", "s1", "s2", "s3", "prev_range"]:
        df[col] = date_series.map(prev[col])

    return df


def calculate_weekly_pivots(df: pd.DataFrame) -> pd.DataFrame:
    """週次ピボット。"""
    weekly = df.resample("W-FRI").agg(
        w_high=("high", "max"),
        w_low=("low", "min"),
        w_close=("close", "last"),
    )
    prev_w = weekly.shift(1)
    prev_w["weekly_pivot"] = (prev_w["w_high"] + prev_w["w_low"] + prev_w["w_close"]) / 3
    prev_w["weekly_r1"] = 2 * prev_w["weekly_pivot"] - prev_w["w_low"]
    prev_w["weekly_s1"] = 2 * prev_w["weekly_pivot"] - prev_w["w_high"]

    # M1にリインデックス
    for col in ["weekly_pivot", "weekly_r1", "weekly_s1"]:
        weekly_series = prev_w[col].reindex(df.index, method="ffill")
        df[col] = weekly_series

    return df


def add_pivot_ml_features(df: pd.DataFrame) -> pd.DataFrame:
    """ピボットレベルをML特徴量に変換。"""
    if "pivot" not in df.columns:
        return df

    df["pivot_daily_dist"] = df["close"] - df["pivot"]

    # ピボットゾーン
    conditions = [
        df["close"] < df["s3"],
        (df["close"] >= df["s3"]) & (df["close"] < df["s2"]),
        (df["close"] >= df["s2"]) & (df["close"] < df["s1"]),
        (df["close"] >= df["s1"]) & (df["close"] < df["pivot"]),
        (df["close"] >= df["pivot"]) & (df["close"] < df["r1"]),
        (df["close"] >= df["r1"]) & (df["close"] < df["r2"]),
        (df["close"] >= df["r2"]) & (df["close"] < df["r3"]),
        df["close"] >= df["r3"],
    ]
    df["pivot_daily_zone"] = np.select(conditions, [-3, -2, -1, 0, 1, 2, 3, 4], default=0)

    # 最寄りS/Rからの距離
    levels = df[["s3", "s2", "s1", "pivot", "r1", "r2", "r3"]]
    dists = levels.sub(df["close"], axis=0).abs()
    df["pivot_nearest_sr_dist"] = dists.min(axis=1)

    # レンジ比率
    df["pivot_daily_range_pct"] = df["pivot_daily_dist"] / df["prev_range"].replace(0, np.nan)

    # 週次
    if "weekly_pivot" in df.columns:
        df["pivot_weekly_dist"] = df["close"] - df["weekly_pivot"]

    # 中間列を削除
    drop_cols = [c for c in ["pivot", "r1", "r2", "r3", "s1", "s2", "s3",
                              "prev_range", "weekly_pivot", "weekly_r1", "weekly_s1"]
                 if c in df.columns]
    df = df.drop(columns=drop_cols)

    return df


def add_all_pivot_features(df: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    """全ピボット特徴量。"""
    df = df.copy()
    ny_close = (config or {}).get("ny_close_hour", 22)
    df = calculate_daily_pivots(df, ny_close)
    df = calculate_weekly_pivots(df)
    df = add_pivot_ml_features(df)
    return df
