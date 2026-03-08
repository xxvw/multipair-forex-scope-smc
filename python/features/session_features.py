"""FXセッション特徴量。ペア別セッション定義に対応。

東京/ロンドン/NYのセッション特性を特徴量化:
- 前セッションレンジ/高値/安値
- 現セッション内の展開率
- セッション遷移（ロンドンオープン時のアジアンレンジブレイクアウト等）
"""

import numpy as np
import pandas as pd


DEFAULT_SESSIONS = {
    "asian": {"start": 0, "end": 7},
    "london": {"start": 7, "end": 16},
    "newyork": {"start": 13, "end": 22},
}


def _get_session_mask(df: pd.DataFrame, start_hour: int, end_hour: int) -> pd.Series:
    """指定時間帯のマスクを返す。"""
    hours = df.index.hour
    if start_hour < end_hour:
        return (hours >= start_hour) & (hours < end_hour)
    else:
        return (hours >= start_hour) | (hours < end_hour)


def add_session_id(df: pd.DataFrame, sessions: dict | None = None) -> pd.DataFrame:
    """現在のセッションIDを付与。"""
    sessions = sessions or DEFAULT_SESSIONS
    hours = df.index.hour
    df["session_id"] = 0  # overlap or off-session
    for i, (name, cfg) in enumerate(sessions.items(), 1):
        mask = _get_session_mask(df, cfg["start"], cfg["end"])
        df.loc[mask, "session_id"] = i
    return df


def add_session_prev_range(df: pd.DataFrame, sessions: dict | None = None) -> pd.DataFrame:
    """各セッションの前日レンジ/高値/安値を特徴量化。"""
    sessions = sessions or DEFAULT_SESSIONS
    dates = df.index.date

    for name, cfg in sessions.items():
        mask = _get_session_mask(df, cfg["start"], cfg["end"])
        session_df = df[mask].copy()

        if session_df.empty:
            continue

        session_df["_date"] = session_df.index.date

        daily = session_df.groupby("_date").agg(
            sess_high=("high", "max"),
            sess_low=("low", "min"),
            sess_open=("open", "first"),
            sess_close=("close", "last"),
        )
        daily["sess_range"] = daily["sess_high"] - daily["sess_low"]

        # 前日にシフト
        prev = daily.shift(1)

        # M1インデックスにマッピング
        date_series = pd.Series(dates, index=df.index)
        df[f"session_{name}_prev_range"] = date_series.map(prev["sess_range"])
        df[f"session_{name}_prev_high"] = date_series.map(prev["sess_high"])
        df[f"session_{name}_prev_low"] = date_series.map(prev["sess_low"])

        # 前セッション高値/安値からの距離
        df[f"session_{name}_prev_high_dist"] = df["close"] - df[f"session_{name}_prev_high"]
        df[f"session_{name}_prev_low_dist"] = df["close"] - df[f"session_{name}_prev_low"]

    return df


def add_current_session_features(df: pd.DataFrame, sessions: dict | None = None) -> pd.DataFrame:
    """現在セッション内の展開特徴量。"""
    sessions = sessions or DEFAULT_SESSIONS

    for name, cfg in sessions.items():
        mask = _get_session_mask(df, cfg["start"], cfg["end"])
        session_df = df[mask].copy()

        if session_df.empty:
            continue

        session_df["_date"] = session_df.index.date

        # セッション内の累積レンジ
        grouped = session_df.groupby("_date")
        cum_high = grouped["high"].cummax()
        cum_low = grouped["low"].cummin()
        cum_range = cum_high - cum_low

        # バーカウント
        bar_count = grouped.cumcount() + 1

        # M1に書き戻し
        df.loc[mask, f"session_{name}_current_range"] = cum_range.values
        df.loc[mask, f"session_{name}_expansion_rate"] = (cum_range / bar_count).values

        # セッション開始価格からの距離
        sess_open = grouped["open"].transform("first")
        df.loc[mask, f"session_{name}_open_dist"] = (session_df["close"] - sess_open).values

    return df


def add_session_transition(df: pd.DataFrame, sessions: dict | None = None) -> pd.DataFrame:
    """セッション遷移特徴量（ロンドンオープン時のアジアンレンジブレイクアウト等）。"""
    sessions = sessions or DEFAULT_SESSIONS

    if "asian" in sessions and "london" in sessions:
        asian_cfg = sessions["asian"]
        london_start = sessions["london"]["start"]

        # ロンドンオープン直後のマスク（最初の15分）
        hours = df.index.hour
        minutes = df.index.minute
        london_open_mask = (hours == london_start) & (minutes < 15)

        # アジアンレンジに対するブレイクアウト判定
        if f"session_asian_prev_high" in df.columns:
            df["asian_breakout_up"] = (
                (df["close"] > df["session_asian_prev_high"]) & london_open_mask
            ).astype(int)
            df["asian_breakout_down"] = (
                (df["close"] < df["session_asian_prev_low"]) & london_open_mask
            ).astype(int)

    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """時刻関連の周期的特徴量。"""
    hours = df.index.hour + df.index.minute / 60.0
    df["hour_sin"] = np.sin(2 * np.pi * hours / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hours / 24)

    dow = df.index.dayofweek
    df["dow_sin"] = np.sin(2 * np.pi * dow / 5)  # 営業日5日
    df["dow_cos"] = np.cos(2 * np.pi * dow / 5)

    df["is_monday"] = (dow == 0).astype(int)
    df["is_friday"] = (dow == 4).astype(int)

    return df


def add_all_session_features(df: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    """全セッション特徴量を追加。"""
    df = df.copy()
    sessions = (config or {}).get("sessions", DEFAULT_SESSIONS)

    df = add_session_id(df, sessions)
    df = add_session_prev_range(df, sessions)
    df = add_current_session_features(df, sessions)
    df = add_session_transition(df, sessions)
    df = add_time_features(df)

    return df
