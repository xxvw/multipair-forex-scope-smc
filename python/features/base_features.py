"""テクニカル指標 + 価格特徴量。scalping-mlのtechnical.py + price_features.pyを統合・移植。"""

import numpy as np
import pandas as pd
import ta


# ============================================================
# 価格特徴量
# ============================================================

def add_returns(df: pd.DataFrame, periods: list[int] | None = None) -> pd.DataFrame:
    periods = periods or [1, 3, 5, 15]
    for p in periods:
        df[f"return_{p}"] = df["close"].pct_change(p)
        df[f"log_return_{p}"] = np.log(df["close"] / df["close"].shift(p))
    return df


def add_realized_volatility(df: pd.DataFrame, windows: list[int] | None = None) -> pd.DataFrame:
    windows = windows or [5, 14, 30]
    if "log_return_1" not in df.columns:
        df["log_return_1"] = np.log(df["close"] / df["close"].shift(1))
    for w in windows:
        df[f"realized_vol_{w}"] = df["log_return_1"].rolling(w).std()
    return df


def add_price_range_features(df: pd.DataFrame) -> pd.DataFrame:
    df["bar_range"] = df["high"] - df["low"]
    df["bar_range_pct"] = df["bar_range"] / df["close"].replace(0, np.nan)
    df["upper_shadow"] = df["high"] - df[["open", "close"]].max(axis=1)
    df["lower_shadow"] = df[["open", "close"]].min(axis=1) - df["low"]
    df["body"] = (df["close"] - df["open"]).abs()
    df["body_ratio"] = df["body"] / df["bar_range"].replace(0, np.nan)
    return df


# ============================================================
# テクニカル指標
# ============================================================

def add_rsi(df: pd.DataFrame, periods: list[int] | None = None) -> pd.DataFrame:
    periods = periods or [7, 14]
    for p in periods:
        df[f"rsi_{p}"] = ta.momentum.rsi(df["close"], window=p)
    return df


def add_atr(df: pd.DataFrame, periods: list[int] | None = None) -> pd.DataFrame:
    periods = periods or [5, 14]
    for p in periods:
        df[f"atr_{p}"] = ta.volatility.average_true_range(df["high"], df["low"], df["close"], window=p)
    return df


def add_adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    adx_ind = ta.trend.ADXIndicator(df["high"], df["low"], df["close"], window=period)
    df[f"adx_{period}"] = adx_ind.adx()
    df[f"di_plus_{period}"] = adx_ind.adx_pos()
    df[f"di_minus_{period}"] = adx_ind.adx_neg()
    df[f"di_diff_{period}"] = df[f"di_plus_{period}"] - df[f"di_minus_{period}"]
    df[f"adx_roc_{period}"] = df[f"adx_{period}"].diff(3)
    return df


def add_macd(df: pd.DataFrame) -> pd.DataFrame:
    macd_ind = ta.trend.MACD(df["close"])
    df["macd"] = macd_ind.macd()
    df["macd_signal"] = macd_ind.macd_signal()
    df["macd_hist"] = macd_ind.macd_diff()
    return df


def add_bollinger(df: pd.DataFrame, period: int = 20) -> pd.DataFrame:
    bb = ta.volatility.BollingerBands(df["close"], window=period)
    df["bb_upper"] = bb.bollinger_hband()
    df["bb_lower"] = bb.bollinger_lband()
    df["bb_mid"] = bb.bollinger_mavg()
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_mid"].replace(0, np.nan)
    df["bb_pct"] = (df["close"] - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"]).replace(0, np.nan)
    return df


def add_stochastic(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    stoch = ta.momentum.StochasticOscillator(df["high"], df["low"], df["close"], window=period)
    df["stoch_k"] = stoch.stoch()
    df["stoch_d"] = stoch.stoch_signal()
    return df


def add_ma_deviation(df: pd.DataFrame, periods: list[int] | None = None) -> pd.DataFrame:
    periods = periods or [5, 20, 50]
    for p in periods:
        ma = df["close"].rolling(p).mean()
        df[f"ma_dev_{p}"] = (df["close"] - ma) / ma.replace(0, np.nan)
    return df


# ============================================================
# オーケストレータ
# ============================================================

def add_all_base_features(df: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    """全基本特徴量を追加。"""
    df = df.copy()
    config = config or {}

    # 価格特徴量
    df = add_returns(df, config.get("return_periods"))
    df = add_realized_volatility(df, config.get("vol_windows"))
    df = add_price_range_features(df)

    # テクニカル指標
    df = add_rsi(df, config.get("rsi_periods"))
    df = add_atr(df, config.get("atr_periods"))
    df = add_adx(df, config.get("adx_period", 14))
    df = add_macd(df)
    df = add_bollinger(df, config.get("bollinger_period", 20))
    df = add_stochastic(df, config.get("stochastic_period", 14))
    df = add_ma_deviation(df, config.get("ma_periods"))

    return df
