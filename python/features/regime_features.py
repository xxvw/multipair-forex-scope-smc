"""マーケットレジーム分類用特徴量。

M15バーベースで市場状態を3クラスに分類:
- Trending (0): ADX>25, 明確なDI分離, 方向性あり
- Ranging (1): ADX<20, BB内振動, 方向転換が多い
- Volatile (2): ATR急拡大, BB幅拡大, スプレッド拡大
"""

import numpy as np
import pandas as pd
import ta


def compute_regime_features(df: pd.DataFrame, lookback: int = 50) -> pd.DataFrame:
    """レジーム分類器の入力特徴量を計算。

    Args:
        df: M15バーデータ（OHLCV）
        lookback: ローリングウインドウ長
    """
    df = df.copy()

    # ADX関連
    adx_ind = ta.trend.ADXIndicator(df["high"], df["low"], df["close"], window=14)
    df["regime_adx"] = adx_ind.adx()
    df["regime_adx_roc"] = df["regime_adx"].diff(3)
    df["regime_di_plus"] = adx_ind.adx_pos()
    df["regime_di_minus"] = adx_ind.adx_neg()
    df["regime_di_ratio"] = df["regime_di_plus"] / df["regime_di_minus"].replace(0, np.nan)

    # ATR関連
    atr = ta.volatility.average_true_range(df["high"], df["low"], df["close"], window=14)
    df["regime_atr"] = atr
    atr_ma = atr.rolling(lookback).mean()
    df["regime_atr_percentile"] = atr.rolling(lookback).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
    )
    df["regime_atr_ratio"] = atr / atr_ma.replace(0, np.nan)

    # ボリンジャーバンド幅
    bb = ta.volatility.BollingerBands(df["close"], window=20)
    bb_upper = bb.bollinger_hband()
    bb_lower = bb.bollinger_lband()
    bb_mid = bb.bollinger_mavg()
    df["regime_bb_width"] = (bb_upper - bb_lower) / bb_mid.replace(0, np.nan)
    df["regime_bb_width_roc"] = df["regime_bb_width"].diff(3)

    # 方向転換回数
    direction = np.sign(df["close"].diff())
    df["regime_direction_changes"] = (direction != direction.shift(1)).rolling(20).sum()

    # 実現ボラ vs 期待ボラ
    log_ret = np.log(df["close"] / df["close"].shift(1))
    realized_vol = log_ret.rolling(lookback).std()
    df["regime_vol_ratio"] = realized_vol / realized_vol.rolling(lookback * 2).mean().replace(0, np.nan)

    # 価格レンジ比率
    rolling_high = df["high"].rolling(lookback).max()
    rolling_low = df["low"].rolling(lookback).min()
    rolling_range = rolling_high - rolling_low
    expected_range = atr * np.sqrt(lookback)
    df["regime_range_ratio"] = rolling_range / expected_range.replace(0, np.nan)

    # MA傾き（トレンド強度）
    ma20 = df["close"].rolling(20).mean()
    df["regime_ma_slope"] = ma20.diff(5) / df["close"].replace(0, np.nan)

    return df


def generate_regime_labels(df: pd.DataFrame, horizon: int = 20) -> pd.Series:
    """ルールベースオラクルでレジーム教師ラベルを生成。

    将来のhorizonバーを見て判定（学習用のみ、推論時は使わない）。

    Returns:
        pd.Series: 0=trending, 1=ranging, 2=volatile
    """
    labels = pd.Series(1, index=df.index, dtype=int)  # デフォルト: ranging

    atr = ta.volatility.average_true_range(df["high"], df["low"], df["close"], window=14)
    atr_ma = atr.rolling(50).mean()

    for i in range(len(df) - horizon):
        future = df.iloc[i:i + horizon]
        price_move = future["close"].iloc[-1] - future["close"].iloc[0]
        future_range = future["high"].max() - future["low"].min()
        future_atr = atr.iloc[i]
        future_atr_avg = atr_ma.iloc[i] if not np.isnan(atr_ma.iloc[i]) else future_atr

        if future_atr_avg == 0:
            continue

        # リトレースメント計算
        if abs(price_move) > 0:
            max_retrace = 0.0
            peak = future["close"].iloc[0]
            for j in range(1, len(future)):
                if price_move > 0:
                    peak = max(peak, future["close"].iloc[j])
                    retrace = (peak - future["close"].iloc[j]) / abs(price_move)
                else:
                    peak = min(peak, future["close"].iloc[j])
                    retrace = (future["close"].iloc[j] - peak) / abs(price_move)
                max_retrace = max(max_retrace, retrace)
        else:
            max_retrace = 1.0

        # Trending: 大きな方向性移動 + 小さなリトレースメント
        if abs(price_move) > 2.0 * future_atr and max_retrace < 0.3:
            labels.iloc[i] = 0  # trending

        # Volatile: ATR急拡大
        elif future_atr > 1.5 * future_atr_avg:
            labels.iloc[i] = 2  # volatile

        # Ranging: デフォルト (1)

    return labels


def add_all_regime_features(df: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    """レジーム特徴量をM15データに追加。"""
    config = config or {}
    lookback = config.get("lookback_bars", 50)
    return compute_regime_features(df, lookback)
