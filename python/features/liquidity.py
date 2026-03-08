"""Liquidity Sweep 特徴量。

SMCコンセプト:
- Liquidity Sweep: 直近のスイングH/Lを一時的に突破して反転（ストップハント）
- Equal Highs/Lows: 同水準に集中するスイングポイント（流動性プール）
"""

import numpy as np
import pandas as pd


def _detect_swing_points(highs: np.ndarray, lows: np.ndarray,
                          lookback: int = 5) -> tuple[list, list]:
    """スイングH/Lの検出。

    Returns:
        (swing_highs, swing_lows): [(bar_idx, price), ...]
    """
    n = len(highs)
    swing_highs = []
    swing_lows = []

    for i in range(lookback, n - lookback):
        # Swing High
        is_high = True
        for j in range(i - lookback, i + lookback + 1):
            if j != i and highs[j] > highs[i]:
                is_high = False
                break
        if is_high:
            swing_highs.append((i, float(highs[i])))

        # Swing Low
        is_low = True
        for j in range(i - lookback, i + lookback + 1):
            if j != i and lows[j] < lows[i]:
                is_low = False
                break
        if is_low:
            swing_lows.append((i, float(lows[i])))

    return swing_highs, swing_lows


def compute_liquidity_features(df: pd.DataFrame,
                                pip_size: float = 0.0001,
                                equal_threshold_pips: float = 2.0,
                                swing_lookback: int = 5,
                                sweep_window: int = 20) -> pd.DataFrame:
    """Liquidity Sweep特徴量を計算。"""
    df = df.copy()
    n = len(df)

    cols = {
        "sweep_high": np.zeros(n),
        "sweep_low": np.zeros(n),
        "sweep_strength": np.full(n, 0.0),
        "equal_highs_nearby": np.zeros(n),
        "equal_lows_nearby": np.zeros(n),
        "liquidity_pool_above_dist": np.full(n, 0.0),
        "liquidity_pool_below_dist": np.full(n, 0.0),
        "bars_since_sweep": np.full(n, 999.0),
    }

    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values

    equal_threshold = equal_threshold_pips * pip_size
    last_sweep_bar = -999

    # スイングポイントをインクリメンタルに追跡
    recent_swing_highs: list[tuple[int, float]] = []
    recent_swing_lows: list[tuple[int, float]] = []

    for i in range(swing_lookback + 1, n):
        # 確定済みスイングポイントの検出（lookback分前のバー）
        check_idx = i - swing_lookback
        if check_idx >= swing_lookback:
            # Swing High チェック
            is_high = True
            for j in range(check_idx - swing_lookback, check_idx + swing_lookback + 1):
                if j != check_idx and 0 <= j < n and highs[j] > highs[check_idx]:
                    is_high = False
                    break
            if is_high:
                recent_swing_highs.append((check_idx, float(highs[check_idx])))

            # Swing Low チェック
            is_low = True
            for j in range(check_idx - swing_lookback, check_idx + swing_lookback + 1):
                if j != check_idx and 0 <= j < n and lows[j] < lows[check_idx]:
                    is_low = False
                    break
            if is_low:
                recent_swing_lows.append((check_idx, float(lows[check_idx])))

        # 古いスイングを除去（直近sweep_window*10バーのみ保持）
        max_age = sweep_window * 10
        recent_swing_highs = [(idx, p) for idx, p in recent_swing_highs if i - idx < max_age]
        recent_swing_lows = [(idx, p) for idx, p in recent_swing_lows if i - idx < max_age]

        price = closes[i]
        bar_high = highs[i]
        bar_low = lows[i]

        # Sweep High検出: 現在バーのhighがスイングハイを超えるが、closeは下
        for idx, sh_price in reversed(recent_swing_highs[-sweep_window:]):
            if bar_high > sh_price and price < sh_price:
                cols["sweep_high"][i] = 1
                sweep_magnitude = bar_high - sh_price
                cols["sweep_strength"][i] = max(cols["sweep_strength"][i], sweep_magnitude / pip_size)
                last_sweep_bar = i
                break

        # Sweep Low検出: 現在バーのlowがスイングローを下回るが、closeは上
        for idx, sl_price in reversed(recent_swing_lows[-sweep_window:]):
            if bar_low < sl_price and price > sl_price:
                cols["sweep_low"][i] = 1
                sweep_magnitude = sl_price - bar_low
                cols["sweep_strength"][i] = max(cols["sweep_strength"][i], sweep_magnitude / pip_size)
                last_sweep_bar = i
                break

        # Equal Highs/Lows（流動性プール）
        eq_highs = 0
        eq_lows = 0
        pool_above_dist = 0.0
        pool_below_dist = 0.0

        # 直近スイングハイの等値クラスタ検出
        for j, (_, p1) in enumerate(recent_swing_highs):
            cluster_count = 0
            for _, p2 in recent_swing_highs[j + 1:]:
                if abs(p1 - p2) <= equal_threshold:
                    cluster_count += 1
            if cluster_count > 0:
                eq_highs += cluster_count
                dist = p1 - price
                if dist > 0 and (pool_above_dist == 0.0 or dist < pool_above_dist):
                    pool_above_dist = dist

        for j, (_, p1) in enumerate(recent_swing_lows):
            cluster_count = 0
            for _, p2 in recent_swing_lows[j + 1:]:
                if abs(p1 - p2) <= equal_threshold:
                    cluster_count += 1
            if cluster_count > 0:
                eq_lows += cluster_count
                dist = price - p1
                if dist > 0 and (pool_below_dist == 0.0 or dist < pool_below_dist):
                    pool_below_dist = dist

        cols["equal_highs_nearby"][i] = eq_highs
        cols["equal_lows_nearby"][i] = eq_lows
        cols["liquidity_pool_above_dist"][i] = pool_above_dist / pip_size if pool_above_dist > 0 else 0.0
        cols["liquidity_pool_below_dist"][i] = pool_below_dist / pip_size if pool_below_dist > 0 else 0.0

        if last_sweep_bar >= 0:
            cols["bars_since_sweep"][i] = float(i - last_sweep_bar)

    for col_name, values in cols.items():
        df[col_name] = values

    return df


def add_all_liquidity_features(df: pd.DataFrame,
                                config: dict | None = None) -> pd.DataFrame:
    """全Liquidity Sweep特徴量を追加。"""
    config = config or {}
    pip_size = config.get("instrument", {}).get("pip_size", 0.0001)
    return compute_liquidity_features(
        df,
        pip_size=pip_size,
        equal_threshold_pips=config.get("liquidity_equal_threshold_pips", 2.0),
        swing_lookback=config.get("swing_lookback", 5),
        sweep_window=config.get("sweep_window", 20),
    )
