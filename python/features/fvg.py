"""Fair Value Gap (FVG) 特徴量。scalping-mlから移植。"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field


@dataclass
class FVGZone:
    bar_idx: int
    top: float
    bottom: float
    is_bullish: bool
    filled: bool = False

    @property
    def size(self) -> float:
        return self.top - self.bottom

    @property
    def mid(self) -> float:
        return (self.top + self.bottom) / 2

    def is_price_in_zone(self, price: float) -> bool:
        return self.bottom <= price <= self.top


class FVGTracker:
    def __init__(self, max_zones: int = 50, max_age_bars: int = 1440):
        self.zones: list[FVGZone] = []
        self.max_zones = max_zones
        self.max_age_bars = max_age_bars

    def update(self, bar_idx: int, high: float, low: float,
               high_m2: float, low_m2: float, close: float):
        """新しいバーでFVGゾーンを更新。"""
        # Bullish FVG: 2バー前のhigh < 現在のlow (ギャップアップ)
        if high_m2 < low:
            self.zones.append(FVGZone(bar_idx, low, high_m2, True))

        # Bearish FVG: 2バー前のlow > 現在のhigh (ギャップダウン)
        if low_m2 > high:
            self.zones.append(FVGZone(bar_idx, low_m2, high, False))

        # ゾーン充填チェック
        for zone in self.zones:
            if not zone.filled and zone.is_price_in_zone(close):
                zone.filled = True

        # 古いゾーンと充填済みゾーンを除去
        self.zones = [
            z for z in self.zones
            if not z.filled and (bar_idx - z.bar_idx) < self.max_age_bars
        ]

        # 上限制限
        if len(self.zones) > self.max_zones:
            self.zones = self.zones[-self.max_zones:]


def compute_fvg_features(df: pd.DataFrame, max_zones: int = 50,
                         max_age_bars: int = 1440) -> pd.DataFrame:
    """FVG特徴量を計算。"""
    df = df.copy()
    n = len(df)

    cols = {
        "fvg_bull_nearest_dist": np.full(n, np.nan),
        "fvg_bear_nearest_dist": np.full(n, np.nan),
        "fvg_nearest_size": np.full(n, 0.0),
        "fvg_count_above": np.zeros(n),
        "fvg_count_below": np.zeros(n),
        "fvg_is_in_zone": np.zeros(n),
        "fvg_recent_count_10": np.zeros(n),
        "fvg_recent_count_30": np.zeros(n),
    }

    tracker = FVGTracker(max_zones, max_age_bars)
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values

    for i in range(2, n):
        tracker.update(i, highs[i], lows[i], highs[i - 2], lows[i - 2], closes[i])

        price = closes[i]
        bull_dist = float("inf")
        bear_dist = float("inf")
        nearest_size = 0.0
        count_above = 0
        count_below = 0
        in_zone = 0
        recent_10 = 0
        recent_30 = 0

        for zone in tracker.zones:
            dist = abs(price - zone.mid)
            if zone.is_bullish and dist < bull_dist:
                bull_dist = dist
                nearest_size = zone.size
            elif not zone.is_bullish and dist < bear_dist:
                bear_dist = dist
                nearest_size = zone.size

            if zone.mid > price:
                count_above += 1
            else:
                count_below += 1

            if zone.is_price_in_zone(price):
                in_zone = 1

            if i - zone.bar_idx <= 10:
                recent_10 += 1
            if i - zone.bar_idx <= 30:
                recent_30 += 1

        cols["fvg_bull_nearest_dist"][i] = bull_dist if bull_dist < float("inf") else np.nan
        cols["fvg_bear_nearest_dist"][i] = bear_dist if bear_dist < float("inf") else np.nan
        cols["fvg_nearest_size"][i] = nearest_size
        cols["fvg_count_above"][i] = count_above
        cols["fvg_count_below"][i] = count_below
        cols["fvg_is_in_zone"][i] = in_zone
        cols["fvg_recent_count_10"][i] = recent_10
        cols["fvg_recent_count_30"][i] = recent_30

    for col_name, values in cols.items():
        df[col_name] = values

    return df


def add_all_fvg_features(df: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    """全FVG特徴量。"""
    config = config or {}
    return compute_fvg_features(
        df,
        max_zones=config.get("fvg_max_zones", 50),
        max_age_bars=config.get("fvg_max_age_bars", 1440),
    )
