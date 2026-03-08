"""Order Block (OB) 特徴量。

SMCコンセプト: 強いインパルスムーブ前の最後の逆方向キャンドルをゾーンとして追跡。
- Bullish OB: 強い上昇前の最後の陰線 → 価格が戻ればサポートとして機能
- Bearish OB: 強い下降前の最後の陽線 → 価格が戻ればレジスタンスとして機能
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass


@dataclass
class OrderBlock:
    bar_idx: int
    top: float
    bottom: float
    is_bullish: bool
    strength: float  # インパルスの大きさ（ATR倍率）
    tested: bool = False

    @property
    def size(self) -> float:
        return self.top - self.bottom

    @property
    def mid(self) -> float:
        return (self.top + self.bottom) / 2

    def is_price_in_zone(self, price: float) -> bool:
        return self.bottom <= price <= self.top


class OrderBlockTracker:
    def __init__(self, max_zones: int = 30, max_age_bars: int = 2880,
                 impulse_threshold: float = 2.0):
        self.zones: list[OrderBlock] = []
        self.max_zones = max_zones
        self.max_age_bars = max_age_bars
        self.impulse_threshold = impulse_threshold

    def update(self, bar_idx: int, opens: np.ndarray, highs: np.ndarray,
               lows: np.ndarray, closes: np.ndarray, atr: float):
        """現在バーまでのデータでOBを検出・更新。

        Args:
            bar_idx: 現在バーのインデックス
            opens/highs/lows/closes: bar_idxまでのデータ配列
            atr: 現在のATR値
        """
        if bar_idx < 3 or atr <= 0:
            return

        current_close = closes[bar_idx]
        prev_close = closes[bar_idx - 1]
        move = current_close - prev_close

        # インパルス検出: 現在バーの動きがATR * threshold以上
        if abs(move) >= atr * self.impulse_threshold:
            # 強い上昇 → 直前の陰線をBullish OBとして記録
            if move > 0:
                for j in range(bar_idx - 1, max(bar_idx - 4, 0), -1):
                    if closes[j] < opens[j]:  # 陰線
                        ob = OrderBlock(
                            bar_idx=j,
                            top=highs[j],
                            bottom=lows[j],
                            is_bullish=True,
                            strength=abs(move) / atr,
                        )
                        self.zones.append(ob)
                        break
            # 強い下降 → 直前の陽線をBearish OBとして記録
            else:
                for j in range(bar_idx - 1, max(bar_idx - 4, 0), -1):
                    if closes[j] > opens[j]:  # 陽線
                        ob = OrderBlock(
                            bar_idx=j,
                            top=highs[j],
                            bottom=lows[j],
                            is_bullish=False,
                            strength=abs(move) / atr,
                        )
                        self.zones.append(ob)
                        break

        # テスト済みチェック: 価格がOBゾーンに到達
        for zone in self.zones:
            if not zone.tested and zone.is_price_in_zone(current_close):
                zone.tested = True

        # 古いゾーン・テスト済みゾーンを除去
        self.zones = [
            z for z in self.zones
            if not z.tested and (bar_idx - z.bar_idx) < self.max_age_bars
        ]

        if len(self.zones) > self.max_zones:
            self.zones = self.zones[-self.max_zones:]


def compute_order_block_features(df: pd.DataFrame,
                                  max_zones: int = 30,
                                  max_age_bars: int = 2880,
                                  impulse_threshold: float = 2.0) -> pd.DataFrame:
    """Order Block特徴量を計算。"""
    df = df.copy()
    n = len(df)

    cols = {
        "ob_bull_nearest_dist": np.full(n, 0.0),
        "ob_bear_nearest_dist": np.full(n, 0.0),
        "ob_nearest_strength": np.full(n, 0.0),
        "ob_bull_fresh_count": np.zeros(n),
        "ob_bear_fresh_count": np.zeros(n),
        "ob_is_in_zone": np.zeros(n),
        "ob_zone_width": np.full(n, 0.0),
        "ob_age_bars": np.full(n, 0.0),
        "ob_recent_count_30": np.zeros(n),
        "ob_bull_bear_ratio": np.full(n, 0.5),
    }

    tracker = OrderBlockTracker(max_zones, max_age_bars, impulse_threshold)
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values

    # ATR計算（14バーローリング）
    high_low = highs - lows
    tr = np.maximum(high_low, np.zeros(n))
    atr_arr = np.full(n, 0.0)
    for i in range(14, n):
        atr_arr[i] = np.mean(tr[i - 14:i])

    for i in range(3, n):
        atr = atr_arr[i] if atr_arr[i] > 0 else np.mean(tr[:i + 1])
        tracker.update(i, opens, highs, lows, closes, atr)

        price = closes[i]
        bull_dist = 0.0
        bear_dist = 0.0
        nearest_strength = 0.0
        nearest_dist = float("inf")
        bull_count = 0
        bear_count = 0
        in_zone = 0
        nearest_width = 0.0
        nearest_age = 0.0
        recent_30 = 0

        for zone in tracker.zones:
            dist = abs(price - zone.mid)

            if zone.is_bullish:
                if bull_dist == 0.0 or dist < abs(bull_dist):
                    bull_dist = price - zone.mid  # 正=上にいる
                bull_count += 1
            else:
                if bear_dist == 0.0 or dist < abs(bear_dist):
                    bear_dist = price - zone.mid  # 負=下にいる
                bear_count += 1

            if dist < nearest_dist:
                nearest_dist = dist
                nearest_strength = zone.strength
                nearest_width = zone.size
                nearest_age = float(i - zone.bar_idx)

            if zone.is_price_in_zone(price):
                in_zone = 1

            if i - zone.bar_idx <= 30:
                recent_30 += 1

        cols["ob_bull_nearest_dist"][i] = bull_dist
        cols["ob_bear_nearest_dist"][i] = bear_dist
        cols["ob_nearest_strength"][i] = nearest_strength
        cols["ob_bull_fresh_count"][i] = bull_count
        cols["ob_bear_fresh_count"][i] = bear_count
        cols["ob_is_in_zone"][i] = in_zone
        cols["ob_zone_width"][i] = nearest_width
        cols["ob_age_bars"][i] = nearest_age
        cols["ob_recent_count_30"][i] = recent_30
        total = bull_count + bear_count
        cols["ob_bull_bear_ratio"][i] = bull_count / total if total > 0 else 0.5

    for col_name, values in cols.items():
        df[col_name] = values

    return df


def add_all_order_block_features(df: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    """全Order Block特徴量を追加。"""
    config = config or {}
    return compute_order_block_features(
        df,
        max_zones=config.get("ob_max_zones", 30),
        max_age_bars=config.get("ob_max_age_bars", 2880),
        impulse_threshold=config.get("ob_impulse_threshold", 2.0),
    )
