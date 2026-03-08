"""Market Structure 特徴量: BOS (Break of Structure) / CHoCH (Change of Character)。

SMCコンセプト:
- Swing Points: ローカルの高値/安値
- BOS: トレンド方向にスイングポイントをブレイク（トレンド継続）
- CHoCH: トレンド逆方向にスイングポイントをブレイク（トレンド転換）
"""

import numpy as np
import pandas as pd


class MarketStructureTracker:
    """スイングポイント追跡 + BOS/CHoCH検出。"""

    def __init__(self, swing_lookback: int = 5, max_swings: int = 50):
        self.swing_lookback = swing_lookback
        self.max_swings = max_swings
        self.swing_highs: list[tuple[int, float]] = []  # (bar_idx, price)
        self.swing_lows: list[tuple[int, float]] = []
        self.trend = 0  # 1=bullish, -1=bearish, 0=neutral
        self.last_bos_bar = -999
        self.last_choch_bar = -999
        self.last_bos_dir = 0
        self.last_choch_dir = 0

    def update(self, bar_idx: int, highs: np.ndarray, lows: np.ndarray,
               closes: np.ndarray) -> dict:
        """バー更新。BOS/CHoCHイベントを返す。"""
        lb = self.swing_lookback
        result = {"bos_bullish": 0, "bos_bearish": 0,
                  "choch_bullish": 0, "choch_bearish": 0}

        if bar_idx < lb:
            return result

        # スイングポイント検出（lookback分確定したポイント）
        check_idx = bar_idx - lb
        if check_idx >= lb:
            # Swing High: check_idxが前後lookback内で最大
            is_swing_high = True
            for j in range(check_idx - lb, check_idx + lb + 1):
                if j != check_idx and 0 <= j < len(highs) and highs[j] > highs[check_idx]:
                    is_swing_high = False
                    break

            if is_swing_high:
                self.swing_highs.append((check_idx, float(highs[check_idx])))
                if len(self.swing_highs) > self.max_swings:
                    self.swing_highs = self.swing_highs[-self.max_swings:]

            # Swing Low
            is_swing_low = True
            for j in range(check_idx - lb, check_idx + lb + 1):
                if j != check_idx and 0 <= j < len(lows) and lows[j] < lows[check_idx]:
                    is_swing_low = False
                    break

            if is_swing_low:
                self.swing_lows.append((check_idx, float(lows[check_idx])))
                if len(self.swing_lows) > self.max_swings:
                    self.swing_lows = self.swing_lows[-self.max_swings:]

        # BOS/CHoCH検出
        close = closes[bar_idx]

        # 直近スイングハイをブレイク
        if self.swing_highs:
            last_sh_price = self.swing_highs[-1][1]
            if close > last_sh_price:
                if self.trend >= 0:
                    # トレンド方向のブレイク → BOS (bullish)
                    result["bos_bullish"] = 1
                    self.last_bos_bar = bar_idx
                    self.last_bos_dir = 1
                else:
                    # トレンド逆方向のブレイク → CHoCH (bullish)
                    result["choch_bullish"] = 1
                    self.last_choch_bar = bar_idx
                    self.last_choch_dir = 1
                self.trend = 1

        # 直近スイングローをブレイク
        if self.swing_lows:
            last_sl_price = self.swing_lows[-1][1]
            if close < last_sl_price:
                if self.trend <= 0:
                    # トレンド方向のブレイク → BOS (bearish)
                    result["bos_bearish"] = 1
                    self.last_bos_bar = bar_idx
                    self.last_bos_dir = -1
                else:
                    # トレンド逆方向のブレイク → CHoCH (bearish)
                    result["choch_bearish"] = 1
                    self.last_choch_bar = bar_idx
                    self.last_choch_dir = -1
                self.trend = -1

        return result


def compute_market_structure_features(df: pd.DataFrame,
                                       swing_lookback: int = 5) -> pd.DataFrame:
    """Market Structure特徴量を計算。"""
    df = df.copy()
    n = len(df)

    cols = {
        "bos_bullish": np.zeros(n),
        "bos_bearish": np.zeros(n),
        "choch_bullish": np.zeros(n),
        "choch_bearish": np.zeros(n),
        "structure_trend": np.zeros(n),
        "bars_since_bos": np.full(n, 999.0),
        "bars_since_choch": np.full(n, 999.0),
        "swing_high_dist": np.full(n, 0.0),
        "swing_low_dist": np.full(n, 0.0),
        "structure_breaks_30": np.zeros(n),
    }

    tracker = MarketStructureTracker(swing_lookback)
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values

    # 構造ブレイク履歴（直近30バー集計用）
    break_history: list[int] = []

    for i in range(n):
        events = tracker.update(i, highs, lows, closes)

        cols["bos_bullish"][i] = events["bos_bullish"]
        cols["bos_bearish"][i] = events["bos_bearish"]
        cols["choch_bullish"][i] = events["choch_bullish"]
        cols["choch_bearish"][i] = events["choch_bearish"]
        cols["structure_trend"][i] = tracker.trend

        # bars_since計算
        if tracker.last_bos_bar >= 0:
            cols["bars_since_bos"][i] = float(i - tracker.last_bos_bar)
        if tracker.last_choch_bar >= 0:
            cols["bars_since_choch"][i] = float(i - tracker.last_choch_bar)

        # スイングポイントまでの距離
        price = closes[i]
        if tracker.swing_highs:
            cols["swing_high_dist"][i] = price - tracker.swing_highs[-1][1]
        if tracker.swing_lows:
            cols["swing_low_dist"][i] = price - tracker.swing_lows[-1][1]

        # 構造ブレイクカウント
        if any(events[k] for k in events):
            break_history.append(i)
        # 古い履歴を削除
        break_history = [b for b in break_history if i - b <= 30]
        cols["structure_breaks_30"][i] = len(break_history)

    for col_name, values in cols.items():
        df[col_name] = values

    return df


def add_all_market_structure_features(df: pd.DataFrame,
                                       config: dict | None = None) -> pd.DataFrame:
    """全Market Structure特徴量を追加。"""
    config = config or {}
    return compute_market_structure_features(
        df,
        swing_lookback=config.get("swing_lookback", 5),
    )
