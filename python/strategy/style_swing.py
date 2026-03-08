"""スイングスタイル戦略。H1〜D1ベース。"""

import numpy as np
import pandas as pd


def compute_swing_sl_tp(
    df: pd.DataFrame,
    atr_col: str = "atr_14",
    pip_size: float = 0.0001,
    sl_multiplier: float = 2.5,
    tp_multiplier: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """スイング用のワイドSL/TP。"""
    if atr_col in df.columns:
        atr = df[atr_col].values
    else:
        atr = (df["high"] - df["low"]).rolling(14).mean().values

    atr_pips = atr / pip_size
    sl = np.clip(atr_pips * sl_multiplier, 10.0, 200.0)
    tp = np.clip(atr_pips * tp_multiplier, 20.0, 500.0)

    return sl, tp
