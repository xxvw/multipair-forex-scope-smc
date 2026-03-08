"""デイトレードスタイル戦略。M5〜H1ベース。"""

import numpy as np
import pandas as pd


def compute_daytrading_sl_tp(
    df: pd.DataFrame,
    sl_pips: np.ndarray | None = None,
    atr_col: str = "atr_14",
    pip_size: float = 0.0001,
    sl_multiplier: float = 1.5,
    tp_multiplier: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """ATRベースのSL/TPをpipsで計算。

    Returns:
        (sl_pips, tp_pips) のタプル
    """
    if atr_col in df.columns:
        atr = df[atr_col].values
    else:
        atr = (df["high"] - df["low"]).rolling(14).mean().values

    atr_pips = atr / pip_size

    if sl_pips is not None:
        # SLモデルの予測値を使用
        sl = sl_pips
    else:
        sl = atr_pips * sl_multiplier

    tp = atr_pips * tp_multiplier

    # 最低値を保証
    sl = np.clip(sl, 5.0, 100.0)
    tp = np.clip(tp, 5.0, 200.0)

    return sl, tp
