"""ボラティリティベースのポジションサイジング。"""

import numpy as np


def fixed_lot(min_lot: float = 0.01) -> float:
    """固定ロット。"""
    return min_lot


def risk_based_lot(
    balance: float,
    risk_pct: float,
    sl_pips: float,
    pip_value: float,
    min_lot: float = 0.01,
    max_lot: float = 1.0,
    lot_step: float = 0.01,
) -> float:
    """リスクベースのロットサイズ計算。

    balance * risk_pct = sl_pips * pip_value * lots
    → lots = balance * risk_pct / (sl_pips * pip_value)
    """
    if sl_pips <= 0 or pip_value <= 0:
        return min_lot

    raw_lots = (balance * risk_pct / 100) / (sl_pips * pip_value)

    # lot_stepに丸め
    lots = max(min_lot, round(raw_lots / lot_step) * lot_step)
    lots = min(lots, max_lot)

    return lots


def volatility_adjusted_lot(
    balance: float,
    risk_pct: float,
    atr_pips: float,
    sl_multiplier: float,
    pip_value: float,
    min_lot: float = 0.01,
    max_lot: float = 1.0,
    lot_step: float = 0.01,
) -> float:
    """ATRベースのボラティリティ調整ロット。

    SL = ATR * sl_multiplier → それに基づいてリスクベース計算。
    """
    sl_pips = atr_pips * sl_multiplier
    return risk_based_lot(balance, risk_pct, sl_pips, pip_value, min_lot, max_lot, lot_step)


def compute_lots_array(
    balance: float,
    risk_pct: float,
    sl_pips_array: np.ndarray,
    pip_value: float,
    min_lot: float = 0.01,
    max_lot: float = 1.0,
    lot_step: float = 0.01,
) -> np.ndarray:
    """SL配列からロットサイズ配列を計算。"""
    sl_safe = np.maximum(sl_pips_array, 1.0)
    raw = (balance * risk_pct / 100) / (sl_safe * pip_value)
    lots = np.clip(raw, min_lot, max_lot)
    lots = np.round(lots / lot_step) * lot_step
    return np.maximum(lots, min_lot)
