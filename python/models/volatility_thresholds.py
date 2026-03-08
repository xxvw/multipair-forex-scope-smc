"""ペア別ATRベースのボラティリティ閾値計算。

各ペアのATR統計から、3スタイル（scalp/daytrading/swing）の
min_move_pipsとlabel_horizon_minutesを自動決定。
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).parent.parent.parent / "data" / "models"


def compute_pair_atr_profile(
    m1_df: pd.DataFrame,
    pip_size: float,
    atr_period: int = 14,
) -> dict:
    """M1データからATR統計プロファイルを算出。

    Returns:
        ATR統計（pips単位）: mean, p25, p50, p75, min, max
    """
    # ATRをM15ベースで計算（M1だとノイズが多すぎる）
    df = m1_df.resample("15min").agg({
        "open": "first", "high": "max", "low": "min", "close": "last",
    }).dropna()

    high_low = df["high"] - df["low"]
    high_prev = (df["high"] - df["close"].shift(1)).abs()
    low_prev = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([high_low, high_prev, low_prev], axis=1).max(axis=1)
    atr = tr.rolling(atr_period).mean().dropna()

    atr_pips = atr / pip_size

    return {
        "mean": float(atr_pips.mean()),
        "p25": float(atr_pips.quantile(0.25)),
        "p50": float(atr_pips.quantile(0.50)),
        "p75": float(atr_pips.quantile(0.75)),
        "min": float(atr_pips.min()),
        "max": float(atr_pips.max()),
        "std": float(atr_pips.std()),
    }


def compute_style_thresholds(atr_profile: dict) -> dict[str, dict]:
    """ATRプロファイルから3スタイルの閾値を計算。

    Returns:
        {"scalp": {...}, "daytrading": {...}, "swing": {...}}
    """
    p25 = atr_profile["p25"]
    p50 = atr_profile["p50"]
    p75 = atr_profile["p75"]

    # min_move_pips: ATRパーセンタイルベース、最低値あり
    scalp_pips = max(round(p25 * 0.3, 1), 1.0)
    day_pips = max(round(p50 * 0.4, 1), 2.0)
    swing_pips = max(round(p75 * 0.6, 1), 5.0)

    # スタイル選択用ATR境界（P33/P67）
    scalp_max_atr = float(np.percentile(
        [p25, p50], 50))  # P25-P50の中間
    swing_min_atr = float(np.percentile(
        [p50, p75], 50))  # P50-P75の中間

    return {
        "scalp": {
            "min_move_pips": scalp_pips,
            "label_horizon_minutes": 5,
            "max_hold_minutes": 30,
            "sl_atr_multiplier": 1.0,
            "tp_atr_multiplier": 1.5,
        },
        "daytrading": {
            "min_move_pips": day_pips,
            "label_horizon_minutes": 15,
            "max_hold_minutes": 240,
            "sl_atr_multiplier": 1.5,
            "tp_atr_multiplier": 2.0,
        },
        "swing": {
            "min_move_pips": swing_pips,
            "label_horizon_minutes": 120,
            "max_hold_minutes": 5760,
            "sl_atr_multiplier": 2.5,
            "tp_atr_multiplier": 4.0,
        },
        "style_boundaries": {
            "scalp_max_atr": scalp_max_atr,
            "swing_min_atr": swing_min_atr,
        },
    }


def compute_all_pairs_thresholds(
    all_m1: dict[str, pd.DataFrame],
    pair_configs: dict[str, dict],
) -> dict[str, dict[str, dict]]:
    """全ペアの閾値を計算。

    Returns:
        {"EURUSD": {"scalp": {...}, "daytrading": {...}, "swing": {...}}, ...}
    """
    result = {}
    for symbol, m1_df in all_m1.items():
        pip_size = pair_configs.get(symbol, {}).get("instrument", {}).get("pip_size", 0.0001)
        profile = compute_pair_atr_profile(m1_df, pip_size)
        thresholds = compute_style_thresholds(profile)
        result[symbol] = thresholds

        logger.info(f"  {symbol} ATR profile: mean={profile['mean']:.1f}, "
                    f"P25={profile['p25']:.1f}, P50={profile['p50']:.1f}, P75={profile['p75']:.1f} pips")
        logger.info(f"    scalp={thresholds['scalp']['min_move_pips']}pip, "
                    f"day={thresholds['daytrading']['min_move_pips']}pip, "
                    f"swing={thresholds['swing']['min_move_pips']}pip")

    return result


def save_thresholds(thresholds: dict, output_path: Path | None = None):
    """閾値をJSONに保存。"""
    output_path = output_path or MODELS_DIR / "volatility_thresholds.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(thresholds, f, indent=2)
    logger.info(f"Saved volatility thresholds to {output_path}")


def load_thresholds(path: Path | None = None) -> dict | None:
    """保存された閾値をロード。"""
    path = path or MODELS_DIR / "volatility_thresholds.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)
