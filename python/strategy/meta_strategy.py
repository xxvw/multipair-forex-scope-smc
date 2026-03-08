"""メタ戦略: ATRベーススタイル選択 → シグナル生成。

現在のボラティリティ（ATR）に基づいて3スタイル（scalp/daytrading/swing）を動的選択。
"""

import logging

import numpy as np
import pandas as pd

from python.models.model_registry import ModelRegistry
from python.models.volatility_thresholds import load_thresholds

logger = logging.getLogger(__name__)

# デフォルトATR境界（閾値ファイルがない場合のフォールバック）
DEFAULT_BOUNDARIES = {
    "scalp_max_atr": 5.0,
    "swing_min_atr": 10.0,
}


def compute_rolling_atr_pips(df: pd.DataFrame, pip_size: float, period: int = 14) -> pd.Series:
    """M1データをM15にリサンプルしてローリングATR（pips単位）を計算。

    ATR境界はM15ベースで計算されるため、同じスケールで比較するために
    M15リサンプル後にATRを計算し、M1インデックスにffillでマッピング。
    """
    # M15にリサンプル
    m15 = df.resample("15min").agg({
        "open": "first", "high": "max", "low": "min", "close": "last",
    }).dropna()

    high_low = m15["high"] - m15["low"]
    high_prev = (m15["high"] - m15["close"].shift(1)).abs()
    low_prev = (m15["low"] - m15["close"].shift(1)).abs()
    tr = pd.concat([high_low, high_prev, low_prev], axis=1).max(axis=1)
    atr_m15 = tr.rolling(period).mean() / pip_size

    # M1インデックスにffillマッピング
    atr_m1 = atr_m15.reindex(df.index, method="ffill")
    return atr_m1


def classify_style_by_atr(
    atr_pips: pd.Series,
    boundaries: dict,
) -> pd.Series:
    """ATR値からスタイルを分類。

    Args:
        atr_pips: ATR（pips単位）のSeries
        boundaries: {"scalp_max_atr": float, "swing_min_atr": float}

    Returns:
        スタイル名のSeries ("scalp" / "daytrading" / "swing")
    """
    scalp_max = boundaries.get("scalp_max_atr", DEFAULT_BOUNDARIES["scalp_max_atr"])
    swing_min = boundaries.get("swing_min_atr", DEFAULT_BOUNDARIES["swing_min_atr"])

    styles = pd.Series("daytrading", index=atr_pips.index)
    styles[atr_pips < scalp_max] = "scalp"
    styles[atr_pips >= swing_min] = "swing"
    # NaN ATR（ウォームアップ期間）はdaytradingのまま
    return styles


class MetaStrategy:
    """ATRベーススタイル選択 → 3スタイルエントリーシグナル生成 → メタフィルタ。"""

    def __init__(self, symbol: str, registry: ModelRegistry | None = None,
                 use_meta_filter: bool = False):
        self.symbol = symbol
        self.registry = registry or ModelRegistry()
        self._thresholds = load_thresholds()
        self.use_meta_filter = use_meta_filter

    def _get_style_boundaries(self) -> dict:
        """ペア別のATR境界を取得。"""
        if self._thresholds and self.symbol in self._thresholds:
            pair_data = self._thresholds[self.symbol]
            if "style_boundaries" in pair_data:
                return pair_data["style_boundaries"]
        return DEFAULT_BOUNDARIES

    def generate_signals(
        self,
        features_df: pd.DataFrame,
        m15_df: pd.DataFrame | None = None,
        pip_size: float = 0.0001,
    ) -> pd.DataFrame:
        """全バーのシグナルを生成。

        ATRに基づいてスタイルを動的選択し、対応するモデルで予測。

        Returns:
            DataFrame with columns: direction (1/-1/0), confidence, style
        """
        result = pd.DataFrame(index=features_df.index)
        result["direction"] = 0
        result["confidence"] = 0.0
        result["style"] = "daytrading"

        # ATRベースのスタイル選択
        atr_pips = compute_rolling_atr_pips(features_df, pip_size)
        boundaries = self._get_style_boundaries()
        result["style"] = classify_style_by_atr(atr_pips, boundaries)

        style_counts = result["style"].value_counts()
        logger.info(f"{self.symbol} style distribution: {style_counts.to_dict()}")

        # スタイル別にシグナル生成
        for style in result["style"].unique():
            mask = result["style"] == style
            if not mask.any():
                continue

            entry_model = self.registry.get_entry_model(self.symbol, style)
            style_df = features_df[mask]

            dirs, confs = entry_model.predict(style_df)
            result.loc[mask, "direction"] = dirs
            result.loc[mask, "confidence"] = confs

        return result
