"""Stage 1: Walk-Forward基本モデル学習。

全ペア × 3スタイルのエントリーモデルをWalk-Forwardで学習し、
各foldのOOS予測を収集してStage2に渡す。
"""

import logging
from pathlib import Path

import pandas as pd

from python.config_loader import load_pair_config, get_configured_pairs
from python.models.trainer import train_all_models

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent.parent / "data"


class Stage1Trainer:
    """Stage 1 オーケストレータ。"""

    def __init__(self, pairs: list[str] | None = None):
        self.pairs = pairs or get_configured_pairs()
        self.results: dict[str, dict] = {}

    def run(
        self,
        all_features: dict[str, pd.DataFrame],
        all_m1: dict[str, pd.DataFrame] | None = None,
        all_m15: dict[str, pd.DataFrame] | None = None,
    ) -> dict[str, dict]:
        """全ペアのStage1学習を実行。

        Returns:
            ペア別の学習結果 {"EURUSD": {"entry_scalp": {...}, ...}, ...}
        """
        all_m1 = all_m1 or {}
        all_m15 = all_m15 or {}

        logger.info(f"=== Stage 1: Walk-Forward Base Models ({len(self.pairs)} pairs × 3 styles) ===")

        for symbol in self.pairs:
            if symbol not in all_features:
                logger.warning(f"{symbol}: no features data, skipping")
                continue

            logger.info(f"\n--- {symbol} ---")
            features_df = all_features[symbol]
            m1_df = all_m1.get(symbol)
            m15_df = all_m15.get(symbol)

            result = train_all_models(
                features_df, symbol,
                m1_df=m1_df, m15_df=m15_df,
                use_walk_forward=True,
            )
            self.results[symbol] = result

            # 結果サマリー
            for model_name, res in result.items():
                if isinstance(res, dict):
                    acc = res.get("accuracy", res.get("mae", "N/A"))
                    logger.info(f"  {model_name}: {acc}")

        # OOS予測ファイルの確認
        oos_dir = DATA_DIR / "stage1_oos"
        if oos_dir.exists():
            oos_files = list(oos_dir.glob("*.parquet"))
            logger.info(f"\nStage 1 OOS predictions: {len(oos_files)} files in {oos_dir}")
            for f in oos_files:
                df = pd.read_parquet(f)
                logger.info(f"  {f.name}: {len(df)} predictions")

        return self.results

    def get_oos_predictions(self) -> dict[str, pd.DataFrame]:
        """保存済みOOS予測をロード。

        Returns:
            {"EURUSD_scalp": df, "EURUSD_daytrading": df, ...}
        """
        oos_dir = DATA_DIR / "stage1_oos"
        result = {}
        if oos_dir.exists():
            for f in oos_dir.glob("*.parquet"):
                key = f.stem  # e.g. "eurusd_daytrading"
                result[key] = pd.read_parquet(f)
        return result
