"""特徴量パイプラインオーケストレータ。

ペアごとにM1データから全特徴量を構築し、
オプションでペア間特徴量も追加する。
"""

import logging

import pandas as pd

from python.features.base_features import add_all_base_features
from python.features.candle_patterns import add_all_candle_features
from python.features.confluence import add_all_confluence_features
from python.features.fvg import add_all_fvg_features
from python.features.liquidity import add_all_liquidity_features
from python.features.market_structure import add_all_market_structure_features
from python.features.mtf_features import add_all_mtf_features
from python.features.order_blocks import add_all_order_block_features
from python.features.pivot import add_all_pivot_features
from python.features.session_features import add_all_session_features

logger = logging.getLogger(__name__)


def build_pair_features(
    m1_df: pd.DataFrame,
    symbol: str,
    htf_data: dict[str, pd.DataFrame] | None = None,
    config: dict | None = None,
    skip_fvg: bool = False,
) -> pd.DataFrame:
    """単一ペアの全特徴量を構築。

    Args:
        m1_df: M1 OHLCVデータ
        symbol: ペア名
        htf_data: 上位足データ {"M5": df, "M15": df, ...}
        config: ペア設定（sessions等）
        skip_fvg: FVG計算をスキップ（大量データ時の高速化用）
    """
    config = config or {}
    logger.info(f"{symbol}: building features on {len(m1_df)} M1 bars...")

    df = m1_df.copy()

    # 1. 基本特徴量（テクニカル + 価格）
    df = add_all_base_features(df, config)
    logger.info(f"  base features: {len(df.columns)} cols")

    # 2. キャンドルパターン
    df = add_all_candle_features(df, config)
    logger.info(f"  candle patterns: {len(df.columns)} cols")

    # 3. セッション特徴量
    df = add_all_session_features(df, config)
    logger.info(f"  session features: {len(df.columns)} cols")

    # 4. ピボット特徴量
    df = add_all_pivot_features(df, config)
    logger.info(f"  pivot features: {len(df.columns)} cols")

    # 5. FVG特徴量（オプション、重い）
    if not skip_fvg:
        df = add_all_fvg_features(df, config)
        logger.info(f"  FVG features: {len(df.columns)} cols")

    # 5b. Order Block特徴量
    df = add_all_order_block_features(df, config)
    logger.info(f"  order block features: {len(df.columns)} cols")

    # 5c. Market Structure (BOS/CHoCH)
    df = add_all_market_structure_features(df, config)
    logger.info(f"  market structure features: {len(df.columns)} cols")

    # 5d. Liquidity Sweep特徴量
    df = add_all_liquidity_features(df, config)
    logger.info(f"  liquidity features: {len(df.columns)} cols")

    # 6. MTF特徴量（上位足指標のマージ）
    if htf_data:
        df = add_all_mtf_features(df, htf_data, symbol)
        logger.info(f"  MTF features: {len(df.columns)} cols")

    # 7. MTF Confluence（MTF特徴量マージ後に実行）
    df = add_all_confluence_features(df)
    logger.info(f"  confluence features: {len(df.columns)} cols")

    # NaN行を先頭から削除（ウォームアップ期間）
    initial_len = len(df)
    df = df.iloc[50:]  # 最低50バーのウォームアップ
    logger.info(f"  dropped {initial_len - len(df)} warmup bars, final: {len(df)} bars, {len(df.columns)} features")

    return df


def build_all_pairs_features(
    all_pair_data: dict[str, dict[str, pd.DataFrame]],
    configs: dict[str, dict] | None = None,
    skip_fvg: bool = False,
) -> dict[str, pd.DataFrame]:
    """全ペアの特徴量を構築。

    Args:
        all_pair_data: {"EURUSD": {"M1": df, "M5": df, ...}, ...}
        configs: {"EURUSD": config_dict, ...}
    """
    configs = configs or {}
    results = {}

    for symbol, tf_data in all_pair_data.items():
        m1 = tf_data.get("M1")
        if m1 is None:
            logger.warning(f"{symbol}: no M1 data, skipping")
            continue

        htf = {k: v for k, v in tf_data.items() if k != "M1"}
        config = configs.get(symbol, {})

        results[symbol] = build_pair_features(
            m1, symbol, htf, config, skip_fvg=skip_fvg
        )

    return results


def add_cross_pair_features_to_all(
    pair_features: dict[str, pd.DataFrame],
    all_pair_m1: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """全ペアにペア間特徴量を追加。

    build_all_pairs_features()の後に呼ぶ。
    """
    from python.features.cross_pair import add_cross_pair_features

    for symbol in pair_features:
        pair_features[symbol] = add_cross_pair_features(
            pair_features[symbol], symbol, all_pair_m1
        )
        logger.info(f"  {symbol}: cross-pair features added, {len(pair_features[symbol].columns)} total cols")

    return pair_features
