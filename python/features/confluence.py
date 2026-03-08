"""MTF Confluence（多時間軸一致度）スコア。

複数時間軸のトレンド・モメンタム・RSI方向の一致度を特徴量化。
一致度が高いほどシグナルの信頼性が高い。
"""

import numpy as np
import pandas as pd


def compute_confluence_features(
    df: pd.DataFrame,
    htf_data: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """MTF Confluence特徴量を計算。

    Args:
        df: M1ベースの特徴量DataFrame（MTF特徴量が既にマージ済み前提）
        htf_data: 上位足データ（直接使用する場合）
    """
    df = df.copy()
    n = len(df)

    # MTF特徴量がマージ済みかチェック
    # mtf_features.pyにより mtf_{tf}_rsi_14, mtf_{tf}_macd_hist 等が追加されている
    timeframes = ["m5", "m15", "h1", "h4"]
    available_tfs = []
    for tf in timeframes:
        if f"mtf_{tf}_rsi_14" in df.columns:
            available_tfs.append(tf)

    if len(available_tfs) < 2:
        # MTF特徴量がない場合はゼロ埋め
        df["mtf_trend_agreement"] = 0.0
        df["mtf_momentum_agreement"] = 0.0
        df["mtf_rsi_agreement"] = 0.0
        df["mtf_confluence_score"] = 0.0
        return df

    # トレンド方向の一致度（MA vs close）
    trend_dirs = pd.DataFrame(index=df.index)
    for tf in available_tfs:
        ma_col = f"mtf_{tf}_sma_20"
        close_col = f"mtf_{tf}_close"
        if ma_col in df.columns and close_col in df.columns:
            trend_dirs[tf] = np.sign(df[close_col] - df[ma_col])
        elif ma_col in df.columns:
            trend_dirs[tf] = np.sign(df["close"] - df[ma_col])

    if not trend_dirs.empty:
        # 全TFが同方向なら1.0、バラバラなら0.0
        df["mtf_trend_agreement"] = trend_dirs.apply(
            lambda row: abs(row.sum()) / len(row) if len(row) > 0 else 0, axis=1
        )
    else:
        df["mtf_trend_agreement"] = 0.0

    # モメンタム方向の一致度（MACD histogram sign）
    momentum_dirs = pd.DataFrame(index=df.index)
    for tf in available_tfs:
        macd_col = f"mtf_{tf}_macd_hist"
        if macd_col in df.columns:
            momentum_dirs[tf] = np.sign(df[macd_col])

    if not momentum_dirs.empty:
        df["mtf_momentum_agreement"] = momentum_dirs.apply(
            lambda row: abs(row.sum()) / len(row) if len(row) > 0 else 0, axis=1
        )
    else:
        df["mtf_momentum_agreement"] = 0.0

    # RSI方向の一致度（50以上=bullish, 以下=bearish）
    rsi_dirs = pd.DataFrame(index=df.index)
    for tf in available_tfs:
        rsi_col = f"mtf_{tf}_rsi_14"
        if rsi_col in df.columns:
            rsi_dirs[tf] = np.sign(df[rsi_col] - 50)

    if not rsi_dirs.empty:
        df["mtf_rsi_agreement"] = rsi_dirs.apply(
            lambda row: abs(row.sum()) / len(row) if len(row) > 0 else 0, axis=1
        )
    else:
        df["mtf_rsi_agreement"] = 0.0

    # 総合Confluenceスコア（3指標の平均）
    df["mtf_confluence_score"] = (
        df["mtf_trend_agreement"] +
        df["mtf_momentum_agreement"] +
        df["mtf_rsi_agreement"]
    ) / 3.0

    return df


def add_all_confluence_features(
    df: pd.DataFrame,
    config: dict | None = None,
) -> pd.DataFrame:
    """全Confluence特徴量を追加。"""
    return compute_confluence_features(df)
