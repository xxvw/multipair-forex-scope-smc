"""ペア間特徴量: DXYプロキシ、相関、相対強弱。

複数ペアのデータを横断的に分析し、USD強弱やペア間の相対的な動きを特徴量化。
"""

import numpy as np
import pandas as pd


# DXY(米ドルインデックス)の近似ウェイト
# 実際のDXY: EUR 57.6%, JPY 13.6%, GBP 11.9%, CAD 9.1%, SEK 4.2%, CHF 3.6%
# 利用可能なペアで簡易近似
DXY_WEIGHTS = {
    "EURUSD": -0.576,   # 負: EUR強=USD弱
    "USDJPY": 0.136,    # 正: JPY弱=USD強
    "GBPUSD": -0.119,   # 負: GBP強=USD弱
    "AUDUSD": -0.10,    # 近似
}


def compute_dxy_proxy(
    pair_returns: dict[str, pd.Series],
    windows: list[int] | None = None,
) -> pd.DataFrame:
    """DXYプロキシ（USD強弱指数）を計算。

    Args:
        pair_returns: {"EURUSD": return_series, "USDJPY": ...} (M1リターン)
        windows: ローリングウインドウリスト
    """
    windows = windows or [15, 60, 240]

    # 全ペアのリターンをDataFrameに結合
    returns_df = pd.DataFrame(pair_returns)

    # DXYプロキシ = 各ペアリターンのウェイト加重和
    dxy = pd.Series(0.0, index=returns_df.index)
    total_weight = 0.0
    for symbol, weight in DXY_WEIGHTS.items():
        if symbol in returns_df.columns:
            dxy += returns_df[symbol] * weight
            total_weight += abs(weight)

    if total_weight > 0:
        dxy /= total_weight  # 正規化

    result = pd.DataFrame(index=returns_df.index)
    result["dxy_proxy"] = dxy

    for w in windows:
        result[f"dxy_proxy_ma_{w}"] = dxy.rolling(w).mean()
        result[f"dxy_proxy_momentum_{w}"] = dxy.rolling(w).sum()

    return result


def compute_relative_strength(
    target_returns: pd.Series,
    dxy_proxy: pd.Series,
    symbol: str,
    windows: list[int] | None = None,
) -> pd.DataFrame:
    """ペアのリターンとDXYの差分から、ペア固有の強弱を計算。

    EURUSD上昇 + USD弱(DXY低下) → USD弱が原因 → EUR固有の強さは不明
    EURUSD上昇 + USD横ばい → EUR固有の強さ
    """
    windows = windows or [15, 60, 240]
    result = pd.DataFrame(index=target_returns.index)

    for w in windows:
        pair_momentum = target_returns.rolling(w).sum()
        dxy_momentum = dxy_proxy.rolling(w).sum()

        # 相対強弱 = ペアモメンタム - DXYの影響
        weight = DXY_WEIGHTS.get(symbol, 0.0)
        expected_from_dxy = dxy_momentum * weight
        result[f"rel_strength_{w}"] = pair_momentum - expected_from_dxy

    return result


def compute_pair_correlations(
    pair_returns: dict[str, pd.Series],
    target_symbol: str,
    window: int = 120,
) -> pd.DataFrame:
    """ターゲットペアと他ペアのローリング相関。"""
    if target_symbol not in pair_returns:
        return pd.DataFrame()

    target = pair_returns[target_symbol]
    result = pd.DataFrame(index=target.index)

    for symbol, returns in pair_returns.items():
        if symbol == target_symbol:
            continue
        corr = target.rolling(window).corr(returns)
        result[f"corr_{target_symbol}_{symbol}_{window}"] = corr

    return result


# 通貨ペア→個別通貨のマッピング
PAIR_CURRENCIES = {
    "EURUSD": ("EUR", "USD"),
    "GBPUSD": ("GBP", "USD"),
    "USDJPY": ("USD", "JPY"),
    "AUDUSD": ("AUD", "USD"),
}


def compute_currency_strength(
    pair_returns: dict[str, pd.Series],
    target_symbol: str,
    windows: list[int] | None = None,
) -> pd.DataFrame:
    """個別通貨強弱スコアを計算。

    ペアリターンを個別通貨に分解し、各通貨の強弱を算出。
    """
    windows = windows or [60, 240]
    result = pd.DataFrame(index=next(iter(pair_returns.values())).index)

    if target_symbol not in PAIR_CURRENCIES:
        return result

    base_ccy, quote_ccy = PAIR_CURRENCIES[target_symbol]

    # 個別通貨のリターンを集計
    currency_returns: dict[str, list[pd.Series]] = {}
    for sym, ret in pair_returns.items():
        if sym not in PAIR_CURRENCIES:
            continue
        b, q = PAIR_CURRENCIES[sym]
        currency_returns.setdefault(b, []).append(ret)
        currency_returns.setdefault(q, []).append(-ret)

    for w in windows:
        # Base通貨の強弱
        if base_ccy in currency_returns:
            base_strength = pd.concat(currency_returns[base_ccy], axis=1).mean(axis=1).rolling(w).sum()
            result[f"base_ccy_strength_{w}"] = base_strength

        # Quote通貨の強弱
        if quote_ccy in currency_returns:
            quote_strength = pd.concat(currency_returns[quote_ccy], axis=1).mean(axis=1).rolling(w).sum()
            result[f"quote_ccy_strength_{w}"] = quote_strength

        # 強弱乖離
        if f"base_ccy_strength_{w}" in result.columns and f"quote_ccy_strength_{w}" in result.columns:
            result[f"strength_divergence_{w}"] = result[f"base_ccy_strength_{w}"] - result[f"quote_ccy_strength_{w}"]

    # 相関ペア間の乖離（最短ウインドウ）
    w0 = windows[0]
    correlated_pairs = {
        "EURUSD": "GBPUSD",
        "GBPUSD": "EURUSD",
        "AUDUSD": "EURUSD",
    }
    corr_sym = correlated_pairs.get(target_symbol)
    if corr_sym and target_symbol in pair_returns and corr_sym in pair_returns:
        target_mom = pair_returns[target_symbol].rolling(w0).sum()
        corr_mom = pair_returns[corr_sym].rolling(w0).sum()
        result["corr_divergence"] = target_mom - corr_mom

    return result


def add_cross_pair_features(
    df: pd.DataFrame,
    symbol: str,
    all_pair_m1: dict[str, pd.DataFrame],
    windows: list[int] | None = None,
) -> pd.DataFrame:
    """ペア間特徴量をDataFrameに追加。

    Args:
        df: ターゲットペアのM1データ
        symbol: ターゲットペア名
        all_pair_m1: {"EURUSD": m1_df, "GBPUSD": m1_df, ...}
        windows: ローリングウインドウリスト
    """
    df = df.copy()
    windows = windows or [15, 60, 240]

    # 各ペアのM1リターンを計算
    pair_returns = {}
    for sym, m1_df in all_pair_m1.items():
        ret = m1_df["close"].pct_change()
        # ターゲットペアのインデックスにアライン
        ret = ret.reindex(df.index, method="ffill")
        pair_returns[sym] = ret

    if len(pair_returns) < 2:
        return df

    # DXYプロキシ
    dxy_df = compute_dxy_proxy(pair_returns, windows)
    for col in dxy_df.columns:
        df[col] = dxy_df[col].reindex(df.index)

    # 相対強弱
    if symbol in pair_returns and "dxy_proxy" in dxy_df.columns:
        rs_df = compute_relative_strength(
            pair_returns[symbol], dxy_df["dxy_proxy"], symbol, windows
        )
        for col in rs_df.columns:
            df[col] = rs_df[col].reindex(df.index)

    # ペア間相関
    corr_df = compute_pair_correlations(pair_returns, symbol, window=120)
    for col in corr_df.columns:
        df[col] = corr_df[col].reindex(df.index)

    # 個別通貨強弱
    cs_df = compute_currency_strength(pair_returns, symbol, windows)
    for col in cs_df.columns:
        df[col] = cs_df[col].reindex(df.index)

    return df
