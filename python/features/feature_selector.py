"""特徴量選択: importance-based selection + correlation pruning。"""

import json
import logging
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

EXCLUDE_COLS = {"open", "high", "low", "close", "volume", "label", "label_dir", "regime_label", "sl_label"}
MODELS_DIR = Path(__file__).parent.parent.parent / "data" / "models"


def get_numeric_feature_cols(df: pd.DataFrame) -> list[str]:
    """使用可能な特徴量カラムを返す。"""
    return [c for c in df.columns
            if c not in EXCLUDE_COLS
            and df[c].dtype in ("float64", "float32", "int64", "int32")]


def compute_feature_importance(
    df: pd.DataFrame,
    pip_size: float,
    horizon: int = 15,
    min_move_pips: float = 5.0,
) -> pd.Series:
    """使い捨てLGBMでfeature importanceを算出。

    dfの前半70%で学習し、gain-based importanceを返す。
    """
    feature_cols = get_numeric_feature_cols(df)
    X = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0)

    # ラベル生成（簡易版）
    future_close = df["close"].shift(-horizon)
    move_pips = (future_close - df["close"]) / pip_size
    y = pd.Series(0, index=df.index, dtype=int)
    y[move_pips > min_move_pips] = 1
    y[move_pips < -min_move_pips] = 2
    y.iloc[-horizon:] = np.nan

    mask = ~y.isna()
    X = X[mask]
    y = y[mask].astype(int)

    # 前半70%だけで学習
    split = int(len(X) * 0.7)
    X_train = X.iloc[:split]
    y_train = y.iloc[:split]

    model = lgb.LGBMClassifier(
        objective="multiclass", num_class=3,
        max_depth=4, num_leaves=15, n_estimators=100,
        learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        min_child_samples=50, verbose=-1,
    )
    model.fit(X_train, y_train)

    importance = pd.Series(
        model.feature_importances_,
        index=feature_cols,
    ).sort_values(ascending=False)

    return importance


def prune_correlated(
    df: pd.DataFrame,
    feature_cols: list[str],
    importance: pd.Series,
    threshold: float = 0.95,
) -> list[str]:
    """高相関ペアを除去。importanceの低い方を削除。"""
    if len(feature_cols) <= 1:
        return feature_cols

    X = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    corr_matrix = X.corr().abs()

    to_drop = set()
    for i in range(len(feature_cols)):
        if feature_cols[i] in to_drop:
            continue
        for j in range(i + 1, len(feature_cols)):
            if feature_cols[j] in to_drop:
                continue
            if corr_matrix.iloc[i, j] > threshold:
                # importanceの低い方を除去
                fi = feature_cols[i]
                fj = feature_cols[j]
                imp_i = importance.get(fi, 0)
                imp_j = importance.get(fj, 0)
                drop = fj if imp_i >= imp_j else fi
                to_drop.add(drop)
                logger.debug(f"Dropping {drop} (corr={corr_matrix.iloc[i, j]:.3f} with {fi if drop == fj else fj})")

    selected = [c for c in feature_cols if c not in to_drop]
    logger.info(f"Correlation pruning: {len(feature_cols)} → {len(selected)} features (dropped {len(to_drop)})")
    return selected


def select_top_features(
    importance: pd.Series,
    max_features: int = 40,
) -> list[str]:
    """importance上位N件を選択。"""
    selected = importance.head(max_features).index.tolist()
    logger.info(f"Selected top {len(selected)} features by importance")
    return selected


def run_feature_selection(
    features_df: pd.DataFrame,
    symbol: str,
    pip_size: float,
    config: dict | None = None,
) -> list[str]:
    """特徴量選択の全パイプラインを実行。

    Returns:
        選択された特徴量名のリスト
    """
    config = config or {}
    fs_config = config.get("feature_selection", {})
    max_features = fs_config.get("max_features", 40)
    corr_threshold = fs_config.get("correlation_threshold", 0.95)

    logger.info(f"{symbol}: running feature selection (target={max_features} features)...")

    # 1. importance算出
    importance = compute_feature_importance(
        features_df, pip_size,
        horizon=config.get("entry_model", {}).get("label_horizon_minutes", 15),
        min_move_pips=5.0,
    )
    logger.info(f"  Total features: {len(importance)}")

    # 2. 上位選択（多めに取る）
    candidates = select_top_features(importance, max_features=int(max_features * 1.5))

    # 3. 高相関除去
    selected = prune_correlated(features_df, candidates, importance, corr_threshold)

    # 4. 最終的にmax_featuresに切り詰め
    if len(selected) > max_features:
        selected = [c for c in importance.index if c in selected][:max_features]

    logger.info(f"  Final: {len(selected)} features selected for {symbol}")
    return selected


def run_feature_selection_per_fold(
    df: pd.DataFrame,
    symbol: str,
    pip_size: float,
    config: dict | None = None,
    train_end: pd.Timestamp | None = None,
) -> list[str]:
    """フォールド別特徴量選択: train_end以前のデータのみで選択。

    Walk-Forwardの各フォールドで呼ばれ、将来データへの先読みバイアスを防止。
    """
    config = config or {}
    fs_config = config.get("feature_selection", {})
    max_features = fs_config.get("max_features", 30)
    corr_threshold = fs_config.get("correlation_threshold", 0.85)

    if train_end is not None:
        fold_df = df[df.index < train_end]
    else:
        fold_df = df

    logger.info(f"{symbol}: per-fold feature selection (rows={len(fold_df)}, target={max_features})...")

    importance = compute_feature_importance(
        fold_df, pip_size,
        horizon=config.get("entry_model", {}).get("label_horizon_minutes", 15),
        min_move_pips=5.0,
    )

    candidates = select_top_features(importance, max_features=int(max_features * 1.5))
    selected = prune_correlated(fold_df, candidates, importance, corr_threshold)

    if len(selected) > max_features:
        selected = [c for c in importance.index if c in selected][:max_features]

    logger.info(f"  Per-fold: {len(selected)} features selected")
    return selected


def save_selected_features(feature_list: list[str], symbol: str, output_dir: Path | None = None):
    """選択された特徴量リストを保存。"""
    output_dir = output_dir or MODELS_DIR / symbol.lower()
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "selected_features.json"
    with open(path, "w") as f:
        json.dump(feature_list, f, indent=2)
    logger.info(f"Saved {len(feature_list)} selected features to {path}")


def load_selected_features(symbol: str, models_dir: Path | None = None) -> list[str] | None:
    """保存された特徴量リストをロード。"""
    models_dir = models_dir or MODELS_DIR
    path = models_dir / symbol.lower() / "selected_features.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)
