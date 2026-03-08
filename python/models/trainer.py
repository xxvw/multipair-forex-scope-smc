"""Walk-Forward学習パイプライン。

ペア x スタイル別にモデルを順次学習。
Expanding windowのWalk-Forwardで学習→検証を繰り返す。
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from python.config_loader import load_pair_config
from python.features.feature_selector import (
    run_feature_selection,
    run_feature_selection_per_fold,
    save_selected_features,
)
from python.models.entry_model import EntryModel, create_entry_model
from python.models.regime_classifier import RegimeClassifier
from python.models.sl_model import SLModel
from python.models.volatility_thresholds import (
    compute_pair_atr_profile,
    compute_style_thresholds,
    load_thresholds,
    save_thresholds,
)

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).parent.parent.parent / "data" / "models"


def walk_forward_train_entry(
    df: pd.DataFrame,
    symbol: str,
    style: str = "daytrading",
    config: dict | None = None,
    selected_features: list[str] | None = None,
) -> tuple[EntryModel | "BinaryEntryModel", list[dict], pd.DataFrame]:
    """Walk-Forward学習（Expanding Window）。

    Returns:
        (最終foldのモデル, 各foldの結果リスト, 全foldのOOS予測DataFrame)
    """
    config = config or load_pair_config(symbol, style)
    pip_size = config.get("instrument", {}).get("pip_size", 0.0001)

    wf_config = config.get("walk_forward", {})
    train_days = wf_config.get("train_days", 180)
    val_days = wf_config.get("val_days", 60)
    step_days = wf_config.get("step_days", 60)
    expanding = wf_config.get("expanding", True)
    min_train = wf_config.get("min_train_samples", 30000)
    min_val = wf_config.get("min_val_samples", 5000)
    per_fold_fs = wf_config.get("per_fold_feature_selection", True)

    # CM1: エンバーゴ期間（trainとvalの間のギャップ）
    embargo_cfg = wf_config.get("embargo_minutes", None)
    if embargo_cfg is None:
        # auto: label horizonから導出
        horizon_defaults = {"scalp": 5, "daytrading": 15, "swing": 120}
        embargo_minutes = config.get("entry_model", {}).get(
            "label_horizon_minutes", horizon_defaults.get(style, 15)
        )
    elif embargo_cfg == 0:
        embargo_minutes = 0
    else:
        embargo_minutes = int(embargo_cfg)
    embargo_td = pd.Timedelta(minutes=embargo_minutes)

    data_start = df.index[0]
    data_end = df.index[-1]
    total_days = (data_end - data_start).days

    # Fold構成を計算
    folds = []
    fold_idx = 0
    while True:
        if expanding:
            t_start = data_start
        else:
            t_start = data_start + pd.Timedelta(days=fold_idx * step_days)
        t_end = data_start + pd.Timedelta(days=train_days + fold_idx * step_days)
        v_end = t_end + pd.Timedelta(days=val_days)

        if t_end >= data_end:
            break

        folds.append((t_start, t_end, min(v_end, data_end)))
        fold_idx += 1

    if not folds:
        logger.warning(f"{symbol}/{style}: not enough data for walk-forward")
        # フォールバック: 全データで1回学習
        model = create_entry_model(style, config.get("entry_model", {}))
        labels = model.create_labels(df, pip_size)
        result = model.train(df, labels, selected_features=selected_features)
        return model, [result], pd.DataFrame()

    logger.info(f"{symbol}/{style}: walk-forward ({len(folds)} folds, expanding={expanding}, "
                f"embargo={embargo_minutes}min, per_fold_fs={per_fold_fs})")

    results = []
    oos_predictions = []
    final_model = None

    for i, (t_start, t_end, v_end) in enumerate(folds):
        train_df = df[(df.index >= t_start) & (df.index < t_end)]
        # CM1: エンバーゴ適用 — train末尾のラベル漏洩を防止
        val_df = df[(df.index >= t_end + embargo_td) & (df.index < v_end)]

        if len(train_df) < min_train or len(val_df) < min_val:
            logger.debug(f"  fold {i}: skip (train={len(train_df)}, val={len(val_df)})")
            continue

        # CM4: フォールド別特徴量選択
        if per_fold_fs and selected_features is None:
            fold_features = run_feature_selection_per_fold(
                df, symbol, pip_size, config, train_end=t_end,
            )
        else:
            fold_features = selected_features

        # エントリーモデル学習
        model = create_entry_model(style, config.get("entry_model", {}))
        train_labels = model.create_labels(train_df, pip_size)
        val_labels = model.create_labels(val_df, pip_size)

        fold_result = model.train(
            train_df, train_labels,
            eval_df=val_df, eval_labels=val_labels,
            selected_features=fold_features,
        )

        # OOS予測を収集
        dirs, confs = model.predict(val_df)
        oos_df = pd.DataFrame({
            "direction": dirs,
            "confidence": confs,
            "style": style,
        }, index=val_df.index)
        oos_predictions.append(oos_df)

        result = {
            "fold": i,
            "train_start": str(t_start.date()),
            "train_end": str(t_end.date()),
            "val_end": str(v_end.date()),
            "train_size": len(train_df),
            "val_size": len(val_df),
            **fold_result,
        }
        results.append(result)
        final_model = model

        logger.info(f"  fold {i}: train={len(train_df)}, val={len(val_df)}, "
                    f"acc={fold_result.get('accuracy', 0):.3f}")

    if final_model is None:
        logger.warning(f"{symbol}/{style}: no valid folds, falling back to full train")
        model = create_entry_model(style, config.get("entry_model", {}))
        labels = model.create_labels(df, pip_size)
        result = model.train(df, labels, selected_features=selected_features)
        return model, [result], pd.DataFrame()

    all_oos = pd.concat(oos_predictions) if oos_predictions else pd.DataFrame()
    return final_model, results, all_oos


def train_all_models(
    features_df: pd.DataFrame,
    symbol: str,
    m1_df: pd.DataFrame | None = None,
    m15_df: pd.DataFrame | None = None,
    use_walk_forward: bool = True,
) -> dict:
    """ペアの全モデルを学習して保存。

    Args:
        features_df: 特徴量付きM1データ
        symbol: ペア名
        m1_df: 生M1データ（ボラ閾値計算用。Noneならfeatures_dfを使用）
        m15_df: M15データ（レジーム分類用）
        use_walk_forward: Walk-Forwardを使用するか
    """
    config = load_pair_config(symbol)
    pip_size = config.get("instrument", {}).get("pip_size", 0.0001)
    model_dir = MODELS_DIR / symbol.lower()
    model_dir.mkdir(parents=True, exist_ok=True)

    results = {}

    # --- ペア別ボラティリティ閾値計算 ---
    raw_m1 = m1_df if m1_df is not None else features_df
    atr_profile = compute_pair_atr_profile(raw_m1, pip_size)
    pair_thresholds = compute_style_thresholds(atr_profile)
    logger.info(f"{symbol}: ATR profile mean={atr_profile['mean']:.1f}, "
                f"P25={atr_profile['p25']:.1f}, P50={atr_profile['p50']:.1f}, "
                f"P75={atr_profile['p75']:.1f} pips")
    logger.info(f"  scalp={pair_thresholds['scalp']['min_move_pips']}pip, "
                f"day={pair_thresholds['daytrading']['min_move_pips']}pip, "
                f"swing={pair_thresholds['swing']['min_move_pips']}pip")

    # 閾値を保存（個別ペア + 全体ファイル）
    all_thresholds = load_thresholds() or {}
    all_thresholds[symbol] = pair_thresholds
    save_thresholds(all_thresholds)

    # --- 特徴量選択 ---
    selected_features = run_feature_selection(features_df, symbol, pip_size, config)
    save_selected_features(selected_features, symbol, model_dir)

    # --- レジーム分類器 ---
    if m15_df is not None:
        logger.info(f"{symbol}: training regime classifier...")
        from python.features.regime_features import add_all_regime_features, generate_regime_labels
        regime_df = add_all_regime_features(m15_df)
        regime_labels = generate_regime_labels(m15_df, horizon=20)

        regime_clf = RegimeClassifier(config.get("regime", {}))
        regime_result = regime_clf.train(regime_df, regime_labels)
        regime_clf.save(model_dir / "regime_latest.joblib")
        results["regime"] = regime_result

    # --- エントリーモデル（scalp + daytrading + swing） ---
    for style in ["scalp", "daytrading", "swing"]:
        logger.info(f"{symbol}: training {style} entry model...")
        style_config = load_pair_config(symbol, style)

        # ペア別ボラ閾値をentry_model configに注入
        vol_thresholds = pair_thresholds.get(style, {})
        if "entry_model" not in style_config:
            style_config["entry_model"] = {}
        if vol_thresholds.get("min_move_pips"):
            style_config["entry_model"]["min_move_pips"] = vol_thresholds["min_move_pips"]
            logger.info(f"  {style}: min_move_pips={vol_thresholds['min_move_pips']} (from ATR)")

        if use_walk_forward:
            model, fold_results, oos_df = walk_forward_train_entry(
                features_df, symbol, style, style_config, selected_features,
            )
            # OOS予測を保存（Stage2用）
            if not oos_df.empty:
                oos_dir = MODELS_DIR.parent / "stage1_oos"
                oos_dir.mkdir(parents=True, exist_ok=True)
                oos_df.to_parquet(oos_dir / f"{symbol.lower()}_{style}.parquet")

            # 平均精度を結果に
            accs = [r.get("accuracy", 0) for r in fold_results if "accuracy" in r]
            avg_acc = np.mean(accs) if accs else 0
            results[f"entry_{style}"] = {
                "accuracy": avg_acc,
                "n_folds": len(fold_results),
                "fold_accuracies": accs,
            }
        else:
            model = create_entry_model(style, style_config.get("entry_model", {}))
            labels = model.create_labels(features_df, pip_size)
            result = model.train(features_df, labels, selected_features=selected_features)
            results[f"entry_{style}"] = result

        model.save(model_dir / f"entry_{style}_latest.joblib")

    # --- SLモデル ---
    logger.info(f"{symbol}: training SL model...")
    sl_model = SLModel(config.get("sl_model", {}))
    sl_labels = sl_model.create_labels(features_df, pip_size, horizon=60)
    sl_result = sl_model.train(features_df, sl_labels)
    sl_model.save(model_dir / "sl_latest.joblib")
    results["sl"] = sl_result

    logger.info(f"{symbol}: all models trained and saved to {model_dir}")
    return results
