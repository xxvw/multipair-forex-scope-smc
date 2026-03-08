"""FX MultiStyle EA - メインパイプライン。

Usage:
    python -m python.run_pipeline --step fetch --pairs EURUSD GBPUSD USDJPY AUDUSD
    python -m python.run_pipeline --step process --pairs EURUSD
    python -m python.run_pipeline --step all
    python -m python.run_pipeline --step validate --pairs EURUSD --train-ratio 0.7
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

# プロジェクトルートをパスに追加
sys.path.insert(0, str(Path(__file__).parent.parent))

from python.config_loader import get_configured_pairs, load_pair_config

logger = logging.getLogger(__name__)


def step_fetch(pairs: list[str], start_date: str | None, end_date: str | None, lookback_days: int):
    """Step 1: Dukascopy/MT5からM1データ取得。"""
    from python.data.fetcher import fetch_all_pairs
    logger.info("=== Step 1: Data Fetch ===")
    results = fetch_all_pairs(pairs, start_date, end_date, lookback_days)
    for sym, paths in results.items():
        logger.info(f"  {sym}: {len(paths)} days fetched")


def step_process(pairs: list[str]):
    """Step 2: M1 → 上位足リサンプリング。"""
    from python.data.preprocessor import process_all_pairs
    logger.info("=== Step 2: Preprocess ===")
    process_all_pairs(pairs)


def step_features(pairs: list[str]):
    """Step 3: 特徴量エンジニアリング。"""
    from python.data.preprocessor import load_processed
    from python.features.builder import build_all_pairs_features, add_cross_pair_features_to_all
    from pathlib import Path

    logger.info("=== Step 3: Feature Engineering ===")

    # 全ペアの全タイムフレームをロード
    all_pair_data: dict[str, dict[str, pd.DataFrame]] = {}
    for symbol in pairs:
        tf_data = {}
        for tf in ["M1", "M5", "M15", "H1", "H4"]:
            try:
                tf_data[tf] = load_processed(symbol, tf)
            except FileNotFoundError:
                if tf == "M1":
                    logger.error(f"{symbol} M1 data not found. Run 'process' step first.")
                    continue
        if "M1" in tf_data:
            all_pair_data[symbol] = tf_data

    # ペア別設定をロード
    configs = {}
    for symbol in pairs:
        configs[symbol] = load_pair_config(symbol)

    # 特徴量構築
    pair_features = build_all_pairs_features(all_pair_data, configs, skip_fvg=False)

    # ペア間特徴量追加
    all_m1 = {sym: data["M1"] for sym, data in all_pair_data.items()}
    pair_features = add_cross_pair_features_to_all(pair_features, all_m1)

    # 保存
    output_dir = Path(__file__).parent.parent / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)
    for symbol, df in pair_features.items():
        path = output_dir / f"{symbol.lower()}_features.parquet"
        df.to_parquet(path, engine="pyarrow")
        logger.info(f"  {symbol}: saved {len(df)} rows x {len(df.columns)} features → {path}")


def step_train(pairs: list[str]):
    """Step 4: MLモデル学習。"""
    from pathlib import Path
    from python.data.preprocessor import load_processed
    from python.models.trainer import train_all_models

    logger.info("=== Step 4: Model Training ===")

    for symbol in pairs:
        # 特徴量データをロード
        features_path = Path(__file__).parent.parent / "data" / "processed" / f"{symbol.lower()}_features.parquet"
        if not features_path.exists():
            logger.warning(f"{symbol}: features not found at {features_path}. Run 'features' step first.")
            continue

        features_df = pd.read_parquet(features_path)

        # M1データをロード（ボラティリティ閾値計算用）
        m1_df = None
        try:
            m1_df = load_processed(symbol, "M1")
        except FileNotFoundError:
            logger.warning(f"{symbol}: M1 data not found, using features_df for ATR")

        # M15データをロード（レジーム分類用）
        m15_df = None
        try:
            m15_df = load_processed(symbol, "M15")
        except FileNotFoundError:
            logger.warning(f"{symbol}: M15 data not found, skipping regime classifier")

        results = train_all_models(features_df, symbol, m1_df=m1_df, m15_df=m15_df)
        for model_name, result in results.items():
            acc = result.get("accuracy", result.get("mae", "N/A"))
            logger.info(f"  {symbol}/{model_name}: {acc}")


def step_backtest(pairs: list[str], initial_balance: float = 10_000, use_meta_filter: bool = False):
    """Step 5: バックテスト実行。"""
    from pathlib import Path
    from python.data.preprocessor import load_processed
    from python.backtest.multi_pair_engine import MultiPairBacktestEngine
    from python.backtest.metrics import compute_portfolio_metrics
    from python.backtest.visualizer import generate_html_report, generate_trade_chart_html
    from python.models.model_registry import ModelRegistry
    from python.analysis.diagnostics import full_diagnostics

    logger.info("=== Step 5: Backtest ===")

    registry = ModelRegistry()

    # 特徴量・M1・M15データをロード
    all_features = {}
    all_m1 = {}
    all_m15 = {}

    for symbol in pairs:
        features_path = Path(__file__).parent.parent / "data" / "processed" / f"{symbol.lower()}_features.parquet"
        if not features_path.exists():
            logger.warning(f"{symbol}: features not found. Run 'features' step first.")
            continue
        all_features[symbol] = pd.read_parquet(features_path)

        try:
            all_m1[symbol] = load_processed(symbol, "M1")
        except FileNotFoundError:
            logger.warning(f"{symbol}: M1 data not found")
            continue

        try:
            all_m15[symbol] = load_processed(symbol, "M15")
        except FileNotFoundError:
            pass

    if not all_features:
        logger.error("No feature data available. Aborting backtest.")
        return

    # バックテスト実行
    logger.info(f"  Initial balance: ${initial_balance:,.0f}")
    engine = MultiPairBacktestEngine(pairs=list(all_features.keys()), initial_balance=initial_balance)
    engine.run(all_features, all_m1, all_m15, registry, use_meta_filter=use_meta_filter)

    # 詳細指標
    metrics = compute_portfolio_metrics(engine.pair_trades, initial_balance)
    port = metrics.get("portfolio", {})
    logger.info(f"\n=== Portfolio Summary ===")
    logger.info(f"  Trades: {port.get('total_trades', 0)}")
    logger.info(f"  PnL: ${port.get('total_pnl', 0):.2f}")
    logger.info(f"  Win Rate: {port.get('win_rate', 0):.1%}")
    logger.info(f"  Sharpe: {port.get('sharpe_ratio', 0):.2f}")
    logger.info(f"  Max DD: {port.get('max_drawdown_pct', 0):.1f}%")

    # スプレッド統計
    logger.info(f"\n--- Spread Statistics (pips) ---")
    logger.info(f"  {'Pair':<10} {'Avg':>8} {'Min':>8} {'Max':>8} {'Trades':>8}")
    logger.info(f"  {'-'*42}")
    for sym, tdf in engine.pair_trades.items():
        if not tdf.empty and "spread_pips" in tdf.columns:
            sp = tdf["spread_pips"]
            logger.info(f"  {sym:<10} {sp.mean():>8.2f} {sp.min():>8.2f} {sp.max():>8.2f} {len(sp):>8d}")

    # 診断
    all_trades = engine.get_all_trades()
    if not all_trades.empty:
        diag = full_diagnostics(all_trades, "portfolio")
        logger.info(f"  Diagnostics generated ({len(diag)} sections)")

    # HTMLレポート出力
    output_dir = Path(__file__).parent.parent / "data"
    output_dir.mkdir(parents=True, exist_ok=True)
    generate_html_report(
        pair_equity=engine.pair_equity,
        pair_trades=engine.pair_trades,
        metrics=metrics,
        output_path=output_dir / "backtest_report.html",
        initial_balance=initial_balance,
    )

    # ペア別トレードチャート（TF切替UI付き）
    for symbol in all_features:
        if symbol in engine.pair_trades and not engine.pair_trades[symbol].empty:
            m1 = all_m1.get(symbol)
            if m1 is not None:
                chart_path = output_dir / f"{symbol.lower()}_trades.html"
                generate_trade_chart_html(m1, engine.pair_trades[symbol], symbol, chart_path)
                logger.info(f"  {symbol} trade chart → {chart_path}")


def step_validate(
    pairs: list[str],
    initial_balance: float = 10_000,
    train_ratio: float = 0.7,
    train_end_date: str | None = None,
    use_meta_filter: bool = False,
):
    """過学習検証: IS vs OOS 比較。

    データを時間的に分割し、前半で学習→前半(IS)と後半(OOS)でバックテストして比較。

    Args:
        pairs: 対象ペア
        initial_balance: 初期残高
        train_ratio: 学習データの割合（train_end_date未指定時）
        train_end_date: 学習データの終了日（YYYY-MM-DD）
    """
    from python.data.preprocessor import load_processed
    from python.backtest.multi_pair_engine import MultiPairBacktestEngine
    from python.models.trainer import train_all_models
    from python.models.model_registry import ModelRegistry
    from python.analysis.validation import compare_is_oos, print_validation_report

    logger.info("=== Overfitting Validation ===")

    # データロード
    all_features = {}
    all_m1 = {}
    all_m15 = {}

    for symbol in pairs:
        features_path = Path(__file__).parent.parent / "data" / "processed" / f"{symbol.lower()}_features.parquet"
        if not features_path.exists():
            logger.warning(f"{symbol}: features not found. Run 'features' step first.")
            continue
        all_features[symbol] = pd.read_parquet(features_path)
        try:
            all_m1[symbol] = load_processed(symbol, "M1")
        except FileNotFoundError:
            logger.warning(f"{symbol}: M1 data not found")
            continue
        try:
            all_m15[symbol] = load_processed(symbol, "M15")
        except FileNotFoundError:
            pass

    if not all_features:
        logger.error("No feature data available. Aborting validation.")
        return

    # 分割日を決定
    first_sym = next(iter(all_features))
    features_df = all_features[first_sym]
    if train_end_date:
        cutoff = pd.Timestamp(train_end_date)
    else:
        idx = features_df.index
        cutoff_pos = int(len(idx) * train_ratio)
        cutoff = idx[cutoff_pos]

    cutoff_str = str(cutoff.date())
    data_start = str(features_df.index[0].date())
    data_end = str(features_df.index[-1].date())
    logger.info(f"  Data range: {data_start} → {data_end}")
    logger.info(f"  Train cutoff: {cutoff_str} (ratio={train_ratio:.0%})")

    # --- Phase 1: 学習データだけでモデル学習 ---
    logger.info("\n--- Training on IN-SAMPLE data only ---")
    for symbol in all_features:
        feat = all_features[symbol]
        train_feat = feat[feat.index < cutoff]
        logger.info(f"  {symbol}: training on {len(train_feat)} rows (before {cutoff_str})")

        m1 = all_m1.get(symbol)
        train_m1 = None
        if m1 is not None:
            train_m1 = m1[m1.index < cutoff]

        m15 = all_m15.get(symbol)
        train_m15 = None
        if m15 is not None:
            train_m15 = m15[m15.index < cutoff]

        results = train_all_models(train_feat, symbol, m1_df=train_m1, m15_df=train_m15)
        for model_name, result in results.items():
            acc = result.get("accuracy", result.get("mae", "N/A"))
            logger.info(f"    {model_name}: {acc}")

    # --- Phase 2: IS バックテスト ---
    logger.info("\n--- In-Sample Backtest ---")
    registry_is = ModelRegistry()  # 新しく学習したモデルをロード

    is_features = {sym: df[df.index < cutoff] for sym, df in all_features.items()}
    is_m1 = {sym: df[df.index < cutoff] for sym, df in all_m1.items()}
    is_m15 = {sym: df[df.index < cutoff] for sym, df in all_m15.items()}

    engine_is = MultiPairBacktestEngine(pairs=list(is_features.keys()), initial_balance=initial_balance)
    engine_is.run(is_features, is_m1, is_m15, registry_is, use_meta_filter=use_meta_filter)

    is_port = engine_is.get_portfolio_summary().get("portfolio", {})
    logger.info(f"  IS: {is_port.get('total_trades', 0)} trades, "
               f"WR={is_port.get('win_rate', 0):.1%}, "
               f"PnL=${is_port.get('total_pnl', 0):.2f}")

    # --- Phase 3: OOS バックテスト ---
    logger.info("\n--- Out-of-Sample Backtest ---")
    registry_oos = ModelRegistry()  # 同じモデル（IS期間で学習済み）を使う

    oos_features = {sym: df[df.index >= cutoff] for sym, df in all_features.items()}
    oos_m1 = {sym: df[df.index >= cutoff] for sym, df in all_m1.items()}
    oos_m15 = {sym: df[df.index >= cutoff] for sym, df in all_m15.items()}

    # OOSデータが空のペアを除外
    oos_features = {sym: df for sym, df in oos_features.items() if len(df) > 100}
    if not oos_features:
        logger.error("OOS data too short. Increase data range or reduce train_ratio.")
        return

    for sym, df in oos_features.items():
        logger.info(f"  {sym}: {len(df)} OOS rows ({cutoff_str} →)")

    engine_oos = MultiPairBacktestEngine(pairs=list(oos_features.keys()), initial_balance=initial_balance)
    engine_oos.run(oos_features, oos_m1, oos_m15, registry_oos, use_meta_filter=use_meta_filter)

    oos_port = engine_oos.get_portfolio_summary().get("portfolio", {})
    logger.info(f"  OOS: {oos_port.get('total_trades', 0)} trades, "
               f"WR={oos_port.get('win_rate', 0):.1%}, "
               f"PnL=${oos_port.get('total_pnl', 0):.2f}")

    # --- Phase 4: 比較レポート ---
    comparison = compare_is_oos(
        engine_is.pair_trades,
        engine_oos.pair_trades,
        initial_balance,
        cutoff_str,
    )
    print_validation_report(comparison)

    # --- スプレッド統計（通貨別） ---
    logger.info("\n--- Spread Statistics (pips) ---")
    logger.info(f"  {'Pair':<10} {'Avg':>8} {'Min':>8} {'Max':>8} {'Trades':>8}")
    logger.info(f"  {'-'*42}")
    for sym in sorted(set(list(engine_is.pair_trades.keys()) + list(engine_oos.pair_trades.keys()))):
        dfs = []
        if sym in engine_is.pair_trades and not engine_is.pair_trades[sym].empty:
            dfs.append(engine_is.pair_trades[sym])
        if sym in engine_oos.pair_trades and not engine_oos.pair_trades[sym].empty:
            dfs.append(engine_oos.pair_trades[sym])
        if dfs:
            combined = pd.concat(dfs)
            if "spread_pips" in combined.columns:
                sp = combined["spread_pips"]
                logger.info(f"  {sym:<10} {sp.mean():>8.2f} {sp.min():>8.2f} {sp.max():>8.2f} {len(sp):>8d}")
            else:
                logger.info(f"  {sym:<10} {'N/A':>8} {'N/A':>8} {'N/A':>8} {len(combined):>8d}")

    # HTMLレポートも出力
    from python.backtest.metrics import compute_portfolio_metrics
    from python.backtest.visualizer import generate_html_report

    output_dir = Path(__file__).parent.parent / "data"
    output_dir.mkdir(parents=True, exist_ok=True)

    # IS レポート
    is_metrics = compute_portfolio_metrics(engine_is.pair_trades, initial_balance)
    generate_html_report(
        pair_equity=engine_is.pair_equity,
        pair_trades=engine_is.pair_trades,
        metrics=is_metrics,
        output_path=output_dir / "backtest_report_IS.html",
        initial_balance=initial_balance,
    )

    # OOS レポート
    oos_metrics = compute_portfolio_metrics(engine_oos.pair_trades, initial_balance)
    generate_html_report(
        pair_equity=engine_oos.pair_equity,
        pair_trades=engine_oos.pair_trades,
        metrics=oos_metrics,
        output_path=output_dir / "backtest_report_OOS.html",
        initial_balance=initial_balance,
    )

    logger.info(f"\n  Reports saved:")
    logger.info(f"    IS:  {output_dir / 'backtest_report_IS.html'}")
    logger.info(f"    OOS: {output_dir / 'backtest_report_OOS.html'}")


def step_stage1(pairs: list[str]):
    """Stage 1: Walk-Forward基本モデル学習。"""
    from python.data.preprocessor import load_processed
    from python.pipeline.stage1_trainer import Stage1Trainer

    logger.info("=== Stage 1: Walk-Forward Base Models ===")

    all_features = {}
    all_m1 = {}
    all_m15 = {}

    for symbol in pairs:
        features_path = Path(__file__).parent.parent / "data" / "processed" / f"{symbol.lower()}_features.parquet"
        if not features_path.exists():
            logger.warning(f"{symbol}: features not found. Run 'features' step first.")
            continue
        all_features[symbol] = pd.read_parquet(features_path)
        try:
            all_m1[symbol] = load_processed(symbol, "M1")
        except FileNotFoundError:
            pass
        try:
            all_m15[symbol] = load_processed(symbol, "M15")
        except FileNotFoundError:
            pass

    trainer = Stage1Trainer(pairs=list(all_features.keys()))
    trainer.run(all_features, all_m1, all_m15)


def step_stage2(pairs: list[str], initial_balance: float = 1000):
    """Stage 2: バックテスト + コンテキスト収集。"""
    from python.pipeline.stage2_collector import Stage2Collector
    from python.models.model_registry import ModelRegistry

    logger.info("=== Stage 2: Backtest + Context Collection ===")

    all_features = {}
    all_m1 = {}

    for symbol in pairs:
        features_path = Path(__file__).parent.parent / "data" / "processed" / f"{symbol.lower()}_features.parquet"
        if not features_path.exists():
            continue
        all_features[symbol] = pd.read_parquet(features_path)

    registry = ModelRegistry()
    collector = Stage2Collector(pairs=list(all_features.keys()), initial_balance=initial_balance)
    trade_context = collector.run(all_features, all_m1, registry)

    if not trade_context.empty:
        logger.info(f"Stage 2 complete: {len(trade_context)} trades collected")
    else:
        logger.warning("Stage 2: no trades collected")


def step_stage3(pairs: list[str]):
    """Stage 3: メタモデル学習。"""
    from python.pipeline.stage3_trainer import Stage3Trainer

    logger.info("=== Stage 3: Meta-Model Training ===")
    trainer = Stage3Trainer()
    result = trainer.run()
    logger.info(f"Stage 3 result: {result}")


def step_pipeline(pairs: list[str], initial_balance: float = 1000):
    """Stage 1 → 2 → 3 一括実行。"""
    logger.info("=== Full Pipeline: Stage 1 → 2 → 3 ===")
    step_stage1(pairs)
    step_stage2(pairs, initial_balance)
    step_stage3(pairs)
    logger.info("=== Full Pipeline Complete ===")


def main():
    parser = argparse.ArgumentParser(description="FX MultiStyle Pipeline")
    parser.add_argument("--step", choices=[
        "fetch", "process", "features", "train", "backtest", "validate",
        "stage1", "stage2", "stage3", "pipeline", "all",
    ], default="all", help="実行するステップ")
    parser.add_argument("--pairs", nargs="+", default=None, help="対象ペア (例: EURUSD GBPUSD)")
    parser.add_argument("--start-date", default=None, help="開始日 (YYYY-MM-DD)")
    parser.add_argument("--end-date", default=None, help="終了日 (YYYY-MM-DD)")
    parser.add_argument("--lookback-days", type=int, default=730, help="取得日数 (デフォルト: 730=2年)")
    parser.add_argument("--balance", type=float, default=None, help="初期残高 (デフォルト: config値)")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="学習データ割合 (validate用, デフォルト: 0.7)")
    parser.add_argument("--train-end-date", default=None, help="学習データ終了日 (validate用, YYYY-MM-DD)")
    parser.add_argument("--meta-filter", action="store_true", help="メタモデルフィルタを有効化")

    args = parser.parse_args()

    pairs = args.pairs or get_configured_pairs()
    logger.info(f"Target pairs: {pairs}")

    balance = args.balance or load_pair_config(pairs[0]).get("risk", {}).get("initial_balance", 10_000)

    if args.step in ("fetch", "all"):
        step_fetch(pairs, args.start_date, args.end_date, args.lookback_days)

    if args.step in ("process", "all"):
        step_process(pairs)

    if args.step in ("features", "all"):
        step_features(pairs)

    if args.step in ("train", "all"):
        step_train(pairs)

    if args.step in ("backtest", "all"):
        step_backtest(pairs, initial_balance=balance, use_meta_filter=args.meta_filter)

    if args.step == "validate":
        step_validate(
            pairs,
            initial_balance=balance,
            train_ratio=args.train_ratio,
            train_end_date=args.train_end_date,
            use_meta_filter=args.meta_filter,
        )

    if args.step == "stage1":
        step_stage1(pairs)

    if args.step == "stage2":
        step_stage2(pairs, initial_balance=balance)

    if args.step == "stage3":
        step_stage3(pairs)

    if args.step == "pipeline":
        step_pipeline(pairs, initial_balance=balance)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    main()
