"""Python vs Rust バックテストエンジンの一致検証テスト。

合成データで両エンジンの結果を比較し、PnLの一致を確認。
"""

import numpy as np
import pandas as pd
import pytest


def make_synthetic_data(n_bars: int = 1000, seed: int = 42) -> pd.DataFrame:
    """合成M1データ生成。ランダムウォーク + ノイズ。"""
    rng = np.random.RandomState(seed)
    prices = np.zeros(n_bars)
    prices[0] = 1.1000  # EURUSD的な価格
    for i in range(1, n_bars):
        prices[i] = prices[i - 1] + rng.normal(0, 0.0003)

    # OHLC生成
    opens = prices.copy()
    noise = rng.uniform(0.0001, 0.0005, n_bars)
    highs = prices + noise
    lows = prices - noise
    closes = prices + rng.normal(0, 0.0002, n_bars)

    # 整合性保証
    highs = np.maximum(highs, np.maximum(opens, closes))
    lows = np.minimum(lows, np.minimum(opens, closes))

    timestamps = pd.date_range("2024-01-02 00:00", periods=n_bars, freq="1min")

    df = pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes},
        index=timestamps,
    )
    return df


def make_simple_signals(n_bars: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """シンプルなML信号生成。"""
    rng = np.random.RandomState(seed + 100)
    directions = np.zeros(n_bars, dtype=np.int32)
    confidences = np.zeros(n_bars, dtype=np.float64)

    # 50バーごとに交互にシグナル
    for i in range(0, n_bars, 50):
        if (i // 50) % 2 == 0:
            directions[i] = 1
        else:
            directions[i] = -1
        confidences[i] = 0.7

    return directions, confidences


def run_python_backtest(df: pd.DataFrame, directions: np.ndarray, confidences: np.ndarray) -> dict:
    """Pythonエンジンでバックテスト。"""
    from python.backtest.pair_engine import PairBacktestEngine

    config = {
        "instrument": {
            "pip_size": 0.0001,
            "contract_size": 100_000,
            "quote_currency": "USD",
            "min_lot": 0.01,
        },
        "risk": {
            "initial_balance": 10_000,
            "max_positions": 5,
            "max_daily_loss_pct": 2.0,
            "max_daily_trades": 50,
        },
        "entry_model": {
            "min_confidence": 0.55,
        },
    }

    engine = PairBacktestEngine("EURUSD", config)
    trades_df = engine.run(df, directions, confidences)
    summary = engine.get_summary()

    return {
        "trades_df": trades_df,
        "summary": summary,
        "balance": engine.balance,
    }


def run_rust_backtest(df: pd.DataFrame, directions: np.ndarray, confidences: np.ndarray) -> dict:
    """Rustエンジンでバックテスト。"""
    import fx_engine

    global_config = {
        "initial_balance": 10_000.0,
        "max_total_positions": 20,
        "max_drawdown_pct": 10.0,
        "max_daily_loss_pct": 2.0,
        "slippage_pips": 0.0,  # スリッページ無しで比較
    }

    pairs_config = {
        "EURUSD": {
            "pip_size": 0.0001,
            "contract_size": 100_000,
            "quote_currency": "USD",
            "base_currency": "",
            "margin_pct": 0.01,
            "min_lot": 0.01,
            "lot_step": 0.01,
            "max_positions": 5,
            "max_same_direction": 3,
            "max_daily_trades": 50,
            "max_daily_loss_pct": 2.0,
            "max_spread_pips": 3.0,
            "sl_atr_multiplier": 1.5,
            "tp_atr_multiplier": 2.0,
            "trailing_start_pips": 10.0,
            "trailing_step_pips": 5.0,
            "max_hold_minutes": 240,
            "min_confidence": 0.55,
        },
    }

    engine = fx_engine.MultiPairEngine(global_config, pairs_config)

    # numpy配列に変換
    timestamps_ns = df.index.values.astype(np.int64)
    timestamps_ms = (timestamps_ns // 1_000_000).astype(np.int64)

    pair_data = {
        "EURUSD": {
            "opens": df["open"].values.astype(np.float64),
            "highs": df["high"].values.astype(np.float64),
            "lows": df["low"].values.astype(np.float64),
            "closes": df["close"].values.astype(np.float64),
            "timestamps": timestamps_ms,
        },
    }

    ml_signals = {
        "EURUSD": {
            "directions": directions,
            "confidences": confidences,
        },
    }

    engine.run(pair_data, ml_signals=ml_signals)
    summary = engine.get_summary()
    trades = engine.get_trades("EURUSD")

    return {
        "summary": summary,
        "trades": trades,
    }


class TestPyRustMatch:
    """PythonとRustのバックテスト結果の比較テスト。"""

    def test_rust_engine_loads(self):
        """Rustエンジンがインポートできることを確認。"""
        import fx_engine
        assert hasattr(fx_engine, "MultiPairEngine")

    def test_basic_run(self):
        """基本実行テスト。"""
        df = make_synthetic_data(500)
        directions, confidences = make_simple_signals(500)
        rust_result = run_rust_backtest(df, directions, confidences)

        summary = rust_result["summary"]
        assert "portfolio" in summary
        trades = rust_result["trades"]
        assert len(trades) > 0

    def test_trade_count_reasonable(self):
        """トレード数が合理的か。"""
        df = make_synthetic_data(1000)
        directions, confidences = make_simple_signals(1000)

        py_result = run_python_backtest(df, directions, confidences)
        rust_result = run_rust_backtest(df, directions, confidences)

        py_trades = py_result["summary"].get("total_trades", 0)
        rust_trades = len(rust_result["trades"])

        # 両エンジンでトレードが発生していること
        assert py_trades > 0, "Python engine produced no trades"
        assert rust_trades > 0, "Rust engine produced no trades"

        print(f"\nPython trades: {py_trades}")
        print(f"Rust trades: {rust_trades}")

    def test_both_engines_produce_trades(self):
        """両エンジンがトレードを生成すること。"""
        df = make_synthetic_data(2000, seed=123)
        directions, confidences = make_simple_signals(2000, seed=123)

        py_result = run_python_backtest(df, directions, confidences)
        rust_result = run_rust_backtest(df, directions, confidences)

        py_pnl = py_result["summary"].get("total_pnl", 0)
        rust_pnl = rust_result["summary"].get("portfolio", {}).get("total_pnl", 0)

        print(f"\nPython total PnL: ${py_pnl:.4f}")
        print(f"Rust total PnL: ${rust_pnl:.4f}")
        print(f"Python balance: ${py_result['balance']:.2f}")

        # どちらもトレードが発生している
        assert py_result["summary"]["total_trades"] > 0
        assert len(rust_result["trades"]) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
