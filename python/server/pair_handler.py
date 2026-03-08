"""ペア別リクエストハンドラ。

MQL5 EAからのティックデータを受信し、
特徴量計算 → MLモデル推論 → シグナル返却。
"""

import logging
import time
from collections import deque

import numpy as np
import pandas as pd

from python.models.model_registry import ModelRegistry

logger = logging.getLogger(__name__)


class PairHandler:
    """ペア別のリアルタイムリクエスト処理。"""

    def __init__(self, symbol: str, config: dict, coordinator=None):
        self.symbol = symbol
        self.config = config
        self.coordinator = coordinator
        self.registry = ModelRegistry()

        pip_size = config.get("instrument", {}).get("pip_size", 0.0001)
        self.pip_size = pip_size
        self.min_confidence = config.get("entry_model", {}).get("min_confidence", 0.55)

        # M1バーバッファ（直近200本保持）
        self.bar_buffer: deque[dict] = deque(maxlen=200)
        self.last_bar_time = None

    def process_request(self, request: dict) -> dict:
        """リクエスト処理のメインルーター。"""
        action = request.get("action", "")

        if action == "tick":
            return self._handle_tick(request)
        elif action == "bar_close":
            return self._handle_bar_close(request)
        elif action == "status":
            return self._handle_status(request)
        elif action == "ping":
            return {"status": "ok", "timestamp": time.time()}
        else:
            return {"error": f"unknown action: {action}"}

    def _handle_tick(self, request: dict) -> dict:
        """ティックデータ受信。バーに集約して処理。"""
        bid = request.get("bid", 0.0)
        ask = request.get("ask", 0.0)
        spread = (ask - bid) / self.pip_size

        max_spread = self.config.get("risk", {}).get("max_spread_pips", 3.0)

        return {
            "action": "none",
            "spread_pips": spread,
            "spread_ok": spread <= max_spread,
        }

    def _handle_bar_close(self, request: dict) -> dict:
        """M1バー確定時の処理。シグナル生成。"""
        bar = {
            "time": request.get("time", ""),
            "open": request.get("open", 0.0),
            "high": request.get("high", 0.0),
            "low": request.get("low", 0.0),
            "close": request.get("close", 0.0),
            "volume": request.get("volume", 0),
        }
        self.bar_buffer.append(bar)

        # バッファが十分に溜まるまでシグナルなし
        if len(self.bar_buffer) < 50:
            return {
                "action": "none",
                "reason": "warming_up",
                "bars": len(self.bar_buffer),
            }

        # 特徴量生成 → 推論
        signal = self._generate_signal()

        # ポートフォリオ制約チェック
        if self.coordinator and signal.get("direction", 0) != 0:
            can_trade = self.coordinator.can_open(
                self.symbol,
                signal["direction"],
                self.config.get("instrument", {}).get("min_lot", 0.01),
            )
            if not can_trade:
                signal["direction"] = 0
                signal["reason"] = "portfolio_blocked"

        return signal

    def _generate_signal(self) -> dict:
        """バーバッファから特徴量を計算してMLシグナル生成。"""
        bars = list(self.bar_buffer)
        df = pd.DataFrame(bars)
        df["time"] = pd.to_datetime(df["time"])
        df = df.set_index("time")

        try:
            # 基本特徴量
            from python.features.base_features import add_all_base_features
            from python.strategy.meta_strategy import compute_rolling_atr_pips, classify_style_by_atr
            from python.models.volatility_thresholds import load_thresholds

            df = add_all_base_features(df, pip_size=self.pip_size)

            # ATRベーススタイル選択
            atr_pips = compute_rolling_atr_pips(df, self.pip_size)
            thresholds = load_thresholds() or {}
            pair_data = thresholds.get(self.symbol, {})
            boundaries = pair_data.get("style_boundaries", {"scalp_max_atr": 5.0, "swing_min_atr": 10.0})

            last_atr = atr_pips.iloc[-1] if not atr_pips.empty else 5.0
            styles = classify_style_by_atr(atr_pips.iloc[[-1]], boundaries)
            style = styles.iloc[0] if not styles.empty else "daytrading"

            # エントリーモデル推論（選択されたスタイル）
            entry_model = self.registry.get_entry_model(self.symbol, style)
            if entry_model.is_trained:
                dirs, confs = entry_model.predict(df.iloc[[-1]])
                direction = int(dirs[0])
                confidence = float(confs[0])
            else:
                direction = 0
                confidence = 0.0

            # SLモデル推論
            sl_pips = 15.0
            sl_model = self.registry.get_sl_model(self.symbol)
            if sl_model.is_trained:
                sl_pred = sl_model.predict(df.iloc[[-1]])
                sl_pips = float(sl_pred[0])

            # 信頼度閾値チェック
            if confidence < self.min_confidence:
                direction = 0

            # スタイル別SL/TP倍率
            style_mults = {
                "scalp": {"sl": 1.0, "tp": 1.5},
                "daytrading": {"sl": 1.5, "tp": 2.0},
                "swing": {"sl": 2.5, "tp": 4.0},
            }
            mults = style_mults.get(style, style_mults["daytrading"])
            final_sl = sl_pips * mults["sl"]
            final_tp = sl_pips * mults["tp"]

            # メタモデルフィルタ
            if direction != 0:
                meta_model = self.registry.get_meta_model()
                if meta_model.is_trained:
                    import numpy as np
                    last_ts = df.index[-1]
                    hour = last_ts.hour
                    dow = last_ts.dayofweek

                    context = {
                        "s1_confidence": confidence,
                        "s1_direction": direction,
                        "style_scalp": 1 if style == "scalp" else 0,
                        "style_daytrading": 1 if style == "daytrading" else 0,
                        "style_swing": 1 if style == "swing" else 0,
                        "hour_sin": np.sin(2 * np.pi * hour / 24),
                        "hour_cos": np.cos(2 * np.pi * hour / 24),
                        "dow_sin": np.sin(2 * np.pi * dow / 5),
                        "dow_cos": np.cos(2 * np.pi * dow / 5),
                        "atr_percentile": 0,
                        "bb_width": 0,
                    }
                    quality = meta_model.predict_single(context)
                    if quality < meta_model.min_quality_score:
                        direction = 0

            return {
                "action": "signal" if direction != 0 else "none",
                "direction": direction,
                "confidence": confidence,
                "style": style,
                "sl_pips": final_sl,
                "tp_pips": final_tp,
                "lots": self.config.get("instrument", {}).get("min_lot", 0.01),
            }

        except Exception as e:
            logger.error(f"{self.symbol}: signal generation error: {e}")
            return {"action": "none", "error": str(e)}

    def _handle_status(self, request: dict) -> dict:
        """ステータス問い合わせ。"""
        portfolio_status = {}
        if self.coordinator:
            portfolio_status = self.coordinator.get_status()

        return {
            "symbol": self.symbol,
            "bars_buffered": len(self.bar_buffer),
            "portfolio": portfolio_status,
        }
