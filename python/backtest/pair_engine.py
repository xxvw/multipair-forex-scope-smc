"""シングルペア Pythonバーレベル バックテストエンジン。

M1バーを順次処理し、ML信号に基づいてポジションを管理。
Rustエンジンの検証用 + 開発プロトタイプ。
"""

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class Trade:
    ticket: int
    symbol: str
    direction: int
    lots: float
    entry_price: float
    entry_time: pd.Timestamp
    sl: float
    tp: float
    close_price: float = 0.0
    close_time: pd.Timestamp | None = None
    pnl_pips: float = 0.0
    pnl_usd: float = 0.0
    close_reason: str = ""
    mfe: float = 0.0
    mae: float = 0.0
    spread_pips: float = 0.0
    is_open: bool = True


class PairBacktestEngine:
    """シングルペア バーレベル バックテスト。"""

    def __init__(self, symbol: str, config: dict):
        self.symbol = symbol
        self.pip_size = config.get("instrument", {}).get("pip_size", 0.0001)
        self.contract_size = config.get("instrument", {}).get("contract_size", 100_000)
        self.quote_currency = config.get("instrument", {}).get("quote_currency", "USD")

        risk = config.get("risk", {})
        self.initial_balance = risk.get("initial_balance", 1_000)
        self.max_positions = risk.get("max_positions", 5)
        self.max_daily_loss_pct = risk.get("max_daily_loss_pct", 2.0)
        self.max_daily_trades = risk.get("max_daily_trades", 50)
        self.lot_size = config.get("instrument", {}).get("min_lot", 0.01)
        self.min_confidence = config.get("entry_model", {}).get("min_confidence", 0.55)
        self.max_spread_pips = risk.get("max_spread_pips", 3.0)

        # CM5: スプレッドをエントリー価格に反映
        backtest_cfg = config.get("backtest", {})
        self.deduct_spread = backtest_cfg.get("deduct_spread", True)

        self.balance = self.initial_balance
        self.equity = self.initial_balance
        self.trades: list[Trade] = []
        self.open_positions: list[Trade] = []
        self.equity_curve: list[tuple[pd.Timestamp, float]] = []
        self._next_ticket = 1
        self._daily_pnl = 0.0
        self._daily_trades = 0
        self._current_day = None

    def pip_value(self, price: float) -> float:
        tick_val = self.pip_size * self.contract_size
        if self.quote_currency == "USD":
            return tick_val
        return tick_val / max(price, 0.001)

    def _estimate_spread(self, high: float, low: float, ts: pd.Timestamp) -> float:
        """M1バーのrangeとセッションからスプレッドを推定（pips）。"""
        bar_range_pips = (high - low) / self.pip_size
        # バーレンジの20%をベースに（M1の場合rangeの大部分がスプレッド影響）
        base = max(0.3, bar_range_pips * 0.2)
        # セッション補正
        hour = ts.hour
        if 7 <= hour < 16:      # London
            mult = 1.0
        elif 13 <= hour < 22:   # NY
            mult = 1.0
        elif 0 <= hour < 7:     # Asian
            mult = 1.3
        else:                   # Late session
            mult = 1.8
        spread = round(base * mult, 2)
        return min(spread, self.max_spread_pips)

    def run(
        self,
        df: pd.DataFrame,
        directions: np.ndarray,
        confidences: np.ndarray,
        sl_pips: np.ndarray | None = None,
        tp_pips: np.ndarray | None = None,
    ) -> pd.DataFrame:
        """バックテスト実行。

        Args:
            df: M1 OHLCVデータ
            directions: 1=buy, -1=sell, 0=no signal
            confidences: 信頼度
            sl_pips: SL距離（pips）
            tp_pips: TP距離（pips）
        """
        n = len(df)
        default_sl = 15.0
        default_tp = 25.0

        for i in range(n):
            ts = df.index[i]
            o, h, l, c = df["open"].iloc[i], df["high"].iloc[i], df["low"].iloc[i], df["close"].iloc[i]

            # 日次リセット
            day = ts.date()
            if day != self._current_day:
                self._daily_pnl = 0.0
                self._daily_trades = 0
                self._current_day = day

            # ポジション更新
            self._update_positions(h, l, c, ts)

            # エントリー判定
            direction = int(directions[i])
            confidence = float(confidences[i])

            if direction != 0 and confidence >= self.min_confidence and self._can_trade():
                sl = float(sl_pips[i]) if sl_pips is not None else default_sl
                tp = float(tp_pips[i]) if tp_pips is not None else default_tp
                spread = self._estimate_spread(h, l, ts)
                self._open_position(direction, o, ts, sl, tp, spread)

            # エクイティ記録（5分ごと）
            if i % 5 == 0:
                floating = sum(self._floating_pnl(t, c) for t in self.open_positions)
                self.equity = self.balance + floating
                self.equity_curve.append((ts, self.equity))

        # 残ポジション決済
        if n > 0:
            last_close = df["close"].iloc[-1]
            last_ts = df.index[-1]
            for t in list(self.open_positions):
                self._close_position(t, last_close, last_ts, "END")

        return self.get_trades_df()

    def _update_positions(self, high: float, low: float, close: float, ts: pd.Timestamp):
        for t in list(self.open_positions):
            # MFE/MAE
            if t.direction == 1:
                excursion = (high - t.entry_price) / self.pip_size
                adverse = (t.entry_price - low) / self.pip_size
            else:
                excursion = (t.entry_price - low) / self.pip_size
                adverse = (high - t.entry_price) / self.pip_size
            t.mfe = max(t.mfe, excursion)
            t.mae = max(t.mae, adverse)

            # SLチェック
            if t.direction == 1 and low <= t.sl:
                self._close_position(t, t.sl, ts, "SL")
            elif t.direction == -1 and high >= t.sl:
                self._close_position(t, t.sl, ts, "SL")
            # TPチェック
            elif t.direction == 1 and high >= t.tp:
                self._close_position(t, t.tp, ts, "TP")
            elif t.direction == -1 and low <= t.tp:
                self._close_position(t, t.tp, ts, "TP")

    def _can_trade(self) -> bool:
        if len(self.open_positions) >= self.max_positions:
            return False
        if self._daily_trades >= self.max_daily_trades:
            return False
        if self.balance > 0 and (-self._daily_pnl / self.balance * 100) >= self.max_daily_loss_pct:
            return False
        return True

    def _open_position(self, direction: int, price: float, ts: pd.Timestamp,
                       sl_pips: float, tp_pips: float, spread_pips: float = 0.0):
        # CM5: スプレッドをエントリー価格に反映（buy=ask, sell=bid）
        if self.deduct_spread and spread_pips > 0:
            spread_price = spread_pips * self.pip_size
            if direction == 1:
                price += spread_price   # Buy at ask
            else:
                price -= spread_price   # Sell at bid

        if direction == 1:
            sl = price - sl_pips * self.pip_size
            tp = price + tp_pips * self.pip_size
        else:
            sl = price + sl_pips * self.pip_size
            tp = price - tp_pips * self.pip_size

        trade = Trade(
            ticket=self._next_ticket,
            symbol=self.symbol,
            direction=direction,
            lots=self.lot_size,
            entry_price=price,
            entry_time=ts,
            sl=sl,
            tp=tp,
            spread_pips=spread_pips,
        )
        self._next_ticket += 1
        self.open_positions.append(trade)
        self._daily_trades += 1

    def _close_position(self, trade: Trade, price: float, ts: pd.Timestamp, reason: str):
        if not trade.is_open:
            return
        trade.close_price = price
        trade.close_time = ts
        trade.close_reason = reason
        trade.is_open = False

        if trade.direction == 1:
            trade.pnl_pips = (price - trade.entry_price) / self.pip_size
        else:
            trade.pnl_pips = (trade.entry_price - price) / self.pip_size

        pv = self.pip_value(price)
        trade.pnl_usd = trade.pnl_pips * trade.lots * pv

        self.balance += trade.pnl_usd
        self._daily_pnl += trade.pnl_usd
        self.trades.append(trade)
        self.open_positions.remove(trade)

    def _floating_pnl(self, trade: Trade, price: float) -> float:
        if trade.direction == 1:
            pips = (price - trade.entry_price) / self.pip_size
        else:
            pips = (trade.entry_price - price) / self.pip_size
        return pips * trade.lots * self.pip_value(price)

    def get_trades_df(self) -> pd.DataFrame:
        if not self.trades:
            return pd.DataFrame()
        records = []
        for t in self.trades:
            records.append({
                "ticket": t.ticket, "symbol": t.symbol, "direction": t.direction,
                "lots": t.lots, "entry_price": t.entry_price, "entry_time": t.entry_time,
                "close_price": t.close_price, "close_time": t.close_time,
                "pnl_pips": t.pnl_pips, "pnl_usd": t.pnl_usd,
                "close_reason": t.close_reason, "mfe": t.mfe, "mae": t.mae,
                "spread_pips": t.spread_pips,
            })
        return pd.DataFrame(records)

    def get_summary(self) -> dict:
        if not self.trades:
            return {"total_trades": 0}
        pnls = [t.pnl_usd for t in self.trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]

        peak = self.initial_balance
        max_dd = 0.0
        equity = self.initial_balance
        for p in pnls:
            equity += p
            peak = max(peak, equity)
            dd = peak - equity
            max_dd = max(max_dd, dd)

        spreads = [t.spread_pips for t in self.trades]

        return {
            "total_trades": len(self.trades),
            "winning_trades": len(wins),
            "losing_trades": len(losses),
            "win_rate": len(wins) / len(self.trades) if self.trades else 0,
            "total_pnl": sum(pnls),
            "avg_pnl": np.mean(pnls),
            "max_drawdown_usd": max_dd,
            "max_drawdown_pct": max_dd / peak * 100 if peak > 0 else 0,
            "profit_factor": sum(wins) / abs(sum(losses)) if losses else float("inf"),
            "final_balance": self.balance,
            "spread_avg": np.mean(spreads) if spreads else 0,
            "spread_min": min(spreads) if spreads else 0,
            "spread_max": max(spreads) if spreads else 0,
        }
