"""ペア別リスク管理。

ペア単位の日次損失上限、最大ポジション数、スプレッドフィルターを管理。
"""

import logging
from dataclasses import dataclass, field

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class PairRiskState:
    """ペア別リスク状態。"""

    symbol: str
    initial_balance: float = 10_000.0
    max_positions: int = 5
    max_same_direction: int = 3
    max_daily_loss_pct: float = 2.0
    max_daily_trades: int = 50
    max_spread_pips: float = 3.0
    max_drawdown_pct: float = 10.0

    # 実行時状態
    current_balance: float = 0.0
    daily_pnl: float = 0.0
    daily_trades: int = 0
    open_positions: int = 0
    open_long: int = 0
    open_short: int = 0
    peak_balance: float = 0.0
    _current_day: object = field(default=None, repr=False)

    def __post_init__(self):
        self.current_balance = self.initial_balance
        self.peak_balance = self.initial_balance

    @classmethod
    def from_config(cls, symbol: str, config: dict) -> "PairRiskState":
        risk = config.get("risk", {})
        return cls(
            symbol=symbol,
            initial_balance=risk.get("initial_balance", 10_000),
            max_positions=risk.get("max_positions", 5),
            max_same_direction=risk.get("max_same_direction", 3),
            max_daily_loss_pct=risk.get("max_daily_loss_pct", 2.0),
            max_daily_trades=risk.get("max_daily_trades", 50),
            max_spread_pips=risk.get("max_spread_pips", 3.0),
            max_drawdown_pct=risk.get("max_drawdown_pct", 10.0),
        )

    def reset_daily(self, day):
        """日次リセット。"""
        if day != self._current_day:
            self.daily_pnl = 0.0
            self.daily_trades = 0
            self._current_day = day

    def can_open(self, direction: int, spread_pips: float = 0.0) -> tuple[bool, str]:
        """新規ポジション可否判定。"""
        if self.open_positions >= self.max_positions:
            return False, "max_positions"

        if direction == 1 and self.open_long >= self.max_same_direction:
            return False, "max_same_direction_long"
        if direction == -1 and self.open_short >= self.max_same_direction:
            return False, "max_same_direction_short"

        if self.daily_trades >= self.max_daily_trades:
            return False, "max_daily_trades"

        if self.current_balance > 0:
            daily_loss_pct = -self.daily_pnl / self.current_balance * 100
            if daily_loss_pct >= self.max_daily_loss_pct:
                return False, "max_daily_loss"

        # ドローダウンチェック
        if self.peak_balance > 0:
            dd_pct = (self.peak_balance - self.current_balance) / self.peak_balance * 100
            if dd_pct >= self.max_drawdown_pct:
                return False, "max_drawdown"

        if spread_pips > self.max_spread_pips:
            return False, "spread_too_wide"

        return True, ""

    def on_open(self, direction: int):
        """ポジションオープン時更新。"""
        self.open_positions += 1
        self.daily_trades += 1
        if direction == 1:
            self.open_long += 1
        else:
            self.open_short += 1

    def on_close(self, direction: int, pnl_usd: float):
        """ポジションクローズ時更新。"""
        self.open_positions -= 1
        if direction == 1:
            self.open_long -= 1
        else:
            self.open_short -= 1

        self.current_balance += pnl_usd
        self.daily_pnl += pnl_usd
        self.peak_balance = max(self.peak_balance, self.current_balance)
