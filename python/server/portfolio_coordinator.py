"""リアルタイム ポートフォリオ調整。

複数ペアのサーバーから呼ばれ、ポートフォリオレベルのリスク管理を行う。
"""

import logging
import threading

from python.risk.portfolio_risk import PortfolioRiskManager

logger = logging.getLogger(__name__)


class PortfolioCoordinator:
    """スレッドセーフなポートフォリオ調整器。"""

    def __init__(self, initial_balance: float = 10_000):
        self.risk_mgr = PortfolioRiskManager.from_config(initial_balance)
        self._lock = threading.Lock()

    def can_open(self, symbol: str, direction: int, lots: float) -> bool:
        """新規ポジションをポートフォリオレベルで許可するか。"""
        with self._lock:
            allowed, reason = self.risk_mgr.can_open(symbol, direction, lots)
            if not allowed:
                logger.info(f"Portfolio blocked {symbol} {direction}: {reason}")
            return allowed

    def on_open(self, symbol: str, direction: int, lots: float):
        """ポジションオープン通知。"""
        with self._lock:
            self.risk_mgr.on_open(symbol, direction, lots)

    def on_close(self, symbol: str, direction: int, lots: float, pnl_usd: float):
        """ポジションクローズ通知。"""
        with self._lock:
            self.risk_mgr.on_close(symbol, direction, lots, pnl_usd)

    def get_status(self) -> dict:
        """現在の状態。"""
        with self._lock:
            return self.risk_mgr.get_status()
