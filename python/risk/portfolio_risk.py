"""ポートフォリオレベルのリスク管理。

ペア間相関を考慮した実効エクスポージャー計算、合計DD制限。
"""

import logging
from dataclasses import dataclass, field

import yaml
from pathlib import Path

logger = logging.getLogger(__name__)

PORTFOLIO_CONFIG = Path(__file__).parent.parent.parent / "config" / "portfolio.yaml"


def load_portfolio_config() -> dict:
    """ポートフォリオ設定を読み込み。"""
    if PORTFOLIO_CONFIG.exists():
        with open(PORTFOLIO_CONFIG) as f:
            return yaml.safe_load(f) or {}
    return {}


def get_correlation(sym_a: str, sym_b: str, correlations: dict) -> float:
    """2ペア間の相関係数を取得。"""
    if sym_a == sym_b:
        return 1.0
    key1 = f"{sym_a}_{sym_b}"
    key2 = f"{sym_b}_{sym_a}"
    return correlations.get(key1, correlations.get(key2, 0.0))


@dataclass
class PortfolioRiskManager:
    """ポートフォリオリスク管理。"""

    max_total_lots: float = 1.0
    max_correlated_exposure: float = 0.6
    max_portfolio_dd_pct: float = 5.0
    max_total_daily_loss_pct: float = 3.0
    correlations: dict = field(default_factory=dict)

    # 実行時状態
    initial_balance: float = 10_000.0
    total_equity: float = 0.0
    peak_equity: float = 0.0
    daily_pnl: float = 0.0
    _current_day: object = field(default=None, repr=False)

    # ペア別状態
    pair_lots: dict = field(default_factory=dict)       # {symbol: total_lots}
    pair_directions: dict = field(default_factory=dict)  # {symbol: net_direction}

    @classmethod
    def from_config(cls, initial_balance: float = 10_000) -> "PortfolioRiskManager":
        config = load_portfolio_config()
        mgr = cls(
            max_total_lots=config.get("max_total_lots", 1.0),
            max_correlated_exposure=config.get("max_correlated_exposure", 0.6),
            max_portfolio_dd_pct=config.get("max_portfolio_dd_pct", 5.0),
            max_total_daily_loss_pct=config.get("max_total_daily_loss_pct", 3.0),
            correlations=config.get("correlations", {}),
            initial_balance=initial_balance,
            total_equity=initial_balance,
            peak_equity=initial_balance,
        )
        return mgr

    def reset_daily(self, day):
        """日次リセット。"""
        if day != self._current_day:
            self.daily_pnl = 0.0
            self._current_day = day

    def can_open(self, symbol: str, direction: int, lots: float) -> tuple[bool, str]:
        """ポートフォリオレベルでの新規ポジション可否。"""
        # 合計ロットチェック
        total_lots = sum(self.pair_lots.values()) + lots
        if total_lots > self.max_total_lots:
            return False, "max_total_lots"

        # 日次損失チェック
        if self.total_equity > 0:
            daily_loss_pct = -self.daily_pnl / self.total_equity * 100
            if daily_loss_pct >= self.max_total_daily_loss_pct:
                return False, "max_total_daily_loss"

        # ポートフォリオDD
        if self.peak_equity > 0:
            dd_pct = (self.peak_equity - self.total_equity) / self.peak_equity * 100
            if dd_pct >= self.max_portfolio_dd_pct:
                return False, "max_portfolio_dd"

        # 相関エクスポージャー
        effective_exposure = self._calc_correlated_exposure(symbol, direction, lots)
        if effective_exposure > self.max_correlated_exposure:
            return False, "max_correlated_exposure"

        return True, ""

    def _calc_correlated_exposure(
        self, new_symbol: str, new_direction: int, new_lots: float,
    ) -> float:
        """相関を考慮した実効エクスポージャー。

        同方向で高相関のペアは合算、逆方向は相殺。
        """
        positions = dict(self.pair_lots)
        directions = dict(self.pair_directions)
        positions[new_symbol] = positions.get(new_symbol, 0) + new_lots
        directions[new_symbol] = new_direction

        effective = 0.0
        symbols = list(positions.keys())
        for i, sym_a in enumerate(symbols):
            lots_a = positions[sym_a]
            dir_a = directions.get(sym_a, 0)
            signed_a = lots_a * (1 if dir_a >= 0 else -1)

            for sym_b in symbols[i:]:
                lots_b = positions[sym_b]
                dir_b = directions.get(sym_b, 0)
                signed_b = lots_b * (1 if dir_b >= 0 else -1)

                corr = get_correlation(sym_a, sym_b, self.correlations)
                if sym_a == sym_b:
                    effective += abs(signed_a)
                else:
                    # 同方向+高正相関 → エクスポージャー増加
                    contribution = abs(signed_a * signed_b) * corr
                    if signed_a * signed_b > 0:
                        effective += contribution
                    else:
                        effective -= abs(contribution)

        return max(effective, 0.0)

    def on_open(self, symbol: str, direction: int, lots: float):
        """ポジションオープン通知。"""
        self.pair_lots[symbol] = self.pair_lots.get(symbol, 0) + lots
        self.pair_directions[symbol] = direction

    def on_close(self, symbol: str, direction: int, lots: float, pnl_usd: float):
        """ポジションクローズ通知。"""
        self.pair_lots[symbol] = max(0, self.pair_lots.get(symbol, 0) - lots)
        if self.pair_lots.get(symbol, 0) == 0:
            self.pair_lots.pop(symbol, None)
            self.pair_directions.pop(symbol, None)

        self.total_equity += pnl_usd
        self.daily_pnl += pnl_usd
        self.peak_equity = max(self.peak_equity, self.total_equity)

    def get_status(self) -> dict:
        """現在のポートフォリオ状態。"""
        dd_pct = 0.0
        if self.peak_equity > 0:
            dd_pct = (self.peak_equity - self.total_equity) / self.peak_equity * 100
        return {
            "total_equity": self.total_equity,
            "total_lots": sum(self.pair_lots.values()),
            "active_pairs": len(self.pair_lots),
            "drawdown_pct": dd_pct,
            "daily_pnl": self.daily_pnl,
            "can_trade": dd_pct < self.max_portfolio_dd_pct,
        }
