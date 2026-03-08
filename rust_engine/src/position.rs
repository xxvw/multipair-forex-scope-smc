use crate::instrument::InstrumentSpec;
use crate::pnl;

/// ポジションの状態（バーベース、簡略化版）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PositionState {
    Open,
    Trailing,
    Closed,
}

/// 決済理由。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CloseReason {
    StopLoss,
    TakeProfit,
    TrailingStop,
    TimeLimit,
    SignalExit,
    BacktestEnd,
}

impl CloseReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            CloseReason::StopLoss => "SL",
            CloseReason::TakeProfit => "TP",
            CloseReason::TrailingStop => "TRAIL",
            CloseReason::TimeLimit => "TIME",
            CloseReason::SignalExit => "SIGNAL",
            CloseReason::BacktestEnd => "END",
        }
    }
}

/// ポジションコンテキスト。
#[derive(Debug, Clone)]
pub struct Position {
    pub ticket: i32,
    pub direction: i32,   // 1=Buy, -1=Sell
    pub lots: f64,
    pub entry_price: f64,
    pub entry_time_ms: i64,
    pub sl: f64,
    pub tp: f64,
    pub state: PositionState,
    pub close_price: f64,
    pub close_time_ms: i64,
    pub close_reason: CloseReason,
    pub mfe: f64,         // 最大含み益 (pips)
    pub mae: f64,         // 最大含み損 (pips)
    pub pnl_pips: f64,
    pub trailing_sl: f64, // トレーリングSL価格
}

impl Position {
    pub fn new(
        ticket: i32,
        direction: i32,
        lots: f64,
        entry_price: f64,
        entry_time_ms: i64,
        sl: f64,
        tp: f64,
    ) -> Self {
        Self {
            ticket,
            direction,
            lots,
            entry_price,
            entry_time_ms,
            sl,
            tp,
            state: PositionState::Open,
            close_price: 0.0,
            close_time_ms: 0,
            close_reason: CloseReason::BacktestEnd,
            mfe: 0.0,
            mae: 0.0,
            pnl_pips: 0.0,
            trailing_sl: sl,
        }
    }

    pub fn is_open(&self) -> bool {
        self.state != PositionState::Closed
    }

    pub fn is_closed(&self) -> bool {
        self.state == PositionState::Closed
    }

    /// M1バーでポジションを更新。SL/TP判定はHigh/Lowで行う。
    ///
    /// 戻り値: true = このバーで決済された
    pub fn update_bar(
        &mut self,
        spec: &InstrumentSpec,
        high: f64,
        low: f64,
        close: f64,
        ts: i64,
        max_hold_ms: i64,
        trailing_start_pips: f64,
        trailing_step_pips: f64,
    ) -> bool {
        if self.is_closed() {
            return false;
        }

        // 含み益/損をpipsで計算
        let (favorable, adverse) = if self.direction == 1 {
            // Buy: high=best, low=worst
            (
                pnl::price_diff_to_pips(spec, high - self.entry_price),
                pnl::price_diff_to_pips(spec, self.entry_price - low),
            )
        } else {
            // Sell: low=best, high=worst
            (
                pnl::price_diff_to_pips(spec, self.entry_price - low),
                pnl::price_diff_to_pips(spec, high - self.entry_price),
            )
        };

        // MFE/MAE更新
        if favorable > self.mfe {
            self.mfe = favorable;
        }
        if adverse > self.mae {
            self.mae = adverse;
        }

        // --- SL判定（保守的: SLヒットを優先チェック） ---
        let sl_hit = if self.direction == 1 {
            low <= self.trailing_sl
        } else {
            high >= self.trailing_sl
        };

        if sl_hit {
            let reason = if self.state == PositionState::Trailing {
                CloseReason::TrailingStop
            } else {
                CloseReason::StopLoss
            };
            self.close(spec, self.trailing_sl, ts, reason);
            return true;
        }

        // --- TP判定 ---
        let tp_hit = if self.direction == 1 {
            high >= self.tp
        } else {
            low <= self.tp
        };

        if tp_hit {
            self.close(spec, self.tp, ts, CloseReason::TakeProfit);
            return true;
        }

        // --- 保有時間制限 ---
        if max_hold_ms > 0 && (ts - self.entry_time_ms) >= max_hold_ms {
            self.close(spec, close, ts, CloseReason::TimeLimit);
            return true;
        }

        // --- トレーリングストップ更新 ---
        if self.mfe >= trailing_start_pips && trailing_start_pips > 0.0 {
            self.state = PositionState::Trailing;
            let new_trail = if self.direction == 1 {
                high - trailing_step_pips * spec.pip_size
            } else {
                low + trailing_step_pips * spec.pip_size
            };

            // トレーリングSLは有利方向にのみ移動
            if self.direction == 1 && new_trail > self.trailing_sl {
                self.trailing_sl = new_trail;
            } else if self.direction == -1 && new_trail < self.trailing_sl {
                self.trailing_sl = new_trail;
            }
        }

        false
    }

    /// ポジション決済。
    fn close(
        &mut self,
        spec: &InstrumentSpec,
        price: f64,
        ts: i64,
        reason: CloseReason,
    ) {
        self.close_price = price;
        self.close_time_ms = ts;
        self.close_reason = reason;
        self.state = PositionState::Closed;
        self.pnl_pips = if self.direction == 1 {
            pnl::price_diff_to_pips(spec, price - self.entry_price)
        } else {
            pnl::price_diff_to_pips(spec, self.entry_price - price)
        };
    }

    /// 強制決済（バックテスト終了時等）。
    pub fn force_close(&mut self, spec: &InstrumentSpec, price: f64, ts: i64) {
        if self.is_open() {
            self.close(spec, price, ts, CloseReason::BacktestEnd);
        }
    }

    /// PnLをUSDで取得。
    pub fn pnl_usd(&self, spec: &InstrumentSpec) -> f64 {
        pnl::pnl_usd(spec, self.pnl_pips, self.lots, self.close_price)
    }

    /// 未決済PnLをUSDで取得。
    pub fn floating_pnl_usd(&self, spec: &InstrumentSpec, current_price: f64) -> f64 {
        if self.is_closed() {
            return 0.0;
        }
        let pips = if self.direction == 1 {
            pnl::price_diff_to_pips(spec, current_price - self.entry_price)
        } else {
            pnl::price_diff_to_pips(spec, self.entry_price - current_price)
        };
        pnl::pnl_usd(spec, pips, self.lots, current_price)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_position_sl_hit_buy() {
        let spec = InstrumentSpec::eurusd();
        let mut pos = Position::new(1, 1, 0.1, 1.0850, 0, 1.0840, 1.0870);

        // バー: low=1.0839 → SLヒット
        let closed = pos.update_bar(&spec, 1.0855, 1.0839, 1.0842, 1000, 0, 0.0, 0.0);
        assert!(closed);
        assert_eq!(pos.close_reason, CloseReason::StopLoss);
        assert!((pos.pnl_pips - (-10.0)).abs() < 0.1);
    }

    #[test]
    fn test_position_tp_hit_buy() {
        let spec = InstrumentSpec::eurusd();
        let mut pos = Position::new(1, 1, 0.1, 1.0850, 0, 1.0840, 1.0870);

        // バー: high=1.0871 → TPヒット
        let closed = pos.update_bar(&spec, 1.0871, 1.0848, 1.0865, 1000, 0, 0.0, 0.0);
        assert!(closed);
        assert_eq!(pos.close_reason, CloseReason::TakeProfit);
        assert!((pos.pnl_pips - 20.0).abs() < 0.1);
    }

    #[test]
    fn test_position_time_limit() {
        let spec = InstrumentSpec::eurusd();
        let mut pos = Position::new(1, 1, 0.1, 1.0850, 0, 1.0840, 1.0870);

        // 1時間経過
        let max_hold = 3_600_000; // 1h in ms
        let closed = pos.update_bar(&spec, 1.0855, 1.0845, 1.0852, max_hold, max_hold, 0.0, 0.0);
        assert!(closed);
        assert_eq!(pos.close_reason, CloseReason::TimeLimit);
    }

    #[test]
    fn test_trailing_stop() {
        let spec = InstrumentSpec::eurusd();
        let mut pos = Position::new(1, 1, 0.1, 1.0850, 0, 1.0840, 1.0900);

        // 10pips上昇 → trailing_start=10, trail_step=5 → トレーリング開始
        let closed = pos.update_bar(&spec, 1.0865, 1.0848, 1.0860, 1000, 0, 10.0, 5.0);
        assert!(!closed);
        assert_eq!(pos.state, PositionState::Trailing);
        // trailing_sl = 1.0865 - 5*0.0001 = 1.0860
        assert!((pos.trailing_sl - 1.0860).abs() < 0.00001);
    }

    #[test]
    fn test_mfe_mae_tracking() {
        let spec = InstrumentSpec::eurusd();
        let mut pos = Position::new(1, 1, 0.1, 1.0850, 0, 1.0830, 1.0900);

        pos.update_bar(&spec, 1.0870, 1.0845, 1.0860, 1000, 0, 0.0, 0.0);
        assert!((pos.mfe - 20.0).abs() < 0.1);  // high - entry = 20 pips
        assert!((pos.mae - 5.0).abs() < 0.1);   // entry - low = 5 pips
    }
}
