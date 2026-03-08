/// ペア別アカウント状態。
#[derive(Debug, Clone)]
pub struct AccountState {
    pub balance: f64,
    pub equity: f64,
    pub total_pnl: f64,
    pub total_trades: i32,
    pub winning_trades: i32,
    pub losing_trades: i32,
    pub daily_pnl: f64,
    pub daily_trades: i32,
    pub daily_start_equity: f64,
    pub current_day_ms: i64,
    pub peak_equity: f64,
    pub max_drawdown_usd: f64,
    pub max_drawdown_pct: f64,
}

impl AccountState {
    pub fn new(initial_balance: f64) -> Self {
        Self {
            balance: initial_balance,
            equity: initial_balance,
            total_pnl: 0.0,
            total_trades: 0,
            winning_trades: 0,
            losing_trades: 0,
            daily_pnl: 0.0,
            daily_trades: 0,
            daily_start_equity: initial_balance,
            current_day_ms: 0,
            peak_equity: initial_balance,
            max_drawdown_usd: 0.0,
            max_drawdown_pct: 0.0,
        }
    }

    /// 日次リセット判定。
    pub fn check_daily_reset(&mut self, ts_ms: i64) {
        let day_ms = 86_400_000i64;
        let current_day = ts_ms / day_ms;
        let stored_day = self.current_day_ms / day_ms;

        if current_day != stored_day && self.current_day_ms > 0 {
            self.daily_pnl = 0.0;
            self.daily_trades = 0;
            self.daily_start_equity = self.equity;
        }
        self.current_day_ms = ts_ms;
    }

    /// トレード結果を記録。
    pub fn record_trade(&mut self, pnl_usd: f64) {
        self.balance += pnl_usd;
        self.equity = self.balance;
        self.total_pnl += pnl_usd;
        self.total_trades += 1;
        self.daily_pnl += pnl_usd;
        self.daily_trades += 1;

        if pnl_usd > 0.0 {
            self.winning_trades += 1;
        } else {
            self.losing_trades += 1;
        }

        // ドローダウン追跡
        if self.equity > self.peak_equity {
            self.peak_equity = self.equity;
        }
        let dd_usd = self.peak_equity - self.equity;
        if dd_usd > self.max_drawdown_usd {
            self.max_drawdown_usd = dd_usd;
            if self.peak_equity > 0.0 {
                self.max_drawdown_pct = dd_usd / self.peak_equity * 100.0;
            }
        }
    }

    /// Floating PnLを反映したエクイティを更新。
    pub fn update_equity(&mut self, floating_pnl: f64) {
        self.equity = self.balance + floating_pnl;

        if self.equity > self.peak_equity {
            self.peak_equity = self.equity;
        }
        let dd_usd = self.peak_equity - self.equity;
        if dd_usd > self.max_drawdown_usd {
            self.max_drawdown_usd = dd_usd;
            if self.peak_equity > 0.0 {
                self.max_drawdown_pct = dd_usd / self.peak_equity * 100.0;
            }
        }
    }

    /// 日次損失制限チェック。
    pub fn daily_loss_exceeded(&self, max_daily_loss_pct: f64) -> bool {
        if self.daily_start_equity <= 0.0 {
            return false;
        }
        let pct_loss = -self.daily_pnl / self.daily_start_equity * 100.0;
        pct_loss >= max_daily_loss_pct
    }

    /// 勝率。
    pub fn win_rate(&self) -> f64 {
        if self.total_trades == 0 {
            return 0.0;
        }
        self.winning_trades as f64 / self.total_trades as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_account_state_basic() {
        let mut acc = AccountState::new(10000.0);
        acc.record_trade(50.0);
        assert_eq!(acc.balance, 10050.0);
        assert_eq!(acc.winning_trades, 1);

        acc.record_trade(-30.0);
        assert_eq!(acc.balance, 10020.0);
        assert_eq!(acc.losing_trades, 1);
        assert!((acc.win_rate() - 0.5).abs() < 0.001);
    }

    #[test]
    fn test_drawdown_tracking() {
        let mut acc = AccountState::new(10000.0);
        acc.record_trade(500.0);  // peak = 10500
        acc.record_trade(-300.0); // equity = 10200, dd = 300
        assert!((acc.max_drawdown_usd - 300.0).abs() < 0.001);
        assert!((acc.max_drawdown_pct - 2.857).abs() < 0.01);
    }

    #[test]
    fn test_daily_reset() {
        let mut acc = AccountState::new(10000.0);
        let day1 = 86_400_000i64; // 1 day in ms
        acc.check_daily_reset(day1);
        acc.record_trade(100.0);
        assert_eq!(acc.daily_trades, 1);

        acc.check_daily_reset(day1 * 2); // next day
        assert_eq!(acc.daily_trades, 0);
        assert!((acc.daily_pnl).abs() < 0.001);
    }
}
