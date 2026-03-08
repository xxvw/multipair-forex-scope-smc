/// ポートフォリオレベルのリスク管理 + エクイティ追跡。
#[derive(Debug, Clone)]
pub struct Portfolio {
    pub balance: f64,
    pub equity: f64,
    pub floating_pnl: f64,
    pub peak_equity: f64,
    pub max_drawdown_usd: f64,
    pub max_drawdown_pct: f64,
    /// ペア別の未決済PnL。pair_idでインデックス。
    pub pair_floating_pnl: Vec<f64>,
    /// エクイティカーブ (timestamp_ms, equity)
    pub equity_curve: Vec<(i64, f64)>,
    /// 日次PnL
    pub daily_pnl: f64,
    pub daily_start_equity: f64,
    pub current_day_ms: i64,
}

impl Portfolio {
    pub fn new(initial_balance: f64, num_pairs: usize) -> Self {
        Self {
            balance: initial_balance,
            equity: initial_balance,
            floating_pnl: 0.0,
            peak_equity: initial_balance,
            max_drawdown_usd: 0.0,
            max_drawdown_pct: 0.0,
            pair_floating_pnl: vec![0.0; num_pairs],
            equity_curve: Vec::new(),
            daily_pnl: 0.0,
            daily_start_equity: initial_balance,
            current_day_ms: 0,
        }
    }

    /// ペアのfloating PnLを更新し、ポートフォリオエクイティを再計算。
    pub fn update_pair_floating(&mut self, pair_idx: usize, floating: f64) {
        self.pair_floating_pnl[pair_idx] = floating;
        self.floating_pnl = self.pair_floating_pnl.iter().sum();
        self.equity = self.balance + self.floating_pnl;
        self.update_drawdown();
    }

    /// トレード決済時にbalanceを更新。
    pub fn record_trade(&mut self, pnl_usd: f64, ts_ms: i64) {
        self.balance += pnl_usd;
        self.daily_pnl += pnl_usd;

        // floating_pnlは次のupdate_pair_floatingで自動更新されるので
        // ここではbalanceだけ更新
        self.equity = self.balance + self.floating_pnl;
        self.update_drawdown();
        self.equity_curve.push((ts_ms, self.equity));
    }

    /// 日次リセット。
    pub fn check_daily_reset(&mut self, ts_ms: i64) {
        let day_ms = 86_400_000i64;
        let current_day = ts_ms / day_ms;
        let stored_day = self.current_day_ms / day_ms;

        if current_day != stored_day && self.current_day_ms > 0 {
            self.daily_pnl = 0.0;
            self.daily_start_equity = self.equity;
        }
        self.current_day_ms = ts_ms;
    }

    /// ドローダウン更新。
    fn update_drawdown(&mut self) {
        if self.equity > self.peak_equity {
            self.peak_equity = self.equity;
        }
        let dd = self.peak_equity - self.equity;
        if dd > self.max_drawdown_usd {
            self.max_drawdown_usd = dd;
            if self.peak_equity > 0.0 {
                self.max_drawdown_pct = dd / self.peak_equity * 100.0;
            }
        }
    }

    /// ポートフォリオレベルの日次損失制限チェック。
    pub fn daily_loss_exceeded(&self, max_pct: f64) -> bool {
        if self.daily_start_equity <= 0.0 {
            return false;
        }
        let pct_loss = -self.daily_pnl / self.daily_start_equity * 100.0;
        pct_loss >= max_pct
    }

    /// DD制限チェック。
    pub fn drawdown_exceeded(&self, max_pct: f64) -> bool {
        self.max_drawdown_pct >= max_pct
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_portfolio_basic() {
        let mut pf = Portfolio::new(10000.0, 2);

        pf.update_pair_floating(0, 50.0);
        assert!((pf.equity - 10050.0).abs() < 0.01);

        pf.update_pair_floating(1, -20.0);
        assert!((pf.equity - 10030.0).abs() < 0.01);
        assert!((pf.floating_pnl - 30.0).abs() < 0.01);
    }

    #[test]
    fn test_portfolio_trade_recording() {
        let mut pf = Portfolio::new(10000.0, 2);
        pf.record_trade(100.0, 1000);
        assert!((pf.balance - 10100.0).abs() < 0.01);

        pf.record_trade(-50.0, 2000);
        assert!((pf.balance - 10050.0).abs() < 0.01);
        assert!((pf.max_drawdown_usd - 50.0).abs() < 0.01);
    }
}
