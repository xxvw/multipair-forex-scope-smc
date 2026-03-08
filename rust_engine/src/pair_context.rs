use crate::config::PairConfig;
use crate::position::Position;
use crate::risk::AccountState;
use crate::slippage::SlippageModel;

/// トレード記録。
#[derive(Debug, Clone)]
pub struct TradeRecord {
    pub ticket: i32,
    pub symbol: String,
    pub direction: i32,
    pub lots: f64,
    pub entry_price: f64,
    pub entry_time_ms: i64,
    pub close_price: f64,
    pub close_time_ms: i64,
    pub pnl_pips: f64,
    pub pnl_usd: f64,
    pub close_reason: &'static str,
    pub mfe: f64,
    pub mae: f64,
    pub hold_ms: i64,
}

/// ペア別バックテストコンテキスト。
pub struct PairContext {
    pub config: PairConfig,
    pub account: AccountState,
    pub positions: Vec<Position>,
    pub trades: Vec<TradeRecord>,
    pub equity_curve: Vec<(i64, f64)>,
    pub slippage: SlippageModel,
    next_ticket: i32,
    ticket_offset: i32,
    // ML信号配列（事前計算済み）
    ml_directions: Vec<i32>,
    ml_confidences: Vec<f64>,
}

impl PairContext {
    pub fn new(config: PairConfig, initial_balance: f64, ticket_offset: i32, slippage_pips: f64) -> Self {
        Self {
            config,
            account: AccountState::new(initial_balance),
            positions: Vec::with_capacity(16),
            trades: Vec::new(),
            equity_curve: Vec::new(),
            slippage: SlippageModel::new(slippage_pips),
            next_ticket: ticket_offset,
            ticket_offset,
            ml_directions: Vec::new(),
            ml_confidences: Vec::new(),
        }
    }

    /// ML信号配列をセット。
    pub fn set_ml_signals(&mut self, directions: Vec<i32>, confidences: Vec<f64>) {
        self.ml_directions = directions;
        self.ml_confidences = confidences;
    }

    /// M1バーを処理。
    ///
    /// - 既存ポジションのSL/TP/Trail更新
    /// - ML信号によるエントリー判定
    /// - 決済処理 + PnL記録
    pub fn process_bar(
        &mut self,
        bar_idx: usize,
        open: f64,
        high: f64,
        low: f64,
        close: f64,
        ts: i64,
    ) {
        let spec = &self.config.spec;

        // 日次リセット
        self.account.check_daily_reset(ts);

        // --- 既存ポジション更新 ---
        let mut closed_tickets: Vec<(i32, f64)> = Vec::new();

        for pos in &mut self.positions {
            if pos.is_closed() {
                continue;
            }
            let closed = pos.update_bar(
                spec,
                high,
                low,
                close,
                ts,
                self.config.max_hold_ms,
                self.config.trailing_start_pips,
                self.config.trailing_step_pips,
            );
            if closed {
                let pnl = pos.pnl_usd(spec);
                closed_tickets.push((pos.ticket, pnl));
            }
        }

        // 決済処理
        for (ticket, pnl) in &closed_tickets {
            self.on_position_closed(*ticket, *pnl);
        }

        // --- エントリー判定 ---
        let has_ml = !self.ml_directions.is_empty() && bar_idx < self.ml_directions.len();
        if has_ml {
            let ml_dir = self.ml_directions[bar_idx];
            let ml_conf = self.ml_confidences[bar_idx];

            if ml_dir != 0 && ml_conf >= self.config.min_confidence && self.can_trade() {
                self.open_position(ml_dir, open, ts, high, low);
            }
        }

        // コンパクト化
        if self.positions.len() > 50 {
            self.positions.retain(|p| !p.is_closed());
        }
    }

    /// トレード可能か判定。
    fn can_trade(&self) -> bool {
        let open_count = self.positions.iter().filter(|p| p.is_open()).count() as i32;
        if open_count >= self.config.max_positions {
            return false;
        }
        if self.account.daily_trades >= self.config.max_daily_trades {
            return false;
        }
        if self.account.daily_loss_exceeded(self.config.max_daily_loss_pct) {
            return false;
        }
        true
    }

    /// 同方向ポジション数。
    fn count_direction(&self, direction: i32) -> i32 {
        self.positions
            .iter()
            .filter(|p| p.is_open() && p.direction == direction)
            .count() as i32
    }

    /// ポジションオープン。
    fn open_position(&mut self, direction: i32, open_price: f64, ts: i64, high: f64, low: f64) {
        // 同方向制限
        if self.count_direction(direction) >= self.config.max_same_direction {
            return;
        }

        let spec = &self.config.spec;
        let entry_price = self.slippage.apply_entry(open_price, direction, spec.pip_size);

        // SL/TP: ATR倍率で計算（ATRが渡されない場合はバーのレンジで代替）
        let bar_range = high - low;
        let atr_proxy = if bar_range > 0.0 { bar_range } else { 10.0 * spec.pip_size };

        let (sl, tp) = if direction == 1 {
            (
                entry_price - self.config.sl_atr_multiplier * atr_proxy,
                entry_price + self.config.tp_atr_multiplier * atr_proxy,
            )
        } else {
            (
                entry_price + self.config.sl_atr_multiplier * atr_proxy,
                entry_price - self.config.tp_atr_multiplier * atr_proxy,
            )
        };

        let lots = spec.min_lot; // 固定ロット（将来的にsizing追加）

        let ticket = self.next_ticket;
        self.next_ticket += 1;

        let pos = Position::new(ticket, direction, lots, entry_price, ts, sl, tp);
        self.positions.push(pos);
        self.account.daily_trades += 1;
    }

    /// ポジション決済処理。
    fn on_position_closed(&mut self, ticket: i32, pnl_usd: f64) {
        self.account.record_trade(pnl_usd);

        if let Some(pos) = self.positions.iter().find(|p| p.ticket == ticket) {
            self.trades.push(TradeRecord {
                ticket: pos.ticket,
                symbol: self.config.spec.symbol.clone(),
                direction: pos.direction,
                lots: pos.lots,
                entry_price: pos.entry_price,
                entry_time_ms: pos.entry_time_ms,
                close_price: pos.close_price,
                close_time_ms: pos.close_time_ms,
                pnl_pips: pos.pnl_pips,
                pnl_usd,
                close_reason: pos.close_reason.as_str(),
                mfe: pos.mfe,
                mae: pos.mae,
                hold_ms: pos.close_time_ms - pos.entry_time_ms,
            });

            self.equity_curve.push((pos.close_time_ms, self.account.balance));
        }
    }

    /// 未決済PnLの合計（USD）。
    pub fn total_floating_pnl(&self, current_close: f64) -> f64 {
        let spec = &self.config.spec;
        self.positions
            .iter()
            .filter(|p| p.is_open())
            .map(|p| p.floating_pnl_usd(spec, current_close))
            .sum()
    }

    /// 全未決済ポジションを強制決済。
    pub fn close_all_remaining(&mut self, close_price: f64, ts: i64) {
        let spec = self.config.spec.clone();
        let tickets: Vec<i32> = self
            .positions
            .iter()
            .filter(|p| p.is_open())
            .map(|p| p.ticket)
            .collect();

        for ticket in tickets {
            if let Some(pos) = self.positions.iter_mut().find(|p| p.ticket == ticket) {
                pos.force_close(&spec, close_price, ts);
                let pnl = pos.pnl_usd(&spec);
                self.on_position_closed(ticket, pnl);
            }
        }
    }
}
