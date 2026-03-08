mod config;
mod instrument;
mod pair_context;
mod pnl;
mod portfolio;
mod position;
mod risk;
mod slippage;

use config::{GlobalConfig, PairConfig};
use numpy::PyReadonlyArray1;
use pair_context::PairContext;
use portfolio::Portfolio;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

/// マルチペアバックテストエンジン。
///
/// Python側から全ペアのM1バーデータ(numpy配列)を渡し、
/// k-way merge方式で時系列順に処理する。
#[pyclass]
struct MultiPairEngine {
    global_config: GlobalConfig,
    pair_contexts: Vec<PairContext>,
    portfolio: Portfolio,
    symbols: Vec<String>,
}

#[pymethods]
impl MultiPairEngine {
    /// エンジン構築。
    ///
    /// global_config: {"initial_balance": 10000, "max_drawdown_pct": 10, ...}
    /// pairs_config: {"EURUSD": {...}, "USDJPY": {...}}
    #[new]
    fn new(global_config: &Bound<'_, PyDict>, pairs_config: &Bound<'_, PyDict>) -> PyResult<Self> {
        let gc = GlobalConfig::from_py_dict(global_config)?;
        let mut contexts = Vec::new();
        let mut symbols = Vec::new();

        for (i, (key, value)) in pairs_config.iter().enumerate() {
            let symbol: String = key.extract()?;
            let pair_dict = value.downcast::<PyDict>()?;
            let pair_cfg = PairConfig::from_py_dict(pair_dict)?;

            let ticket_offset = (i as i32 + 1) * 100_000; // ペア間でticket分離
            let ctx = PairContext::new(pair_cfg, 0.0, ticket_offset, gc.slippage_pips);
            contexts.push(ctx);
            symbols.push(symbol);
        }

        let portfolio = Portfolio::new(gc.initial_balance, contexts.len());

        Ok(MultiPairEngine {
            global_config: gc,
            pair_contexts: contexts,
            portfolio,
            symbols,
        })
    }

    /// バックテスト実行。
    ///
    /// pair_data: {
    ///   "EURUSD": {"opens": ndarray, "highs": ndarray, "lows": ndarray,
    ///              "closes": ndarray, "timestamps": ndarray},
    ///   ...
    /// }
    /// ml_signals: {
    ///   "EURUSD": {"directions": ndarray, "confidences": ndarray},
    ///   ...
    /// }
    #[pyo3(signature = (pair_data, progress_interval=0, ml_signals=None))]
    fn run(
        &mut self,
        py: Python<'_>,
        pair_data: &Bound<'_, PyDict>,
        progress_interval: usize,
        ml_signals: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        let num_pairs = self.symbols.len();

        // データ抽出
        struct PairArrays {
            opens: Vec<f64>,
            highs: Vec<f64>,
            lows: Vec<f64>,
            closes: Vec<f64>,
            timestamps: Vec<i64>,
            len: usize,
        }

        let mut all_data: Vec<PairArrays> = Vec::with_capacity(num_pairs);

        for symbol in &self.symbols {
            let data = pair_data
                .get_item(symbol.as_str())?
                .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(format!("Missing data for {}", symbol)))?;
            let data_dict = data.downcast::<PyDict>()?;

            let opens: PyReadonlyArray1<f64> = data_dict
                .get_item("opens")?
                .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err("Missing 'opens'"))?
                .extract()?;
            let highs: PyReadonlyArray1<f64> = data_dict
                .get_item("highs")?
                .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err("Missing 'highs'"))?
                .extract()?;
            let lows: PyReadonlyArray1<f64> = data_dict
                .get_item("lows")?
                .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err("Missing 'lows'"))?
                .extract()?;
            let closes: PyReadonlyArray1<f64> = data_dict
                .get_item("closes")?
                .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err("Missing 'closes'"))?
                .extract()?;
            let timestamps: PyReadonlyArray1<i64> = data_dict
                .get_item("timestamps")?
                .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err("Missing 'timestamps'"))?
                .extract()?;

            let n = opens.len()?;
            all_data.push(PairArrays {
                opens: opens.as_slice()?.to_vec(),
                highs: highs.as_slice()?.to_vec(),
                lows: lows.as_slice()?.to_vec(),
                closes: closes.as_slice()?.to_vec(),
                timestamps: timestamps.as_slice()?.to_vec(),
                len: n,
            });
        }

        // ML信号抽出
        if let Some(ml_dict) = ml_signals {
            for (pair_idx, symbol) in self.symbols.iter().enumerate() {
                if let Ok(Some(ml_data)) = ml_dict.get_item(symbol.as_str()) {
                    let ml_dict_inner = ml_data.downcast::<PyDict>()?;
                    if let (Ok(Some(dirs)), Ok(Some(confs))) = (
                        ml_dict_inner.get_item("directions"),
                        ml_dict_inner.get_item("confidences"),
                    ) {
                        let dirs: PyReadonlyArray1<i32> = dirs.extract()?;
                        let confs: PyReadonlyArray1<f64> = confs.extract()?;
                        self.pair_contexts[pair_idx]
                            .set_ml_signals(dirs.as_slice()?.to_vec(), confs.as_slice()?.to_vec());
                    }
                }
            }
        }

        let total_bars: usize = all_data.iter().map(|d| d.len).sum();

        eprintln!(
            "fx_engine: processing {} pairs, {} total bars...",
            num_pairs, total_bars
        );

        // k-way merge （GILリリース）
        py.allow_threads(|| {
            let mut cursors: Vec<usize> = vec![0; num_pairs];
            let mut bars_processed: usize = 0;

            loop {
                // 最小タイムスタンプのペアを見つける
                let mut min_ts = i64::MAX;
                let mut min_pair = usize::MAX;

                for pair_idx in 0..num_pairs {
                    let cursor = cursors[pair_idx];
                    if cursor < all_data[pair_idx].len {
                        let ts = all_data[pair_idx].timestamps[cursor];
                        if ts < min_ts {
                            min_ts = ts;
                            min_pair = pair_idx;
                        }
                    }
                }

                if min_pair == usize::MAX {
                    break; // 全ペア処理完了
                }

                let idx = cursors[min_pair];
                let data = &all_data[min_pair];

                // ポートフォリオ日次リセット
                self.portfolio.check_daily_reset(min_ts);

                // バー処理
                let ctx = &mut self.pair_contexts[min_pair];
                let prev_trades = ctx.trades.len();

                ctx.process_bar(
                    idx,
                    data.opens[idx],
                    data.highs[idx],
                    data.lows[idx],
                    data.closes[idx],
                    data.timestamps[idx],
                );

                // 新しいトレードがあればポートフォリオに記録
                for trade_idx in prev_trades..ctx.trades.len() {
                    let pnl = ctx.trades[trade_idx].pnl_usd;
                    self.portfolio.record_trade(pnl, min_ts);
                }

                // Floating PnL更新
                let floating = ctx.total_floating_pnl(data.closes[idx]);
                self.portfolio.update_pair_floating(min_pair, floating);

                cursors[min_pair] += 1;
                bars_processed += 1;

                // 進捗表示
                if progress_interval > 0 && bars_processed % progress_interval == 0 {
                    let pct = bars_processed as f64 / total_bars as f64 * 100.0;
                    eprintln!(
                        "  {:.1}% ({}/{}) | Portfolio: ${:.2} | DD: {:.2}%",
                        pct,
                        bars_processed,
                        total_bars,
                        self.portfolio.equity,
                        self.portfolio.max_drawdown_pct,
                    );
                }
            }

            // 残りポジションを強制決済
            for pair_idx in 0..num_pairs {
                let data = &all_data[pair_idx];
                if data.len > 0 {
                    let last_close = data.closes[data.len - 1];
                    let last_ts = data.timestamps[data.len - 1];
                    let ctx = &mut self.pair_contexts[pair_idx];
                    let prev_trades = ctx.trades.len();
                    ctx.close_all_remaining(last_close, last_ts);
                    for trade_idx in prev_trades..ctx.trades.len() {
                        let pnl = ctx.trades[trade_idx].pnl_usd;
                        self.portfolio.record_trade(pnl, last_ts);
                    }
                }
            }
        });

        eprintln!(
            "fx_engine: done. Portfolio: ${:.2} (DD: {:.2}%)",
            self.portfolio.equity, self.portfolio.max_drawdown_pct
        );

        Ok(())
    }

    /// 指定ペアのトレード一覧をPython dictのリストで返す。
    fn get_trades<'py>(&self, py: Python<'py>, symbol: &str) -> PyResult<Bound<'py, PyList>> {
        let pair_idx = self.find_pair_idx(symbol)?;
        trades_to_pylist(py, &self.pair_contexts[pair_idx].trades)
    }

    /// 全ペアのトレード一覧。
    fn get_all_trades<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let mut all_trades: Vec<&pair_context::TradeRecord> = Vec::new();
        for ctx in &self.pair_contexts {
            all_trades.extend(ctx.trades.iter());
        }
        all_trades.sort_by_key(|t| t.close_time_ms);

        let list = PyList::empty(py);
        for t in &all_trades {
            list.append(trade_to_pydict(py, t)?)?;
        }
        Ok(list)
    }

    /// ポートフォリオのエクイティカーブ。
    fn get_equity_curve(&self) -> Vec<(i64, f64)> {
        self.portfolio.equity_curve.clone()
    }

    /// ペア別エクイティカーブ。
    fn get_pair_equity_curve(&self, symbol: &str) -> PyResult<Vec<(i64, f64)>> {
        let pair_idx = self.find_pair_idx(symbol)?;
        Ok(self.pair_contexts[pair_idx].equity_curve.clone())
    }

    /// サマリー統計。
    fn get_summary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);

        // ポートフォリオサマリー
        let pf = PyDict::new(py);
        pf.set_item("initial_balance", self.global_config.initial_balance)?;
        pf.set_item("final_equity", self.portfolio.equity)?;
        pf.set_item("total_pnl", self.portfolio.equity - self.global_config.initial_balance)?;
        pf.set_item("max_drawdown_usd", self.portfolio.max_drawdown_usd)?;
        pf.set_item("max_drawdown_pct", self.portfolio.max_drawdown_pct)?;
        pf.set_item("peak_equity", self.portfolio.peak_equity)?;

        let total_trades: usize = self.pair_contexts.iter().map(|c| c.trades.len()).sum();
        pf.set_item("total_trades", total_trades)?;
        dict.set_item("portfolio", pf)?;

        // ペア別サマリー
        for (i, symbol) in self.symbols.iter().enumerate() {
            let ctx = &self.pair_contexts[i];
            let pair_dict = PyDict::new(py);
            pair_dict.set_item("total_trades", ctx.account.total_trades)?;
            pair_dict.set_item("winning_trades", ctx.account.winning_trades)?;
            pair_dict.set_item("losing_trades", ctx.account.losing_trades)?;
            pair_dict.set_item("total_pnl", ctx.account.total_pnl)?;
            pair_dict.set_item("win_rate", ctx.account.win_rate())?;
            pair_dict.set_item("max_drawdown_usd", ctx.account.max_drawdown_usd)?;
            pair_dict.set_item("max_drawdown_pct", ctx.account.max_drawdown_pct)?;
            dict.set_item(symbol.as_str(), pair_dict)?;
        }

        Ok(dict)
    }
}

impl MultiPairEngine {
    fn find_pair_idx(&self, symbol: &str) -> PyResult<usize> {
        self.symbols
            .iter()
            .position(|s| s == symbol)
            .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(format!("Unknown symbol: {}", symbol)))
    }
}

fn trade_to_pydict<'py>(py: Python<'py>, t: &pair_context::TradeRecord) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("ticket", t.ticket)?;
    dict.set_item("symbol", t.symbol.as_str())?;
    dict.set_item("direction", t.direction)?;
    dict.set_item("lots", t.lots)?;
    dict.set_item("entry_price", t.entry_price)?;
    dict.set_item("entry_time_ms", t.entry_time_ms)?;
    dict.set_item("close_price", t.close_price)?;
    dict.set_item("close_time_ms", t.close_time_ms)?;
    dict.set_item("pnl_pips", t.pnl_pips)?;
    dict.set_item("pnl_usd", t.pnl_usd)?;
    dict.set_item("close_reason", t.close_reason)?;
    dict.set_item("mfe", t.mfe)?;
    dict.set_item("mae", t.mae)?;
    dict.set_item("hold_ms", t.hold_ms)?;
    Ok(dict)
}

fn trades_to_pylist<'py>(py: Python<'py>, trades: &[pair_context::TradeRecord]) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for t in trades {
        list.append(trade_to_pydict(py, t)?)?;
    }
    Ok(list)
}

/// Python module definition.
#[pymodule]
fn fx_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<MultiPairEngine>()?;
    Ok(())
}
