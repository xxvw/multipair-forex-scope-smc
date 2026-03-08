use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::instrument::InstrumentSpec;

/// グローバル設定。
#[derive(Debug, Clone)]
pub struct GlobalConfig {
    pub initial_balance: f64,
    pub max_total_positions: i32,
    pub max_drawdown_pct: f64,
    pub max_daily_loss_pct: f64,
    pub slippage_pips: f64,
}

impl GlobalConfig {
    pub fn from_py_dict(dict: &Bound<'_, PyDict>) -> PyResult<Self> {
        Ok(Self {
            initial_balance: get_f64(dict, "initial_balance", 10000.0),
            max_total_positions: get_i32(dict, "max_total_positions", 20),
            max_drawdown_pct: get_f64(dict, "max_drawdown_pct", 10.0),
            max_daily_loss_pct: get_f64(dict, "max_daily_loss_pct", 3.0),
            slippage_pips: get_f64(dict, "slippage_pips", 0.5),
        })
    }
}

/// ペア別設定。
#[derive(Debug, Clone)]
pub struct PairConfig {
    pub spec: InstrumentSpec,
    pub max_positions: i32,
    pub max_same_direction: i32,
    pub max_daily_trades: i32,
    pub max_spread_pips: f64,
    pub max_daily_loss_pct: f64,
    pub max_hold_ms: i64,
    pub sl_atr_multiplier: f64,
    pub tp_atr_multiplier: f64,
    pub trailing_start_pips: f64,
    pub trailing_step_pips: f64,
    pub min_confidence: f64,
}

impl PairConfig {
    pub fn from_py_dict(dict: &Bound<'_, PyDict>) -> PyResult<Self> {
        let instrument = if let Ok(Some(inst_dict)) = dict.get_item("instrument") {
            let inst = inst_dict.downcast::<PyDict>()?;
            InstrumentSpec {
                symbol: get_str(dict, "symbol", "UNKNOWN"),
                pip_size: get_f64(inst, "pip_size", 0.0001),
                contract_size: get_f64(inst, "contract_size", 100_000.0),
                quote_currency: get_str(inst, "quote_currency", "USD"),
                base_currency: get_str(inst, "base_currency", ""),
                margin_pct: get_f64(inst, "margin_pct", 0.01),
                min_lot: get_f64(inst, "min_lot", 0.01),
                lot_step: get_f64(inst, "lot_step", 0.01),
            }
        } else {
            InstrumentSpec::new(
                &get_str(dict, "symbol", "UNKNOWN"),
                get_f64(dict, "pip_size", 0.0001),
                get_f64(dict, "contract_size", 100_000.0),
                &get_str(dict, "quote_currency", "USD"),
                &get_str(dict, "base_currency", ""),
            )
        };

        let risk_dict = dict.get_item("risk")?.and_then(|r| r.downcast::<PyDict>().ok().map(|d| d.clone()));
        let pos_dict = dict.get_item("position")?.and_then(|p| p.downcast::<PyDict>().ok().map(|d| d.clone()));
        let entry_dict = dict.get_item("entry_model")?.and_then(|e| e.downcast::<PyDict>().ok().map(|d| d.clone()));

        Ok(Self {
            spec: instrument,
            max_positions: risk_dict.as_ref().map_or(5, |r| get_i32(r, "max_positions", 5)),
            max_same_direction: risk_dict.as_ref().map_or(3, |r| get_i32(r, "max_same_direction", 3)),
            max_daily_trades: risk_dict.as_ref().map_or(50, |r| get_i32(r, "max_daily_trades", 50)),
            max_spread_pips: risk_dict.as_ref().map_or(3.0, |r| get_f64(r, "max_spread_pips", 3.0)),
            max_daily_loss_pct: risk_dict.as_ref().map_or(2.0, |r| get_f64(r, "max_daily_loss_pct", 2.0)),
            max_hold_ms: pos_dict.as_ref().map_or(
                240 * 60_000,
                |p| get_i64(p, "max_hold_minutes", 240) * 60_000,
            ),
            sl_atr_multiplier: pos_dict.as_ref().map_or(1.5, |p| get_f64(p, "sl_atr_multiplier", 1.5)),
            tp_atr_multiplier: pos_dict.as_ref().map_or(2.0, |p| get_f64(p, "tp_atr_multiplier", 2.0)),
            trailing_start_pips: pos_dict.as_ref().map_or(0.0, |p| get_f64(p, "trailing_start_pips", 0.0)),
            trailing_step_pips: pos_dict.as_ref().map_or(0.0, |p| get_f64(p, "trailing_step_pips", 0.0)),
            min_confidence: entry_dict.as_ref().map_or(0.55, |e| get_f64(e, "min_confidence", 0.55)),
        })
    }
}

// --- ヘルパー関数 ---

fn get_f64(dict: &Bound<'_, PyDict>, key: &str, default: f64) -> f64 {
    dict.get_item(key)
        .ok()
        .flatten()
        .and_then(|v| v.extract::<f64>().ok())
        .unwrap_or(default)
}

fn get_i32(dict: &Bound<'_, PyDict>, key: &str, default: i32) -> i32 {
    dict.get_item(key)
        .ok()
        .flatten()
        .and_then(|v| v.extract::<i32>().ok())
        .unwrap_or(default)
}

fn get_i64(dict: &Bound<'_, PyDict>, key: &str, default: i64) -> i64 {
    dict.get_item(key)
        .ok()
        .flatten()
        .and_then(|v| v.extract::<i64>().ok())
        .unwrap_or(default)
}

fn get_str(dict: &Bound<'_, PyDict>, key: &str, default: &str) -> String {
    dict.get_item(key)
        .ok()
        .flatten()
        .and_then(|v| v.extract::<String>().ok())
        .unwrap_or_else(|| default.to_string())
}
