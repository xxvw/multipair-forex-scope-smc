use crate::instrument::InstrumentSpec;

/// 1ロットあたりの1pipの価値（USD建て）。
///
/// - XXX/USD (EURUSD, GBPUSD, AUDUSD): pip_value = pip_size * contract_size = $10
/// - USD/XXX (USDJPY, USDCHF): pip_value = pip_size * contract_size / current_price
pub fn pip_value_usd(spec: &InstrumentSpec, current_price: f64) -> f64 {
    let tick_value = spec.pip_size * spec.contract_size;
    if spec.is_quote_usd() {
        tick_value
    } else {
        // USD/XXX: PnLはXXX通貨建て → USDに変換
        tick_value / current_price
    }
}

/// 価格差からpips数を算出。
pub fn price_diff_to_pips(spec: &InstrumentSpec, price_diff: f64) -> f64 {
    price_diff / spec.pip_size
}

/// PnLをUSDで計算。
///
/// - pnl_pips: エントリーからの価格差をpips変換した値
/// - lots: ロット数
/// - current_price: 現在価格（USD/XXX変換用）
pub fn pnl_usd(spec: &InstrumentSpec, pnl_pips: f64, lots: f64, current_price: f64) -> f64 {
    pip_value_usd(spec, current_price) * pnl_pips * lots
}

/// 価格差から直接USDベースのPnLを計算。
pub fn pnl_from_prices(
    spec: &InstrumentSpec,
    entry_price: f64,
    exit_price: f64,
    direction: i32,
    lots: f64,
) -> f64 {
    let price_diff = if direction == 1 {
        exit_price - entry_price
    } else {
        entry_price - exit_price
    };
    let pips = price_diff_to_pips(spec, price_diff);
    pnl_usd(spec, pips, lots, exit_price)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pip_value_eurusd() {
        let spec = InstrumentSpec::eurusd();
        let pv = pip_value_usd(&spec, 1.0850);
        assert!((pv - 10.0).abs() < 0.001); // $10/pip for 1 lot
    }

    #[test]
    fn test_pip_value_usdjpy() {
        let spec = InstrumentSpec::usdjpy();
        let pv = pip_value_usd(&spec, 150.0);
        // 0.01 * 100000 / 150 = 6.6667
        assert!((pv - 6.6667).abs() < 0.01);
    }

    #[test]
    fn test_pnl_eurusd_buy() {
        let spec = InstrumentSpec::eurusd();
        // Buy 0.1 lot at 1.0850, close at 1.0860 = +10 pips
        // PnL = 10 * 0.1 * $10 = $10.00
        let pnl = pnl_from_prices(&spec, 1.0850, 1.0860, 1, 0.1);
        assert!((pnl - 10.0).abs() < 0.01);
    }

    #[test]
    fn test_pnl_eurusd_sell() {
        let spec = InstrumentSpec::eurusd();
        // Sell 0.1 lot at 1.0860, close at 1.0850 = +10 pips
        let pnl = pnl_from_prices(&spec, 1.0860, 1.0850, -1, 0.1);
        assert!((pnl - 10.0).abs() < 0.01);
    }

    #[test]
    fn test_pnl_usdjpy_buy() {
        let spec = InstrumentSpec::usdjpy();
        // Buy 0.1 lot at 150.00, close at 150.10 = +10 pips
        // PnL = 10 * 0.1 * (0.01 * 100000 / 150.10) = 10 * 0.1 * 6.662 = $6.66
        let pnl = pnl_from_prices(&spec, 150.00, 150.10, 1, 0.1);
        assert!((pnl - 6.66).abs() < 0.1);
    }

    #[test]
    fn test_pnl_loss() {
        let spec = InstrumentSpec::eurusd();
        // Buy 0.1 lot at 1.0860, close at 1.0850 = -10 pips = -$10
        let pnl = pnl_from_prices(&spec, 1.0860, 1.0850, 1, 0.1);
        assert!((pnl - (-10.0)).abs() < 0.01);
    }
}
