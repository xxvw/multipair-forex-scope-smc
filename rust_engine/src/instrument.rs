/// 通貨ペア仕様。PnL変換に必要なパラメータを保持。
#[derive(Debug, Clone)]
pub struct InstrumentSpec {
    pub symbol: String,
    pub pip_size: f64,
    pub contract_size: f64,
    pub quote_currency: String,
    pub base_currency: String,
    pub margin_pct: f64,
    pub min_lot: f64,
    pub lot_step: f64,
}

impl InstrumentSpec {
    pub fn new(
        symbol: &str,
        pip_size: f64,
        contract_size: f64,
        quote_currency: &str,
        base_currency: &str,
    ) -> Self {
        Self {
            symbol: symbol.to_string(),
            pip_size,
            contract_size,
            quote_currency: quote_currency.to_string(),
            base_currency: base_currency.to_string(),
            margin_pct: 0.01,
            min_lot: 0.01,
            lot_step: 0.01,
        }
    }

    /// プリセット: EURUSD
    pub fn eurusd() -> Self {
        Self::new("EURUSD", 0.0001, 100_000.0, "USD", "EUR")
    }

    /// プリセット: GBPUSD
    pub fn gbpusd() -> Self {
        Self::new("GBPUSD", 0.0001, 100_000.0, "USD", "GBP")
    }

    /// プリセット: USDJPY
    pub fn usdjpy() -> Self {
        Self::new("USDJPY", 0.01, 100_000.0, "JPY", "USD")
    }

    /// プリセット: AUDUSD
    pub fn audusd() -> Self {
        Self::new("AUDUSD", 0.0001, 100_000.0, "USD", "AUD")
    }

    /// Quote通貨がUSDか
    pub fn is_quote_usd(&self) -> bool {
        self.quote_currency == "USD"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_eurusd_spec() {
        let spec = InstrumentSpec::eurusd();
        assert_eq!(spec.pip_size, 0.0001);
        assert_eq!(spec.contract_size, 100_000.0);
        assert!(spec.is_quote_usd());
    }

    #[test]
    fn test_usdjpy_spec() {
        let spec = InstrumentSpec::usdjpy();
        assert_eq!(spec.pip_size, 0.01);
        assert!(!spec.is_quote_usd());
    }
}
