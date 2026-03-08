/// スリッページモデル。
#[derive(Debug, Clone)]
pub struct SlippageModel {
    pub base_pips: f64,
    seed: u64,
    counter: u64,
}

impl SlippageModel {
    pub fn new(base_pips: f64) -> Self {
        Self {
            base_pips,
            seed: 42,
            counter: 0,
        }
    }

    /// スリッページ量をpipsで返す（常に不利方向）。
    pub fn get_slippage(&mut self) -> f64 {
        if self.base_pips <= 0.0 {
            return 0.0;
        }
        // 簡易的な決定的擬似乱数（再現性のため）
        self.counter += 1;
        let hash = self.seed.wrapping_mul(6364136223846793005).wrapping_add(self.counter);
        let rand_01 = ((hash >> 33) as f64) / (u32::MAX as f64);
        self.base_pips * rand_01
    }

    /// エントリー価格にスリッページを適用。
    pub fn apply_entry(&mut self, price: f64, direction: i32, pip_size: f64) -> f64 {
        let slip = self.get_slippage() * pip_size;
        if direction == 1 {
            price + slip // Buy: 高く約定
        } else {
            price - slip // Sell: 安く約定
        }
    }

    /// エグジット価格にスリッページを適用。
    pub fn apply_exit(&mut self, price: f64, direction: i32, pip_size: f64) -> f64 {
        let slip = self.get_slippage() * pip_size;
        if direction == 1 {
            price - slip // Buy close: 安く約定
        } else {
            price + slip // Sell close: 高く約定
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_slippage_deterministic() {
        let mut s1 = SlippageModel::new(1.0);
        let mut s2 = SlippageModel::new(1.0);

        for _ in 0..10 {
            assert_eq!(s1.get_slippage(), s2.get_slippage());
        }
    }

    #[test]
    fn test_slippage_direction() {
        let mut s = SlippageModel::new(1.0);
        let pip = 0.0001;

        let buy_entry = s.apply_entry(1.0850, 1, pip);
        assert!(buy_entry >= 1.0850); // 不利方向

        let mut s = SlippageModel::new(1.0);
        let sell_entry = s.apply_entry(1.0850, -1, pip);
        assert!(sell_entry <= 1.0850); // 不利方向
    }
}
