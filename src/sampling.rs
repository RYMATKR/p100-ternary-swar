use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// OpenAI 互換サンプリングパラメータ
#[derive(Debug, Clone, Copy)]
pub struct SamplingParams {
    /// 0.0 以下は決定論的 greedy argmax。> 0.0 で温度スケーリングサンプリング。
    pub temperature: f32,
    /// Nucleus sampling の累積確率閾値 (0.0, 1.0]。1.0 で全語彙対象。
    pub top_p: f32,
    /// 任意の乱数シード（再現性確保用）
    pub seed: Option<u64>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            seed: None,
        }
    }
}

impl SamplingParams {
    pub fn validate(&self) -> Result<(), (String, &'static str)> {
        if !self.temperature.is_finite() || self.temperature < 0.0 || self.temperature > 2.0 {
            return Err((
                format!(
                    "temperature must be a finite number in [0.0, 2.0], got {}",
                    self.temperature
                ),
                "temperature",
            ));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err((
                format!(
                    "top_p must be a finite number in (0.0, 1.0], got {}",
                    self.top_p
                ),
                "top_p",
            ));
        }
        Ok(())
    }

    pub fn is_greedy(&self) -> bool {
        self.temperature <= 1e-6
    }
}

/// 乱数生成器ラッパ（seed 指定時は決定論的 StdRng、未指定時は OS エントロピー）
pub struct SamplerRng {
    rng: StdRng,
}

impl SamplerRng {
    pub fn new(seed: Option<u64>) -> Self {
        let rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => StdRng::from_entropy(),
        };
        Self { rng }
    }

    pub fn sample(&mut self, logits: &[f32], params: &SamplingParams) -> u32 {
        sample_from_logits(logits, params, &mut self.rng)
    }
}

/// FP32 logits から temperature + top_p (nucleus) サンプリングを実行する。
/// 248,320 語彙でも高速動作するよう、exp((logit - max)/T) が極小の語彙を枝刈りしてからソートする。
pub fn sample_from_logits<R: Rng + ?Sized>(
    logits: &[f32],
    params: &SamplingParams,
    rng: &mut R,
) -> u32 {
    if logits.is_empty() {
        return 0;
    }

    // 1. 最大値 (argmax) 走査（NaN は無視）
    let mut best_idx: usize = 0;
    let mut max_val: f32 = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() && v > max_val {
            max_val = v;
            best_idx = i;
        }
    }

    if !max_val.is_finite() || params.is_greedy() {
        return best_idx as u32;
    }

    let inv_temp = 1.0f64 / (params.temperature as f64);
    let max_f64 = max_val as f64;

    // 2. scaled >= -22.0 (exp(-22) ~= 2.8e-10) の有意な候補のみ抽出して softmax 計算
    //    これにより 248K 語彙でも通常数十〜数百要素しか残らず、ソートが <0.1ms で終わる。
    const LOG_CUTOFF: f64 = -22.0;
    let mut candidates: Vec<(u32, f64)> = Vec::with_capacity(256);
    let mut total_weight: f64 = 0.0;

    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        let scaled = ((v as f64) - max_f64) * inv_temp;
        if scaled >= LOG_CUTOFF {
            let w = scaled.exp();
            total_weight += w;
            candidates.push((i as u32, w));
        }
    }

    if candidates.is_empty() || total_weight <= 0.0 || !total_weight.is_finite() {
        return best_idx as u32;
    }

    // 3. top_p < 1.0 なら確率降順ソートして nucleus 集合を切り出す
    let top_p = (params.top_p as f64).clamp(1e-9, 1.0);
    let active_slice: &[(u32, f64)];
    let active_sum: f64;

    if top_p < 1.0 && candidates.len() > 1 {
        candidates.sort_unstable_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });

        let target = top_p * total_weight;
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        for &(_, w) in &candidates {
            cum += w;
            keep += 1;
            if cum >= target {
                break;
            }
        }
        active_slice = &candidates[..keep.max(1)];
        active_sum = cum;
    } else {
        active_slice = &candidates[..];
        active_sum = total_weight;
    }

    // 4. 累積分布からサンプリング
    let r: f64 = rng.gen::<f64>() * active_sum;
    let mut acc = 0.0f64;
    for &(tok_id, w) in active_slice {
        acc += w;
        if r < acc {
            return tok_id;
        }
    }
    active_slice
        .last()
        .map(|&(id, _)| id)
        .unwrap_or(best_idx as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validation() {
        assert!(SamplingParams::default().validate().is_ok());
        assert!(SamplingParams {
            temperature: 0.7,
            top_p: 0.9,
            seed: Some(42),
        }
        .validate()
        .is_ok());
        assert!(SamplingParams {
            temperature: -0.1,
            top_p: 1.0,
            seed: None,
        }
        .validate()
        .is_err());
        assert!(SamplingParams {
            temperature: 2.5,
            top_p: 1.0,
            seed: None,
        }
        .validate()
        .is_err());
        assert!(SamplingParams {
            temperature: 0.5,
            top_p: 0.0,
            seed: None,
        }
        .validate()
        .is_err());
        assert!(SamplingParams {
            temperature: 0.5,
            top_p: 1.1,
            seed: None,
        }
        .validate()
        .is_err());
    }

    #[test]
    fn test_greedy_returns_argmax() {
        let logits = vec![-1.0, 2.5, 5.2, 5.1, f32::NAN, f32::NEG_INFINITY];
        let mut rng = SamplerRng::new(Some(123));
        let params = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            seed: Some(123),
        };
        for _ in 0..20 {
            assert_eq!(rng.sample(&logits, &params), 2);
        }
    }

    #[test]
    fn test_top_p_truncates_low_prob_tokens() {
        // softmax([10.0, 9.0, 0.0, 0.0]) -> tok0 ~= 73.1%, tok1 ~= 26.9%, tok2/3 ~= 0.003%
        let logits = vec![10.0, 9.0, 0.0, 0.0];
        let mut rng = SamplerRng::new(Some(999));

        // top_p = 0.5 -> tok0 (73.1%) のみ残る
        let p_strict = SamplingParams {
            temperature: 1.0,
            top_p: 0.5,
            seed: Some(999),
        };
        for _ in 0..100 {
            assert_eq!(rng.sample(&logits, &p_strict), 0);
        }

        // top_p = 0.9 -> tok0 と tok1 が選ばれ、tok2/tok3 は決して出ない
        let p_mid = SamplingParams {
            temperature: 1.0,
            top_p: 0.9,
            seed: Some(999),
        };
        let mut c0 = 0;
        let mut c1 = 0;
        for _ in 0..500 {
            let tok = rng.sample(&logits, &p_mid);
            assert!(tok == 0 || tok == 1, "unexpected token {}", tok);
            if tok == 0 {
                c0 += 1;
            } else {
                c1 += 1;
            }
        }
        assert!(c0 > 250 && c1 > 50, "c0={}, c1={}", c0, c1);
    }

    #[test]
    fn test_seed_reproducibility() {
        let logits = vec![1.0, 1.1, 1.2, 0.9, 1.05];
        let params = SamplingParams {
            temperature: 0.8,
            top_p: 0.95,
            seed: Some(2026),
        };
        let mut rng1 = SamplerRng::new(params.seed);
        let mut rng2 = SamplerRng::new(params.seed);
        let seq1: Vec<u32> = (0..50).map(|_| rng1.sample(&logits, &params)).collect();
        let seq2: Vec<u32> = (0..50).map(|_| rng2.sample(&logits, &params)).collect();
        assert_eq!(seq1, seq2);
    }
}
