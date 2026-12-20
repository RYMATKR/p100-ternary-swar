/// CPU 側の厳密リファレンス実装（3bit 動的量子化 & 3値内積）

/// 入力 X (FP32) を 3bit [-3, +3] に動的量子化（CUDA カーネルと同一丸め規則）
pub fn quantize_input_3bit_cpu(x: &[f32]) -> (Vec<i8>, f32) {
    let max_val = x.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
    if max_val == 0.0 {
        return (vec![0i8; x.len()], 0.0);
    }
    let alpha = max_val / 3.0;
    let inv_alpha = 3.0 / max_val;
    let q = x
        .iter()
        .map(|&v| (v * inv_alpha).round().clamp(-3.0, 3.0) as i8)
        .collect();
    (q, alpha)
}

/// 厳密な整数内積: Y_int[m] = sum_k W[m, k] * q[k]
pub fn ternary_gemv_i32_cpu(weights: &[i8], q_x: &[i8], m: usize, k: usize) -> Vec<i32> {
    assert_eq!(weights.len(), m * k);
    assert_eq!(q_x.len(), k);
    let mut y = vec![0i32; m];
    for row in 0..m {
        let mut acc = 0i32;
        let row_slice = &weights[row * k..(row + 1) * k];
        for col in 0..k {
            acc += (row_slice[col] as i32) * (q_x[col] as i32);
        }
        y[row] = acc;
    }
    y
}

/// スケール適用後の FP32 出力: Y_f32[m] = float(Y_int[m]) * (alpha_x * w_scales[m])
pub fn ternary_gemv_f32_cpu(
    weights: &[i8],
    x: &[f32],
    w_scales: &[f32],
    m: usize,
    k: usize,
) -> (Vec<i32>, Vec<f32>, f32) {
    let (q_x, alpha_x) = quantize_input_3bit_cpu(x);
    let y_i32 = ternary_gemv_i32_cpu(weights, &q_x, m, k);
    let y_f32 = y_i32
        .iter()
        .enumerate()
        .map(|(row, &v)| (v as f32) * (alpha_x * w_scales[row]))
        .collect();
    (y_i32, y_f32, alpha_x)
}
