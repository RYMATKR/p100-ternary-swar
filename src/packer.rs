use rayon::prelude::*;

/// Mode A パック済み重み（Column-Major: [K, M_pad / 8] の uint2 配列）
/// 1要素あたり (P, N) の 2 個の u32 = 8 Byte で 8 行分を格納 (1.0 Byte/param)
#[derive(Debug, Clone)]
pub struct PackedWeightModeA {
    pub m: usize,
    pub k: usize,
    pub num_row_blocks: usize,
    /// Interleaved [P_0, N_0, P_1, N_1, ...] 形式 (CUDA 側で uint2* として参照)
    pub data: Vec<u32>,
}

impl PackedWeightModeA {
    /// Row-Major の 3値重み行列 `weights[row * k + col]` (値は -1, 0, +1) を
    /// Mode A (Column-Major 転置 uint2) に並列パッキングする。
    pub fn pack(weights: &[i8], m: usize, k: usize) -> Self {
        assert_eq!(weights.len(), m * k, "weights length mismatch");
        let num_row_blocks = (m + 7) / 8;
        let mut data = vec![0u32; k * num_row_blocks * 2];

        // 列 k ごとに並列パッキング
        data.par_chunks_mut(num_row_blocks * 2)
            .enumerate()
            .for_each(|(col, col_slice)| {
                for b in 0..num_row_blocks {
                    let mut p_mask = 0u32;
                    let mut n_mask = 0u32;
                    let row_base = b * 8;
                    for lane in 0..8 {
                        let row = row_base + lane;
                        if row < m {
                            let w = weights[row * k + col];
                            match w {
                                1 => p_mask |= 0x7u32 << (4 * lane),
                                -1 => n_mask |= 0x7u32 << (4 * lane),
                                0 => {}
                                other => panic!("Invalid ternary weight {} at ({}, {})", other, row, col),
                            }
                        }
                    }
                    col_slice[b * 2] = p_mask;
                    col_slice[b * 2 + 1] = n_mask;
                }
            });

        Self {
            m,
            k,
            num_row_blocks,
            data,
        }
    }

    pub fn bytes(&self) -> usize {
        self.data.len() * std::mem::size_of::<u32>()
    }
}

/// Mode B パック済み重み（2bit/param = 0.25 Byte/param 極限圧縮）
/// Column-Major: [K_blocks4, num_row_blocks] の uint2 配列
/// 1つの uint2 (w.x, w.y) に 8行 x 4列 = 32パラメータを格納
#[derive(Debug, Clone)]
pub struct PackedWeightModeB {
    pub m: usize,
    pub k: usize,
    pub num_row_blocks: usize,
    pub num_k4_blocks: usize,
    /// Interleaved [w_pos_4, w_neg_4, ...] 形式 (CUDA 側で uint2* として参照)
    pub data: Vec<u32>,
}

impl PackedWeightModeB {
    pub fn pack(weights: &[i8], m: usize, k: usize) -> Self {
        assert_eq!(weights.len(), m * k, "weights length mismatch");
        let num_row_blocks = (m + 7) / 8;
        let num_k4_blocks = (k + 3) / 4;
        let mut data = vec![0u32; num_k4_blocks * num_row_blocks * 2];

        data.par_chunks_mut(num_row_blocks * 2)
            .enumerate()
            .for_each(|(k4, block_slice)| {
                let col_base = k4 * 4;
                for b in 0..num_row_blocks {
                    let row_base = b * 8;
                    let mut wp = 0u32;
                    let mut wn = 0u32;
                    for sub in 0..4 {
                        let col = col_base + sub;
                        if col >= k {
                            continue;
                        }
                        let mut p8 = 0u32;
                        let mut n8 = 0u32;
                        for lane in 0..8 {
                            let row = row_base + lane;
                            if row < m {
                                match weights[row * k + col] {
                                    1 => p8 |= 1u32 << lane,
                                    -1 => n8 |= 1u32 << lane,
                                    0 => {}
                                    other => panic!(
                                        "Invalid ternary weight {} at ({}, {})",
                                        other, row, col
                                    ),
                                }
                            }
                        }
                        wp |= p8 << (8 * sub);
                        wn |= n8 << (8 * sub);
                    }
                    block_slice[b * 2] = wp;
                    block_slice[b * 2 + 1] = wn;
                }
            });

        Self {
            m,
            k,
            num_row_blocks,
            num_k4_blocks,
            data,
        }
    }

    pub fn bytes(&self) -> usize {
        self.data.len() * std::mem::size_of::<u32>()
    }
}
