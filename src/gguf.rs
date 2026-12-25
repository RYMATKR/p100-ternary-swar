use half::f16;
use memmap2::Mmap;
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

pub const GGML_TYPE_F32: u32 = 0;
pub const GGML_TYPE_F16: u32 = 1;
pub const GGML_TYPE_Q4_0: u32 = 2;
pub const GGML_TYPE_Q4_1: u32 = 3;
pub const GGML_TYPE_Q8_0: u32 = 8;
pub const GGML_TYPE_Q2_0: u32 = 42;
pub const GGML_TYPE_PQ2_0: u32 = 142;
pub const GGML_TYPE_TQ1_G: u32 = 144;

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>, // GGML 順: [ne0 (K), ne1 (M), ...]
    pub ttype: u32,
    pub offset: u64,    // data_offset からの相対オフセット
}

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    StrArray(Vec<String>),
    I32Array(Vec<i32>),
    BoolArray(Vec<bool>),
    ArraySummary { elem_type: u32, len: u64 },
}

pub struct GgufFile {
    mmap: Mmap,
    pub version: u32,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, TensorInfo>,
    pub tensor_order: Vec<String>,
    pub data_offset: usize,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn read_u8(&mut self) -> Result<u8, String> {
        if self.pos + 1 > self.buf.len() {
            return Err("unexpected EOF".into());
        }
        let v = self.buf[self.pos];
        self.pos += 1;
        Ok(v)
    }
    fn read_u16(&mut self) -> Result<u16, String> {
        if self.pos + 2 > self.buf.len() {
            return Err("unexpected EOF".into());
        }
        let v = u16::from_le_bytes(self.buf[self.pos..self.pos + 2].try_into().unwrap());
        self.pos += 2;
        Ok(v)
    }
    fn read_u32(&mut self) -> Result<u32, String> {
        if self.pos + 4 > self.buf.len() {
            return Err("unexpected EOF".into());
        }
        let v = u32::from_le_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        Ok(v)
    }
    fn read_u64(&mut self) -> Result<u64, String> {
        if self.pos + 8 > self.buf.len() {
            return Err("unexpected EOF".into());
        }
        let v = u64::from_le_bytes(self.buf[self.pos..self.pos + 8].try_into().unwrap());
        self.pos += 8;
        Ok(v)
    }
    fn read_str(&mut self) -> Result<String, String> {
        let len = self.read_u64()? as usize;
        if self.pos + len > self.buf.len() {
            return Err("unexpected EOF reading string".into());
        }
        let s = String::from_utf8_lossy(&self.buf[self.pos..self.pos + len]).into_owned();
        self.pos += len;
        Ok(s)
    }
    fn skip(&mut self, n: usize) -> Result<(), String> {
        if self.pos + n > self.buf.len() {
            return Err("unexpected EOF skipping".into());
        }
        self.pos += n;
        Ok(())
    }
    fn read_val(&mut self, vtype: u32, keep_key: &str) -> Result<GgufValue, String> {
        match vtype {
            0 => Ok(GgufValue::U8(self.read_u8()?)),
            1 => Ok(GgufValue::I8(self.read_u8()? as i8)),
            2 => Ok(GgufValue::U16(self.read_u16()?)),
            3 => Ok(GgufValue::I16(self.read_u16()? as i16)),
            4 => Ok(GgufValue::U32(self.read_u32()?)),
            5 => Ok(GgufValue::I32(self.read_u32()? as i32)),
            6 => Ok(GgufValue::F32(f32::from_bits(self.read_u32()?))),
            7 => Ok(GgufValue::Bool(self.read_u8()? != 0)),
            8 => Ok(GgufValue::Str(self.read_str()?)),
            9 => {
                let elem_type = self.read_u32()?;
                let len = self.read_u64()?;
                let want_str = matches!(
                    keep_key,
                    "tokenizer.ggml.tokens"
                        | "tokenizer.ggml.merges"
                        | "prism.hadamard.weight_names"
                        | "prism.hadamard.inverse_weight_names"
                );
                let want_i32 = matches!(
                    keep_key,
                    "prism.hadamard.sign_widths"
                        | "prism.hadamard.sign_values"
                        | "qwen35.rope.dimension_sections"
                        | "muse_glimmer.layer_is_full"
                );
                let want_bool = matches!(
                    keep_key,
                    "muse-glimmer.attention.sliding_window_pattern"
                        | "muse_glimmer.attention.sliding_window_pattern"
                );
                if elem_type == 8 {
                    if want_str {
                        let mut v = Vec::with_capacity(len as usize);
                        for _ in 0..len {
                            v.push(self.read_str()?);
                        }
                        return Ok(GgufValue::StrArray(v));
                    } else {
                        for _ in 0..len {
                            let slen = self.read_u64()? as usize;
                            self.skip(slen)?;
                        }
                    }
                } else if elem_type == 5 && want_i32 {
                    let mut v = Vec::with_capacity(len as usize);
                    for _ in 0..len {
                        v.push(self.read_u32()? as i32);
                    }
                    return Ok(GgufValue::I32Array(v));
                } else if elem_type == 7 && want_bool {
                    let mut v = Vec::with_capacity(len as usize);
                    for _ in 0..len {
                        v.push(self.read_u8()? != 0);
                    }
                    return Ok(GgufValue::BoolArray(v));
                } else {
                    let elem_sz = match elem_type {
                        0 | 1 | 7 => 1,
                        2 | 3 => 2,
                        4 | 5 | 6 => 4,
                        10 | 11 | 12 => 8,
                        _ => return Err(format!("unknown array elem type {}", elem_type)),
                    };
                    self.skip((len as usize) * elem_sz)?;
                }
                Ok(GgufValue::ArraySummary { elem_type, len })
            }
            10 => Ok(GgufValue::U64(self.read_u64()?)),
            11 => Ok(GgufValue::I64(self.read_u64()? as i64)),
            12 => Ok(GgufValue::F64(f64::from_bits(self.read_u64()?))),
            _ => Err(format!("unknown GGUF value type {}", vtype)),
        }
    }
}

impl GgufFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("open failed: {}", e))?;
        let mmap = unsafe { Mmap::map(&file).map_err(|e| format!("mmap failed: {}", e))? };

        let mut cur = Cursor { buf: &mmap, pos: 0 };
        if cur.buf.len() < 24 || &cur.buf[0..4] != b"GGUF" {
            return Err("not a GGUF file".into());
        }
        cur.pos = 4;
        let version = cur.read_u32()?;
        let n_tensors = cur.read_u64()? as usize;
        let n_kv = cur.read_u64()? as usize;

        let mut metadata = HashMap::with_capacity(n_kv);
        let mut alignment: usize = 32;
        for _ in 0..n_kv {
            let k = cur.read_str()?;
            let vtype = cur.read_u32()?;
            let val = cur.read_val(vtype, &k)?;
            if k == "general.alignment" {
                if let GgufValue::U32(a) = val {
                    alignment = a as usize;
                }
            }
            metadata.insert(k, val);
        }

        let mut tensors = HashMap::with_capacity(n_tensors);
        let mut tensor_order = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = cur.read_str()?;
            let ndims = cur.read_u32()? as usize;
            let mut dims = Vec::with_capacity(ndims);
            for _ in 0..ndims {
                dims.push(cur.read_u64()?);
            }
            let ttype = cur.read_u32()?;
            let offset = cur.read_u64()?;
            tensor_order.push(name.clone());
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    dims,
                    ttype,
                    offset,
                },
            );
        }

        let data_offset = (cur.pos + alignment - 1) & !(alignment - 1);
        Ok(Self {
            mmap,
            version,
            metadata,
            tensors,
            tensor_order,
            data_offset,
        })
    }

    pub fn tensor_bytes(&self, info: &TensorInfo, byte_len: usize) -> Result<&[u8], String> {
        let start = self.data_offset + info.offset as usize;
        let end = start + byte_len;
        if end > self.mmap.len() {
            return Err(format!("tensor {} out of bounds", info.name));
        }
        Ok(&self.mmap[start..end])
    }

    pub fn get_bool_array(&self, key: &str) -> Option<&[bool]> {
        match self.metadata.get(key) {
            Some(GgufValue::BoolArray(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn read_f32_tensor(&self, name: &str) -> Result<Vec<f32>, String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor not found: {}", name))?;
        if info.ttype != GGML_TYPE_F32 {
            return Err(format!("tensor {} is type {}, expected F32", name, info.ttype));
        }
        let n_elems: usize = info.dims.iter().map(|&d| d as usize).product();
        let bytes = self.tensor_bytes(info, n_elems * 4)?;
        let mut out = Vec::with_capacity(n_elems);
        for chunk in bytes.chunks_exact(4) {
            out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
        }
        Ok(out)
    }

    /// PQ2_0 (type 142) テンソルの 1 行（例: token_embd.weight の 1 トークン）をオンデマンド逆量子化
    /// PQ2_0 テンソル全体の生バイト列参照を返す (GPU VRAM 常駐 Embedding 用)
    pub fn read_pq2_0_raw_slice(&self, name: &str) -> Result<&[u8], String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor not found: {}", name))?;
        if info.ttype != GGML_TYPE_PQ2_0 {
            return Err(format!("tensor {} is type {}, expected PQ2_0", name, info.ttype));
        }
        let k = info.dims[0] as usize;
        let m = info.dims[1] as usize;
        let total_bytes = m * (k / 128) * 34;
        let start = self.data_offset + info.offset as usize;
        Ok(&self.mmap[start..start + total_bytes])
    }

    pub fn read_pq2_0_row(&self, name: &str, row_idx: usize) -> Result<Vec<f32>, String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor not found: {}", name))?;
        if info.ttype != GGML_TYPE_PQ2_0 {
            return Err(format!("tensor {} is type {}, expected PQ2_0", name, info.ttype));
        }
        let k = info.dims[0] as usize;
        let m = info.dims[1] as usize;
        if row_idx >= m {
            return Err(format!("row_idx {} >= {}", row_idx, m));
        }
        let num_groups = k / 128;
        let block_bytes = 34;
        let row_bytes = num_groups * block_bytes;
        let start = self.data_offset + info.offset as usize + row_idx * row_bytes;
        let raw = &self.mmap[start..start + row_bytes];
        let mut out = vec![0.0f32; k];
        for g in 0..num_groups {
            let off = g * block_bytes;
            let d = f16::from_bits(u16::from_le_bytes([raw[off], raw[off + 1]])).to_f32();
            for q in 0..32 {
                let b = raw[off + 2 + q];
                for sub in 0..4 {
                    let w = (((b >> (sub * 2)) & 0x03) as i32 - 1) as f32;
                    out[g * 128 + q * 4 + sub] = w * d;
                }
            }
        }
        Ok(out)
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        match self.metadata.get(key) {
            Some(GgufValue::Str(s)) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn get_u32(&self, key: &str) -> Option<u32> {
        match self.metadata.get(key) {
            Some(GgufValue::U32(v)) => Some(*v),
            Some(GgufValue::I32(v)) => Some(*v as u32),
            _ => None,
        }
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        match self.metadata.get(key) {
            Some(GgufValue::F32(v)) => Some(*v),
            _ => None,
        }
    }

    pub fn get_str_array(&self, key: &str) -> Option<&[String]> {
        match self.metadata.get(key) {
            Some(GgufValue::StrArray(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn get_i32_array(&self, key: &str) -> Option<&[i32]> {
        match self.metadata.get(key) {
            Some(GgufValue::I32Array(v)) => Some(v.as_slice()),
            _ => None,
        }
    }
}

/// Group-128 (PQ2_0) パック済み重み + Column-Major 転置 FP16 スケール
#[derive(Debug, Clone)]
pub struct PackedGroup128Weight {
    pub m: usize,
    pub k: usize,
    pub num_row_blocks: usize,
    pub num_k4_blocks: usize,
    pub num_groups: usize, // K / 128
    /// Mode B 2bit パック重み: Column-Major [num_k4_blocks, num_row_blocks] の uint2 (0.25 Byte/param)
    pub w_packed: Vec<u32>,
    /// グループごとのスケール: Column-Major [num_groups, M_pad] (FP16 raw bits)
    pub scales: Vec<u16>,
    /// 2bit 値の分布統計: [count(-1), count(0), count(+1), count(+2)]
    pub hist: [u64; 4],
}

impl PackedGroup128Weight {
    /// 単一の PQ2_0 テンソルをパッキング
    pub fn from_gguf_pq2_0(gguf: &GgufFile, tensor_name: &str) -> Result<Self, String> {
        Self::from_gguf_pq2_0_concat(gguf, &[tensor_name])
    }

    /// 同じ入力次元 K を持つ複数の PQ2_0 テンソルを出力行方向 (M) に水平融合してパッキング
    /// (QKV融合 / Gate+Up融合 によりカーネル起動と SMEM 入力ロードを大幅削減)
    pub fn from_gguf_pq2_0_concat(gguf: &GgufFile, tensor_names: &[&str]) -> Result<Self, String> {
        if tensor_names.is_empty() {
            return Err("empty tensor_names".into());
        }
        let mut slices: Vec<(&[u8], usize)> = Vec::with_capacity(tensor_names.len());
        let mut k_common = 0usize;
        let mut m_total = 0usize;
        let block_bytes = 2 + 32; // fp16 d (2B) + qs[32] (32B) = 34B

        for (idx, &name) in tensor_names.iter().enumerate() {
            let info = gguf
                .tensors
                .get(name)
                .ok_or_else(|| format!("tensor not found: {}", name))?;
            if info.ttype != GGML_TYPE_PQ2_0 {
                return Err(format!("tensor {} is type {}, expected PQ2_0 (142)", name, info.ttype));
            }
            if info.dims.len() != 2 {
                return Err(format!("tensor {} is not 2D: {:?}", name, info.dims));
            }
            let k = info.dims[0] as usize;
            let m = info.dims[1] as usize;
            if k % 128 != 0 {
                return Err(format!("K={} is not divisible by 128", k));
            }
            if idx == 0 {
                k_common = k;
            } else if k != k_common {
                return Err(format!("K mismatch in concat: {} vs {}", k, k_common));
            }
            let row_bytes = (k / 128) * block_bytes;
            let raw = gguf.tensor_bytes(info, m * row_bytes)?;
            slices.push((raw, m));
            m_total += m;
        }

        let k = k_common;
        let m = m_total;
        let num_groups = k / 128;
        let row_bytes = num_groups * block_bytes;

        let num_row_blocks = (m + 7) / 8;
        let m_pad = num_row_blocks * 8;
        let num_k4_blocks = k / 4;

        let mut w_packed = vec![0u32; num_k4_blocks * num_row_blocks * 2];
        let mut scales = vec![0u16; num_groups * m_pad];

        // 行インデックス -> (slice_idx, local_row) のルックアップ用オフセット
        let mut row_offsets = Vec::with_capacity(slices.len());
        let mut acc_m = 0usize;
        for &(_, sm) in &slices {
            row_offsets.push((acc_m, acc_m + sm));
            acc_m += sm;
        }
        let locate_row = |row: usize| -> (&[u8], usize) {
            for (i, &(start, end)) in row_offsets.iter().enumerate() {
                if row < end {
                    return (slices[i].0, row - start);
                }
            }
            unreachable!()
        };

        let k4_per_group = 32;
        let chunk_u32 = k4_per_group * num_row_blocks * 2;

        let group_hists: Vec<[u64; 4]> = w_packed
            .par_chunks_mut(chunk_u32)
            .zip(scales.par_chunks_mut(m_pad))
            .enumerate()
            .map(|(g, (wp_chunk, sc_chunk))| {
                let mut h = [0u64; 4];
                for row in 0..m {
                    let (raw, lrow) = locate_row(row);
                    let blk_off = lrow * row_bytes + g * block_bytes;
                    sc_chunk[row] = u16::from_le_bytes([raw[blk_off], raw[blk_off + 1]]);
                }

                for q in 0..k4_per_group {
                    let q_slice = &mut wp_chunk[q * num_row_blocks * 2..(q + 1) * num_row_blocks * 2];
                    for b in 0..num_row_blocks {
                        let row_base = b * 8;
                        let mut wp = 0u32;
                        let mut wn = 0u32;
                        for lane in 0..8 {
                            let row = row_base + lane;
                            if row >= m {
                                continue;
                            }
                            let (raw, lrow) = locate_row(row);
                            let blk_off = lrow * row_bytes + g * block_bytes;
                            let byte_q = raw[blk_off + 2 + q];
                            for sub in 0..4 {
                                let code = (byte_q >> (sub * 2)) & 0x03;
                                h[code as usize] += 1;
                                match code {
                                    0 => wn |= (1u32 << lane) << (8 * sub),
                                    1 => {}
                                    2 | 3 => wp |= (1u32 << lane) << (8 * sub),
                                    _ => unreachable!(),
                                }
                            }
                        }
                        q_slice[b * 2] = wp;
                        q_slice[b * 2 + 1] = wn;
                    }
                }
                h
            })
            .collect();

        let mut hist = [0u64; 4];
        for h in group_hists {
            for i in 0..4 {
                hist[i] += h[i];
            }
        }

        Ok(Self {
            m,
            k,
            num_row_blocks,
            num_k4_blocks,
            num_groups,
            w_packed,
            scales,
            hist,
        })
    }

    /// 厳密 FP32 リファレンス計算（GGUF の PQ2_0 から直接逆量子化して内積を計算）
    pub fn reference_gemv_fp32(gguf: &GgufFile, tensor_name: &str, x: &[f32]) -> Result<Vec<f32>, String> {
        let info = gguf
            .tensors
            .get(tensor_name)
            .ok_or_else(|| format!("tensor not found: {}", tensor_name))?;
        let k = info.dims[0] as usize;
        let m = info.dims[1] as usize;
        assert_eq!(x.len(), k);
        let num_groups = k / 128;
        let block_bytes = 34;
        let row_bytes = num_groups * block_bytes;
        let raw = gguf.tensor_bytes(info, m * row_bytes)?;

        let y: Vec<f32> = (0..m)
            .into_par_iter()
            .map(|row| {
                let mut sum = 0.0f64;
                for g in 0..num_groups {
                    let blk_off = row * row_bytes + g * block_bytes;
                    let d = f16::from_bits(u16::from_le_bytes([raw[blk_off], raw[blk_off + 1]])).to_f32() as f64;
                    let mut gsum = 0.0f64;
                    let x_base = g * 128;
                    for q in 0..32 {
                        let byte_q = raw[blk_off + 2 + q];
                        for sub in 0..4 {
                            let w = (((byte_q >> (sub * 2)) & 0x03) as i32 - 1) as f64;
                            gsum += w * (x[x_base + q * 4 + sub] as f64);
                        }
                    }
                    sum += gsum * d;
                }
                sum as f32
            })
            .collect();
        Ok(y)
    }

    pub fn packed_bytes(&self) -> usize {
        self.w_packed.len() * 4 + self.scales.len() * 2
    }
}

/// 5要素 = 1バイト (3^5 = 243 <= 256, 正味 26 Byte / 128要素 = 1.625 bit/param)
/// T-MAC 共有メモリ LUT 用パック済み重み (Column-Major: [num_groups, M_pad])
#[derive(Debug, Clone)]
pub struct PackedTmacGroup128Weight {
    pub m: usize,
    pub k: usize,
    pub m_pad: usize,
    pub num_groups: usize,
    /// 前半 16 バイト (80要素): [num_groups, M_pad] の uint4 (u32 x 4)
    pub b0_15: Vec<u32>,
    /// 中盤  8 バイト (40要素): [num_groups, M_pad] の uint2 (u32 x 2)
    pub b16_23: Vec<u32>,
    /// 終盤  2 バイト ( 8要素): [num_groups, M_pad] の u16
    pub b24_25: Vec<u16>,
    /// グループごとの FP16 スケール: [num_groups, M_pad]
    pub scales: Vec<u16>,
}

impl PackedTmacGroup128Weight {
    pub fn from_gguf_pq2_0_concat(gguf: &GgufFile, tensor_names: &[&str]) -> Result<Self, String> {
        if tensor_names.is_empty() {
            return Err("empty tensor_names".into());
        }
        let mut slices: Vec<(&[u8], usize)> = Vec::with_capacity(tensor_names.len());
        let mut k_common = 0usize;
        let mut m_total = 0usize;
        let block_bytes = 34usize;

        for (idx, &name) in tensor_names.iter().enumerate() {
            let info = gguf
                .tensors
                .get(name)
                .ok_or_else(|| format!("tensor not found: {}", name))?;
            if info.ttype != GGML_TYPE_PQ2_0 || info.dims.len() != 2 {
                return Err(format!("invalid PQ2_0 tensor {}", name));
            }
            let k = info.dims[0] as usize;
            let m = info.dims[1] as usize;
            if k % 128 != 0 {
                return Err(format!("K={} not divisible by 128", k));
            }
            if idx == 0 {
                k_common = k;
            } else if k != k_common {
                return Err(format!("K mismatch {} vs {}", k, k_common));
            }
            let raw = gguf.tensor_bytes(info, m * (k / 128) * block_bytes)?;
            slices.push((raw, m));
            m_total += m;
        }

        let k = k_common;
        let m = m_total;
        let num_groups = k / 128;
        let row_bytes = num_groups * block_bytes;
        let m_pad = ((m + 7) / 8) * 8;

        let mut row_offsets = Vec::with_capacity(slices.len());
        let mut acc_m = 0usize;
        for &(_, sm) in &slices {
            row_offsets.push((acc_m, acc_m + sm));
            acc_m += sm;
        }
        let locate_row = |row: usize| -> (&[u8], usize) {
            for (i, &(start, end)) in row_offsets.iter().enumerate() {
                if row < end {
                    return (slices[i].0, row - start);
                }
            }
            unreachable!()
        };

        let mut b0_15 = vec![0u32; num_groups * m_pad * 4];
        let mut b16_23 = vec![0u32; num_groups * m_pad * 2];
        let mut b24_25 = vec![0u16; num_groups * m_pad];
        let mut scales = vec![0u16; num_groups * m_pad];

        b0_15
            .par_chunks_mut(m_pad * 4)
            .zip(b16_23.par_chunks_mut(m_pad * 2))
            .zip(b24_25.par_chunks_mut(m_pad))
            .zip(scales.par_chunks_mut(m_pad))
            .enumerate()
            .for_each(|(g, (((c_hi, c_mid), c_lo), c_sc))| {
                for row in 0..m {
                    let (raw, lrow) = locate_row(row);
                    let blk_off = lrow * row_bytes + g * block_bytes;
                    c_sc[row] = u16::from_le_bytes([raw[blk_off], raw[blk_off + 1]]);

                    // 128要素の trits d in {0, 1, 2} (-1->0, 0->1, +1->2) を展開
                    let mut trits = [1u8; 130]; // 末尾2要素は 0 (d=1) パディング
                    for q in 0..32 {
                        let byte_q = raw[blk_off + 2 + q];
                        for sub in 0..4 {
                            let code = (byte_q >> (sub * 2)) & 0x03;
                            trits[q * 4 + sub] = if code > 2 { 2 } else { code };
                        }
                    }

                    // 26個の 5要素バイト (0..242) にパック
                    let mut packed26 = [0u8; 26];
                    for j in 0..26 {
                        let base = j * 5;
                        let v = (trits[base] as u32)
                            + 3 * (trits[base + 1] as u32)
                            + 9 * (trits[base + 2] as u32)
                            + 27 * (trits[base + 3] as u32)
                            + 81 * (trits[base + 4] as u32);
                        packed26[j] = v as u8;
                    }

                    // uint4 (b0..15)
                    for w in 0..4 {
                        c_hi[row * 4 + w] = u32::from_le_bytes([
                            packed26[w * 4],
                            packed26[w * 4 + 1],
                            packed26[w * 4 + 2],
                            packed26[w * 4 + 3],
                        ]);
                    }
                    // uint2 (b16..23)
                    for w in 0..2 {
                        c_mid[row * 2 + w] = u32::from_le_bytes([
                            packed26[16 + w * 4],
                            packed26[16 + w * 4 + 1],
                            packed26[16 + w * 4 + 2],
                            packed26[16 + w * 4 + 3],
                        ]);
                    }
                    // uint16 (b24..25)
                    c_lo[row] = u16::from_le_bytes([packed26[24], packed26[25]]);
                }
            });

        Ok(Self {
            m,
            k,
            m_pad,
            num_groups,
            b0_15,
            b16_23,
            b24_25,
            scales,
        })
    }
}

/// Group-32 Q4_0 パック済み重み（F16 テンソルからロード時に rayon 並列変換、RAM 退避ゼロ VRAM 常駐用）
/// q_data: [M, K / 8] (u32, 各 nibble = q + 8, q in [-8, +7])
/// scales: [M, K / 32] (u16 FP16)
#[derive(Debug, Clone)]
pub struct PackedQ4Group32Weight {
    pub m: usize,
    pub k: usize,
    pub q_data: Vec<u32>,
    pub scales: Vec<u16>,
}

impl PackedQ4Group32Weight {
    pub fn from_gguf_f16_concat(gguf: &GgufFile, names: &[&str]) -> Result<Self, String> {
        let mut total_m = 0usize;
        let mut k_common: Option<usize> = None;
        let mut slices: Vec<(&[u8], usize, usize)> = Vec::with_capacity(names.len());

        for &name in names {
            let info = gguf
                .tensors
                .get(name)
                .ok_or_else(|| format!("tensor not found: {}", name))?;
            if info.ttype != GGML_TYPE_F16 {
                return Err(format!("tensor {} is type {}, expected F16", name, info.ttype));
            }
            if info.dims.len() != 2 {
                return Err(format!("tensor {} must be 2D", name));
            }
            let k = info.dims[0] as usize;
            let m = info.dims[1] as usize;
            if k % 32 != 0 {
                return Err(format!("tensor {} k={} not divisible by 32", name, k));
            }
            if let Some(kc) = k_common {
                if kc != k {
                    return Err(format!("concat k mismatch: {} vs {}", kc, k));
                }
            } else {
                k_common = Some(k);
            }
            let raw = gguf.tensor_bytes(info, m * k * 2)?;
            slices.push((raw, total_m, m));
            total_m += m;
        }

        let k = k_common.ok_or("empty concat list")?;
        let m = total_m;
        let words_per_row = k / 8;
        let groups_per_row = k / 32;

        let mut q_data = vec![0u32; m * words_per_row];
        let mut scales = vec![0u16; m * groups_per_row];

        let locate_row = |row: usize| -> (&[u8], usize) {
            for &(raw, start, len) in &slices {
                if row < start + len {
                    return (raw, row - start);
                }
            }
            unreachable!()
        };

        q_data
            .par_chunks_mut(words_per_row)
            .zip(scales.par_chunks_mut(groups_per_row))
            .enumerate()
            .for_each(|(row, (q_row, s_row))| {
                let (raw, lrow) = locate_row(row);
                let row_off = lrow * k * 2;
                for g in 0..groups_per_row {
                    let g_off = row_off + g * 32 * 2;
                    let mut vals = [0.0f32; 32];
                    let mut amax = 0.0f32;
                    for j in 0..32 {
                        let o = g_off + j * 2;
                        let v = f16::from_bits(u16::from_le_bytes([raw[o], raw[o + 1]])).to_f32();
                        vals[j] = v;
                        let av = v.abs();
                        if av > amax {
                            amax = av;
                        }
                    }
                    let d = if amax > 0.0 { amax / 7.0 } else { 0.0 };
                    let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
                    s_row[g] = f16::from_f32(d).to_bits();

                    for w in 0..4 {
                        let mut word = 0u32;
                        for j in 0..8 {
                            let q = (vals[w * 8 + j] * inv_d).round().clamp(-7.0, 7.0) as i32;
                            let nib = (q + 8) as u32;
                            word |= (nib & 0xFu32) << (j * 4);
                        }
                        q_row[g * 4 + w] = word;
                    }
                }
            });

        Ok(Self { m, k, q_data, scales })
    }
}

/// Group-32 Q8_0 パック済み重み（保護層 Attention / LM Head 用）
/// q_data: [M, K / 4] (u32, 4 x i8 packed little-endian)
/// scales: [M, K / 32] (u16 FP16)
#[derive(Debug, Clone)]
pub struct PackedQ8Group32Weight {
    pub m: usize,
    pub k: usize,
    pub q_data: Vec<u32>,
    pub scales: Vec<u16>,
}

impl PackedQ8Group32Weight {
    pub fn from_gguf_f16_concat(gguf: &GgufFile, names: &[&str]) -> Result<Self, String> {
        let mut total_m = 0usize;
        let mut k_common: Option<usize> = None;
        let mut slices: Vec<(&[u8], usize, usize)> = Vec::with_capacity(names.len());

        for &name in names {
            let info = gguf
                .tensors
                .get(name)
                .ok_or_else(|| format!("tensor not found: {}", name))?;
            if info.ttype != GGML_TYPE_F16 {
                return Err(format!("tensor {} is type {}, expected F16", name, info.ttype));
            }
            if info.dims.len() != 2 {
                return Err(format!("tensor {} must be 2D", name));
            }
            let k = info.dims[0] as usize;
            let m = info.dims[1] as usize;
            if k % 32 != 0 {
                return Err(format!("tensor {} k={} not divisible by 32", name, k));
            }
            if let Some(kc) = k_common {
                if kc != k {
                    return Err(format!("concat k mismatch: {} vs {}", kc, k));
                }
            } else {
                k_common = Some(k);
            }
            let raw = gguf.tensor_bytes(info, m * k * 2)?;
            slices.push((raw, total_m, m));
            total_m += m;
        }

        let k = k_common.ok_or("empty concat list")?;
        let m = total_m;
        let words_per_row = k / 4;
        let groups_per_row = k / 32;

        let mut q_data = vec![0u32; m * words_per_row];
        let mut scales = vec![0u16; m * groups_per_row];

        let locate_row = |row: usize| -> (&[u8], usize) {
            for &(raw, start, len) in &slices {
                if row < start + len {
                    return (raw, row - start);
                }
            }
            unreachable!()
        };

        q_data
            .par_chunks_mut(words_per_row)
            .zip(scales.par_chunks_mut(groups_per_row))
            .enumerate()
            .for_each(|(row, (q_row, s_row))| {
                let (raw, lrow) = locate_row(row);
                let row_off = lrow * k * 2;
                for g in 0..groups_per_row {
                    let g_off = row_off + g * 32 * 2;
                    let mut vals = [0.0f32; 32];
                    let mut amax = 0.0f32;
                    for j in 0..32 {
                        let o = g_off + j * 2;
                        let v = f16::from_bits(u16::from_le_bytes([raw[o], raw[o + 1]])).to_f32();
                        vals[j] = v;
                        let av = v.abs();
                        if av > amax {
                            amax = av;
                        }
                    }
                    let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
                    let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
                    s_row[g] = f16::from_f32(d).to_bits();

                    for w in 0..8 {
                        let q0 = (vals[w * 4 + 0] * inv_d).round().clamp(-127.0, 127.0) as i8 as u8;
                        let q1 = (vals[w * 4 + 1] * inv_d).round().clamp(-127.0, 127.0) as i8 as u8;
                        let q2 = (vals[w * 4 + 2] * inv_d).round().clamp(-127.0, 127.0) as i8 as u8;
                        let q3 = (vals[w * 4 + 3] * inv_d).round().clamp(-127.0, 127.0) as i8 as u8;
                        q_row[g * 8 + w] = u32::from_le_bytes([q0, q1, q2, q3]);
                    }
                }
            });

        Ok(Self { m, k, q_data, scales })
    }

    /// GGML 標準 Q8_0 (type 8, 34 bytes/block: f16 d + 32 x i8) をそのままロード
    pub fn from_gguf_q8_0(gguf: &GgufFile, name: &str) -> Result<Self, String> {
        Self::from_gguf_q8_0_opt(gguf, name, None)
    }

    /// GGML 標準 Q8_0 をロード (必要なら GGML_ROPE_TYPE_NORM interleaved 行順を NEOX half-split へ復元)
    pub fn from_gguf_q8_0_opt(
        gguf: &GgufFile,
        name: &str,
        unpermute_rope_head_dim: Option<usize>,
    ) -> Result<Self, String> {
        let info = gguf
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor not found: {}", name))?;
        if info.ttype != GGML_TYPE_Q8_0 {
            return Err(format!("tensor {} is type {}, expected Q8_0 (8)", name, info.ttype));
        }
        if info.dims.len() != 2 {
            return Err(format!("tensor {} must be 2D", name));
        }
        let k = info.dims[0] as usize;
        let m = info.dims[1] as usize;
        if k % 32 != 0 {
            return Err(format!("tensor {} k={} not divisible by 32", name, k));
        }
        if let Some(hd) = unpermute_rope_head_dim {
            if hd == 0 || hd % 2 != 0 || m % hd != 0 {
                return Err(format!("invalid rope head_dim {} for m={} ({})", hd, m, name));
            }
        }
        let groups_per_row = k / 32;
        let words_per_row = k / 4;
        let row_bytes = groups_per_row * 34;
        let raw = gguf.tensor_bytes(info, m * row_bytes)?;

        let mut q_data = vec![0u32; m * words_per_row];
        let mut scales = vec![0u16; m * groups_per_row];

        q_data
            .par_chunks_mut(words_per_row)
            .zip(scales.par_chunks_mut(groups_per_row))
            .enumerate()
            .for_each(|(dst_row, (q_row, s_row))| {
                let src_row = match unpermute_rope_head_dim {
                    Some(hd) => rope_norm_to_neox_src_row(dst_row, hd),
                    None => dst_row,
                };
                let rbase = src_row * row_bytes;
                for g in 0..groups_per_row {
                    let b = &raw[rbase + g * 34..rbase + (g + 1) * 34];
                    s_row[g] = u16::from_le_bytes([b[0], b[1]]);
                    for w in 0..8 {
                        let o = 2 + w * 4;
                        q_row[g * 8 + w] = u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
                    }
                }
            });

        Ok(Self { m, k, q_data, scales })
    }
}

/// Group-32 Q4_1 パック済み重み (Loyal Puli 1.5 Embedding / LM Head 用)
/// q_data: [M, K / 8] (u32, 8 x u4 packed little-endian, 隣接順 0..31)
/// dm    : [M, K / 32] (u32, low 16b = d_f16, high 16b = m_f16; w = q * d + m)
#[derive(Debug, Clone)]
pub struct PackedQ41Group32Weight {
    pub m: usize,
    pub k: usize,
    pub q_data: Vec<u32>,
    pub dm: Vec<u32>,
}

impl PackedQ41Group32Weight {
    /// GGML 標準 Q4_1 (type 3, 20 bytes/block: f16 d + f16 m + qs[16]) を隣接順へ再パック
    pub fn from_gguf_q4_1(gguf: &GgufFile, name: &str) -> Result<Self, String> {
        let info = gguf
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor not found: {}", name))?;
        if info.ttype != GGML_TYPE_Q4_1 {
            return Err(format!("tensor {} is type {}, expected Q4_1 (3)", name, info.ttype));
        }
        if info.dims.len() != 2 {
            return Err(format!("tensor {} must be 2D", name));
        }
        let k = info.dims[0] as usize;
        let m = info.dims[1] as usize;
        if k % 32 != 0 {
            return Err(format!("tensor {} k={} not divisible by 32", name, k));
        }
        let groups_per_row = k / 32;
        let words_per_row = k / 8;
        let row_bytes = groups_per_row * 20;
        let raw = gguf.tensor_bytes(info, m * row_bytes)?;

        let mut q_data = vec![0u32; m * words_per_row];
        let mut dm = vec![0u32; m * groups_per_row];

        q_data
            .par_chunks_mut(words_per_row)
            .zip(dm.par_chunks_mut(groups_per_row))
            .enumerate()
            .for_each(|(row, (q_row, dm_row))| {
                let rbase = row * row_bytes;
                for g in 0..groups_per_row {
                    let b = &raw[rbase + g * 20..rbase + (g + 1) * 20];
                    let d_bits = u16::from_le_bytes([b[0], b[1]]) as u32;
                    let m_bits = u16::from_le_bytes([b[2], b[3]]) as u32;
                    dm_row[g] = d_bits | (m_bits << 16);

                    // GGML Q4_1: qs[j] の下位 nibble = 要素 j (0..15), 上位 nibble = 要素 j+16 (16..31)
                    let qs = &b[4..20];
                    let mut w0 = 0u32;
                    let mut w1 = 0u32;
                    let mut w2 = 0u32;
                    let mut w3 = 0u32;
                    for j in 0..8 {
                        w0 |= ((qs[j] & 0x0F) as u32) << (j * 4);
                        w1 |= ((qs[j + 8] & 0x0F) as u32) << (j * 4);
                        w2 |= ((qs[j] >> 4) as u32) << (j * 4);
                        w3 |= ((qs[j + 8] >> 4) as u32) << (j * 4);
                    }
                    q_row[g * 4 + 0] = w0;
                    q_row[g * 4 + 1] = w1;
                    q_row[g * 4 + 2] = w2;
                    q_row[g * 4 + 3] = w3;
                }
            });

        Ok(Self { m, k, q_data, dm })
    }
}

/// Loyal Puli 1.5 TQ1_G (type 144, 58 bytes / 256 weights) を P100 向け Column-Major Pos/Neg 形式へ再パック
/// w_lo: Column-Major [K / 128, M] × 4 x u32 (uint4: 前半 64 要素 = 4 サブグループ, low16=pos, high16=neg)
/// w_hi: Column-Major [K / 128, M] × 4 x u32 (uint4: 後半 64 要素 = 4 サブグループ, low16=pos, high16=neg)
/// meta: Column-Major [K / 128, M] u32 (low16 = 8x2bit gains, high16 = f16(2^((s-128)/24) * out_scale[row]))
#[derive(Debug, Clone)]
pub struct PackedTq1GWeight {
    pub m: usize,
    pub k: usize,
    pub w_lo: Vec<u32>,
    pub w_hi: Vec<u32>,
    pub meta: Vec<u32>,
}

/// 58-byte block_tq1_g の 1 ブロック (256 weights) を 16-trit pos/neg マスク (16 x u32) + 2 x meta (2 x u32) へ厳密変換
pub fn repack_tq1_g_block(blk: &[u8; 58], out_scale: f32) -> ([u32; 16], [u32; 2]) {
    const POW3: [u8; 5] = [1, 3, 9, 27, 81];
    let qs = &blk[0..48];
    let qh = &blk[48..52];
    let g = &blk[52..56];
    let s = &blk[56..58];

    let mut trits4 = [0u32; 16];
    for c in 0..16 {
        let mut pos_mask: u32 = 0;
        let mut neg_mask: u32 = 0;
        for j in 0..16 {
            let q: u8 = if c < 10 {
                qs[16 * (c % 2) + j].wrapping_mul(POW3[c / 2])
            } else if c < 15 {
                qs[32 + j].wrapping_mul(POW3[c - 10])
            } else {
                qh[j % 4].wrapping_mul(POW3[j / 4])
            };
            let d = (((q as u16) * 3) >> 8) as u8; // 0 -> -1, 1 -> 0, 2 -> +1
            if d == 2 {
                pos_mask |= 1u32 << j;
            } else if d == 0 {
                neg_mask |= 1u32 << j;
            }
        }
        trits4[c] = pos_mask | (neg_mask << 16);
    }

    let mut meta = [0u32; 2];
    for h in 0..2 {
        let gains16 = u16::from_le_bytes([g[h * 2], g[h * 2 + 1]]) as u32;
        let sc = 2.0f32.powf((s[h] as f32 - 128.0) / 24.0) * out_scale;
        let sc_bits = f16::from_f32(sc).to_bits() as u32;
        meta[h] = gains16 | (sc_bits << 16);
    }
    (trits4, meta)
}

/// GGML_ROPE_TYPE_NORM (interleaved: [r0,i0,r1,i1,...]) の行順から
/// NEOX (half-split: [r0,r1,...,i0,i1,...]) の出力行 `dst_row` に対応する GGUF 元行を返す
#[inline]
pub fn rope_norm_to_neox_src_row(dst_row: usize, head_dim: usize) -> usize {
    let half = head_dim / 2;
    let h = dst_row / head_dim;
    let d = dst_row % head_dim;
    if d < half {
        h * head_dim + 2 * d
    } else {
        h * head_dim + 2 * (d - half) + 1
    }
}

impl PackedTq1GWeight {
    pub fn from_gguf_tq1_g(
        gguf: &GgufFile,
        weight_name: &str,
        out_scale_name: Option<&str>,
    ) -> Result<Self, String> {
        Self::from_gguf_tq1_g_opt(gguf, weight_name, out_scale_name, None)
    }

    pub fn from_gguf_tq1_g_opt(
        gguf: &GgufFile,
        weight_name: &str,
        out_scale_name: Option<&str>,
        unpermute_rope_head_dim: Option<usize>,
    ) -> Result<Self, String> {
        let info = gguf
            .tensors
            .get(weight_name)
            .ok_or_else(|| format!("tensor not found: {}", weight_name))?;
        if info.ttype != GGML_TYPE_TQ1_G {
            return Err(format!(
                "tensor {} is type {}, expected TQ1_G (144)",
                weight_name, info.ttype
            ));
        }
        if info.dims.len() != 2 {
            return Err(format!("tensor {} must be 2D", weight_name));
        }
        let k = info.dims[0] as usize;
        let m = info.dims[1] as usize;
        if k % 256 != 0 {
            return Err(format!("tensor {} k={} not divisible by 256", weight_name, k));
        }
        if let Some(hd) = unpermute_rope_head_dim {
            if hd == 0 || hd % 2 != 0 || m % hd != 0 {
                return Err(format!("invalid rope head_dim {} for m={} ({})", hd, m, weight_name));
            }
        }
        let out_scales: Option<Vec<f32>> = match out_scale_name {
            Some(sname) if gguf.tensors.contains_key(sname) => Some(gguf.read_f32_tensor(sname)?),
            _ => None,
        };
        if let Some(ref os) = out_scales {
            if os.len() != m {
                return Err(format!(
                    "out_scale len {} != m {} for {}",
                    os.len(),
                    m,
                    weight_name
                ));
            }
        }

        let nb_per_row = k / 256;
        let row_bytes = nb_per_row * 58;
        let raw = gguf.tensor_bytes(info, m * row_bytes)?;

        let num_groups = k / 128; // = nb_per_row * 2
        let mut w_lo = vec![0u32; num_groups * m * 4];
        let mut w_hi = vec![0u32; num_groups * m * 4];
        let mut meta = vec![0u32; num_groups * m];

        // 256要素ブロック単位 (2グループ分) で完全並列 Column-Major 生成 (追加メモリ0・転置不要!)
        w_lo.par_chunks_mut(2 * m * 4)
            .zip(w_hi.par_chunks_mut(2 * m * 4))
            .zip(meta.par_chunks_mut(2 * m))
            .enumerate()
            .for_each(|(b_idx, ((lo_2g, hi_2g), meta_2g))| {
                for dst_row in 0..m {
                    let src_row = match unpermute_rope_head_dim {
                        Some(hd) => rope_norm_to_neox_src_row(dst_row, hd),
                        None => dst_row,
                    };
                    let off = src_row * row_bytes + b_idx * 58;
                    let blk: &[u8; 58] = raw[off..off + 58].try_into().unwrap();
                    let os = out_scales.as_ref().map_or(1.0f32, |v| v[src_row]);
                    let (t16, m2) = repack_tq1_g_block(blk, os);

                    // Group 0 (要素 0..127)
                    let o0 = dst_row * 4;
                    lo_2g[o0..o0 + 4].copy_from_slice(&t16[0..4]);
                    hi_2g[o0..o0 + 4].copy_from_slice(&t16[4..8]);
                    meta_2g[dst_row] = m2[0];

                    // Group 1 (要素 128..255)
                    let o1 = (m + dst_row) * 4;
                    lo_2g[o1..o1 + 4].copy_from_slice(&t16[8..12]);
                    hi_2g[o1..o1 + 4].copy_from_slice(&t16[12..16]);
                    meta_2g[m + dst_row] = m2[1];
                }
            });

        Ok(Self { m, k, w_lo, w_hi, meta })
    }
}

#[cfg(test)]
mod puli_pack_tests {
    use super::*;

    #[test]
    fn test_repack_tq1_g_block_matches_reference_dequant() {
        let mut trits = [0u8; 256];
        for i in 0..256 {
            trits[i] = ((i * 7 + 3) % 3) as u8;
        }
        let mut blk = [0u8; 58];
        for j in 0..32 {
            let mut v = 0u32;
            for n in 0..5 {
                v = v * 3 + trits[32 * n + j] as u32;
            }
            blk[j] = ((v * 256 + 242) / 243) as u8;
        }
        for j in 0..16 {
            let mut v = 0u32;
            for n in 0..5 {
                v = v * 3 + trits[160 + 16 * n + j] as u32;
            }
            blk[32 + j] = ((v * 256 + 242) / 243) as u8;
        }
        for j in 0..4 {
            let mut v = 0u32;
            for n in 0..4 {
                v = v * 3 + trits[240 + 4 * n + j] as u32;
            }
            blk[48 + j] = ((v * 256 + 80) / 81) as u8;
        }
        blk[52] = 0b11_10_01_00;
        blk[53] = 0b00_01_10_11;
        blk[54] = 0b01_01_10_10;
        blk[55] = 0b11_00_11_00;
        blk[56] = 104; // 0.5
        blk[57] = 152; // 2.0

        let out_scale = 1.25f32;
        let (t16, m2) = repack_tq1_g_block(&blk, out_scale);

        for c in 0..16 {
            let w = t16[c];
            for j in 0..16 {
                let pos = ((w >> j) & 1) as i8;
                let neg = ((w >> (16 + j)) & 1) as i8;
                assert!(!(pos == 1 && neg == 1), "pos and neg both set at c={}, j={}", c, j);
                let got = (pos - neg + 1) as u8;
                let idx = c * 16 + j;
                assert_eq!(got, trits[idx], "trit mismatch at idx={}", idx);
            }
        }
        for c in 0..16 {
            let h = c / 8;
            let expected_g = (blk[52 + c / 4] >> (2 * (c % 4))) & 3;
            let got_g = ((m2[h] >> (2 * (c % 8))) & 3) as u8;
            assert_eq!(got_g, expected_g, "gain mismatch at c={}", c);
        }
        let sc0 = f16::from_bits((m2[0] >> 16) as u16).to_f32();
        let sc1 = f16::from_bits((m2[1] >> 16) as u16).to_f32();
        assert!((sc0 - 0.5 * out_scale).abs() < 1e-3);
        assert!((sc1 - 2.0 * out_scale).abs() < 1e-3);
    }

    #[test]
    fn test_rope_norm_to_neox_src_row() {
        assert_eq!(rope_norm_to_neox_src_row(0, 128), 0);
        assert_eq!(rope_norm_to_neox_src_row(1, 128), 2);
        assert_eq!(rope_norm_to_neox_src_row(63, 128), 126);
        assert_eq!(rope_norm_to_neox_src_row(64, 128), 1);
        assert_eq!(rope_norm_to_neox_src_row(65, 128), 3);
        assert_eq!(rope_norm_to_neox_src_row(127, 128), 127);
        assert_eq!(rope_norm_to_neox_src_row(128, 128), 128);
        assert_eq!(rope_norm_to_neox_src_row(128 + 64, 128), 129);
    }
}
