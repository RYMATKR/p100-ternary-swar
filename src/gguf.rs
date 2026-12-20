use half::f16;
use memmap2::Mmap;
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

pub const GGML_TYPE_F32: u32 = 0;
pub const GGML_TYPE_F16: u32 = 1;
pub const GGML_TYPE_Q2_0: u32 = 42;
pub const GGML_TYPE_PQ2_0: u32 = 142;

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
}
