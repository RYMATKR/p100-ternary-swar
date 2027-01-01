use crate::ffi::*;
use crate::gguf::{
    GgufFile, PackedQ41Group32Weight, PackedQ4Group32Weight, PackedQ8Group32Weight,
    PackedTmacGroup128Weight, PackedTq1GWeight, GGML_TYPE_F16, GGML_TYPE_PQ2_0, GGML_TYPE_Q4_1,
    GGML_TYPE_Q8_0, GGML_TYPE_TQ1_G,
};
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::ptr;
use std::time::Instant;

const MG_CACHE_MAGIC: &[u8; 8] = b"MGPK0001";
const MG_PULI_CACHE_MAGIC: &[u8; 8] = b"MGPL0004";

fn write_u64_le<W: Write>(w: &mut W, v: u64) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| format!("cache write: {}", e))
}

fn read_u64_le<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| format!("cache read: {}", e))?;
    Ok(u64::from_le_bytes(b))
}

fn write_slice_pod<W: Write, T: Copy>(w: &mut W, data: &[T]) -> Result<(), String> {
    write_u64_le(w, data.len() as u64)?;
    let bytes = unsafe {
        std::slice::from_raw_parts(
            data.as_ptr() as *const u8,
            data.len() * std::mem::size_of::<T>(),
        )
    };
    w.write_all(bytes).map_err(|e| format!("cache write slice: {}", e))
}

fn read_vec_pod<R: Read, T: Copy + Default>(r: &mut R) -> Result<Vec<T>, String> {
    let len = read_u64_le(r)? as usize;
    let mut vec = vec![T::default(); len];
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(
            vec.as_mut_ptr() as *mut u8,
            len * std::mem::size_of::<T>(),
        )
    };
    r.read_exact(bytes).map_err(|e| format!("cache read slice: {}", e))?;
    Ok(vec)
}

fn write_dev_buf<W: Write, T: Copy + Default>(w: &mut W, buf: &DeviceBuffer<T>) -> Result<(), String> {
    let mut host = vec![T::default(); buf.len()];
    buf.copy_to_host(&mut host)?;
    write_slice_pod(w, &host)
}

fn read_dev_buf<R: Read, T: Copy + Default>(r: &mut R) -> Result<DeviceBuffer<T>, String> {
    let host: Vec<T> = read_vec_pod(r)?;
    DeviceBuffer::from_slice(&host)
}

enum MgWeightKind {
    Tmac {
        b0_15: DeviceBuffer<u32>,
        b16_23: DeviceBuffer<u32>,
        b24_25_sc: DeviceBuffer<u32>,
    },
    Q4 {
        q_data: DeviceBuffer<u32>,
        scales: DeviceBuffer<u16>,
    },
    Q8 {
        q_data: DeviceBuffer<u32>,
        scales: DeviceBuffer<u16>,
    },
    Tq1G {
        w_lo: DeviceBuffer<u32>,
        w_hi: DeviceBuffer<u32>,
        meta: DeviceBuffer<u32>,
    },
    Q41 {
        q_data: DeviceBuffer<u32>,
        dm: DeviceBuffer<u32>,
    },
}

struct MgLinear {
    m: usize,
    k: usize,
    kind: MgWeightKind,
    hadamard: bool,
    in_scale: Option<DeviceBuffer<f32>>,
}

enum MgEmbedding {
    Q40 {
        q: DeviceBuffer<u32>,
        s: DeviceBuffer<u16>,
    },
    PuliQ41 {
        q: DeviceBuffer<u32>,
        dm: DeviceBuffer<u32>,
        in_scale: DeviceBuffer<f32>,
    },
}

impl MgEmbedding {
    fn lookup_one(
        &self,
        d_token_id: *const i32,
        out: *mut f32,
        n_embd: usize,
        rms_eps: f32,
    ) -> Result<(), String> {
        match self {
            MgEmbedding::Q40 { q, s } => check_cuda(
                unsafe {
                    mg_q4_0_embd_norm_lookup(
                        q.as_ptr(),
                        s.as_ptr(),
                        d_token_id,
                        out,
                        n_embd as i32,
                        rms_eps,
                    )
                },
                "mg_embd_norm",
            ),
            MgEmbedding::PuliQ41 { q, dm, in_scale } => check_cuda(
                unsafe {
                    puli_q4_1_embd_rot_norm_batch(
                        q.as_ptr(),
                        dm.as_ptr(),
                        in_scale.as_ptr(),
                        d_token_id,
                        out,
                        1,
                        n_embd as i32,
                        rms_eps,
                    )
                },
                "puli_embd_norm_1",
            ),
        }
    }

    fn lookup_batch(
        &self,
        d_tokens: *const i32,
        out: *mut f32,
        b: usize,
        n_embd: usize,
        rms_eps: f32,
    ) -> Result<(), String> {
        match self {
            MgEmbedding::Q40 { q, s } => check_cuda(
                unsafe {
                    mg_q4_0_embd_norm_batch(
                        q.as_ptr(),
                        s.as_ptr(),
                        d_tokens,
                        out,
                        b as i32,
                        n_embd as i32,
                        rms_eps,
                    )
                },
                "mg_embd_norm_batch",
            ),
            MgEmbedding::PuliQ41 { q, dm, in_scale } => check_cuda(
                unsafe {
                    puli_q4_1_embd_rot_norm_batch(
                        q.as_ptr(),
                        dm.as_ptr(),
                        in_scale.as_ptr(),
                        d_tokens,
                        out,
                        b as i32,
                        n_embd as i32,
                        rms_eps,
                    )
                },
                "puli_embd_norm_batch",
            ),
        }
    }

    fn save_to_cache<W: Write>(&self, w: &mut W) -> Result<(), String> {
        match self {
            MgEmbedding::Q40 { q, s } => {
                write_u64_le(w, 0)?;
                write_dev_buf(w, q)?;
                write_dev_buf(w, s)?;
            }
            MgEmbedding::PuliQ41 { q, dm, in_scale } => {
                write_u64_le(w, 1)?;
                write_dev_buf(w, q)?;
                write_dev_buf(w, dm)?;
                write_dev_buf(w, in_scale)?;
            }
        }
        Ok(())
    }

    fn load_from_cache<R: Read>(r: &mut R) -> Result<Self, String> {
        match read_u64_le(r)? {
            0 => Ok(MgEmbedding::Q40 {
                q: read_dev_buf(r)?,
                s: read_dev_buf(r)?,
            }),
            1 => Ok(MgEmbedding::PuliQ41 {
                q: read_dev_buf(r)?,
                dm: read_dev_buf(r)?,
                in_scale: read_dev_buf(r)?,
            }),
            other => Err(format!("invalid embd cache tag: {}", other)),
        }
    }
}

struct PuliLayerProjs {
    wq: MgLinear,
    wk: MgLinear,
    wv: MgLinear,
    wgate: MgLinear,
    ffn_gate: MgLinear,
    ffn_up: MgLinear,
}

impl MgLinear {
    fn load_concat(
        gguf: &GgufFile,
        names: &[&str],
        hadamard_set: &HashSet<String>,
        use_q8_for_f16: bool,
    ) -> Result<Self, String> {
        let first_info = gguf
            .tensors
            .get(names[0])
            .ok_or_else(|| format!("tensor not found: {}", names[0]))?;
        match first_info.ttype {
            GGML_TYPE_PQ2_0 => {
                let packed = PackedTmacGroup128Weight::from_gguf_pq2_0_concat(gguf, names)?;
                let b0_15 = DeviceBuffer::from_slice(&packed.b0_15)?;
                let b16_23 = DeviceBuffer::from_slice(&packed.b16_23)?;
                let b24_25_sc_host: Vec<u32> = packed
                    .b24_25
                    .iter()
                    .zip(packed.scales.iter())
                    .map(|(&b, &s)| (b as u32) | ((s as u32) << 16))
                    .collect();
                let b24_25_sc = DeviceBuffer::from_slice(&b24_25_sc_host)?;
                Ok(Self {
                    m: packed.m,
                    k: packed.k,
                    kind: MgWeightKind::Tmac {
                        b0_15,
                        b16_23,
                        b24_25_sc,
                    },
                    hadamard: hadamard_set.contains(names[0]),
                    in_scale: None,
                })
            }
            GGML_TYPE_F16 => {
                if use_q8_for_f16 {
                    let packed = PackedQ8Group32Weight::from_gguf_f16_concat(gguf, names)?;
                    let q_data = DeviceBuffer::from_slice(&packed.q_data)?;
                    let scales = DeviceBuffer::from_slice(&packed.scales)?;
                    Ok(Self {
                        m: packed.m,
                        k: packed.k,
                        kind: MgWeightKind::Q8 { q_data, scales },
                        hadamard: false,
                        in_scale: None,
                    })
                } else {
                    let packed = PackedQ4Group32Weight::from_gguf_f16_concat(gguf, names)?;
                    let q_data = DeviceBuffer::from_slice(&packed.q_data)?;
                    let scales = DeviceBuffer::from_slice(&packed.scales)?;
                    Ok(Self {
                        m: packed.m,
                        k: packed.k,
                        kind: MgWeightKind::Q4 { q_data, scales },
                        hadamard: false,
                        in_scale: None,
                    })
                }
            }
            other => Err(format!(
                "unsupported tensor type {} for {}",
                other, names[0]
            )),
        }
    }

    fn load_puli(
        gguf: &GgufFile,
        weight_name: &str,
        in_scale_name: Option<&str>,
        out_scale_name: Option<&str>,
        unpermute_rope_head_dim: Option<usize>,
    ) -> Result<Self, String> {
        let info = gguf
            .tensors
            .get(weight_name)
            .ok_or_else(|| format!("tensor not found: {}", weight_name))?;
        let in_scale = match in_scale_name {
            Some(sn) if gguf.tensors.contains_key(sn) => {
                Some(DeviceBuffer::from_slice(&gguf.read_f32_tensor(sn)?)?)
            }
            _ => None,
        };
        let hadamard = in_scale.is_some();
        match info.ttype {
            GGML_TYPE_TQ1_G => {
                let packed = PackedTq1GWeight::from_gguf_tq1_g_opt(
                    gguf,
                    weight_name,
                    out_scale_name,
                    unpermute_rope_head_dim,
                )?;
                let w_lo = DeviceBuffer::from_slice(&packed.w_lo)?;
                let w_hi = DeviceBuffer::from_slice(&packed.w_hi)?;
                let meta = DeviceBuffer::from_slice(&packed.meta)?;
                Ok(Self {
                    m: packed.m,
                    k: packed.k,
                    kind: MgWeightKind::Tq1G { w_lo, w_hi, meta },
                    hadamard,
                    in_scale,
                })
            }
            GGML_TYPE_Q4_1 => {
                let packed = PackedQ41Group32Weight::from_gguf_q4_1(gguf, weight_name)?;
                let q_data = DeviceBuffer::from_slice(&packed.q_data)?;
                let dm = DeviceBuffer::from_slice(&packed.dm)?;
                Ok(Self {
                    m: packed.m,
                    k: packed.k,
                    kind: MgWeightKind::Q41 { q_data, dm },
                    hadamard,
                    in_scale,
                })
            }
            GGML_TYPE_Q8_0 => {
                let packed = PackedQ8Group32Weight::from_gguf_q8_0_opt(
                    gguf,
                    weight_name,
                    unpermute_rope_head_dim,
                )?;
                let q_data = DeviceBuffer::from_slice(&packed.q_data)?;
                let scales = DeviceBuffer::from_slice(&packed.scales)?;
                Ok(Self {
                    m: packed.m,
                    k: packed.k,
                    kind: MgWeightKind::Q8 { q_data, scales },
                    hadamard,
                    in_scale,
                })
            }
            other => Err(format!(
                "unsupported Puli tensor type {} for {}",
                other, weight_name
            )),
        }
    }

    fn save_to_cache<W: Write>(&self, w: &mut W) -> Result<(), String> {
        write_u64_le(w, self.m as u64)?;
        write_u64_le(w, self.k as u64)?;
        let flags: u64 = (if self.hadamard { 1 } else { 0 })
            | (if self.in_scale.is_some() { 2 } else { 0 });
        match &self.kind {
            MgWeightKind::Tmac { b0_15, b16_23, b24_25_sc } => {
                write_u64_le(w, 0 | (flags << 8))?;
                write_dev_buf(w, b0_15)?;
                write_dev_buf(w, b16_23)?;
                write_dev_buf(w, b24_25_sc)?;
            }
            MgWeightKind::Q4 { q_data, scales } => {
                write_u64_le(w, 1 | (flags << 8))?;
                write_dev_buf(w, q_data)?;
                write_dev_buf(w, scales)?;
            }
            MgWeightKind::Q8 { q_data, scales } => {
                write_u64_le(w, 2 | (flags << 8))?;
                write_dev_buf(w, q_data)?;
                write_dev_buf(w, scales)?;
            }
            MgWeightKind::Tq1G { w_lo, w_hi, meta } => {
                write_u64_le(w, 3 | (flags << 8))?;
                write_dev_buf(w, w_lo)?;
                write_dev_buf(w, w_hi)?;
                write_dev_buf(w, meta)?;
            }
            MgWeightKind::Q41 { q_data, dm } => {
                write_u64_le(w, 4 | (flags << 8))?;
                write_dev_buf(w, q_data)?;
                write_dev_buf(w, dm)?;
            }
        }
        if let Some(ref sc) = self.in_scale {
            write_dev_buf(w, sc)?;
        }
        Ok(())
    }

    fn load_from_cache<R: Read>(r: &mut R) -> Result<Self, String> {
        let m = read_u64_le(r)? as usize;
        let k = read_u64_le(r)? as usize;
        let tag_flags = read_u64_le(r)?;
        let tag = tag_flags & 0xFF;
        let hadamard = ((tag_flags >> 8) & 1) != 0;
        let has_in_scale = ((tag_flags >> 8) & 2) != 0;
        let kind = match tag {
            0 => MgWeightKind::Tmac {
                b0_15: read_dev_buf(r)?,
                b16_23: read_dev_buf(r)?,
                b24_25_sc: read_dev_buf(r)?,
            },
            1 => MgWeightKind::Q4 {
                q_data: read_dev_buf(r)?,
                scales: read_dev_buf(r)?,
            },
            2 => MgWeightKind::Q8 {
                q_data: read_dev_buf(r)?,
                scales: read_dev_buf(r)?,
            },
            3 => MgWeightKind::Tq1G {
                w_lo: read_dev_buf(r)?,
                w_hi: read_dev_buf(r)?,
                meta: read_dev_buf(r)?,
            },
            4 => MgWeightKind::Q41 {
                q_data: read_dev_buf(r)?,
                dm: read_dev_buf(r)?,
            },
            other => return Err(format!("invalid cache weight tag: {}", other)),
        };
        let in_scale = if has_in_scale {
            Some(read_dev_buf(r)?)
        } else {
            None
        };
        Ok(Self { m, k, kind, hadamard, in_scale })
    }

    fn run(
        &self,
        x_ptr: *const f32,
        y_ptr: *mut f32,
        skip_memset: bool,
    ) -> Result<(), String> {
        match &self.kind {
            MgWeightKind::Tmac {
                b0_15,
                b16_23,
                b24_25_sc,
            } => check_cuda(
                unsafe {
                    tmac_lut_gemv_g128_3ldg_f32(
                        b0_15.as_ptr(),
                        b16_23.as_ptr(),
                        b24_25_sc.as_ptr(),
                        x_ptr,
                        y_ptr,
                        self.m as i32,
                        self.k as i32,
                        0,
                        if skip_memset { 1 } else { 0 },
                    )
                },
                "mg_tmac",
            ),
            MgWeightKind::Q4 { q_data, scales } => check_cuda(
                unsafe {
                    mg_q4_0_gemv_f32(
                        q_data.as_ptr(),
                        scales.as_ptr(),
                        x_ptr,
                        y_ptr,
                        self.m as i32,
                        self.k as i32,
                    )
                },
                "mg_q4_gemv",
            ),
            MgWeightKind::Q8 { q_data, scales } => check_cuda(
                unsafe {
                    mg_q8_0_gemv_f32(
                        q_data.as_ptr(),
                        scales.as_ptr(),
                        x_ptr,
                        y_ptr,
                        self.m as i32,
                        self.k as i32,
                    )
                },
                "mg_q8_gemv",
            ),
            MgWeightKind::Tq1G { w_lo, w_hi, meta } => check_cuda(
                unsafe {
                    puli_tq1g_gemv_f32(
                        w_lo.as_ptr(),
                        w_hi.as_ptr(),
                        meta.as_ptr(),
                        x_ptr,
                        y_ptr,
                        self.m as i32,
                        self.k as i32,
                    )
                },
                "puli_tq1g_gemv",
            ),
            MgWeightKind::Q41 { q_data, dm } => check_cuda(
                unsafe {
                    puli_q4_1_gemv_f32(
                        q_data.as_ptr(),
                        dm.as_ptr(),
                        x_ptr,
                        y_ptr,
                        self.m as i32,
                        self.k as i32,
                    )
                },
                "puli_q4_1_gemv",
            ),
        }
    }

    fn run_batch_gemm(
        &self,
        x_f16_ptr: *const u16,
        y_f32_ptr: *mut f32,
        w_f16_tmp: *mut u16,
        y_f16_tmp: *mut u16,
        b: usize,
        max_tile_m: usize,
        use_fp32_accum: bool,
    ) -> Result<(), String> {
        match &self.kind {
            MgWeightKind::Tmac {
                b0_15,
                b16_23,
                b24_25_sc,
            } => check_cuda(
                unsafe {
                    prefill_tmac_gemm_f32(
                        b0_15.as_ptr(),
                        b16_23.as_ptr(),
                        b24_25_sc.as_ptr(),
                        x_f16_ptr,
                        w_f16_tmp,
                        y_f16_tmp,
                        y_f32_ptr,
                        b as i32,
                        self.m as i32,
                        self.k as i32,
                        max_tile_m as i32,
                    )
                },
                "mg_pf_tmac_gemm",
            ),
            MgWeightKind::Q4 { q_data, scales } => check_cuda(
                unsafe {
                    mg_q4_0_gemm_f32(
                        q_data.as_ptr(),
                        scales.as_ptr(),
                        x_f16_ptr,
                        w_f16_tmp,
                        y_f16_tmp,
                        y_f32_ptr,
                        b as i32,
                        self.m as i32,
                        self.k as i32,
                        max_tile_m as i32,
                        if use_fp32_accum { 1 } else { 0 },
                    )
                },
                "mg_pf_q4_gemm",
            ),
            MgWeightKind::Q8 { q_data, scales } => check_cuda(
                unsafe {
                    mg_q8_0_gemm_f32(
                        q_data.as_ptr(),
                        scales.as_ptr(),
                        x_f16_ptr,
                        w_f16_tmp,
                        y_f16_tmp,
                        y_f32_ptr,
                        b as i32,
                        self.m as i32,
                        self.k as i32,
                        max_tile_m as i32,
                        if use_fp32_accum { 1 } else { 0 },
                    )
                },
                "mg_pf_q8_gemm",
            ),
            MgWeightKind::Tq1G { w_lo, w_hi, meta } => check_cuda(
                unsafe {
                    puli_tq1g_gemm_f32(
                        w_lo.as_ptr(),
                        w_hi.as_ptr(),
                        meta.as_ptr(),
                        x_f16_ptr,
                        w_f16_tmp,
                        y_f16_tmp,
                        y_f32_ptr,
                        b as i32,
                        self.m as i32,
                        self.k as i32,
                        max_tile_m as i32,
                        if use_fp32_accum { 1 } else { 0 },
                    )
                },
                "puli_pf_tq1g_gemm",
            ),
            MgWeightKind::Q41 { q_data, dm } => check_cuda(
                unsafe {
                    puli_q4_1_gemm_f32(
                        q_data.as_ptr(),
                        dm.as_ptr(),
                        x_f16_ptr,
                        w_f16_tmp,
                        y_f16_tmp,
                        y_f32_ptr,
                        b as i32,
                        self.m as i32,
                        self.k as i32,
                        max_tile_m as i32,
                        if use_fp32_accum { 1 } else { 0 },
                    )
                },
                "puli_pf_q4_1_gemm",
            ),
        }
    }

    /// Verify / Draft 用の高速小バッチ (B <= 16) GEMM:
    /// Q4_0 / Q8_0 は Outer-Product FP16x2 (__hfma2 21.2 TFLOPS)、T-MAC は単一ロード Batch-4/8 LUT!
    fn run_verify_batch(
        &self,
        x_f32_ptr: *const f32,
        x_f16_tmp: *mut u16,
        y_f32_ptr: *mut f32,
        b: usize,
    ) -> Result<(), String> {
        if b == 1 {
            return self.run(x_f32_ptr, y_f32_ptr, false);
        }
        match &self.kind {
            MgWeightKind::Tmac {
                b0_15,
                b16_23,
                b24_25_sc,
            } => check_cuda(
                unsafe {
                    mg_tmac_lut_batch_f32(
                        b0_15.as_ptr(),
                        b16_23.as_ptr(),
                        b24_25_sc.as_ptr(),
                        x_f32_ptr,
                        y_f32_ptr,
                        b as i32,
                        self.m as i32,
                        self.k as i32,
                    )
                },
                "mg_v_tmac",
            ),
            MgWeightKind::Q4 { q_data, scales } => {
                check_cuda(
                    unsafe {
                        mg_f32_to_f16_scaled_batch(
                            x_f32_ptr,
                            x_f16_tmp,
                            b as i32,
                            self.k as i32,
                            1.0f32 / 16.0f32,
                        )
                    },
                    "mg_v_q4_x16",
                )?;
                check_cuda(
                    unsafe {
                        mg_q4_0_outer_h2_gemm_f32(
                            q_data.as_ptr(),
                            scales.as_ptr(),
                            x_f16_tmp,
                            y_f32_ptr,
                            b as i32,
                            self.m as i32,
                            self.k as i32,
                        )
                    },
                    "mg_v_q4_outer",
                )
            }
            MgWeightKind::Q8 { q_data, scales } => {
                check_cuda(
                    unsafe {
                        mg_f32_to_f16_scaled_batch(
                            x_f32_ptr,
                            x_f16_tmp,
                            b as i32,
                            self.k as i32,
                            1.0f32 / 256.0f32,
                        )
                    },
                    "mg_v_q8_x16",
                )?;
                check_cuda(
                    unsafe {
                        mg_q8_0_outer_h2_gemm_f32(
                            q_data.as_ptr(),
                            scales.as_ptr(),
                            x_f16_tmp,
                            y_f32_ptr,
                            b as i32,
                            self.m as i32,
                            self.k as i32,
                        )
                    },
                    "mg_v_q8_outer",
                )
            }
            MgWeightKind::Tq1G { w_lo, w_hi, meta } => check_cuda(
                unsafe {
                    puli_tq1g_batch_gemv_f32(
                        w_lo.as_ptr(),
                        w_hi.as_ptr(),
                        meta.as_ptr(),
                        x_f32_ptr,
                        y_f32_ptr,
                        b as i32,
                        self.m as i32,
                        self.k as i32,
                    )
                },
                "puli_v_tq1g",
            ),
            MgWeightKind::Q41 { q_data, dm } => check_cuda(
                unsafe {
                    puli_q4_1_batch_gemv_f32(
                        q_data.as_ptr(),
                        dm.as_ptr(),
                        x_f32_ptr,
                        y_f32_ptr,
                        b as i32,
                        self.m as i32,
                        self.k as i32,
                    )
                },
                "puli_v_q4_1",
            ),
        }
    }

    fn run_puli_1(&self, x_ptr: *const f32, x_rot: *mut f32, y_ptr: *mut f32) -> Result<(), String> {
        let inp = if let Some(ref sc) = self.in_scale {
            check_cuda(
                unsafe { puli_scale_fwht512_batch_f32(x_ptr, sc.as_ptr(), x_rot, 1, self.k as i32) },
                "puli_scale_fwht_1",
            )?;
            x_rot as *const f32
        } else {
            x_ptr
        };
        self.run(inp, y_ptr, false)
    }

    fn run_puli_verify(
        &self,
        x_ptr: *const f32,
        x_rot: *mut f32,
        x_f16_tmp: *mut u16,
        y_ptr: *mut f32,
        b: usize,
    ) -> Result<(), String> {
        let inp = if let Some(ref sc) = self.in_scale {
            check_cuda(
                unsafe { puli_scale_fwht512_batch_f32(x_ptr, sc.as_ptr(), x_rot, b as i32, self.k as i32) },
                "puli_scale_fwht_v",
            )?;
            x_rot as *const f32
        } else {
            x_ptr
        };
        self.run_verify_batch(inp, x_f16_tmp, y_ptr, b)
    }

    fn run_puli_prefill(
        &self,
        x_ptr: *const f32,
        x_f16_tmp: *mut u16,
        w_f16_tmp: *mut u16,
        y_f16_tmp: *mut u16,
        y_f32_ptr: *mut f32,
        b: usize,
        max_tile_m: usize,
        use_fp32_accum: bool,
    ) -> Result<(), String> {
        if let Some(ref sc) = self.in_scale {
            check_cuda(
                unsafe {
                    puli_scale_fwht512_to_f16_batch(
                        x_ptr,
                        sc.as_ptr(),
                        x_f16_tmp,
                        b as i32,
                        self.k as i32,
                    )
                },
                "puli_scale_fwht_pf",
            )?;
        } else {
            check_cuda(
                unsafe { prefill_f32_to_f16_batch(x_ptr, x_f16_tmp, b as i32, self.k as i32) },
                "puli_f16_pf",
            )?;
        }
        self.run_batch_gemm(
            x_f16_tmp,
            y_f32_ptr,
            w_f16_tmp,
            y_f16_tmp,
            b,
            max_tile_m,
            use_fp32_accum,
        )
    }

    fn run_q4_pre_scaled(
        &self,
        x_f16_scaled_ptr: *const u16,
        y_f32_ptr: *mut f32,
        b: usize,
    ) -> Result<(), String> {
        match &self.kind {
            MgWeightKind::Q4 { q_data, scales } => check_cuda(
                unsafe {
                    mg_q4_0_outer_h2_gemm_f32(
                        q_data.as_ptr(),
                        scales.as_ptr(),
                        x_f16_scaled_ptr,
                        y_f32_ptr,
                        b as i32,
                        self.m as i32,
                        self.k as i32,
                    )
                },
                "mg_v_q4_prescaled",
            ),
            _ => Err("run_q4_pre_scaled requires Q4 weight".to_string()),
        }
    }

    /// Q4_0 行スライス (row_start..row_start+m_slice) をゼロ重複で Outer-Product H2 実行 (DFlash-2 Context KV 用)
    fn run_q4_row_slice_outer_h2(
        &self,
        row_start: usize,
        m_slice: usize,
        x_f16_scaled_ptr: *const u16,
        y_f32_ptr: *mut f32,
        b: usize,
    ) -> Result<(), String> {
        match &self.kind {
            MgWeightKind::Q4 { q_data, scales } => {
                let wpr = self.k / 8;
                let gpr = self.k / 32;
                let q_ptr = unsafe { q_data.as_ptr().add(row_start * wpr) };
                let s_ptr = unsafe { scales.as_ptr().add(row_start * gpr) };
                check_cuda(
                    unsafe {
                        mg_q4_0_outer_h2_gemm_f32(
                            q_ptr,
                            s_ptr,
                            x_f16_scaled_ptr,
                            y_f32_ptr,
                            b as i32,
                            m_slice as i32,
                            self.k as i32,
                        )
                    },
                    "df2_ctx_kv_outer",
                )
            }
            _ => Err("run_q4_row_slice_outer_h2 requires Q4 weight".to_string()),
        }
    }

    /// Q4_0 行スライスを Prefill HGEMM で実行 (長文プロンプトの Context KV 一括計算用)
    fn run_q4_row_slice_gemm(
        &self,
        row_start: usize,
        m_slice: usize,
        x_f16_unscaled: *const u16,
        y_f32_ptr: *mut f32,
        w_f16_tmp: *mut u16,
        y_f16_tmp: *mut u16,
        b: usize,
        max_tile_m: usize,
    ) -> Result<(), String> {
        match &self.kind {
            MgWeightKind::Q4 { q_data, scales } => {
                let wpr = self.k / 8;
                let gpr = self.k / 32;
                let q_ptr = unsafe { q_data.as_ptr().add(row_start * wpr) };
                let s_ptr = unsafe { scales.as_ptr().add(row_start * gpr) };
                check_cuda(
                    unsafe {
                        mg_q4_0_gemm_f32(
                            q_ptr,
                            s_ptr,
                            x_f16_unscaled,
                            w_f16_tmp,
                            y_f16_tmp,
                            y_f32_ptr,
                            b as i32,
                            m_slice as i32,
                            self.k as i32,
                            max_tile_m as i32,
                            0,
                        )
                    },
                    "df2_ctx_kv_gemm",
                )
            }
            _ => Err("run_q4_row_slice_gemm requires Q4 weight".to_string()),
        }
    }
}

struct MgPrefillWorkspace {
    b_max: usize,
    max_tile_m: usize,
    d_tokens: DeviceBuffer<i32>,     // [b_max]
    x: DeviceBuffer<f32>,            // [b_max * n_embd]
    x_norm: DeviceBuffer<f32>,       // [b_max * n_embd]
    x_f16: DeviceBuffer<u16>,        // [b_max * max(n_embd, n_ff)]
    w_f16_tmp: DeviceBuffer<u16>,    // [max_tile_m * max(n_embd, n_ff)]
    y_f16_tmp: DeviceBuffer<u16>,    // [b_max * (2 * n_ff)]
    qkvg: DeviceBuffer<f32>,         // [b_max * (2*q_dim + 2*kv_dim)]
    q_cur: DeviceBuffer<f32>,        // [b_max * q_dim]
    attn_out: DeviceBuffer<f32>,     // [b_max * q_dim]
    proj_out: DeviceBuffer<f32>,     // [b_max * n_embd]
    ffn_gate_up: DeviceBuffer<f32>,  // [b_max * (2 * n_ff)]
    aux_f16: Option<DeviceBuffer<u16>>, // [b_max * 5 * n_embd] (DFlash-2 有効時のみ)
}

impl MgPrefillWorkspace {
    fn alloc(
        b_max: usize,
        max_tile_m: usize,
        n_embd: usize,
        n_ff: usize,
        q_dim: usize,
        kv_dim: usize,
        num_aux_taps: usize,
    ) -> Result<Self, String> {
        let max_k = n_embd.max(n_ff);
        let qkvg_dim = q_dim * 2 + kv_dim * 2;
        let aux_f16 = if num_aux_taps > 0 {
            Some(DeviceBuffer::alloc(b_max * num_aux_taps * n_embd)?)
        } else {
            None
        };
        Ok(Self {
            b_max,
            max_tile_m,
            d_tokens: DeviceBuffer::alloc(b_max)?,
            x: DeviceBuffer::alloc(b_max * n_embd)?,
            x_norm: DeviceBuffer::alloc(b_max * n_embd)?,
            x_f16: DeviceBuffer::alloc(b_max * max_k)?,
            w_f16_tmp: DeviceBuffer::alloc(max_tile_m * max_k)?,
            y_f16_tmp: DeviceBuffer::alloc(b_max * (n_ff * 2).max(qkvg_dim))?,
            qkvg: DeviceBuffer::alloc(b_max * qkvg_dim)?,
            q_cur: DeviceBuffer::alloc(b_max * q_dim)?,
            attn_out: DeviceBuffer::alloc(b_max * q_dim)?,
            proj_out: DeviceBuffer::alloc(b_max * n_embd)?,
            ffn_gate_up: DeviceBuffer::alloc(b_max * n_ff * 2)?,
            aux_f16,
        })
    }
}

const DF2_B_MAX: usize = 16;

struct DFlash2Layer {
    input_norm: DeviceBuffer<f32>,
    post_attn_norm: DeviceBuffer<f32>,
    q_norm: DeviceBuffer<f32>,
    k_norm: DeviceBuffer<f32>,
    attn_conv_base: DeviceBuffer<f32>,
    attn_conv_proj: MgLinear,
    mlp_conv_base: DeviceBuffer<f32>,
    mlp_conv_proj: MgLinear,
    wqkv: MgLinear, // [q_dim + 2*kv_dim, n_embd] (Q4_0)
    wo: MgLinear,
    ffn_gate_up: MgLinear,
    ffn_down: MgLinear,
    k_cache: DeviceBuffer<u16>, // [n_head_kv, sliding_window, head_dim]
    v_cache: DeviceBuffer<u16>, // [n_head_kv, sliding_window, head_dim]
}

struct DFlash2Drafter {
    n_layer: usize,
    n_embd: usize,
    n_ff: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    sliding_window: usize,
    rms_eps: f32,
    rope_theta: f32,
    n_vocab: usize,
    block_size: usize,
    mask_token_id: u32,
    target_layer_ids: Vec<usize>, // 1-indexed e.g. [1, 13, 25, 37, 49]
    conv_taps: usize,
    conv_group_size: usize,
    selector_rank: usize,
    selector_top_k: usize,

    hadamard_signs: HashMap<usize, DeviceBuffer<f32>>,
    fc: MgLinear,
    hidden_norm: DeviceBuffer<f32>,
    layers: Vec<DFlash2Layer>,
    final_norm: DeviceBuffer<f32>,
    hidden_proj: MgLinear,
    pred_cb_q: DeviceBuffer<u32>,
    pred_cb_s: DeviceBuffer<u16>,
    succ_cb_q: DeviceBuffer<u32>,
    succ_cb_s: DeviceBuffer<u16>,

    // Shared Verify + Draft small-batch workspace (B <= 16, ~24 MiB total)
    d_tokens: DeviceBuffer<i32>,
    aux_f16: DeviceBuffer<u16>,     // [DF2_B_MAX * num_taps * n_embd]
    ctx_h: DeviceBuffer<f32>,       // [128 * n_embd]
    ctx_kv: DeviceBuffer<f32>,      // [128 * 2 * kv_dim]
    h: DeviceBuffer<f32>,           // [DF2_B_MAX * n_embd]
    h_norm: DeviceBuffer<f32>,      // [DF2_B_MAX * n_embd]
    h_conv: DeviceBuffer<f32>,      // [DF2_B_MAX * n_embd]
    conv_delta: DeviceBuffer<f32>,  // [DF2_B_MAX * 2 * conv_taps * num_groups]
    x_f16: DeviceBuffer<u16>,       // [DF2_B_MAX * max(n_embd, n_ff)]
    x_rot: DeviceBuffer<f32>,       // [DF2_B_MAX * max(n_embd, n_ff)]
    qkv: DeviceBuffer<f32>,         // [DF2_B_MAX * (2*q_dim + 2*max_kv_dim)] (兼用 Target Verify qkvg!)
    q_cur: DeviceBuffer<f32>,       // [DF2_B_MAX * q_dim]
    k_q_f16: DeviceBuffer<u16>,     // [n_head_kv * DF2_B_MAX * head_dim]
    v_q_f16: DeviceBuffer<u16>,     // [n_head_kv * DF2_B_MAX * head_dim]
    attn_out: DeviceBuffer<f32>,    // [DF2_B_MAX * q_dim]
    proj_out: DeviceBuffer<f32>,    // [DF2_B_MAX * n_embd]
    ffn_gate_up: DeviceBuffer<f32>, // [DF2_B_MAX * 2 * n_ff]
    attn_part_m: DeviceBuffer<f32>, // [DF2_B_MAX * n_head * 4]
    attn_part_l: DeviceBuffer<f32>, // [DF2_B_MAX * n_head * 4]
    attn_part_o: DeviceBuffer<f32>, // [DF2_B_MAX * n_head * 4 * head_dim]
    logits: DeviceBuffer<f32>,      // [DF2_B_MAX * n_vocab]
    topk_tmp_v: DeviceBuffer<f32>,  // [DF2_B_MAX * 128 * selector_top_k]
    topk_tmp_i: DeviceBuffer<i32>,  // [DF2_B_MAX * 128 * selector_top_k]
    cand_vals: DeviceBuffer<f32>,   // [DF2_B_MAX * selector_top_k]
    cand_ids: DeviceBuffer<i32>,    // [DF2_B_MAX * selector_top_k]
    h_proj: DeviceBuffer<f32>,      // [DF2_B_MAX * selector_rank]
    out_tokens: DeviceBuffer<i32>,  // [DF2_B_MAX]
    d_pos_scalar: DeviceBuffer<i32>,    // [1] CUDA Graph 互換の start_pos / ctx_len
    d_anchor_scalar: DeviceBuffer<i32>, // [1] CUDA Graph 互換の anchor_tok
    draft_graphs: HashMap<(usize, usize), *mut c_void>,
    verify_graphs: HashMap<usize, *mut c_void>,
}

impl Drop for DFlash2Drafter {
    fn drop(&mut self) {
        for &g in self.draft_graphs.values() {
            if !g.is_null() {
                unsafe { let _ = swar_graph_destroy(g); }
            }
        }
        for &g in self.verify_graphs.values() {
            if !g.is_null() {
                unsafe { let _ = swar_graph_destroy(g); }
            }
        }
    }
}

impl DFlash2Drafter {
    fn load(gguf_path: &str, target_q_dim: usize, target_kv_dim: usize) -> Result<Self, String> {
        let t0 = Instant::now();
        let gguf = GgufFile::open(gguf_path)?;
        let n_layer = gguf.get_u32("dflash2.block_count").unwrap_or(5) as usize;
        let n_embd = gguf.get_u32("dflash2.embedding_length").unwrap_or(6656) as usize;
        let n_ff = gguf.get_u32("dflash2.feed_forward_length").unwrap_or(19968) as usize;
        let n_head = gguf.get_u32("dflash2.attention.head_count").unwrap_or(32) as usize;
        let n_head_kv = gguf.get_u32("dflash2.attention.head_count_kv").unwrap_or(8) as usize;
        let head_dim = gguf.get_u32("dflash2.attention.key_length").unwrap_or(128) as usize;
        let sliding_window = gguf.get_u32("dflash2.attention.sliding_window").unwrap_or(2048) as usize;
        let rms_eps = gguf.get_f32("dflash2.attention.layer_norm_rms_epsilon").unwrap_or(1e-5);
        let rope_theta = gguf.get_f32("dflash2.rope.freq_base").unwrap_or(500_000.0);
        let n_vocab = gguf.get_u32("dflash2.vocab_size").unwrap_or(202048) as usize;
        let block_size = gguf.get_u32("dflash2.block_size").unwrap_or(16) as usize;
        let mask_token_id = gguf.get_u32("dflash2.mask_token_id").unwrap_or(201818);
        let target_layer_ids: Vec<usize> = gguf
            .get_i32_array("dflash2.target_layer_ids")
            .map(|arr| arr.iter().map(|&v| v as usize).collect())
            .unwrap_or_else(|| vec![1, 13, 25, 37, 49]);
        let conv_taps = gguf.get_u32("dflash2.conv_kernel_size").unwrap_or(2) as usize;
        let conv_group_size = gguf.get_u32("dflash2.conv_group_size").unwrap_or(16) as usize;
        let selector_rank = gguf.get_u32("dflash2.selector_rank").unwrap_or(256) as usize;
        let selector_top_k = gguf.get_u32("dflash2.selector_top_k").unwrap_or(16) as usize;

        let mut hadamard_set = HashSet::new();
        if let Some(names) = gguf.get_str_array("prism.hadamard.weight_names") {
            for n in names {
                hadamard_set.insert(n.clone());
            }
        }
        let mut hadamard_signs = HashMap::new();
        if let (Some(widths), Some(values)) = (
            gguf.get_i32_array("prism.hadamard.sign_widths"),
            gguf.get_i32_array("prism.hadamard.sign_values"),
        ) {
            let mut off = 0usize;
            for &w in widths {
                let w_usize = w as usize;
                let signs_f32: Vec<f32> = values[off..off + w_usize]
                    .iter()
                    .map(|&v| v as f32)
                    .collect();
                hadamard_signs.insert(w_usize, DeviceBuffer::from_slice(&signs_f32)?);
                off += w_usize;
            }
        }

        eprintln!(
            "Loading DFlash-2 Drafter ({} layers, {}Q/{}KV, swa={}, block={}, taps={:?}) to P100 VRAM (0 RAM offload)...",
            n_layer, n_head, n_head_kv, sliding_window, block_size, target_layer_ids
        );

        let fc = MgLinear::load_concat(&gguf, &["fc.weight"], &hadamard_set, false)?;
        let hidden_norm = DeviceBuffer::from_slice(&gguf.read_f32_tensor("hidden_norm.weight")?)?;

        let mut layers = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            let pfx = format!("layers.{}", il);
            let input_norm = DeviceBuffer::from_slice(&gguf.read_f32_tensor(&format!("{}.input_layernorm.weight", pfx))?)?;
            let post_attn_norm = DeviceBuffer::from_slice(&gguf.read_f32_tensor(&format!("{}.post_attention_layernorm.weight", pfx))?)?;
            let q_norm = DeviceBuffer::from_slice(&gguf.read_f32_tensor(&format!("{}.self_attn.q_norm.weight", pfx))?)?;
            let k_norm = DeviceBuffer::from_slice(&gguf.read_f32_tensor(&format!("{}.self_attn.k_norm.weight", pfx))?)?;
            let attn_conv_base = DeviceBuffer::from_slice(&gguf.read_f32_tensor(&format!("{}.attention_conv.base_kernel", pfx))?)?;
            let mlp_conv_base = DeviceBuffer::from_slice(&gguf.read_f32_tensor(&format!("{}.mlp_conv.base_kernel", pfx))?)?;

            let ac_name = format!("{}.attention_conv.kernel_projection.weight", pfx);
            let mc_name = format!("{}.mlp_conv.kernel_projection.weight", pfx);
            let attn_conv_proj = MgLinear::load_concat(&gguf, &[&ac_name], &hadamard_set, false)?;
            let mlp_conv_proj = MgLinear::load_concat(&gguf, &[&mc_name], &hadamard_set, false)?;

            let q_name = format!("{}.self_attn.q_proj.weight", pfx);
            let k_name = format!("{}.self_attn.k_proj.weight", pfx);
            let v_name = format!("{}.self_attn.v_proj.weight", pfx);
            let o_name = format!("{}.self_attn.o_proj.weight", pfx);
            let wqkv = MgLinear::load_concat(&gguf, &[&q_name, &k_name, &v_name], &hadamard_set, false)?;
            let wo = MgLinear::load_concat(&gguf, &[&o_name], &hadamard_set, false)?;

            let mg_name = format!("{}.mlp.gate_proj.weight", pfx);
            let mu_name = format!("{}.mlp.up_proj.weight", pfx);
            let md_name = format!("{}.mlp.down_proj.weight", pfx);
            let ffn_gate_up = MgLinear::load_concat(&gguf, &[&mg_name, &mu_name], &hadamard_set, false)?;
            let ffn_down = MgLinear::load_concat(&gguf, &[&md_name], &hadamard_set, false)?;

            let kv_elems = n_head_kv * sliding_window * head_dim;
            let k_cache = DeviceBuffer::<u16>::alloc_zeroed(kv_elems)?;
            let v_cache = DeviceBuffer::<u16>::alloc_zeroed(kv_elems)?;

            layers.push(DFlash2Layer {
                input_norm,
                post_attn_norm,
                q_norm,
                k_norm,
                attn_conv_base,
                attn_conv_proj,
                mlp_conv_base,
                mlp_conv_proj,
                wqkv,
                wo,
                ffn_gate_up,
                ffn_down,
                k_cache,
                v_cache,
            });
        }

        let final_norm = DeviceBuffer::from_slice(&gguf.read_f32_tensor("norm.weight")?)?;
        let hidden_proj = MgLinear::load_concat(&gguf, &["candidate_selector.hidden_projection.weight"], &hadamard_set, true)?;
        let pred_packed = PackedQ8Group32Weight::from_gguf_f16_concat(&gguf, &["candidate_selector.predecessor_codebook"])?;
        let succ_packed = PackedQ8Group32Weight::from_gguf_f16_concat(&gguf, &["candidate_selector.successor_codebook"])?;
        let pred_cb_q = DeviceBuffer::from_slice(&pred_packed.q_data)?;
        let pred_cb_s = DeviceBuffer::from_slice(&pred_packed.scales)?;
        let succ_cb_q = DeviceBuffer::from_slice(&succ_packed.q_data)?;
        let succ_cb_s = DeviceBuffer::from_slice(&succ_packed.scales)?;

        let q_dim = (n_head * head_dim).max(target_q_dim);
        let kv_dim = n_head_kv * head_dim;
        let qkv_stride = (q_dim + 2 * kv_dim).max(2 * target_q_dim + 2 * target_kv_dim);
        let max_k = n_embd.max(n_ff);
        let num_groups = n_embd / conv_group_size;
        let num_taps = target_layer_ids.len();

        eprintln!("DFlash-2 Drafter ready in {:.2}s!", t0.elapsed().as_secs_f64());

        Ok(Self {
            n_layer,
            n_embd,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            sliding_window,
            rms_eps,
            rope_theta,
            n_vocab,
            block_size,
            mask_token_id,
            target_layer_ids,
            conv_taps,
            conv_group_size,
            selector_rank,
            selector_top_k,
            hadamard_signs,
            fc,
            hidden_norm,
            layers,
            final_norm,
            hidden_proj,
            pred_cb_q,
            pred_cb_s,
            succ_cb_q,
            succ_cb_s,
            d_tokens: DeviceBuffer::alloc(DF2_B_MAX)?,
            aux_f16: DeviceBuffer::alloc(DF2_B_MAX * num_taps * n_embd)?,
            ctx_h: DeviceBuffer::alloc(128 * n_embd)?,
            ctx_kv: DeviceBuffer::alloc(128 * 2 * kv_dim)?,
            h: DeviceBuffer::alloc(DF2_B_MAX * n_embd)?,
            h_norm: DeviceBuffer::alloc(DF2_B_MAX * n_embd)?,
            h_conv: DeviceBuffer::alloc(DF2_B_MAX * n_embd)?,
            conv_delta: DeviceBuffer::alloc(DF2_B_MAX * 2 * conv_taps * num_groups)?,
            x_f16: DeviceBuffer::alloc(DF2_B_MAX * max_k)?,
            x_rot: DeviceBuffer::alloc(DF2_B_MAX * max_k)?,
            qkv: DeviceBuffer::alloc(DF2_B_MAX * qkv_stride)?,
            q_cur: DeviceBuffer::alloc(DF2_B_MAX * q_dim)?,
            k_q_f16: DeviceBuffer::alloc(n_head_kv * DF2_B_MAX * head_dim)?,
            v_q_f16: DeviceBuffer::alloc(n_head_kv * DF2_B_MAX * head_dim)?,
            attn_out: DeviceBuffer::alloc(DF2_B_MAX * q_dim)?,
            proj_out: DeviceBuffer::alloc(DF2_B_MAX * n_embd)?,
            ffn_gate_up: DeviceBuffer::alloc(DF2_B_MAX * 2 * n_ff)?,
            attn_part_m: DeviceBuffer::alloc(DF2_B_MAX * n_head * 4)?,
            attn_part_l: DeviceBuffer::alloc(DF2_B_MAX * n_head * 4)?,
            attn_part_o: DeviceBuffer::alloc(DF2_B_MAX * n_head * 4 * head_dim)?,
            logits: DeviceBuffer::alloc(DF2_B_MAX * n_vocab)?,
            topk_tmp_v: DeviceBuffer::alloc(DF2_B_MAX * 128 * selector_top_k)?,
            topk_tmp_i: DeviceBuffer::alloc(DF2_B_MAX * 128 * selector_top_k)?,
            cand_vals: DeviceBuffer::alloc(DF2_B_MAX * selector_top_k)?,
            cand_ids: DeviceBuffer::alloc(DF2_B_MAX * selector_top_k)?,
            h_proj: DeviceBuffer::alloc(DF2_B_MAX * selector_rank)?,
            out_tokens: DeviceBuffer::alloc(DF2_B_MAX)?,
            d_pos_scalar: DeviceBuffer::alloc(1)?,
            d_anchor_scalar: DeviceBuffer::alloc(1)?,
            draft_graphs: HashMap::new(),
            verify_graphs: HashMap::new(),
        })
    }

    /// 小バッチ (Verify 直後の n_accept <= 16) の Context KV 増分更新 (Outer-Product H2, ~0.7ms)
    fn ingest_context_small(&mut self, n_accept: usize, start_pos: usize) -> Result<(), String> {
        if n_accept == 0 {
            return Ok(());
        }
        // aux_f16 は既に 1/16.0 スケール済み -> fc (Q4_0) -> hidden_norm
        self.fc.run_q4_pre_scaled(self.aux_f16.as_ptr(), self.ctx_h.as_mut_ptr(), n_accept)?;
        check_cuda(
            unsafe {
                df2_rms_norm_batch(
                    self.ctx_h.as_ptr(),
                    self.hidden_norm.as_ptr(),
                    self.h_norm.as_mut_ptr(),
                    n_accept as i32,
                    self.n_embd as i32,
                    self.rms_eps,
                )
            },
            "df2_ctx_norm_small",
        )?;
        // 1/16.0 スケールして 5 層すべての Context K/V へ一括投影 (wqkv の行スライス再利用)
        check_cuda(
            unsafe {
                mg_f32_to_f16_scaled_batch(
                    self.h_norm.as_ptr(),
                    self.x_f16.as_mut_ptr(),
                    n_accept as i32,
                    self.n_embd as i32,
                    1.0f32 / 16.0f32,
                )
            },
            "df2_ctx_x16_small",
        )?;
        let q_dim = self.n_head * self.head_dim;
        let kv_dim = self.n_head_kv * self.head_dim;
        for layer in &mut self.layers {
            layer.wqkv.run_q4_row_slice_outer_h2(
                q_dim,
                2 * kv_dim,
                self.x_f16.as_ptr(),
                self.ctx_kv.as_mut_ptr(),
                n_accept,
            )?;
            check_cuda(
                unsafe {
                    df2_ctx_k_norm_rope_kv_write(
                        self.ctx_kv.as_ptr(),
                        layer.k_norm.as_ptr(),
                        layer.k_cache.as_mut_ptr(),
                        layer.v_cache.as_mut_ptr(),
                        n_accept as i32,
                        self.n_head_kv as i32,
                        self.head_dim as i32,
                        self.sliding_window as i32,
                        start_pos as i32,
                        self.rope_theta,
                        self.rms_eps,
                    )
                },
                "df2_ctx_kv_write_small",
            )?;
        }
        Ok(())
    }

    /// Prefill チャンク (num_ctx <= 128) の Context KV 一括更新 (HGEMM)
    fn ingest_context_prefill(
        &mut self,
        aux_f16_unscaled: *const u16,
        x_f16_buf: *mut u16,
        w_f16_tmp: *mut u16,
        y_f16_tmp: *mut u16,
        max_tile_m: usize,
        num_ctx: usize,
        start_pos: usize,
    ) -> Result<(), String> {
        if num_ctx == 0 {
            return Ok(());
        }
        // fc: [6656, 33280] -> 33280 は w_f16_tmp (max_tile_m * 19968) より K が大きいので tile_m を安全に縮小!
        let max_w_elems = max_tile_m * self.n_embd.max(self.n_ff);
        let fc_tile_m = (max_w_elems / self.fc.k).max(64).min(max_tile_m);
        self.fc.run_batch_gemm(
            aux_f16_unscaled,
            self.ctx_h.as_mut_ptr(),
            w_f16_tmp,
            y_f16_tmp,
            num_ctx,
            fc_tile_m,
            false,
        )?;
        // hidden_norm (in-place 安全ではないので ctx_h -> h_tmp 代わりに ctx_h 出力をそのまま別バッファへ)
        // ctx_h [128, 6656] を in-place でなく x_f16_buf へ変換する前に一時 F32 が必要だが、
        // df2_rms_norm_batch は x を 2回読むので in-place 不可 -> 16 トークンずつ or ctx_kv は小さいので
        // 呼び出し元の pf.proj_out [128, 6656] を再利用するより安全に 16 トークンずつ処理しても 128 tok で <0.1ms!
        // → ここでは呼び出し元 pf.x_norm と同じサイズの空きバッファとして w_f16_tmp を一時 F32 ([128, 6656] = 3.4MB << 80MB) として使用!
        let normed_f32 = w_f16_tmp as *mut f32;
        check_cuda(
            unsafe {
                df2_rms_norm_batch(
                    self.ctx_h.as_ptr(),
                    self.hidden_norm.as_ptr(),
                    normed_f32,
                    num_ctx as i32,
                    self.n_embd as i32,
                    self.rms_eps,
                )
            },
            "df2_ctx_norm_pf",
        )?;
        check_cuda(
            unsafe {
                prefill_f32_to_f16_batch(
                    normed_f32,
                    x_f16_buf,
                    num_ctx as i32,
                    self.n_embd as i32,
                )
            },
            "df2_ctx_f16_pf",
        )?;
        let q_dim = self.n_head * self.head_dim;
        let kv_dim = self.n_head_kv * self.head_dim;
        for layer in &mut self.layers {
            layer.wqkv.run_q4_row_slice_gemm(
                q_dim,
                2 * kv_dim,
                x_f16_buf,
                self.ctx_kv.as_mut_ptr(),
                w_f16_tmp,
                y_f16_tmp,
                num_ctx,
                max_tile_m,
            )?;
            check_cuda(
                unsafe {
                    df2_ctx_k_norm_rope_kv_write(
                        self.ctx_kv.as_ptr(),
                        layer.k_norm.as_ptr(),
                        layer.k_cache.as_mut_ptr(),
                        layer.v_cache.as_mut_ptr(),
                        num_ctx as i32,
                        self.n_head_kv as i32,
                        self.head_dim as i32,
                        self.sliding_window as i32,
                        start_pos as i32,
                        self.rope_theta,
                        self.rms_eps,
                    )
                },
                "df2_ctx_kv_write_pf",
            )?;
        }
        Ok(())
    }

    fn enqueue_draft_body(
        &mut self,
        b: usize,
        k_slots: usize,
        embd: &MgEmbedding,
        target_rms_eps: f32,
        target_lm_head: &MgLinear,
    ) -> Result<(), String> {
        let signs512 = self
            .hadamard_signs
            .get(&512)
            .map_or(ptr::null(), |buf| buf.as_ptr());

        // 親モデルの MuseGlimmerTextNormedEmbedding (Q4_0 or Puli Q4_1+FWHT+in_scale) を共有!
        embd.lookup_batch(
            self.d_tokens.as_ptr(),
            self.h.as_mut_ptr(),
            b,
            self.n_embd,
            target_rms_eps,
        )?;

        // Layer 0 input_layernorm
        check_cuda(
            unsafe {
                df2_rms_norm_batch(
                    self.h.as_ptr(),
                    self.layers[0].input_norm.as_ptr(),
                    self.h_norm.as_mut_ptr(),
                    b as i32,
                    self.n_embd as i32,
                    self.rms_eps,
                )
            },
            "df2_norm0",
        )?;

        // 2. 5 DFlash-2 Decoder Layers
        for il in 0..self.n_layer {
            // 2a. attention_conv.prepare
            self.layers[il].attn_conv_proj.run_verify_batch(
                self.h_norm.as_ptr(),
                self.x_f16.as_mut_ptr(),
                self.conv_delta.as_mut_ptr(),
                b,
            )?;
            check_cuda(
                unsafe {
                    df2_grouped_conv_batch(
                        self.h_norm.as_ptr(),
                        self.conv_delta.as_ptr(),
                        self.layers[il].attn_conv_base.as_ptr(),
                        self.h_conv.as_mut_ptr(),
                        b as i32,
                        self.n_embd as i32,
                        self.conv_group_size as i32,
                        self.conv_taps as i32,
                        0,
                    )
                },
                "df2_attn_conv0",
            )?;

            // 2b. QKV projection + Query QK-Norm/RoPE + Non-Causal Sliding Split-KV Attention (CUDA Graph 互換!)
            self.layers[il].wqkv.run_verify_batch(
                self.h_conv.as_ptr(),
                self.x_f16.as_mut_ptr(),
                self.qkv.as_mut_ptr(),
                b,
            )?;
            check_cuda(
                unsafe {
                    df2_query_qk_norm_rope_dpos(
                        self.qkv.as_ptr(),
                        self.layers[il].q_norm.as_ptr(),
                        self.layers[il].k_norm.as_ptr(),
                        self.q_cur.as_mut_ptr(),
                        self.k_q_f16.as_mut_ptr(),
                        self.v_q_f16.as_mut_ptr(),
                        b as i32,
                        self.n_head as i32,
                        self.n_head_kv as i32,
                        self.head_dim as i32,
                        self.d_pos_scalar.as_ptr(),
                        self.rope_theta,
                        self.rms_eps,
                    )
                },
                "df2_qknorm_rope",
            )?;
            check_cuda(
                unsafe {
                    df2_attn_noncausal_splitkv_dctx(
                        self.q_cur.as_ptr(),
                        self.layers[il].k_cache.as_ptr(),
                        self.layers[il].v_cache.as_ptr(),
                        self.k_q_f16.as_ptr(),
                        self.v_q_f16.as_ptr(),
                        self.attn_part_m.as_mut_ptr(),
                        self.attn_part_l.as_mut_ptr(),
                        self.attn_part_o.as_mut_ptr(),
                        self.attn_out.as_mut_ptr(),
                        b as i32,
                        self.n_head as i32,
                        self.n_head_kv as i32,
                        self.sliding_window as i32,
                        self.d_pos_scalar.as_ptr(),
                    )
                },
                "df2_attn_noncausal",
            )?;

            // 2c. o_proj + attention_conv.finish + residual + post_attention_layernorm
            self.layers[il].wo.run_verify_batch(
                self.attn_out.as_ptr(),
                self.x_f16.as_mut_ptr(),
                self.proj_out.as_mut_ptr(),
                b,
            )?;
            check_cuda(
                unsafe {
                    df2_grouped_conv_batch(
                        self.proj_out.as_ptr(),
                        self.conv_delta.as_ptr(),
                        self.layers[il].attn_conv_base.as_ptr(),
                        self.h_conv.as_mut_ptr(),
                        b as i32,
                        self.n_embd as i32,
                        self.conv_group_size as i32,
                        self.conv_taps as i32,
                        1,
                    )
                },
                "df2_attn_conv1",
            )?;
            check_cuda(
                unsafe {
                    df2_add_rms_norm_batch(
                        self.h.as_mut_ptr(),
                        self.h_conv.as_ptr(),
                        self.layers[il].post_attn_norm.as_ptr(),
                        self.h_norm.as_mut_ptr(),
                        b as i32,
                        self.n_embd as i32,
                        self.rms_eps,
                    )
                },
                "df2_post_attn_norm",
            )?;

            // 2d. mlp_conv.prepare
            self.layers[il].mlp_conv_proj.run_verify_batch(
                self.h_norm.as_ptr(),
                self.x_f16.as_mut_ptr(),
                self.conv_delta.as_mut_ptr(),
                b,
            )?;
            check_cuda(
                unsafe {
                    df2_grouped_conv_batch(
                        self.h_norm.as_ptr(),
                        self.conv_delta.as_ptr(),
                        self.layers[il].mlp_conv_base.as_ptr(),
                        self.h_conv.as_mut_ptr(),
                        b as i32,
                        self.n_embd as i32,
                        self.conv_group_size as i32,
                        self.conv_taps as i32,
                        0,
                    )
                },
                "df2_mlp_conv0",
            )?;

            // 2e. MLP gate_up (T-MAC 3値 or Q4_0)
            let mlp_in = if self.layers[il].ffn_gate_up.hadamard {
                check_cuda(
                    unsafe {
                        mg_fwht512_batch_f32(
                            self.h_conv.as_ptr(),
                            signs512,
                            self.x_rot.as_mut_ptr(),
                            b as i32,
                            self.n_embd as i32,
                        )
                    },
                    "df2_mlp_fwht",
                )?;
                self.x_rot.as_ptr()
            } else {
                self.h_conv.as_ptr()
            };
            self.layers[il].ffn_gate_up.run_verify_batch(
                mlp_in,
                self.x_f16.as_mut_ptr(),
                self.ffn_gate_up.as_mut_ptr(),
                b,
            )?;

            // 2f. SwiGLU + MLP down
            if self.layers[il].ffn_down.hadamard {
                check_cuda(
                    unsafe {
                        mg_swiglu_fwht512_batch_f32(
                            self.ffn_gate_up.as_ptr(),
                            signs512,
                            self.x_rot.as_mut_ptr(),
                            b as i32,
                            self.n_ff as i32,
                            1,
                        )
                    },
                    "df2_swiglu_fwht",
                )?;
                self.layers[il].ffn_down.run_verify_batch(
                    self.x_rot.as_ptr(),
                    self.x_f16.as_mut_ptr(),
                    self.proj_out.as_mut_ptr(),
                    b,
                )?;
            } else if matches!(self.layers[il].ffn_down.kind, MgWeightKind::Q4 { .. }) {
                check_cuda(
                    unsafe {
                        mg_swiglu_to_f16_scaled_batch(
                            self.ffn_gate_up.as_ptr(),
                            self.x_f16.as_mut_ptr(),
                            b as i32,
                            self.n_ff as i32,
                            1.0f32 / 16.0f32,
                        )
                    },
                    "df2_swiglu_f16",
                )?;
                self.layers[il].ffn_down.run_q4_pre_scaled(
                    self.x_f16.as_ptr(),
                    self.proj_out.as_mut_ptr(),
                    b,
                )?;
            } else {
                check_cuda(
                    unsafe {
                        mg_swiglu_fwht512_batch_f32(
                            self.ffn_gate_up.as_ptr(),
                            ptr::null(),
                            self.x_rot.as_mut_ptr(),
                            b as i32,
                            self.n_ff as i32,
                            0,
                        )
                    },
                    "df2_swiglu",
                )?;
                self.layers[il].ffn_down.run_verify_batch(
                    self.x_rot.as_ptr(),
                    self.x_f16.as_mut_ptr(),
                    self.proj_out.as_mut_ptr(),
                    b,
                )?;
            }

            // 2g. mlp_conv.finish + residual + next input_norm (or final_norm)
            check_cuda(
                unsafe {
                    df2_grouped_conv_batch(
                        self.proj_out.as_ptr(),
                        self.conv_delta.as_ptr(),
                        self.layers[il].mlp_conv_base.as_ptr(),
                        self.h_conv.as_mut_ptr(),
                        b as i32,
                        self.n_embd as i32,
                        self.conv_group_size as i32,
                        self.conv_taps as i32,
                        1,
                    )
                },
                "df2_mlp_conv1",
            )?;
            let next_norm_w = if il + 1 < self.n_layer {
                self.layers[il + 1].input_norm.as_ptr()
            } else {
                self.final_norm.as_ptr()
            };
            check_cuda(
                unsafe {
                    df2_add_rms_norm_batch(
                        self.h.as_mut_ptr(),
                        self.h_conv.as_ptr(),
                        next_norm_w,
                        self.h_norm.as_mut_ptr(),
                        b as i32,
                        self.n_embd as i32,
                        self.rms_eps,
                    )
                },
                "df2_post_mlp_norm",
            )?;
        }

        // 3. Slots [1..1+k_slots] のみ親 lm_head (Outer-Product H2 or Puli Q4_1) + Top-16 + CandidateSelector Walk!
        let slots_ptr = unsafe { self.h_norm.as_ptr().add(self.n_embd) };
        target_lm_head.run_puli_verify(
            slots_ptr,
            self.x_rot.as_mut_ptr(),
            self.x_f16.as_mut_ptr(),
            self.logits.as_mut_ptr(),
            k_slots,
        )?;
        check_cuda(
            unsafe {
                df2_topk16_batch(
                    self.logits.as_ptr(),
                    self.topk_tmp_v.as_mut_ptr(),
                    self.topk_tmp_i.as_mut_ptr(),
                    self.cand_vals.as_mut_ptr(),
                    self.cand_ids.as_mut_ptr(),
                    k_slots as i32,
                    self.n_vocab as i32,
                    self.selector_top_k as i32,
                )
            },
            "df2_topk16",
        )?;
        self.hidden_proj.run_verify_batch(
            slots_ptr,
            self.x_f16.as_mut_ptr(),
            self.h_proj.as_mut_ptr(),
            k_slots,
        )?;
        check_cuda(
            unsafe {
                df2_candidate_select_walk_danchor(
                    self.pred_cb_q.as_ptr(),
                    self.pred_cb_s.as_ptr(),
                    self.succ_cb_q.as_ptr(),
                    self.succ_cb_s.as_ptr(),
                    self.h_proj.as_ptr(),
                    self.cand_ids.as_ptr(),
                    self.cand_vals.as_ptr(),
                    self.d_anchor_scalar.as_ptr(),
                    k_slots as i32,
                    self.selector_rank as i32,
                    self.selector_top_k as i32,
                    self.n_vocab as i32,
                    self.out_tokens.as_mut_ptr(),
                )
            },
            "df2_select_walk",
        )?;
        Ok(())
    }

    fn draft_tokens(
        &mut self,
        anchor_tok: u32,
        ctx_len: usize,
        draft_block_size: usize,
        num_draft: usize,
        embd: &MgEmbedding,
        target_rms_eps: f32,
        target_lm_head: &MgLinear,
        use_graph: bool,
    ) -> Result<Vec<u32>, String> {
        let b = draft_block_size.clamp(2, DF2_B_MAX);
        let k_slots = num_draft.min(b - 1).max(1);

        // 0-H2D GPU カーネルで [anchor, mask, ...] + ctx_len + anchor_tok を非同期設定!
        check_cuda(
            unsafe {
                df2_set_draft_inputs(
                    self.d_tokens.as_mut_ptr(),
                    self.d_pos_scalar.as_mut_ptr(),
                    self.d_anchor_scalar.as_mut_ptr(),
                    anchor_tok as i32,
                    self.mask_token_id as i32,
                    b as i32,
                    ctx_len as i32,
                )
            },
            "df2_set_draft_inputs",
        )?;

        if use_graph {
            let key = (b, k_slots);
            let exec = if let Some(&g) = self.draft_graphs.get(&key) {
                g
            } else {
                cuda_sync()?;
                check_cuda(unsafe { swar_graph_begin_capture() }, "df2_draft_graph_begin")?;
                self.enqueue_draft_body(b, k_slots, embd, target_rms_eps, target_lm_head)?;
                let mut g: *mut c_void = ptr::null_mut();
                check_cuda(unsafe { swar_graph_end_capture(&mut g) }, "df2_draft_graph_end")?;
                self.draft_graphs.insert(key, g);
                g
            };
            check_cuda(unsafe { swar_graph_launch(exec) }, "df2_draft_graph_launch")?;
        } else {
            self.enqueue_draft_body(b, k_slots, embd, target_rms_eps, target_lm_head)?;
        }

        let mut host_out = [0i32; DF2_B_MAX];
        self.out_tokens.copy_to_host_async(&mut host_out)?;
        cuda_sync()?;
        Ok(host_out[..k_slots].iter().map(|&v| v as u32).collect())
    }
}

enum MgKvCache {
    F16 {
        k: DeviceBuffer<u16>,
        v: DeviceBuffer<u16>,
    },
    /// Full-Attention 13 層向け Group-32 Q4_0 KV キャッシュ (72B/tok/head, FP16 比 3.55x 省メモリ!)
    Q4Full {
        k_q4: DeviceBuffer<u16>,
        k_s: DeviceBuffer<u16>,
        v_q4: DeviceBuffer<u16>,
        v_s: DeviceBuffer<u16>,
    },
}

impl MgKvCache {
    fn alloc(
        is_full: bool,
        use_kv_q4: bool,
        n_head_kv: usize,
        kv_cap: usize,
        head_dim: usize,
    ) -> Result<Self, String> {
        if is_full && use_kv_q4 && head_dim == 128 {
            let q4_elems = n_head_kv * kv_cap * 32;
            let s_elems = n_head_kv * kv_cap * 4;
            Ok(Self::Q4Full {
                k_q4: DeviceBuffer::<u16>::alloc_zeroed(q4_elems)?,
                k_s: DeviceBuffer::<u16>::alloc_zeroed(s_elems)?,
                v_q4: DeviceBuffer::<u16>::alloc_zeroed(q4_elems)?,
                v_s: DeviceBuffer::<u16>::alloc_zeroed(s_elems)?,
            })
        } else {
            let kv_elems = n_head_kv * kv_cap * head_dim;
            Ok(Self::F16 {
                k: DeviceBuffer::<u16>::alloc_zeroed(kv_elems)?,
                v: DeviceBuffer::<u16>::alloc_zeroed(kv_elems)?,
            })
        }
    }
}

struct MgLayer {
    is_full: bool,
    kv_cap: usize,
    input_norm: DeviceBuffer<f32>,
    post_attn_norm: DeviceBuffer<f32>,
    pre_ff_norm: DeviceBuffer<f32>,
    post_ff_norm: DeviceBuffer<f32>,
    // 水平融合 (標準 Muse Glimmer): q (4096) + k (256) + v (256) + gate (4096) = 8704
    wqkv_gate: Option<MgLinear>,
    wo: MgLinear,
    // 水平融合 (標準 Muse Glimmer): mlp.gate (19968) + mlp.up (19968) = 39936
    ffn_gate_up: Option<MgLinear>,
    ffn_down: MgLinear,
    // Loyal Puli 1.5 分離射影 (各射影ごとに in_scale + FWHT-512)
    puli: Option<PuliLayerProjs>,
    // KV キャッシュ (SWA 39層: FP16 無劣化, Full 13層: FP16 または Group-32 Q4_0)
    kv_cache: MgKvCache,
}

struct MgWorkspace {
    d_token_id: DeviceBuffer<i32>,
    d_pos: DeviceBuffer<i32>,
    x: DeviceBuffer<f32>,          // [n_embd]
    x_norm: DeviceBuffer<f32>,     // [n_embd]
    x_rot: DeviceBuffer<f32>,      // [max(n_embd, n_ff)]
    qkvg_buf: DeviceBuffer<f32>,   // [q_dim + 2*kv_dim + q_dim]
    q_cur: DeviceBuffer<f32>,      // [q_dim]
    attn_out: DeviceBuffer<f32>,   // [q_dim]
    attn_part_m: DeviceBuffer<f32>,// [n_head * 4] (Split-KV FlashDecoding)
    attn_part_l: DeviceBuffer<f32>,// [n_head * 4]
    attn_part_o: DeviceBuffer<f32>,// [n_head * 4 * head_dim]
    proj_out: DeviceBuffer<f32>,   // [n_embd]
    ffn_gate_up: DeviceBuffer<f32>,// [2 * n_ff]
    logits: DeviceBuffer<f32>,     // [n_vocab]
    argmax_idx: DeviceBuffer<i32>, // [1]
}

/// SWA 39層 + DFlash-2 5層リングバッファのホスト RAM スナップショット (追加 VRAM 0 MiB!)
/// Full-Attention 13層の線形 KV (0..tokens.len()) が GPU 上に無傷で残っている限り、
/// SWA + DFlash-2 のみ ~10ms で H2D 復元することで任意のチェックポイント位置へ 100% ビット厳密に巻き戻せる。
pub struct MgSwaCheckpoint {
    pub tokens: Vec<u32>,
    swa_k: Vec<Vec<u16>>,
    swa_v: Vec<Vec<u16>>,
    df2_k: Vec<Vec<u16>>,
    df2_v: Vec<Vec<u16>>,
}

/// Meta Muse-Glimmer-1.5-30B 専用 Tesla P100 単機推論エンジン (RAM 退避ゼロ・全重み VRAM 常駐)
pub struct MuseGlimmerEngine {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_vocab: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub post_norm_eps: f32,
    pub qk_scale_factor: f32,
    pub output_multiplier: f32,
    pub final_logit_softcapping: f32,
    pub max_ctx: usize,
    pub is_puli: bool,

    // 全重み VRAM 常駐 (RAM 退避ゼロ)
    embd: MgEmbedding,
    hadamard_signs: HashMap<usize, DeviceBuffer<f32>>,
    layers: Vec<MgLayer>,
    final_norm: DeviceBuffer<f32>,
    lm_head: MgLinear,
    ws: MgWorkspace,
    pf_ws: Option<MgPrefillWorkspace>,
    dflash2: Option<DFlash2Drafter>,
    graph_exec: *mut c_void,
    graph_exec_prefill: *mut c_void,
    use_graph: bool,
}

unsafe impl Send for MuseGlimmerEngine {}

impl Drop for MuseGlimmerEngine {
    fn drop(&mut self) {
        if !self.graph_exec.is_null() {
            unsafe {
                let _ = swar_graph_destroy(self.graph_exec);
            }
            self.graph_exec = ptr::null_mut();
        }
        if !self.graph_exec_prefill.is_null() {
            unsafe {
                let _ = swar_graph_destroy(self.graph_exec_prefill);
            }
            self.graph_exec_prefill = ptr::null_mut();
        }
    }
}

impl MuseGlimmerEngine {
    /// GGUF から全 52 層＋Embedding＋LM Head を 100% P100 VRAM 常駐でロードする。
    /// `attn_q8`: false なら Attention を Q4_0 (~9.2 GiB 合計), true なら Q8_0 (~11.4 GiB 合計)
    pub fn load(gguf: GgufFile, max_ctx: usize, attn_q8: bool) -> Result<Self, String> {
        let t0 = Instant::now();
        check_cuda(unsafe { swar_stream_init() }, "swar_stream_init")?;

        let get_u32_either = |k1: &str, k2: &str| gguf.get_u32(k1).or_else(|| gguf.get_u32(k2));
        let get_f32_either = |k1: &str, k2: &str| gguf.get_f32(k1).or_else(|| gguf.get_f32(k2));

        let is_puli = gguf.tensors.contains_key("blk.0.attn_q.in_scale")
            || gguf.tensors.contains_key("token_embd.in_scale");

        let n_layer = get_u32_either("muse-glimmer.block_count", "muse_glimmer.block_count").unwrap_or(52) as usize;
        let n_embd = get_u32_either("muse-glimmer.embedding_length", "muse_glimmer.embedding_length").unwrap_or(6656) as usize;
        let n_ff = get_u32_either("muse-glimmer.feed_forward_length", "muse_glimmer.feed_forward_length").unwrap_or(19968) as usize;
        let n_head = get_u32_either("muse-glimmer.attention.head_count", "muse_glimmer.attention.head_count").unwrap_or(32) as usize;
        let n_head_kv = get_u32_either("muse-glimmer.attention.head_count_kv", "muse_glimmer.attention.head_count_kv").unwrap_or(2) as usize;
        let head_dim = get_u32_either("muse-glimmer.attention.key_length", "muse_glimmer.attention.key_length").unwrap_or(128) as usize;
        let sliding_window = get_u32_either("muse-glimmer.attention.sliding_window", "muse_glimmer.attention.sliding_window").unwrap_or(2048) as usize;
        let rope_theta = get_f32_either("muse-glimmer.rope.freq_base", "muse_glimmer.rope.freq_base").unwrap_or(500_000.0);
        let rms_eps = get_f32_either(
            "muse-glimmer.attention.layer_norm_rms_epsilon",
            "muse_glimmer.attention.layer_norm_rms_epsilon",
        )
        .unwrap_or(1e-5);
        let post_norm_eps = get_f32_either(
            "muse-glimmer.attention.post_norm_rms_epsilon",
            "muse_glimmer.attention.post_norm_rms_epsilon",
        )
        .unwrap_or(1e-8);
        let qk_scale_factor = if is_puli && gguf.tensors.contains_key("blk.0.attn_q_norm.weight") {
            gguf.read_f32_tensor("blk.0.attn_q_norm.weight")
                .ok()
                .and_then(|v| v.first().copied())
                .unwrap_or(3.87)
        } else {
            get_f32_either("muse-glimmer.attention.qk_scale_factor", "muse_glimmer.attention.qk_scale_factor")
                .unwrap_or(3.87)
        };
        let output_multiplier = get_f32_either("muse-glimmer.logit_scale", "muse_glimmer.output_multiplier")
            .unwrap_or(0.19611613513818404);
        let final_logit_softcapping = get_f32_either(
            "muse-glimmer.final_logit_softcapping",
            "muse_glimmer.final_logit_softcapping",
        )
        .unwrap_or(20.0);
        let n_vocab = get_u32_either("muse-glimmer.vocab_size", "muse_glimmer.vocab_size")
            .map(|v| v as usize)
            .or_else(|| {
                gguf.tensors
                    .get("token_embd.weight")
                    .or_else(|| gguf.tensors.get("model.language_model.embed_tokens.weight"))
                    .and_then(|t| t.dims.get(1).copied())
                    .map(|v| v as usize)
            })
            .unwrap_or(202048);

        let layer_is_full: Vec<bool> =
            if let Some(pat) = gguf
                .get_bool_array("muse-glimmer.attention.sliding_window_pattern")
                .or_else(|| gguf.get_bool_array("muse_glimmer.attention.sliding_window_pattern"))
            {
                if pat.len() >= n_layer {
                    pat[..n_layer].iter().map(|&is_sliding| !is_sliding).collect()
                } else {
                    (0..n_layer).map(|i| (n_layer - 1 - i) % 4 == 0).collect()
                }
            } else if let Some(arr) = gguf.get_i32_array("muse_glimmer.layer_is_full") {
                if arr.len() >= n_layer {
                    arr[..n_layer].iter().map(|&v| v != 0).collect()
                } else {
                    (0..n_layer).map(|i| (n_layer - 1 - i) % 4 == 0).collect()
                }
            } else {
                (0..n_layer).map(|i| (n_layer - 1 - i) % 4 == 0).collect()
            };

        // Hadamard 符号テーブル
        let mut hadamard_set = HashSet::new();
        if let Some(names) = gguf.get_str_array("prism.hadamard.weight_names") {
            for n in names {
                hadamard_set.insert(n.clone());
            }
        }
        let mut hadamard_signs = HashMap::new();
        if let (Some(widths), Some(values)) = (
            gguf.get_i32_array("prism.hadamard.sign_widths"),
            gguf.get_i32_array("prism.hadamard.sign_values"),
        ) {
            let mut off = 0usize;
            for &w in widths {
                let w_usize = w as usize;
                let signs_f32: Vec<f32> = values[off..off + w_usize]
                    .iter()
                    .map(|&v| v as f32)
                    .collect();
                hadamard_signs.insert(w_usize, DeviceBuffer::from_slice(&signs_f32)?);
                off += w_usize;
            }
        }

        let kv_q4_env = std::env::var("MG_KV_Q4")
            .ok()
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let use_kv_q4 = kv_q4_env || (!is_puli && max_ctx > 32768);

        if is_puli {
            eprintln!(
                "Powered by Loyal Puli 1.5 by Loyal (https://loyal.ai)\n\
                 Loading Loyal-Puli-1.5-30B TQ1_G ({} layers, n_embd={}, n_ff={}, {}Q/{}KV, max_ctx={}, full_kv={}) to P100 VRAM (0 RAM offload)...",
                n_layer, n_embd, n_ff, n_head, n_head_kv, max_ctx,
                if use_kv_q4 { "Q4_0" } else { "FP16" }
            );
        } else {
            eprintln!(
                "Loading Muse-Glimmer-1.5-30B ({} layers, n_embd={}, n_ff={}, {}Q/{}KV, max_ctx={}, attn={}, full_kv={}) to P100 VRAM (0 RAM offload)...",
                n_layer,
                n_embd,
                n_ff,
                n_head,
                n_head_kv,
                max_ctx,
                if attn_q8 { "Q8_0" } else { "Q4_0" },
                if use_kv_q4 { "Q4_0" } else { "FP16" }
            );
        }

        let cache_env = std::env::var("MG_PACK_CACHE").ok().filter(|s| !s.trim().is_empty());
        let mut loaded_from_cache = false;
        let mut embd_opt: Option<MgEmbedding> = None;
        let mut layers: Vec<MgLayer> = Vec::with_capacity(n_layer);
        let mut final_norm_opt: Option<DeviceBuffer<f32>> = None;
        let mut lm_head_opt: Option<MgLinear> = None;

        if let Some(ref cpath) = cache_env {
            if Path::new(cpath).exists() {
                if let Ok(file) = File::open(cpath) {
                    let mut br = BufReader::with_capacity(8 * 1024 * 1024, file);
                    let mut magic = [0u8; 8];
                    if br.read_exact(&mut magic).is_ok() {
                        let expect_magic = if is_puli { MG_PULI_CACHE_MAGIC } else { MG_CACHE_MAGIC };
                        if &magic == expect_magic {
                            let cn = read_u64_le(&mut br).unwrap_or(0) as usize;
                            let ce = read_u64_le(&mut br).unwrap_or(0) as usize;
                            let cf = read_u64_le(&mut br).unwrap_or(0) as usize;
                            let cv = read_u64_le(&mut br).unwrap_or(0) as usize;
                            let ca = read_u64_le(&mut br).unwrap_or(99);
                            let expect_ca = if is_puli { 2 } else if attn_q8 { 1 } else { 0 };
                            if cn == n_layer && ce == n_embd && cf == n_ff && cv == n_vocab && ca == expect_ca {
                                eprintln!("Fast-loading pre-packed weights from cache {}...", cpath);
                                embd_opt = Some(if is_puli {
                                    MgEmbedding::load_from_cache(&mut br)?
                                } else {
                                    MgEmbedding::Q40 {
                                        q: read_dev_buf(&mut br)?,
                                        s: read_dev_buf(&mut br)?,
                                    }
                                });
                                for il in 0..n_layer {
                                    let is_full = layer_is_full[il];
                                    let kv_cap = if is_full { max_ctx } else { sliding_window };
                                    let input_norm = read_dev_buf(&mut br)?;
                                    let post_attn_norm = read_dev_buf(&mut br)?;
                                    let pre_ff_norm = read_dev_buf(&mut br)?;
                                    let post_ff_norm = read_dev_buf(&mut br)?;
                                    let (wqkv_gate, wo, ffn_gate_up, ffn_down, puli) = if is_puli {
                                        let wq = MgLinear::load_from_cache(&mut br)?;
                                        let wk = MgLinear::load_from_cache(&mut br)?;
                                        let wv = MgLinear::load_from_cache(&mut br)?;
                                        let wgate = MgLinear::load_from_cache(&mut br)?;
                                        let wo = MgLinear::load_from_cache(&mut br)?;
                                        let ffn_gate = MgLinear::load_from_cache(&mut br)?;
                                        let ffn_up = MgLinear::load_from_cache(&mut br)?;
                                        let ffn_down = MgLinear::load_from_cache(&mut br)?;
                                        (
                                            None,
                                            wo,
                                            None,
                                            ffn_down,
                                            Some(PuliLayerProjs { wq, wk, wv, wgate, ffn_gate, ffn_up }),
                                        )
                                    } else {
                                        let wqkv_gate = MgLinear::load_from_cache(&mut br)?;
                                        let wo = MgLinear::load_from_cache(&mut br)?;
                                        let ffn_gate_up = MgLinear::load_from_cache(&mut br)?;
                                        let ffn_down = MgLinear::load_from_cache(&mut br)?;
                                        (Some(wqkv_gate), wo, Some(ffn_gate_up), ffn_down, None)
                                    };
                                    let kv_cache = MgKvCache::alloc(is_full, use_kv_q4, n_head_kv, kv_cap, head_dim)?;
                                    layers.push(MgLayer {
                                        is_full, kv_cap, input_norm, post_attn_norm, pre_ff_norm, post_ff_norm,
                                        wqkv_gate, wo, ffn_gate_up, ffn_down, puli, kv_cache,
                                    });
                                    if (il + 1) % 13 == 0 {
                                        eprintln!("  fast-loaded {}/{} layers ({:.1}s)...", il + 1, n_layer, t0.elapsed().as_secs_f64());
                                    }
                                }
                                final_norm_opt = Some(read_dev_buf(&mut br)?);
                                lm_head_opt = Some(MgLinear::load_from_cache(&mut br)?);
                                loaded_from_cache = true;
                            }
                        }
                    }
                }
            }
        }

        let (embd, final_norm, lm_head) = if loaded_from_cache {
            (embd_opt.unwrap(), final_norm_opt.unwrap(), lm_head_opt.unwrap())
        } else if is_puli {
            // 1. Embedding (Q4_1 + FWHT-512 + token_embd.in_scale)
            let embd_packed = PackedQ41Group32Weight::from_gguf_q4_1(&gguf, "token_embd.weight")?;
            let embd_in_scale = DeviceBuffer::from_slice(&gguf.read_f32_tensor("token_embd.in_scale")?)?;
            let embd = MgEmbedding::PuliQ41 {
                q: DeviceBuffer::from_slice(&embd_packed.q_data)?,
                dm: DeviceBuffer::from_slice(&embd_packed.dm)?,
                in_scale: embd_in_scale,
            };

            // 2. 52 Layers (llama.cpp GGUF は centered Norm が +1.0 済みなので -1.0 して既存カーネルへ完全一致させる!)
            let read_norm_minus_1 = |name: &str| -> Result<DeviceBuffer<f32>, String> {
                let mut v = gguf.read_f32_tensor(name)?;
                for x in &mut v {
                    *x -= 1.0f32;
                }
                DeviceBuffer::from_slice(&v)
            };

            for il in 0..n_layer {
                let pfx = format!("blk.{}", il);
                let is_full = layer_is_full[il];
                let kv_cap = if is_full { max_ctx } else { sliding_window };

                let input_norm = read_norm_minus_1(&format!("{}.attn_norm.weight", pfx))?;
                let post_attn_norm = read_norm_minus_1(&format!("{}.post_attention_norm.weight", pfx))?;
                let pre_ff_norm = read_norm_minus_1(&format!("{}.ffn_norm.weight", pfx))?;
                let post_ff_norm = read_norm_minus_1(&format!("{}.post_ffw_norm.weight", pfx))?;

                // llama.cpp GGUF の attn_q / attn_k は GGML_ROPE_TYPE_NORM (interleaved) 行順のため、
                // ロード時に NEOX (half-split) 行順へ戻して既存 RoPE カーネルを 0 コストで完全一致させる!
                let wq = MgLinear::load_puli(
                    &gguf,
                    &format!("{}.attn_q.weight", pfx),
                    Some(&format!("{}.attn_q.in_scale", pfx)),
                    Some(&format!("{}.attn_q.out_scale", pfx)),
                    Some(head_dim),
                )?;
                let wk = MgLinear::load_puli(
                    &gguf,
                    &format!("{}.attn_k.weight", pfx),
                    Some(&format!("{}.attn_k.in_scale", pfx)),
                    None,
                    Some(head_dim),
                )?;
                let wv = MgLinear::load_puli(
                    &gguf,
                    &format!("{}.attn_v.weight", pfx),
                    Some(&format!("{}.attn_v.in_scale", pfx)),
                    None,
                    None,
                )?;
                let wgate = MgLinear::load_puli(
                    &gguf,
                    &format!("{}.attn_gate.weight", pfx),
                    Some(&format!("{}.attn_gate.in_scale", pfx)),
                    Some(&format!("{}.attn_gate.out_scale", pfx)),
                    None,
                )?;
                let wo = MgLinear::load_puli(
                    &gguf,
                    &format!("{}.attn_output.weight", pfx),
                    Some(&format!("{}.attn_output.in_scale", pfx)),
                    Some(&format!("{}.attn_output.out_scale", pfx)),
                    None,
                )?;
                let ffn_gate = MgLinear::load_puli(
                    &gguf,
                    &format!("{}.ffn_gate.weight", pfx),
                    Some(&format!("{}.ffn_gate.in_scale", pfx)),
                    Some(&format!("{}.ffn_gate.out_scale", pfx)),
                    None,
                )?;
                let ffn_up = MgLinear::load_puli(
                    &gguf,
                    &format!("{}.ffn_up.weight", pfx),
                    Some(&format!("{}.ffn_up.in_scale", pfx)),
                    Some(&format!("{}.ffn_up.out_scale", pfx)),
                    None,
                )?;
                let ffn_down = MgLinear::load_puli(
                    &gguf,
                    &format!("{}.ffn_down.weight", pfx),
                    Some(&format!("{}.ffn_down.in_scale", pfx)),
                    Some(&format!("{}.ffn_down.out_scale", pfx)),
                    None,
                )?;

                let kv_cache = MgKvCache::alloc(is_full, use_kv_q4, n_head_kv, kv_cap, head_dim)?;

                layers.push(MgLayer {
                    is_full,
                    kv_cap,
                    input_norm,
                    post_attn_norm,
                    pre_ff_norm,
                    post_ff_norm,
                    wqkv_gate: None,
                    wo,
                    ffn_gate_up: None,
                    ffn_down,
                    puli: Some(PuliLayerProjs {
                        wq,
                        wk,
                        wv,
                        wgate,
                        ffn_gate,
                        ffn_up,
                    }),
                    kv_cache,
                });
                if (il + 1) % 13 == 0 {
                    eprintln!("  loaded {}/{} layers ({:.1}s)...", il + 1, n_layer, t0.elapsed().as_secs_f64());
                }
            }

            // 3. Final Plain Norm + LM Head (Q4_1 + FWHT-512 + output.in_scale)
            let final_norm = DeviceBuffer::from_slice(&gguf.read_f32_tensor("output_norm.weight")?)?;
            let lm_head = MgLinear::load_puli(
                &gguf,
                "output.weight",
                Some("output.in_scale"),
                None,
                None,
            )?;

            if let Some(ref cpath) = cache_env {
                let tmp_path = format!("{}.tmp", cpath);
                eprintln!("Writing pre-packed Loyal Puli cache to {}...", cpath);
                let tc = Instant::now();
                let file = File::create(&tmp_path).map_err(|e| format!("create cache {}: {}", tmp_path, e))?;
                let mut bw = BufWriter::with_capacity(8 * 1024 * 1024, file);
                bw.write_all(MG_PULI_CACHE_MAGIC).map_err(|e| format!("cache magic: {}", e))?;
                write_u64_le(&mut bw, n_layer as u64)?;
                write_u64_le(&mut bw, n_embd as u64)?;
                write_u64_le(&mut bw, n_ff as u64)?;
                write_u64_le(&mut bw, n_vocab as u64)?;
                write_u64_le(&mut bw, 2)?;
                embd.save_to_cache(&mut bw)?;
                for layer in &layers {
                    write_dev_buf(&mut bw, &layer.input_norm)?;
                    write_dev_buf(&mut bw, &layer.post_attn_norm)?;
                    write_dev_buf(&mut bw, &layer.pre_ff_norm)?;
                    write_dev_buf(&mut bw, &layer.post_ff_norm)?;
                    let p = layer.puli.as_ref().unwrap();
                    p.wq.save_to_cache(&mut bw)?;
                    p.wk.save_to_cache(&mut bw)?;
                    p.wv.save_to_cache(&mut bw)?;
                    p.wgate.save_to_cache(&mut bw)?;
                    layer.wo.save_to_cache(&mut bw)?;
                    p.ffn_gate.save_to_cache(&mut bw)?;
                    p.ffn_up.save_to_cache(&mut bw)?;
                    layer.ffn_down.save_to_cache(&mut bw)?;
                }
                write_dev_buf(&mut bw, &final_norm)?;
                lm_head.save_to_cache(&mut bw)?;
                bw.flush().map_err(|e| format!("cache flush: {}", e))?;
                drop(bw);
                fs::rename(&tmp_path, cpath).map_err(|e| format!("cache rename: {}", e))?;
                eprintln!("Saved pre-packed cache in {:.1}s!", tc.elapsed().as_secs_f64());
            }

            (embd, final_norm, lm_head)
        } else {
            // 1. Embedding -> Group-32 Q4_0 VRAM 常駐 (~0.76 GB)
            let embd_packed = PackedQ4Group32Weight::from_gguf_f16_concat(
                &gguf,
                &["model.language_model.embed_tokens.weight"],
            )?;
            let embd_q = DeviceBuffer::from_slice(&embd_packed.q_data)?;
            let embd_s = DeviceBuffer::from_slice(&embd_packed.scales)?;

            // 2. 52 Layers
            for il in 0..n_layer {
                let pfx = format!("model.language_model.layers.{}", il);
                let is_full = layer_is_full[il];
                let kv_cap = if is_full { max_ctx } else { sliding_window };

                let input_norm = DeviceBuffer::from_slice(&gguf.read_f32_tensor(&format!("{}.input_layernorm.weight", pfx))?)?;
                let post_attn_norm = DeviceBuffer::from_slice(&gguf.read_f32_tensor(&format!("{}.post_attention_layernorm.weight", pfx))?)?;
                let pre_ff_norm = DeviceBuffer::from_slice(&gguf.read_f32_tensor(&format!("{}.pre_feedforward_layernorm.weight", pfx))?)?;
                let post_ff_norm = DeviceBuffer::from_slice(&gguf.read_f32_tensor(&format!("{}.post_feedforward_layernorm.weight", pfx))?)?;

                let q_name = format!("{}.self_attn.q_proj.weight", pfx);
                let k_name = format!("{}.self_attn.k_proj.weight", pfx);
                let v_name = format!("{}.self_attn.v_proj.weight", pfx);
                let g_name = format!("{}.self_attn.gate_proj.weight", pfx);
                let o_name = format!("{}.self_attn.o_proj.weight", pfx);

                let wqkv_gate = MgLinear::load_concat(
                    &gguf,
                    &[&q_name, &k_name, &v_name, &g_name],
                    &hadamard_set,
                    attn_q8,
                )?;
                let wo = MgLinear::load_concat(&gguf, &[&o_name], &hadamard_set, attn_q8)?;

                let mg_name = format!("{}.mlp.gate_proj.weight", pfx);
                let mu_name = format!("{}.mlp.up_proj.weight", pfx);
                let md_name = format!("{}.mlp.down_proj.weight", pfx);
                let ffn_gate_up = MgLinear::load_concat(&gguf, &[&mg_name, &mu_name], &hadamard_set, false)?;
                let ffn_down = MgLinear::load_concat(&gguf, &[&md_name], &hadamard_set, false)?;

                let kv_cache = MgKvCache::alloc(is_full, use_kv_q4, n_head_kv, kv_cap, head_dim)?;

                layers.push(MgLayer {
                    is_full,
                    kv_cap,
                    input_norm,
                    post_attn_norm,
                    pre_ff_norm,
                    post_ff_norm,
                    wqkv_gate: Some(wqkv_gate),
                    wo,
                    ffn_gate_up: Some(ffn_gate_up),
                    ffn_down,
                    puli: None,
                    kv_cache,
                });
                if (il + 1) % 13 == 0 {
                    eprintln!("  loaded {}/{} layers ({:.1}s)...", il + 1, n_layer, t0.elapsed().as_secs_f64());
                }
            }

            // 3. Final norm + LM Head (Q8_0 VRAM 常駐 ~1.43 GB)
            let final_norm = DeviceBuffer::from_slice(&gguf.read_f32_tensor("model.language_model.norm.weight")?)?;
            let lm_head = MgLinear::load_concat(&gguf, &["lm_head.weight"], &hadamard_set, true)?;

            if let Some(ref cpath) = cache_env {
                let tmp_path = format!("{}.tmp", cpath);
                eprintln!("Writing pre-packed weight cache to {}...", cpath);
                let tc = Instant::now();
                let file = File::create(&tmp_path).map_err(|e| format!("create cache {}: {}", tmp_path, e))?;
                let mut bw = BufWriter::with_capacity(8 * 1024 * 1024, file);
                bw.write_all(MG_CACHE_MAGIC).map_err(|e| format!("cache magic: {}", e))?;
                write_u64_le(&mut bw, n_layer as u64)?;
                write_u64_le(&mut bw, n_embd as u64)?;
                write_u64_le(&mut bw, n_ff as u64)?;
                write_u64_le(&mut bw, n_vocab as u64)?;
                write_u64_le(&mut bw, if attn_q8 { 1 } else { 0 })?;
                write_dev_buf(&mut bw, &embd_q)?;
                write_dev_buf(&mut bw, &embd_s)?;
                for layer in &layers {
                    write_dev_buf(&mut bw, &layer.input_norm)?;
                    write_dev_buf(&mut bw, &layer.post_attn_norm)?;
                    write_dev_buf(&mut bw, &layer.pre_ff_norm)?;
                    write_dev_buf(&mut bw, &layer.post_ff_norm)?;
                    layer.wqkv_gate.as_ref().unwrap().save_to_cache(&mut bw)?;
                    layer.wo.save_to_cache(&mut bw)?;
                    layer.ffn_gate_up.as_ref().unwrap().save_to_cache(&mut bw)?;
                    layer.ffn_down.save_to_cache(&mut bw)?;
                }
                write_dev_buf(&mut bw, &final_norm)?;
                lm_head.save_to_cache(&mut bw)?;
                bw.flush().map_err(|e| format!("cache flush: {}", e))?;
                drop(bw);
                fs::rename(&tmp_path, cpath).map_err(|e| format!("cache rename: {}", e))?;
                eprintln!("Saved pre-packed cache in {:.1}s!", tc.elapsed().as_secs_f64());
            }

            (MgEmbedding::Q40 { q: embd_q, s: embd_s }, final_norm, lm_head)
        };

        let q_dim = n_head * head_dim;
        let kv_dim = n_head_kv * head_dim;
        let ws = MgWorkspace {
            d_token_id: DeviceBuffer::alloc(1)?,
            d_pos: DeviceBuffer::alloc(1)?,
            x: DeviceBuffer::alloc(n_embd)?,
            x_norm: DeviceBuffer::alloc(n_embd)?,
            x_rot: DeviceBuffer::alloc(n_embd.max(n_ff))?,
            qkvg_buf: DeviceBuffer::alloc(q_dim * 2 + kv_dim * 2)?,
            q_cur: DeviceBuffer::alloc(q_dim)?,
            attn_out: DeviceBuffer::alloc(q_dim)?,
            attn_part_m: DeviceBuffer::alloc(n_head * 4)?,
            attn_part_l: DeviceBuffer::alloc(n_head * 4)?,
            attn_part_o: DeviceBuffer::alloc(n_head * 4 * head_dim)?,
            proj_out: DeviceBuffer::alloc(n_embd)?,
            ffn_gate_up: DeviceBuffer::alloc(n_ff * 2)?,
            logits: DeviceBuffer::alloc(n_vocab)?,
            argmax_idx: DeviceBuffer::alloc(1)?,
        };

        eprintln!("Muse-Glimmer-1.5-30B ready in {:.2}s!", t0.elapsed().as_secs_f64());

        Ok(Self {
            n_layer,
            n_embd,
            n_ff,
            n_vocab,
            n_head,
            n_head_kv,
            head_dim,
            sliding_window,
            rope_theta,
            rms_eps,
            post_norm_eps,
            qk_scale_factor,
            output_multiplier,
            final_logit_softcapping,
            max_ctx,
            is_puli,
            embd,
            hadamard_signs,
            layers,
            final_norm,
            lm_head,
            ws,
            pf_ws: None,
            dflash2: None,
            graph_exec: ptr::null_mut(),
            graph_exec_prefill: ptr::null_mut(),
            use_graph: true,
        })
    }

    pub fn set_use_graph(&mut self, enable: bool) {
        self.use_graph = enable;
    }

    pub fn load_dflash2(&mut self, gguf_path: &str) -> Result<(), String> {
        let q_dim = self.n_head * self.head_dim;
        let kv_dim = self.n_head_kv * self.head_dim;
        let df = DFlash2Drafter::load(gguf_path, q_dim, kv_dim)?;
        self.dflash2 = Some(df);
        // Prefill ワークスペースは DFlash-2 併用時に CHUNK_B=128 + aux_f16 で再確保
        self.pf_ws = None;
        Ok(())
    }

    pub fn has_dflash2(&self) -> bool {
        self.dflash2.is_some()
    }

    pub fn dflash2_block_size(&self) -> usize {
        self.dflash2.as_ref().map_or(0, |d| d.block_size)
    }

    pub fn dflash2_draft_tokens(
        &mut self,
        anchor_tok: u32,
        ctx_len: usize,
        draft_block_size: usize,
        num_draft: usize,
    ) -> Result<Vec<u32>, String> {
        let df = self
            .dflash2
            .as_mut()
            .ok_or_else(|| "DFlash-2 drafter not loaded".to_string())?;
        df.draft_tokens(
            anchor_tok,
            ctx_len,
            draft_block_size,
            num_draft,
            &self.embd,
            self.rms_eps,
            &self.lm_head,
            self.use_graph,
        )
    }

    pub fn dflash2_commit_verified_context(
        &mut self,
        n_accept: usize,
        start_pos: usize,
    ) -> Result<(), String> {
        let df = self
            .dflash2
            .as_mut()
            .ok_or_else(|| "DFlash-2 drafter not loaded".to_string())?;
        df.ingest_context_small(n_accept, start_pos)
    }

    fn enqueue_verify_body(&mut self, b: usize) -> Result<(), String> {
        let signs512 = self
            .hadamard_signs
            .get(&512)
            .map_or(ptr::null(), |buf| buf.as_ptr());
        let df = self
            .dflash2
            .as_mut()
            .ok_or_else(|| "enqueue_verify_body requires DFlash-2 workspace".to_string())?;

        // 1. Batch Embedding (Q4_0 or Puli Q4_1+FWHT+in_scale) + Weightless RMSNorm -> df.h [B, n_embd]
        self.embd.lookup_batch(
            df.d_tokens.as_ptr(),
            df.h.as_mut_ptr(),
            b,
            self.n_embd,
            self.rms_eps,
        )?;

        // Layer 0 input_layernorm -> df.h_norm
        check_cuda(
            unsafe {
                mg_centered_rms_norm_batch(
                    df.h.as_ptr(),
                    self.layers[0].input_norm.as_ptr(),
                    df.h_norm.as_mut_ptr(),
                    b as i32,
                    self.n_embd as i32,
                    self.rms_eps,
                )
            },
            "mg_v_norm0",
        )?;

        let num_taps = df.target_layer_ids.len();
        let q_dim = self.n_head * self.head_dim;
        let kv_dim = self.n_head_kv * self.head_dim;
        let qkvg_stride = q_dim * 2 + kv_dim * 2;

        // 2. 52 Target Layers (Outer-Product H2 + T-MAC/TQ1_G Batch-B + Split-KV Verify Attention, 100% Graph 互換!)
        for il in 0..self.n_layer {
            let layer = &self.layers[il];

            if let Some(ref p) = layer.puli {
                p.wq.run_puli_verify(df.h_norm.as_ptr(), df.x_rot.as_mut_ptr(), df.x_f16.as_mut_ptr(), df.attn_out.as_mut_ptr(), b)?;
                check_cuda(unsafe { puli_pack_strided_f32(df.attn_out.as_ptr(), df.qkv.as_mut_ptr(), b as i32, q_dim as i32, 0, qkvg_stride as i32) }, "puli_v_pack_q")?;
                p.wk.run_puli_verify(df.h_norm.as_ptr(), df.x_rot.as_mut_ptr(), df.x_f16.as_mut_ptr(), df.attn_out.as_mut_ptr(), b)?;
                check_cuda(unsafe { puli_pack_strided_f32(df.attn_out.as_ptr(), df.qkv.as_mut_ptr(), b as i32, kv_dim as i32, q_dim as i32, qkvg_stride as i32) }, "puli_v_pack_k")?;
                p.wv.run_puli_verify(df.h_norm.as_ptr(), df.x_rot.as_mut_ptr(), df.x_f16.as_mut_ptr(), df.attn_out.as_mut_ptr(), b)?;
                check_cuda(unsafe { puli_pack_strided_f32(df.attn_out.as_ptr(), df.qkv.as_mut_ptr(), b as i32, kv_dim as i32, (q_dim + kv_dim) as i32, qkvg_stride as i32) }, "puli_v_pack_v")?;
                p.wgate.run_puli_verify(df.h_norm.as_ptr(), df.x_rot.as_mut_ptr(), df.x_f16.as_mut_ptr(), df.attn_out.as_mut_ptr(), b)?;
                check_cuda(unsafe { puli_pack_strided_f32(df.attn_out.as_ptr(), df.qkv.as_mut_ptr(), b as i32, q_dim as i32, (q_dim + 2 * kv_dim) as i32, qkvg_stride as i32) }, "puli_v_pack_g")?;
            } else {
                let wqkv_gate = layer.wqkv_gate.as_ref().unwrap();
                let attn_in = if wqkv_gate.hadamard {
                    check_cuda(
                        unsafe {
                            mg_fwht512_batch_f32(
                                df.h_norm.as_ptr(),
                                signs512,
                                df.x_rot.as_mut_ptr(),
                                b as i32,
                                self.n_embd as i32,
                            )
                        },
                        "mg_v_qkv_fwht",
                    )?;
                    df.x_rot.as_ptr()
                } else {
                    df.h_norm.as_ptr()
                };
                wqkv_gate.run_verify_batch(
                    attn_in,
                    df.x_f16.as_mut_ptr(),
                    df.qkv.as_mut_ptr(),
                    b,
                )?;
            }

            let layer_kv_cap = layer.kv_cap;
            let layer_is_full = layer.is_full;
            match &layer.kv_cache {
                MgKvCache::F16 { k, v } => {
                    check_cuda(
                        unsafe {
                            mg_qk_norm_rope_kv_write_batch_dpos(
                                df.qkv.as_ptr(),
                                df.q_cur.as_mut_ptr(),
                                k.as_mut_ptr(),
                                v.as_mut_ptr(),
                                b as i32,
                                self.n_head as i32,
                                self.n_head_kv as i32,
                                self.head_dim as i32,
                                layer_kv_cap as i32,
                                if layer_is_full { 1 } else { 0 },
                                df.d_pos_scalar.as_ptr(),
                                self.rope_theta,
                                self.rms_eps,
                                self.qk_scale_factor,
                            )
                        },
                        "mg_v_qk_rope",
                    )?;
                    check_cuda(
                        unsafe {
                            mg_attn_verify_gated_splitkv_dpos(
                                df.q_cur.as_ptr(),
                                df.qkv.as_ptr(),
                                k.as_ptr(),
                                v.as_ptr(),
                                df.attn_part_m.as_mut_ptr(),
                                df.attn_part_l.as_mut_ptr(),
                                df.attn_part_o.as_mut_ptr(),
                                df.attn_out.as_mut_ptr(),
                                b as i32,
                                self.n_head as i32,
                                self.n_head_kv as i32,
                                layer_kv_cap as i32,
                                if layer_is_full { 1 } else { 0 },
                                df.d_pos_scalar.as_ptr(),
                            )
                        },
                        "mg_v_attn_splitkv",
                    )?;
                }
                MgKvCache::Q4Full { k_q4, k_s, v_q4, v_s } => {
                    check_cuda(
                        unsafe {
                            mg_qk_norm_kv_write_q4_full_batch_dpos(
                                df.qkv.as_ptr(),
                                df.q_cur.as_mut_ptr(),
                                k_q4.as_mut_ptr(),
                                k_s.as_mut_ptr(),
                                v_q4.as_mut_ptr(),
                                v_s.as_mut_ptr(),
                                b as i32,
                                self.n_head as i32,
                                self.n_head_kv as i32,
                                self.head_dim as i32,
                                layer_kv_cap as i32,
                                df.d_pos_scalar.as_ptr(),
                                self.rms_eps,
                                self.qk_scale_factor,
                            )
                        },
                        "mg_v_qk_q4",
                    )?;
                    check_cuda(
                        unsafe {
                            mg_attn_verify_q4_full_splitkv_dpos(
                                df.q_cur.as_ptr(),
                                df.qkv.as_ptr(),
                                k_q4.as_ptr(),
                                k_s.as_ptr(),
                                v_q4.as_ptr(),
                                v_s.as_ptr(),
                                df.attn_part_m.as_mut_ptr(),
                                df.attn_part_l.as_mut_ptr(),
                                df.attn_part_o.as_mut_ptr(),
                                df.attn_out.as_mut_ptr(),
                                b as i32,
                                self.n_head as i32,
                                self.n_head_kv as i32,
                                layer_kv_cap as i32,
                                df.d_pos_scalar.as_ptr(),
                            )
                        },
                        "mg_v_attn_q4_splitkv",
                    )?;
                }
            }

            if layer.wo.in_scale.is_some() {
                layer.wo.run_puli_verify(
                    df.attn_out.as_ptr(),
                    df.x_rot.as_mut_ptr(),
                    df.x_f16.as_mut_ptr(),
                    df.proj_out.as_mut_ptr(),
                    b,
                )?;
            } else {
                let wo_in = if layer.wo.hadamard {
                    check_cuda(
                        unsafe {
                            mg_fwht512_batch_f32(
                                df.attn_out.as_ptr(),
                                signs512,
                                df.x_rot.as_mut_ptr(),
                                b as i32,
                                (self.n_head * self.head_dim) as i32,
                            )
                        },
                        "mg_v_wo_fwht",
                    )?;
                    df.x_rot.as_ptr()
                } else {
                    df.attn_out.as_ptr()
                };
                layer.wo.run_verify_batch(
                    wo_in,
                    df.x_f16.as_mut_ptr(),
                    df.proj_out.as_mut_ptr(),
                    b,
                )?;
            }

            check_cuda(
                unsafe {
                    mg_post_norm_add_next_norm_batch(
                        df.h.as_mut_ptr(),
                        df.proj_out.as_ptr(),
                        layer.post_attn_norm.as_ptr(),
                        layer.pre_ff_norm.as_ptr(),
                        df.h_norm.as_mut_ptr(),
                        b as i32,
                        self.n_embd as i32,
                        self.post_norm_eps,
                        self.rms_eps,
                        1,
                    )
                },
                "mg_v_post_attn",
            )?;

            if let Some(ref p) = layer.puli {
                let gate_ptr = df.ffn_gate_up.as_mut_ptr();
                let up_ptr = unsafe { gate_ptr.add(b * self.n_ff) };
                p.ffn_gate.run_puli_verify(df.h_norm.as_ptr(), df.x_rot.as_mut_ptr(), df.x_f16.as_mut_ptr(), gate_ptr, b)?;
                p.ffn_up.run_puli_verify(df.h_norm.as_ptr(), df.x_rot.as_mut_ptr(), df.x_f16.as_mut_ptr(), up_ptr, b)?;
                let down_sc = layer.ffn_down.in_scale.as_ref().map_or(ptr::null(), |s| s.as_ptr());
                check_cuda(
                    unsafe {
                        puli_swiglu_scale_fwht512_batch_f32(
                            gate_ptr,
                            up_ptr,
                            down_sc,
                            df.x_rot.as_mut_ptr(),
                            b as i32,
                            self.n_ff as i32,
                        )
                    },
                    "puli_v_swiglu",
                )?;
                layer.ffn_down.run_verify_batch(
                    df.x_rot.as_ptr(),
                    df.x_f16.as_mut_ptr(),
                    df.proj_out.as_mut_ptr(),
                    b,
                )?;
            } else {
                let ffn_gate_up = layer.ffn_gate_up.as_ref().unwrap();
                let mlp_in = if ffn_gate_up.hadamard {
                    check_cuda(
                        unsafe {
                            mg_fwht512_batch_f32(
                                df.h_norm.as_ptr(),
                                signs512,
                                df.x_rot.as_mut_ptr(),
                                b as i32,
                                self.n_embd as i32,
                            )
                        },
                        "mg_v_ffn_fwht",
                    )?;
                    df.x_rot.as_ptr()
                } else {
                    df.h_norm.as_ptr()
                };
                ffn_gate_up.run_verify_batch(
                    mlp_in,
                    df.x_f16.as_mut_ptr(),
                    df.ffn_gate_up.as_mut_ptr(),
                    b,
                )?;

                if layer.ffn_down.hadamard {
                    check_cuda(
                        unsafe {
                            mg_swiglu_fwht512_batch_f32(
                                df.ffn_gate_up.as_ptr(),
                                signs512,
                                df.x_rot.as_mut_ptr(),
                                b as i32,
                                self.n_ff as i32,
                                1,
                            )
                        },
                        "mg_v_swiglu_fwht",
                    )?;
                    layer.ffn_down.run_verify_batch(
                        df.x_rot.as_ptr(),
                        df.x_f16.as_mut_ptr(),
                        df.proj_out.as_mut_ptr(),
                        b,
                    )?;
                } else if b > 1 && matches!(layer.ffn_down.kind, MgWeightKind::Q4 { .. }) {
                    check_cuda(
                        unsafe {
                            mg_swiglu_to_f16_scaled_batch(
                                df.ffn_gate_up.as_ptr(),
                                df.x_f16.as_mut_ptr(),
                                b as i32,
                                self.n_ff as i32,
                                1.0f32 / 16.0f32,
                            )
                        },
                        "mg_v_swiglu_f16",
                    )?;
                    layer.ffn_down.run_q4_pre_scaled(
                        df.x_f16.as_ptr(),
                        df.proj_out.as_mut_ptr(),
                        b,
                    )?;
                } else {
                    check_cuda(
                        unsafe {
                            mg_swiglu_fwht512_batch_f32(
                                df.ffn_gate_up.as_ptr(),
                                ptr::null(),
                                df.x_rot.as_mut_ptr(),
                                b as i32,
                                self.n_ff as i32,
                                0,
                            )
                        },
                        "mg_v_swiglu",
                    )?;
                    layer.ffn_down.run_verify_batch(
                        df.x_rot.as_ptr(),
                        df.x_f16.as_mut_ptr(),
                        df.proj_out.as_mut_ptr(),
                        b,
                    )?;
                }
            }

            let (next_w, next_is_centered) = if il + 1 < self.n_layer {
                (self.layers[il + 1].input_norm.as_ptr(), 1)
            } else {
                (self.final_norm.as_ptr(), 0)
            };
            check_cuda(
                unsafe {
                    mg_post_norm_add_next_norm_batch(
                        df.h.as_mut_ptr(),
                        df.proj_out.as_ptr(),
                        layer.post_ff_norm.as_ptr(),
                        next_w,
                        df.h_norm.as_mut_ptr(),
                        b as i32,
                        self.n_embd as i32,
                        self.post_norm_eps,
                        self.rms_eps,
                        next_is_centered,
                    )
                },
                "mg_v_post_ff",
            )?;

            if let Some(slot_idx) = df.target_layer_ids.iter().position(|&id| id == il + 1) {
                check_cuda(
                    unsafe {
                        mg_extract_aux_to_f16(
                            df.h.as_ptr(),
                            df.aux_f16.as_mut_ptr(),
                            b as i32,
                            self.n_embd as i32,
                            slot_idx as i32,
                            num_taps as i32,
                            1.0f32 / 16.0f32,
                        )
                    },
                    "mg_v_extract_aux",
                )?;
            }
        }

        // 3. Batch LM Head (Outer-Product H2 Q8_0 or Puli Q4_1) + Softcap + Batch Argmax
        self.lm_head.run_puli_verify(
            df.h_norm.as_ptr(),
            df.x_rot.as_mut_ptr(),
            df.x_f16.as_mut_ptr(),
            df.logits.as_mut_ptr(),
            b,
        )?;
        check_cuda(
            unsafe {
                mg_logit_softcap(
                    df.logits.as_mut_ptr(),
                    (b * self.n_vocab) as i32,
                    self.output_multiplier,
                    self.final_logit_softcapping,
                )
            },
            "mg_v_softcap",
        )?;
        check_cuda(
            unsafe {
                verify_argmax_batch(
                    df.logits.as_ptr(),
                    b as i32,
                    self.n_vocab as i32,
                    df.out_tokens.as_mut_ptr(),
                )
            },
            "mg_v_argmax",
        )?;
        if b >= 1 {
            let last_off = (b - 1) * self.n_vocab;
            check_cuda(
                unsafe {
                    swar_cuda_memcpy_d2d_async(
                        self.ws.logits.as_mut_ptr() as *mut c_void,
                        df.logits.as_ptr().add(last_off) as *const c_void,
                        self.n_vocab * std::mem::size_of::<f32>(),
                    )
                },
                "mg_v_logits_d2d",
            )?;
        }
        Ok(())
    }

    /// Speculative Decoding 用 Batch-B Target Verify (B = 1..=16, CUDA Graph 1本化対応!)
    pub fn forward_verify_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<Vec<u32>, String> {
        let b = tokens.len();
        if b == 0 || b > DF2_B_MAX {
            return Err(format!("invalid verify batch size {} (1..={})", b, DF2_B_MAX));
        }
        if start_pos + b - 1 >= self.max_ctx {
            return Err(format!("pos {} >= max_ctx {}", start_pos + b - 1, self.max_ctx));
        }

        // 0-H2D (B <= 4) または H2D + scalar kernel で入力をストリームへ非同期設定
        {
            let df = self
                .dflash2
                .as_ref()
                .ok_or_else(|| "forward_verify_batch requires DFlash-2 workspace".to_string())?;
            if b <= 4 {
                let t0 = tokens[0] as i32;
                let t1 = if b > 1 { tokens[1] as i32 } else { 0 };
                let t2 = if b > 2 { tokens[2] as i32 } else { 0 };
                let t3 = if b > 3 { tokens[3] as i32 } else { 0 };
                check_cuda(
                    unsafe {
                        df2_set_verify_inputs4(
                            df.d_tokens.as_mut_ptr(),
                            df.d_pos_scalar.as_mut_ptr(),
                            t0,
                            t1,
                            t2,
                            t3,
                            b as i32,
                            start_pos as i32,
                        )
                    },
                    "df2_set_verify_inputs4",
                )?;
            } else {
                let mut tok_i32 = [0i32; DF2_B_MAX];
                for i in 0..b {
                    tok_i32[i] = tokens[i] as i32;
                }
                df.d_tokens.copy_from_host(&tok_i32)?;
                check_cuda(
                    unsafe { df2_set_i32_scalar(df.d_pos_scalar.as_mut_ptr(), start_pos as i32) },
                    "df2_set_verify_pos",
                )?;
            }
        }

        if self.use_graph {
            let existing = self.dflash2.as_ref().unwrap().verify_graphs.get(&b).copied();
            let exec = if let Some(g) = existing {
                g
            } else {
                cuda_sync()?;
                check_cuda(unsafe { swar_graph_begin_capture() }, "mg_verify_graph_begin")?;
                self.enqueue_verify_body(b)?;
                let mut g: *mut c_void = ptr::null_mut();
                check_cuda(unsafe { swar_graph_end_capture(&mut g) }, "mg_verify_graph_end")?;
                self.dflash2.as_mut().unwrap().verify_graphs.insert(b, g);
                g
            };
            check_cuda(unsafe { swar_graph_launch(exec) }, "mg_verify_graph_launch")?;
        } else {
            self.enqueue_verify_body(b)?;
        }

        let mut host_preds = [0i32; DF2_B_MAX];
        self.dflash2
            .as_ref()
            .unwrap()
            .out_tokens
            .copy_to_host_async(&mut host_preds)?;
        cuda_sync()?;
        Ok(host_preds[..b].iter().map(|&v| v as u32).collect())
    }

    fn enqueue_gpu_forward(&mut self, include_lm_head: bool) -> Result<(), String> {
        let signs512 = self
            .hadamard_signs
            .get(&512)
            .map_or(ptr::null(), |b| b.as_ptr());
        let q_dim = self.n_head * self.head_dim;
        let kv_dim = self.n_head_kv * self.head_dim;

        // 1. Embedding Lookup (VRAM Q4_0 or Puli Q4_1+FWHT+in_scale) + Weightless RMSNorm -> ws.x
        self.embd.lookup_one(
            self.ws.d_token_id.as_ptr(),
            self.ws.x.as_mut_ptr(),
            self.n_embd,
            self.rms_eps,
        )?;

        // Layer 0 input_layernorm -> ws.x_norm
        check_cuda(
            unsafe {
                mg_centered_rms_norm(
                    self.ws.x.as_ptr(),
                    self.layers[0].input_norm.as_ptr(),
                    self.ws.x_norm.as_mut_ptr(),
                    self.n_embd as i32,
                    self.rms_eps,
                )
            },
            "mg_norm0",
        )?;

        // 2. 52 Decoder Layers
        for il in 0..self.n_layer {
            // 2a. QKV + Gate
            if let Some(ref p) = self.layers[il].puli {
                let qkvg_ptr = self.ws.qkvg_buf.as_mut_ptr();
                p.wq.run_puli_1(self.ws.x_norm.as_ptr(), self.ws.x_rot.as_mut_ptr(), qkvg_ptr)?;
                p.wk.run_puli_1(self.ws.x_norm.as_ptr(), self.ws.x_rot.as_mut_ptr(), unsafe { qkvg_ptr.add(q_dim) })?;
                p.wv.run_puli_1(self.ws.x_norm.as_ptr(), self.ws.x_rot.as_mut_ptr(), unsafe { qkvg_ptr.add(q_dim + kv_dim) })?;
                p.wgate.run_puli_1(self.ws.x_norm.as_ptr(), self.ws.x_rot.as_mut_ptr(), unsafe { qkvg_ptr.add(q_dim + 2 * kv_dim) })?;
            } else {
                let wqkv_gate = self.layers[il].wqkv_gate.as_ref().unwrap();
                let attn_x_ptr = if wqkv_gate.hadamard {
                    check_cuda(
                        unsafe {
                            mg_fwht512_zero(
                                self.ws.x_norm.as_ptr(),
                                signs512,
                                self.ws.x_rot.as_mut_ptr(),
                                self.n_embd as i32,
                                self.ws.qkvg_buf.as_mut_ptr(),
                                wqkv_gate.m as i32,
                            )
                        },
                        "mg_attn_fwht",
                    )?;
                    self.ws.x_rot.as_ptr()
                } else {
                    self.ws.x_norm.as_ptr()
                };
                wqkv_gate.run(
                    attn_x_ptr,
                    self.ws.qkvg_buf.as_mut_ptr(),
                    wqkv_gate.hadamard,
                )?;
            }

            // 2b..2c. QK-Norm + Sliding-only RoPE + KV Cache write + Split-KV FlashDecoding
            let gate_ptr = unsafe { self.ws.qkvg_buf.as_ptr().add(q_dim + 2 * kv_dim) };
            let layer_kv_cap = self.layers[il].kv_cap;
            let layer_is_full = self.layers[il].is_full;
            match &self.layers[il].kv_cache {
                MgKvCache::F16 { k, v } => {
                    check_cuda(
                        unsafe {
                            mg_qk_norm_rope_kv_write(
                                self.ws.qkvg_buf.as_ptr(),
                                self.ws.q_cur.as_mut_ptr(),
                                k.as_mut_ptr(),
                                v.as_mut_ptr(),
                                self.n_head as i32,
                                self.n_head_kv as i32,
                                self.head_dim as i32,
                                layer_kv_cap as i32,
                                if layer_is_full { 1 } else { 0 },
                                self.ws.d_pos.as_ptr(),
                                self.rope_theta,
                                self.rms_eps,
                                self.qk_scale_factor,
                            )
                        },
                        "mg_qk_rope",
                    )?;
                    check_cuda(
                        unsafe {
                            mg_attn_decode_gated_splitkv(
                                self.ws.q_cur.as_ptr(),
                                gate_ptr,
                                k.as_ptr(),
                                v.as_ptr(),
                                self.ws.attn_part_m.as_mut_ptr(),
                                self.ws.attn_part_l.as_mut_ptr(),
                                self.ws.attn_part_o.as_mut_ptr(),
                                self.ws.attn_out.as_mut_ptr(),
                                self.n_head as i32,
                                self.n_head_kv as i32,
                                layer_kv_cap as i32,
                                if layer_is_full { 1 } else { 0 },
                                self.ws.d_pos.as_ptr(),
                            )
                        },
                        "mg_attn_decode_splitkv",
                    )?;
                }
                MgKvCache::Q4Full { k_q4, k_s, v_q4, v_s } => {
                    check_cuda(
                        unsafe {
                            mg_qk_norm_kv_write_q4_full(
                                self.ws.qkvg_buf.as_ptr(),
                                self.ws.q_cur.as_mut_ptr(),
                                k_q4.as_mut_ptr(),
                                k_s.as_mut_ptr(),
                                v_q4.as_mut_ptr(),
                                v_s.as_mut_ptr(),
                                self.n_head as i32,
                                self.n_head_kv as i32,
                                self.head_dim as i32,
                                layer_kv_cap as i32,
                                self.ws.d_pos.as_ptr(),
                                self.rms_eps,
                                self.qk_scale_factor,
                            )
                        },
                        "mg_qk_q4",
                    )?;
                    check_cuda(
                        unsafe {
                            mg_attn_decode_q4_full_splitkv(
                                self.ws.q_cur.as_ptr(),
                                gate_ptr,
                                k_q4.as_ptr(),
                                k_s.as_ptr(),
                                v_q4.as_ptr(),
                                v_s.as_ptr(),
                                self.ws.attn_part_m.as_mut_ptr(),
                                self.ws.attn_part_l.as_mut_ptr(),
                                self.ws.attn_part_o.as_mut_ptr(),
                                self.ws.attn_out.as_mut_ptr(),
                                self.n_head as i32,
                                self.n_head_kv as i32,
                                layer_kv_cap as i32,
                                self.ws.d_pos.as_ptr(),
                            )
                        },
                        "mg_attn_decode_q4_splitkv",
                    )?;
                }
            }

            // 2d. Output Projection (wo)
            if self.layers[il].wo.in_scale.is_some() {
                self.layers[il].wo.run_puli_1(
                    self.ws.attn_out.as_ptr(),
                    self.ws.x_rot.as_mut_ptr(),
                    self.ws.proj_out.as_mut_ptr(),
                )?;
            } else {
                let wo_in = if self.layers[il].wo.hadamard {
                    check_cuda(
                        unsafe {
                            mg_fwht512_zero(
                                self.ws.attn_out.as_ptr(),
                                signs512,
                                self.ws.x_rot.as_mut_ptr(),
                                q_dim as i32,
                                self.ws.proj_out.as_mut_ptr(),
                                self.n_embd as i32,
                            )
                        },
                        "mg_wo_fwht",
                    )?;
                    self.ws.x_rot.as_ptr()
                } else {
                    self.ws.attn_out.as_ptr()
                };
                self.layers[il].wo.run(
                    wo_in,
                    self.ws.proj_out.as_mut_ptr(),
                    self.layers[il].wo.hadamard,
                )?;
            }

            // 2e. Sandwich Norm: x += post_attn_norm(proj_out) -> x_norm = pre_ff_norm(x)
            check_cuda(
                unsafe {
                    mg_post_norm_add_next_norm(
                        self.ws.x.as_mut_ptr(),
                        self.ws.proj_out.as_ptr(),
                        self.layers[il].post_attn_norm.as_ptr(),
                        self.layers[il].pre_ff_norm.as_ptr(),
                        self.ws.x_norm.as_mut_ptr(),
                        self.n_embd as i32,
                        self.post_norm_eps,
                        self.rms_eps,
                        1, // pre_ff_norm is centered (1+w)
                    )
                },
                "mg_post_attn_pre_ff",
            )?;

            // 2f..2h. MLP Gate + Up + SwiGLU + Down
            if let Some(ref p) = self.layers[il].puli {
                let gate_ptr = self.ws.ffn_gate_up.as_mut_ptr();
                let up_ptr = unsafe { gate_ptr.add(self.n_ff) };
                p.ffn_gate.run_puli_1(self.ws.x_norm.as_ptr(), self.ws.x_rot.as_mut_ptr(), gate_ptr)?;
                p.ffn_up.run_puli_1(self.ws.x_norm.as_ptr(), self.ws.x_rot.as_mut_ptr(), up_ptr)?;
                let down_sc = self.layers[il].ffn_down.in_scale.as_ref().map_or(ptr::null(), |s| s.as_ptr());
                check_cuda(
                    unsafe {
                        puli_swiglu_scale_fwht512_batch_f32(
                            gate_ptr,
                            up_ptr,
                            down_sc,
                            self.ws.x_rot.as_mut_ptr(),
                            1,
                            self.n_ff as i32,
                        )
                    },
                    "puli_swiglu_1",
                )?;
                self.layers[il].ffn_down.run(
                    self.ws.x_rot.as_ptr(),
                    self.ws.proj_out.as_mut_ptr(),
                    false,
                )?;
            } else {
                let ffn_gate_up = self.layers[il].ffn_gate_up.as_ref().unwrap();
                let ffn_in = if ffn_gate_up.hadamard {
                    check_cuda(
                        unsafe {
                            mg_fwht512_zero(
                                self.ws.x_norm.as_ptr(),
                                signs512,
                                self.ws.x_rot.as_mut_ptr(),
                                self.n_embd as i32,
                                self.ws.ffn_gate_up.as_mut_ptr(),
                                (self.n_ff * 2) as i32,
                            )
                        },
                        "mg_ffn_fwht",
                    )?;
                    self.ws.x_rot.as_ptr()
                } else {
                    self.ws.x_norm.as_ptr()
                };
                ffn_gate_up.run(
                    ffn_in,
                    self.ws.ffn_gate_up.as_mut_ptr(),
                    ffn_gate_up.hadamard,
                )?;

                // 2g. SwiGLU + FWHT-512 + proj_out ゼロクリア完全 1 カーネル融合!
                let ffn_gate_ptr = self.ws.ffn_gate_up.as_ptr();
                let ffn_up_ptr = unsafe { ffn_gate_ptr.add(self.n_ff) };
                let down_in = if self.layers[il].ffn_down.hadamard {
                    check_cuda(
                        unsafe {
                            mg_swiglu_fwht512_zero(
                                ffn_gate_ptr,
                                ffn_up_ptr,
                                signs512,
                                self.ws.x_rot.as_mut_ptr(),
                                self.n_ff as i32,
                                self.ws.proj_out.as_mut_ptr(),
                                self.n_embd as i32,
                            )
                        },
                        "mg_swiglu_fwht",
                    )?;
                    self.ws.x_rot.as_ptr()
                } else {
                    check_cuda(
                        unsafe {
                            qwen35_swiglu(
                                ffn_gate_ptr,
                                ffn_up_ptr,
                                self.ws.x_rot.as_mut_ptr(),
                                self.n_ff as i32,
                            )
                        },
                        "mg_swiglu",
                    )?;
                    self.ws.x_rot.as_ptr()
                };

                // 2h. MLP Down (T-MAC 3値!)
                self.layers[il].ffn_down.run(
                    down_in,
                    self.ws.proj_out.as_mut_ptr(),
                    self.layers[il].ffn_down.hadamard,
                )?;
            }

            // 2i. Sandwich Norm: x += post_ff_norm(proj_out) -> next input_norm (or final plain norm!)
            let (next_w, next_is_centered) = if il + 1 < self.n_layer {
                (self.layers[il + 1].input_norm.as_ptr(), 1)
            } else {
                (self.final_norm.as_ptr(), 0) // 最終 self.norm は w そのまま (+1 なし!)
            };
            check_cuda(
                unsafe {
                    mg_post_norm_add_next_norm(
                        self.ws.x.as_mut_ptr(),
                        self.ws.proj_out.as_ptr(),
                        self.layers[il].post_ff_norm.as_ptr(),
                        next_w,
                        self.ws.x_norm.as_mut_ptr(),
                        self.n_embd as i32,
                        self.post_norm_eps,
                        self.rms_eps,
                        next_is_centered,
                    )
                },
                "mg_post_ff_next",
            )?;
        }

        // 3. LM Head (Q8_0 or Puli Q4_1+FWHT) + output_multiplier + tanh softcap + GPU Argmax
        if include_lm_head {
            self.lm_head.run_puli_1(
                self.ws.x_norm.as_ptr(),
                self.ws.x_rot.as_mut_ptr(),
                self.ws.logits.as_mut_ptr(),
            )?;
            check_cuda(
                unsafe {
                    mg_logit_softcap(
                        self.ws.logits.as_mut_ptr(),
                        self.n_vocab as i32,
                        self.output_multiplier,
                        self.final_logit_softcapping,
                    )
                },
                "mg_logit_softcap",
            )?;
            check_cuda(
                unsafe {
                    qwen35_argmax(
                        self.ws.logits.as_ptr(),
                        self.n_vocab as i32,
                        self.ws.argmax_idx.as_mut_ptr(),
                    )
                },
                "mg_argmax",
            )?;
        }
        Ok(())
    }

    pub fn forward_token(&mut self, token_id: u32, pos: usize) -> Result<u32, String> {
        if pos >= self.max_ctx {
            return Err(format!("pos {} >= max_ctx {}", pos, self.max_ctx));
        }
        check_cuda(
            unsafe {
                mg_set_tok_pos(
                    self.ws.d_token_id.as_mut_ptr(),
                    self.ws.d_pos.as_mut_ptr(),
                    token_id as i32,
                    pos as i32,
                )
            },
            "mg_set_tok_pos",
        )?;

        if self.use_graph {
            if self.graph_exec.is_null() {
                cuda_sync()?;
                check_cuda(unsafe { swar_graph_begin_capture() }, "mg_graph_begin")?;
                self.enqueue_gpu_forward(true)?;
                let mut exec: *mut c_void = ptr::null_mut();
                check_cuda(unsafe { swar_graph_end_capture(&mut exec) }, "mg_graph_end")?;
                self.graph_exec = exec;
            }
            check_cuda(unsafe { swar_graph_launch(self.graph_exec) }, "mg_graph_launch")?;
        } else {
            self.enqueue_gpu_forward(true)?;
        }

        let mut next_tok = [0i32; 1];
        self.ws.argmax_idx.copy_to_host_async(&mut next_tok)?;
        cuda_sync()?;
        Ok(next_tok[0] as u32)
    }

    pub fn forward_prefill(&mut self, tokens: &[u32], start_pos: usize) -> Result<u32, String> {
        if tokens.is_empty() {
            return Err("empty prefill tokens".to_string());
        }
        let last_idx = tokens.len() - 1;
        if start_pos + last_idx >= self.max_ctx {
            return Err(format!("pos {} >= max_ctx {}", start_pos + last_idx, self.max_ctx));
        }

        let disable_chunked = std::env::var("MG_DISABLE_CHUNKED_PREFILL")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);

        // DFlash-2 有効時は常に Chunked Prefill を経由して Context KV を同期する
        // それ以外は B >= 8 で P100 倍速 FP16 Chunked HGEMM Prefill を使用 (~10x 高速化!)
        if self.dflash2.is_some() || (tokens.len() >= 8 && !disable_chunked) {
            return self.forward_prefill_chunked(tokens, start_pos);
        }

        // 短プロンプト (B < 8): No-LM-Head CUDA Graph で高速処理
        if last_idx > 0 {
            if self.use_graph && self.graph_exec_prefill.is_null() {
                cuda_sync()?;
                check_cuda(unsafe { swar_graph_begin_capture() }, "mg_pf_graph_begin")?;
                self.enqueue_gpu_forward(false)?;
                let mut exec: *mut c_void = ptr::null_mut();
                check_cuda(unsafe { swar_graph_end_capture(&mut exec) }, "mg_pf_graph_end")?;
                self.graph_exec_prefill = exec;
            }
            for (i, &tok) in tokens[..last_idx].iter().enumerate() {
                check_cuda(
                    unsafe {
                        mg_set_tok_pos(
                            self.ws.d_token_id.as_mut_ptr(),
                            self.ws.d_pos.as_mut_ptr(),
                            tok as i32,
                            (start_pos + i) as i32,
                        )
                    },
                    "mg_pf_set_tok_pos",
                )?;
                if self.use_graph {
                    check_cuda(
                        unsafe { swar_graph_launch(self.graph_exec_prefill) },
                        "mg_pf_graph_launch",
                    )?;
                } else {
                    self.enqueue_gpu_forward(false)?;
                }
            }
        }
        self.forward_token(tokens[last_idx], start_pos + last_idx)
    }

    fn forward_prefill_chunked(&mut self, tokens: &[u32], start_pos: usize) -> Result<u32, String> {
        let has_df2 = self.dflash2.is_some();
        let chunk_b: usize = if has_df2 { 128 } else { 256 };
        const MAX_TILE_M: usize = 2048;
        let fp32_down = std::env::var("MG_PREFILL_FP32_DOWN")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);

        let q_dim = self.n_head * self.head_dim;
        let kv_dim = self.n_head_kv * self.head_dim;
        let num_aux_taps = self.dflash2.as_ref().map_or(0, |d| d.target_layer_ids.len());
        if self.pf_ws.is_none() {
            self.pf_ws = Some(MgPrefillWorkspace::alloc(
                chunk_b,
                MAX_TILE_M,
                self.n_embd,
                self.n_ff,
                q_dim,
                kv_dim,
                num_aux_taps,
            )?);
        }

        let signs512 = self
            .hadamard_signs
            .get(&512)
            .map_or(ptr::null(), |b| b.as_ptr());

        let pf = self.pf_ws.as_ref().unwrap();
        let mut tok_i32_buf = vec![0i32; pf.b_max];
        let mut offset = 0usize;

        while offset < tokens.len() {
            let b = (tokens.len() - offset).min(pf.b_max);
            let cur_pos = start_pos + offset;
            let is_last = offset + b == tokens.len();

            for i in 0..b {
                tok_i32_buf[i] = tokens[offset + i] as i32;
            }
            pf.d_tokens.copy_from_host(&tok_i32_buf)?;

            // 1. Batch Embedding (Q4_0 or Puli Q4_1+FWHT+in_scale) + Weightless RMSNorm -> pf.x [B, n_embd]
            self.embd.lookup_batch(
                pf.d_tokens.as_ptr(),
                pf.x.as_mut_ptr(),
                b,
                self.n_embd,
                self.rms_eps,
            )?;

            // Layer 0 input_layernorm -> pf.x_norm [B, n_embd]
            check_cuda(
                unsafe {
                    mg_centered_rms_norm_batch(
                        pf.x.as_ptr(),
                        self.layers[0].input_norm.as_ptr(),
                        pf.x_norm.as_mut_ptr(),
                        b as i32,
                        self.n_embd as i32,
                        self.rms_eps,
                    )
                },
                "mg_pf_norm0",
            )?;

            let qkvg_stride = q_dim * 2 + kv_dim * 2;

            // 2. 52 Decoder Layers (Chunked HGEMM + Batch Causal Sliding/Full Attention)
            for il in 0..self.n_layer {
                let layer = &self.layers[il];

                // 2a. QKV + Gate
                if let Some(ref p) = layer.puli {
                    p.wq.run_puli_prefill(pf.x_norm.as_ptr(), pf.x_f16.as_mut_ptr(), pf.w_f16_tmp.as_mut_ptr(), pf.y_f16_tmp.as_mut_ptr(), pf.attn_out.as_mut_ptr(), b, pf.max_tile_m, false)?;
                    check_cuda(unsafe { puli_pack_strided_f32(pf.attn_out.as_ptr(), pf.qkvg.as_mut_ptr(), b as i32, q_dim as i32, 0, qkvg_stride as i32) }, "puli_pf_pack_q")?;
                    p.wk.run_puli_prefill(pf.x_norm.as_ptr(), pf.x_f16.as_mut_ptr(), pf.w_f16_tmp.as_mut_ptr(), pf.y_f16_tmp.as_mut_ptr(), pf.attn_out.as_mut_ptr(), b, pf.max_tile_m, false)?;
                    check_cuda(unsafe { puli_pack_strided_f32(pf.attn_out.as_ptr(), pf.qkvg.as_mut_ptr(), b as i32, kv_dim as i32, q_dim as i32, qkvg_stride as i32) }, "puli_pf_pack_k")?;
                    p.wv.run_puli_prefill(pf.x_norm.as_ptr(), pf.x_f16.as_mut_ptr(), pf.w_f16_tmp.as_mut_ptr(), pf.y_f16_tmp.as_mut_ptr(), pf.attn_out.as_mut_ptr(), b, pf.max_tile_m, false)?;
                    check_cuda(unsafe { puli_pack_strided_f32(pf.attn_out.as_ptr(), pf.qkvg.as_mut_ptr(), b as i32, kv_dim as i32, (q_dim + kv_dim) as i32, qkvg_stride as i32) }, "puli_pf_pack_v")?;
                    p.wgate.run_puli_prefill(pf.x_norm.as_ptr(), pf.x_f16.as_mut_ptr(), pf.w_f16_tmp.as_mut_ptr(), pf.y_f16_tmp.as_mut_ptr(), pf.attn_out.as_mut_ptr(), b, pf.max_tile_m, false)?;
                    check_cuda(unsafe { puli_pack_strided_f32(pf.attn_out.as_ptr(), pf.qkvg.as_mut_ptr(), b as i32, q_dim as i32, (q_dim + 2 * kv_dim) as i32, qkvg_stride as i32) }, "puli_pf_pack_g")?;
                } else {
                    let wqkv_gate = layer.wqkv_gate.as_ref().unwrap();
                    if wqkv_gate.hadamard {
                        check_cuda(
                            unsafe {
                                mg_fwht512_to_f16_batch(
                                    pf.x_norm.as_ptr(),
                                    signs512,
                                    pf.x_f16.as_mut_ptr(),
                                    b as i32,
                                    self.n_embd as i32,
                                )
                            },
                            "mg_pf_qkv_fwht",
                        )?;
                    } else {
                        check_cuda(
                            unsafe {
                                prefill_f32_to_f16_batch(
                                    pf.x_norm.as_ptr(),
                                    pf.x_f16.as_mut_ptr(),
                                    b as i32,
                                    self.n_embd as i32,
                                )
                            },
                            "mg_pf_qkv_f16",
                        )?;
                    }
                    wqkv_gate.run_batch_gemm(
                        pf.x_f16.as_ptr(),
                        pf.qkvg.as_mut_ptr(),
                        pf.w_f16_tmp.as_mut_ptr(),
                        pf.y_f16_tmp.as_mut_ptr(),
                        b,
                        pf.max_tile_m,
                        false,
                    )?;
                }

                // 2b..2c. QK-Norm + Sliding-Only RoPE + KV Cache write + Batch Causal FlashAttention
                let layer_kv_cap = layer.kv_cap;
                let layer_is_full = layer.is_full;
                match &layer.kv_cache {
                    MgKvCache::F16 { k, v } => {
                        check_cuda(
                            unsafe {
                                mg_qk_norm_rope_kv_write_batch(
                                    pf.qkvg.as_ptr(),
                                    pf.q_cur.as_mut_ptr(),
                                    k.as_mut_ptr(),
                                    v.as_mut_ptr(),
                                    b as i32,
                                    self.n_head as i32,
                                    self.n_head_kv as i32,
                                    self.head_dim as i32,
                                    layer_kv_cap as i32,
                                    if layer_is_full { 1 } else { 0 },
                                    cur_pos as i32,
                                    self.rope_theta,
                                    self.rms_eps,
                                    self.qk_scale_factor,
                                )
                            },
                            "mg_pf_qk_rope",
                        )?;
                        check_cuda(
                            unsafe {
                                mg_attn_prefill_gated_batch(
                                    pf.q_cur.as_ptr(),
                                    pf.qkvg.as_ptr(),
                                    k.as_ptr(),
                                    v.as_ptr(),
                                    pf.attn_out.as_mut_ptr(),
                                    b as i32,
                                    self.n_head as i32,
                                    self.n_head_kv as i32,
                                    layer_kv_cap as i32,
                                    if layer_is_full { 1 } else { 0 },
                                    cur_pos as i32,
                                )
                            },
                            "mg_pf_attn",
                        )?;
                    }
                    MgKvCache::Q4Full { k_q4, k_s, v_q4, v_s } => {
                        check_cuda(
                            unsafe {
                                mg_qk_norm_kv_write_q4_full_batch(
                                    pf.qkvg.as_ptr(),
                                    pf.q_cur.as_mut_ptr(),
                                    k_q4.as_mut_ptr(),
                                    k_s.as_mut_ptr(),
                                    v_q4.as_mut_ptr(),
                                    v_s.as_mut_ptr(),
                                    b as i32,
                                    self.n_head as i32,
                                    self.n_head_kv as i32,
                                    self.head_dim as i32,
                                    layer_kv_cap as i32,
                                    cur_pos as i32,
                                    self.rms_eps,
                                    self.qk_scale_factor,
                                )
                            },
                            "mg_pf_qk_q4",
                        )?;
                        check_cuda(
                            unsafe {
                                mg_attn_prefill_q4_full_batch(
                                    pf.q_cur.as_ptr(),
                                    pf.qkvg.as_ptr(),
                                    k_q4.as_ptr(),
                                    k_s.as_ptr(),
                                    v_q4.as_ptr(),
                                    v_s.as_ptr(),
                                    pf.attn_out.as_mut_ptr(),
                                    b as i32,
                                    self.n_head as i32,
                                    self.n_head_kv as i32,
                                    layer_kv_cap as i32,
                                    cur_pos as i32,
                                )
                            },
                            "mg_pf_attn_q4",
                        )?;
                    }
                }

                // 2d. Output Projection (wo)
                if layer.wo.in_scale.is_some() {
                    layer.wo.run_puli_prefill(
                        pf.attn_out.as_ptr(),
                        pf.x_f16.as_mut_ptr(),
                        pf.w_f16_tmp.as_mut_ptr(),
                        pf.y_f16_tmp.as_mut_ptr(),
                        pf.proj_out.as_mut_ptr(),
                        b,
                        pf.max_tile_m,
                        false,
                    )?;
                } else {
                    if layer.wo.hadamard {
                        check_cuda(
                            unsafe {
                                mg_fwht512_to_f16_batch(
                                    pf.attn_out.as_ptr(),
                                    signs512,
                                    pf.x_f16.as_mut_ptr(),
                                    b as i32,
                                    q_dim as i32,
                                )
                            },
                            "mg_pf_wo_fwht",
                        )?;
                    } else {
                        check_cuda(
                            unsafe {
                                prefill_f32_to_f16_batch(
                                    pf.attn_out.as_ptr(),
                                    pf.x_f16.as_mut_ptr(),
                                    b as i32,
                                    q_dim as i32,
                                )
                            },
                            "mg_pf_wo_f16",
                        )?;
                    }
                    layer.wo.run_batch_gemm(
                        pf.x_f16.as_ptr(),
                        pf.proj_out.as_mut_ptr(),
                        pf.w_f16_tmp.as_mut_ptr(),
                        pf.y_f16_tmp.as_mut_ptr(),
                        b,
                        pf.max_tile_m,
                        false,
                    )?;
                }

                // 2e. Sandwich Norm: x += post_attn_norm(proj_out) -> pre_ff_norm
                check_cuda(
                    unsafe {
                        mg_post_norm_add_next_norm_batch(
                            pf.x.as_mut_ptr(),
                            pf.proj_out.as_ptr(),
                            layer.post_attn_norm.as_ptr(),
                            layer.pre_ff_norm.as_ptr(),
                            pf.x_norm.as_mut_ptr(),
                            b as i32,
                            self.n_embd as i32,
                            self.post_norm_eps,
                            self.rms_eps,
                            1,
                        )
                    },
                    "mg_pf_post_attn",
                )?;

                // 2f..2h. MLP Gate + Up + SwiGLU + Down
                if let Some(ref p) = layer.puli {
                    let gate_ptr = pf.ffn_gate_up.as_mut_ptr();
                    let up_ptr = unsafe { gate_ptr.add(b * self.n_ff) };
                    p.ffn_gate.run_puli_prefill(pf.x_norm.as_ptr(), pf.x_f16.as_mut_ptr(), pf.w_f16_tmp.as_mut_ptr(), pf.y_f16_tmp.as_mut_ptr(), gate_ptr, b, pf.max_tile_m, false)?;
                    p.ffn_up.run_puli_prefill(pf.x_norm.as_ptr(), pf.x_f16.as_mut_ptr(), pf.w_f16_tmp.as_mut_ptr(), pf.y_f16_tmp.as_mut_ptr(), up_ptr, b, pf.max_tile_m, false)?;
                    let down_sc = layer.ffn_down.in_scale.as_ref().map_or(ptr::null(), |s| s.as_ptr());
                    check_cuda(
                        unsafe {
                            puli_swiglu_scale_fwht512_to_f16_batch(
                                gate_ptr,
                                up_ptr,
                                down_sc,
                                pf.x_f16.as_mut_ptr(),
                                b as i32,
                                self.n_ff as i32,
                            )
                        },
                        "puli_pf_swiglu",
                    )?;
                    layer.ffn_down.run_batch_gemm(
                        pf.x_f16.as_ptr(),
                        pf.proj_out.as_mut_ptr(),
                        pf.w_f16_tmp.as_mut_ptr(),
                        pf.y_f16_tmp.as_mut_ptr(),
                        b,
                        pf.max_tile_m,
                        fp32_down,
                    )?;
                } else {
                    let ffn_gate_up = layer.ffn_gate_up.as_ref().unwrap();
                    if ffn_gate_up.hadamard {
                        check_cuda(
                            unsafe {
                                mg_fwht512_to_f16_batch(
                                    pf.x_norm.as_ptr(),
                                    signs512,
                                    pf.x_f16.as_mut_ptr(),
                                    b as i32,
                                    self.n_embd as i32,
                                )
                            },
                            "mg_pf_ffn_fwht",
                        )?;
                    } else {
                        check_cuda(
                            unsafe {
                                prefill_f32_to_f16_batch(
                                    pf.x_norm.as_ptr(),
                                    pf.x_f16.as_mut_ptr(),
                                    b as i32,
                                    self.n_embd as i32,
                                )
                            },
                            "mg_pf_ffn_f16",
                        )?;
                    }
                    ffn_gate_up.run_batch_gemm(
                        pf.x_f16.as_ptr(),
                        pf.ffn_gate_up.as_mut_ptr(),
                        pf.w_f16_tmp.as_mut_ptr(),
                        pf.y_f16_tmp.as_mut_ptr(),
                        b,
                        pf.max_tile_m,
                        false,
                    )?;

                    // 2g. SwiGLU (+ FWHT-512 for ternary layers) -> FP16
                    check_cuda(
                        unsafe {
                            mg_swiglu_to_f16_batch(
                                pf.ffn_gate_up.as_ptr(),
                                signs512,
                                pf.x_f16.as_mut_ptr(),
                                b as i32,
                                self.n_ff as i32,
                                if layer.ffn_down.hadamard { 1 } else { 0 },
                            )
                        },
                        "mg_pf_swiglu",
                    )?;

                    // 2h. MLP Down (P100 倍速 FP16 cublasHgemm 18.7 TFLOPS! 必要に応じ MG_PREFILL_FP32_DOWN=1 可)
                    layer.ffn_down.run_batch_gemm(
                        pf.x_f16.as_ptr(),
                        pf.proj_out.as_mut_ptr(),
                        pf.w_f16_tmp.as_mut_ptr(),
                        pf.y_f16_tmp.as_mut_ptr(),
                        b,
                        pf.max_tile_m,
                        fp32_down,
                    )?;
                }

                // 2i. Sandwich Norm: x += post_ff_norm(proj_out) -> next input_norm / final plain norm
                let (next_w, next_is_centered) = if il + 1 < self.n_layer {
                    (self.layers[il + 1].input_norm.as_ptr(), 1)
                } else {
                    (self.final_norm.as_ptr(), 0)
                };
                check_cuda(
                    unsafe {
                        mg_post_norm_add_next_norm_batch(
                            pf.x.as_mut_ptr(),
                            pf.proj_out.as_ptr(),
                            layer.post_ff_norm.as_ptr(),
                            next_w,
                            pf.x_norm.as_mut_ptr(),
                            b as i32,
                            self.n_embd as i32,
                            self.post_norm_eps,
                            self.rms_eps,
                            next_is_centered,
                        )
                    },
                    "mg_pf_post_ff",
                )?;

                if let (Some(ref df), Some(ref aux_f16)) = (&self.dflash2, &pf.aux_f16) {
                    if let Some(slot_idx) = df.target_layer_ids.iter().position(|&id| id == il + 1) {
                        check_cuda(
                            unsafe {
                                mg_extract_aux_to_f16(
                                    pf.x.as_ptr(),
                                    aux_f16.as_mut_ptr(),
                                    b as i32,
                                    self.n_embd as i32,
                                    slot_idx as i32,
                                    df.target_layer_ids.len() as i32,
                                    1.0f32, // Prefill HGEMM 用 (unscaled)
                                )
                            },
                            "mg_pf_extract_aux",
                        )?;
                    }
                }
            }

            // DFlash-2 Context KV をチャンクごとに同期書き込み!
            if let (Some(ref mut df), Some(ref aux_f16)) = (&mut self.dflash2, &pf.aux_f16) {
                df.ingest_context_prefill(
                    aux_f16.as_ptr(),
                    pf.x_f16.as_mut_ptr(),
                    pf.w_f16_tmp.as_mut_ptr(),
                    pf.y_f16_tmp.as_mut_ptr(),
                    pf.max_tile_m,
                    b,
                    cur_pos,
                )?;
            }

            if is_last {
                // 最終トークンのみ LM Head + softcap + argmax
                let last_x_norm = unsafe { pf.x_norm.as_ptr().add((b - 1) * self.n_embd) };
                self.lm_head.run_puli_1(
                    last_x_norm,
                    self.ws.x_rot.as_mut_ptr(),
                    self.ws.logits.as_mut_ptr(),
                )?;
                check_cuda(
                    unsafe {
                        mg_logit_softcap(
                            self.ws.logits.as_mut_ptr(),
                            self.n_vocab as i32,
                            self.output_multiplier,
                            self.final_logit_softcapping,
                        )
                    },
                    "mg_pf_softcap",
                )?;
                check_cuda(
                    unsafe {
                        qwen35_argmax(
                            self.ws.logits.as_ptr(),
                            self.n_vocab as i32,
                            self.ws.argmax_idx.as_mut_ptr(),
                        )
                    },
                    "mg_pf_argmax",
                )?;
            }

            offset += b;
        }

        let mut next_tok = [0i32; 1];
        self.ws.argmax_idx.copy_to_host_async(&mut next_tok)?;
        cuda_sync()?;
        Ok(next_tok[0] as u32)
    }

    pub fn copy_last_logits(&self, out: &mut Vec<f32>) -> Result<(), String> {
        out.resize(self.n_vocab, 0.0);
        self.ws.logits.copy_to_host_async(out.as_mut_slice())?;
        cuda_sync()?;
        Ok(())
    }

    pub fn reset_cache(&mut self) -> Result<(), String> {
        // KV キャッシュは pos に応じて上書き参照されるため、pos=0 から再開始するだけで安全にリセット可能
        Ok(())
    }

    /// ターゲット SWA と DFlash-2 SWA のうち安全側の有効窓幅を返す
    pub fn effective_swa_window(&self) -> usize {
        let mut w = self.sliding_window;
        if let Some(ref df) = self.dflash2 {
            w = w.min(df.sliding_window);
        }
        w
    }

    /// 現時点の SWA 39層 + DFlash-2 5層リングバッファをホスト RAM へスナップショット保存 (~118 MiB, 追加 VRAM 0 MiB)
    pub fn save_swa_checkpoint(&self, tokens: &[u32]) -> Result<MgSwaCheckpoint, String> {
        let mut swa_k = Vec::new();
        let mut swa_v = Vec::new();
        for layer in &self.layers {
            if !layer.is_full {
                if let MgKvCache::F16 { k, v } = &layer.kv_cache {
                    let mut hk = vec![0u16; k.len()];
                    let mut hv = vec![0u16; v.len()];
                    k.copy_to_host(&mut hk)?;
                    v.copy_to_host(&mut hv)?;
                    swa_k.push(hk);
                    swa_v.push(hv);
                }
            }
        }
        let mut df2_k = Vec::new();
        let mut df2_v = Vec::new();
        if let Some(ref df) = self.dflash2 {
            for layer in &df.layers {
                let mut hk = vec![0u16; layer.k_cache.len()];
                let mut hv = vec![0u16; layer.v_cache.len()];
                layer.k_cache.copy_to_host(&mut hk)?;
                layer.v_cache.copy_to_host(&mut hv)?;
                df2_k.push(hk);
                df2_v.push(hv);
            }
        }
        Ok(MgSwaCheckpoint {
            tokens: tokens.to_vec(),
            swa_k,
            swa_v,
            df2_k,
            df2_v,
        })
    }

    /// ホスト RAM の SWA + DFlash-2 チェックポイントを GPU へ高速復元 (~10 ms)
    pub fn restore_swa_checkpoint(&mut self, ckpt: &MgSwaCheckpoint) -> Result<(), String> {
        let mut si = 0usize;
        for layer in &mut self.layers {
            if !layer.is_full {
                if let MgKvCache::F16 { k, v } = &mut layer.kv_cache {
                    if si >= ckpt.swa_k.len() {
                        return Err("swa checkpoint layer count mismatch".to_string());
                    }
                    k.copy_from_host(&ckpt.swa_k[si])?;
                    v.copy_from_host(&ckpt.swa_v[si])?;
                    si += 1;
                }
            }
        }
        if let Some(ref mut df) = self.dflash2 {
            if ckpt.df2_k.len() != df.layers.len() {
                return Err("dflash2 checkpoint layer count mismatch".to_string());
            }
            for (li, layer) in df.layers.iter_mut().enumerate() {
                layer.k_cache.copy_from_host(&ckpt.df2_k[li])?;
                layer.v_cache.copy_from_host(&ckpt.df2_v[li])?;
            }
        }
        Ok(())
    }
}
