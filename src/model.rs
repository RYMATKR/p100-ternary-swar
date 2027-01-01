use crate::ffi::*;
use crate::gguf::{GgufFile, PackedGroup128Weight, PackedTmacGroup128Weight};
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::ptr;
use std::time::Instant;

enum GpuWeightKind {
    ModeB {
        w_packed: DeviceBuffer<u32>,
    },
    Tmac {
        b0_15: DeviceBuffer<u32>,
        b16_23: DeviceBuffer<u32>,
        b24_25_sc: DeviceBuffer<u32>, // 下位16b=b24_25, 上位16b=FP16 scale (3-LDG 統合!)
    },
}

struct GpuLinear {
    m: usize,
    k: usize,
    kind: GpuWeightKind,
    w_scales: DeviceBuffer<u16>, // FP16
    hadamard: bool,
}

impl GpuLinear {
    fn load(gguf: &GgufFile, name: &str, hadamard_set: &HashSet<String>, planes: u32) -> Result<Self, String> {
        Self::load_concat(gguf, &[name], hadamard_set, planes)
    }

    fn load_concat(gguf: &GgufFile, names: &[&str], hadamard_set: &HashSet<String>, planes: u32) -> Result<Self, String> {
        if planes == 3 {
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
            let w_scales = DeviceBuffer::alloc(1)?; // b24_25_sc に統合済み
            Ok(Self {
                m: packed.m,
                k: packed.k,
                kind: GpuWeightKind::Tmac { b0_15, b16_23, b24_25_sc },
                w_scales,
                hadamard: hadamard_set.contains(names[0]),
            })
        } else {
            let packed = PackedGroup128Weight::from_gguf_pq2_0_concat(gguf, names)?;
            let w_packed = DeviceBuffer::from_slice(&packed.w_packed)?;
            let w_scales = DeviceBuffer::from_slice(&packed.scales)?;
            Ok(Self {
                m: packed.m,
                k: packed.k,
                kind: GpuWeightKind::ModeB { w_packed },
                w_scales,
                hadamard: hadamard_set.contains(names[0]),
            })
        }
    }
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let frac = bits & 0x007f_ffff;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (frac | 0x0080_0000) >> (1 - exp);
        return sign | ((m + 0x1000) >> 13) as u16;
    } else if exp >= 31 {
        return sign | 0x7c00;
    }
    let rounded = frac + 0x1000;
    if (rounded & 0x0080_0000) != 0 {
        sign | (((exp + 1) as u16) << 10)
    } else {
        sign | ((exp as u16) << 10) | ((rounded >> 13) as u16)
    }
}

enum AttnLayer {
    Gdn {
        wqkv_z: GpuLinear,            // 水平融合: attn_qkv (10240) + attn_gate (6144) = 16384
        ssm_out: GpuLinear,
        ssm_beta_alpha: DeviceBuffer<u16>, // 水平融合 FP16: beta (48) + alpha (48) = [96, 5120]
        ssm_conv1d: DeviceBuffer<f32>,// [10240, 4]
        ssm_dt_bias: DeviceBuffer<f32>,// [48]
        ssm_a: DeviceBuffer<f32>,     // [48]
        ssm_norm: DeviceBuffer<f32>,  // [128]
        // ランタイム状態
        conv_state: DeviceBuffer<f32>,// [4, 10240]
        ssm_state: DeviceBuffer<u16>, // [48, 128, 128] FP16 (帯域半減!)
    },
    Full {
        wqkv_full: GpuLinear,         // 水平融合: wq (12288) + wk (1024) + wv (1024) = 14336
        wo: GpuLinear,
        q_norm: DeviceBuffer<f32>, // [256]
        k_norm: DeviceBuffer<f32>, // [256]
        // KV キャッシュ (Head-Major Q4_0 + 32要素FP16スケール: CTX 256K = 4.83 GB、帯域さらに半減!)
        k_cache: DeviceBuffer<u32>,    // [4, max_ctx, 32] (8 x 4-bit packed per uint32)
        v_cache: DeviceBuffer<u32>,    // [4, max_ctx, 32]
        k_scales: DeviceBuffer<u16>,   // [4, max_ctx, 8] FP16
        v_scales: DeviceBuffer<u16>,   // [4, max_ctx, 8] FP16
        // Quest Page-Level Min/Max インデックス (page_size=128: CTX 256K = 134 MB!)
        k_page_min: DeviceBuffer<u16>, // [4, max_pages, 256] FP16
        k_page_max: DeviceBuffer<u16>, // [4, max_pages, 256] FP16
    },
}

struct Layer {
    attn_norm: DeviceBuffer<f32>,
    post_norm: DeviceBuffer<f32>,
    attn: AttnLayer,
    ffn_gate_up: GpuLinear,           // 水平融合: ffn_gate (17408) + ffn_up (17408) = 34816
    ffn_down: GpuLinear,
}

struct Workspace {
    #[allow(dead_code)]
    x_in: DeviceBuffer<f32>,      // [n_embd] ホストからの入力 Embedding (互換用)
    d_token_id: DeviceBuffer<i32>,// [1] 現在トークン ID (GPU 完結 Embedding 用)
    d_pos: DeviceBuffer<i32>,     // [1] 現在トークン位置 (CUDA Graph 対応)
    x: DeviceBuffer<f32>,         // [n_embd]
    x_norm: DeviceBuffer<f32>,    // [n_embd]
    x_perm: DeviceBuffer<f32>,    // [6144]
    // 量子化済み入力バッファ (max_dim = 17408)
    q_hi_pos: DeviceBuffer<u32>,
    q_hi_neg: DeviceBuffer<u32>,
    q_lo_pos: DeviceBuffer<u32>,
    q_lo_neg: DeviceBuffer<u32>,
    alpha_x: DeviceBuffer<f32>,   // [max_dim / 128]
    x_f16: DeviceBuffer<u16>,     // [max_dim] (P100 ネイティブ half2 モード用)
    x_f32_rot: DeviceBuffer<f32>, // [max_dim] (T-MAC LUT FP32 モード用)
    tmac_src_ptr: *const f32,     // 現在の T-MAC 入力ポインタ
    tmac_zeroed: bool,            // 直前 Hadamard で出力先をゼロクリア済みか
    // Attention / GDN 一時バッファ
    qkv_z_buf: DeviceBuffer<f32>, // [10240 + 6144 = 16384] (前半 qkv_mixed, 後半 z_gate)
    conv_out: DeviceBuffer<f32>,  // [10240]
    beta_alpha_raw: DeviceBuffer<f32>, // [48 + 48 = 96] (前半 beta, 後半 alpha)
    gdn_out: DeviceBuffer<f32>,   // [6144]
    qkv_full_buf: DeviceBuffer<f32>, // [12288 + 1024 + 1024 = 14336]
    q_cur: DeviceBuffer<f32>,     // [6144]
    q_gate: DeviceBuffer<f32>,    // [6144]
    attn_out: DeviceBuffer<f32>,  // [6144]
    proj_out: DeviceBuffer<f32>,  // [5120]
    // FFN 一時バッファ
    ffn_gate_up_buf: DeviceBuffer<f32>, // [17408 * 2 = 34816] (前半 gate, 後半 up)
    ffn_act: DeviceBuffer<f32>,         // [17408]
    // Output logits & argmax
    logits: DeviceBuffer<f32>,    // [n_vocab]
    argmax_idx: DeviceBuffer<i32>,// [1]
}

/// Speculative Decoding (Batch-B Verify, B <= 4) 専用オンデマンドバッファ (~100 MB, 通常時は未確保!)
struct SpecWorkspace {
    tok_ids: DeviceBuffer<i32>,       // [4]
    x_batch: DeviceBuffer<f32>,       // [4, n_embd]
    x_norm: DeviceBuffer<f32>,        // [4, n_embd]
    x_rot: DeviceBuffer<f32>,         // [4, max_x_dim]
    y_f32: DeviceBuffer<f32>,         // [4, max_y_dim]
    proj_out: DeviceBuffer<f32>,      // [4, n_embd]
    conv_out: DeviceBuffer<f32>,      // [4, conv_dim]
    beta_alpha: DeviceBuffer<f32>,    // [4, 2 * ssm_dt_rank]
    attn_mid: DeviceBuffer<f32>,      // [4, 6144]
    q_batch: DeviceBuffer<f32>,       // [4, 6144]
    gate_batch: DeviceBuffer<f32>,    // [4, 6144]
    logits_batch: DeviceBuffer<f32>,  // [4, n_vocab]
    argmax_batch: DeviceBuffer<i32>,  // [4]
    // 48 層 GDN ロールバック用スナップショット (83 MB) + 再コミット用入力保存 (12.6 MB)
    gdn_conv_snap: Vec<DeviceBuffer<f32>>, // 48 x [4 * conv_dim]
    gdn_ssm_snap: Vec<DeviceBuffer<u16>>,  // 48 x [48 * 128 * 128]
    gdn_saved_qkv: Vec<DeviceBuffer<f32>>, // 48 x [4 * qkv_z_dim]
    gdn_saved_ba: Vec<DeviceBuffer<f32>>,  // 48 x [4 * 2 * ssm_dt_rank]
}

/// Bottleneck EAGLE Draft Head (24.6M params, FP16 49.2 MB)
struct EagleHead {
    d_model: usize,
    d_draft: usize,
    n_head: usize,
    n_kv: usize,
    #[allow(dead_code)]
    head_dim: usize,
    n_ff: usize,
    max_ctx: usize,
    w_h: DeviceBuffer<u16>,
    w_e: DeviceBuffer<u16>,
    attn_norm: DeviceBuffer<f32>,
    wq: DeviceBuffer<u16>,
    wk: DeviceBuffer<u16>,
    wv: DeviceBuffer<u16>,
    wo: DeviceBuffer<u16>,
    post_norm: DeviceBuffer<f32>,
    w_gate: DeviceBuffer<u16>,
    w_up_ff: DeviceBuffer<u16>,
    w_down: DeviceBuffer<u16>,
    out_norm: DeviceBuffer<f32>,
    w_out: DeviceBuffer<u16>,
    // EAGLE 専用 KV キャッシュ & 一時ワークスペース (~5 MB)
    k_cache: DeviceBuffer<u16>,
    v_cache: DeviceBuffer<u16>,
    d_e_tmp: DeviceBuffer<f32>,
    d_x: DeviceBuffer<f32>,
    d_xn: DeviceBuffer<f32>,
    d_q: DeviceBuffer<f32>,
    d_k: DeviceBuffer<f32>,
    d_v: DeviceBuffer<f32>,
    d_attn_out: DeviceBuffer<f32>,
    d_ff_gate: DeviceBuffer<f32>,
    d_ff_up: DeviceBuffer<f32>,
    d_h_cur: DeviceBuffer<f32>,
    d_h_out: DeviceBuffer<f32>,
    d_prob: DeviceBuffer<f32>,
}

/// Qwen3.5 48層 GDN 状態 (conv_state + ssm_state) のホスト RAM チェックポイント (~80 MiB, 追加 VRAM 0 MiB)
pub struct Qwen35GdnCheckpoint {
    pub tokens: Vec<u32>,
    conv_states: Vec<Vec<f32>>,
    ssm_states: Vec<Vec<u16>>,
}

pub struct Qwen35Engine {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_vocab: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub rope_freq_base: f32,
    pub rms_eps: f32,
    pub ssm_n_group: usize,
    pub ssm_dt_rank: usize,
    pub ssm_d_state: usize,
    pub max_ctx: usize,
    pub planes: u32, // 1 = 3bit, 2 = 5.6bit (基数7 2プレーン)

    #[allow(dead_code)]
    gguf: GgufFile,
    token_embd_raw: DeviceBuffer<u8>, // VRAM 常駐 PQ2_0 Embedding (338 MB)
    hadamard_signs: HashMap<usize, DeviceBuffer<f32>>,
    embd_inv_hadamard: bool,
    layers: Vec<Layer>,
    output_norm: DeviceBuffer<f32>,
    output_head: GpuLinear,
    ws: Workspace,
    spec_ws: Option<SpecWorkspace>,
    eagle: Option<EagleHead>,
    graph_exec: *mut c_void,
    use_graph: bool,
    sparse_budget: usize, // 0 = 100% 密計算 (Dense), >0 = Quest Top-K トークン予算 (例: 16384, 32768)
}

unsafe impl Send for Qwen35Engine {}

impl Drop for Qwen35Engine {
    fn drop(&mut self) {
        if !self.graph_exec.is_null() {
            unsafe {
                let _ = swar_graph_destroy(self.graph_exec);
            }
            self.graph_exec = ptr::null_mut();
        }
    }
}

impl Qwen35Engine {
    pub fn load(gguf: GgufFile, max_ctx: usize, planes: u32) -> Result<Self, String> {
        let t0 = Instant::now();
        let n_layer = gguf.get_u32("qwen35.block_count").unwrap_or(64) as usize;
        let n_embd = gguf.get_u32("qwen35.embedding_length").unwrap_or(5120) as usize;
        let n_ff = gguf.get_u32("qwen35.feed_forward_length").unwrap_or(17408) as usize;
        let n_head = gguf.get_u32("qwen35.attention.head_count").unwrap_or(24) as usize;
        let n_head_kv = gguf.get_u32("qwen35.attention.head_count_kv").unwrap_or(4) as usize;
        let head_dim = gguf.get_u32("qwen35.attention.key_length").unwrap_or(256) as usize;
        let n_rot = gguf.get_u32("qwen35.rope.dimension_count").unwrap_or(64) as usize;
        let rope_freq_base = gguf.get_f32("qwen35.rope.freq_base").unwrap_or(10_000_000.0);
        let rms_eps = gguf
            .get_f32("qwen35.attention.layer_norm_rms_epsilon")
            .unwrap_or(1e-6);
        let ssm_n_group = gguf.get_u32("qwen35.ssm.group_count").unwrap_or(16) as usize;
        let ssm_dt_rank = gguf.get_u32("qwen35.ssm.time_step_rank").unwrap_or(48) as usize;
        let ssm_d_state = gguf.get_u32("qwen35.ssm.state_size").unwrap_or(128) as usize;
        let full_attn_interval = gguf.get_u32("qwen35.full_attention_interval").unwrap_or(4) as usize;

        let out_info = gguf.tensors.get("output.weight").ok_or("missing output.weight")?;
        let n_vocab = out_info.dims[1] as usize;

        // Prism Hadamard 符号テーブルを読み込み
        let mut hadamard_set = HashSet::new();
        if let Some(names) = gguf.get_str_array("prism.hadamard.weight_names") {
            for n in names {
                hadamard_set.insert(n.clone());
            }
        }
        let embd_inv_hadamard = gguf
            .get_str_array("prism.hadamard.inverse_weight_names")
            .map_or(false, |v| v.iter().any(|s| s == "token_embd.weight"));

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

        let conv_dim = ssm_n_group * ssm_d_state * 2 + ssm_dt_rank * ssm_d_state;
        let mut layers = Vec::with_capacity(n_layer);

        eprintln!(
            "Loading Bonsai 2.5 27B ({} layers, planes={}) to P100 VRAM...",
            n_layer, planes
        );
        for il in 0..n_layer {
            let attn_norm = DeviceBuffer::from_slice(&gguf.read_f32_tensor(&format!("blk.{}.attn_norm.weight", il))?)?;
            let post_norm = DeviceBuffer::from_slice(&gguf.read_f32_tensor(&format!("blk.{}.post_attention_norm.weight", il))?)?;

            let is_recr = (il + 1) % full_attn_interval != 0;
            let attn = if is_recr {
                let n_qkv = format!("blk.{}.attn_qkv.weight", il);
                let n_gate = format!("blk.{}.attn_gate.weight", il);
                let mut beta_alpha = gguf.read_f32_tensor(&format!("blk.{}.ssm_beta.weight", il))?;
                beta_alpha.extend(gguf.read_f32_tensor(&format!("blk.{}.ssm_alpha.weight", il))?);
                let beta_alpha_f16: Vec<u16> = beta_alpha.iter().map(|&v| f32_to_f16_bits(v)).collect();
                AttnLayer::Gdn {
                    wqkv_z: GpuLinear::load_concat(&gguf, &[&n_qkv, &n_gate], &hadamard_set, planes)?,
                    ssm_out: GpuLinear::load(&gguf, &format!("blk.{}.ssm_out.weight", il), &hadamard_set, planes)?,
                    ssm_beta_alpha: DeviceBuffer::from_slice(&beta_alpha_f16)?,
                    ssm_conv1d: DeviceBuffer::from_slice(&gguf.read_f32_tensor(&format!("blk.{}.ssm_conv1d.weight", il))?)?,
                    ssm_dt_bias: DeviceBuffer::from_slice(&gguf.read_f32_tensor(&format!("blk.{}.ssm_dt.bias", il))?)?,
                    ssm_a: DeviceBuffer::from_slice(&gguf.read_f32_tensor(&format!("blk.{}.ssm_a", il))?)?,
                    ssm_norm: DeviceBuffer::from_slice(&gguf.read_f32_tensor(&format!("blk.{}.ssm_norm.weight", il))?)?,
                    conv_state: DeviceBuffer::alloc_zeroed(4 * conv_dim)?,
                    ssm_state: DeviceBuffer::alloc_zeroed(ssm_dt_rank * ssm_d_state * ssm_d_state)?,
                }
            } else {
                let n_q = format!("blk.{}.attn_q.weight", il);
                let n_k = format!("blk.{}.attn_k.weight", il);
                let n_v = format!("blk.{}.attn_v.weight", il);
                let max_pages = (max_ctx + 127) / 128;
                AttnLayer::Full {
                    wqkv_full: GpuLinear::load_concat(&gguf, &[&n_q, &n_k, &n_v], &hadamard_set, planes)?,
                    wo: GpuLinear::load(&gguf, &format!("blk.{}.attn_output.weight", il), &hadamard_set, planes)?,
                    q_norm: DeviceBuffer::from_slice(&gguf.read_f32_tensor(&format!("blk.{}.attn_q_norm.weight", il))?)?,
                    k_norm: DeviceBuffer::from_slice(&gguf.read_f32_tensor(&format!("blk.{}.attn_k_norm.weight", il))?)?,
                    k_cache: DeviceBuffer::alloc_zeroed(n_head_kv * max_ctx * (head_dim / 8))?,
                    v_cache: DeviceBuffer::alloc_zeroed(n_head_kv * max_ctx * (head_dim / 8))?,
                    k_scales: DeviceBuffer::alloc_zeroed(n_head_kv * max_ctx * (head_dim / 32))?,
                    v_scales: DeviceBuffer::alloc_zeroed(n_head_kv * max_ctx * (head_dim / 32))?,
                    k_page_min: DeviceBuffer::alloc_zeroed(n_head_kv * max_pages * head_dim)?,
                    k_page_max: DeviceBuffer::alloc_zeroed(n_head_kv * max_pages * head_dim)?,
                }
            };

            let n_fg = format!("blk.{}.ffn_gate.weight", il);
            let n_fu = format!("blk.{}.ffn_up.weight", il);
            let ffn_gate_up = GpuLinear::load_concat(&gguf, &[&n_fg, &n_fu], &hadamard_set, planes)?;
            let ffn_down = GpuLinear::load(&gguf, &format!("blk.{}.ffn_down.weight", il), &hadamard_set, planes)?;

            layers.push(Layer {
                attn_norm,
                post_norm,
                attn,
                ffn_gate_up,
                ffn_down,
            });
            if (il + 1) % 16 == 0 {
                eprintln!("  loaded {}/{} layers ({:.1}s)...", il + 1, n_layer, t0.elapsed().as_secs_f64());
            }
        }

        let output_norm = DeviceBuffer::from_slice(&gguf.read_f32_tensor("output_norm.weight")?)?;
        let output_head = GpuLinear::load(&gguf, "output.weight", &hadamard_set, planes)?;
        let token_embd_raw = DeviceBuffer::from_slice(gguf.read_pq2_0_raw_slice("token_embd.weight")?)?;

        let max_dim = n_ff.max(n_embd).max(ssm_dt_rank * ssm_d_state);
        check_cuda(unsafe { swar_stream_init() }, "swar_stream_init")?;

        let ws = Workspace {
            x_in: DeviceBuffer::alloc(n_embd)?,
            d_token_id: DeviceBuffer::alloc_zeroed(1)?,
            d_pos: DeviceBuffer::alloc_zeroed(1)?,
            x: DeviceBuffer::alloc(n_embd)?,
            x_norm: DeviceBuffer::alloc(n_embd)?,
            x_perm: DeviceBuffer::alloc(ssm_dt_rank * ssm_d_state)?,
            q_hi_pos: DeviceBuffer::alloc(max_dim)?,
            q_hi_neg: DeviceBuffer::alloc(max_dim)?,
            q_lo_pos: DeviceBuffer::alloc(max_dim)?,
            q_lo_neg: DeviceBuffer::alloc(max_dim)?,
            alpha_x: DeviceBuffer::alloc(max_dim / 128)?,
            x_f16: DeviceBuffer::alloc(max_dim)?,
            x_f32_rot: DeviceBuffer::alloc(max_dim)?,
            tmac_src_ptr: ptr::null(),
            tmac_zeroed: false,
            qkv_z_buf: DeviceBuffer::alloc(conv_dim + ssm_dt_rank * ssm_d_state)?,
            conv_out: DeviceBuffer::alloc(conv_dim)?,
            beta_alpha_raw: DeviceBuffer::alloc(ssm_dt_rank * 2)?,
            gdn_out: DeviceBuffer::alloc(ssm_dt_rank * ssm_d_state)?,
            qkv_full_buf: DeviceBuffer::alloc(n_head * head_dim * 2 + n_head_kv * head_dim * 2)?,
            q_cur: DeviceBuffer::alloc(n_head * head_dim)?,
            q_gate: DeviceBuffer::alloc(n_head * head_dim)?,
            attn_out: DeviceBuffer::alloc(n_head * head_dim)?,
            proj_out: DeviceBuffer::alloc(n_embd)?,
            ffn_gate_up_buf: DeviceBuffer::alloc(n_ff * 2)?,
            ffn_act: DeviceBuffer::alloc(n_ff)?,
            logits: DeviceBuffer::alloc(n_vocab)?,
            argmax_idx: DeviceBuffer::alloc(1)?,
        };

        eprintln!("Model ready in {:.2}s!", t0.elapsed().as_secs_f64());

        Ok(Self {
            n_layer,
            n_embd,
            n_ff,
            n_vocab,
            n_head,
            n_head_kv,
            head_dim,
            n_rot,
            rope_freq_base,
            rms_eps,
            ssm_n_group,
            ssm_dt_rank,
            ssm_d_state,
            max_ctx,
            planes,
            gguf,
            token_embd_raw,
            hadamard_signs,
            embd_inv_hadamard,
            layers,
            output_norm,
            output_head,
            ws,
            spec_ws: None,
            eagle: None,
            graph_exec: ptr::null_mut(),
            use_graph: true,
            sparse_budget: 0,
        })
    }

    pub fn set_use_graph(&mut self, enable: bool) {
        self.use_graph = enable;
    }

    pub fn set_sparse_budget(&mut self, budget: usize) {
        self.sparse_budget = budget;
    }

    /// 入力ベクトルを（各モードに応じて）準備
    fn prepare_swar_input(&mut self, src_ptr: *const f32, k: usize, apply_hadamard: bool) -> Result<(), String> {
        self.prepare_swar_input_zero(src_ptr, k, apply_hadamard, ptr::null_mut(), 0)
    }

    fn prepare_swar_input_zero(
        &mut self,
        src_ptr: *const f32,
        k: usize,
        apply_hadamard: bool,
        zero_buf: *mut f32,
        zero_n: usize,
    ) -> Result<(), String> {
        if self.planes == 3 {
            // 5要素=1バイト (1.625 bpw) T-MAC 共有メモリ LUT モード (FP32 フル精度 + 次段ゼロクリア融合!)
            if apply_hadamard {
                let signs_ptr = self
                    .hadamard_signs
                    .get(&k)
                    .map_or(ptr::null(), |b| b.as_ptr());
                check_cuda(
                    unsafe {
                        qwen35_hadamard_fwd_and_zero(
                            src_ptr,
                            signs_ptr,
                            self.ws.x_f32_rot.as_mut_ptr(),
                            k as i32,
                            zero_buf,
                            zero_n as i32,
                        )
                    },
                    "tmac_hadamard_fwd_zero",
                )?;
                self.ws.tmac_src_ptr = self.ws.x_f32_rot.as_ptr();
                self.ws.tmac_zeroed = !zero_buf.is_null() && zero_n > 0;
            } else {
                self.ws.tmac_src_ptr = src_ptr;
                self.ws.tmac_zeroed = false;
            }
            Ok(())
        } else if self.planes == 0 {
            // P100 ネイティブ倍速 half2 モード (FP16 フル精度入力)
            if apply_hadamard {
                let signs_ptr = self
                    .hadamard_signs
                    .get(&k)
                    .map_or(ptr::null(), |b| b.as_ptr());
                check_cuda(
                    unsafe {
                        qwen35_hadamard_to_f16(src_ptr, signs_ptr, self.ws.x_f16.as_mut_ptr(), k as i32)
                    },
                    "hadamard_to_f16",
                )
            } else {
                check_cuda(
                    unsafe { qwen35_f32_to_f16(src_ptr, self.ws.x_f16.as_mut_ptr(), k as i32) },
                    "f32_to_f16",
                )
            }
        } else if apply_hadamard {
            let signs_ptr = self
                .hadamard_signs
                .get(&k)
                .map_or(ptr::null(), |b| b.as_ptr());
            if self.planes == 1 {
                check_cuda(
                    unsafe {
                        qwen35_hadamard_quant_g128_1plane(
                            src_ptr,
                            signs_ptr,
                            self.ws.q_hi_pos.as_mut_ptr(),
                            self.ws.q_hi_neg.as_mut_ptr(),
                            self.ws.alpha_x.as_mut_ptr(),
                            k as i32,
                        )
                    },
                    "hadamard_quant_1p",
                )
            } else {
                check_cuda(
                    unsafe {
                        qwen35_hadamard_quant_g128_2plane(
                            src_ptr,
                            signs_ptr,
                            self.ws.q_hi_pos.as_mut_ptr(),
                            self.ws.q_hi_neg.as_mut_ptr(),
                            self.ws.q_lo_pos.as_mut_ptr(),
                            self.ws.q_lo_neg.as_mut_ptr(),
                            self.ws.alpha_x.as_mut_ptr(),
                            k as i32,
                        )
                    },
                    "hadamard_quant_2p",
                )
            }
        } else if self.planes == 1 {
            check_cuda(
                unsafe {
                    swar_quantize_input_g128_1plane(
                        src_ptr,
                        self.ws.q_hi_pos.as_mut_ptr(),
                        self.ws.q_hi_neg.as_mut_ptr(),
                        self.ws.alpha_x.as_mut_ptr(),
                        k as i32,
                    )
                },
                "quant_1p",
            )
        } else {
            check_cuda(
                unsafe {
                    swar_quantize_input_g128_2plane(
                        src_ptr,
                        self.ws.q_hi_pos.as_mut_ptr(),
                        self.ws.q_hi_neg.as_mut_ptr(),
                        self.ws.q_lo_pos.as_mut_ptr(),
                        self.ws.q_lo_neg.as_mut_ptr(),
                        self.ws.alpha_x.as_mut_ptr(),
                        k as i32,
                    )
                },
                "quant_2p",
            )
        }
    }

    fn run_swar_linear(
        planes: u32,
        lin: &GpuLinear,
        ws: &Workspace,
        out_ptr: *mut f32,
    ) -> Result<(), String> {
        match &lin.kind {
            GpuWeightKind::Tmac { b0_15, b16_23, b24_25_sc } => check_cuda(
                unsafe {
                    tmac_lut_gemv_g128_3ldg_f32(
                        b0_15.as_ptr(),
                        b16_23.as_ptr(),
                        b24_25_sc.as_ptr(),
                        ws.tmac_src_ptr,
                        out_ptr,
                        lin.m as i32,
                        lin.k as i32,
                        0,
                        if ws.tmac_zeroed { 1 } else { 0 },
                    )
                },
                "tmac_lut_gemv_3ldg",
            ),
            GpuWeightKind::ModeB { w_packed } => {
                if planes == 0 {
                    check_cuda(
                        unsafe {
                            half2_gemv_g128_f32(
                                w_packed.as_ptr(),
                                lin.w_scales.as_ptr(),
                                ws.x_f16.as_ptr(),
                                out_ptr,
                                lin.m as i32,
                                lin.k as i32,
                                0,
                            )
                        },
                        "half2_gemv",
                    )
                } else if planes == 1 {
                    check_cuda(
                        unsafe {
                            swar_gemv_g128_1plane_f32(
                                w_packed.as_ptr(),
                                lin.w_scales.as_ptr(),
                                ws.q_hi_pos.as_ptr(),
                                ws.q_hi_neg.as_ptr(),
                                ws.alpha_x.as_ptr(),
                                out_ptr,
                                lin.m as i32,
                                lin.k as i32,
                                0,
                            )
                        },
                        "swar_1p",
                    )
                } else {
                    check_cuda(
                        unsafe {
                            swar_gemv_g128_2plane_f32(
                                w_packed.as_ptr(),
                                lin.w_scales.as_ptr(),
                                ws.q_hi_pos.as_ptr(),
                                ws.q_hi_neg.as_ptr(),
                                ws.q_lo_pos.as_ptr(),
                                ws.q_lo_neg.as_ptr(),
                                ws.alpha_x.as_ptr(),
                                out_ptr,
                                lin.m as i32,
                                lin.k as i32,
                                0,
                            )
                        },
                        "swar_2p",
                    )
                }
            }
        }
    }

    /// 1 トークンの GPU フォワードパスを g_swar_stream へ投入（CUDA Graph キャプチャ対象）
    fn enqueue_gpu_forward(&mut self) -> Result<(), String> {
        // 1. GPU 完結 PQ2_0 Embedding ルックアップ + 逆 Hadamard 融合 (ws.x へ直接出力!)
        let signs_ptr = self
            .hadamard_signs
            .get(&self.n_embd)
            .map_or(ptr::null(), |b| b.as_ptr());
        check_cuda(
            unsafe {
                qwen35_pq2_0_embd_lookup(
                    self.token_embd_raw.as_ptr(),
                    self.ws.d_token_id.as_ptr(),
                    signs_ptr,
                    self.ws.x.as_mut_ptr(),
                    self.n_embd as i32,
                    if self.embd_inv_hadamard { 1 } else { 0 },
                )
            },
            "embd_pq2_0_lookup",
        )?;

        // 2. 64 層 Transformer / GDN ブロック
        // 最初の層の attn_norm のみ単独実行。以降は前段の FFN Residual と融合した add_rms_norm で実行!
        check_cuda(
            unsafe {
                qwen35_rms_norm(
                    self.ws.x.as_ptr(),
                    self.layers[0].attn_norm.as_ptr(),
                    self.ws.x_norm.as_mut_ptr(),
                    self.n_embd as i32,
                    self.rms_eps,
                )
            },
            "attn_norm_0",
        )?;

        let signs_ff_ptr = self
            .hadamard_signs
            .get(&self.n_ff)
            .map_or(ptr::null(), |b| b.as_ptr());

        for il in 0..self.n_layer {
            let is_gdn = matches!(self.layers[il].attn, AttnLayer::Gdn { .. });
            if is_gdn {
                let (had, wqkv_m) = match &self.layers[il].attn {
                    AttnLayer::Gdn { wqkv_z, .. } => (wqkv_z.hadamard, wqkv_z.m),
                    _ => unreachable!(),
                };
                self.prepare_swar_input_zero(
                    self.ws.x_norm.as_ptr(),
                    self.n_embd,
                    had,
                    self.ws.qkv_z_buf.as_mut_ptr(),
                    wqkv_m,
                )?;

                let (out_had, ssm_out_k, ssm_out_m) = {
                    let AttnLayer::Gdn {
                        wqkv_z,
                        ssm_out,
                        ssm_beta_alpha,
                        ssm_conv1d,
                        ssm_dt_bias,
                        ssm_a,
                        ssm_norm,
                        conv_state,
                        ssm_state,
                    } = &mut self.layers[il].attn
                    else {
                        unreachable!()
                    };

                    // 水平融合: 1 回のカーネル起動で qkv_mixed (10240) + z_gate (6144) を一括計算!
                    Self::run_swar_linear(self.planes, wqkv_z, &self.ws, self.ws.qkv_z_buf.as_mut_ptr())?;
                    let conv_dim = self.ssm_n_group * self.ssm_d_state * 2 + self.ssm_dt_rank * self.ssm_d_state;
                    let qkv_ptr = self.ws.qkv_z_buf.as_ptr();
                    let z_ptr = unsafe { self.ws.qkv_z_buf.as_ptr().add(conv_dim) };

                    // 水平融合 FP16: beta (48) + alpha (48) を 1 回の uint4 8-half GEMV (96行) で計算!
                    check_cuda(
                        unsafe {
                            qwen35_f16_gemv(
                                ssm_beta_alpha.as_ptr(),
                                self.ws.x_norm.as_ptr(),
                                self.ws.beta_alpha_raw.as_mut_ptr(),
                                (self.ssm_dt_rank * 2) as i32,
                                self.n_embd as i32,
                            )
                        },
                        "ssm_beta_alpha",
                    )?;
                    let beta_ptr = self.ws.beta_alpha_raw.as_ptr();
                    let alpha_ptr = unsafe { beta_ptr.add(self.ssm_dt_rank) };

                    check_cuda(
                        unsafe {
                            qwen35_gdn_conv1d_silu(
                                conv_state.as_mut_ptr(),
                                qkv_ptr,
                                ssm_conv1d.as_ptr(),
                                self.ws.conv_out.as_mut_ptr(),
                                conv_dim as i32,
                            )
                        },
                        "conv1d",
                    )?;

                    // 1-pass 192-block FP16 状態更新 + Gated RMSNorm & V-Grouped Permute 融合!
                    check_cuda(
                        unsafe {
                            qwen35_gdn_step_1pass_permute(
                                self.ws.conv_out.as_ptr(),
                                z_ptr,
                                beta_ptr,
                                alpha_ptr,
                                ssm_dt_bias.as_ptr(),
                                ssm_a.as_ptr(),
                                ssm_norm.as_ptr(),
                                ssm_state.as_mut_ptr(),
                                self.ws.gdn_out.as_mut_ptr(),
                                self.ws.x_perm.as_mut_ptr(),
                                self.ssm_n_group as i32,
                                self.ssm_dt_rank as i32,
                                self.rms_eps,
                            )
                        },
                        "gdn_step_1pass_perm",
                    )?;

                    (ssm_out.hadamard, ssm_out.k, ssm_out.m)
                };

                self.prepare_swar_input_zero(
                    self.ws.x_perm.as_ptr(),
                    ssm_out_k,
                    out_had,
                    self.ws.proj_out.as_mut_ptr(),
                    ssm_out_m,
                )?;
                let AttnLayer::Gdn { ssm_out, .. } = &self.layers[il].attn else {
                    unreachable!()
                };
                Self::run_swar_linear(self.planes, ssm_out, &self.ws, self.ws.proj_out.as_mut_ptr())?;
            } else {
                let (had, wqkv_m) = match &self.layers[il].attn {
                    AttnLayer::Full { wqkv_full, .. } => (wqkv_full.hadamard, wqkv_full.m),
                    _ => unreachable!(),
                };
                self.prepare_swar_input_zero(
                    self.ws.x_norm.as_ptr(),
                    self.n_embd,
                    had,
                    self.ws.qkv_full_buf.as_mut_ptr(),
                    wqkv_m,
                )?;

                let (wo_had, wo_k, wo_m) = {
                    let AttnLayer::Full {
                        wqkv_full,
                        wo,
                        q_norm,
                        k_norm,
                        k_cache,
                        v_cache,
                        k_scales,
                        v_scales,
                        k_page_min,
                        k_page_max,
                    } = &mut self.layers[il].attn
                    else {
                        unreachable!()
                    };

                    // 水平融合: 1 回のカーネル起動で QG (12288) + K (1024) + V (1024) を一括計算!
                    Self::run_swar_linear(self.planes, wqkv_full, &self.ws, self.ws.qkv_full_buf.as_mut_ptr())?;
                    let qg_len = self.n_head * self.head_dim * 2;
                    let kv_len = self.n_head_kv * self.head_dim;
                    let qg_ptr = self.ws.qkv_full_buf.as_ptr();
                    let k_ptr = unsafe { qg_ptr.add(qg_len) };
                    let v_ptr = unsafe { qg_ptr.add(qg_len + kv_len) };

                    check_cuda(
                        unsafe {
                            qwen35_full_attn_qkv_prep(
                                qg_ptr,
                                k_ptr,
                                v_ptr,
                                q_norm.as_ptr(),
                                k_norm.as_ptr(),
                                self.ws.q_cur.as_mut_ptr(),
                                self.ws.q_gate.as_mut_ptr(),
                                k_cache.as_mut_ptr(),
                                v_cache.as_mut_ptr(),
                                k_scales.as_mut_ptr(),
                                v_scales.as_mut_ptr(),
                                k_page_min.as_mut_ptr(),
                                k_page_max.as_mut_ptr(),
                                self.n_head as i32,
                                self.n_head_kv as i32,
                                self.head_dim as i32,
                                self.n_rot as i32,
                                self.max_ctx as i32,
                                self.ws.d_pos.as_ptr(),
                                self.rope_freq_base,
                                self.rms_eps,
                            )
                        },
                        "full_attn_prep",
                    )?;

                    check_cuda(
                        unsafe {
                            qwen35_full_attn_decode(
                                self.ws.q_cur.as_ptr(),
                                self.ws.q_gate.as_ptr(),
                                k_cache.as_ptr(),
                                v_cache.as_ptr(),
                                k_scales.as_ptr(),
                                v_scales.as_ptr(),
                                k_page_min.as_ptr(),
                                k_page_max.as_ptr(),
                                self.ws.attn_out.as_mut_ptr(),
                                self.n_head as i32,
                                self.n_head_kv as i32,
                                self.head_dim as i32,
                                self.max_ctx as i32,
                                self.ws.d_pos.as_ptr(),
                                self.sparse_budget as i32,
                            )
                        },
                        "full_attn_decode",
                    )?;
                    (wo.hadamard, wo.k, wo.m)
                };

                self.prepare_swar_input_zero(
                    self.ws.attn_out.as_ptr(),
                    wo_k,
                    wo_had,
                    self.ws.proj_out.as_mut_ptr(),
                    wo_m,
                )?;
                let AttnLayer::Full { wo, .. } = &self.layers[il].attn else {
                    unreachable!()
                };
                Self::run_swar_linear(self.planes, wo, &self.ws, self.ws.proj_out.as_mut_ptr())?;
            }

            // Attention Residual + Post-Attention RMSNorm (並列 5-block hadamard_zero と組み合わせて最速!)
            check_cuda(
                unsafe {
                    qwen35_add_rms_norm(
                        self.ws.x.as_mut_ptr(),
                        self.ws.proj_out.as_ptr(),
                        self.layers[il].post_norm.as_ptr(),
                        self.ws.x_norm.as_mut_ptr(),
                        self.n_embd as i32,
                        self.rms_eps,
                    )
                },
                "attn_add_post_norm",
            )?;
            let ffn_had = self.layers[il].ffn_gate_up.hadamard;
            let ffn_m = self.layers[il].ffn_gate_up.m;
            self.prepare_swar_input_zero(
                self.ws.x_norm.as_ptr(),
                self.n_embd,
                ffn_had,
                self.ws.ffn_gate_up_buf.as_mut_ptr(),
                ffn_m,
            )?;

            // FFN Gate + Up 水平融合 (1 回のカーネル起動で 34816 行を一括計算!)
            Self::run_swar_linear(
                self.planes,
                &self.layers[il].ffn_gate_up,
                &self.ws,
                self.ws.ffn_gate_up_buf.as_mut_ptr(),
            )?;

            // SwiGLU (+ T-MAC時は 17-Block 並列 FWHT-1024 + ゼロクリア完全融合!)
            let gate_ptr = self.ws.ffn_gate_up_buf.as_ptr();
            let up_ptr = unsafe { gate_ptr.add(self.n_ff) };
            let down_had = self.layers[il].ffn_down.hadamard;
            let down_m = self.layers[il].ffn_down.m;
            if self.planes == 3 && down_had {
                check_cuda(
                    unsafe {
                        qwen35_swiglu_hadamard_zero(
                            gate_ptr,
                            up_ptr,
                            signs_ff_ptr,
                            self.ws.x_f32_rot.as_mut_ptr(),
                            self.n_ff as i32,
                            self.ws.proj_out.as_mut_ptr(),
                            down_m as i32,
                        )
                    },
                    "swiglu_had_zero",
                )?;
                self.ws.tmac_src_ptr = self.ws.x_f32_rot.as_ptr();
                self.ws.tmac_zeroed = true;
            } else {
                check_cuda(
                    unsafe {
                        qwen35_swiglu(
                            gate_ptr,
                            up_ptr,
                            self.ws.ffn_act.as_mut_ptr(),
                            self.n_ff as i32,
                        )
                    },
                    "swiglu",
                )?;
                self.prepare_swar_input_zero(
                    self.ws.ffn_act.as_ptr(),
                    self.n_ff,
                    down_had,
                    self.ws.proj_out.as_mut_ptr(),
                    down_m,
                )?;
            }

            // FFN Down
            Self::run_swar_linear(self.planes, &self.layers[il].ffn_down, &self.ws, self.ws.proj_out.as_mut_ptr())?;

            // FFN Residual + 次層 attn_norm (最終層なら output_norm) を融合!
            let next_norm_w = if il + 1 < self.n_layer {
                self.layers[il + 1].attn_norm.as_ptr()
            } else {
                self.output_norm.as_ptr()
            };
            check_cuda(
                unsafe {
                    qwen35_add_rms_norm(
                        self.ws.x.as_mut_ptr(),
                        self.ws.proj_out.as_ptr(),
                        next_norm_w,
                        self.ws.x_norm.as_mut_ptr(),
                        self.n_embd as i32,
                        self.rms_eps,
                    )
                },
                "ffn_add_next_norm",
            )?;
        }

        // 3. LM Head (output_norm は最終層の add_rms_norm で完了済み!)
        let out_had = self.output_head.hadamard;
        self.prepare_swar_input(self.ws.x_norm.as_ptr(), self.n_embd, out_had)?;
        Self::run_swar_linear(self.planes, &self.output_head, &self.ws, self.ws.logits.as_mut_ptr())?;

        // 4. GPU Argmax
        check_cuda(
            unsafe {
                qwen35_argmax(
                    self.ws.logits.as_ptr(),
                    self.n_vocab as i32,
                    self.ws.argmax_idx.as_mut_ptr(),
                )
            },
            "argmax",
        )?;
        Ok(())
    }

    /// 1 トークンのフォワードパスを実行し、Greedy argmax の次トークン ID を返す
    pub fn forward_token(&mut self, token_id: u32, pos: usize) -> Result<u32, String> {
        if pos >= self.max_ctx {
            return Err(format!("pos {} >= max_ctx {}", pos, self.max_ctx));
        }

        let tok_i32 = [token_id as i32];
        let pos_i32 = [pos as i32];

        self.ws.d_token_id.copy_from_host_async(&tok_i32)?;
        self.ws.d_pos.copy_from_host_async(&pos_i32)?;

        if self.use_graph {
            if self.graph_exec.is_null() {
                // ストリームを一度空にしてから 64 層すべてを CUDA Graph へキャプチャ
                cuda_sync()?;
                check_cuda(unsafe { swar_graph_begin_capture() }, "graph_begin")?;
                self.enqueue_gpu_forward()?;
                let mut exec: *mut c_void = ptr::null_mut();
                check_cuda(unsafe { swar_graph_end_capture(&mut exec) }, "graph_end")?;
                self.graph_exec = exec;
            }
            check_cuda(unsafe { swar_graph_launch(self.graph_exec) }, "graph_launch")?;
        } else {
            self.enqueue_gpu_forward()?;
        }

        let mut next_tok = [0i32; 1];
        self.ws.argmax_idx.copy_to_host_async(&mut next_tok)?;
        cuda_sync()?;
        Ok(next_tok[0] as u32)
    }

    /// 直前の forward_token / forward_prefill で GPU 上に計算された logits ([n_vocab] FP32) をホストへコピー
    /// （temperature > 0.0 / top_p < 1.0 のサンプリング用。CUDA Graph や既存カーネルを一切変更しない）
    pub fn copy_last_logits(&self, out: &mut Vec<f32>) -> Result<(), String> {
        out.resize(self.n_vocab, 0.0);
        self.ws.logits.copy_to_host_async(out.as_mut_slice())?;
        cuda_sync()?;
        Ok(())
    }

    /// Hybrid Chunked Prefill:
    /// - 線形層を T-MAC 5-trit -> 一時 FP16 展開 + P100 倍速 cuBLAS Hgemm (18.7 TFLOPS) で一括計算
    /// - 48 層 GDN は状態 S をレジスタ常駐で B トークン連続更新 (HBM2 往復 1/B!)
    /// - 16 層 Full Attention は Causal FlashAttention (Head-Major INT8 + Magic-FP16 __hfma2)
    /// - LM Head は最終トークン 1 個のみ実行 (Decode 用 VRAM を一切圧迫しないオンデマンドバッファ!)
    pub fn forward_prefill(&mut self, tokens: &[u32], start_pos: usize) -> Result<u32, String> {
        self.forward_prefill_inner(tokens, start_pos, None)
    }

    /// EAGLE 学習データ収集用: Hybrid Chunked Prefill (238 tok/s) を実行しつつ
    /// 全トークン位置の最終 output_norm 後隠れ状態 h_t [tokens.len(), n_embd] (FP16) を収集!
    pub fn forward_prefill_collect_hidden(&mut self, tokens: &[u32]) -> Result<Vec<u16>, String> {
        let mut h_f16 = Vec::with_capacity(tokens.len() * self.n_embd);
        let _ = self.forward_prefill_inner(tokens, 0, Some(&mut h_f16))?;
        Ok(h_f16)
    }

    /// 複数ドキュメント連続処理用: 48 層 GDN 状態 (conv_state, ssm_state) をゼロクリア
    pub fn reset_ssm_state(&mut self) -> Result<(), String> {
        let conv_dim = self.ssm_n_group * self.ssm_d_state * 2 + self.ssm_dt_rank * self.ssm_d_state;
        let conv_bytes = 4 * conv_dim * std::mem::size_of::<f32>();
        let ssm_bytes = self.ssm_dt_rank * self.ssm_d_state * self.ssm_d_state * std::mem::size_of::<u16>();
        for layer in &mut self.layers {
            if let AttnLayer::Gdn { conv_state, ssm_state, .. } = &mut layer.attn {
                check_cuda(
                    unsafe { swar_cuda_memset_zero(conv_state.as_mut_ptr() as *mut c_void, conv_bytes) },
                    "reset_conv_state",
                )?;
                check_cuda(
                    unsafe { swar_cuda_memset_zero(ssm_state.as_mut_ptr() as *mut c_void, ssm_bytes) },
                    "reset_ssm_state",
                )?;
            }
        }
        cuda_sync()
    }

    /// 現在の 48層 GDN 状態 (conv_state, ssm_state) をホスト RAM へチェックポイント保存 (~80 MiB, VRAM 0 MiB)
    pub fn save_gdn_checkpoint(&self, tokens: &[u32]) -> Result<Qwen35GdnCheckpoint, String> {
        let mut conv_states = Vec::new();
        let mut ssm_states = Vec::new();
        for layer in &self.layers {
            if let AttnLayer::Gdn { conv_state, ssm_state, .. } = &layer.attn {
                let mut hc = vec![0.0f32; conv_state.len()];
                let mut hs = vec![0u16; ssm_state.len()];
                conv_state.copy_to_host(&mut hc)?;
                ssm_state.copy_to_host(&mut hs)?;
                conv_states.push(hc);
                ssm_states.push(hs);
            }
        }
        Ok(Qwen35GdnCheckpoint {
            tokens: tokens.to_vec(),
            conv_states,
            ssm_states,
        })
    }

    /// ホスト RAM の GDN チェックポイントを GPU へ高速復元 (~7 ms)
    pub fn restore_gdn_checkpoint(&mut self, ckpt: &Qwen35GdnCheckpoint) -> Result<(), String> {
        let mut gi = 0usize;
        for layer in &mut self.layers {
            if let AttnLayer::Gdn { conv_state, ssm_state, .. } = &mut layer.attn {
                if gi >= ckpt.conv_states.len() {
                    return Err("gdn checkpoint layer count mismatch".to_string());
                }
                conv_state.copy_from_host(&ckpt.conv_states[gi])?;
                ssm_state.copy_from_host(&ckpt.ssm_states[gi])?;
                gi += 1;
            }
        }
        Ok(())
    }

    /// EAGLE PyTorch 学習用の凍結ベース重みを GPU 高速展開してエクスポート (約 2 秒!):
    /// - `<out_dir>/embed_f16.bin`: [n_vocab, n_embd] FP16 (逆 Hadamard 済み token_embd)
    /// - `<out_dir>/lm_head_f16.bin`: [n_vocab, n_embd] FP16 (Hadamard 吸収済み output.weight -> F.linear(h, lm_head) 完全一致!)
    pub fn export_eagle_base(&self, out_dir: &str) -> Result<(), String> {
        use std::fs::{self, File};
        use std::io::Write;
        fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {}", out_dir, e))?;

        let signs_embd = self.hadamard_signs.get(&self.n_embd).map_or(ptr::null(), |b| b.as_ptr());
        let batch = 2048usize;
        let d_ids = DeviceBuffer::<i32>::alloc(batch)?;
        let d_f32 = DeviceBuffer::<f32>::alloc(batch * self.n_embd)?;
        let d_f16 = DeviceBuffer::<u16>::alloc(batch * self.n_embd)?;
        let mut h_f16 = vec![0u16; batch * self.n_embd];

        let mut export_pq2 = |raw_dev: &DeviceBuffer<u8>, apply_had: bool, path: &str| -> Result<(), String> {
            let mut file = File::create(path).map_err(|e| format!("create {}: {}", path, e))?;
            for start in (0..self.n_vocab).step_by(batch) {
                let b = (self.n_vocab - start).min(batch);
                let mut ids = vec![0i32; batch];
                for i in 0..b {
                    ids[i] = (start + i) as i32;
                }
                d_ids.copy_from_host_async(&ids)?;
                check_cuda(
                    unsafe {
                        prefill_pq2_0_embd_batch(
                            raw_dev.as_ptr(),
                            d_ids.as_ptr(),
                            signs_embd,
                            d_f32.as_mut_ptr(),
                            b as i32,
                            self.n_embd as i32,
                            if apply_had { 1 } else { 0 },
                        )
                    },
                    "export_pq2_embd",
                )?;
                check_cuda(
                    unsafe {
                        prefill_f32_to_f16_batch(
                            d_f32.as_ptr(),
                            d_f16.as_mut_ptr(),
                            b as i32,
                            self.n_embd as i32,
                        )
                    },
                    "export_f32_to_f16",
                )?;
                d_f16.copy_to_host_async(&mut h_f16)?;
                cuda_sync()?;
                let byte_len = b * self.n_embd * 2;
                let bytes = unsafe { std::slice::from_raw_parts(h_f16.as_ptr() as *const u8, byte_len) };
                file.write_all(bytes).map_err(|e| format!("write {}: {}", path, e))?;
            }
            eprintln!("Exported {} ([{}, {}] FP16)", path, self.n_vocab, self.n_embd);
            Ok(())
        };

        export_pq2(
            &self.token_embd_raw,
            self.embd_inv_hadamard,
            &format!("{}/embed_f16.bin", out_dir),
        )?;

        let lm_raw_slice = self.gguf.read_pq2_0_raw_slice("output.weight")?;
        let lm_raw_dev = DeviceBuffer::from_slice(lm_raw_slice)?;
        export_pq2(
            &lm_raw_dev,
            self.output_head.hadamard,
            &format!("{}/lm_head_f16.bin", out_dir),
        )?;
        Ok(())
    }

    fn forward_prefill_inner(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        mut collect_h: Option<&mut Vec<u16>>,
    ) -> Result<u32, String> {
        if tokens.is_empty() {
            return Err("empty prefill tokens".to_string());
        }
        if start_pos + tokens.len() > self.max_ctx {
            return Err(format!(
                "prefill end {} > max_ctx {}",
                start_pos + tokens.len(),
                self.max_ctx
            ));
        }
        // T-MAC (planes=3) 以外、または極短プロンプト (< 4 tokens) は既存の逐次パスを使用 (collect_h 非指定時)
        if collect_h.is_none() && (self.planes != 3 || tokens.len() < 4) {
            let mut next_tok = 0u32;
            for (idx, &tok) in tokens.iter().enumerate() {
                next_tok = self.forward_token(tok, start_pos + idx)?;
            }
            return Ok(next_tok);
        }

        let chunk_cap = 512usize.min(tokens.len());
        let conv_dim = self.ssm_n_group * self.ssm_d_state * 2 + self.ssm_dt_rank * self.ssm_d_state;
        let qkv_z_dim = conv_dim + self.ssm_dt_rank * self.ssm_d_state; // 16384
        let qkv_full_dim = self.n_head * self.head_dim * 2 + self.n_head_kv * self.head_dim * 2; // 14336
        let max_y_dim = (self.n_ff * 2).max(qkv_z_dim).max(qkv_full_dim); // 34816
        let max_x_dim = self.n_ff.max(self.n_embd).max(self.ssm_dt_rank * self.ssm_d_state); // 17408

        // 重み展開用ダブルバッファ: 17408 * 5120 * 2B = 178 MB x 2 = 356 MB (2ストリーム先行展開で展開時間完全隠蔽!)
        let w_tmp_elems = self.n_ff * self.n_embd; // 89,128,960 half (~178 MB)
        let d_w_f16_slots = [
            DeviceBuffer::<u16>::alloc(w_tmp_elems)?,
            DeviceBuffer::<u16>::alloc(w_tmp_elems)?,
        ];
        let d_tok_ids = DeviceBuffer::<i32>::alloc(chunk_cap)?;
        let d_x_batch = DeviceBuffer::<f32>::alloc(chunk_cap * self.n_embd)?;
        let d_x_norm = DeviceBuffer::<f32>::alloc(chunk_cap * self.n_embd)?;
        let d_x_f16 = DeviceBuffer::<u16>::alloc(chunk_cap * max_x_dim)?;
        let d_y_f16 = DeviceBuffer::<u16>::alloc(chunk_cap * max_y_dim)?;
        let d_y_f32 = DeviceBuffer::<f32>::alloc(chunk_cap * max_y_dim)?;
        let d_conv_out = DeviceBuffer::<f32>::alloc(chunk_cap * conv_dim)?;
        let d_beta_alpha = DeviceBuffer::<f32>::alloc(chunk_cap * self.ssm_dt_rank * 2)?;
        let d_attn_mid = DeviceBuffer::<f32>::alloc(chunk_cap * (self.ssm_dt_rank * self.ssm_d_state).max(self.n_head * self.head_dim))?;
        let d_q_batch = DeviceBuffer::<f32>::alloc(chunk_cap * self.n_head * self.head_dim)?;
        let d_gate_batch = DeviceBuffer::<f32>::alloc(chunk_cap * self.n_head * self.head_dim)?;

        let signs_embd = self.hadamard_signs.get(&self.n_embd).map_or(ptr::null(), |b| b.as_ptr());
        let signs_ff = self.hadamard_signs.get(&self.n_ff).map_or(ptr::null(), |b| b.as_ptr());
        let signs_6144 = self.hadamard_signs.get(&(self.ssm_dt_rank * self.ssm_d_state)).map_or(ptr::null(), |b| b.as_ptr());

        let prefetch_tile = |lin: &GpuLinear, row_start: usize, m_tile: usize, slot: usize| -> Result<(), String> {
            let GpuWeightKind::Tmac { b0_15, b16_23, b24_25_sc } = &lin.kind else {
                return Err("expected Tmac weight for prefill".to_string());
            };
            check_cuda(
                unsafe {
                    prefill_tmac_prefetch_tile(
                        b0_15.as_ptr(),
                        b16_23.as_ptr(),
                        b24_25_sc.as_ptr(),
                        d_w_f16_slots[slot & 1].as_mut_ptr(),
                        row_start as i32,
                        m_tile as i32,
                        lin.m as i32,
                        lin.k as i32,
                        (slot & 1) as i32,
                    )
                },
                "prefill_tmac_prefetch_tile",
            )
        };

        let run_gemm_slot = |lin: &GpuLinear,
                             x_f16: *const u16,
                             y_f32_opt: *mut f32,
                             b: usize,
                             row_start: usize,
                             m_tile: usize,
                             slot: usize,
                             convert_f32: bool|
         -> Result<(), String> {
            check_cuda(
                unsafe {
                    prefill_tmac_gemm_prefetched(
                        d_w_f16_slots[slot & 1].as_ptr(),
                        x_f16,
                        d_y_f16.as_mut_ptr(),
                        y_f32_opt,
                        b as i32,
                        row_start as i32,
                        m_tile as i32,
                        lin.m as i32,
                        lin.k as i32,
                        (slot & 1) as i32,
                        if convert_f32 { 1 } else { 0 },
                    )
                },
                "prefill_tmac_gemm_prefetched",
            )
        };

        let mut last_b = 0usize;
        for chunk_start in (0..tokens.len()).step_by(chunk_cap) {
            let b = (tokens.len() - chunk_start).min(chunk_cap);
            last_b = b;
            let pos0 = start_pos + chunk_start;
            let mut tok_i32 = vec![0i32; chunk_cap];
            for (idx, &t) in tokens[chunk_start..chunk_start + b].iter().enumerate() {
                tok_i32[idx] = t as i32;
            }
            d_tok_ids.copy_from_host_async(&tok_i32)?;

            // チャンク先頭で Layer 0 の wqkv をスロット 0 へ先行展開開始 (Embedding/Norm の裏で完了!)
            let mut cur_slot = 0usize;
            match &self.layers[0].attn {
                AttnLayer::Gdn { wqkv_z, .. } => prefetch_tile(wqkv_z, 0, wqkv_z.m, cur_slot)?,
                AttnLayer::Full { wqkv_full, .. } => prefetch_tile(wqkv_full, 0, wqkv_full.m, cur_slot)?,
            }

            // 1. Embedding + inv Hadamard
            check_cuda(
                unsafe {
                    prefill_pq2_0_embd_batch(
                        self.token_embd_raw.as_ptr(),
                        d_tok_ids.as_ptr(),
                        signs_embd,
                        d_x_batch.as_mut_ptr(),
                        b as i32,
                        self.n_embd as i32,
                        if self.embd_inv_hadamard { 1 } else { 0 },
                    )
                },
                "prefill_embd",
            )?;

            // 2. Layer 0 attn_norm
            check_cuda(
                unsafe {
                    prefill_rms_norm_batch(
                        d_x_batch.as_ptr(),
                        self.layers[0].attn_norm.as_ptr(),
                        d_x_norm.as_mut_ptr(),
                        b as i32,
                        self.n_embd as i32,
                        self.rms_eps,
                    )
                },
                "prefill_rms_norm_0",
            )?;

            // 3. 64 層バッチフォワード (全線形層で次タイル/次層を 2 ストリーム先行展開 + FP16 直接融合!)
            for il in 0..self.n_layer {
                // Attention ブロック
                let layer_ref = &mut self.layers[il];
                let ffn_gate_up_ref = &layer_ref.ffn_gate_up;
                match &mut layer_ref.attn {
                    AttnLayer::Gdn {
                        wqkv_z,
                        ssm_out,
                        ssm_beta_alpha,
                        ssm_conv1d,
                        ssm_dt_bias,
                        ssm_a,
                        ssm_norm,
                        conv_state,
                        ssm_state,
                    } => {
                        if wqkv_z.hadamard {
                            check_cuda(
                                unsafe {
                                    prefill_hadamard_to_f16_batch(
                                        d_x_norm.as_ptr(),
                                        signs_embd,
                                        d_x_f16.as_mut_ptr(),
                                        b as i32,
                                        self.n_embd as i32,
                                    )
                                },
                                "pf_gdn_had_in",
                            )?;
                        } else {
                            check_cuda(
                                unsafe {
                                    prefill_f32_to_f16_batch(
                                        d_x_norm.as_ptr(),
                                        d_x_f16.as_mut_ptr(),
                                        b as i32,
                                        self.n_embd as i32,
                                    )
                                },
                                "pf_gdn_f16_in",
                            )?;
                        }
                        // wqkv_z の裏で ssm_out を反対スロットへ先行展開!
                        let next_slot = cur_slot ^ 1;
                        prefetch_tile(ssm_out, 0, ssm_out.m, next_slot)?;
                        run_gemm_slot(wqkv_z, d_x_f16.as_ptr(), d_y_f32.as_mut_ptr(), b, 0, wqkv_z.m, cur_slot, true)?;
                        cur_slot = next_slot;

                        // ssm_beta_alpha (未回転 x_norm -> FP16 -> cuBLAS Hgemm)
                        check_cuda(
                            unsafe {
                                prefill_f32_to_f16_batch(
                                    d_x_norm.as_ptr(),
                                    d_x_f16.as_mut_ptr(),
                                    b as i32,
                                    self.n_embd as i32,
                                )
                            },
                            "pf_ba_f16",
                        )?;
                        check_cuda(
                            unsafe {
                                prefill_f16_gemm_f32(
                                    ssm_beta_alpha.as_ptr(),
                                    d_x_f16.as_ptr(),
                                    d_y_f16.as_mut_ptr(),
                                    d_beta_alpha.as_mut_ptr(),
                                    b as i32,
                                    (self.ssm_dt_rank * 2) as i32,
                                    self.n_embd as i32,
                                )
                            },
                            "pf_ba_gemm",
                        )?;

                        check_cuda(
                            unsafe {
                                prefill_gdn_conv1d_silu_batch(
                                    conv_state.as_mut_ptr(),
                                    d_y_f32.as_ptr(),
                                    ssm_conv1d.as_ptr(),
                                    d_conv_out.as_mut_ptr(),
                                    b as i32,
                                    conv_dim as i32,
                                    qkv_z_dim as i32,
                                )
                            },
                            "pf_conv1d",
                        )?;

                        check_cuda(
                            unsafe {
                                prefill_gdn_chunk(
                                    d_conv_out.as_ptr(),
                                    d_y_f32.as_ptr(),
                                    d_beta_alpha.as_ptr(),
                                    ssm_dt_bias.as_ptr(),
                                    ssm_a.as_ptr(),
                                    ssm_norm.as_ptr(),
                                    ssm_state.as_mut_ptr(),
                                    d_attn_mid.as_mut_ptr(),
                                    b as i32,
                                    conv_dim as i32,
                                    qkv_z_dim as i32,
                                    self.ssm_n_group as i32,
                                    self.ssm_dt_rank as i32,
                                    self.rms_eps,
                                )
                            },
                            "pf_gdn_chunk",
                        )?;

                        if ssm_out.hadamard {
                            check_cuda(
                                unsafe {
                                    prefill_hadamard_to_f16_batch(
                                        d_attn_mid.as_ptr(),
                                        signs_6144,
                                        d_x_f16.as_mut_ptr(),
                                        b as i32,
                                        ssm_out.k as i32,
                                    )
                                },
                                "pf_ssm_out_had",
                            )?;
                        } else {
                            check_cuda(
                                unsafe {
                                    prefill_f32_to_f16_batch(
                                        d_attn_mid.as_ptr(),
                                        d_x_f16.as_mut_ptr(),
                                        b as i32,
                                        ssm_out.k as i32,
                                    )
                                },
                                "pf_ssm_out_f16",
                            )?;
                        }
                        // ssm_out 実行 (FP16 出力のまま d_y_f16 へ -> add_rms_norm_f16res で直接読む!)
                        let next_slot2 = cur_slot ^ 1;
                        prefetch_tile(ffn_gate_up_ref, 0, self.n_ff, next_slot2)?;
                        run_gemm_slot(ssm_out, d_x_f16.as_ptr(), ptr::null_mut(), b, 0, ssm_out.m, cur_slot, false)?;
                        cur_slot = next_slot2;
                    }
                    AttnLayer::Full {
                        wqkv_full,
                        wo,
                        q_norm,
                        k_norm,
                        k_cache,
                        v_cache,
                        k_scales,
                        v_scales,
                        k_page_min,
                        k_page_max,
                    } => {
                        if wqkv_full.hadamard {
                            check_cuda(
                                unsafe {
                                    prefill_hadamard_to_f16_batch(
                                        d_x_norm.as_ptr(),
                                        signs_embd,
                                        d_x_f16.as_mut_ptr(),
                                        b as i32,
                                        self.n_embd as i32,
                                    )
                                },
                                "pf_full_had_in",
                            )?;
                        } else {
                            check_cuda(
                                unsafe {
                                    prefill_f32_to_f16_batch(
                                        d_x_norm.as_ptr(),
                                        d_x_f16.as_mut_ptr(),
                                        b as i32,
                                        self.n_embd as i32,
                                    )
                                },
                                "pf_full_f16_in",
                            )?;
                        }
                        let next_slot = cur_slot ^ 1;
                        prefetch_tile(wo, 0, wo.m, next_slot)?;
                        run_gemm_slot(wqkv_full, d_x_f16.as_ptr(), d_y_f32.as_mut_ptr(), b, 0, wqkv_full.m, cur_slot, true)?;
                        cur_slot = next_slot;

                        check_cuda(
                            unsafe {
                                prefill_full_attn_qkv_prep_batch(
                                    d_y_f32.as_ptr(),
                                    q_norm.as_ptr(),
                                    k_norm.as_ptr(),
                                    d_q_batch.as_mut_ptr(),
                                    d_gate_batch.as_mut_ptr(),
                                    k_cache.as_mut_ptr(),
                                    v_cache.as_mut_ptr(),
                                    k_scales.as_mut_ptr(),
                                    v_scales.as_mut_ptr(),
                                    k_page_min.as_mut_ptr(),
                                    k_page_max.as_mut_ptr(),
                                    b as i32,
                                    self.n_head as i32,
                                    self.n_head_kv as i32,
                                    self.head_dim as i32,
                                    self.n_rot as i32,
                                    self.max_ctx as i32,
                                    pos0 as i32,
                                    self.rope_freq_base,
                                    self.rms_eps,
                                )
                            },
                            "pf_full_prep",
                        )?;

                        check_cuda(
                            unsafe {
                                prefill_full_attn_causal(
                                    d_q_batch.as_ptr(),
                                    d_gate_batch.as_ptr(),
                                    k_cache.as_ptr(),
                                    v_cache.as_ptr(),
                                    k_scales.as_ptr(),
                                    v_scales.as_ptr(),
                                    d_attn_mid.as_mut_ptr(),
                                    b as i32,
                                    self.n_head as i32,
                                    self.n_head_kv as i32,
                                    self.max_ctx as i32,
                                    pos0 as i32,
                                )
                            },
                            "pf_full_causal",
                        )?;

                        let wo_signs = self.hadamard_signs.get(&wo.k).map_or(ptr::null(), |s| s.as_ptr());
                        if wo.hadamard {
                            check_cuda(
                                unsafe {
                                    prefill_hadamard_to_f16_batch(
                                        d_attn_mid.as_ptr(),
                                        wo_signs,
                                        d_x_f16.as_mut_ptr(),
                                        b as i32,
                                        wo.k as i32,
                                    )
                                },
                                "pf_wo_had",
                            )?;
                        } else {
                            check_cuda(
                                unsafe {
                                    prefill_f32_to_f16_batch(
                                        d_attn_mid.as_ptr(),
                                        d_x_f16.as_mut_ptr(),
                                        b as i32,
                                        wo.k as i32,
                                    )
                                },
                                "pf_wo_f16",
                            )?;
                        }
                        // wo 実行 (FP16 出力のまま d_y_f16 へ!)
                        let next_slot2 = cur_slot ^ 1;
                        prefetch_tile(ffn_gate_up_ref, 0, self.n_ff, next_slot2)?;
                        run_gemm_slot(wo, d_x_f16.as_ptr(), ptr::null_mut(), b, 0, wo.m, cur_slot, false)?;
                        cur_slot = next_slot2;
                    }
                }

                // Attention Residual (FP16 直接入力!) + Post-Norm
                check_cuda(
                    unsafe {
                        prefill_add_rms_norm_batch_f16res(
                            d_x_batch.as_mut_ptr(),
                            d_y_f16.as_ptr(),
                            self.layers[il].post_norm.as_ptr(),
                            d_x_norm.as_mut_ptr(),
                            b as i32,
                            self.n_embd as i32,
                            self.rms_eps,
                        )
                    },
                    "pf_post_norm_f16",
                )?;

                // FFN Gate + Up (Tile 0: 0..n_ff, Tile 1: n_ff..2*n_ff を完全ダブルバッファ重畳!)
                if self.layers[il].ffn_gate_up.hadamard {
                    check_cuda(
                        unsafe {
                            prefill_hadamard_to_f16_batch(
                                d_x_norm.as_ptr(),
                                signs_embd,
                                d_x_f16.as_mut_ptr(),
                                b as i32,
                                self.n_embd as i32,
                            )
                        },
                        "pf_ffn_had",
                    )?;
                } else {
                    check_cuda(
                        unsafe {
                            prefill_f32_to_f16_batch(
                                d_x_norm.as_ptr(),
                                d_x_f16.as_mut_ptr(),
                                b as i32,
                                self.n_embd as i32,
                            )
                        },
                        "pf_ffn_f16",
                    )?;
                }
                // Tile 0 (gate) 実行の裏で Tile 1 (up) を先行展開!
                let slot_up = cur_slot ^ 1;
                prefetch_tile(&self.layers[il].ffn_gate_up, self.n_ff, self.n_ff, slot_up)?;
                run_gemm_slot(&self.layers[il].ffn_gate_up, d_x_f16.as_ptr(), ptr::null_mut(), b, 0, self.n_ff, cur_slot, false)?;
                cur_slot = slot_up;

                // Tile 1 (up) 実行の裏で ffn_down を先行展開!
                let slot_down = cur_slot ^ 1;
                prefetch_tile(&self.layers[il].ffn_down, 0, self.layers[il].ffn_down.m, slot_down)?;
                run_gemm_slot(&self.layers[il].ffn_gate_up, d_x_f16.as_ptr(), ptr::null_mut(), b, self.n_ff, self.n_ff, cur_slot, false)?;
                cur_slot = slot_down;

                // SwiGLU + Hadamard -> FP16 (d_y_f16 FP16 直接入力で f16_to_f32 完全省略!)
                check_cuda(
                    unsafe {
                        prefill_swiglu_hadamard_to_f16_from_f16(
                            d_y_f16.as_ptr(),
                            if self.layers[il].ffn_down.hadamard { signs_ff } else { ptr::null() },
                            d_x_f16.as_mut_ptr(),
                            b as i32,
                            self.n_ff as i32,
                        )
                    },
                    "pf_swiglu_had_f16",
                )?;

                // FFN Down 実行の裏で次層 (il + 1) の wqkv を先行展開!
                let slot_next_qkv = cur_slot ^ 1;
                if il + 1 < self.n_layer {
                    match &self.layers[il + 1].attn {
                        AttnLayer::Gdn { wqkv_z, .. } => prefetch_tile(wqkv_z, 0, wqkv_z.m, slot_next_qkv)?,
                        AttnLayer::Full { wqkv_full, .. } => prefetch_tile(wqkv_full, 0, wqkv_full.m, slot_next_qkv)?,
                    }
                }
                run_gemm_slot(&self.layers[il].ffn_down, d_x_f16.as_ptr(), ptr::null_mut(), b, 0, self.layers[il].ffn_down.m, cur_slot, false)?;
                cur_slot = slot_next_qkv;

                // FFN Residual (FP16 直接入力!) + Next Norm (最終層なら output_norm)
                let next_norm_w = if il + 1 < self.n_layer {
                    self.layers[il + 1].attn_norm.as_ptr()
                } else {
                    self.output_norm.as_ptr()
                };
                check_cuda(
                    unsafe {
                        prefill_add_rms_norm_batch_f16res(
                            d_x_batch.as_mut_ptr(),
                            d_y_f16.as_ptr(),
                            next_norm_w,
                            d_x_norm.as_mut_ptr(),
                            b as i32,
                            self.n_embd as i32,
                            self.rms_eps,
                        )
                    },
                    "pf_next_norm_f16",
                )?;
            }

            // EAGLE 学習データ収集時: チャンクの全 b トークンの最終隠れ状態 (d_x_norm) を FP16 で回収!
            if let Some(out_h) = collect_h.as_deref_mut() {
                check_cuda(
                    unsafe {
                        prefill_f32_to_f16_batch(
                            d_x_norm.as_ptr(),
                            d_x_f16.as_mut_ptr(),
                            b as i32,
                            self.n_embd as i32,
                        )
                    },
                    "pf_collect_h_f16",
                )?;
                let mut host_tmp = vec![0u16; chunk_cap * max_x_dim];
                d_x_f16.copy_to_host_async(&mut host_tmp)?;
                cuda_sync()?;
                out_h.extend_from_slice(&host_tmp[..b * self.n_embd]);
            }
        }

        // 4. 最終チャンクの末尾トークン (last_b - 1) のみ LM Head + Argmax を実行!
        //    同時に ws.x_norm へコピーして EAGLE ドラフトの初期隠れ状態として使えるようにする!
        let last_norm_ptr = unsafe { d_x_norm.as_ptr().add((last_b - 1) * self.n_embd) };
        check_cuda(
            unsafe {
                swar_cuda_memcpy_d2d_async(
                    self.ws.x_norm.as_mut_ptr() as *mut c_void,
                    last_norm_ptr as *const c_void,
                    self.n_embd * std::mem::size_of::<f32>(),
                )
            },
            "pf_save_last_h",
        )?;
        let out_had = self.output_head.hadamard;
        self.prepare_swar_input(last_norm_ptr, self.n_embd, out_had)?;
        Self::run_swar_linear(self.planes, &self.output_head, &self.ws, self.ws.logits.as_mut_ptr())?;
        check_cuda(
            unsafe {
                qwen35_argmax(
                    self.ws.logits.as_ptr(),
                    self.n_vocab as i32,
                    self.ws.argmax_idx.as_mut_ptr(),
                )
            },
            "pf_argmax",
        )?;
        let mut next_tok = [0i32; 1];
        self.ws.argmax_idx.copy_to_host_async(&mut next_tok)?;
        cuda_sync()?;
        Ok(next_tok[0] as u32)
    }

    pub fn prepare_speculative(&mut self) -> Result<(), String> {
        self.ensure_spec_ws()
    }

    fn ensure_spec_ws(&mut self) -> Result<(), String> {
        if self.spec_ws.is_some() {
            return Ok(());
        }
        let conv_dim = self.ssm_n_group * self.ssm_d_state * 2 + self.ssm_dt_rank * self.ssm_d_state;
        let qkv_z_dim = conv_dim + self.ssm_dt_rank * self.ssm_d_state;
        let qkv_full_dim = self.n_head * self.head_dim * 2 + self.n_head_kv * self.head_dim * 2;
        let max_y_dim = (self.n_ff * 2).max(qkv_z_dim).max(qkv_full_dim);
        let max_x_dim = self.n_ff.max(self.n_embd).max(self.ssm_dt_rank * self.ssm_d_state);
        let ssm_elems = self.ssm_dt_rank * self.ssm_d_state * self.ssm_d_state;

        let n_gdn = self.layers.iter().filter(|l| matches!(l.attn, AttnLayer::Gdn { .. })).count();
        let mut gdn_conv_snap = Vec::with_capacity(n_gdn);
        let mut gdn_ssm_snap = Vec::with_capacity(n_gdn);
        let mut gdn_saved_qkv = Vec::with_capacity(n_gdn);
        let mut gdn_saved_ba = Vec::with_capacity(n_gdn);
        for _ in 0..n_gdn {
            gdn_conv_snap.push(DeviceBuffer::<f32>::alloc(4 * conv_dim)?);
            gdn_ssm_snap.push(DeviceBuffer::<u16>::alloc(ssm_elems)?);
            gdn_saved_qkv.push(DeviceBuffer::<f32>::alloc(4 * qkv_z_dim)?);
            gdn_saved_ba.push(DeviceBuffer::<f32>::alloc(4 * self.ssm_dt_rank * 2)?);
        }

        self.spec_ws = Some(SpecWorkspace {
            tok_ids: DeviceBuffer::alloc(4)?,
            x_batch: DeviceBuffer::alloc(4 * self.n_embd)?,
            x_norm: DeviceBuffer::alloc(4 * self.n_embd)?,
            x_rot: DeviceBuffer::alloc(4 * max_x_dim)?,
            y_f32: DeviceBuffer::alloc(4 * max_y_dim)?,
            proj_out: DeviceBuffer::alloc(4 * self.n_embd)?,
            conv_out: DeviceBuffer::alloc(4 * conv_dim)?,
            beta_alpha: DeviceBuffer::alloc(4 * self.ssm_dt_rank * 2)?,
            attn_mid: DeviceBuffer::alloc(4 * (self.ssm_dt_rank * self.ssm_d_state).max(self.n_head * self.head_dim))?,
            q_batch: DeviceBuffer::alloc(4 * self.n_head * self.head_dim)?,
            gate_batch: DeviceBuffer::alloc(4 * self.n_head * self.head_dim)?,
            logits_batch: DeviceBuffer::alloc(4 * self.n_vocab)?,
            argmax_batch: DeviceBuffer::alloc(4)?,
            gdn_conv_snap,
            gdn_ssm_snap,
            gdn_saved_qkv,
            gdn_saved_ba,
        });
        Ok(())
    }

    /// Speculative Decoding 用 Batch-B Verify (B = 2..=4):
    /// - 1 回の重みロード (Batch-2/4 T-MAC __half2 LUT) で B トークンを同時検証!
    /// - 48 層 GDN 状態を検証前にスナップショット保存し、部分棄却時は rollback_gdn_and_commit() で 0.5ms 復元!
    pub fn forward_verify_batch(&mut self, tokens: &[u32], start_pos: usize) -> Result<Vec<u32>, String> {
        let b = tokens.len();
        if b < 2 || b > 4 {
            return Err(format!("forward_verify_batch requires 2..=4 tokens, got {}", b));
        }
        if start_pos + b > self.max_ctx {
            return Err(format!("verify end {} > max_ctx {}", start_pos + b, self.max_ctx));
        }
        if self.planes != 3 {
            return Err("forward_verify_batch requires planes=3 (T-MAC)".to_string());
        }
        self.ensure_spec_ws()?;

        let conv_dim = self.ssm_n_group * self.ssm_d_state * 2 + self.ssm_dt_rank * self.ssm_d_state;
        let qkv_z_dim = conv_dim + self.ssm_dt_rank * self.ssm_d_state;
        let ssm_bytes = self.ssm_dt_rank * self.ssm_d_state * self.ssm_d_state * std::mem::size_of::<u16>();
        let conv_bytes = 4 * conv_dim * std::mem::size_of::<f32>();

        let signs_embd = self.hadamard_signs.get(&self.n_embd).map_or(ptr::null(), |s| s.as_ptr());
        let signs_ff = self.hadamard_signs.get(&self.n_ff).map_or(ptr::null(), |s| s.as_ptr());
        let signs_6144 = self.hadamard_signs.get(&(self.ssm_dt_rank * self.ssm_d_state)).map_or(ptr::null(), |s| s.as_ptr());

        let sws = self.spec_ws.as_ref().unwrap();
        let mut tok_i32 = [0i32; 4];
        for (i, &t) in tokens.iter().enumerate() {
            tok_i32[i] = t as i32;
        }
        sws.tok_ids.copy_from_host_async(&tok_i32)?;

        // 1. 48 層 GDN 状態のスナップショットを非同期 D2D バックアップ (~0.15 ms)
        let mut gdn_idx = 0usize;
        for layer in &self.layers {
            if let AttnLayer::Gdn { conv_state, ssm_state, .. } = &layer.attn {
                check_cuda(
                    unsafe {
                        swar_cuda_memcpy_d2d_async(
                            sws.gdn_conv_snap[gdn_idx].as_mut_ptr() as *mut c_void,
                            conv_state.as_ptr() as *const c_void,
                            conv_bytes,
                        )
                    },
                    "spec_snap_conv",
                )?;
                check_cuda(
                    unsafe {
                        swar_cuda_memcpy_d2d_async(
                            sws.gdn_ssm_snap[gdn_idx].as_mut_ptr() as *mut c_void,
                            ssm_state.as_ptr() as *const c_void,
                            ssm_bytes,
                        )
                    },
                    "spec_snap_ssm",
                )?;
                gdn_idx += 1;
            }
        }

        let run_tmac_batch = |lin: &GpuLinear, x_ptr: *const f32, y_ptr: *mut f32| -> Result<(), String> {
            let GpuWeightKind::Tmac { b0_15, b16_23, b24_25_sc } = &lin.kind else {
                return Err("expected Tmac weight".to_string());
            };
            check_cuda(
                unsafe {
                    tmac_lut_gemv_g128_3ldg_batch_f32(
                        b0_15.as_ptr(),
                        b16_23.as_ptr(),
                        b24_25_sc.as_ptr(),
                        x_ptr,
                        y_ptr,
                        b as i32,
                        lin.m as i32,
                        lin.k as i32,
                    )
                },
                "spec_tmac_batch",
            )
        };

        // 2. Embedding + inv Hadamard + Layer 0 attn_norm
        check_cuda(
            unsafe {
                prefill_pq2_0_embd_batch(
                    self.token_embd_raw.as_ptr(),
                    sws.tok_ids.as_ptr(),
                    signs_embd,
                    sws.x_batch.as_mut_ptr(),
                    b as i32,
                    self.n_embd as i32,
                    if self.embd_inv_hadamard { 1 } else { 0 },
                )
            },
            "spec_embd",
        )?;
        check_cuda(
            unsafe {
                prefill_rms_norm_batch(
                    sws.x_batch.as_ptr(),
                    self.layers[0].attn_norm.as_ptr(),
                    sws.x_norm.as_mut_ptr(),
                    b as i32,
                    self.n_embd as i32,
                    self.rms_eps,
                )
            },
            "spec_norm0",
        )?;

        // 3. 64 層 Batch-B フォワード
        gdn_idx = 0;
        for il in 0..self.n_layer {
            match &mut self.layers[il].attn {
                AttnLayer::Gdn {
                    wqkv_z,
                    ssm_out,
                    ssm_beta_alpha,
                    ssm_conv1d,
                    ssm_dt_bias,
                    ssm_a,
                    ssm_norm,
                    conv_state,
                    ssm_state,
                } => {
                    let x_in = if wqkv_z.hadamard {
                        check_cuda(
                            unsafe {
                                verify_hadamard_f32_batch(
                                    sws.x_norm.as_ptr(),
                                    signs_embd,
                                    sws.x_rot.as_mut_ptr(),
                                    b as i32,
                                    self.n_embd as i32,
                                )
                            },
                            "spec_gdn_had",
                        )?;
                        sws.x_rot.as_ptr()
                    } else {
                        sws.x_norm.as_ptr()
                    };
                    run_tmac_batch(wqkv_z, x_in, sws.y_f32.as_mut_ptr())?;

                    // ssm_beta_alpha (Batch-B FP16 GEMV)
                    check_cuda(
                        unsafe {
                            verify_f16_gemv_batch(
                                ssm_beta_alpha.as_ptr(),
                                sws.x_norm.as_ptr(),
                                sws.beta_alpha.as_mut_ptr(),
                                b as i32,
                                (self.ssm_dt_rank * 2) as i32,
                                self.n_embd as i32,
                            )
                        },
                        "spec_ba",
                    )?;

                    // ロールバック再コミット用に qkv_z と beta_alpha を保存 (計 12.6 MB / 48層)
                    check_cuda(
                        unsafe {
                            swar_cuda_memcpy_d2d_async(
                                sws.gdn_saved_qkv[gdn_idx].as_mut_ptr() as *mut c_void,
                                sws.y_f32.as_ptr() as *const c_void,
                                b * qkv_z_dim * std::mem::size_of::<f32>(),
                            )
                        },
                        "spec_save_qkv",
                    )?;
                    check_cuda(
                        unsafe {
                            swar_cuda_memcpy_d2d_async(
                                sws.gdn_saved_ba[gdn_idx].as_mut_ptr() as *mut c_void,
                                sws.beta_alpha.as_ptr() as *const c_void,
                                b * self.ssm_dt_rank * 2 * std::mem::size_of::<f32>(),
                            )
                        },
                        "spec_save_ba",
                    )?;
                    gdn_idx += 1;

                    check_cuda(
                        unsafe {
                            prefill_gdn_conv1d_silu_batch(
                                conv_state.as_mut_ptr(),
                                sws.y_f32.as_ptr(),
                                ssm_conv1d.as_ptr(),
                                sws.conv_out.as_mut_ptr(),
                                b as i32,
                                conv_dim as i32,
                                qkv_z_dim as i32,
                            )
                        },
                        "spec_conv1d",
                    )?;
                    check_cuda(
                        unsafe {
                            prefill_gdn_chunk(
                                sws.conv_out.as_ptr(),
                                sws.y_f32.as_ptr(),
                                sws.beta_alpha.as_ptr(),
                                ssm_dt_bias.as_ptr(),
                                ssm_a.as_ptr(),
                                ssm_norm.as_ptr(),
                                ssm_state.as_mut_ptr(),
                                sws.attn_mid.as_mut_ptr(),
                                b as i32,
                                conv_dim as i32,
                                qkv_z_dim as i32,
                                self.ssm_n_group as i32,
                                self.ssm_dt_rank as i32,
                                self.rms_eps,
                            )
                        },
                        "spec_gdn_chunk",
                    )?;

                    let out_in = if ssm_out.hadamard {
                        check_cuda(
                            unsafe {
                                verify_hadamard_f32_batch(
                                    sws.attn_mid.as_ptr(),
                                    signs_6144,
                                    sws.x_rot.as_mut_ptr(),
                                    b as i32,
                                    ssm_out.k as i32,
                                )
                            },
                            "spec_ssm_out_had",
                        )?;
                        sws.x_rot.as_ptr()
                    } else {
                        sws.attn_mid.as_ptr()
                    };
                    run_tmac_batch(ssm_out, out_in, sws.proj_out.as_mut_ptr())?;
                }
                AttnLayer::Full {
                    wqkv_full,
                    wo,
                    q_norm,
                    k_norm,
                    k_cache,
                    v_cache,
                    k_scales,
                    v_scales,
                    k_page_min,
                    k_page_max,
                } => {
                    let x_in = if wqkv_full.hadamard {
                        check_cuda(
                            unsafe {
                                verify_hadamard_f32_batch(
                                    sws.x_norm.as_ptr(),
                                    signs_embd,
                                    sws.x_rot.as_mut_ptr(),
                                    b as i32,
                                    self.n_embd as i32,
                                )
                            },
                            "spec_full_had",
                        )?;
                        sws.x_rot.as_ptr()
                    } else {
                        sws.x_norm.as_ptr()
                    };
                    run_tmac_batch(wqkv_full, x_in, sws.y_f32.as_mut_ptr())?;

                    check_cuda(
                        unsafe {
                            prefill_full_attn_qkv_prep_batch(
                                sws.y_f32.as_ptr(),
                                q_norm.as_ptr(),
                                k_norm.as_ptr(),
                                sws.q_batch.as_mut_ptr(),
                                sws.gate_batch.as_mut_ptr(),
                                k_cache.as_mut_ptr(),
                                v_cache.as_mut_ptr(),
                                k_scales.as_mut_ptr(),
                                v_scales.as_mut_ptr(),
                                k_page_min.as_mut_ptr(),
                                k_page_max.as_mut_ptr(),
                                b as i32,
                                self.n_head as i32,
                                self.n_head_kv as i32,
                                self.head_dim as i32,
                                self.n_rot as i32,
                                self.max_ctx as i32,
                                start_pos as i32,
                                self.rope_freq_base,
                                self.rms_eps,
                            )
                        },
                        "spec_full_prep",
                    )?;
                    check_cuda(
                        unsafe {
                            prefill_full_attn_causal(
                                sws.q_batch.as_ptr(),
                                sws.gate_batch.as_ptr(),
                                k_cache.as_ptr(),
                                v_cache.as_ptr(),
                                k_scales.as_ptr(),
                                v_scales.as_ptr(),
                                sws.attn_mid.as_mut_ptr(),
                                b as i32,
                                self.n_head as i32,
                                self.n_head_kv as i32,
                                self.max_ctx as i32,
                                start_pos as i32,
                            )
                        },
                        "spec_full_causal",
                    )?;

                    let wo_signs = self.hadamard_signs.get(&wo.k).map_or(ptr::null(), |s| s.as_ptr());
                    let wo_in = if wo.hadamard {
                        check_cuda(
                            unsafe {
                                verify_hadamard_f32_batch(
                                    sws.attn_mid.as_ptr(),
                                    wo_signs,
                                    sws.x_rot.as_mut_ptr(),
                                    b as i32,
                                    wo.k as i32,
                                )
                            },
                            "spec_wo_had",
                        )?;
                        sws.x_rot.as_ptr()
                    } else {
                        sws.attn_mid.as_ptr()
                    };
                    run_tmac_batch(wo, wo_in, sws.proj_out.as_mut_ptr())?;
                }
            }

            // Attention Residual + Post-Norm
            check_cuda(
                unsafe {
                    prefill_add_rms_norm_batch(
                        sws.x_batch.as_mut_ptr(),
                        sws.proj_out.as_ptr(),
                        self.layers[il].post_norm.as_ptr(),
                        sws.x_norm.as_mut_ptr(),
                        b as i32,
                        self.n_embd as i32,
                        self.rms_eps,
                    )
                },
                "spec_post_norm",
            )?;

            // FFN Gate + Up
            let ffn_in = if self.layers[il].ffn_gate_up.hadamard {
                check_cuda(
                    unsafe {
                        verify_hadamard_f32_batch(
                            sws.x_norm.as_ptr(),
                            signs_embd,
                            sws.x_rot.as_mut_ptr(),
                            b as i32,
                            self.n_embd as i32,
                        )
                    },
                    "spec_ffn_had",
                )?;
                sws.x_rot.as_ptr()
            } else {
                sws.x_norm.as_ptr()
            };
            run_tmac_batch(&self.layers[il].ffn_gate_up, ffn_in, sws.y_f32.as_mut_ptr())?;

            // SwiGLU + Hadamard -> FP32
            check_cuda(
                unsafe {
                    verify_swiglu_hadamard_f32_batch(
                        sws.y_f32.as_ptr(),
                        if self.layers[il].ffn_down.hadamard { signs_ff } else { ptr::null() },
                        sws.x_rot.as_mut_ptr(),
                        b as i32,
                        self.n_ff as i32,
                    )
                },
                "spec_swiglu_had",
            )?;

            // FFN Down
            run_tmac_batch(&self.layers[il].ffn_down, sws.x_rot.as_ptr(), sws.proj_out.as_mut_ptr())?;

            // FFN Residual + Next Norm
            let next_norm_w = if il + 1 < self.n_layer {
                self.layers[il + 1].attn_norm.as_ptr()
            } else {
                self.output_norm.as_ptr()
            };
            check_cuda(
                unsafe {
                    prefill_add_rms_norm_batch(
                        sws.x_batch.as_mut_ptr(),
                        sws.proj_out.as_ptr(),
                        next_norm_w,
                        sws.x_norm.as_mut_ptr(),
                        b as i32,
                        self.n_embd as i32,
                        self.rms_eps,
                    )
                },
                "spec_next_norm",
            )?;
        }

        // 4. LM Head (Batch-B T-MAC) + Batch Argmax
        let lm_in = if self.output_head.hadamard {
            check_cuda(
                unsafe {
                    verify_hadamard_f32_batch(
                        sws.x_norm.as_ptr(),
                        signs_embd,
                        sws.x_rot.as_mut_ptr(),
                        b as i32,
                        self.n_embd as i32,
                    )
                },
                "spec_lm_had",
            )?;
            sws.x_rot.as_ptr()
        } else {
            sws.x_norm.as_ptr()
        };
        run_tmac_batch(&self.output_head, lm_in, sws.logits_batch.as_mut_ptr())?;
        check_cuda(
            unsafe {
                verify_argmax_batch(
                    sws.logits_batch.as_ptr(),
                    b as i32,
                    self.n_vocab as i32,
                    sws.argmax_batch.as_mut_ptr(),
                )
            },
            "spec_argmax",
        )?;

        let mut preds_i32 = [0i32; 4];
        sws.argmax_batch.copy_to_host_async(&mut preds_i32)?;
        cuda_sync()?;
        Ok(preds_i32[..b].iter().map(|&v| v as u32).collect())
    }

    /// 部分棄却時 (n_accept < B) に 48 層 GDN 状態をスナップショットから復元し、
    /// 保存済み qkv_z / beta_alpha で受理済み n_accept トークン分のみ軽量再コミット (~0.5 ms)!
    pub fn rollback_gdn_and_commit(&mut self, n_accept: usize) -> Result<(), String> {
        let Some(sws) = self.spec_ws.as_ref() else {
            return Err("spec_ws not initialized".to_string());
        };
        let conv_dim = self.ssm_n_group * self.ssm_d_state * 2 + self.ssm_dt_rank * self.ssm_d_state;
        let qkv_z_dim = conv_dim + self.ssm_dt_rank * self.ssm_d_state;
        let ssm_bytes = self.ssm_dt_rank * self.ssm_d_state * self.ssm_d_state * std::mem::size_of::<u16>();
        let conv_bytes = 4 * conv_dim * std::mem::size_of::<f32>();

        let mut gdn_idx = 0usize;
        for layer in &mut self.layers {
            if let AttnLayer::Gdn {
                ssm_conv1d,
                ssm_dt_bias,
                ssm_a,
                ssm_norm,
                conv_state,
                ssm_state,
                ..
            } = &mut layer.attn
            {
                // 1. スナップショットから復元
                check_cuda(
                    unsafe {
                        swar_cuda_memcpy_d2d_async(
                            conv_state.as_mut_ptr() as *mut c_void,
                            sws.gdn_conv_snap[gdn_idx].as_ptr() as *const c_void,
                            conv_bytes,
                        )
                    },
                    "spec_restore_conv",
                )?;
                check_cuda(
                    unsafe {
                        swar_cuda_memcpy_d2d_async(
                            ssm_state.as_mut_ptr() as *mut c_void,
                            sws.gdn_ssm_snap[gdn_idx].as_ptr() as *const c_void,
                            ssm_bytes,
                        )
                    },
                    "spec_restore_ssm",
                )?;

                // 2. 受理済み n_accept トークン分のみ conv1d + gdn_chunk で状態再コミット (T-MAC 0回!)
                if n_accept > 0 {
                    check_cuda(
                        unsafe {
                            prefill_gdn_conv1d_silu_batch(
                                conv_state.as_mut_ptr(),
                                sws.gdn_saved_qkv[gdn_idx].as_ptr(),
                                ssm_conv1d.as_ptr(),
                                sws.conv_out.as_mut_ptr(),
                                n_accept as i32,
                                conv_dim as i32,
                                qkv_z_dim as i32,
                            )
                        },
                        "spec_recommit_conv1d",
                    )?;
                    check_cuda(
                        unsafe {
                            prefill_gdn_chunk(
                                sws.conv_out.as_ptr(),
                                sws.gdn_saved_qkv[gdn_idx].as_ptr(),
                                sws.gdn_saved_ba[gdn_idx].as_ptr(),
                                ssm_dt_bias.as_ptr(),
                                ssm_a.as_ptr(),
                                ssm_norm.as_ptr(),
                                ssm_state.as_mut_ptr(),
                                sws.attn_mid.as_mut_ptr(),
                                n_accept as i32,
                                conv_dim as i32,
                                qkv_z_dim as i32,
                                self.ssm_n_group as i32,
                                self.ssm_dt_rank as i32,
                                self.rms_eps,
                            )
                        },
                        "spec_recommit_gdn",
                    )?;
                }
                gdn_idx += 1;
            }
        }
        Ok(())
    }

    /// 学習済み Bottleneck EAGLE ヘッド (eagle_head.bin, 49.2 MB) を VRAM へロード
    pub fn load_eagle_head(&mut self, path: &str) -> Result<(), String> {
        use std::fs::File;
        use std::io::Read;
        let mut f = File::open(path).map_err(|e| format!("open {}: {}", path, e))?;
        let mut magic = [0u8; 4];
        f.read_exact(&mut magic).map_err(|e| format!("read magic: {}", e))?;
        if &magic != b"EAGL" {
            return Err(format!("invalid EAGLE magic: {:?}", magic));
        }
        let mut hdr = [0u8; 24];
        f.read_exact(&mut hdr).map_err(|e| format!("read hdr: {}", e))?;
        let rd_i32 = |o: usize| i32::from_le_bytes([hdr[o], hdr[o+1], hdr[o+2], hdr[o+3]]) as usize;
        let d_model  = rd_i32(0);
        let d_draft  = rd_i32(4);
        let n_head   = rd_i32(8);
        let n_kv     = rd_i32(12);
        let head_dim = rd_i32(16);
        let n_ff     = rd_i32(20);
        if d_model != self.n_embd {
            return Err(format!("EAGLE d_model {} != engine n_embd {}", d_model, self.n_embd));
        }

        fn read_u16(f: &mut File, len: usize) -> Result<DeviceBuffer<u16>, String> {
            let mut raw = vec![0u8; len * 2];
            f.read_exact(&mut raw).map_err(|e| format!("read f16: {}", e))?;
            let slice = unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const u16, len) };
            DeviceBuffer::from_slice(slice)
        }
        fn read_f32(f: &mut File, len: usize) -> Result<DeviceBuffer<f32>, String> {
            let mut raw = vec![0u8; len * 4];
            f.read_exact(&mut raw).map_err(|e| format!("read f32: {}", e))?;
            let slice = unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const f32, len) };
            DeviceBuffer::from_slice(slice)
        }

        let w_h       = read_u16(&mut f, d_draft * d_model)?;
        let w_e       = read_u16(&mut f, d_draft * d_model)?;
        let attn_norm = read_f32(&mut f, d_draft)?;
        let wq        = read_u16(&mut f, n_head * head_dim * d_draft)?;
        let wk        = read_u16(&mut f, n_kv * head_dim * d_draft)?;
        let wv        = read_u16(&mut f, n_kv * head_dim * d_draft)?;
        let wo        = read_u16(&mut f, d_draft * n_head * head_dim)?;
        let post_norm = read_f32(&mut f, d_draft)?;
        let w_gate    = read_u16(&mut f, n_ff * d_draft)?;
        let w_up_ff   = read_u16(&mut f, n_ff * d_draft)?;
        let w_down    = read_u16(&mut f, d_draft * n_ff)?;
        let out_norm  = read_f32(&mut f, d_draft)?;
        let w_out     = read_u16(&mut f, d_model * d_draft)?;

        let eagle_max_ctx = self.max_ctx.min(4096).max(512);
        self.eagle = Some(EagleHead {
            d_model,
            d_draft,
            n_head,
            n_kv,
            head_dim,
            n_ff,
            max_ctx: eagle_max_ctx,
            w_h, w_e, attn_norm, wq, wk, wv, wo, post_norm, w_gate, w_up_ff, w_down, out_norm, w_out,
            k_cache: DeviceBuffer::alloc_zeroed(n_kv * eagle_max_ctx * head_dim)?,
            v_cache: DeviceBuffer::alloc_zeroed(n_kv * eagle_max_ctx * head_dim)?,
            d_e_tmp: DeviceBuffer::alloc(d_model)?,
            d_x: DeviceBuffer::alloc(d_draft)?,
            d_xn: DeviceBuffer::alloc(d_draft)?,
            d_q: DeviceBuffer::alloc(n_head * head_dim)?,
            d_k: DeviceBuffer::alloc(n_kv * head_dim)?,
            d_v: DeviceBuffer::alloc(n_kv * head_dim)?,
            d_attn_out: DeviceBuffer::alloc(n_head * head_dim)?,
            d_ff_gate: DeviceBuffer::alloc(n_ff)?,
            d_ff_up: DeviceBuffer::alloc(n_ff)?,
            d_h_cur: DeviceBuffer::alloc(d_model)?,
            d_h_out: DeviceBuffer::alloc(d_model)?,
            d_prob: DeviceBuffer::alloc(1)?,
        });
        self.ensure_spec_ws()?;
        eprintln!(
            "Loaded EAGLE head from {} (d_draft={}, heads={}/{}, n_ff={}, max_ctx={})",
            path, d_draft, n_head, n_kv, n_ff, eagle_max_ctx
        );
        Ok(())
    }

    /// EAGLE ヘッドで n_draft トークン (1..=3) を確信度ゲーティング付き高速先読み生成 (~0.46 ms/draft)!
    /// p_max < conf_thresh のステップで即座に打ち切る (step 0 で低確信なら空返し → B=1 CUDA Graph で劣化ゼロ!)
    pub fn eagle_draft_tokens(
        &mut self,
        first_tok: u32,
        eagle_pos: usize,
        n_draft: usize,
        conf_thresh: f32,
    ) -> Result<Vec<u32>, String> {
        let eg_max_ctx = self.eagle.as_ref().ok_or("eagle not loaded")?.max_ctx;
        if eagle_pos + n_draft >= eg_max_ctx {
            return Ok(Vec::new());
        }
        let signs_embd = self.hadamard_signs.get(&self.n_embd).map_or(ptr::null(), |b| b.as_ptr());
        let out_had = self.output_head.hadamard;

        // 初期隠れ状態 h_cur <- ws.x_norm (直前の確定隠れ状態)
        let d_h_cur_ptr = self.eagle.as_ref().unwrap().d_h_cur.as_mut_ptr();
        check_cuda(
            unsafe {
                swar_cuda_memcpy_d2d_async(
                    d_h_cur_ptr as *mut c_void,
                    self.ws.x_norm.as_ptr() as *const c_void,
                    self.n_embd * std::mem::size_of::<f32>(),
                )
            },
            "eagle_init_h",
        )?;

        let mut drafts = Vec::with_capacity(n_draft);
        let mut cur_tok = first_tok;

        for step in 0..n_draft {
            let tok_i32 = [cur_tok as i32];
            self.ws.d_token_id.copy_from_host_async(&tok_i32)?;
            {
                let eg = self.eagle.as_mut().unwrap();
                // 1. cur_tok の Embedding (逆 Hadamard 済み) を取得 (6 us)
                check_cuda(
                    unsafe {
                        qwen35_pq2_0_embd_lookup(
                            self.token_embd_raw.as_ptr(),
                            self.ws.d_token_id.as_ptr(),
                            signs_embd,
                            eg.d_e_tmp.as_mut_ptr(),
                            self.n_embd as i32,
                            if self.embd_inv_hadamard { 1 } else { 0 },
                        )
                    },
                    "eagle_embd",
                )?;
                // 2. Bottleneck EAGLE 1 層フォワード (~0.15 ms)
                check_cuda(
                    unsafe {
                        eagle_step_forward(
                            eg.d_h_cur.as_ptr(),
                            eg.d_e_tmp.as_ptr(),
                            eg.w_h.as_ptr(),
                            eg.w_e.as_ptr(),
                            eg.attn_norm.as_ptr(),
                            eg.wq.as_ptr(),
                            eg.wk.as_ptr(),
                            eg.wv.as_ptr(),
                            eg.wo.as_ptr(),
                            eg.post_norm.as_ptr(),
                            eg.w_gate.as_ptr(),
                            eg.w_up_ff.as_ptr(),
                            eg.w_down.as_ptr(),
                            eg.out_norm.as_ptr(),
                            eg.w_out.as_ptr(),
                            eg.k_cache.as_mut_ptr(),
                            eg.v_cache.as_mut_ptr(),
                            eg.d_x.as_mut_ptr(),
                            eg.d_xn.as_mut_ptr(),
                            eg.d_q.as_mut_ptr(),
                            eg.d_k.as_mut_ptr(),
                            eg.d_v.as_mut_ptr(),
                            eg.d_attn_out.as_mut_ptr(),
                            eg.d_ff_gate.as_mut_ptr(),
                            eg.d_ff_up.as_mut_ptr(),
                            eg.d_h_out.as_mut_ptr(),
                            eg.d_model as i32,
                            eg.d_draft as i32,
                            eg.n_head as i32,
                            eg.n_kv as i32,
                            eg.n_ff as i32,
                            eg.max_ctx as i32,
                            (eagle_pos + step) as i32,
                        )
                    },
                    "eagle_step_forward",
                )?;
                // 次ステップ用に d_h_cur <- d_h_out
                check_cuda(
                    unsafe {
                        swar_cuda_memcpy_d2d_async(
                            eg.d_h_cur.as_mut_ptr() as *mut c_void,
                            eg.d_h_out.as_ptr() as *const c_void,
                            self.n_embd * std::mem::size_of::<f32>(),
                        )
                    },
                    "eagle_copy_h",
                )?;
            }
            // 3. 本体共有 LM Head (T-MAC 0.31 ms) + Argmax & Softmax p_max 同時算出 (~18 us)
            let h_out_ptr = self.eagle.as_ref().unwrap().d_h_out.as_ptr();
            let d_prob_ptr = self.eagle.as_mut().unwrap().d_prob.as_mut_ptr();
            self.prepare_swar_input(h_out_ptr, self.n_embd, out_had)?;
            Self::run_swar_linear(self.planes, &self.output_head, &self.ws, self.ws.logits.as_mut_ptr())?;
            check_cuda(
                unsafe {
                    eagle_argmax_prob(
                        self.ws.logits.as_ptr(),
                        self.n_vocab as i32,
                        self.ws.argmax_idx.as_mut_ptr(),
                        d_prob_ptr,
                    )
                },
                "eagle_argmax_prob",
            )?;
            let mut pred = [0i32; 1];
            let mut prob = [0.0f32; 1];
            self.ws.argmax_idx.copy_to_host_async(&mut pred)?;
            self.eagle.as_ref().unwrap().d_prob.copy_to_host_async(&mut prob)?;
            cuda_sync()?;
            if conf_thresh > 0.0 && prob[0] < conf_thresh {
                break;
            }
            cur_tok = pred[0] as u32;
            drafts.push(cur_tok);
        }
        Ok(drafts)
    }

    /// Verify 受理後、受理された最終位置 (n_accept - 1) の本物の隠れ状態 sws.x_norm を ws.x_norm へ同期!
    pub fn eagle_sync_accepted_hidden(&mut self, n_accept: usize) -> Result<(), String> {
        let sws = self.spec_ws.as_ref().ok_or("spec_ws not initialized")?;
        let src_ptr = unsafe { sws.x_norm.as_ptr().add((n_accept - 1) * self.n_embd) };
        check_cuda(
            unsafe {
                swar_cuda_memcpy_d2d_async(
                    self.ws.x_norm.as_mut_ptr() as *mut c_void,
                    src_ptr as *const c_void,
                    self.n_embd * std::mem::size_of::<f32>(),
                )
            },
            "eagle_sync_h",
        )
    }
}
