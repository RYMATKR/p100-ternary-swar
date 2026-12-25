use std::ffi::{c_char, c_int, c_void, CStr};
use std::marker::PhantomData;
use std::ptr;

#[link(name = "swar_kernels", kind = "static")]
extern "C" {
    pub fn swar_cuda_malloc(ptr: *mut *mut c_void, bytes: usize) -> c_int;
    pub fn swar_cuda_free(ptr: *mut c_void) -> c_int;
    pub fn swar_cuda_memcpy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> c_int;
    pub fn swar_cuda_memcpy_h2d_async(dst: *mut c_void, src: *const c_void, bytes: usize) -> c_int;
    pub fn swar_cuda_memcpy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> c_int;
    pub fn swar_cuda_memcpy_d2h_async(dst: *mut c_void, src: *const c_void, bytes: usize) -> c_int;
    pub fn swar_cuda_sync() -> c_int;
    pub fn swar_stream_init() -> c_int;
    pub fn swar_aux_fork() -> c_int;
    pub fn swar_aux_join() -> c_int;
    pub fn swar_graph_begin_capture() -> c_int;
    pub fn swar_graph_end_capture(out_graph_exec: *mut *mut c_void) -> c_int;
    pub fn swar_graph_launch(graph_exec: *mut c_void) -> c_int;
    pub fn swar_graph_destroy(graph_exec: *mut c_void) -> c_int;
    pub fn swar_cuda_device_info(
        name_buf: *mut c_char,
        name_len: c_int,
        cc_major: *mut c_int,
        cc_minor: *mut c_int,
        sm_count: *mut c_int,
    ) -> c_int;

    pub fn swar_quantize_input_3bit(
        d_x: *const f32,
        d_x_pos: *mut u32,
        d_x_neg: *mut u32,
        d_alpha_x: *mut f32,
        k: c_int,
    ) -> c_int;

    pub fn swar_gemv_modeA_f32(
        d_w_packed: *const u32,
        d_x_pos: *const u32,
        d_x_neg: *const u32,
        d_alpha_x: *const f32,
        d_w_scales: *const f32,
        d_y: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;

    pub fn swar_gemv_modeA_i32(
        d_w_packed: *const u32,
        d_x_pos: *const u32,
        d_x_neg: *const u32,
        d_y_int: *mut i32,
        m: c_int,
        k: c_int,
    ) -> c_int;

    pub fn swar_gemv_modeB_f32(
        d_w_packed_b: *const u32,
        d_x_pos: *const u32,
        d_x_neg: *const u32,
        d_alpha_x: *const f32,
        d_w_scales: *const f32,
        d_y: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;

    pub fn swar_gemv_modeB_i32(
        d_w_packed_b: *const u32,
        d_x_pos: *const u32,
        d_x_neg: *const u32,
        d_y_int: *mut i32,
        m: c_int,
        k: c_int,
    ) -> c_int;

    pub fn swar_gemv_modeB_splitk_f32(
        d_w_packed_b: *const u32,
        d_x_pos: *const u32,
        d_x_neg: *const u32,
        d_alpha_x: *const f32,
        d_w_scales: *const f32,
        d_y: *mut f32,
        m: c_int,
        k: c_int,
        split_k: c_int,
        use_smem_expand: c_int,
    ) -> c_int;

    pub fn swar_bench_cublas_sgemm_ms(
        m: c_int,
        k: c_int,
        warmup: c_int,
        iters: c_int,
        out_ms: *mut f32,
    ) -> c_int;

    pub fn swar_bench_cublas_hgemm_ms(
        m: c_int,
        k: c_int,
        warmup: c_int,
        iters: c_int,
        out_ms: *mut f32,
    ) -> c_int;

    pub fn swar_bench_modeA_ms(
        d_w_packed: *const u32,
        d_x_pos: *const u32,
        d_x_neg: *const u32,
        d_alpha_x: *const f32,
        d_w_scales: *const f32,
        d_y: *mut f32,
        m: c_int,
        k: c_int,
        warmup: c_int,
        iters: c_int,
        out_ms: *mut f32,
    ) -> c_int;

    pub fn swar_bench_modeB_ms(
        d_w_packed_b: *const u32,
        d_x_pos: *const u32,
        d_x_neg: *const u32,
        d_alpha_x: *const f32,
        d_w_scales: *const f32,
        d_y: *mut f32,
        m: c_int,
        k: c_int,
        split_k: c_int,
        use_smem_expand: c_int,
        warmup: c_int,
        iters: c_int,
        out_ms: *mut f32,
    ) -> c_int;

    pub fn swar_quantize_input_g128_1plane(
        d_x: *const f32,
        d_x_pos: *mut u32,
        d_x_neg: *mut u32,
        d_alpha_x_groups: *mut f32,
        k: c_int,
    ) -> c_int;

    pub fn swar_quantize_input_g128_2plane(
        d_x: *const f32,
        d_x_hi_pos: *mut u32,
        d_x_hi_neg: *mut u32,
        d_x_lo_pos: *mut u32,
        d_x_lo_neg: *mut u32,
        d_alpha_x_groups: *mut f32,
        k: c_int,
    ) -> c_int;

    pub fn swar_gemv_g128_1plane_f32(
        d_w_packed_b: *const u32,
        d_w_scales: *const u16,
        d_x_pos: *const u32,
        d_x_neg: *const u32,
        d_alpha_x_groups: *const f32,
        d_y: *mut f32,
        m: c_int,
        k: c_int,
        split_k: c_int,
    ) -> c_int;

    pub fn swar_gemv_g128_2plane_f32(
        d_w_packed_b: *const u32,
        d_w_scales: *const u16,
        d_x_hi_pos: *const u32,
        d_x_hi_neg: *const u32,
        d_x_lo_pos: *const u32,
        d_x_lo_neg: *const u32,
        d_alpha_x_groups: *const f32,
        d_y: *mut f32,
        m: c_int,
        k: c_int,
        split_k: c_int,
    ) -> c_int;

    pub fn swar_bench_g128_1plane_ms(
        d_w_packed_b: *const u32,
        d_w_scales: *const u16,
        d_x_pos: *const u32,
        d_x_neg: *const u32,
        d_alpha_x_groups: *const f32,
        d_y: *mut f32,
        m: c_int,
        k: c_int,
        warmup: c_int,
        iters: c_int,
        out_ms: *mut f32,
    ) -> c_int;

    pub fn swar_bench_g128_2plane_ms(
        d_w_packed_b: *const u32,
        d_w_scales: *const u16,
        d_x_hi_pos: *const u32,
        d_x_hi_neg: *const u32,
        d_x_lo_pos: *const u32,
        d_x_lo_neg: *const u32,
        d_alpha_x_groups: *const f32,
        d_y: *mut f32,
        m: c_int,
        k: c_int,
        warmup: c_int,
        iters: c_int,
        out_ms: *mut f32,
    ) -> c_int;

    pub fn swar_cuda_memset_zero(ptr: *mut c_void, bytes: usize) -> c_int;

    pub fn qwen35_rms_norm(d_x: *const f32, d_w: *const f32, d_out: *mut f32, n: c_int, eps: f32) -> c_int;
    pub fn qwen35_add_rms_norm(d_x: *mut f32, d_res: *const f32, d_w: *const f32, d_out: *mut f32, n: c_int, eps: f32) -> c_int;
    pub fn qwen35_hadamard_fwd(d_in: *const f32, d_signs: *const f32, d_out: *mut f32, n: c_int) -> c_int;
    pub fn qwen35_hadamard_fwd_and_zero(
        d_in: *const f32,
        d_signs: *const f32,
        d_out: *mut f32,
        n: c_int,
        d_zero_buf: *mut f32,
        zero_n: c_int,
    ) -> c_int;
    pub fn qwen35_swiglu_hadamard_zero(
        d_gate: *const f32,
        d_up: *const f32,
        d_signs: *const f32,
        d_out: *mut f32,
        n: c_int,
        d_zero_buf: *mut f32,
        zero_n: c_int,
    ) -> c_int;
    pub fn qwen35_add_rms_norm_hadamard_zero(
        d_x: *mut f32,
        d_res: *const f32,
        d_w: *const f32,
        d_signs: *const f32,
        d_x_norm_out: *mut f32,
        d_x_rot_out: *mut f32,
        n: c_int,
        eps: f32,
        d_zero_buf: *mut f32,
        zero_n: c_int,
    ) -> c_int;
    pub fn qwen35_hadamard_inv(d_in: *const f32, d_signs: *const f32, d_out: *mut f32, n: c_int) -> c_int;
    pub fn qwen35_hadamard_to_f16(d_in: *const f32, d_signs: *const f32, d_out_f16: *mut u16, n: c_int) -> c_int;
    pub fn qwen35_f32_to_f16(d_in: *const f32, d_out_f16: *mut u16, n: c_int) -> c_int;
    pub fn half2_gemv_g128_f32(
        d_w_packed_b: *const u32,
        d_w_scales: *const u16,
        d_x_f16: *const u16,
        d_y: *mut f32,
        m: c_int,
        k: c_int,
        split_k: c_int,
    ) -> c_int;
    pub fn tmac_lut_gemv_g128_f32(
        d_w_b0_15: *const u32,
        d_w_b16_23: *const u32,
        d_w_b24_25: *const u16,
        d_w_scales: *const u16,
        d_x: *const f32,
        d_y: *mut f32,
        m: c_int,
        k: c_int,
        split_k: c_int,
    ) -> c_int;
    pub fn tmac_lut_gemv_g128_f32_ex(
        d_w_b0_15: *const u32,
        d_w_b16_23: *const u32,
        d_w_b24_25: *const u16,
        d_w_scales: *const u16,
        d_x: *const f32,
        d_y: *mut f32,
        m: c_int,
        k: c_int,
        split_k: c_int,
        skip_memset: c_int,
    ) -> c_int;
    pub fn tmac_lut_gemv_g128_3ldg_f32(
        d_w_b0_15: *const u32,
        d_w_b16_23: *const u32,
        d_w_b24_25_sc: *const u32,
        d_x: *const f32,
        d_y: *mut f32,
        m: c_int,
        k: c_int,
        split_k: c_int,
        skip_memset: c_int,
    ) -> c_int;
    pub fn qwen35_hadamard_quant_g128_1plane(
        d_in: *const f32,
        d_signs: *const f32,
        d_x_pos: *mut u32,
        d_x_neg: *mut u32,
        d_alpha_x: *mut f32,
        n: c_int,
    ) -> c_int;
    pub fn qwen35_hadamard_quant_g128_2plane(
        d_in: *const f32,
        d_signs: *const f32,
        d_x_hi_pos: *mut u32,
        d_x_hi_neg: *mut u32,
        d_x_lo_pos: *mut u32,
        d_x_lo_neg: *mut u32,
        d_alpha_x: *mut f32,
        n: c_int,
    ) -> c_int;
    pub fn qwen35_gdn_permute_v_grouped(d_in: *const f32, d_out: *mut f32, hd: c_int, nk: c_int, rep: c_int) -> c_int;
    pub fn qwen35_add_inplace(d_dst: *mut f32, d_src: *const f32, n: c_int) -> c_int;
    pub fn qwen35_swiglu(d_gate: *const f32, d_up: *const f32, d_out: *mut f32, n: c_int) -> c_int;
    pub fn qwen35_f32_gemv(d_w: *const f32, d_x: *const f32, d_y: *mut f32, m: c_int, k: c_int) -> c_int;
    pub fn qwen35_f16_gemv(d_w_f16: *const u16, d_x: *const f32, d_y: *mut f32, m: c_int, k: c_int) -> c_int;
    pub fn qwen35_f16_gemv_aux(d_w_f16: *const u16, d_x: *const f32, d_y: *mut f32, m: c_int, k: c_int) -> c_int;
    pub fn qwen35_gdn_conv1d_silu(
        d_conv_state: *mut f32,
        d_qkv_new: *const f32,
        d_conv_weight: *const f32,
        d_conv_out: *mut f32,
        conv_dim: c_int,
    ) -> c_int;
    pub fn qwen35_gdn_step_fused(
        d_conv_qkv: *const f32,
        d_z_gate: *const f32,
        d_beta_raw: *const f32,
        d_alpha_raw: *const f32,
        d_dt_bias: *const f32,
        d_ssm_a: *const f32,
        d_ssm_norm_w: *const f32,
        d_ssm_state_f16: *mut u16,
        d_out: *mut f32,
        num_k_heads: c_int,
        num_v_heads: c_int,
        eps: f32,
    ) -> c_int;
    pub fn qwen35_gdn_step_1pass_permute(
        d_conv_qkv: *const f32,
        d_z_gate: *const f32,
        d_beta_raw: *const f32,
        d_alpha_raw: *const f32,
        d_dt_bias: *const f32,
        d_ssm_a: *const f32,
        d_ssm_norm_w: *const f32,
        d_ssm_state_f16: *mut u16,
        d_tmp_raw: *mut f32,
        d_out_perm: *mut f32,
        num_k_heads: c_int,
        num_v_heads: c_int,
        eps: f32,
    ) -> c_int;
    pub fn qwen35_full_attn_qkv_prep(
        d_qg_full: *const f32,
        d_k_in: *const f32,
        d_v_in: *const f32,
        d_q_norm_w: *const f32,
        d_k_norm_w: *const f32,
        d_q_out: *mut f32,
        d_gate_out: *mut f32,
        d_k_cache: *mut u32,
        d_v_cache: *mut u32,
        d_k_scales: *mut u16,
        d_v_scales: *mut u16,
        d_k_page_min: *mut u16,
        d_k_page_max: *mut u16,
        n_head: c_int,
        n_head_kv: c_int,
        head_dim: c_int,
        n_rot: c_int,
        max_ctx: c_int,
        d_pos: *const c_int,
        freq_base: f32,
        eps: f32,
    ) -> c_int;
    pub fn qwen35_full_attn_decode(
        d_q: *const f32,
        d_gate: *const f32,
        d_k_cache: *const u32,
        d_v_cache: *const u32,
        d_k_scales: *const u16,
        d_v_scales: *const u16,
        d_k_page_min: *const u16,
        d_k_page_max: *const u16,
        d_out: *mut f32,
        n_head: c_int,
        n_head_kv: c_int,
        head_dim: c_int,
        max_ctx: c_int,
        d_pos: *const c_int,
        sparse_budget: c_int,
    ) -> c_int;
    pub fn qwen35_argmax(d_x: *const f32, n: c_int, d_out_idx: *mut c_int) -> c_int;
    pub fn qwen35_pq2_0_embd_lookup(
        d_embd_raw: *const u8,
        d_token_id: *const c_int,
        d_signs: *const f32,
        d_x_out: *mut f32,
        n_embd: c_int,
        apply_inv_hadamard: c_int,
    ) -> c_int;

    // Hybrid Chunked Prefill FFI
    pub fn prefill_tmac_prefetch_tile(
        d_w_b0_15: *const u32,
        d_w_b16_23: *const u32,
        d_w_b24_25_sc: *const u32,
        d_w_f16_slot: *mut u16,
        row_start: c_int,
        m_tile: c_int,
        m: c_int,
        k: c_int,
        slot: c_int,
    ) -> c_int;
    pub fn prefill_tmac_gemm_prefetched(
        d_w_f16_slot: *const u16,
        d_x_f16: *const u16,
        d_y_f16_tmp: *mut u16,
        d_y_f32_opt: *mut f32,
        b: c_int,
        row_start: c_int,
        m_tile: c_int,
        m: c_int,
        k: c_int,
        slot: c_int,
        convert_f32_now: c_int,
    ) -> c_int;
    pub fn prefill_add_rms_norm_batch_f16res(
        d_x: *mut f32,
        d_res_f16: *const u16,
        d_w: *const f32,
        d_out: *mut f32,
        b: c_int,
        n: c_int,
        eps: f32,
    ) -> c_int;
    pub fn prefill_swiglu_hadamard_to_f16_from_f16(
        d_gate_up_f16: *const u16,
        d_signs: *const f32,
        d_out_f16: *mut u16,
        b: c_int,
        n_ff: c_int,
    ) -> c_int;
    pub fn prefill_tmac_gemm_f32(
        d_w_b0_15: *const u32,
        d_w_b16_23: *const u32,
        d_w_b24_25_sc: *const u32,
        d_x_f16: *const u16,
        d_w_f16_tmp: *mut u16,
        d_y_f16_tmp: *mut u16,
        d_y_f32: *mut f32,
        b: c_int,
        m: c_int,
        k: c_int,
        max_tile_m: c_int,
    ) -> c_int;
    pub fn prefill_f16_gemm_f32(
        d_w_f16_rm: *const u16,
        d_x_f16: *const u16,
        d_y_f16_tmp: *mut u16,
        d_y_f32: *mut f32,
        b: c_int,
        m: c_int,
        k: c_int,
    ) -> c_int;
    pub fn prefill_pq2_0_embd_batch(
        d_embd_raw: *const u8,
        d_token_ids: *const c_int,
        d_signs: *const f32,
        d_x_out: *mut f32,
        b: c_int,
        n_embd: c_int,
        apply_inv_hadamard: c_int,
    ) -> c_int;
    pub fn prefill_rms_norm_batch(
        d_x: *const f32,
        d_w: *const f32,
        d_out: *mut f32,
        b: c_int,
        n: c_int,
        eps: f32,
    ) -> c_int;
    pub fn prefill_add_rms_norm_batch(
        d_x: *mut f32,
        d_res: *const f32,
        d_w: *const f32,
        d_out: *mut f32,
        b: c_int,
        n: c_int,
        eps: f32,
    ) -> c_int;
    pub fn prefill_hadamard_to_f16_batch(
        d_in: *const f32,
        d_signs: *const f32,
        d_out_f16: *mut u16,
        b: c_int,
        n: c_int,
    ) -> c_int;
    pub fn prefill_f32_to_f16_batch(
        d_in: *const f32,
        d_out_f16: *mut u16,
        b: c_int,
        n: c_int,
    ) -> c_int;
    pub fn prefill_swiglu_hadamard_to_f16_batch(
        d_gate_up: *const f32,
        d_signs: *const f32,
        d_out_f16: *mut u16,
        b: c_int,
        n_ff: c_int,
    ) -> c_int;
    pub fn prefill_gdn_conv1d_silu_batch(
        d_conv_state: *mut f32,
        d_qkv_z_batch: *const f32,
        d_conv_weight: *const f32,
        d_conv_out_batch: *mut f32,
        b: c_int,
        conv_dim: c_int,
        qkv_z_stride: c_int,
    ) -> c_int;
    pub fn prefill_gdn_chunk(
        d_conv_out_batch: *const f32,
        d_qkv_z_batch: *const f32,
        d_beta_alpha_batch: *const f32,
        d_dt_bias: *const f32,
        d_ssm_a: *const f32,
        d_ssm_norm_w: *const f32,
        d_ssm_state_f16: *mut u16,
        d_out_perm_batch: *mut f32,
        b: c_int,
        conv_dim: c_int,
        qkv_z_stride: c_int,
        num_k_heads: c_int,
        num_v_heads: c_int,
        eps: f32,
    ) -> c_int;
    pub fn prefill_full_attn_qkv_prep_batch(
        d_qkv_full_batch: *const f32,
        d_q_norm_w: *const f32,
        d_k_norm_w: *const f32,
        d_q_out_batch: *mut f32,
        d_gate_out_batch: *mut f32,
        d_k_cache: *mut u32,
        d_v_cache: *mut u32,
        d_k_scales: *mut u16,
        d_v_scales: *mut u16,
        d_k_page_min: *mut u16,
        d_k_page_max: *mut u16,
        b: c_int,
        n_head: c_int,
        n_head_kv: c_int,
        head_dim: c_int,
        n_rot: c_int,
        max_ctx: c_int,
        start_pos: c_int,
        freq_base: f32,
        eps: f32,
    ) -> c_int;
    pub fn prefill_full_attn_causal(
        d_q_batch: *const f32,
        d_gate_batch: *const f32,
        d_k_cache: *const u32,
        d_v_cache: *const u32,
        d_k_scales: *const u16,
        d_v_scales: *const u16,
        d_out_batch: *mut f32,
        b: c_int,
        n_head: c_int,
        n_head_kv: c_int,
        max_ctx: c_int,
        start_pos: c_int,
    ) -> c_int;

    // Speculative Decoding (Batch-B Verify) FFI
    pub fn tmac_lut_gemv_g128_3ldg_batch_f32(
        d_w_b0_15: *const u32,
        d_w_b16_23: *const u32,
        d_w_b24_25_sc: *const u32,
        d_x: *const f32,
        d_y: *mut f32,
        b: c_int,
        m: c_int,
        k: c_int,
    ) -> c_int;
    pub fn verify_hadamard_f32_batch(
        d_in: *const f32,
        d_signs: *const f32,
        d_out: *mut f32,
        b: c_int,
        n: c_int,
    ) -> c_int;
    pub fn verify_swiglu_hadamard_f32_batch(
        d_gate_up: *const f32,
        d_signs: *const f32,
        d_out: *mut f32,
        b: c_int,
        n_ff: c_int,
    ) -> c_int;
    pub fn verify_f16_gemv_batch(
        d_w_f16: *const u16,
        d_x_batch: *const f32,
        d_y_batch: *mut f32,
        b: c_int,
        m: c_int,
        k: c_int,
    ) -> c_int;
    pub fn verify_argmax_batch(
        d_logits: *const f32,
        b: c_int,
        n_vocab: c_int,
        d_out_ids: *mut c_int,
    ) -> c_int;
    pub fn swar_cuda_memcpy_d2d_async(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
    ) -> c_int;

    // Bottleneck EAGLE Draft Head FFI
    pub fn eagle_step_forward(
        d_h_in: *const f32,
        d_e_in: *const f32,
        d_w_h: *const u16,
        d_w_e: *const u16,
        d_attn_norm: *const f32,
        d_wq: *const u16,
        d_wk: *const u16,
        d_wv: *const u16,
        d_wo: *const u16,
        d_post_norm: *const f32,
        d_w_gate: *const u16,
        d_w_up_ff: *const u16,
        d_w_down: *const u16,
        d_out_norm: *const f32,
        d_w_out: *const u16,
        d_k_cache: *mut u16,
        d_v_cache: *mut u16,
        d_x: *mut f32,
        d_xn: *mut f32,
        d_q: *mut f32,
        d_k: *mut f32,
        d_v: *mut f32,
        d_attn_out: *mut f32,
        d_ff_gate: *mut f32,
        d_ff_up: *mut f32,
        d_h_out: *mut f32,
        d_model: c_int,
        d_draft: c_int,
        n_head: c_int,
        n_kv: c_int,
        n_ff: c_int,
        max_ctx: c_int,
        pos: c_int,
    ) -> c_int;
    pub fn eagle_argmax_prob(
        d_logits: *const f32,
        n_vocab: c_int,
        d_out_idx: *mut c_int,
        d_out_prob: *mut f32,
    ) -> c_int;

    // Muse-Glimmer-1.5-30B 専用 CUDA オペレータ群
    pub fn mg_fwht512_zero(
        d_x: *const f32,
        d_signs512: *const f32,
        d_out: *mut f32,
        n: c_int,
        d_y_zero: *mut f32,
        y_len: c_int,
    ) -> c_int;
    pub fn mg_swiglu_fwht512_zero(
        d_gate: *const f32,
        d_up: *const f32,
        d_signs512: *const f32,
        d_out: *mut f32,
        n_ff: c_int,
        d_y_zero: *mut f32,
        y_len: c_int,
    ) -> c_int;
    pub fn mg_q4_0_gemv_f32(
        d_q_data: *const u32,
        d_scales: *const u16,
        d_x: *const f32,
        d_y: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    pub fn mg_q8_0_gemv_f32(
        d_q_data: *const u32,
        d_scales: *const u16,
        d_x: *const f32,
        d_y: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    pub fn mg_q4_0_embd_norm_lookup(
        d_embd_q: *const u32,
        d_embd_s: *const u16,
        d_token_id: *const c_int,
        d_out: *mut f32,
        k: c_int,
        eps: f32,
    ) -> c_int;
    pub fn mg_centered_rms_norm(
        d_x: *const f32,
        d_w: *const f32,
        d_out: *mut f32,
        n: c_int,
        eps: f32,
    ) -> c_int;
    pub fn mg_post_norm_add_next_norm(
        d_x: *mut f32,
        d_proj: *const f32,
        d_w_post: *const f32,
        d_w_next: *const f32,
        d_out_next: *mut f32,
        n: c_int,
        eps_post: f32,
        eps_next: f32,
        next_is_centered: c_int,
    ) -> c_int;
    pub fn mg_qk_norm_rope_kv_write(
        d_qkvg: *const f32,
        d_q_out: *mut f32,
        d_k_cache: *mut u16,
        d_v_cache: *mut u16,
        n_head: c_int,
        n_head_kv: c_int,
        head_dim: c_int,
        kv_cap: c_int,
        is_full: c_int,
        d_pos: *const c_int,
        rope_theta: f32,
        rms_eps: f32,
        qk_scale_factor: f32,
    ) -> c_int;
    pub fn mg_attn_decode_gated(
        d_q: *const f32,
        d_gate: *const f32,
        d_k_cache: *const u16,
        d_v_cache: *const u16,
        d_attn_out: *mut f32,
        n_head: c_int,
        n_head_kv: c_int,
        kv_cap: c_int,
        is_full: c_int,
        d_pos: *const c_int,
    ) -> c_int;
    pub fn mg_attn_decode_gated_splitkv(
        d_q: *const f32,
        d_gate: *const f32,
        d_k_cache: *const u16,
        d_v_cache: *const u16,
        d_part_m: *mut f32,
        d_part_l: *mut f32,
        d_part_o: *mut f32,
        d_attn_out: *mut f32,
        n_head: c_int,
        n_head_kv: c_int,
        kv_cap: c_int,
        is_full: c_int,
        d_pos: *const c_int,
    ) -> c_int;
    pub fn mg_logit_softcap(
        d_logits: *mut f32,
        n_vocab: c_int,
        output_multiplier: f32,
        softcap: f32,
    ) -> c_int;
    pub fn mg_set_tok_pos(
        d_tok: *mut c_int,
        d_pos: *mut c_int,
        tok: c_int,
        pos: c_int,
    ) -> c_int;
    pub fn mg_q4_0_gemm_f32(
        d_q_data: *const u32,
        d_scales: *const u16,
        d_x_f16: *const u16,
        d_w_f16_tmp: *mut u16,
        d_y_f16_tmp: *mut u16,
        d_y_f32: *mut f32,
        b: c_int,
        m: c_int,
        k: c_int,
        max_tile_m: c_int,
        use_fp32_accum: c_int,
    ) -> c_int;
    pub fn mg_q8_0_gemm_f32(
        d_q_data: *const u32,
        d_scales: *const u16,
        d_x_f16: *const u16,
        d_w_f16_tmp: *mut u16,
        d_y_f16_tmp: *mut u16,
        d_y_f32: *mut f32,
        b: c_int,
        m: c_int,
        k: c_int,
        max_tile_m: c_int,
        use_fp32_accum: c_int,
    ) -> c_int;
    pub fn mg_q4_0_embd_norm_batch(
        d_embd_q: *const u32,
        d_embd_s: *const u16,
        d_tokens: *const c_int,
        d_out: *mut f32,
        b: c_int,
        k: c_int,
        eps: f32,
    ) -> c_int;
    pub fn mg_centered_rms_norm_batch(
        d_x: *const f32,
        d_w: *const f32,
        d_out: *mut f32,
        b: c_int,
        n: c_int,
        eps: f32,
    ) -> c_int;
    pub fn mg_post_norm_add_next_norm_batch(
        d_x: *mut f32,
        d_proj: *const f32,
        d_w_post: *const f32,
        d_w_next: *const f32,
        d_out_next: *mut f32,
        b: c_int,
        n: c_int,
        eps_post: f32,
        eps_next: f32,
        next_is_centered: c_int,
    ) -> c_int;
    pub fn mg_fwht512_to_f16_batch(
        d_x: *const f32,
        d_signs512: *const f32,
        d_out_f16: *mut u16,
        b: c_int,
        n: c_int,
    ) -> c_int;
    pub fn mg_swiglu_to_f16_batch(
        d_gate_up: *const f32,
        d_signs512: *const f32,
        d_out_f16: *mut u16,
        b: c_int,
        n_ff: c_int,
        apply_fwht: c_int,
    ) -> c_int;
    pub fn mg_qk_norm_rope_kv_write_batch(
        d_qkvg: *const f32,
        d_q_out: *mut f32,
        d_k_cache: *mut u16,
        d_v_cache: *mut u16,
        b: c_int,
        n_head: c_int,
        n_head_kv: c_int,
        head_dim: c_int,
        kv_cap: c_int,
        is_full: c_int,
        start_pos: c_int,
        rope_theta: f32,
        rms_eps: f32,
        qk_scale_factor: f32,
    ) -> c_int;
    pub fn mg_attn_prefill_gated_batch(
        d_q: *const f32,
        d_qkvg: *const f32,
        d_k_cache: *const u16,
        d_v_cache: *const u16,
        d_attn_out: *mut f32,
        b: c_int,
        n_head: c_int,
        n_head_kv: c_int,
        kv_cap: c_int,
        is_full: c_int,
        start_pos: c_int,
    ) -> c_int;

    // DFlash-2 & Outer-Product H2 Batch-B Verify FFI
    pub fn mg_f32_to_f16_scaled_batch(
        d_in: *const f32,
        d_out: *mut u16,
        b: c_int,
        k: c_int,
        scale: f32,
    ) -> c_int;
    pub fn mg_fwht512_batch_f32(
        d_x: *const f32,
        d_signs512: *const f32,
        d_out: *mut f32,
        b: c_int,
        n: c_int,
    ) -> c_int;
    pub fn mg_swiglu_fwht512_batch_f32(
        d_gate_up: *const f32,
        d_signs512: *const f32,
        d_out_f32: *mut f32,
        b: c_int,
        n_ff: c_int,
        apply_fwht: c_int,
    ) -> c_int;
    pub fn mg_swiglu_to_f16_scaled_batch(
        d_gate_up: *const f32,
        d_out_f16: *mut u16,
        b: c_int,
        n_ff: c_int,
        scale: f32,
    ) -> c_int;
    pub fn mg_q4_0_outer_h2_gemm_f32(
        d_q_data: *const u32,
        d_scales: *const u16,
        d_x_f16_scaled: *const u16,
        d_y_f32: *mut f32,
        b: c_int,
        m: c_int,
        k: c_int,
    ) -> c_int;
    pub fn mg_q8_0_outer_h2_gemm_f32(
        d_q_data: *const u32,
        d_scales: *const u16,
        d_x_f16_scaled: *const u16,
        d_y_f32: *mut f32,
        b: c_int,
        m: c_int,
        k: c_int,
    ) -> c_int;
    pub fn mg_tmac_lut_batch_f32(
        d_w_b0_15: *const u32,
        d_w_b16_23: *const u32,
        d_w_b24_25_sc: *const u32,
        d_x: *const f32,
        d_y: *mut f32,
        b: c_int,
        m: c_int,
        k: c_int,
    ) -> c_int;
    pub fn mg_attn_verify_gated_splitkv(
        d_q: *const f32,
        d_qkvg: *const f32,
        d_k_cache: *const u16,
        d_v_cache: *const u16,
        d_part_m: *mut f32,
        d_part_l: *mut f32,
        d_part_o: *mut f32,
        d_attn_out: *mut f32,
        b: c_int,
        n_head: c_int,
        n_head_kv: c_int,
        kv_cap: c_int,
        is_full: c_int,
        start_pos: c_int,
    ) -> c_int;
    pub fn mg_extract_aux_to_f16(
        d_x: *const f32,
        d_aux_f16: *mut u16,
        b: c_int,
        n_embd: c_int,
        slot_idx: c_int,
        num_taps: c_int,
        scale: f32,
    ) -> c_int;
    pub fn df2_rms_norm_batch(
        d_x: *const f32,
        d_w: *const f32,
        d_out: *mut f32,
        b: c_int,
        n: c_int,
        eps: f32,
    ) -> c_int;
    pub fn df2_add_rms_norm_batch(
        d_x: *mut f32,
        d_res: *const f32,
        d_w: *const f32,
        d_out: *mut f32,
        b: c_int,
        n: c_int,
        eps: f32,
    ) -> c_int;
    pub fn df2_grouped_conv_batch(
        d_x: *const f32,
        d_delta: *const f32,
        d_base: *const f32,
        d_out: *mut f32,
        b: c_int,
        h: c_int,
        group_size: c_int,
        taps: c_int,
        side: c_int,
    ) -> c_int;
    pub fn df2_ctx_k_norm_rope_kv_write(
        d_kv_in: *const f32,
        d_k_norm_w: *const f32,
        d_k_cache: *mut u16,
        d_v_cache: *mut u16,
        num_ctx: c_int,
        n_head_kv: c_int,
        head_dim: c_int,
        kv_cap: c_int,
        start_pos: c_int,
        rope_theta: f32,
        eps: f32,
    ) -> c_int;
    pub fn df2_query_qk_norm_rope(
        d_qkv: *const f32,
        d_q_norm_w: *const f32,
        d_k_norm_w: *const f32,
        d_q_out: *mut f32,
        d_k_q_f16: *mut u16,
        d_v_q_f16: *mut u16,
        b: c_int,
        n_head: c_int,
        n_head_kv: c_int,
        head_dim: c_int,
        start_pos: c_int,
        rope_theta: f32,
        eps: f32,
    ) -> c_int;
    pub fn df2_attn_noncausal_splitkv(
        d_q: *const f32,
        d_k_ctx: *const u16,
        d_v_ctx: *const u16,
        d_k_q: *const u16,
        d_v_q: *const u16,
        d_part_m: *mut f32,
        d_part_l: *mut f32,
        d_part_o: *mut f32,
        d_attn_out: *mut f32,
        b: c_int,
        n_head: c_int,
        n_head_kv: c_int,
        kv_cap: c_int,
        ctx_len: c_int,
    ) -> c_int;
    pub fn df2_topk16_batch(
        d_logits: *const f32,
        d_tmp_vals: *mut f32,
        d_tmp_ids: *mut c_int,
        d_out_vals: *mut f32,
        d_out_ids: *mut c_int,
        k_slots: c_int,
        n_vocab: c_int,
        top_k: c_int,
    ) -> c_int;
    pub fn df2_candidate_select_walk(
        d_pred_q: *const u32,
        d_pred_s: *const u16,
        d_succ_q: *const u32,
        d_succ_s: *const u16,
        d_h_proj: *const f32,
        d_cand_ids: *const c_int,
        d_unary_vals: *const f32,
        anchor_tok: c_int,
        k_slots: c_int,
        rank: c_int,
        top_k: c_int,
        n_vocab: c_int,
        d_out_tokens: *mut c_int,
    ) -> c_int;
    pub fn df2_set_draft_inputs(
        d_tokens: *mut c_int,
        d_ctx_len: *mut c_int,
        d_anchor: *mut c_int,
        anchor_tok: c_int,
        mask_tok: c_int,
        b: c_int,
        ctx_len: c_int,
    ) -> c_int;
    pub fn df2_set_verify_inputs4(
        d_tokens: *mut c_int,
        d_start_pos: *mut c_int,
        t0: c_int,
        t1: c_int,
        t2: c_int,
        t3: c_int,
        b: c_int,
        start_pos: c_int,
    ) -> c_int;
    pub fn df2_set_i32_scalar(d_dst: *mut c_int, val: c_int) -> c_int;
    pub fn mg_qk_norm_rope_kv_write_batch_dpos(
        d_qkvg: *const f32,
        d_q_out: *mut f32,
        d_k_cache: *mut u16,
        d_v_cache: *mut u16,
        b: c_int,
        n_head: c_int,
        n_head_kv: c_int,
        head_dim: c_int,
        kv_cap: c_int,
        is_full: c_int,
        d_start_pos: *const c_int,
        rope_theta: f32,
        rms_eps: f32,
        qk_scale_factor: f32,
    ) -> c_int;
    pub fn mg_attn_verify_gated_splitkv_dpos(
        d_q: *const f32,
        d_qkvg: *const f32,
        d_k_cache: *const u16,
        d_v_cache: *const u16,
        d_part_m: *mut f32,
        d_part_l: *mut f32,
        d_part_o: *mut f32,
        d_attn_out: *mut f32,
        b: c_int,
        n_head: c_int,
        n_head_kv: c_int,
        kv_cap: c_int,
        is_full: c_int,
        d_start_pos: *const c_int,
    ) -> c_int;
    pub fn df2_query_qk_norm_rope_dpos(
        d_qkv: *const f32,
        d_q_norm_w: *const f32,
        d_k_norm_w: *const f32,
        d_q_out: *mut f32,
        d_k_q_f16: *mut u16,
        d_v_q_f16: *mut u16,
        b: c_int,
        n_head: c_int,
        n_head_kv: c_int,
        head_dim: c_int,
        d_start_pos: *const c_int,
        rope_theta: f32,
        eps: f32,
    ) -> c_int;
    pub fn df2_attn_noncausal_splitkv_dctx(
        d_q: *const f32,
        d_k_ctx: *const u16,
        d_v_ctx: *const u16,
        d_k_q: *const u16,
        d_v_q: *const u16,
        d_part_m: *mut f32,
        d_part_l: *mut f32,
        d_part_o: *mut f32,
        d_attn_out: *mut f32,
        b: c_int,
        n_head: c_int,
        n_head_kv: c_int,
        kv_cap: c_int,
        d_ctx_len: *const c_int,
    ) -> c_int;
    pub fn df2_candidate_select_walk_danchor(
        d_pred_q: *const u32,
        d_pred_s: *const u16,
        d_succ_q: *const u32,
        d_succ_s: *const u16,
        d_h_proj: *const f32,
        d_cand_ids: *const c_int,
        d_unary_vals: *const f32,
        d_anchor_tok: *const c_int,
        k_slots: c_int,
        rank: c_int,
        top_k: c_int,
        n_vocab: c_int,
        d_out_tokens: *mut c_int,
    ) -> c_int;

    // Loyal Puli 1.5 (TQ1_G + Q4_1 + per-channel in_scale FWHT-512) CUDA オペレータ群
    pub fn puli_scale_fwht512_batch_f32(
        d_x: *const f32,
        d_in_scale: *const f32,
        d_out: *mut f32,
        b: c_int,
        n: c_int,
    ) -> c_int;
    pub fn puli_scale_fwht512_to_f16_batch(
        d_x: *const f32,
        d_in_scale: *const f32,
        d_out_f16: *mut u16,
        b: c_int,
        n: c_int,
    ) -> c_int;
    pub fn puli_swiglu_scale_fwht512_batch_f32(
        d_gate: *const f32,
        d_up: *const f32,
        d_in_scale: *const f32,
        d_out: *mut f32,
        b: c_int,
        n_ff: c_int,
    ) -> c_int;
    pub fn puli_swiglu_scale_fwht512_to_f16_batch(
        d_gate: *const f32,
        d_up: *const f32,
        d_in_scale: *const f32,
        d_out_f16: *mut u16,
        b: c_int,
        n_ff: c_int,
    ) -> c_int;
    pub fn puli_tq1g_gemv_f32(
        d_w_lo: *const u32,
        d_w_hi: *const u32,
        d_meta: *const u32,
        d_x: *const f32,
        d_y: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    pub fn puli_tq1g_batch_gemv_f32(
        d_w_lo: *const u32,
        d_w_hi: *const u32,
        d_meta: *const u32,
        d_x_batch: *const f32,
        d_y_batch: *mut f32,
        b: c_int,
        m: c_int,
        k: c_int,
    ) -> c_int;
    pub fn puli_tq1g_gemm_f32(
        d_w_lo: *const u32,
        d_w_hi: *const u32,
        d_meta: *const u32,
        d_x_f16: *const u16,
        d_w_f16_tmp: *mut u16,
        d_y_f16_tmp: *mut u16,
        d_y_f32: *mut f32,
        b: c_int,
        m: c_int,
        k: c_int,
        max_tile_m: c_int,
        use_fp32_accum: c_int,
    ) -> c_int;
    pub fn puli_q4_1_gemv_f32(
        d_q_data: *const u32,
        d_dm: *const u32,
        d_x: *const f32,
        d_y: *mut f32,
        m: c_int,
        k: c_int,
    ) -> c_int;
    pub fn puli_q4_1_batch_gemv_f32(
        d_q_data: *const u32,
        d_dm: *const u32,
        d_x_batch: *const f32,
        d_y_batch: *mut f32,
        b: c_int,
        m: c_int,
        k: c_int,
    ) -> c_int;
    pub fn puli_q4_1_gemm_f32(
        d_q_data: *const u32,
        d_dm: *const u32,
        d_x_f16: *const u16,
        d_w_f16_tmp: *mut u16,
        d_y_f16_tmp: *mut u16,
        d_y_f32: *mut f32,
        b: c_int,
        m: c_int,
        k: c_int,
        max_tile_m: c_int,
        use_fp32_accum: c_int,
    ) -> c_int;
    pub fn puli_q4_1_embd_rot_norm_batch(
        d_embd_q: *const u32,
        d_embd_dm: *const u32,
        d_embd_in_scale: *const f32,
        d_tokens: *const c_int,
        d_out: *mut f32,
        b: c_int,
        k: c_int,
        eps: f32,
    ) -> c_int;
    pub fn puli_pack_strided_f32(
        d_src: *const f32,
        d_dst: *mut f32,
        b: c_int,
        m: c_int,
        dst_offset: c_int,
        dst_stride: c_int,
    ) -> c_int;

    // Muse Glimmer Full-Attention 専用 Group-32 Q4_0 KV キャッシュ FFI (64K〜128K 対応)
    pub fn mg_qk_norm_kv_write_q4_full(
        d_qkvg: *const f32,
        d_q_out: *mut f32,
        d_k_q4: *mut u16,
        d_k_s: *mut u16,
        d_v_q4: *mut u16,
        d_v_s: *mut u16,
        n_head: c_int,
        n_head_kv: c_int,
        head_dim: c_int,
        kv_cap: c_int,
        d_pos: *const c_int,
        rms_eps: f32,
        qk_scale_factor: f32,
    ) -> c_int;
    pub fn mg_qk_norm_kv_write_q4_full_batch(
        d_qkvg: *const f32,
        d_q_out: *mut f32,
        d_k_q4: *mut u16,
        d_k_s: *mut u16,
        d_v_q4: *mut u16,
        d_v_s: *mut u16,
        b: c_int,
        n_head: c_int,
        n_head_kv: c_int,
        head_dim: c_int,
        kv_cap: c_int,
        start_pos: c_int,
        rms_eps: f32,
        qk_scale_factor: f32,
    ) -> c_int;
    pub fn mg_qk_norm_kv_write_q4_full_batch_dpos(
        d_qkvg: *const f32,
        d_q_out: *mut f32,
        d_k_q4: *mut u16,
        d_k_s: *mut u16,
        d_v_q4: *mut u16,
        d_v_s: *mut u16,
        b: c_int,
        n_head: c_int,
        n_head_kv: c_int,
        head_dim: c_int,
        kv_cap: c_int,
        d_start_pos: *const c_int,
        rms_eps: f32,
        qk_scale_factor: f32,
    ) -> c_int;
    pub fn mg_attn_decode_q4_full_splitkv(
        d_q: *const f32,
        d_gate: *const f32,
        d_k_q4: *const u16,
        d_k_s: *const u16,
        d_v_q4: *const u16,
        d_v_s: *const u16,
        d_part_m: *mut f32,
        d_part_l: *mut f32,
        d_part_o: *mut f32,
        d_attn_out: *mut f32,
        n_head: c_int,
        n_head_kv: c_int,
        kv_cap: c_int,
        d_pos: *const c_int,
    ) -> c_int;
    pub fn mg_attn_verify_q4_full_splitkv_dpos(
        d_q: *const f32,
        d_qkvg: *const f32,
        d_k_q4: *const u16,
        d_k_s: *const u16,
        d_v_q4: *const u16,
        d_v_s: *const u16,
        d_part_m: *mut f32,
        d_part_l: *mut f32,
        d_part_o: *mut f32,
        d_attn_out: *mut f32,
        b: c_int,
        n_head: c_int,
        n_head_kv: c_int,
        kv_cap: c_int,
        d_start_pos: *const c_int,
    ) -> c_int;
    pub fn mg_attn_prefill_q4_full_batch(
        d_q: *const f32,
        d_qkvg: *const f32,
        d_k_q4: *const u16,
        d_k_s: *const u16,
        d_v_q4: *const u16,
        d_v_s: *const u16,
        d_attn_out: *mut f32,
        b: c_int,
        n_head: c_int,
        n_head_kv: c_int,
        kv_cap: c_int,
        start_pos: c_int,
    ) -> c_int;
}

pub fn check_cuda(code: c_int, ctx: &str) -> Result<(), String> {
    if code == 0 {
        Ok(())
    } else {
        Err(format!("CUDA error {} in {}", code, ctx))
    }
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub name: String,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub sm_count: i32,
}

pub fn get_device_info() -> Result<DeviceInfo, String> {
    let mut buf = [0u8; 256];
    let mut major = 0;
    let mut minor = 0;
    let mut sms = 0;
    let code = unsafe {
        swar_cuda_device_info(
            buf.as_mut_ptr() as *mut c_char,
            buf.len() as c_int,
            &mut major,
            &mut minor,
            &mut sms,
        )
    };
    check_cuda(code, "swar_cuda_device_info")?;
    let name = unsafe { CStr::from_ptr(buf.as_ptr() as *const c_char) }
        .to_string_lossy()
        .into_owned();
    Ok(DeviceInfo {
        name,
        cc_major: major,
        cc_minor: minor,
        sm_count: sms,
    })
}

/// RAII 管理される GPU デバイスメモリバッファ
pub struct DeviceBuffer<T: Copy> {
    ptr: *mut T,
    len: usize,
    _marker: PhantomData<T>,
}

impl<T: Copy> DeviceBuffer<T> {
    pub fn alloc(len: usize) -> Result<Self, String> {
        let mut raw: *mut c_void = ptr::null_mut();
        let bytes = len.max(1) * std::mem::size_of::<T>();
        let code = unsafe { swar_cuda_malloc(&mut raw, bytes) };
        check_cuda(code, "swar_cuda_malloc")?;
        Ok(Self {
            ptr: raw as *mut T,
            len,
            _marker: PhantomData,
        })
    }

    pub fn alloc_zeroed(len: usize) -> Result<Self, String> {
        let buf = Self::alloc(len)?;
        let bytes = len.max(1) * std::mem::size_of::<T>();
        let code = unsafe { swar_cuda_memset_zero(buf.ptr as *mut c_void, bytes) };
        check_cuda(code, "swar_cuda_memset_zero")?;
        Ok(buf)
    }

    pub fn from_slice(data: &[T]) -> Result<Self, String> {
        let buf = Self::alloc(data.len())?;
        buf.copy_from_host(data)?;
        Ok(buf)
    }

    pub fn copy_from_host(&self, data: &[T]) -> Result<(), String> {
        assert_eq!(data.len(), self.len);
        if self.len == 0 {
            return Ok(());
        }
        let bytes = self.len * std::mem::size_of::<T>();
        let code = unsafe {
            swar_cuda_memcpy_h2d(self.ptr as *mut c_void, data.as_ptr() as *const c_void, bytes)
        };
        check_cuda(code, "swar_cuda_memcpy_h2d")
    }

    pub fn copy_from_host_async(&self, data: &[T]) -> Result<(), String> {
        assert_eq!(data.len(), self.len);
        if self.len == 0 {
            return Ok(());
        }
        let bytes = self.len * std::mem::size_of::<T>();
        let code = unsafe {
            swar_cuda_memcpy_h2d_async(self.ptr as *mut c_void, data.as_ptr() as *const c_void, bytes)
        };
        check_cuda(code, "swar_cuda_memcpy_h2d_async")
    }

    pub fn copy_to_host(&self, out: &mut [T]) -> Result<(), String> {
        assert_eq!(out.len(), self.len);
        if self.len == 0 {
            return Ok(());
        }
        let bytes = self.len * std::mem::size_of::<T>();
        let code = unsafe {
            swar_cuda_memcpy_d2h(out.as_mut_ptr() as *mut c_void, self.ptr as *const c_void, bytes)
        };
        check_cuda(code, "swar_cuda_memcpy_d2h")
    }

    pub fn copy_to_host_async(&self, out: &mut [T]) -> Result<(), String> {
        assert_eq!(out.len(), self.len);
        if self.len == 0 {
            return Ok(());
        }
        let bytes = self.len * std::mem::size_of::<T>();
        let code = unsafe {
            swar_cuda_memcpy_d2h_async(out.as_mut_ptr() as *mut c_void, self.ptr as *const c_void, bytes)
        };
        check_cuda(code, "swar_cuda_memcpy_d2h_async")
    }

    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    pub fn as_mut_ptr(&self) -> *mut T {
        self.ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }
}

unsafe impl<T: Copy> Send for DeviceBuffer<T> {}

impl<T: Copy> Drop for DeviceBuffer<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = swar_cuda_free(self.ptr as *mut c_void);
            }
        }
    }
}

pub fn cuda_sync() -> Result<(), String> {
    check_cuda(unsafe { swar_cuda_sync() }, "swar_cuda_sync")
}
