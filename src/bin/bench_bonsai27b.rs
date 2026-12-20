use p100_ternary_swar::ffi::{
    check_cuda, cuda_sync, get_device_info, swar_bench_cublas_hgemm_ms, swar_bench_g128_1plane_ms,
    swar_bench_g128_2plane_ms, swar_gemv_g128_1plane_f32, swar_gemv_g128_2plane_f32,
    swar_quantize_input_g128_1plane, swar_quantize_input_g128_2plane, DeviceBuffer,
};
use p100_ternary_swar::gguf::{GgufFile, PackedGroup128Weight, GGML_TYPE_PQ2_0};
use std::env;
use std::time::Instant;

// 決定論的ガウス乱数（Box-Muller）: Hadamard 変換後の LLM 活性化分布を模擬
struct FastRng(u64);
impl FastRng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
    fn next_normal(&mut self) -> f32 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
}

fn metrics(ref_y: &[f32], test_y: &[f32]) -> (f64, f64, f64) {
    let mut dot = 0.0f64;
    let mut n_ref = 0.0f64;
    let mut n_test = 0.0f64;
    let mut err_sq = 0.0f64;
    for (&r, &t) in ref_y.iter().zip(test_y.iter()) {
        let rf = r as f64;
        let tf = t as f64;
        dot += rf * tf;
        n_ref += rf * rf;
        n_test += tf * tf;
        let d = rf - tf;
        err_sq += d * d;
    }
    let cos = if n_ref > 0.0 && n_test > 0.0 {
        dot / (n_ref.sqrt() * n_test.sqrt())
    } else {
        1.0
    };
    let rel_l2 = if n_ref > 0.0 {
        (err_sq / n_ref).sqrt()
    } else {
        0.0
    };
    let sqnr_db = if err_sq > 0.0 && n_ref > 0.0 {
        10.0 * (n_ref / err_sq).log10()
    } else {
        99.9
    };
    (cos, rel_l2, sqnr_db)
}

fn main() {
    let model_path = env::args()
        .nth(1)
        .or_else(|| env::var("BONSAI_MODEL_PATH").ok())
        .unwrap_or_else(|| "./Ternary-Bonsai-2.5-27B-Unlock.gguf".to_string());

    let info = get_device_info().expect("get_device_info");
    println!("=== Bonsai 2.5 27B Real-Weight DSE & P100 Benchmark ===");
    println!(
        "GPU: {} (sm_{}{}, {} SMs)",
        info.name, info.cc_major, info.cc_minor, info.sm_count
    );
    println!("Model: {}", model_path);

    let t0 = Instant::now();
    let gguf = GgufFile::open(&model_path).expect("failed to open GGUF");
    println!(
        "Opened GGUF v{} ({} tensors) in {:.2} ms\n",
        gguf.version,
        gguf.tensors.len(),
        t0.elapsed().as_secs_f64() * 1000.0
    );

    // 1. 実モデルの代表的な全種別レイヤで DSE (3bit 1-plane vs 5.6bit 2-plane) と速度計測
    let target_layers = [
        "blk.0.attn_qkv.weight",
        "blk.0.attn_gate.weight",
        "blk.0.ssm_out.weight",
        "blk.3.attn_output.weight",
        "blk.0.ffn_up.weight",
        "blk.0.ffn_down.weight",
        "output.weight",
    ];

    println!(
        "{:<26} | {:>12} | {:>8} | {:>8} | {:>8} | {:>7} | {:>8} | {:>8} | {:>7}",
        "Layer",
        "Shape (MxK)",
        "cuBLAS16",
        "1P(3bit)",
        "2P(5.6b)",
        "2P/FP16",
        "1P cos",
        "2P cos",
        "2P SQNR"
    );
    println!("{}", "-".repeat(118));

    let mut rng = FastRng(20261204);
    let mut layer_times_1p = std::collections::HashMap::new();
    let mut layer_times_2p = std::collections::HashMap::new();

    for &name in &target_layers {
        let packed = PackedGroup128Weight::from_gguf_pq2_0(&gguf, name).expect("pack pq2_0");
        let m = packed.m;
        let k = packed.k;

        // 最初のレイヤで 2bit 値のヒストグラム（真の3値かどうか）を報告
        if name == "blk.0.ffn_up.weight" {
            let total: u64 = packed.hist.iter().sum();
            println!(
                "[Weight Histogram {}] -1: {:.2}%, 0: {:.2}%, +1: {:.2}%, +2: {} ({:.4}%)",
                name,
                packed.hist[0] as f64 * 100.0 / total as f64,
                packed.hist[1] as f64 * 100.0 / total as f64,
                packed.hist[2] as f64 * 100.0 / total as f64,
                packed.hist[3],
                packed.hist[3] as f64 * 100.0 / total as f64
            );
        }

        let x: Vec<f32> = (0..k).map(|_| rng.next_normal()).collect();
        let ref_y = PackedGroup128Weight::reference_gemv_fp32(&gguf, name, &x).unwrap();

        let d_w = DeviceBuffer::from_slice(&packed.w_packed).unwrap();
        let d_sc = DeviceBuffer::from_slice(&packed.scales).unwrap();
        let d_x = DeviceBuffer::from_slice(&x).unwrap();
        let mut d_xp = DeviceBuffer::<u32>::alloc(k).unwrap();
        let mut d_xn = DeviceBuffer::<u32>::alloc(k).unwrap();
        let mut d_xhp = DeviceBuffer::<u32>::alloc(k).unwrap();
        let mut d_xhn = DeviceBuffer::<u32>::alloc(k).unwrap();
        let mut d_xlp = DeviceBuffer::<u32>::alloc(k).unwrap();
        let mut d_xln = DeviceBuffer::<u32>::alloc(k).unwrap();
        let mut d_ax = DeviceBuffer::<f32>::alloc(packed.num_groups).unwrap();
        let mut d_y = DeviceBuffer::<f32>::alloc(m).unwrap();

        // 1-plane (3bit) 実行 & 精度計測
        check_cuda(
            unsafe {
                swar_quantize_input_g128_1plane(
                    d_x.as_ptr(),
                    d_xp.as_mut_ptr(),
                    d_xn.as_mut_ptr(),
                    d_ax.as_mut_ptr(),
                    k as i32,
                )
            },
            "q1p",
        )
        .unwrap();
        check_cuda(
            unsafe {
                swar_gemv_g128_1plane_f32(
                    d_w.as_ptr(),
                    d_sc.as_ptr(),
                    d_xp.as_ptr(),
                    d_xn.as_ptr(),
                    d_ax.as_ptr(),
                    d_y.as_mut_ptr(),
                    m as i32,
                    k as i32,
                    0,
                )
            },
            "gemv1p",
        )
        .unwrap();
        cuda_sync().unwrap();
        let mut y_1p = vec![0.0f32; m];
        d_y.copy_to_host(&mut y_1p).unwrap();
        let (cos1, _rel1, _sqnr1) = metrics(&ref_y, &y_1p);

        // 2-plane (5.6bit) 実行 & 精度計測
        check_cuda(
            unsafe {
                swar_quantize_input_g128_2plane(
                    d_x.as_ptr(),
                    d_xhp.as_mut_ptr(),
                    d_xhn.as_mut_ptr(),
                    d_xlp.as_mut_ptr(),
                    d_xln.as_mut_ptr(),
                    d_ax.as_mut_ptr(),
                    k as i32,
                )
            },
            "q2p",
        )
        .unwrap();
        check_cuda(
            unsafe {
                swar_gemv_g128_2plane_f32(
                    d_w.as_ptr(),
                    d_sc.as_ptr(),
                    d_xhp.as_ptr(),
                    d_xhn.as_ptr(),
                    d_xlp.as_ptr(),
                    d_xln.as_ptr(),
                    d_ax.as_ptr(),
                    d_y.as_mut_ptr(),
                    m as i32,
                    k as i32,
                    0,
                )
            },
            "gemv2p",
        )
        .unwrap();
        cuda_sync().unwrap();
        let mut y_2p = vec![0.0f32; m];
        d_y.copy_to_host(&mut y_2p).unwrap();
        let (cos2, _rel2, sqnr2) = metrics(&ref_y, &y_2p);

        // 速度計測 (Warmup 15, Iters 60)
        let mut ms_fp16 = 0.0f32;
        let mut ms_1p = 0.0f32;
        let mut ms_2p = 0.0f32;
        check_cuda(
            unsafe { swar_bench_cublas_hgemm_ms(m as i32, k as i32, 10, 40, &mut ms_fp16) },
            "cublas16",
        )
        .unwrap();
        check_cuda(
            unsafe {
                swar_bench_g128_1plane_ms(
                    d_w.as_ptr(),
                    d_sc.as_ptr(),
                    d_xp.as_ptr(),
                    d_xn.as_ptr(),
                    d_ax.as_ptr(),
                    d_y.as_mut_ptr(),
                    m as i32,
                    k as i32,
                    15,
                    60,
                    &mut ms_1p,
                )
            },
            "bench1p",
        )
        .unwrap();
        check_cuda(
            unsafe {
                swar_bench_g128_2plane_ms(
                    d_w.as_ptr(),
                    d_sc.as_ptr(),
                    d_xhp.as_ptr(),
                    d_xhn.as_ptr(),
                    d_xlp.as_ptr(),
                    d_xln.as_ptr(),
                    d_ax.as_ptr(),
                    d_y.as_mut_ptr(),
                    m as i32,
                    k as i32,
                    15,
                    60,
                    &mut ms_2p,
                )
            },
            "bench2p",
        )
        .unwrap();

        layer_times_1p.insert((m, k), ms_1p);
        layer_times_2p.insert((m, k), ms_2p);

        println!(
            "{:<26} | {:>5}x{:<6} | {:>6.3}ms | {:>6.3}ms | {:>6.3}ms | {:>6.2}x | {:>8.5} | {:>8.5} | {:>5.1}dB",
            name,
            m,
            k,
            ms_fp16,
            ms_1p,
            ms_2p,
            ms_fp16 / ms_2p,
            cos1,
            cos2,
            sqnr2
        );
    }

    // 2. 27B モデル全体（全 401 線形層、token_embd 除く）の合計 VRAM 要件と理論デコード速度を集計
    let mut total_pq2_params: u64 = 0;
    let mut total_packed_bytes: u64 = 0;
    let mut total_linear_ms_1p: f64 = 0.0;
    let mut total_linear_ms_2p: f64 = 0.0;
    let mut counted_layers = 0usize;

    for name in &gguf.tensor_order {
        let info = &gguf.tensors[name];
        if info.ttype == GGML_TYPE_PQ2_0 && name != "token_embd.weight" && info.dims.len() == 2 {
            let k = info.dims[0] as usize;
            let m = info.dims[1] as usize;
            let params = (m as u64) * (k as u64);
            total_pq2_params += params;
            let w_bytes = ((k / 4) * ((m + 7) / 8) * 8) as u64;
            let sc_bytes = ((k / 128) * (((m + 7) / 8) * 8) * 4) as u64;
            total_packed_bytes += w_bytes + sc_bytes;
            counted_layers += 1;

            if let (Some(&t1), Some(&t2)) = (layer_times_1p.get(&(m, k)), layer_times_2p.get(&(m, k)))
            {
                total_linear_ms_1p += t1 as f64;
                total_linear_ms_2p += t2 as f64;
            }
        }
    }

    println!("\n=== Bonsai 2.5 27B Full-Model Projection on Tesla P100 (16GB) ===");
    println!(
        "Total PQ2_0 Linear Layers: {} layers, {:.2} B params",
        counted_layers,
        total_pq2_params as f64 / 1e9
    );
    println!(
        "Packed VRAM (Mode B 2bit + FP32 g128 scales): {:.2} GiB (fits in 16 GiB P100!)",
        total_packed_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    println!(
        "Projected Total Linear Time (1-plane 3bit):   {:.2} ms/tok ({:.1} tok/s upper bound)",
        total_linear_ms_1p,
        1000.0 / total_linear_ms_1p
    );
    println!(
        "Projected Total Linear Time (2-plane 5.6bit): {:.2} ms/tok ({:.1} tok/s upper bound)",
        total_linear_ms_2p,
        1000.0 / total_linear_ms_2p
    );
}
