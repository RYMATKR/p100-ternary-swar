use p100_ternary_swar::cpu_ref::ternary_gemv_f32_cpu;
use p100_ternary_swar::ffi::{
    check_cuda, cuda_sync, get_device_info, swar_bench_cublas_hgemm_ms, swar_bench_cublas_sgemm_ms,
    swar_bench_modeA_ms, swar_bench_modeB_ms, swar_gemv_modeB_splitk_f32,
    swar_quantize_input_3bit, DeviceBuffer,
};
use p100_ternary_swar::packer::{PackedWeightModeA, PackedWeightModeB};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

fn main() {
    let info = get_device_info().expect("get_device_info");
    println!(
        "=== P100 Ternary SWAR Microbenchmark ===\nGPU: {} (sm_{}{}, {} SMs, HBM2 Peak: 732 GB/s)\n",
        info.name, info.cc_major, info.cc_minor, info.sm_count
    );

    // LLM 標準レイヤ形状 (M x K)
    let shapes = [
        ("4096x4096 (QKV/O)", 4096usize, 4096usize),
        ("11008x4096 (MLP Up)", 11008, 4096),
        ("4096x11008 (MLP Dn)", 4096, 11008),
        ("14336x4096 (L3 Up)", 14336, 4096),
        ("4096x14336 (L3 Dn)", 4096, 14336),
        ("32000x4096 (LMHead)", 32000, 4096),
    ];

    let warmup = 20;
    let iters = 100;

    println!(
        "{:<20} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9} | {:>8}",
        "Shape (M x K)",
        "cuBLAS32",
        "cuBLAS16",
        "ModeA",
        "ModeB-1",
        "ModeB-SKr",
        "ModeB-SKs",
        "vs FP16"
    );
    println!("{}", "-".repeat(102));

    let mut csv_lines = vec![
        "shape,M,K,cublas_fp32_ms,cublas_fp16_ms,modeA_ms,modeB_nosplit_ms,modeB_splitk_reg_ms,modeB_splitk_smem_ms,modeB_bw_gbs,modeB_tops,speedup_vs_fp16,speedup_vs_fp32".to_string()
    ];

    for (label, m, k) in shapes {
        let mut rng = StdRng::seed_from_u64((m * 31 + k) as u64);
        let weights: Vec<i8> = (0..m * k)
            .map(|_| match rng.gen_range(0..3) {
                0 => -1,
                1 => 0,
                _ => 1,
            })
            .collect();
        let x: Vec<f32> = (0..k).map(|_| rng.gen_range(-3.0f32..3.0f32)).collect();
        let w_scales: Vec<f32> = (0..m).map(|_| rng.gen_range(0.05f32..0.2f32)).collect();

        let packed_a = PackedWeightModeA::pack(&weights, m, k);
        let packed_b = PackedWeightModeB::pack(&weights, m, k);

        let d_wa = DeviceBuffer::from_slice(&packed_a.data).unwrap();
        let d_wb = DeviceBuffer::from_slice(&packed_b.data).unwrap();
        let d_x = DeviceBuffer::from_slice(&x).unwrap();
        let mut d_x_pos = DeviceBuffer::<u32>::alloc(k).unwrap();
        let mut d_x_neg = DeviceBuffer::<u32>::alloc(k).unwrap();
        let mut d_alpha_x = DeviceBuffer::<f32>::alloc(1).unwrap();
        let d_w_scales = DeviceBuffer::from_slice(&w_scales).unwrap();
        let mut d_y = DeviceBuffer::<f32>::alloc(m).unwrap();

        check_cuda(
            unsafe {
                swar_quantize_input_3bit(
                    d_x.as_ptr(),
                    d_x_pos.as_mut_ptr(),
                    d_x_neg.as_mut_ptr(),
                    d_alpha_x.as_mut_ptr(),
                    k as i32,
                )
            },
            "quant",
        )
        .unwrap();

        // Split-K 版の事前正当性確認 (最初の1回)
        let (_, expected_f32, _) = ternary_gemv_f32_cpu(&weights, &x, &w_scales, m, k);
        check_cuda(
            unsafe {
                swar_gemv_modeB_splitk_f32(
                    d_wb.as_ptr(),
                    d_x_pos.as_ptr(),
                    d_x_neg.as_ptr(),
                    d_alpha_x.as_ptr(),
                    d_w_scales.as_ptr(),
                    d_y.as_mut_ptr(),
                    m as i32,
                    k as i32,
                    0, // auto split_k
                    1, // smem expand
                )
            },
            "verify_splitk",
        )
        .unwrap();
        cuda_sync().unwrap();
        let mut gpu_y = vec![0.0f32; m];
        d_y.copy_to_host(&mut gpu_y).unwrap();
        for row in 0..m {
            let err = (gpu_y[row] - expected_f32[row]).abs();
            let tol = 1e-3f32.max(expected_f32[row].abs() * 1e-4);
            assert!(
                err <= tol,
                "Split-K mismatch on {} row {}: gpu={} cpu={}",
                label,
                row,
                gpu_y[row],
                expected_f32[row]
            );
        }

        // ベンチマーク実行
        let mut fp32_ms = 0.0f32;
        let mut fp16_ms = 0.0f32;
        let mut mode_a_ms = 0.0f32;
        let mut mode_b1_ms = 0.0f32;
        let mut mode_b_skr_ms = 0.0f32;
        let mut mode_b_sks_ms = 0.0f32;

        check_cuda(
            unsafe { swar_bench_cublas_sgemm_ms(m as i32, k as i32, warmup, iters, &mut fp32_ms) },
            "cublas_fp32",
        )
        .unwrap();
        check_cuda(
            unsafe { swar_bench_cublas_hgemm_ms(m as i32, k as i32, warmup, iters, &mut fp16_ms) },
            "cublas_fp16",
        )
        .unwrap();
        check_cuda(
            unsafe {
                swar_bench_modeA_ms(
                    d_wa.as_ptr(),
                    d_x_pos.as_ptr(),
                    d_x_neg.as_ptr(),
                    d_alpha_x.as_ptr(),
                    d_w_scales.as_ptr(),
                    d_y.as_mut_ptr(),
                    m as i32,
                    k as i32,
                    warmup,
                    iters,
                    &mut mode_a_ms,
                )
            },
            "bench_modeA",
        )
        .unwrap();
        check_cuda(
            unsafe {
                swar_bench_modeB_ms(
                    d_wb.as_ptr(),
                    d_x_pos.as_ptr(),
                    d_x_neg.as_ptr(),
                    d_alpha_x.as_ptr(),
                    d_w_scales.as_ptr(),
                    d_y.as_mut_ptr(),
                    m as i32,
                    k as i32,
                    1, // split_k = 1 (no split)
                    0, // reg expand
                    warmup,
                    iters,
                    &mut mode_b1_ms,
                )
            },
            "bench_modeB_1",
        )
        .unwrap();
        check_cuda(
            unsafe {
                swar_bench_modeB_ms(
                    d_wb.as_ptr(),
                    d_x_pos.as_ptr(),
                    d_x_neg.as_ptr(),
                    d_alpha_x.as_ptr(),
                    d_w_scales.as_ptr(),
                    d_y.as_mut_ptr(),
                    m as i32,
                    k as i32,
                    0, // auto split_k
                    0, // reg expand
                    warmup,
                    iters,
                    &mut mode_b_skr_ms,
                )
            },
            "bench_modeB_skr",
        )
        .unwrap();
        check_cuda(
            unsafe {
                swar_bench_modeB_ms(
                    d_wb.as_ptr(),
                    d_x_pos.as_ptr(),
                    d_x_neg.as_ptr(),
                    d_alpha_x.as_ptr(),
                    d_w_scales.as_ptr(),
                    d_y.as_mut_ptr(),
                    m as i32,
                    k as i32,
                    0, // auto split_k
                    1, // smem expand
                    warmup,
                    iters,
                    &mut mode_b_sks_ms,
                )
            },
            "bench_modeB_sks",
        )
        .unwrap();

        let best_b_ms = mode_b_skr_ms.min(mode_b_sks_ms);
        let bytes_b = packed_b.bytes() as f64 + (k * 8 + m * 8) as f64;
        let bw_gbs = (bytes_b / 1e9) / (best_b_ms as f64 / 1e3);
        let ops = 2.0 * (m as f64) * (k as f64);
        let tops = (ops / 1e12) / (best_b_ms as f64 / 1e3);
        let vs_fp16 = fp16_ms / best_b_ms;
        let vs_fp32 = fp32_ms / best_b_ms;

        println!(
            "{:<20} | {:>7.3}ms | {:>7.3}ms | {:>7.3}ms | {:>7.3}ms | {:>7.3}ms | {:>7.3}ms | {:>6.2}x ({:.0} GB/s, {:.2} TOPS)",
            label,
            fp32_ms,
            fp16_ms,
            mode_a_ms,
            mode_b1_ms,
            mode_b_skr_ms,
            mode_b_sks_ms,
            vs_fp16,
            bw_gbs,
            tops
        );

        csv_lines.push(format!(
            "{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.2},{:.3},{:.3},{:.3}",
            label,
            m,
            k,
            fp32_ms,
            fp16_ms,
            mode_a_ms,
            mode_b1_ms,
            mode_b_skr_ms,
            mode_b_sks_ms,
            bw_gbs,
            tops,
            vs_fp16,
            vs_fp32
        ));
    }

    println!("\n=== CSV OUTPUT ===");
    for line in &csv_lines {
        println!("{}", line);
    }
}
