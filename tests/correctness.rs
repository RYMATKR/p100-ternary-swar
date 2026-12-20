use p100_ternary_swar::cpu_ref::{quantize_input_3bit_cpu, ternary_gemv_f32_cpu};
use p100_ternary_swar::ffi::{
    check_cuda, cuda_sync, get_device_info, swar_gemv_modeA_f32, swar_gemv_modeA_i32,
    swar_gemv_modeB_f32, swar_gemv_modeB_i32, swar_quantize_input_3bit, DeviceBuffer,
};
use p100_ternary_swar::packer::{PackedWeightModeA, PackedWeightModeB};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

fn run_modeA_case(m: usize, k: usize, seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed);
    let weights: Vec<i8> = (0..m * k)
        .map(|_| match rng.gen_range(0..3) {
            0 => -1,
            1 => 0,
            _ => 1,
        })
        .collect();
    let x: Vec<f32> = (0..k).map(|_| rng.gen_range(-5.0f32..5.0f32)).collect();
    let w_scales: Vec<f32> = (0..m).map(|_| rng.gen_range(0.01f32..0.5f32)).collect();

    // CPU リファレンス計算
    let (expected_i32, expected_f32, expected_alpha) =
        ternary_gemv_f32_cpu(&weights, &x, &w_scales, m, k);

    // Mode A パッキング
    let packed = PackedWeightModeA::pack(&weights, m, k);

    // GPU 転送 & 実行
    let d_w = DeviceBuffer::from_slice(&packed.data).expect("alloc d_w");
    let d_x = DeviceBuffer::from_slice(&x).expect("alloc d_x");
    let mut d_x_pos = DeviceBuffer::<u32>::alloc(k).expect("alloc d_x_pos");
    let mut d_x_neg = DeviceBuffer::<u32>::alloc(k).expect("alloc d_x_neg");
    let mut d_alpha_x = DeviceBuffer::<f32>::alloc(1).expect("alloc d_alpha_x");
    let d_w_scales = DeviceBuffer::from_slice(&w_scales).expect("alloc d_w_scales");
    let mut d_y_i32 = DeviceBuffer::<i32>::alloc(m).expect("alloc d_y_i32");
    let mut d_y_f32 = DeviceBuffer::<f32>::alloc(m).expect("alloc d_y_f32");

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
        "swar_quantize_input_3bit",
    )
    .unwrap();

    check_cuda(
        unsafe {
            swar_gemv_modeA_i32(
                d_w.as_ptr(),
                d_x_pos.as_ptr(),
                d_x_neg.as_ptr(),
                d_y_i32.as_mut_ptr(),
                m as i32,
                k as i32,
            )
        },
        "swar_gemv_modeA_i32",
    )
    .unwrap();

    check_cuda(
        unsafe {
            swar_gemv_modeA_f32(
                d_w.as_ptr(),
                d_x_pos.as_ptr(),
                d_x_neg.as_ptr(),
                d_alpha_x.as_ptr(),
                d_w_scales.as_ptr(),
                d_y_f32.as_mut_ptr(),
                m as i32,
                k as i32,
            )
        },
        "swar_gemv_modeA_f32",
    )
    .unwrap();

    cuda_sync().unwrap();

    let mut gpu_alpha = [0.0f32; 1];
    let mut gpu_i32 = vec![0i32; m];
    let mut gpu_f32 = vec![0.0f32; m];
    d_alpha_x.copy_to_host(&mut gpu_alpha).unwrap();
    d_y_i32.copy_to_host(&mut gpu_i32).unwrap();
    d_y_f32.copy_to_host(&mut gpu_f32).unwrap();

    assert!(
        (gpu_alpha[0] - expected_alpha).abs() < 1e-6,
        "alpha_x mismatch: gpu={} cpu={}",
        gpu_alpha[0],
        expected_alpha
    );

    // 厳密整数内積は 1 ビットの狂いもなく完全一致 (誤差 0)
    let mut int_mismatches = 0;
    for row in 0..m {
        if gpu_i32[row] != expected_i32[row] {
            if int_mismatches < 5 {
                eprintln!(
                    "[M={}, K={}] i32 mismatch at row {}: gpu={} cpu={}",
                    m, k, row, gpu_i32[row], expected_i32[row]
                );
            }
            int_mismatches += 1;
        }
    }
    assert_eq!(
        int_mismatches, 0,
        "M={}, K={}: {} integer mismatches",
        m, k, int_mismatches
    );

    // FP32 スケール出力も相対誤差 1e-5 以内
    let mut max_err = 0.0f32;
    for row in 0..m {
        let err = (gpu_f32[row] - expected_f32[row]).abs();
        if err > max_err {
            max_err = err;
        }
        let tol = 1e-4f32.max(expected_f32[row].abs() * 1e-5);
        assert!(
            err <= tol,
            "[M={}, K={}] f32 mismatch at row {}: gpu={} cpu={} err={}",
            m,
            k,
            row,
            gpu_f32[row],
            expected_f32[row],
            err
        );
    }

    println!(
        "PASS [M={:5}, K={:5}] exact i32 match (0 diff), max f32 abs err = {:.3e}",
        m, k, max_err
    );
}

#[test]
fn test_device_info() {
    let info = get_device_info().expect("get_device_info failed");
    println!(
        "GPU: {} (sm_{}{}, {} SMs)",
        info.name, info.cc_major, info.cc_minor, info.sm_count
    );
    assert!(info.sm_count > 0);
}

#[test]
fn test_modeA_correctness_various_shapes() {
    // 端数・奇数 K・小規模・LLM 標準サイズまで網羅検証
    let shapes = [
        (8, 2, 1),
        (13, 17, 2),          // M が 8 の倍数でない + K が奇数
        (64, 255, 3),         // TILE_K - 1
        (1024, 256, 4),       // ちょうど 1 Block x 1 Tile
        (1031, 513, 5),       // Block 境界 + Tile 境界 + 奇数 K
        (4096, 4096, 6),      // LLM QKV / O 層標準
        (11008, 4096, 7),     // LLM MLP Gate/Up 層標準
        (4096, 11008, 8),     // LLM MLP Down 層標準
    ];

    for &(m, k, seed) in &shapes {
        run_modeA_case(m, k, seed);
    }
}

fn run_modeB_case(m: usize, k: usize, seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed);
    let weights: Vec<i8> = (0..m * k)
        .map(|_| match rng.gen_range(0..3) {
            0 => -1,
            1 => 0,
            _ => 1,
        })
        .collect();
    let x: Vec<f32> = (0..k).map(|_| rng.gen_range(-5.0f32..5.0f32)).collect();
    let w_scales: Vec<f32> = (0..m).map(|_| rng.gen_range(0.01f32..0.5f32)).collect();

    let (expected_i32, expected_f32, _) = ternary_gemv_f32_cpu(&weights, &x, &w_scales, m, k);
    let packed = PackedWeightModeB::pack(&weights, m, k);

    let d_w = DeviceBuffer::from_slice(&packed.data).expect("alloc d_w_b");
    let d_x = DeviceBuffer::from_slice(&x).expect("alloc d_x");
    let mut d_x_pos = DeviceBuffer::<u32>::alloc(k).expect("alloc d_x_pos");
    let mut d_x_neg = DeviceBuffer::<u32>::alloc(k).expect("alloc d_x_neg");
    let mut d_alpha_x = DeviceBuffer::<f32>::alloc(1).expect("alloc d_alpha_x");
    let d_w_scales = DeviceBuffer::from_slice(&w_scales).expect("alloc d_w_scales");
    let mut d_y_i32 = DeviceBuffer::<i32>::alloc(m).expect("alloc d_y_i32");
    let mut d_y_f32 = DeviceBuffer::<f32>::alloc(m).expect("alloc d_y_f32");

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
        "swar_quantize_input_3bit",
    )
    .unwrap();

    check_cuda(
        unsafe {
            swar_gemv_modeB_i32(
                d_w.as_ptr(),
                d_x_pos.as_ptr(),
                d_x_neg.as_ptr(),
                d_y_i32.as_mut_ptr(),
                m as i32,
                k as i32,
            )
        },
        "swar_gemv_modeB_i32",
    )
    .unwrap();

    check_cuda(
        unsafe {
            swar_gemv_modeB_f32(
                d_w.as_ptr(),
                d_x_pos.as_ptr(),
                d_x_neg.as_ptr(),
                d_alpha_x.as_ptr(),
                d_w_scales.as_ptr(),
                d_y_f32.as_mut_ptr(),
                m as i32,
                k as i32,
            )
        },
        "swar_gemv_modeB_f32",
    )
    .unwrap();

    cuda_sync().unwrap();

    let mut gpu_i32 = vec![0i32; m];
    let mut gpu_f32 = vec![0.0f32; m];
    d_y_i32.copy_to_host(&mut gpu_i32).unwrap();
    d_y_f32.copy_to_host(&mut gpu_f32).unwrap();

    let mut int_mismatches = 0;
    for row in 0..m {
        if gpu_i32[row] != expected_i32[row] {
            if int_mismatches < 5 {
                eprintln!(
                    "[ModeB M={}, K={}] i32 mismatch at row {}: gpu={} cpu={}",
                    m, k, row, gpu_i32[row], expected_i32[row]
                );
            }
            int_mismatches += 1;
        }
    }
    assert_eq!(
        int_mismatches, 0,
        "ModeB M={}, K={}: {} integer mismatches",
        m, k, int_mismatches
    );

    let mut max_err = 0.0f32;
    for row in 0..m {
        let err = (gpu_f32[row] - expected_f32[row]).abs();
        if err > max_err {
            max_err = err;
        }
        let tol = 1e-4f32.max(expected_f32[row].abs() * 1e-5);
        assert!(
            err <= tol,
            "[ModeB M={}, K={}] f32 mismatch at row {}: gpu={} cpu={}",
            m, k, row, gpu_f32[row], expected_f32[row]
        );
    }

    println!(
        "PASS [ModeB M={:5}, K={:5}] exact i32 match (0 diff), max f32 abs err = {:.3e}, packed = {} B ({:.2} B/param)",
        m,
        k,
        max_err,
        packed.bytes(),
        packed.bytes() as f64 / (m * k) as f64
    );
}

#[test]
fn test_modeB_correctness_various_shapes() {
    let shapes = [
        (8, 2, 11),
        (13, 17, 12),         // M が 8 の倍数でない + K が 4 の倍数でない
        (64, 255, 13),        // TILE_K - 1
        (1024, 256, 14),      // ちょうど 1 Block x 1 Tile
        (1031, 515, 15),      // Block 境界 + Tile 境界 + 端数 K
        (4096, 4096, 16),     // LLM QKV / O 層標準
        (11008, 4096, 17),    // LLM MLP Gate/Up 層標準
        (4096, 11008, 18),    // LLM MLP Down 層標準
    ];

    for &(m, k, seed) in &shapes {
        run_modeB_case(m, k, seed);
    }
}

#[test]
fn test_modeA_all_zero_input() {
    let m = 64;
    let k = 256;
    let weights = vec![1i8; m * k];
    let x = vec![0.0f32; k];
    let (q, alpha) = quantize_input_3bit_cpu(&x);
    assert_eq!(alpha, 0.0);
    assert!(q.iter().all(|&v| v == 0));

    let packed = PackedWeightModeA::pack(&weights, m, k);
    let d_w = DeviceBuffer::from_slice(&packed.data).unwrap();
    let d_x = DeviceBuffer::from_slice(&x).unwrap();
    let mut d_x_pos = DeviceBuffer::<u32>::alloc(k).unwrap();
    let mut d_x_neg = DeviceBuffer::<u32>::alloc(k).unwrap();
    let mut d_alpha_x = DeviceBuffer::<f32>::alloc(1).unwrap();
    let mut d_y_i32 = DeviceBuffer::<i32>::alloc(m).unwrap();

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
        "quant_zero",
    )
    .unwrap();
    check_cuda(
        unsafe {
            swar_gemv_modeA_i32(
                d_w.as_ptr(),
                d_x_pos.as_ptr(),
                d_x_neg.as_ptr(),
                d_y_i32.as_mut_ptr(),
                m as i32,
                k as i32,
            )
        },
        "gemv_zero",
    )
    .unwrap();
    cuda_sync().unwrap();

    let mut gpu_i32 = vec![-1i32; m];
    d_y_i32.copy_to_host(&mut gpu_i32).unwrap();
    assert!(gpu_i32.iter().all(|&v| v == 0));
}
