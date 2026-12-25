use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn detect_cuda() -> (String, String) {
    // 1. Explicit CUDA_HOME / CUDA_PATH
    for var in ["CUDA_HOME", "CUDA_PATH"] {
        if let Ok(dir) = env::var(var) {
            if !dir.trim().is_empty() {
                let nvcc = format!("{}/bin/nvcc", dir.trim_end_matches('/'));
                let lib = format!("{}/lib64", dir.trim_end_matches('/'));
                return (nvcc, lib);
            }
        }
    }

    // 2. Discover `nvcc` on PATH and derive its lib64 directory
    if let Ok(output) = Command::new("which").arg("nvcc").output() {
        if output.status.success() {
            let nvcc_str = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if !nvcc_str.is_empty() {
                let nvcc_path = PathBuf::from(&nvcc_str);
                if let Some(cuda_root) = nvcc_path.parent().and_then(|p| p.parent()) {
                    let lib64 = cuda_root.join("lib64");
                    if lib64.exists() {
                        return (nvcc_str, lib64.to_string_lossy().into_owned());
                    }
                }
            }
        }
    }

    // 3. Common standard Linux CUDA installation locations
    for candidate in ["/usr/local/cuda", "/usr/local/cuda-12.6", "/usr/local/cuda-12.4"] {
        let nvcc = format!("{}/bin/nvcc", candidate);
        if Path::new(&nvcc).exists() {
            return (nvcc, format!("{}/lib64", candidate));
        }
    }

    // Fallback to PATH-based `nvcc` and standard lib64 path
    ("nvcc".to_string(), "/usr/local/cuda/lib64".to_string())
}

fn main() {
    if env::var("CARGO_FEATURE_CUDA").is_err() {
        return;
    }

    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_ARCH");
    println!("cargo:rerun-if-changed=cuda/include/swar_common.cuh");
    println!("cargo:rerun-if-changed=cuda/include/ffi_api.h");
    println!("cargo:rerun-if-changed=cuda/src/input_quant.cu");
    println!("cargo:rerun-if-changed=cuda/src/swar_gemv_modeA.cu");
    println!("cargo:rerun-if-changed=cuda/src/swar_gemv_modeB.cu");
    println!("cargo:rerun-if-changed=cuda/src/swar_gemv_group128.cu");
    println!("cargo:rerun-if-changed=cuda/src/half2_gemv_group128.cu");
    println!("cargo:rerun-if-changed=cuda/src/tmac_lut_group128.cu");
    println!("cargo:rerun-if-changed=cuda/src/qwen35_ops.cu");
    println!("cargo:rerun-if-changed=cuda/src/prefill_kernels.cu");
    println!("cargo:rerun-if-changed=cuda/src/eagle_kernels.cu");
    println!("cargo:rerun-if-changed=cuda/src/muse_glimmer_ops.cu");
    println!("cargo:rerun-if-changed=cuda/src/dflash2_ops.cu");
    println!("cargo:rerun-if-changed=cuda/src/puli_ops.cu");
    println!("cargo:rerun-if-changed=cuda/src/bench_cublas.cu");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let (nvcc, cuda_lib) = detect_cuda();
    let cuda_arch = env::var("CUDA_ARCH").unwrap_or_else(|_| "sm_60".to_string());
    let arch_flag = format!("-arch={}", cuda_arch);

    let cu_files = [
        ("cuda/src/input_quant.cu", "input_quant.o"),
        ("cuda/src/swar_gemv_modeA.cu", "swar_gemv_modeA.o"),
        ("cuda/src/swar_gemv_modeB.cu", "swar_gemv_modeB.o"),
        ("cuda/src/swar_gemv_group128.cu", "swar_gemv_group128.o"),
        ("cuda/src/half2_gemv_group128.cu", "half2_gemv_group128.o"),
        ("cuda/src/tmac_lut_group128.cu", "tmac_lut_group128.o"),
        ("cuda/src/qwen35_ops.cu", "qwen35_ops.o"),
        ("cuda/src/prefill_kernels.cu", "prefill_kernels.o"),
        ("cuda/src/eagle_kernels.cu", "eagle_kernels.o"),
        ("cuda/src/muse_glimmer_ops.cu", "muse_glimmer_ops.o"),
        ("cuda/src/dflash2_ops.cu", "dflash2_ops.o"),
        ("cuda/src/puli_ops.cu", "puli_ops.o"),
        ("cuda/src/bench_cublas.cu", "bench_cublas.o"),
    ];

    let mut obj_paths = Vec::new();
    for (src, obj) in &cu_files {
        let obj_path = out_dir.join(obj);
        let status = Command::new(&nvcc)
            .args([
                "-O3",
                &arch_flag,
                "-Xcompiler",
                "-fPIC",
                "-Icuda/include",
                "-c",
                src,
                "-o",
                obj_path.to_str().unwrap(),
            ])
            .status()
            .unwrap_or_else(|e| {
                panic!(
                    "Failed to execute nvcc ('{}'): {}. Set CUDA_HOME or add nvcc to PATH (or use --no-default-features for CPU-only API tests).",
                    nvcc, e
                )
            });
        if !status.success() {
            panic!("nvcc failed compiling {} (arch={})", src, cuda_arch);
        }
        obj_paths.push(obj_path);
    }

    let lib_path = out_dir.join("libswar_kernels.a");
    let mut ar_cmd = Command::new("ar");
    ar_cmd.arg("rcs").arg(&lib_path);
    for obj in &obj_paths {
        ar_cmd.arg(obj);
    }
    let status = ar_cmd.status().expect("Failed to execute ar");
    if !status.success() {
        panic!("ar failed creating libswar_kernels.a");
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-search=native={}", cuda_lib);
    println!("cargo:rustc-link-lib=static=swar_kernels");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
