//! With the `cuda` feature, compile every `kernels/pearl/*.cu` with nvcc to
//! a fatbin (sm_61 SASS + compute_61 PTX, which newer GPUs JIT) and embed
//! them via `OUT_DIR/pearl_kernels.rs`.

use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=kernels/pearl");
    println!("cargo:rerun-if-env-changed=PEARL_NVCC_FLAGS");
    if std::env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    let dir = PathBuf::from("kernels/pearl");
    let nvcc = std::env::var("NVCC").unwrap_or_else(|_| "nvcc".into());
    let mut entries = Vec::new();
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("kernels/pearl")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "cu"))
        .collect();
    files.sort();
    for cu in files {
        println!("cargo:rerun-if-changed={}", cu.display());
        let stem = cu.file_stem().unwrap().to_string_lossy().to_string();
        let fatbin = out.join(format!("{stem}.fatbin"));
        let status = Command::new(&nvcc)
            .args(["--fatbin", "-O3", "-std=c++17", "-lineinfo"])
            .args(["-gencode", "arch=compute_61,code=sm_61"])
            .args(["-gencode", "arch=compute_61,code=compute_61"])
            .args(
                std::env::var("PEARL_NVCC_FLAGS")
                    .unwrap_or_default()
                    .split_whitespace(),
            )
            .arg("-I")
            .arg(&dir)
            .arg("-o")
            .arg(&fatbin)
            .arg(&cu)
            .status()
            .unwrap_or_else(|e| {
                panic!("the `cuda` feature needs nvcc (CUDA 12.0+) on PATH or in $NVCC: {e}")
            });
        assert!(status.success(), "nvcc failed on {}", cu.display());
        entries.push(format!(
            "    ({stem:?}, include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{stem}.fatbin\"))),"
        ));
    }
    std::fs::write(
        out.join("pearl_kernels.rs"),
        format!(
            "/// (file stem, fatbin) for every Pearl kernel file.\npub static KERNELS: &[(&str, &[u8])] = &[\n{}\n];\n",
            entries.join("\n")
        ),
    )
    .expect("write pearl_kernels.rs");
}
