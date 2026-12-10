//! hashhard-miner: CPU + GPU miner for the HashHard pools (GPL-3.0-only).

use hashhard_miner::app;
use hashhard_miner::cli::{parse_args, Command, USAGE};
use hashhard_miner::report::{
    bench_json, device_cpu_json, device_cuda_json, device_gpu_json, kat_json, status_line,
};
use std::process::ExitCode;

/// LuckyLode revision the LuckyHash backends are pinned to.
const LUCKYLODE_REV: &str = "db20021a";

fn fail(msg: &str) -> ExitCode {
    eprintln!("error: {msg}");
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let cmd = match parse_args(&argv) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {}\n\n{USAGE}", e.msg);
            return ExitCode::from(e.code as u8);
        }
    };
    let build = if app::OPENCL { "GPU+CPU" } else { "CPU-only" };
    match cmd {
        Command::Help => print!("{USAGE}"),
        Command::Version => println!(
            "hashhard-miner {} ({build} build, LuckyLode {LUCKYLODE_REV})",
            env!("CARGO_PKG_VERSION")
        ),
        Command::ListDevices(a) => {
            let gpus = app::gpus();
            if a.json {
                for g in &gpus {
                    println!(
                        "{}",
                        device_gpu_json(g.index, g.platform, g.device, &g.name)
                    );
                }
                for c in app::cuda_devices() {
                    println!(
                        "{}",
                        device_cuda_json(c.ordinal, &c.name, c.sm, c.mem_bytes)
                    );
                }
                // The CPU fallback is always available; a consumer never
                // has to scrape the human note to know that.
                println!("{}", device_cpu_json(app::cpu_threads()));
            } else {
                if gpus.is_empty() {
                    println!(
                        "no OpenCL GPUs ({build} build); the CPU is always available with --cpu"
                    );
                }
                for g in gpus {
                    println!(
                        "--device {}   ({}:{})  {}",
                        g.index, g.platform, g.device, g.name
                    );
                }
                for c in app::cuda_devices() {
                    println!(
                        "--device {}   (CUDA, pearlhash)  {}  sm_{}{}  {} MiB",
                        c.ordinal,
                        c.name,
                        c.sm.0,
                        c.sm.1,
                        c.mem_bytes >> 20
                    );
                }
            }
        }
        Command::Mine(a) => {
            if let Err(e) = app::mine(&a) {
                return fail(&e);
            }
        }
        Command::Bench(a) => match app::bench(&a, 20) {
            Ok(rows) => {
                for (name, rate) in rows {
                    if a.json {
                        println!("{}", bench_json(&name, rate));
                    } else {
                        println!("{}", status_line(&name, rate, 0, 0, None));
                    }
                }
            }
            Err(e) => return fail(&e),
        },
        Command::Kat(a) => match app::kat(&a) {
            Ok(results) => {
                let mut all_passed = true;
                for r in &results {
                    if a.json {
                        println!("{}", kat_json(&r.device, r.passed, &r.detail));
                    } else {
                        println!("{}: {}", r.device, r.detail);
                    }
                    all_passed &= r.passed;
                }
                if !all_passed {
                    return ExitCode::from(2);
                }
            }
            Err(e) => return fail(&e),
        },
        Command::Autotune(a) => return autotune(&a),
    }
    ExitCode::SUCCESS
}

#[cfg(feature = "opencl")]
fn autotune(a: &hashhard_miner::cli::Args) -> ExitCode {
    let device = a.devices.first().and_then(|d| d.parse().ok()).unwrap_or(0);
    match hashhard_miner::scrypt::gpu::ScryptGpuBackend::autotune(device) {
        Ok((threads, t)) => {
            if a.json {
                println!(
                    "{}",
                    serde_json::json!({"v": 1, "event": "autotune",
                        "gpu_threads": threads, "lookup_gap": t.lookup_gap})
                );
            } else {
                println!(
                    "best: --gpu-threads {threads} --lookup-gap {}",
                    t.lookup_gap
                );
            }
            ExitCode::SUCCESS
        }
        Err(e) => fail(&e),
    }
}

#[cfg(not(feature = "opencl"))]
fn autotune(_a: &hashhard_miner::cli::Args) -> ExitCode {
    fail("--autotune tunes the Scrypt GPU kernel; this is the CPU-only build")
}
