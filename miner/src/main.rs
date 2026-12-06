//! hashhard-miner: CPU + GPU miner for the HashHard pools (GPL-3.0-only).

use hashhard_miner::app;
use hashhard_miner::cli::{parse_args, Command, USAGE};
use hashhard_miner::report::status_line;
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
        Command::ListDevices => {
            let gpus = app::gpus();
            if gpus.is_empty() {
                println!("no OpenCL GPUs ({build} build); the CPU is always available with --cpu");
            }
            for g in gpus {
                println!(
                    "--device {}   ({}:{})  {}",
                    g.index, g.platform, g.device, g.name
                );
            }
        }
        Command::Mine(a) => {
            if let Err(e) = app::mine(&a) {
                return fail(&e);
            }
        }
        Command::Bench(a) => match app::bench(&a, 20) {
            Ok(rows) => rows
                .iter()
                .for_each(|(n, r)| println!("{}", status_line(n, *r, 0, 0, None))),
            Err(e) => return fail(&e),
        },
        Command::Kat(a) => match app::kat(&a) {
            Ok(lines) => lines.iter().for_each(|l| println!("{l}")),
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
            println!(
                "best: --gpu-threads {threads} --lookup-gap {}",
                t.lookup_gap
            );
            ExitCode::SUCCESS
        }
        Err(e) => fail(&e),
    }
}

#[cfg(not(feature = "opencl"))]
fn autotune(_a: &hashhard_miner::cli::Args) -> ExitCode {
    fail("--autotune tunes the Scrypt GPU kernel; this is the CPU-only build")
}
