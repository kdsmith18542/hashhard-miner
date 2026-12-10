//! GPU-only GEMM throughput bench for Pearl (CUDA build):
//! `pearl_gemm_bench [seconds] [MxNxK]` — reports MAC/s (= pool work/s).

use hashhard_miner::pearl::cuda::{commit::commit_gpu, gemm::Gemm, Device};
use hashhard_miner::pearl::{Dims, DEFAULT_DIMS};
use primitive_types::U256;
use std::time::Instant;

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let secs: f64 = args
        .get(1)
        .map_or(Ok(60.0), |s| s.parse())
        .map_err(|e| format!("{e}"))?;
    let d = match args.get(2) {
        Some(s) => {
            let v: Vec<usize> = s
                .split('x')
                .map(|x| x.parse().map_err(|e| format!("{e}")))
                .collect::<Result<_, _>>()?;
            Dims {
                m: v[0],
                n: v[1],
                k: v[2],
            }
        }
        None => DEFAULT_DIMS,
    };
    let dev = Device::open(0)?;
    let mut g = Gemm::new(&dev)?;
    let alloc = |len| {
        dev.stream
            .alloc_zeros::<i8>(len)
            .map_err(|e| format!("{e}"))
    };
    let (mut na, mut nbt) = (alloc(d.m * d.k)?, alloc(d.n * d.k)?);
    g.fill(&dev, &mut na, 1)?;
    g.fill(&dev, &mut nbt, 2)?;
    for (name, buf, rows) in [("A", &na, d.m), ("Bt", &nbt, d.n)] {
        commit_gpu(&dev, buf, rows, d.k, [4; 32])?; // warm-up
        let t = Instant::now();
        commit_gpu(&dev, buf, rows, d.k, [4; 32])?;
        let el = t.elapsed().as_secs_f64();
        let gb = (rows * d.k) as f64 / 1e9;
        println!(
            "commit {name}: {gb:.2} GB in {:.1} ms = {:.1} GB/s",
            el * 1e3,
            gb / el
        );
    }
    g.run(&dev, &na, &nbt, &d, [3; 32], U256::zero(), false)?; // warm-up
    let macs = (d.m * d.n * d.k) as f64;
    let start = Instant::now();
    let mut runs = 0u32;
    while start.elapsed().as_secs_f64() < secs {
        let t = Instant::now();
        g.run(&dev, &na, &nbt, &d, [3; 32], U256::zero(), false)?;
        runs += 1;
        println!(
            "run {runs}: {:.3} s  {:.2e} MAC/s",
            t.elapsed().as_secs_f64(),
            macs / t.elapsed().as_secs_f64()
        );
    }
    let el = start.elapsed().as_secs_f64();
    println!(
        "{}x{}x{}: {runs} runs in {el:.1} s = {:.3e} MAC/s",
        d.m,
        d.n,
        d.k,
        macs * f64::from(runs) / el
    );
    Ok(())
}
