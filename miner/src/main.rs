//! hashhard-miner: CPU + GPU miner for the HashHard pools (GPL-3.0-only).

/// LuckyLode revision the LuckyHash backends are pinned to.
const LUCKYLODE_REV: &str = "db20021a";

fn main() {
    // Spike: reference both LuckyHash crates (and the OpenCL searcher when the
    // GPU feature is on) so CI proves they link on every target.
    let _ = lm_pow::pow_hash(&[0u8; 4], 0, 0);
    let _ = lm_miner::search;
    #[cfg(feature = "opencl")]
    if std::env::args().any(|a| a == "--list-devices") {
        for (p, d, name) in lm_miner::opencl::GpuDevice::list_devices() {
            println!("{p}:{d} {name}");
        }
        let _ = lm_miner::gpu::GpuSearcher::open(0, 0, 1).map(|g| g.batch());
    }
    println!(
        "hashhard-miner {} (LuckyLode {LUCKYLODE_REV})",
        env!("CARGO_PKG_VERSION")
    );
}
