//! hashhard-miner: CPU + GPU miner for the HashHard pools (GPL-3.0-only).

/// LuckyLode revision the LuckyHash backends are pinned to.
const LUCKYLODE_REV: &str = "db20021a";

fn main() {
    // Link both LuckyHash crates so the spike proves they build on every target.
    let _ = lm_pow::pow_hash(&[0u8; 4], 0, 0);
    let _ = lm_miner::search;
    println!("hashhard-miner {} (LuckyLode {LUCKYLODE_REV})", env!("CARGO_PKG_VERSION"));
}
