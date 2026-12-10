//! Pearl (PRL, PearlHash): job model, mining configuration and share bound
//! for the plain-proof Stratum dialect (HashHard `:3350`, OneZeroMiner and
//! SRBMiner pools). Mining math follows `zk_pow::v2` (ISC, Pearl Research Labs).

use primitive_types::U256;
use zk_pow::v2::api::proof::{
    IncompleteBlockHeader, MMAType, MiningConfiguration, PeriodicPattern,
};
use zk_pow::v2::api::seed::SeedDerivation;

pub mod cpu;
#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "cuda")]
pub mod gpu;
pub mod memory;
pub mod proof;
pub mod reference;

/// Noise rank and jackpot fold interval (the rank-128 softfork minimum).
pub const RANK: usize = 128;

/// Matrix dimensions of one attempt: A is m×k, B is k×n.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dims {
    pub m: usize,
    pub n: usize,
    pub k: usize,
}

/// OneZeroMiner 1.8.7's dimensions on a GTX 1080 (plan Task 0 capture).
pub const DEFAULT_DIMS: Dims = Dims {
    m: 2560,
    n: 24576,
    k: 65536,
};
/// Small dimensions for CPU tests (as in `hh-pearl`'s tests).
pub const TEST_DIMS: Dims = Dims {
    m: 256,
    n: 512,
    k: 2048,
};

/// Row offsets of one jackpot tile within its period (plan Task 0 capture).
pub const ROWS_PATTERN: &[u32] = &[0, 1, 8, 9, 16, 17, 24, 25];
/// Column offsets of one jackpot tile within its period (plan Task 0 capture).
pub const COLS_PATTERN: &[u32] = &[
    0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120,
];

/// One CUDA device (listed in every build; found only with `cuda`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaInfo {
    pub ordinal: usize,
    pub name: String,
    /// Compute capability (major, minor).
    pub sm: (u32, u32),
    pub mem_bytes: u64,
}

/// Pearl certificate version mined. Only v3 (int7, salted seeds) for now;
/// v4 (FP8) is added here when mainnet schedules it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CertVersion {
    V3,
}

impl CertVersion {
    /// Noise-seed derivation for this version.
    #[must_use]
    pub fn seed(&self) -> SeedDerivation {
        match self {
            Self::V3 => SeedDerivation::Salted,
        }
    }
}

/// The mining configuration committed in the job key.
#[must_use]
pub fn mining_config(d: &Dims) -> MiningConfiguration {
    MiningConfiguration {
        common_dim: d.k as u32,
        rank: RANK as u16,
        mma_type: MMAType::Int7xInt7ToInt32,
        rows_pattern: PeriodicPattern::from_list(ROWS_PATTERN).expect("valid rows pattern"),
        cols_pattern: PeriodicPattern::from_list(COLS_PATTERN).expect("valid cols pattern"),
        moe: None,
    }
}

/// One plain-dialect `mining.notify`.
#[derive(Debug, Clone)]
pub struct PearlJob {
    pub job_id: String,
    pub header: IncompleteBlockHeader,
    pub height: u64,
    /// Share target, big-endian.
    pub target: [u8; 32],
}

impl PartialEq for PearlJob {
    fn eq(&self, o: &Self) -> bool {
        self.job_id == o.job_id
            && self.header.to_bytes() == o.header.to_bytes()
            && self.height == o.height
            && self.target == o.target
    }
}

impl Eq for PearlJob {}

/// Compact bits for the self-check of a share at `target_be`: exact when
/// the target is a compact value (the pool always sends one), else the
/// easiest bits, so the check still proves the proof's structure.
#[must_use]
pub fn self_check_bits(target_be: &[u8; 32]) -> u32 {
    target_to_bits(target_be).unwrap_or(0x207f_ffff)
}

/// Parses `mining.notify` object params `{header, height, job_id, target}`.
pub fn parse_notify(params: &serde_json::Value) -> Result<PearlJob, String> {
    let field = |name: &str| {
        params
            .get(name)
            .ok_or_else(|| format!("pearl notify: {name} is missing"))
    };
    let job_id = field("job_id")?
        .as_str()
        .ok_or("pearl notify: job_id is not a string")?
        .to_string();
    let height = field("height")?
        .as_u64()
        .ok_or("pearl notify: height is not a number")?;
    let header_hex = field("header")?
        .as_str()
        .ok_or("pearl notify: header is not a string")?;
    let header = IncompleteBlockHeader::from_bytes(&crate::hex::unhex(header_hex)?)
        .map_err(|e| format!("pearl notify: header: {e}"))?;
    let target_hex = field("target")?
        .as_str()
        .ok_or("pearl notify: target is not a string")?;
    let target: [u8; 32] = crate::hex::unhex(target_hex)?
        .try_into()
        .map_err(|_| "pearl notify: target is not 32 bytes".to_string())?;
    Ok(PearlJob {
        job_id,
        header,
        height,
        target,
    })
}

/// The jackpot-hash bound for a share at `target_be` (rank-penalized, as the
/// pool's verifier applies it). `None` when the scaled bound overflows.
#[must_use]
pub fn share_bound(target_be: &[u8; 32], cfg: &MiningConfiguration) -> Option<U256> {
    zk_pow::v2::api::sanity_checks::penalized_target_bound(U256::from_big_endian(target_be), cfg)
}

/// Pool work of one share at `target_be`: 2^256 / target.
#[must_use]
pub fn target_work(target_be: &[u8; 32]) -> f64 {
    let t = target_be
        .iter()
        .fold(0f64, |acc, &b| acc * 256.0 + f64::from(b));
    if t == 0.0 {
        return f64::INFINITY;
    }
    2f64.powi(256) / t
}

/// Compact bits for a target that is exactly representable (the pool sends
/// `bits_to_target(bits)`). `None` for zero or a target that needs rounding.
#[must_use]
pub fn target_to_bits(target_be: &[u8; 32]) -> Option<u32> {
    let first = target_be.iter().position(|&b| b != 0)?;
    let mut size = 32 - first;
    let mut mant: Vec<u8> = target_be[first..].to_vec();
    // The mantissa's top bit is a sign bit: shift one byte right if set.
    if mant[0] & 0x80 != 0 {
        mant.insert(0, 0);
        size += 1;
    }
    if mant[3.min(mant.len())..].iter().any(|&b| b != 0) {
        return None;
    }
    mant.resize(3, 0);
    Some(
        (size as u32) << 24
            | u32::from(mant[0]) << 16
            | u32::from(mant[1]) << 8
            | u32::from(mant[2]),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const HEADER_HEX: &str = include_str!("../../tests/data/header-regtest-h1-76.hex");

    fn target_hex() -> String {
        format!("0000ffff{}", "00".repeat(28))
    }

    #[test]
    fn parse_notify_reads_the_pool_fields() {
        let p = json!({"header": HEADER_HEX.trim(), "height": 7, "job_id": "j1", "target": target_hex()});
        let job = parse_notify(&p).unwrap();
        assert_eq!(job.job_id, "j1");
        assert_eq!(job.height, 7);
        assert_eq!(crate::hex::hex(&job.target), target_hex());
        assert_eq!(crate::hex::hex(&job.header.to_bytes()), HEADER_HEX.trim());
    }

    #[test]
    fn parse_notify_rejects_bad_input() {
        let short = &HEADER_HEX.trim()[..150];
        for p in [
            json!({"header": short, "height": 7, "job_id": "j1", "target": target_hex()}),
            json!({"header": HEADER_HEX.trim(), "height": 7, "job_id": "j1", "target": "zz"}),
            json!({"header": HEADER_HEX.trim(), "height": 7, "target": target_hex()}),
            json!({"header": HEADER_HEX.trim(), "height": 7, "job_id": "j1", "target": "00ff"}),
        ] {
            assert!(parse_notify(&p).is_err(), "{p}");
        }
    }

    #[test]
    fn share_bound_scales_by_tile_times_k() {
        let mut t = [0u8; 32];
        t[6] = 0xff;
        t[7] = 0xff;
        let cfg = mining_config(&TEST_DIMS);
        let factor = (ROWS_PATTERN.len() * COLS_PATTERN.len() * TEST_DIMS.k) as u64;
        assert_eq!(
            share_bound(&t, &cfg),
            Some(U256::from_big_endian(&t) * U256::from(factor))
        );
    }

    #[test]
    fn share_bound_overflow_is_none() {
        let mut t = [0u8; 32];
        t[0] = 0x80;
        assert_eq!(share_bound(&t, &mining_config(&TEST_DIMS)), None);
    }

    #[test]
    fn mining_config_is_int7_rank_128_dense() {
        let cfg = mining_config(&DEFAULT_DIMS);
        assert_eq!(cfg.common_dim, 65536);
        assert_eq!(cfg.rank, 128);
        assert_eq!(cfg.mma_type, MMAType::Int7xInt7ToInt32);
        assert_eq!(cfg.rows_pattern.to_list(), ROWS_PATTERN);
        assert_eq!(cfg.cols_pattern.to_list(), COLS_PATTERN);
        assert!(cfg.moe.is_none());
        assert_eq!(CertVersion::V3.seed(), SeedDerivation::Salted);
    }

    #[test]
    fn target_work_and_bits_round_trip() {
        // bits 0x1f00ffff → target 0x00ffff << (8 * 28).
        let mut t = [0u8; 32];
        t[2] = 0xff;
        t[3] = 0xff;
        assert_eq!(target_to_bits(&t), Some(0x1f00_ffff));
        let mut top = [0u8; 32];
        top[1] = 0xff;
        top[2] = 0xff;
        assert_eq!(target_to_bits(&top), Some(0x2000_ffff));
        let mut fine = t;
        fine[31] = 1;
        assert_eq!(target_to_bits(&fine), None, "needs rounding");
        let w = target_work(&t);
        assert!(
            (w - 2f64.powi(256) / (65535.0 * 2f64.powi(224))).abs() / w < 1e-9,
            "{w}"
        );
        assert_eq!(target_to_bits(&[0u8; 32]), None);
    }
}
