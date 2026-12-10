//! CPU reference ("oracle") for one Pearl mining attempt, bit-exact with
//! `zk_pow::v2::mine::try_mine_one` (pinned rev c205b5e). It is the test
//! oracle for the GPU kernels, never a mining backend for real pools.

use super::{mining_config, CertVersion, Dims, RANK};
use pearl_blake3::{blake3_digest, pad_to_chunk_boundary};
use primitive_types::U256;
use zk_pow::v2::api::proof::IncompleteBlockHeader;
use zk_pow::v2::api::proof::MiningConfiguration;
use zk_pow::v2::api::proof_utils::compute_jackpot_hash;
use zk_pow::v2::circuit::pearl_noise::compute_noise_for_indices;

/// Jackpot words per tile and rotation per fold (zk-pow `pearl_program.rs`).
const JACKPOT_SIZE: usize = 16;
const LROT_PER_TILE: u32 = 13;
/// Signal range of A and B (zk-pow `mine.rs` SIGNAL_MIN/MAX).
const SIGNAL: std::ops::RangeInclusive<i8> = -64..=64;

fn as_bytes(m: &[i8]) -> Vec<u8> {
    m.iter().map(|&x| x as u8).collect()
}

/// One attempt's signal matrices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Matrices {
    pub dims: Dims,
    /// A, m×k row-major.
    pub a: Vec<i8>,
    /// Bᵀ, n×k row-major.
    pub bt: Vec<i8>,
}

/// Commitment hashes and noise seeds of one attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Commit {
    pub job_key: [u8; 32],
    pub hash_a: [u8; 32],
    pub hash_b: [u8; 32],
    pub a_seed: [u8; 32],
    pub b_seed: [u8; 32],
}

/// A tile whose jackpot hash met the bound.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hit {
    pub tile: usize,
    pub a_rows: Vec<usize>,
    pub b_cols: Vec<usize>,
}

/// Draws A then B exactly as `try_mine_one` does, and transposes B.
pub fn random_matrices<R: rand::Rng>(rng: &mut R, d: &Dims) -> Matrices {
    let a: Vec<i8> = (0..d.m * d.k).map(|_| rng.random_range(SIGNAL)).collect();
    let b: Vec<i8> = (0..d.k * d.n).map(|_| rng.random_range(SIGNAL)).collect();
    let mut bt = vec![0i8; d.n * d.k];
    for row in 0..d.k {
        for col in 0..d.n {
            bt[col * d.k + row] = b[row * d.n + col];
        }
    }
    Matrices { dims: *d, a, bt }
}

/// `blake3(header ‖ config)`, the key of every commitment.
#[must_use]
pub fn job_key(h: &IncompleteBlockHeader, cfg: &MiningConfiguration) -> [u8; 32] {
    // zk-pow mine.rs compute_job_key.
    let mut data = Vec::with_capacity(128);
    data.extend_from_slice(&h.to_bytes());
    data.extend_from_slice(&cfg.to_bytes());
    blake3_digest(&data, None)
}

/// Keyed commitment root of Bᵀ (kept for a whole job).
#[must_use]
pub fn commit_b(job_key: &[u8; 32], bt: &[i8]) -> [u8; 32] {
    blake3_digest(&pad_to_chunk_boundary(&as_bytes(bt)), Some(*job_key))
}

/// Commits A and derives both noise seeds.
#[must_use]
pub fn commit(job_key: &[u8; 32], m: &Matrices, hash_b: [u8; 32], v: CertVersion) -> Commit {
    // zk-pow mine.rs compute_commitment_hash_with_offsets (dense case).
    let hash_a = blake3_digest(&pad_to_chunk_boundary(&as_bytes(&m.a)), Some(*job_key));
    let (ha, hb) = v
        .seed()
        .bind_roots(&hash_a, &hash_b, m.dims.m as u32, m.dims.n as u32);
    let b_seed = blake3_digest(&[&job_key[..], &hb[..]].concat(), None);
    let a_seed = blake3_digest(&[&b_seed[..], &ha[..]].concat(), None);
    Commit {
        job_key: *job_key,
        hash_a,
        hash_b,
        a_seed,
        b_seed,
    }
}

/// A + noise_A (m×k) and Bᵀ + noise_Bᵀ (n×k); every value fits i8.
#[must_use]
pub fn noised(m: &Matrices, c: &Commit) -> (Vec<i8>, Vec<i8>) {
    let d = m.dims;
    let rows: Vec<usize> = (0..d.m).collect();
    let cols: Vec<usize> = (0..d.n).collect();
    let noise = compute_noise_for_indices(d.k, RANK, (c.b_seed, c.a_seed), &rows, &cols);
    let add = |signal: &[i8], noise: &[Vec<i8>]| -> Vec<i8> {
        signal
            .iter()
            .zip(noise.iter().flatten())
            .map(|(&s, &n)| {
                i8::try_from(i16::from(s) + i16::from(n)).expect("noised value fits i8")
            })
            .collect()
    };
    (add(&m.a, &noise.a), add(&m.bt, &noise.b))
}

/// The fixed header of the known-answer tests (regtest block 1, nbits
/// 0x1d040000: easy enough for a few attempts at TEST_DIMS).
#[must_use]
pub fn kat_header() -> IncompleteBlockHeader {
    let hex = include_str!("../../tests/data/header-regtest-h1-76.hex").trim();
    let mut h = IncompleteBlockHeader::from_bytes(&crate::hex::unhex(hex).expect("fixture hex"))
        .expect("fixture header");
    h.nbits = 0x1d04_0000;
    h
}

/// Jackpot tiles (row indices, column indices) in `try_mine_one` order.
#[must_use]
pub fn tiles(d: &Dims) -> Vec<(Vec<usize>, Vec<usize>)> {
    let cfg = mining_config(d);
    // zk-pow mine.rs threads_partition.
    let partition =
        |p: &zk_pow::v2::api::proof::PeriodicPattern, total: usize| -> Vec<Vec<usize>> {
            let base = p.to_list();
            (0..total as u32)
                .filter(|&o| p.offset_is_valid(o))
                .map(|o| base.iter().map(|&i| (o + i) as usize).collect())
                .collect()
        };
    let row_tiles = partition(&cfg.rows_pattern, d.m);
    let col_tiles = partition(&cfg.cols_pattern, d.n);
    row_tiles
        .iter()
        .flat_map(|r| col_tiles.iter().map(move |c| (r.clone(), c.clone())))
        .collect()
}

/// The 16-word jackpot of one tile over the noised matrices.
#[must_use]
pub fn tile_jackpot(na: &[i8], nbt: &[i8], d: &Dims, rows: &[usize], cols: &[usize]) -> [u32; 16] {
    let k = d.k;
    let mut acc = vec![0i32; rows.len() * cols.len()];
    let mut jackpot = [0u32; JACKPOT_SIZE];
    for ll in (RANK..=k).step_by(RANK) {
        for (u, &r) in rows.iter().enumerate() {
            let a = &na[r * k + ll - RANK..r * k + ll];
            for (v, &c) in cols.iter().enumerate() {
                let b = &nbt[c * k + ll - RANK..c * k + ll];
                let dot: i32 = a
                    .iter()
                    .zip(b)
                    .map(|(&x, &y)| i32::from(x) * i32::from(y))
                    .sum();
                let cell = &mut acc[u * cols.len() + v];
                *cell = cell.wrapping_add(dot);
            }
        }
        let fold = acc.iter().fold(0u32, |x, &y| x ^ y as u32);
        let tid = (ll / RANK - 1) % JACKPOT_SIZE;
        jackpot[tid] = jackpot[tid].rotate_left(LROT_PER_TILE) ^ fold;
    }
    jackpot
}

/// The first tile whose jackpot hash is ≤ `bound`.
#[must_use]
pub fn search(m: &Matrices, c: &Commit, bound: U256) -> Option<Hit> {
    let (na, nbt) = noised(m, c);
    tiles(&m.dims)
        .into_iter()
        .enumerate()
        .find_map(|(tile, (a_rows, b_cols))| {
            let jp = tile_jackpot(&na, &nbt, &m.dims, &a_rows, &b_cols);
            (U256::from_little_endian(&compute_jackpot_hash(&jp, c.a_seed)) <= bound).then_some(
                Hit {
                    tile,
                    a_rows,
                    b_cols,
                },
            )
        })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::pearl::TEST_DIMS;
    use rand::SeedableRng;
    use std::collections::HashSet;
    use zk_pow::v2::api::sanity_checks::extract_difficulty_bound;

    /// Easy enough for a few attempts at TEST_DIMS, hard enough that the
    /// first tile rarely wins (exercises the search order).
    pub(crate) const TEST_NBITS: u32 = 0x1d04_0000;

    pub(crate) fn test_header() -> IncompleteBlockHeader {
        let h = kat_header();
        assert_eq!(h.nbits, TEST_NBITS);
        h
    }

    #[test]
    fn oracle_matches_try_mine_one() {
        let d = TEST_DIMS;
        let cfg = mining_config(&d);
        let h = test_header();
        let mut r1 = rand::rngs::StdRng::seed_from_u64(7);
        let mut r2 = rand::rngs::StdRng::seed_from_u64(7);
        let mut want_attempts = 0;
        let proof = loop {
            want_attempts += 1;
            let p = zk_pow::v2::mine::try_mine_one(
                &mut r1,
                d.m,
                d.n,
                d.k,
                h,
                cfg,
                None,
                false,
                CertVersion::V3.seed(),
            )
            .unwrap();
            if let Some(p) = p {
                break p;
            }
            assert!(want_attempts < 50, "zk-pow found nothing in 50 attempts");
        };
        let key = job_key(&h, &cfg);
        let bound = extract_difficulty_bound(h.nbits, &cfg);
        let mut attempts = 0;
        let hit = loop {
            attempts += 1;
            let m = random_matrices(&mut r2, &d);
            let c = commit(&key, &m, commit_b(&key, &m.bt), CertVersion::V3);
            if let Some(hit) = search(&m, &c, bound) {
                break hit;
            }
            assert!(attempts < want_attempts, "oracle ran past zk-pow's attempt");
        };
        assert_eq!(attempts, want_attempts);
        assert!(
            hit.tile > 0 || attempts > 1,
            "too easy: the very first tile won"
        );
        assert_eq!(proof.a.row_indices, hit.a_rows);
        assert_eq!(proof.bt.row_indices, hit.b_cols);
    }

    #[test]
    fn noised_values_fit_i8() {
        let d = TEST_DIMS;
        let cfg = mining_config(&d);
        let key = job_key(&test_header(), &cfg);
        let m = random_matrices(&mut rand::rngs::StdRng::seed_from_u64(1), &d);
        let c = commit(&key, &m, commit_b(&key, &m.bt), CertVersion::V3);
        let (na, nbt) = noised(&m, &c);
        assert_eq!(na.len(), d.m * d.k);
        assert_eq!(nbt.len(), d.n * d.k);
        assert!(na.iter().chain(&nbt).all(|&v| v != i8::MIN));
        assert_ne!(na, m.a, "noise was applied");
    }

    #[test]
    fn tiles_cover_every_output_once() {
        let d = TEST_DIMS;
        let mut seen = HashSet::new();
        let t = tiles(&d);
        assert_eq!(
            t.len(),
            d.m * d.n / (crate::pearl::ROWS_PATTERN.len() * crate::pearl::COLS_PATTERN.len())
        );
        for (rows, cols) in &t {
            for &r in rows {
                for &c in cols {
                    assert!(seen.insert((r, c)), "({r},{c}) twice");
                }
            }
        }
        assert_eq!(seen.len(), d.m * d.n);
    }
}
