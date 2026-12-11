//! DP4A noisy GEMM with jackpot folding (`kernels/pearl/gemm_dp4a.cu`).
//! One thread owns one jackpot tile (8 rows × 16 columns of OneZeroMiner's
//! pattern); a 256-thread block covers 128 rows × 256 columns.

use super::{driver_error, Device};
use crate::pearl::Dims;
use cudarc::driver::{CudaFunction, CudaSlice, LaunchConfig, PushKernelArg};
use primitive_types::U256;

/// K bytes per panel of the GEMM's input layout (`KS` in the kernel).
pub const PANEL_K: usize = 32;
/// Block tile of the widest kernel: rows × columns of C per block (every
/// kernel's block divides it).
pub const BLOCK_M: usize = 256;
pub const BLOCK_N: usize = 256;
/// Most hits one launch records (a share is ~1 per 10^7 tiles at pool
/// difficulty; this only bounds a too-easy test target).
pub const MAX_HITS: usize = 4096;

/// What one GEMM launch found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GemmOut {
    /// Tile ids (oracle `tiles()` order) whose jackpot hash ≤ bound, ascending.
    pub hits: Vec<usize>,
    /// Every tile's 16-word jackpot, only when requested (tests).
    pub jackpots: Option<Vec<[u32; 16]>>,
}

/// Rows of A and columns of Bᵀ of tile `id` (oracle `tiles()` order):
/// row offsets step {0,2,4,6} within each 32-row period, column offsets
/// 0..8 within each 128-column period.
#[must_use]
pub fn tile_of(d: &Dims, id: usize) -> (Vec<usize>, Vec<usize>) {
    let col_tiles = d.n / crate::pearl::COLS_PATTERN.len();
    let (rt, ct) = (id / col_tiles, id % col_tiles);
    let r0 = (rt / 4) * 32 + (rt % 4) * 2;
    let c0 = (ct / 8) * 128 + ct % 8;
    (
        crate::pearl::ROWS_PATTERN
            .iter()
            .map(|&r| r0 + r as usize)
            .collect(),
        crate::pearl::COLS_PATTERN
            .iter()
            .map(|&c| c0 + c as usize)
            .collect(),
    )
}

/// Dims this kernel accepts: whole blocks and whole 32-byte k stages.
pub fn check_dims(d: &Dims) -> Result<(), String> {
    if d.m == 0
        || !d.m.is_multiple_of(BLOCK_M)
        || d.n == 0
        || !d.n.is_multiple_of(BLOCK_N)
        || d.k == 0
        || !d.k.is_multiple_of(crate::pearl::RANK)
    {
        return Err(format!(
            "pearl GPU: --pearl-dims {}x{}x{} must have M a multiple of {BLOCK_M}, N of {BLOCK_N} and K of {}",
            d.m,
            d.n,
            d.k,
            crate::pearl::RANK
        ));
    }
    Ok(())
}

/// The loaded GEMM kernel and its reusable result buffers.
pub struct Gemm {
    f: CudaFunction,
    /// Rows, columns and threads per block of the loaded kernel.
    block: (usize, usize, u32),
    fill: CudaFunction,
    panelize: CudaFunction,
    count: CudaSlice<u32>,
    hits: CudaSlice<u32>,
}

impl Gemm {
    pub fn new(dev: &Device) -> Result<Self, String> {
        let module = dev.module("gemm_dp4a")?;
        // Tuning override: PEARL_GEMM_KERNEL=pearl_gemm_h | pearl_gemm_h256 | pearl_gemm.
        let name = std::env::var("PEARL_GEMM_KERNEL").unwrap_or_else(|_| "pearl_gemm_h".into());
        let block = match name.as_str() {
            "pearl_gemm_h256" => (256, 128, 512),
            "pearl_gemm_h" => (128, 128, 256),
            _ => (128, BLOCK_N, 256),
        };
        Ok(Self {
            f: module.load_function(&name).map_err(driver_error)?,
            block,
            fill: module.load_function("pearl_fill").map_err(driver_error)?,
            panelize: module
                .load_function("pearl_panelize")
                .map_err(driver_error)?,
            count: dev.stream.alloc_zeros(1).map_err(driver_error)?,
            hits: dev.stream.alloc_zeros(MAX_HITS).map_err(driver_error)?,
        })
    }

    /// Fills `buf` with deterministic int8 values in [-127, 127] (bench/tests).
    pub fn fill(&self, dev: &Device, buf: &mut CudaSlice<i8>, seed: u32) -> Result<(), String> {
        let len = buf.len() as u64;
        let mut b = dev.stream.launch_builder(&self.fill);
        b.arg(buf).arg(&len).arg(&seed);
        let cfg = LaunchConfig {
            grid_dim: (1024, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { b.launch(cfg) }.map(|_| ()).map_err(driver_error)
    }

    /// Copies row-major `src` (rows × k) into `dst` in the K-panel layout
    /// the GEMM reads: byte (row, kk) at (kk / PANEL_K)·rows·PANEL_K +
    /// row·PANEL_K + kk % PANEL_K.
    pub fn panelize(
        &self,
        dev: &Device,
        src: &CudaSlice<i8>,
        dst: &mut CudaSlice<i8>,
        rows: usize,
        k: usize,
        rotate: bool,
    ) -> Result<(), String> {
        if src.len() < rows * k || dst.len() < rows * k || !k.is_multiple_of(PANEL_K) {
            return Err("pearl GPU: bad panelize sizes".into());
        }
        let (r, kk, rot) = (rows as i32, k as i32, i32::from(rotate));
        let mut b = dev.stream.launch_builder(&self.panelize);
        b.arg(src).arg(dst).arg(&r).arg(&kk).arg(&rot);
        let cfg = LaunchConfig {
            grid_dim: (1024, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { b.launch(cfg) }.map(|_| ()).map_err(driver_error)
    }

    /// See [`gemm_jackpots`].
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        dev: &Device,
        na: &CudaSlice<i8>,
        nbt: &CudaSlice<i8>,
        d: &Dims,
        a_seed: [u8; 32],
        bound: U256,
        want_jackpots: bool,
    ) -> Result<GemmOut, String> {
        check_dims(d)?;
        if na.len() < d.m * d.k || nbt.len() < d.n * d.k {
            return Err("pearl GPU: matrix buffers smaller than the dims".into());
        }
        let s = &dev.stream;
        let key: Vec<u32> = a_seed
            .chunks(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let mut le = [0u8; 32];
        bound.to_little_endian(&mut le);
        let bound: Vec<u32> = le
            .chunks(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let key = s.clone_htod(&key).map_err(driver_error)?;
        let bound = s.clone_htod(&bound).map_err(driver_error)?;
        let tiles =
            d.m * d.n / (crate::pearl::ROWS_PATTERN.len() * crate::pearl::COLS_PATTERN.len());
        let mut jp = s
            .alloc_zeros::<u32>(if want_jackpots { tiles * 16 } else { 1 })
            .map_err(driver_error)?;
        s.memset_zeros(&mut self.count).map_err(driver_error)?;
        let (m, n, k) = (d.m as i32, d.n as i32, d.k as i32);
        let max_hits = MAX_HITS as u32;
        let want = i32::from(want_jackpots);
        let mut b = s.launch_builder(&self.f);
        b.arg(na)
            .arg(nbt)
            .arg(&m)
            .arg(&n)
            .arg(&k)
            .arg(&key)
            .arg(&bound);
        b.arg(&mut self.count)
            .arg(&mut self.hits)
            .arg(&max_hits)
            .arg(&mut jp)
            .arg(&want);
        let cfg = LaunchConfig {
            grid_dim: ((d.n / self.block.1) as u32, (d.m / self.block.0) as u32, 1),
            block_dim: (self.block.2, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { b.launch(cfg) }.map_err(driver_error)?;
        let count = s.clone_dtoh(&self.count).map_err(driver_error)?[0] as usize;
        let mut hits: Vec<usize> = if count == 0 {
            Vec::new()
        } else {
            let h = s.clone_dtoh(&self.hits).map_err(driver_error)?;
            h[..count.min(MAX_HITS)]
                .iter()
                .map(|&x| x as usize)
                .collect()
        };
        hits.sort_unstable();
        let jackpots = if want_jackpots {
            let flat = s.clone_dtoh(&jp).map_err(driver_error)?;
            Some(flat.chunks(16).map(|c| c.try_into().unwrap()).collect())
        } else {
            None
        };
        Ok(GemmOut { hits, jackpots })
    }
}

/// Runs the GEMM over noised A (m×k) and noised Bᵀ (n×k), both int8 on
/// the device in the K-panel layout ([`Gemm::panelize`]), and checks every tile's jackpot hash (keyed by
/// `a_seed`) against `bound`. Past [`MAX_HITS`] hits an arbitrary
/// `MAX_HITS` of them are returned.
pub fn gemm_jackpots(
    dev: &Device,
    na: &CudaSlice<i8>,
    nbt: &CudaSlice<i8>,
    d: &Dims,
    a_seed: [u8; 32],
    bound: U256,
    want_jackpots: bool,
) -> Result<GemmOut, String> {
    Gemm::new(dev)?.run(dev, na, nbt, d, a_seed, bound, want_jackpots)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pearl::reference::{tile_jackpot, tiles};
    use crate::pearl::TEST_DIMS;
    use rand::{Rng, SeedableRng};
    use zk_pow::v2::api::proof_utils::compute_jackpot_hash;

    fn random_noised(d: &Dims, seed: u64) -> (Vec<i8>, Vec<i8>) {
        let mut r = rand::rngs::StdRng::seed_from_u64(seed);
        let na = (0..d.m * d.k).map(|_| r.random_range(-127..=127)).collect();
        let nbt = (0..d.n * d.k).map(|_| r.random_range(-127..=127)).collect();
        (na, nbt)
    }

    fn panelized(dev: &Device, na: &[i8], nbt: &[i8], d: &Dims) -> (CudaSlice<i8>, CudaSlice<i8>) {
        let g = Gemm::new(dev).unwrap();
        let up = |v: &[i8], rows, rotate| {
            let src = dev.stream.clone_htod(v).unwrap();
            let mut dst = dev.stream.alloc_zeros::<i8>(v.len()).unwrap();
            g.panelize(dev, &src, &mut dst, rows, d.k, rotate).unwrap();
            dst
        };
        (up(na, d.m, false), up(nbt, d.n, true))
    }

    #[test]
    fn tile_of_matches_oracle_tiles() {
        let d = TEST_DIMS;
        for (id, t) in tiles(&d).into_iter().enumerate() {
            assert_eq!(tile_of(&d, id), t, "tile {id}");
        }
    }

    #[test]
    fn check_dims_accepts_test_and_default() {
        check_dims(&TEST_DIMS).unwrap();
        check_dims(&crate::pearl::DEFAULT_DIMS).unwrap();
        assert!(check_dims(&Dims {
            m: 64,
            n: 256,
            k: 2048
        })
        .is_err());
        assert!(check_dims(&Dims {
            m: 128,
            n: 128,
            k: 2048
        })
        .is_err());
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn gpu_jackpots_equal_oracle_test_dims() {
        let d = TEST_DIMS;
        let (na, nbt) = random_noised(&d, 11);
        let dev = Device::open(0).unwrap();
        let (gna, gnbt) = panelized(&dev, &na, &nbt, &d);
        let out = gemm_jackpots(&dev, &gna, &gnbt, &d, [5; 32], U256::zero(), true).unwrap();
        let jp = out.jackpots.unwrap();
        let t = tiles(&d);
        assert_eq!(jp.len(), t.len());
        for (i, (rows, cols)) in t.iter().enumerate() {
            assert_eq!(jp[i], tile_jackpot(&na, &nbt, &d, rows, cols), "tile {i}");
        }
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn gpu_hits_equal_oracle_search() {
        let d = TEST_DIMS;
        let (na, nbt) = random_noised(&d, 12);
        let seed = [7u8; 32];
        let hashes: Vec<U256> = tiles(&d)
            .iter()
            .map(|(r, c)| {
                U256::from_little_endian(&compute_jackpot_hash(
                    &tile_jackpot(&na, &nbt, &d, r, c),
                    seed,
                ))
            })
            .collect();
        let mut sorted = hashes.clone();
        sorted.sort();
        let bound = sorted[sorted.len() / 100]; // ~1 % of tiles
        let want: Vec<usize> = (0..hashes.len()).filter(|&i| hashes[i] <= bound).collect();
        let dev = Device::open(0).unwrap();
        let (gna, gnbt) = panelized(&dev, &na, &nbt, &d);
        let out = gemm_jackpots(&dev, &gna, &gnbt, &d, seed, bound, false).unwrap();
        assert_eq!(out.hits, want);
        assert!(out.jackpots.is_none());
    }
}
