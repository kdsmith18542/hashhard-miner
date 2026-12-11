//! One Pearl mining attempt on the GPU (`kernels/pearl/gen_noise.cu` plus the
//! GEMM and commitment kernels). Per job: Bᵀ (Philox4x32-10), its commitment
//! and its noised copy. Per attempt: a fresh A, its commitment, the seeds,
//! noised A, the GEMM. Proofs are built on the CPU from the hit's rows.

use super::commit::{commit_gpu, cvs_to_host};
use super::gemm::{tile_of, Gemm};
use super::{driver_error, Device};
use crate::pearl::proof::{matrix_proof, oracle_proof, plain_proof, to_bytes, CHUNK};
use crate::pearl::reference::{self, Commit, Hit, Matrices};
use crate::pearl::{mining_config, CertVersion, Dims, RANK};
use cudarc::driver::{CudaFunction, CudaSlice, LaunchConfig, PushKernelArg};
use pearl_blake3::blake3_digest;
use primitive_types::U256;
use zk_pow::v2::api::proof::IncompleteBlockHeader;
use zk_pow::v2::api::proof_utils::compute_jackpot_hash;
use zk_pow::v2::ffi::plain_proof::PlainProof;

/// zk-pow pearl_noise.rs seed labels ("A_tensor"/"B_tensor", zero-padded).
fn label(name: &[u8; 8]) -> [u32; 8] {
    let mut b = [0u8; 32];
    b[..8].copy_from_slice(name);
    words(&b)
}

fn words(b: &[u8; 32]) -> [u32; 8] {
    std::array::from_fn(|i| u32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap()))
}

/// Row-major copy of a K-panel buffer (see `Gemm::panelize`); `rotated`
/// undoes Bᵀ's word rotation (each 16-byte chunk's words rotated by two).
fn unpanel(p: &[i8], rows: usize, k: usize, rotated: bool) -> Vec<i8> {
    let pk = super::gemm::PANEL_K;
    let mut out = vec![0i8; rows * k];
    for r in 0..rows {
        for kk in 0..k {
            let src = if rotated { kk ^ 8 } else { kk };
            out[r * k + kk] = p[(src / pk) * rows * pk + r * pk + src % pk];
        }
    }
    out
}

/// Per-job state: Bᵀ's commitment and noise seed.
struct Job {
    key: [u8; 32],
    hash_b: [u8; 32],
    b_seed: [u8; 32],
    b_cvs: CudaSlice<u32>,
    b_cvs_host: Option<Vec<[u8; 32]>>,
}

/// Per-attempt state kept for proofs.
struct Last {
    commit: Commit,
    a_cvs: CudaSlice<u32>,
    a_cvs_host: Option<Vec<[u8; 32]>>,
}

struct Kernels {
    signal: CudaFunction,
    uniform: CudaFunction,
    perm: CudaFunction,
    apply: CudaFunction,
}

/// What one attempt found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttemptOut {
    pub commit: Commit,
    /// Tile ids whose jackpot hash ≤ bound, ascending.
    pub hits: Vec<usize>,
}

/// A device's attempt pipeline at fixed dims.
pub struct Attempt {
    pub dev: Device,
    d: Dims,
    /// Test hook: corrupt the next proofs (one leaf CV byte flipped).
    pub(crate) corrupt_proofs: bool,
    k: Kernels,
    gemm: Gemm,
    seed: u64,
    a: CudaSlice<i8>,
    na: CudaSlice<i8>,
    bt: CudaSlice<i8>,
    nbt: CudaSlice<i8>,
    e_a: CudaSlice<i8>,
    e_b: CudaSlice<i8>,
    perm_a: CudaSlice<u32>,
    perm_b: CudaSlice<u32>,
    label_a: CudaSlice<u32>,
    label_b: CudaSlice<u32>,
    job: Option<Job>,
    last: Option<Last>,
    b_loads: u64,
    attempts: u64,
}

impl Attempt {
    /// `seed` keys the Philox generator for A and Bᵀ.
    pub fn new(dev: Device, d: Dims, seed: u64) -> Result<Self, String> {
        super::gemm::check_dims(&d)?;
        let module = dev.module("gen_noise")?;
        let f = |n: &str| module.load_function(n).map_err(driver_error);
        let k = Kernels {
            signal: f("pearl_gen_signal")?,
            uniform: f("pearl_uniform")?,
            perm: f("pearl_perm")?,
            apply: f("pearl_noise_apply")?,
        };
        let gemm = Gemm::new(&dev)?;
        let s = dev.stream.clone();
        let i8s = |len| s.alloc_zeros::<i8>(len).map_err(driver_error);
        let u32s = |len| s.alloc_zeros::<u32>(len).map_err(driver_error);
        Ok(Self {
            a: i8s(d.m * d.k)?,
            na: i8s(d.m * d.k)?,
            bt: i8s(d.n * d.k)?,
            nbt: i8s(d.n * d.k)?,
            e_a: i8s(d.m * RANK)?,
            e_b: i8s(d.n * RANK)?,
            perm_a: u32s(2 * d.k)?,
            perm_b: u32s(2 * d.k)?,
            label_a: s.clone_htod(&label(b"A_tensor")).map_err(driver_error)?,
            label_b: s.clone_htod(&label(b"B_tensor")).map_err(driver_error)?,
            dev,
            d,
            corrupt_proofs: false,
            k,
            gemm,
            seed,
            job: None,
            last: None,
            b_loads: 0,
            attempts: 0,
        })
    }

    fn gen_signal(&self, which: GenTarget, stream: u64) -> Result<(), String> {
        let (buf, len) = match which {
            GenTarget::A => (&self.a, self.d.m * self.d.k),
            GenTarget::Bt => (&self.bt, self.d.n * self.d.k),
        };
        let (len, k0, k1) = (len as u64, self.seed as u32, (self.seed >> 32) as u32);
        let (s0, s1) = (stream as u32, (stream >> 32) as u32);
        let mut b = self.dev.stream.launch_builder(&self.k.signal);
        b.arg(buf).arg(&len).arg(&k0).arg(&k1).arg(&s0).arg(&s1);
        let cfg = LaunchConfig {
            grid_dim: (2048, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { b.launch(cfg) }.map(|_| ()).map_err(driver_error)
    }

    /// Noise for A (`b == false`) or Bᵀ keyed by `seed`, applied into the
    /// noised panel buffer.
    fn noise(&mut self, b: bool, seed: &[u8; 32]) -> Result<(), String> {
        let s = self.dev.stream.clone();
        let key = s.clone_htod(&words(seed)).map_err(driver_error)?;
        let (rows, kk) = (if b { self.d.n } else { self.d.m } as u32, self.d.k as u32);
        let (label, e, perm) = if b {
            (&self.label_b, &mut self.e_b, &mut self.perm_b)
        } else {
            (&self.label_a, &mut self.e_a, &mut self.perm_a)
        };
        let blocks = rows * (RANK as u32 / 32);
        let mut l = s.launch_builder(&self.k.uniform);
        l.arg(label).arg(&key).arg(&rows).arg(&mut *e);
        unsafe { l.launch(LaunchConfig::for_num_elems(blocks)) }.map_err(driver_error)?;
        let mut l = s.launch_builder(&self.k.perm);
        l.arg(label).arg(&key).arg(&kk).arg(&mut *perm);
        unsafe { l.launch(LaunchConfig::for_num_elems(kk.div_ceil(8))) }.map_err(driver_error)?;
        let (sig, out) = if b {
            (&self.bt, &mut self.nbt)
        } else {
            (&self.a, &mut self.na)
        };
        let mut l = s.launch_builder(&self.k.apply);
        let rot = i32::from(b);
        l.arg(sig)
            .arg(&*e)
            .arg(&*perm)
            .arg(out)
            .arg(&rows)
            .arg(&kk)
            .arg(&rot);
        let cfg = LaunchConfig {
            grid_dim: (2048, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { l.launch(cfg) }.map(|_| ()).map_err(driver_error)
    }

    #[must_use]
    pub fn dims(&self) -> Dims {
        self.d
    }

    /// The job key Bᵀ is loaded for, if any.
    #[must_use]
    pub fn job_key(&self) -> Option<[u8; 32]> {
        self.job.as_ref().map(|j| j.key)
    }

    /// How many times Bᵀ has been generated (once per job).
    #[must_use]
    pub fn b_loads(&self) -> u64 {
        self.b_loads
    }

    /// New job: generate Bᵀ, commit it and build its noised copy.
    pub fn load_job(&mut self, job_key: [u8; 32]) -> Result<(), String> {
        let d = self.d;
        self.b_loads += 1;
        self.job = None;
        self.last = None;
        self.gen_signal(GenTarget::Bt, self.b_loads << 1)?;
        let (hash_b, b_cvs) = commit_gpu(&self.dev, &self.bt, d.n, d.k, job_key)?;
        // hb depends only on hash_b and n, so Bᵀ's noise is fixed per job.
        let (_, hb) = CertVersion::V3
            .seed()
            .bind_roots(&hash_b, &hash_b, d.m as u32, d.n as u32);
        let b_seed = blake3_digest(&[&job_key[..], &hb[..]].concat(), None);
        self.noise(true, &b_seed)?;
        self.job = Some(Job {
            key: job_key,
            hash_b,
            b_seed,
            b_cvs,
            b_cvs_host: None,
        });
        Ok(())
    }

    /// New attempt: fresh A, commitments, seeds, noised A, GEMM.
    pub fn run(&mut self, bound: U256) -> Result<AttemptOut, String> {
        let d = self.d;
        let (key, hash_b, b_seed) = {
            let j = self.job.as_ref().ok_or("pearl GPU: no job loaded")?;
            (j.key, j.hash_b, j.b_seed)
        };
        self.attempts += 1;
        self.last = None;
        self.gen_signal(GenTarget::A, (self.attempts << 1) | 1)?;
        let (hash_a, a_cvs) = commit_gpu(&self.dev, &self.a, d.m, d.k, key)?;
        let (ha, _) = CertVersion::V3
            .seed()
            .bind_roots(&hash_a, &hash_b, d.m as u32, d.n as u32);
        let a_seed = blake3_digest(&[&b_seed[..], &ha[..]].concat(), None);
        self.noise(false, &a_seed)?;
        let commit = Commit {
            job_key: key,
            hash_a,
            hash_b,
            a_seed,
            b_seed,
        };
        self.last = Some(Last {
            commit,
            a_cvs,
            a_cvs_host: None,
        });
        let hits = self.search(bound)?;
        Ok(AttemptOut { commit, hits })
    }

    /// The GEMM again over the current noised matrices at another bound.
    pub fn search(&mut self, bound: U256) -> Result<Vec<usize>, String> {
        let a_seed = self
            .last
            .as_ref()
            .ok_or("pearl GPU: no attempt run")?
            .commit
            .a_seed;
        Ok(self
            .gemm
            .run(
                &self.dev, &self.na, &self.nbt, &self.d, a_seed, bound, false,
            )?
            .hits)
    }

    /// The plain proof for `tile` of the last attempt.
    pub fn proof(&mut self, tile: usize) -> Result<PlainProof, String> {
        let d = self.d;
        let (a_rows, b_cols) = tile_of(&d, tile);
        let s = self.dev.stream.clone();
        let rows_of = |m: &CudaSlice<i8>, idx: &[usize]| -> Result<Vec<Vec<u8>>, String> {
            idx.iter()
                .map(|&r| {
                    let v = s
                        .clone_dtoh(&m.slice(r * d.k..(r + 1) * d.k))
                        .map_err(driver_error)?;
                    Ok(v.into_iter().map(|x| x as u8).collect())
                })
                .collect()
        };
        let (a_bytes, b_bytes) = (rows_of(&self.a, &a_rows)?, rows_of(&self.bt, &b_cols)?);
        let job = self.job.as_mut().ok_or("pearl GPU: no job loaded")?;
        let last = self.last.as_mut().ok_or("pearl GPU: no attempt run")?;
        if job.b_cvs_host.is_none() {
            job.b_cvs_host = Some(cvs_to_host(&self.dev, &job.b_cvs)?);
        }
        if last.a_cvs_host.is_none() {
            last.a_cvs_host = Some(cvs_to_host(&self.dev, &last.a_cvs)?);
        }
        let mut a_cvs = std::borrow::Cow::Borrowed(last.a_cvs_host.as_deref().unwrap_or_default());
        if self.corrupt_proofs {
            a_cvs.to_mut()[a_rows[0] * d.k / CHUNK][0] ^= 1;
        }
        let pa = matrix_proof(&a_cvs, &job.key, &a_rows, &a_bytes, d.m, d.k)?;
        let pb = matrix_proof(
            job.b_cvs_host.as_deref().unwrap_or_default(),
            &job.key,
            &b_cols,
            &b_bytes,
            d.n,
            d.k,
        )?;
        Ok(plain_proof(&d, pa, pb))
    }

    /// The last attempt's signal matrices, downloaded.
    pub fn matrices(&self) -> Result<Matrices, String> {
        let s = &self.dev.stream;
        Ok(Matrices {
            dims: self.d,
            a: s.clone_dtoh(&self.a).map_err(driver_error)?,
            bt: s.clone_dtoh(&self.bt).map_err(driver_error)?,
        })
    }

    /// The last attempt's noised matrices, downloaded, row-major.
    pub fn noised(&self) -> Result<(Vec<i8>, Vec<i8>), String> {
        let s = &self.dev.stream;
        let d = self.d;
        Ok((
            unpanel(
                &s.clone_dtoh(&self.na).map_err(driver_error)?,
                d.m,
                d.k,
                false,
            ),
            unpanel(
                &s.clone_dtoh(&self.nbt).map_err(driver_error)?,
                d.n,
                d.k,
                true,
            ),
        ))
    }
}

#[derive(Clone, Copy)]
enum GenTarget {
    A,
    Bt,
}

/// Checks one GPU attempt against the CPU oracle on `h`: commitments and
/// seeds, noised matrices, the hit set at a ~1 % bound and the first hit's
/// proof bytes. The oracle runs on one thread. `Ok` names what was checked.
pub fn oracle_check(at: &mut Attempt, h: &IncompleteBlockHeader) -> Result<String, String> {
    let d = at.dims();
    let key = reference::job_key(h, &mining_config(&d));
    at.load_job(key)?;
    let out = at.run(U256::zero())?;
    let m = at.matrices()?;
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .map_err(|e| format!("pearl kat: {e}"))?;
    let (c, noised, hashes) = one.install(|| {
        let c = reference::commit(&key, &m, reference::commit_b(&key, &m.bt), CertVersion::V3);
        let (na, nbt) = reference::noised(&m, &c);
        let hashes: Vec<U256> = reference::tiles(&d)
            .iter()
            .map(|(r, cc)| {
                let jp = reference::tile_jackpot(&na, &nbt, &d, r, cc);
                U256::from_little_endian(&compute_jackpot_hash(&jp, c.a_seed))
            })
            .collect();
        (c, (na, nbt), hashes)
    });
    if out.commit != c {
        return Err(format!(
            "pearl kat: commitments/seeds differ: GPU {:?}, CPU {c:?}",
            out.commit
        ));
    }
    if at.noised()? != noised {
        return Err("pearl kat: noised matrices differ from the CPU oracle".into());
    }
    let mut sorted = hashes.clone();
    sorted.sort();
    let bound = sorted[sorted.len() / 100];
    let want: Vec<usize> = (0..hashes.len()).filter(|&i| hashes[i] <= bound).collect();
    let got = at.search(bound)?;
    if got != want {
        return Err(format!(
            "pearl kat: hit set differs: GPU {got:?}, CPU {want:?}"
        ));
    }
    let tile = want[0];
    let (a_rows, b_cols) = tile_of(&d, tile);
    let gpu = to_bytes(&at.proof(tile)?);
    let cpu = to_bytes(&one.install(|| {
        oracle_proof(
            &m,
            &key,
            &Hit {
                tile,
                a_rows,
                b_cols,
            },
        )
    })?);
    if gpu != cpu {
        return Err("pearl kat: proof bytes differ from the CPU oracle".into());
    }
    Ok(format!(
        "known-answer test passed: commitments, noise, {} hits and proof bytes ({} B) match the CPU oracle",
        want.len(),
        gpu.len()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pearl::reference::tests::test_header;
    use crate::pearl::TEST_DIMS;

    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn gpu_attempt_matches_oracle_end_to_end() {
        let mut at = Attempt::new(Device::open(0).unwrap(), TEST_DIMS, 42).unwrap();
        let what = oracle_check(&mut at, &test_header()).unwrap();
        assert!(what.contains("proof"), "{what}");
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn oracle_check_catches_a_corrupted_proof() {
        let mut at = Attempt::new(Device::open(0).unwrap(), TEST_DIMS, 42).unwrap();
        at.corrupt_proofs = true;
        let e = oracle_check(&mut at, &test_header()).unwrap_err();
        assert!(e.contains("proof"), "{e}");
    }
}
