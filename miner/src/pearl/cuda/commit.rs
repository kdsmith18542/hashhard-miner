//! Keyed BLAKE3 commitment of a matrix on the GPU (`kernels/pearl/blake3.cu`):
//! chunk chaining values in parallel (1024-byte chunks, counter = index),
//! then the parent tree as `pearl_blake3::MerkleTree` builds it.

use super::{driver_error, Device};
use crate::pearl::proof::CHUNK;
use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};

/// The root and the leaf CVs (8 little-endian words per chunk, on the device)
/// of `blake3_keyed(pad_to_chunk_boundary(data[..rows*k]))`.
pub fn commit_gpu(
    dev: &Device,
    data: &CudaSlice<i8>,
    rows: usize,
    k: usize,
    key: [u8; 32],
) -> Result<([u8; 32], CudaSlice<u32>), String> {
    let len = rows * k;
    if len == 0 || data.len() < len {
        return Err("pearl GPU: commitment over an empty or short buffer".into());
    }
    let chunks = len.div_ceil(CHUNK);
    let s = &dev.stream;
    let module = dev.module("blake3")?;
    let fchunks = module
        .load_function("pearl_b3_chunks")
        .map_err(driver_error)?;
    let fparents = module
        .load_function("pearl_b3_parents")
        .map_err(driver_error)?;
    let key_words: Vec<u32> = key
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let gkey = s.clone_htod(&key_words).map_err(driver_error)?;
    let mut cvs = s.alloc_zeros::<u32>(chunks * 8).map_err(driver_error)?;
    {
        let (len64, nchunks) = (len as u64, chunks as u32);
        let mut b = s.launch_builder(&fchunks);
        b.arg(data)
            .arg(&len64)
            .arg(&nchunks)
            .arg(&gkey)
            .arg(&mut cvs);
        unsafe { b.launch(LaunchConfig::for_num_elems(nchunks)) }.map_err(driver_error)?;
    }
    if chunks == 1 {
        // A single chunk is its own root: hash it with ROOT (CPU, ≤ 1 KiB).
        // MerkleTree's single leaf is that root, not a chunk CV.
        let bytes: Vec<u8> = s.clone_dtoh(data).map_err(driver_error)?[..len]
            .iter()
            .map(|&x| x as u8)
            .collect();
        let root =
            pearl_blake3::blake3_digest(&pearl_blake3::pad_to_chunk_boundary(&bytes), Some(key));
        let words: Vec<u32> = root
            .chunks(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        return Ok((root, s.clone_htod(&words).map_err(driver_error)?));
    }
    let mut n = chunks;
    let mut level: Option<CudaSlice<u32>> = None;
    loop {
        let next_n = n.div_ceil(2);
        let mut out = s.alloc_zeros::<u32>(next_n * 8).map_err(driver_error)?;
        let (nn, root) = (n as u32, i32::from(n == 2));
        let input = level.as_ref().unwrap_or(&cvs);
        let mut b = s.launch_builder(&fparents);
        b.arg(input).arg(&nn).arg(&gkey).arg(&mut out).arg(&root);
        unsafe { b.launch(LaunchConfig::for_num_elems(next_n as u32)) }.map_err(driver_error)?;
        drop(b);
        if n == 2 {
            let w = s.clone_dtoh(&out).map_err(driver_error)?;
            let mut root = [0u8; 32];
            for (i, x) in w.iter().enumerate() {
                root[i * 4..i * 4 + 4].copy_from_slice(&x.to_le_bytes());
            }
            return Ok((root, cvs));
        }
        level = Some(out);
        n = next_n;
    }
}

/// Leaf CVs back on the host (only needed to build a proof).
pub fn cvs_to_host(dev: &Device, cvs: &CudaSlice<u32>) -> Result<Vec<[u8; 32]>, String> {
    let w = dev.stream.clone_dtoh(cvs).map_err(driver_error)?;
    Ok(w.chunks(8)
        .map(|c| {
            let mut cv = [0u8; 32];
            for (i, x) in c.iter().enumerate() {
                cv[i * 4..i * 4 + 4].copy_from_slice(&x.to_le_bytes());
            }
            cv
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pearl::proof::leaf_cvs;
    use pearl_blake3::{blake3_digest, pad_to_chunk_boundary};
    use rand::{Rng, SeedableRng};

    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn gpu_blake3_root_and_cvs_match_cpu() {
        let dev = Device::open(0).unwrap();
        let key = [9u8; 32];
        let mut r = rand::rngs::StdRng::seed_from_u64(3);
        for (rows, k) in [
            (1, 1),
            (1, 1023),
            (1, 1024),
            (1, 1025),
            (1, 3 * 1024 + 7),
            (256, 2048),
            (2560, 65536),
        ] {
            let data: Vec<i8> = (0..rows * k).map(|_| r.random()).collect();
            let buf = dev.stream.clone_htod(&data).unwrap();
            let (root, cvs) = commit_gpu(&dev, &buf, rows, k, key).unwrap();
            let bytes: Vec<u8> = data.iter().map(|&x| x as u8).collect();
            assert_eq!(
                root,
                blake3_digest(&pad_to_chunk_boundary(&bytes), Some(key)),
                "root {rows}x{k}"
            );
            assert_eq!(
                cvs_to_host(&dev, &cvs).unwrap(),
                leaf_cvs(&data, &key),
                "cvs {rows}x{k}"
            );
        }
    }
}
