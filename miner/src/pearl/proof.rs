//! PlainProof assembly from chunk chaining values (the GPU keeps only the
//! leaf CVs of its matrices), wire encoding for `mining.submit`, and the
//! CPU self-check every share passes before it is sent.

use super::reference::{Hit, Matrices};
use super::{CertVersion, Dims};
use pearl_blake3::{pad_to_chunk_boundary, Blake3Hasher, MerkleProof, MerkleTree};
use std::collections::BTreeSet;
use zk_pow::v2::api::proof::IncompleteBlockHeader;
use zk_pow::v2::ffi::plain_proof::{MatrixMerkleProof, PlainProof};

/// Merkle leaf size of cert v1–v3 matrix commitments.
pub const CHUNK: usize = 1024;

/// Leaf chaining values of a matrix commitment (CPU; the GPU must match).
#[must_use]
pub fn leaf_cvs(matrix: &[i8], key: &[u8; 32]) -> Vec<[u8; 32]> {
    let bytes: Vec<u8> = matrix.iter().map(|&x| x as u8).collect();
    MerkleTree::new(&pad_to_chunk_boundary(&bytes), *key)
        .leaf_hashes()
        .to_vec()
}

/// Every layer of the tree over `leaves`, as `MerkleTree::with_chunk_len`
/// builds it: pairs merge, an odd last node is carried up, and the final
/// pair merges with the ROOT flag.
fn layers(leaves: &[[u8; 32]], key: &[u8; 32]) -> Vec<Vec<[u8; 32]>> {
    let hasher = Blake3Hasher::with_key(*key);
    let mut layers = vec![leaves.to_vec()];
    while layers.last().map_or(0, Vec::len) > 2 {
        let prev = layers.last().expect("layer");
        let next = prev
            .chunks(2)
            .map(|p| {
                if p.len() == 2 {
                    hasher.parent_cv(&p[0], &p[1])
                } else {
                    p[0]
                }
            })
            .collect();
        layers.push(next);
    }
    let last = layers.last().expect("layer");
    if last.len() == 2 {
        let root = hasher.root_cv(&last[0], &last[1]);
        layers.push(vec![root]);
    }
    layers
}

/// The Merkle multi-proof opening `rows` of a `num_rows`×`num_cols` int8
/// matrix, from its leaf CVs and the opened rows' bytes (`row_bytes[i]` is
/// row `rows[i]`, `num_cols` bytes). `num_cols` must be a multiple of
/// [`CHUNK`], so every leaf lies inside one row.
pub fn matrix_proof(
    leaf_cvs: &[[u8; 32]],
    key: &[u8; 32],
    rows: &[usize],
    row_bytes: &[Vec<u8>],
    num_rows: usize,
    num_cols: usize,
) -> Result<MatrixMerkleProof, String> {
    if num_cols == 0 || !num_cols.is_multiple_of(CHUNK) {
        return Err(format!(
            "pearl: k = {num_cols} is not a multiple of {CHUNK}"
        ));
    }
    let per_row = num_cols / CHUNK;
    if leaf_cvs.len() != num_rows * per_row || leaf_cvs.len() < 2 {
        return Err(format!(
            "pearl: {} leaf CVs for a {num_rows}x{num_cols} matrix",
            leaf_cvs.len()
        ));
    }
    if rows.len() != row_bytes.len() || row_bytes.iter().any(|r| r.len() != num_cols) {
        return Err("pearl: opened rows and row bytes disagree".into());
    }
    let layers = layers(leaf_cvs, key);
    let unique: BTreeSet<usize> = rows
        .iter()
        .flat_map(|&r| r * per_row..(r + 1) * per_row)
        .collect();
    let leaf_indices: Vec<usize> = unique.iter().copied().collect();
    let leaf_data = leaf_indices
        .iter()
        .map(|&leaf| {
            let (row, part) = (leaf / per_row, leaf % per_row);
            let at = rows
                .iter()
                .position(|&r| r == row)
                .expect("leaf of an opened row");
            row_bytes[at][part * CHUNK..(part + 1) * CHUNK].to_vec()
        })
        .collect();
    // Sibling walk of MerkleTree::get_multileaf_proof.
    let mut siblings = Vec::new();
    let mut current = unique;
    let mut level_len = leaf_cvs.len();
    let mut level = 0;
    while level_len > 1 && !current.is_empty() {
        let nodes = &layers[level];
        for &i in &current {
            if i % 2 == 1 {
                if !current.contains(&(i - 1)) {
                    siblings.push(nodes[i - 1]);
                }
            } else if !current.contains(&(i + 1)) && i + 1 < level_len {
                siblings.push(nodes[i + 1]);
            }
        }
        current = current.iter().map(|&i| i / 2).collect();
        level_len = level_len.div_ceil(2);
        level += 1;
    }
    let root = layers.last().expect("root layer")[0];
    Ok(MatrixMerkleProof {
        proof: MerkleProof {
            leaf_data,
            leaf_indices,
            total_leaves: leaf_cvs.len(),
            root,
            siblings,
        },
        row_indices: rows.to_vec(),
    })
}

/// A dense PlainProof from its two openings.
#[must_use]
pub fn plain_proof(d: &Dims, a: MatrixMerkleProof, bt: MatrixMerkleProof) -> PlainProof {
    PlainProof {
        m: d.m,
        n: d.n,
        k: d.k,
        noise_rank: super::RANK,
        a,
        bt,
        moe: None,
    }
}

/// The proof for an oracle hit (CPU path: tests, `--kat`).
pub fn oracle_proof(m: &Matrices, job_key: &[u8; 32], hit: &Hit) -> Result<PlainProof, String> {
    let d = m.dims;
    let open = |mat: &[i8], rows: &[usize], num_rows: usize| {
        let bytes: Vec<Vec<u8>> = rows
            .iter()
            .map(|&r| {
                mat[r * d.k..(r + 1) * d.k]
                    .iter()
                    .map(|&x| x as u8)
                    .collect()
            })
            .collect();
        matrix_proof(
            &leaf_cvs(mat, job_key),
            job_key,
            rows,
            &bytes,
            num_rows,
            d.k,
        )
    };
    Ok(plain_proof(
        &d,
        open(&m.a, &hit.a_rows, d.m)?,
        open(&m.bt, &hit.b_cols, d.n)?,
    ))
}

/// `plain_proof` field of `mining.submit`: base64 of the bincode (fixint)
/// bytes, zstd-compressed first when the pool chose zstd.
#[must_use]
pub fn encode(p: &PlainProof, zstd: bool) -> String {
    encode_raw(&to_bytes(p), zstd)
}

/// [`encode`] for PlainProof bytes already serialized (bincode fixint).
#[must_use]
pub fn encode_raw(raw: &[u8], zstd: bool) -> String {
    use base64::Engine;
    let compressed;
    let bytes = if zstd {
        compressed = zstd::encode_all(raw, 3).expect("zstd in memory");
        compressed.as_slice()
    } else {
        raw
    };
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// bincode (fixint) bytes of a PlainProof, as the pool deserializes them.
#[must_use]
pub fn to_bytes(p: &PlainProof) -> Vec<u8> {
    use bincode::Options;
    bincode::options()
        .with_fixint_encoding()
        .serialize(p)
        .expect("PlainProof serializes")
}

/// zk-pow's own verifier at the share bits (panics on hostile input are
/// caught): a share that fails here is a miner bug and is never sent.
pub fn self_verify(
    h: &IncompleteBlockHeader,
    p: &PlainProof,
    share_bits: u32,
    v: CertVersion,
) -> Result<(), String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        zk_pow::v2::api::verify::verify_plain_proof(h, p, Some(share_bits), v.seed())
    }))
    .map_err(|_| "pearl: verifier panicked".to_string())?
    .map_err(|e| format!("pearl: self-check failed: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pearl::reference::tests::{test_header, TEST_NBITS};
    use crate::pearl::reference::{commit, commit_b, job_key, random_matrices, search};
    use crate::pearl::{mining_config, TEST_DIMS};
    use pearl_blake3::{pad_to_chunk_boundary, MerkleTree};
    use rand::SeedableRng;
    use std::sync::OnceLock;
    use zk_pow::v2::api::sanity_checks::extract_difficulty_bound;

    struct Fixture {
        m: Matrices,
        key: [u8; 32],
        hit: Hit,
        zk: PlainProof,
    }

    /// The seeded attempt of `oracle_matches_try_mine_one`, computed once.
    fn fixture() -> &'static Fixture {
        static F: OnceLock<Fixture> = OnceLock::new();
        F.get_or_init(|| {
            let d = TEST_DIMS;
            let cfg = mining_config(&d);
            let h = test_header();
            let mut r1 = rand::rngs::StdRng::seed_from_u64(7);
            let zk = loop {
                if let Some(p) = zk_pow::v2::mine::try_mine_one(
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
                .unwrap()
                {
                    break p;
                }
            };
            let key = job_key(&h, &cfg);
            let bound = extract_difficulty_bound(h.nbits, &cfg);
            let mut r2 = rand::rngs::StdRng::seed_from_u64(7);
            loop {
                let m = random_matrices(&mut r2, &d);
                let c = commit(&key, &m, commit_b(&key, &m.bt), CertVersion::V3);
                if let Some(hit) = search(&m, &c, bound) {
                    break Fixture { m, key, hit, zk };
                }
            }
        })
    }

    fn wire(p: &PlainProof) -> Vec<u8> {
        use bincode::Options;
        bincode::options()
            .with_fixint_encoding()
            .serialize(p)
            .unwrap()
    }

    fn rows_of(m: &[i8], k: usize, rows: &[usize]) -> Vec<Vec<u8>> {
        rows.iter()
            .map(|&r| m[r * k..(r + 1) * k].iter().map(|&x| x as u8).collect())
            .collect()
    }

    #[test]
    fn proof_from_cvs_equals_merkle_tree_proof() {
        use rand::Rng;
        let (rows_n, k) = (256, 2048);
        let mut rng = rand::rngs::StdRng::seed_from_u64(3);
        let m: Vec<i8> = (0..rows_n * k)
            .map(|_| rng.random_range(-64..=64))
            .collect();
        let key = [9u8; 32];
        let rows = [3usize, 11, 67, 75];
        let ours = matrix_proof(
            &leaf_cvs(&m, &key),
            &key,
            &rows,
            &rows_of(&m, k, &rows),
            rows_n,
            k,
        )
        .unwrap();
        let bytes: Vec<u8> = m.iter().map(|&x| x as u8).collect();
        let tree = MerkleTree::new(&pad_to_chunk_boundary(&bytes), key);
        assert_eq!(tree.leaf_hashes(), leaf_cvs(&m, &key).as_slice());
        let leaves = MerkleTree::compute_leaf_indices_from_rows(&rows, (rows_n, k), CHUNK).unwrap();
        let want: MerkleProof = tree.get_multileaf_proof(&leaves);
        assert_eq!(ours.row_indices, rows);
        assert_eq!(ours.proof.leaf_indices, want.leaf_indices);
        assert_eq!(ours.proof.total_leaves, want.total_leaves);
        assert_eq!(ours.proof.root, want.root);
        assert_eq!(ours.proof.siblings, want.siblings);
        assert_eq!(ours.proof.leaf_data, want.leaf_data);
    }

    #[test]
    fn matrix_proof_rejects_cols_not_a_chunk_multiple() {
        let m = vec![1i8; 4 * 1000];
        let key = [1u8; 32];
        assert!(matrix_proof(
            &leaf_cvs(&m, &key),
            &key,
            &[0],
            &rows_of(&m, 1000, &[0]),
            4,
            1000
        )
        .is_err());
    }

    #[test]
    fn oracle_proof_equals_zk_pow_bytes() {
        let f = fixture();
        let ours = oracle_proof(&f.m, &f.key, &f.hit).unwrap();
        assert_eq!(wire(&ours), wire(&f.zk));
    }

    /// The pool's decoder (`hh_pearl::plain::decode_plain_proof`), reduced
    /// to the encodings this miner produces.
    fn pool_decode(b64: &str) -> Vec<u8> {
        use base64::Engine;
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(b64)
            .unwrap();
        match bytes.as_slice() {
            [0x28, 0xb5, 0x2f, 0xfd, ..] => zstd::decode_all(bytes.as_slice()).unwrap(),
            _ => bytes,
        }
    }

    #[test]
    fn encode_round_trips_through_the_pool_decoder() {
        let p = &fixture().zk;
        let raw = wire(p);
        let z = encode(p, true);
        let plain = encode(p, false);
        assert_eq!(pool_decode(&z), raw);
        assert_eq!(pool_decode(&plain), raw);
        assert!(PlainProof::deserialize_compat(&pool_decode(&z)).is_ok());
    }

    #[test]
    fn self_verify_accepts_oracle_proof_and_rejects_a_flipped_byte() {
        let f = fixture();
        let h = test_header();
        let p = oracle_proof(&f.m, &f.key, &f.hit).unwrap();
        self_verify(&h, &p, TEST_NBITS, CertVersion::V3).unwrap();
        let mut bad = p.clone();
        bad.a.proof.leaf_data[0][5] ^= 1;
        assert!(self_verify(&h, &bad, TEST_NBITS, CertVersion::V3).is_err());
    }
}
