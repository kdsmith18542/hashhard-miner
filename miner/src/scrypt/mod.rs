//! Scrypt (N=1024, r=1, p=1): hash, share targets and Stratum V1 jobs.
//!
//! The PoW hash is scrypt over the 80-byte header (header as password and
//! salt), 32 bytes out, reversed into big-endian so it compares directly
//! with targets. Ported from the HashHard pool (`hh-coins::scrypt_pow`,
//! `hh-gpuminer`), which checks shares with the same code.

use crate::hex::unhex;
use scrypt::Params;

pub mod cpu;
#[cfg(feature = "opencl")]
pub mod gpu;
#[cfg(feature = "opencl")]
pub mod opencl;

/// Litecoin mainnet genesis header and nonce: the CPU/GPU known answer.
pub const GENESIS_HEADER: &str = "010000000000000000000000000000000000000000000000000000000000000000000000d9ced4ed1130f7b7faad9be25323ffafa33232a17c3edf6cfd97bee6bafbdd97b9aa8e4ef0ff0f1ecd513f7c";
pub const GENESIS_NONCE: u64 = 2_084_524_493;

/// Bitcoin-style header length.
pub const HEADER_LEN: usize = 80;

/// PoW hash of an 80-byte header, big-endian.
#[must_use]
pub fn pow_hash(header: &[u8; HEADER_LEN]) -> [u8; 32] {
    let params = Params::new(10, 1, 1, 32).expect("fixed scrypt params");
    let mut out = [0u8; 32];
    scrypt::scrypt(header, header, &params, &mut out).expect("32-byte output");
    out.reverse();
    out
}

/// Hash with the little-endian nonce at bytes 76..80 replaced.
#[must_use]
pub fn pow_hash_with_nonce(header: &[u8; HEADER_LEN], nonce: u32) -> [u8; 32] {
    let mut h = *header;
    h[76..80].copy_from_slice(&nonce.to_le_bytes());
    pow_hash(&h)
}

/// Big-endian `hash <= target`.
#[must_use]
pub fn meets(hash: &[u8; 32], target: &[u8; 32]) -> bool {
    hash <= target
}

/// SHA-256d (coinbase txid and merkle folding).
#[must_use]
pub fn sha256d(bytes: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    Sha256::digest(Sha256::digest(bytes)).into()
}

/// Scrypt difficulty-1 target: `0x0000ffff` then zeros (pool convention).
#[must_use]
pub fn diff1_target() -> [u8; 32] {
    let mut t = [0u8; 32];
    t[2] = 0xff;
    t[3] = 0xff;
    t
}

/// Share target for a difficulty in milli-units (1000 = difficulty 1):
/// `diff1 * 1000 / diff_milli`, saturating at all-ones. Same maths as the
/// pool's `target_for_diff_milli`, so miner and pool agree on every share.
#[must_use]
pub fn target_for_diff_milli(diff_milli: u64) -> [u8; 32] {
    let d = u128::from(diff_milli.max(1));
    let mut prod = [0u8; 32];
    let mut carry: u128 = 0;
    let base = diff1_target();
    for i in (0..32).rev() {
        let v = u128::from(base[i]) * 1000 + carry;
        prod[i] = (v & 0xff) as u8;
        carry = v >> 8;
    }
    if carry > 0 {
        return [0xff; 32];
    }
    let mut out = [0u8; 32];
    let mut rem: u128 = 0;
    for i in 0..32 {
        let cur = (rem << 8) | u128::from(prod[i]);
        out[i] = (cur / d) as u8;
        rem = cur % d;
    }
    out
}

/// Share target for a stratum difficulty (floored at 0.001).
#[must_use]
pub fn share_target(difficulty: f64) -> [u8; 32] {
    let milli = (difficulty * 1000.0).round().max(1.0) as u64;
    target_for_diff_milli(milli)
}

/// Top 32 bits of a big-endian target: the GPU's candidate bound.
#[must_use]
pub fn target_hi(target: &[u8; 32]) -> u32 {
    u32::from_be_bytes([target[0], target[1], target[2], target[3]])
}

/// One `mining.notify`, decoded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Job {
    pub id: String,
    /// prevhash exactly as the notify carries it (word-swapped).
    pub prevhash: Vec<u8>,
    pub coinb1: Vec<u8>,
    pub coinb2: Vec<u8>,
    pub branch: Vec<[u8; 32]>,
    pub version: u32,
    pub nbits: u32,
    pub ntime: u32,
    pub clean: bool,
}

impl Job {
    /// Decode `mining.notify` params (Stratum V1, cpuminer conventions).
    pub fn from_notify(p: &serde_json::Value) -> Result<Self, String> {
        let s = |i: usize| {
            p.get(i)
                .and_then(serde_json::Value::as_str)
                .ok_or(format!("notify param {i} missing"))
        };
        let u = |i: usize| {
            u32::from_str_radix(s(i)?, 16).map_err(|_| format!("notify param {i} not hex"))
        };
        let prevhash = unhex(s(1)?)?;
        if prevhash.len() != 32 {
            return Err("prevhash is not 32 bytes".into());
        }
        let branch = p
            .get(4)
            .and_then(serde_json::Value::as_array)
            .ok_or("notify branch missing")?
            .iter()
            .map(|b| {
                let v = unhex(b.as_str().ok_or("branch entry not a string")?)?;
                <[u8; 32]>::try_from(v.as_slice())
                    .map_err(|_| "branch entry not 32 bytes".to_string())
            })
            .collect::<Result<_, String>>()?;
        Ok(Self {
            id: s(0)?.to_string(),
            prevhash,
            coinb1: unhex(s(2)?)?,
            coinb2: unhex(s(3)?)?,
            branch,
            version: u(5)?,
            nbits: u(6)?,
            ntime: u(7)?,
            clean: p
                .get(8)
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false),
        })
    }

    /// The 80-byte header for an extranonce pair and nonce.
    #[must_use]
    pub fn header(&self, en1: &[u8], en2: &[u8], nonce: u32) -> [u8; 80] {
        let mut cb = self.coinb1.clone();
        cb.extend_from_slice(en1);
        cb.extend_from_slice(en2);
        cb.extend_from_slice(&self.coinb2);
        let mut root = sha256d(&cb);
        for b in &self.branch {
            let mut cat = root.to_vec();
            cat.extend_from_slice(b);
            root = sha256d(&cat);
        }
        let mut h = [0u8; 80];
        h[..4].copy_from_slice(&self.version.to_le_bytes());
        // Each 4-byte word of the notify prevhash is reversed in the header.
        for (i, w) in self.prevhash.chunks(4).enumerate() {
            h[4 + 4 * i..8 + 4 * i].copy_from_slice(&[w[3], w[2], w[1], w[0]]);
        }
        h[36..68].copy_from_slice(&root);
        h[68..72].copy_from_slice(&self.ntime.to_le_bytes());
        h[72..76].copy_from_slice(&self.nbits.to_le_bytes());
        h[76..80].copy_from_slice(&nonce.to_le_bytes());
        h
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn hx(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    /// Litecoin mainnet genesis header (nBits 0x1e0ffff0).
    const GENESIS: &str = "010000000000000000000000000000000000000000000000000000000000000000000000d9ced4ed1130f7b7faad9be25323ffafa33232a17c3edf6cfd97bee6bafbdd97b9aa8e4ef0ff0f1ecd513f7c";

    pub fn genesis() -> [u8; 80] {
        hx(GENESIS).try_into().unwrap()
    }

    #[test]
    fn litecoin_genesis_pow_hash_kat() {
        let want = hx("0000050c34a64b415b6b15b37f2216634b5b1669cb9a2e38d76f7213b0671e00");
        assert_eq!(pow_hash(&genesis()).to_vec(), want);
    }

    #[test]
    fn litecoin_block_id_is_sha256d_not_scrypt() {
        let mut id = Sha256::digest(Sha256::digest(genesis())).to_vec();
        id.reverse();
        assert_eq!(
            id,
            hx("12a765e31ffd4059bada1e25190f6e98c99d9714d334efa41a195a7e7e04bfe2")
        );
        assert_ne!(id, pow_hash(&genesis()).to_vec());
    }

    #[test]
    fn differential_vectors_from_python_hashlib() {
        assert_eq!(
            pow_hash(&[0u8; 80]).to_vec(),
            hx("694b3a55a61339b43c01421b13f710e22e33a7eabda1cd48103bb9f376081d16")
        );
        let mut ramp = [0u8; 80];
        for (i, b) in ramp.iter_mut().enumerate() {
            *b = i as u8;
        }
        assert_eq!(
            pow_hash(&ramp).to_vec(),
            hx("d2a91baa45263cfd16c4fef0fb0776382d0e011ec70530496ef91d801a0a54bc")
        );
    }

    #[test]
    fn nonce_is_little_endian_at_76() {
        let h = genesis();
        let nonce = u32::from_le_bytes(h[76..80].try_into().unwrap());
        assert_eq!(nonce, 2_084_524_493);
        assert_eq!(pow_hash_with_nonce(&h, nonce), pow_hash(&h));
        assert_ne!(pow_hash_with_nonce(&h, nonce.wrapping_add(1)), pow_hash(&h));
    }

    #[test]
    fn meets_is_big_endian_and_inclusive() {
        let h = pow_hash(&genesis());
        assert!(meets(&h, &h));
        let mut lower = h;
        lower[2] -= 1; // 0x05 -> 0x04: strictly lower
        assert!(!meets(&h, &lower));
        assert!(meets(&h, &[0xff; 32]));
    }

    fn notify() -> serde_json::Value {
        serde_json::json!([
            "0000002a",
            "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff",
            "01000000010000",
            "ffffffff0100",
            ["0000000000000000000000000000000000000000000000000000000000000001"],
            "20000000",
            "1931f465",
            "6560a1b2",
            true
        ])
    }

    #[test]
    fn notify_decodes_and_header_follows_the_v1_layout() {
        let j = Job::from_notify(&notify()).unwrap();
        assert_eq!(
            (j.id.as_str(), j.version, j.nbits, j.ntime, j.clean),
            ("0000002a", 0x2000_0000, 0x1931_f465, 0x6560_a1b2, true)
        );
        let h = j.header(&[1, 2, 3, 4], &[0, 0, 0, 9], 0xdead_beef);
        assert_eq!(&h[..4], &0x2000_0000u32.to_le_bytes());
        assert_eq!(
            &h[4..8],
            &[0x33, 0x22, 0x11, 0x00],
            "prevhash words reversed"
        );
        assert_eq!(&h[72..76], &0x1931_f465u32.to_le_bytes());
        assert_eq!(&h[76..80], &0xdead_beefu32.to_le_bytes());
        let mut cb = j.coinb1.clone();
        cb.extend_from_slice(&[1, 2, 3, 4, 0, 0, 0, 9]);
        cb.extend_from_slice(&j.coinb2);
        let mut cat = sha256d(&cb).to_vec();
        cat.extend_from_slice(&j.branch[0]);
        assert_eq!(&h[36..68], &sha256d(&cat));
        let h2 = j.header(&[1, 2, 3, 4], &[0, 0, 0, 8], 0xdead_beef);
        assert_ne!(h[36..68], h2[36..68]);
        assert_eq!(h[..36], h2[..36]);
    }

    #[test]
    fn malformed_notify_is_an_error() {
        let mut n = notify();
        n[1] = serde_json::json!("00");
        assert!(Job::from_notify(&n).is_err());
        assert!(Job::from_notify(&serde_json::json!([])).is_err());
    }

    #[test]
    fn share_target_bound_matches_difficulty() {
        assert_eq!(target_hi(&share_target(1.0)), 0x0000_ffff);
        assert_eq!(target_hi(&share_target(256.0)), 0x0000_00ff);
    }

    #[test]
    fn share_target_extremes() {
        let asic = share_target(65536.0);
        assert!(asic < share_target(1.0));
        let sub = share_target(0.001);
        assert!(sub > share_target(1.0));
        assert_eq!(share_target(0.0), share_target(0.001)); // floor at 1 milli
    }
}
