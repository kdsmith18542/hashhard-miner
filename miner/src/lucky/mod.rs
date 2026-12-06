//! LuckyHash (Lucky Lode's PoW) for the merged pool: preimage assembly from
//! the pool's `header_hex` and the reference hash from the pinned `lm-pow`.

use crate::hex::unhex;

pub mod cpu;
#[cfg(feature = "opencl")]
pub mod gpu;

/// Known-answer block shared with the pool (hh-coins merged.rs): at this
/// height and nonce the header hashes to `KAT1_DIGEST`.
pub const KAT1_FIELDS: &str = "040001004be05ab8615f0ed0cfc6b627f49b4ca17fdca6ff38bfad1c24a8e36b30301f94f9d75f34cf2c618fed558dfab13770b157e5f4d6d238ec7a7675dc9c7de7dd2afbc2f4300c01f0b7820d00e3347c8da4ee614674376cbc45359daa54f9b5493e9e40de6a497e091e";
pub const KAT1_DIGEST: &str = "0000084b84e488b6b81333ea578dd0e3f0d9ff9605721b03b1e8e78e04213817";
pub const KAT1_HEIGHT: u64 = 827;
pub const KAT1_NONCE: u64 = 1_178_842;

/// Target equal to the KAT1 digest: exactly KAT1_NONCE meets it nearby.
#[must_use]
pub fn kat1_target() -> [u8; 32] {
    unhex(KAT1_DIGEST)
        .expect("const hex")
        .try_into()
        .expect("32 bytes")
}

/// Fixed header fields before the solution blob.
pub const FIELDS_LEN: usize = 108;

/// `fields108 || CompactSize(len) || solution` from the pool's
/// `header_hex` (`fields108 || solution`, no length prefix).
pub fn preimage(header_hex: &str) -> Result<Vec<u8>, String> {
    let raw = unhex(header_hex)?;
    if raw.len() < FIELDS_LEN {
        return Err(format!(
            "header is {} bytes, need at least {FIELDS_LEN}",
            raw.len()
        ));
    }
    let (fields, solution) = raw.split_at(FIELDS_LEN);
    let mut out = Vec::with_capacity(raw.len() + 9);
    out.extend_from_slice(fields);
    let n = solution.len();
    match n {
        0..=0xfc => out.push(n as u8),
        0xfd..=0xffff => {
            out.push(0xfd);
            out.extend_from_slice(&(n as u16).to_le_bytes());
        }
        _ => {
            out.push(0xfe);
            out.extend_from_slice(&(n as u32).to_le_bytes());
        }
    }
    out.extend_from_slice(solution);
    Ok(out)
}

/// LuckyHash digest (big-endian), exactly as the chain and pool compute it.
#[must_use]
pub fn reference(preimage: &[u8], height: u64, nonce: u64) -> [u8; 32] {
    lm_pow::pow_hash(preimage, nonce, height)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    // Known-answer vectors shared with the pool (hh-coins merged.rs).
    const KAT2_FIELDS: &str = "04000100173821048ee7e8b1031b720596ffd9f0e3d08d57ea3313b8b688e4844b08000086761907acd77b7fbb7cd3af00322a5732d20b27fc4b05c9faddae627817c149fbc2f4300c01f0b7820d00e3347c8da4ee614674376cbc45359daa54f9b5493e6542de6a33fe0a1e";
    const KAT2_SOLUTION: &str = "4c4c4d4ddb70f13e81ede156a5f91bf8ce9ae1e068f853c378b21c26c2cdc543f6e6db835e885741000000000000000000000000";
    const KAT2_DIGEST: &str = "000004a5d1abcca913583b24ec2a9b4a1380c868fea37b1140a42815036a4886";

    pub use super::{kat1_target, KAT1_FIELDS, KAT1_HEIGHT, KAT1_NONCE};

    #[test]
    fn lucky_kat1() {
        let p = preimage(KAT1_FIELDS).unwrap();
        assert_eq!(p.len(), FIELDS_LEN + 1, "empty solution gets a 0x00 length");
        assert_eq!(
            crate::hex::hex(&reference(&p, KAT1_HEIGHT, KAT1_NONCE)),
            KAT1_DIGEST
        );
    }

    #[test]
    fn lucky_kat2() {
        let p = preimage(&format!("{KAT2_FIELDS}{KAT2_SOLUTION}")).unwrap();
        assert_eq!(crate::hex::hex(&reference(&p, 828, 1_200_797)), KAT2_DIGEST);
    }

    #[test]
    fn compact_size_prefix_long_solution() {
        let hex = format!("{KAT1_FIELDS}{}", "ab".repeat(300));
        let p = preimage(&hex).unwrap();
        assert_eq!(&p[108..111], &[0xfd, 0x2c, 0x01]);
        assert_eq!(p.len(), 108 + 3 + 300);
        let short = preimage(&format!("{KAT1_FIELDS}{}", "ab".repeat(252))).unwrap();
        assert_eq!(short[108], 252);
        assert_eq!(short.len(), 108 + 1 + 252);
        // 253 is the first length that needs the 3-byte form.
        let edge = preimage(&format!("{KAT1_FIELDS}{}", "ab".repeat(253))).unwrap();
        assert_eq!(&edge[108..111], &[0xfd, 0xfd, 0x00]);
        assert_eq!(edge.len(), 108 + 3 + 253);
    }

    #[test]
    fn short_header_is_an_error() {
        assert!(preimage("00").is_err());
        assert!(preimage("zz").is_err());
    }
}
