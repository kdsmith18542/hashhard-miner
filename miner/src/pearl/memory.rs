//! GPU memory plan for one device at given Pearl dimensions, checked before
//! mining starts so a too-small card fails with advice, not mid-run.

use super::{proof::CHUNK, Dims, RANK};

/// Headroom for the driver, kernels' scratch and hit buffers.
const SLACK: u64 = 256 << 20;

/// Device bytes one Pearl attempt pipeline needs at `d`.
#[must_use]
pub fn bytes_needed(d: &Dims) -> u64 {
    let (m, n, k) = (d.m as u64, d.n as u64, d.k as u64);
    let cvs = |rows: u64| rows * k / CHUNK as u64 * 32;
    // A and Bᵀ, their noised copies, both leaf-CV arrays, the uniform noise
    // factors (E_AL m×r, E_BR n×r) and both ±1 permutations (k × 2 × u32).
    2 * (m + n) * k + cvs(m) + cvs(n) + (m + n) * RANK as u64 + 2 * k * 8 + SLACK
}

/// `Ok(bytes needed)` when `free_bytes` holds the plan, else an error that
/// names `--pearl-dims` and the shortfall.
pub fn plan_memory(d: &Dims, free_bytes: u64) -> Result<u64, String> {
    let need = bytes_needed(d);
    if need > free_bytes {
        return Err(format!(
            "pearl: {}x{}x{} needs {} MiB of GPU memory but {} MiB is free: \
             close other GPU programs or choose smaller --pearl-dims (N first)",
            d.m,
            d.n,
            d.k,
            need >> 20,
            free_bytes >> 20
        ));
    }
    Ok(need)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pearl::{DEFAULT_DIMS, TEST_DIMS};

    #[test]
    fn plan_memory_fits_default_dims_on_8gb() {
        // A GTX 1080 with the desktop running: ~7.5 GiB free.
        let need = plan_memory(&DEFAULT_DIMS, 7_500 << 20).unwrap();
        // A, Bᵀ and their noised copies alone are 2 × (m + n) × k bytes.
        assert!(need >= 2 * (2560 + 24576) * 65536, "{need}");
        assert!(need < 6 << 30, "{need}");
        assert!(bytes_needed(&TEST_DIMS) < bytes_needed(&DEFAULT_DIMS));
    }

    #[test]
    fn plan_memory_rejects_when_short() {
        let e = plan_memory(&DEFAULT_DIMS, 2 << 30).unwrap_err();
        assert!(e.contains("--pearl-dims"), "{e}");
        assert!(e.contains("MiB"), "{e}");
    }
}
