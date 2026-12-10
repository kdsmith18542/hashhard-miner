//! Decode a captured plain proof (plan Task 0, step 3): print its dims and
//! mining configuration as JSON, and check it with zk-pow's verifier.
use base64::Engine;
use zk_pow::v2::api::proof::IncompleteBlockHeader;
use zk_pow::v2::api::seed::SeedDerivation;
use zk_pow::v2::ffi::plain_proof::PlainProof;

fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: pearl_decode_proof FILE.b64");
    let b64 = std::fs::read_to_string(&path).expect("read");
    let raw = base64::engine::general_purpose::STANDARD
        .decode(b64.trim())
        .expect("base64");
    let proof = PlainProof::deserialize_compat(&raw).expect("PlainProof");
    let hex = include_str!("../tests/data/header-regtest-h1-76.hex").trim();
    let bytes: Vec<u8> = (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
        .collect();
    let header = IncompleteBlockHeader::from_bytes(&bytes).expect("header");
    let (_, public) =
        zk_pow::v2::api::plain_proof::parse_plain_proof(header, &proof, SeedDerivation::Salted)
            .expect("parse");
    let cfg = &public.mining_config;
    let verdict = zk_pow::v2::api::verify::verify_plain_proof(
        &header,
        &proof,
        Some(0x207fffff),
        SeedDerivation::Salted,
    );
    println!(
        "{}",
        serde_json::json!({
            "source": "OneZeroMiner 1.8.7 on GTX 1080, captured 2026-12-09 (plan Task 0)",
            "m": proof.m, "n": proof.n, "k": proof.k, "noise_rank": proof.noise_rank,
            "common_dim": cfg.common_dim, "rank": cfg.rank,
            "rows_pattern": cfg.rows_pattern.to_list(), "cols_pattern": cfg.cols_pattern.to_list(),
            "a_rows": proof.a.row_indices, "bt_rows": proof.bt.row_indices,
            "raw_bytes": raw.len(), "base64_chars": b64.trim().len(),
            "verifies_at_0x207fffff_salted": verdict.is_ok(),
        })
    );
    if let Err(e) = verdict {
        eprintln!("verify: {e}");
    }
}
