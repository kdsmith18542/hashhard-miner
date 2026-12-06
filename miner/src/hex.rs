//! Hex helpers shared by the pool clients.

/// Decode lowercase or uppercase hex; errors on odd length or non-hex
/// (including non-ASCII: pool input never panics the miner).
pub fn unhex(s: &str) -> Result<Vec<u8>, String> {
    let shown = || s.chars().take(16).collect::<String>();
    let b = s.as_bytes();
    if !b.len().is_multiple_of(2) {
        return Err(format!("odd-length hex: {}…", shown()));
    }
    let nib = |c: u8| (c as char).to_digit(16);
    b.as_chunks::<2>()
        .0
        .iter()
        .map(|p| match (nib(p[0]), nib(p[1])) {
            (Some(h), Some(l)) => Ok((h * 16 + l) as u8),
            _ => Err(format!("not hex: {}…", shown())),
        })
        .collect()
}

/// Lowercase hex.
#[must_use]
pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::unhex;

    #[test]
    fn unhex_rejects_non_ascii_without_panicking() {
        assert!(unhex("a\u{e9}0").is_err());
        assert!(unhex("\u{e9}\u{e9}").is_err());
        assert_eq!(unhex("0aFf").unwrap(), vec![0x0a, 0xff]);
        let long = "z".repeat(10_000);
        assert!(
            unhex(&long).unwrap_err().len() < 200,
            "error must not echo the whole input"
        );
    }
}
