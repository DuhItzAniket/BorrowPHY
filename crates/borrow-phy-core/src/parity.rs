//! Binary test vector I/O and numerical parity verification against Sionna ground truth.

use std::fs;
use std::io;
use std::path::Path;

/// Numerical parity summary comparing runtime output LLRs against Sionna ground truth.
#[derive(Debug, Clone, Copy)]
pub struct ParityReport {
    /// Total LLR elements compared.
    pub num_elements: usize,
    /// Mean Absolute Error (`mean(|actual - expected|)`).
    pub mae: f64,
    /// Maximum Absolute Error (`max(|actual - expected|)`).
    pub max_abs_err: f32,
    /// Root Mean Square Error.
    pub rmse: f64,
    /// Fraction of hard-decision bit signs (`llr >= 0.0`) that disagreed.
    pub sign_mismatch_rate: f64,
}

impl ParityReport {
    /// Returns `true` if parity satisfies the given max absolute error tolerance.
    #[must_use]
    pub fn within_tolerance(&self, max_abs_tol: f32) -> bool {
        self.max_abs_err <= max_abs_tol
    }
}

/// Read a tightly packed little-endian `f32` binary file (`iq_input.bin` / `llr_expected.bin`).
pub fn read_f32_bin(path: impl AsRef<Path>) -> io::Result<Vec<f32>> {
    let bytes = fs::read(path)?;
    if bytes.len() % 4 != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("binary file length {} is not a multiple of 4 bytes", bytes.len()),
        ));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

/// Compare `actual` output LLRs against `expected` Sionna ground-truth LLRs.
///
/// # Panics
/// Panics if `actual.len() != expected.len()`.
#[must_use]
pub fn evaluate_llr_parity(actual: &[f32], expected: &[f32]) -> ParityReport {
    assert_eq!(
        actual.len(),
        expected.len(),
        "LLR slice length mismatch: actual={}, expected={}",
        actual.len(),
        expected.len()
    );
    let n = actual.len();
    if n == 0 {
        return ParityReport {
            num_elements: 0,
            mae: 0.0,
            max_abs_err: 0.0,
            rmse: 0.0,
            sign_mismatch_rate: 0.0,
        };
    }

    let mut sum_abs = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut max_abs = 0.0_f32;
    let mut sign_mismatches = 0usize;

    for (&a, &e) in actual.iter().zip(expected.iter()) {
        let diff = (a - e).abs();
        if diff > max_abs {
            max_abs = diff;
        }
        let d64 = f64::from(diff);
        sum_abs += d64;
        sum_sq += d64 * d64;
        if (a >= 0.0) != (e >= 0.0) {
            sign_mismatches += 1;
        }
    }

    ParityReport {
        num_elements: n,
        mae: sum_abs / (n as f64),
        max_abs_err: max_abs,
        rmse: (sum_sq / (n as f64)).sqrt(),
        sign_mismatch_rate: (sign_mismatches as f64) / (n as f64),
    }
}
