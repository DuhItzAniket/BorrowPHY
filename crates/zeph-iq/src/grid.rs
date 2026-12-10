//! 5G NR / 6G OFDM resource grid geometry and baseband sample types.

/// Precision of baseband I/Q and LLR tensor elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SampleDtype {
    /// 32-bit IEEE 754 floating-point (FP32).
    F32,
    /// 16-bit IEEE 754 half-precision floating-point (FP16).
    F16,
}

impl SampleDtype {
    /// Size of one scalar element in bytes.
    #[must_use]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
        }
    }
}

/// IEEE 754 binary16 (FP16) scalar wrapper for half-bandwidth zero-copy PCIe DMA.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct F16(pub u16);

impl F16 {
    /// Convert an IEEE 754 `f32` to `F16` (round-to-nearest-even).
    #[must_use]
    pub fn from_f32(value: f32) -> Self {
        let bits = value.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let frac = bits & 0x007f_ffff;

        if exp == 0xff {
            // NaN or Inf
            let nan_bit = if frac != 0 { 0x0200 } else { 0 };
            return Self(sign | 0x7c00 | nan_bit | ((frac >> 13) as u16));
        }

        let unbiased = exp - 127 + 15;
        if unbiased >= 0x1f {
            // Overflow to Inf
            return Self(sign | 0x7c00);
        }
        if unbiased <= 0 {
            if unbiased < -10 {
                return Self(sign);
            }
            let mant = (frac | 0x0080_0000) >> (1 - unbiased);
            let round = (mant >> 13) + ((mant >> 12) & 1);
            return Self(sign | (round as u16));
        }

        let half_exp = (unbiased as u16) << 10;
        let half_frac = (frac >> 13) as u16;
        let round_bit = ((frac >> 12) & 1) as u16;
        Self(sign | (half_exp + half_frac + round_bit))
    }

    /// Convert this `F16` back to `f32`.
    #[must_use]
    pub fn to_f32(self) -> f32 {
        let bits = self.0;
        let sign = u32::from(bits & 0x8000) << 16;
        let exp = (bits >> 10) & 0x1f;
        let frac = u32::from(bits & 0x03ff);

        let f32_bits = if exp == 0 {
            if frac == 0 {
                sign
            } else {
                // Subnormal
                let mut m = frac;
                let mut e: i32 = -14;
                while (m & 0x0400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                m &= 0x03ff;
                let exp32 = ((e + 127) as u32) << 23;
                sign | exp32 | (m << 13)
            }
        } else if exp == 0x1f {
            sign | 0x7f80_0000 | (frac << 13)
        } else {
            let exp32 = (u32::from(exp) + (127 - 15)) << 23;
            sign | exp32 | (frac << 13)
        };
        f32::from_bits(f32_bits)
    }

    /// Raw 16-bit IEEE 754 representation.
    #[must_use]
    pub const fn to_bits(self) -> u16 {
        self.0
    }
}

/// Complex baseband sample in interleaved 32-bit floating-point format.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Complex32 {
    /// In-phase (real) component.
    pub re: f32,
    /// Quadrature (imaginary) component.
    pub im: f32,
}

impl Complex32 {
    /// Construct a new complex baseband sample.
    #[must_use]
    pub const fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }
}

/// Dimensions of a 5G NR PUSCH OFDM resource grid for a single inference batch.
///
/// Matches the stacked real/imaginary Sionna neural receiver layout:
/// - Input I/Q tensor shape: `[batch_size, 2 * num_rx_ant, num_ofdm_symbols, num_subcarriers]`
/// - Output LLR tensor shape: `[batch_size, num_ofdm_symbols, num_subcarriers, bits_per_symbol]`
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OfdmGridShape {
    /// Number of slots batched together (typically 1 for ultra-low-latency RAN).
    pub batch_size: usize,
    /// Number of receive antennas (`N_rx`).
    pub num_rx_ant: usize,
    /// Number of OFDM symbols per slot (14 for normal cyclic prefix in 5G NR).
    pub num_ofdm_symbols: usize,
    /// Number of active subcarriers (`12 * N_RB`, e.g., 72 for 6 RBs or 864 for 72 RBs).
    pub num_subcarriers: usize,
    /// Modulation order in bits per symbol (2 = QPSK, 4 = 16-QAM, 6 = 64-QAM).
    pub bits_per_symbol: usize,
}

impl OfdmGridShape {
    /// Standard lightweight 5G NR PUSCH slot configuration for prototyping and parity tests:
    /// 1 slot batch, 2 RX antennas, 14 OFDM symbols, 72 subcarriers (6 RBs), 16-QAM (4 bits/sym).
    #[must_use]
    pub const fn nr_pusch_compact() -> Self {
        Self {
            batch_size: 1,
            num_rx_ant: 2,
            num_ofdm_symbols: 14,
            num_subcarriers: 72,
            bits_per_symbol: 4,
        }
    }

    /// 5G NR FR1 20 MHz-class PUSCH configuration (51 RBs = 612 subcarriers, 4 RX antennas, 16-QAM).
    #[must_use]
    pub const fn nr_pusch_51rb() -> Self {
        Self {
            batch_size: 1,
            num_rx_ant: 4,
            num_ofdm_symbols: 14,
            num_subcarriers: 612,
            bits_per_symbol: 4,
        }
    }

    /// 5G NR FR1 100 MHz wideband PUSCH configuration (273 RBs = 3276 subcarriers, 4 RX antennas, 64-QAM).
    #[must_use]
    pub const fn nr_pusch_273rb() -> Self {
        Self {
            batch_size: 1,
            num_rx_ant: 4,
            num_ofdm_symbols: 14,
            num_subcarriers: 3276,
            bits_per_symbol: 6,
        }
    }

    /// Input tensor dimensions `[B, 2 * N_rx, N_sym, N_sc]`.
    #[must_use]
    pub const fn iq_dims(&self) -> [usize; 4] {
        [
            self.batch_size,
            2 * self.num_rx_ant,
            self.num_ofdm_symbols,
            self.num_subcarriers,
        ]
    }

    /// Output LLR tensor dimensions `[B, N_sym, N_sc, bits_per_symbol]`.
    #[must_use]
    pub const fn llr_dims(&self) -> [usize; 4] {
        [
            self.batch_size,
            self.num_ofdm_symbols,
            self.num_subcarriers,
            self.bits_per_symbol,
        ]
    }

    /// Total scalar `f32` elements in the stacked real/imag I/Q input tensor.
    #[must_use]
    pub const fn iq_len(&self) -> usize {
        self.batch_size * (2 * self.num_rx_ant) * self.num_ofdm_symbols * self.num_subcarriers
    }

    /// Total scalar `f32` elements in the output LLR tensor.
    #[must_use]
    pub const fn llr_len(&self) -> usize {
        self.batch_size * self.num_ofdm_symbols * self.num_subcarriers * self.bits_per_symbol
    }

    /// Total coded bits produced per slot (for throughput in Mbps calculation).
    #[must_use]
    pub const fn coded_bits_per_slot(&self) -> usize {
        self.llr_len()
    }
}

#[cfg(test)]
mod tests {
    use super::F16;

    #[test]
    fn f16_roundtrip_accuracy() {
        for &v in &[0.0_f32, -0.0, 1.0, -1.0, 0.5, 0.6324555, -12.25, 1024.0] {
            let h = F16::from_f32(v);
            let back = h.to_f32();
            assert!(
                (back - v).abs() <= 1e-2 * v.abs().max(1.0),
                "f16 roundtrip failed for {v}: got {back}"
            );
        }
    }
}
