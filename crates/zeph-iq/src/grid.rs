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
