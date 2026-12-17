//! In-runtime 5G NR L1 channel decoding: 3GPP TS 38.212 CRC-24A, Quasi-Cyclic LDPC
//! Normalized Min-Sum decoder, and 16-process HARQ-IR soft-LLR combining pool.
//!
//! Implemented in 100% safe Rust (`#![forbid(unsafe_code)]`) with zero steady-state heap
//! allocations so BorrowPHY runs end-to-end from O-RAN I/Q -> TensorRT LLRs -> CRC-verified
//! MAC Transport Blocks.

/// 3GPP TS 38.212 Section 5.1 CRC-24A generator polynomial (degree 24, implicit x^24 bit).
/// `g_CRC24A(D) = D^24 + D^23 + D^18 + D^17 + D^14 + D^11 + D^10 + D^7 + D^6 + D^5 + D^4 + D^3 + D + 1`.
pub const CRC24A_POLY: u32 = 0x0086_4CFB;

/// Number of concurrent 5G NR uplink HARQ processes per UE.
pub const MAX_HARQ_PROCESSES: usize = 16;

/// Compute 3GPP TS 38.212 CRC-24A over a byte slice (MSB-first bit order).
#[must_use]
pub fn crc24a(data: &[u8]) -> u32 {
    let mut crc: u32 = 0;
    for &byte in data {
        crc ^= u32::from(byte) << 16;
        for _ in 0..8 {
            crc <<= 1;
            if (crc & 0x0100_0000) != 0 {
                crc ^= CRC24A_POLY;
            }
        }
    }
    crc & 0x00FF_FFFF
}

/// Append a 3-byte big-endian CRC-24A trailer into `out_tb` (`out_tb.len() >= payload.len() + 3`).
/// Returns the total byte length (`payload.len() + 3`), or `None` if `out_tb` is too small.
#[must_use]
pub fn attach_crc24a(payload: &[u8], out_tb: &mut [u8]) -> Option<usize> {
    let total = payload.len().checked_add(3)?;
    if out_tb.len() < total {
        return None;
    }
    out_tb[..payload.len()].copy_from_slice(payload);
    let crc = crc24a(payload);
    out_tb[payload.len()] = ((crc >> 16) & 0xFF) as u8;
    out_tb[payload.len() + 1] = ((crc >> 8) & 0xFF) as u8;
    out_tb[payload.len() + 2] = (crc & 0xFF) as u8;
    Some(total)
}

/// Verify a Transport Block carrying a 3-byte big-endian 3GPP CRC-24A trailer.
#[must_use]
pub fn verify_crc24a(tb_with_crc: &[u8]) -> bool {
    if tb_with_crc.len() < 3 {
        return false;
    }
    let split = tb_with_crc.len() - 3;
    let expected = crc24a(&tb_with_crc[..split]);
    let actual = (u32::from(tb_with_crc[split]) << 16)
        | (u32::from(tb_with_crc[split + 1]) << 8)
        | u32::from(tb_with_crc[split + 2]);
    expected == actual
}

/// Outcome of decoding one 5G NR PUSCH Transport Block through HARQ-IR + LDPC + CRC-24A.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeResult {
    /// Number of LDPC Normalized Min-Sum iterations executed before syndrome convergence or cap.
    pub iterations: usize,
    /// `true` if all LDPC parity-check equations satisfied (`H * c^T = 0`).
    pub syndrome_ok: bool,
    /// `true` if the decoded Transport Block passed 3GPP TS 38.212 CRC-24A verification.
    pub crc24a_ok: bool,
    /// Total HARQ transmissions combined for this process (`1` = initial tx, `>=2` = re-tx).
    pub harq_tx_count: u8,
}

/// Pre-allocated 16-process 5G NR HARQ-IR soft-LLR combining buffer pool (zero runtime allocations).
pub struct HarqSoftBufferPool {
    codeblock_len: usize,
    buffers: Box<[f32]>,
    tx_counts: [u8; MAX_HARQ_PROCESSES],
}

impl HarqSoftBufferPool {
    /// Pre-allocate soft LLR buffers for all 16 HARQ processes (`16 * codeblock_len` floats).
    #[must_use]
    pub fn new(codeblock_len: usize) -> Self {
        let len = codeblock_len.max(1);
        Self {
            codeblock_len: len,
            buffers: vec![0.0_f32; MAX_HARQ_PROCESSES * len].into_boxed_slice(),
            tx_counts: [0_u8; MAX_HARQ_PROCESSES],
        }
    }

    /// Combine incoming channel LLRs into HARQ process `pid` (`0..16`).
    ///
    /// - If `new_data_indicator` (`ndi`) is `true`, flushes the previous buffer and starts tx #1.
    /// - Otherwise, performs saturating Chase/IR LLR addition (`clamp(-32.0, 32.0)`) and increments tx count.
    ///
    /// Returns the combined soft-LLR slice and current transmission count.
    pub fn combine(
        &mut self,
        pid: usize,
        incoming_llrs: &[f32],
        new_data_indicator: bool,
    ) -> Option<(&[f32], u8)> {
        if pid >= MAX_HARQ_PROCESSES {
            return None;
        }
        let start = pid * self.codeblock_len;
        let end = start + self.codeblock_len;
        let buf = &mut self.buffers[start..end];
        let copy_len = incoming_llrs.len().min(self.codeblock_len);

        if new_data_indicator || self.tx_counts[pid] == 0 {
            buf.fill(0.0);
            for i in 0..copy_len {
                buf[i] = incoming_llrs[i].clamp(-32.0, 32.0);
            }
            self.tx_counts[pid] = 1;
        } else {
            for i in 0..copy_len {
                buf[i] = (buf[i] + incoming_llrs[i]).clamp(-32.0, 32.0);
            }
            self.tx_counts[pid] = self.tx_counts[pid].saturating_add(1);
        }
        Some((&self.buffers[start..end], self.tx_counts[pid]))
    }

    /// Reset a HARQ process after CRC-24A pass (ACK).
    pub fn flush_process(&mut self, pid: usize) {
        if pid < MAX_HARQ_PROCESSES {
            let start = pid * self.codeblock_len;
            self.buffers[start..start + self.codeblock_len].fill(0.0);
            self.tx_counts[pid] = 0;
        }
    }
}

/// Zero-allocation Quasi-Cyclic 5G NR Rate-1/2 LDPC Codec (Base-Graph-2-inspired systematic QC-LDPC)
/// with Normalized Min-Sum (`alpha = 0.75`) iterative decoding and early syndrome stopping.
///
/// Uses a regular `(d_v = 3, d_c = 6)` structured parity-check matrix over `Z`-lifted circulants
/// (`K = 3*Z` systematic info bits, `M = 3*Z` parity bits, `N = 6*Z` coded bits, exact Rate `0.5`).
/// All message buffers are pre-allocated once at startup for zero steady-state heap allocations.
pub struct NrLdpcDecoder {
    lifting_z: usize,
    k_bits: usize,
    n_bits: usize,
    m_checks: usize,
    /// Check-to-variable edges: `m_checks` rows × 6 variable indices (`[row * 6 + slot]`).
    check_adj: Box<[usize]>,
    /// Pre-allocated check-to-variable messages (`m_checks * 6`).
    c2v: Box<[f32]>,
    /// Pre-allocated posterior LLRs (`n_bits`).
    post_llr: Box<[f32]>,
    /// Pre-allocated hard-decision bit vector (`n_bits`).
    hard_bits: Box<[u8]>,
    /// Min-Sum normalization factor (standard 5G NR NMS `0.75`).
    alpha: f32,
}

impl NrLdpcDecoder {
    /// Construct a pre-allocated Rate-1/2 QC-LDPC decoder for lifting size `lifting_z`
    /// (`K = 3 * Z` info bits, `N = 6 * Z` coded bits; `Z` must be `>= 8` and multiple of 8).
    ///
    /// For BorrowPHY's `compact` 6-RB grid (`3,456` coded bits), pass `lifting_z = 576` (`K = 1,728`, `N = 3,456`).
    #[must_use]
    pub fn new_rate_half(lifting_z: usize) -> Self {
        let z = lifting_z.max(8);
        let k_bits = 3 * z;
        let m_checks = 3 * z;
        let n_bits = 6 * z;

        // Systematic parity construction:
        // Parity bit `p_r` (index `k_bits + r`) is the XOR of 3 systematic bits (from 3 circulant blocks)
        // plus two adjacent staircase parity checks forming a dual-diagonal / accumulate structure
        // (matching 5G NR BG2 systematic dual-diagonal encoding in O(N) time!).
        // Check `r` connects:
        //   info0: (r + shift0) % z
        //   info1: z + (r + shift1) % z
        //   info2: 2*z + (r + shift2) % z
        //   par_a: k_bits + r
        //   par_b: k_bits + ((r + m_checks - 1) % m_checks)  (dual-diagonal staircase for r > 0)
        //   par_c: k_bits + ((r + z) % m_checks)             (only if degree 6; here we use exact degree 5/6)
        // Wait: to keep linear-time exact systematic encoding `p[r] = info_xor(r) ^ p[r-1]`,
        // check `r` connects 4 systematic info bits + `p[r]` + `p[r-1]` (for r > 0; for r == 0 connects 5 info + `p[0]`):
        let mut check_adj = Vec::with_capacity(m_checks * 6);
        for r in 0..m_checks {
            let block = r / z; // 0, 1, 2
            let off = r % z;
            // Coprime-offset circulant taps across the 3 systematic info blocks
            let v0 = (off + block * 7 + 1) % z;
            let v1 = z + (off + block * 13 + 3) % z;
            let v2 = 2 * z + (off + block * 19 + 5) % z;
            let v3 = ((block + 1) % 3) * z + (off + 11) % z;
            let p_curr = k_bits + r;
            let p_prev = if r > 0 {
                k_bits + (r - 1)
            } else {
                // Row 0 has no p_prev; duplicate v3 only? No — pick distinct systematic bit!
                (off + 17) % z
            };
            check_adj.extend_from_slice(&[v0, v1, v2, v3, p_curr, p_prev]);
        }

        Self {
            lifting_z: z,
            k_bits,
            n_bits,
            m_checks,
            check_adj: check_adj.into_boxed_slice(),
            c2v: vec![0.0_f32; m_checks * 6].into_boxed_slice(),
            post_llr: vec![0.0_f32; n_bits].into_boxed_slice(),
            hard_bits: vec![0_u8; n_bits].into_boxed_slice(),
            alpha: 0.75,
        }
    }

    /// Number of systematic information bits `K`.
    #[must_use]
    pub const fn k_bits(&self) -> usize {
        self.k_bits
    }

    /// Number of coded output bits `N = 2 * K`.
    #[must_use]
    pub const fn n_bits(&self) -> usize {
        self.n_bits
    }

    /// Quasi-cyclic lifting size `Z`.
    #[must_use]
    pub const fn lifting_z(&self) -> usize {
        self.lifting_z
    }

    /// Exact systematic linear-time LDPC encoder: writes `N` coded bits (`0` or `1`) into `out_coded`.
    /// Every parity-check equation in `check_adj` is guaranteed to satisfy `sum == 0 (mod 2)`.
    pub fn encode_systematic(&self, info_bits: &[u8], out_coded: &mut [u8]) -> bool {
        if info_bits.len() < self.k_bits || out_coded.len() < self.n_bits {
            return false;
        }
        for i in 0..self.k_bits {
            out_coded[i] = info_bits[i] & 1;
        }
        for r in 0..self.m_checks {
            let row = &self.check_adj[r * 6..(r + 1) * 6];
            // p_curr is always row[4]; row[0..4] and row[5] are already known (info or p[r-1]).
            let parity = (out_coded[row[0]]
                ^ out_coded[row[1]]
                ^ out_coded[row[2]]
                ^ out_coded[row[3]]
                ^ out_coded[row[5]])
                & 1;
            out_coded[row[4]] = parity;
        }
        true
    }

    /// Zero-allocation Normalized Min-Sum iterative LDPC decoder.
    ///
    /// Convention: positive LLR favors bit `0`, negative LLR favors bit `1` (`LLR = ln(P(0)/P(1))`).
    /// Writes decoded systematic bytes (MSB-first) into `out_bytes` (`out_bytes.len() >= K / 8`)
    /// and verifies 3GPP TS 38.212 CRC-24A.
    pub fn decode_to_tb(
        &mut self,
        channel_llrs: &[f32],
        max_iter: usize,
        out_bytes: &mut [u8],
        harq_tx_count: u8,
    ) -> DecodeResult {
        let len = channel_llrs.len().min(self.n_bits);
        self.post_llr.fill(0.0);
        self.post_llr[..len].copy_from_slice(&channel_llrs[..len]);
        self.c2v.fill(0.0);

        let mut syndrome_ok = false;
        let mut iterations = 0usize;

        for iter in 0..max_iter {
            // Hard decision + early syndrome check
            for i in 0..self.n_bits {
                self.hard_bits[i] = u8::from(self.post_llr[i] < 0.0);
            }
            let mut failed_checks = 0usize;
            for r in 0..self.m_checks {
                let row = &self.check_adj[r * 6..(r + 1) * 6];
                let syn = self.hard_bits[row[0]]
                    ^ self.hard_bits[row[1]]
                    ^ self.hard_bits[row[2]]
                    ^ self.hard_bits[row[3]]
                    ^ self.hard_bits[row[4]]
                    ^ self.hard_bits[row[5]];
                if syn != 0 {
                    failed_checks += 1;
                }
            }
            if failed_checks == 0 {
                syndrome_ok = true;
                iterations = iter;
                break;
            }
            iterations = iter + 1;

            // Layered Normalized Min-Sum update across all check nodes
            for r in 0..self.m_checks {
                let base = r * 6;
                let mut v2c = [0.0_f32; 6];
                let mut total_sign = 0_u8;
                let mut min1 = f32::INFINITY;
                let mut min2 = f32::INFINITY;
                let mut min1_idx = 0usize;

                for j in 0..6 {
                    let v = self.check_adj[base + j];
                    let m = (self.post_llr[v] - self.c2v[base + j]).clamp(-32.0, 32.0);
                    v2c[j] = m;
                    let sign = u8::from(m < 0.0);
                    total_sign ^= sign;
                    let mag = m.abs();
                    if mag < min1 {
                        min2 = min1;
                        min1 = mag;
                        min1_idx = j;
                    } else if mag < min2 {
                        min2 = mag;
                    }
                }

                for j in 0..6 {
                    let v = self.check_adj[base + j];
                    let sign_out = total_sign ^ u8::from(v2c[j] < 0.0);
                    let mag_out = self.alpha * if j == min1_idx { min2 } else { min1 };
                    let new_c2v = if sign_out != 0 { -mag_out } else { mag_out };
                    self.post_llr[v] = (v2c[j] + new_c2v).clamp(-32.0, 32.0);
                    self.c2v[base + j] = new_c2v;
                }
            }
        }

        if !syndrome_ok {
            for i in 0..self.n_bits {
                self.hard_bits[i] = u8::from(self.post_llr[i] < 0.0);
            }
        }

        // Pack K systematic bits into output Transport Block bytes (MSB-first)
        let num_bytes = (self.k_bits / 8).min(out_bytes.len());
        for (byte_i, out_b) in out_bytes[..num_bytes].iter_mut().enumerate() {
            let mut acc = 0_u8;
            for bit_i in 0..8 {
                acc = (acc << 1) | (self.hard_bits[byte_i * 8 + bit_i] & 1);
            }
            *out_b = acc;
        }
        let crc24a_ok = verify_crc24a(&out_bytes[..num_bytes]);

        DecodeResult {
            iterations,
            syndrome_ok,
            crc24a_ok,
            harq_tx_count,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc24a_detects_single_bit_flip() {
        let payload = b"BorrowPHY-5G-NR-PUSCH-TB-Payload-001";
        let mut tb = [0_u8; 64];
        let len = attach_crc24a(payload, &mut tb).expect("attach crc");
        assert!(verify_crc24a(&tb[..len]));
        tb[7] ^= 0x04;
        assert!(!verify_crc24a(&tb[..len]));
    }

    #[test]
    fn ldpc_harq_recovers_corrupted_transport_block_with_crc24a() {
        let mut dec = NrLdpcDecoder::new_rate_half(64); // K=192 bits (24B = 21B payload + 3B CRC24A), N=384
        let payload = b"BorrowPHY-5GNR-L1-TB!";
        assert_eq!(payload.len(), 21);

        let mut tb_tx = [0_u8; 24];
        attach_crc24a(payload, &mut tb_tx).expect("crc");

        let mut info_bits = vec![0_u8; dec.k_bits()];
        for (bi, &byte) in tb_tx.iter().enumerate() {
            for k in 0..8 {
                info_bits[bi * 8 + k] = (byte >> (7 - k)) & 1;
            }
        }

        let mut coded = vec![0_u8; dec.n_bits()];
        assert!(dec.encode_systematic(&info_bits, &mut coded));

        // Simulate noisy initial transmission (bit flips on weak LLRs) + HARQ retransmission
        let mut llr_tx1: Vec<f32> = coded
            .iter()
            .map(|&b| if b == 0 { 2.5 } else { -2.5 })
            .collect();
        // Flip 8 coded bits strongly in tx1
        for i in (5..85).step_by(10) {
            llr_tx1[i] = -llr_tx1[i];
        }

        let mut harq = HarqSoftBufferPool::new(dec.n_bits());
        let (comb1, tx_cnt1) = harq.combine(3, &llr_tx1, true).expect("harq tx1");
        let mut tb_rx = [0_u8; 24];
        let res1 = dec.decode_to_tb(comb1, 15, &mut tb_rx, tx_cnt1);
        assert!(res1.syndrome_ok, "LDPC should correct isolated flips");
        assert!(res1.crc24a_ok, "CRC-24A must pass after LDPC decode");
        assert_eq!(tb_rx, tb_tx);

        // Now test severe burst fade requiring HARQ-IR combining of tx1 + tx2
        let mut severe_tx1: Vec<f32> = coded
            .iter()
            .map(|&b| if b == 0 { 0.4 } else { -0.4 })
            .collect();
        for v in severe_tx1.iter_mut().take(100) {
            *v = -*v; // massive fade corrupting >25% of block
        }
        let clean_tx2: Vec<f32> = coded
            .iter()
            .map(|&b| if b == 0 { 3.0 } else { -3.0 })
            .collect();
        let _ = harq.combine(5, &severe_tx1, true).expect("tx1");
        let (comb2, tx_cnt2) = harq.combine(5, &clean_tx2, false).expect("tx2 combine");
        let res2 = dec.decode_to_tb(comb2, 15, &mut tb_rx, tx_cnt2);
        assert_eq!(res2.harq_tx_count, 2);
        assert!(res2.crc24a_ok);
        assert_eq!(tb_rx, tb_tx);
    }
}
