//! O-RAN Open Fronthaul Split 7.2x eCPRI U-Plane parser and BFP9 I/Q decompressor.
//!
//! Zero-copy, zero-allocation, panic-free (`#![forbid(unsafe_code)]`) wire parser converting
//! incoming O-RAN Split 7.2x eCPRI User-Plane packets with Block Floating Point 9-bit (BFP9)
//! PRB compression directly into BorrowPHY's page-locked `PinnedSlot` buffers (`f32` or `F16`).
//!
//! Wire layout (big-endian network byte order per eCPRI v2.0 & O-RAN WG4 CUS-Plane):
//! - Bytes `0..4`  : eCPRI Common Header (`ver/res/C`, `msg_type=0x00`, `payload_size: u16`)
//! - Bytes `4..8`  : eCPRI IQ Transport Header (`pc_id: u16`, `seq_id: u16`)
//! - Bytes `8..12` : O-RAN FH App Header (`dataDir|payloadVer|filterIdx`, `frameId`, `subframeId|slotId_hi`, `slotId_lo|symbolId`)
//! - Bytes `12..16`: O-RAN Section Header (`sectionId:12 | rb:1 | symInc:1 | startPrbu:10 | numPrbu:8`)
//! - Bytes `16..`  : `numPrbu` compressed PRBs, each **28 bytes** under BFP9:
//!   - 1 byte `udCompParam` (low 4 bits = unsigned exponent `exp` in `0..=15`)
//!   - 27 bytes = 12 complex REs × 2 (I, Q) × 9-bit signed two's-complement mantissas (`216 bits`).

use core::fmt;
use zeph_iq::{OfdmGridShape, F16};

/// eCPRI message type for User-Plane IQ Data (eCPRI Spec v2.0 Table 2).
pub const ECPRI_MSG_TYPE_IQ_DATA: u8 = 0x00;

/// Fixed byte length of eCPRI + O-RAN FH Application + Single Section header.
pub const ORAN_UPLANE_HEADER_BYTES: usize = 16;

/// Encoded byte length of one 12-subcarrier PRB under O-RAN BFP9 compression:
/// 1 byte `udCompParam` + 27 bytes (`12 * 2 * 9 = 216` bits).
pub const BFP9_BYTES_PER_PRB: usize = 28;

/// Subcarriers per 5G NR Physical Resource Block (PRB).
pub const SUBCARRIERS_PER_PRB: usize = 12;

/// Parsed O-RAN Split 7.2x eCPRI U-Plane packet header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OranUplaneHeader {
    /// eCPRI protocol revision (upper 4 bits of byte 0; expected `1`).
    pub ecpri_rev: u8,
    /// eCPRI message type (`0x00` for IQ Data).
    pub msg_type: u8,
    /// eCPRI payload length declared in header (bytes following byte 4).
    pub payload_size: u16,
    /// Real-time control/antenna port identifier (`eAxC` / `pc_id`).
    pub pc_id: u16,
    /// Packet sequence identifier.
    pub seq_id: u16,
    /// 5G NR radio frame index (`0..=255`).
    pub frame_id: u8,
    /// Subframe index (`0..=9`).
    pub subframe_id: u8,
    /// Slot index within subframe (`0..=63`).
    pub slot_id: u8,
    /// OFDM symbol index within slot (`0..=13`).
    pub symbol_id: u8,
    /// Starting PRB index (`0..=1023`).
    pub start_prbu: u16,
    /// Number of PRBs carried in this section (`1..=255`; `0` encodes 256 per O-RAN WG4).
    pub num_prbu: u16,
}

/// Errors returned while validating or decompressing an O-RAN Split 7.2x eCPRI packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FronthaulError {
    /// Packet shorter than the 16-byte eCPRI + O-RAN header.
    PacketTooShort {
        /// Actual byte length received.
        actual: usize,
        /// Minimum required byte length.
        required: usize,
    },
    /// Unsupported eCPRI message type (expected `0x00` IQ Data).
    UnsupportedMsgType(u8),
    /// Declared payload or PRB section exceeds received packet buffer.
    TruncatedPrbPayload {
        /// Expected byte count.
        expected: usize,
        /// Actual byte count.
        actual: usize,
    },
    /// Antenna index, OFDM symbol index, or PRB range exceeds target `OfdmGridShape`.
    GridOutOfBounds,
}

impl fmt::Display for FronthaulError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PacketTooShort { actual, required } => {
                write!(f, "eCPRI packet too short: {actual}B < {required}B")
            }
            Self::UnsupportedMsgType(t) => write!(f, "unsupported eCPRI msg_type 0x{t:02x}"),
            Self::TruncatedPrbPayload { expected, actual } => {
                write!(f, "truncated BFP9 PRB payload: need {expected}B, got {actual}B")
            }
            Self::GridOutOfBounds => write!(f, "O-RAN eCPRI symbol/PRB/antenna exceeds OFDM grid"),
        }
    }
}

impl std::error::Error for FronthaulError {}

/// Parse an O-RAN Split 7.2x eCPRI U-Plane header without allocating or panicking.
pub fn parse_oran_uplane_header(packet: &[u8]) -> Result<OranUplaneHeader, FronthaulError> {
    if packet.len() < ORAN_UPLANE_HEADER_BYTES {
        return Err(FronthaulError::PacketTooShort {
            actual: packet.len(),
            required: ORAN_UPLANE_HEADER_BYTES,
        });
    }
    let ecpri_rev = packet[0] >> 4;
    let msg_type = packet[1];
    if msg_type != ECPRI_MSG_TYPE_IQ_DATA {
        return Err(FronthaulError::UnsupportedMsgType(msg_type));
    }
    let payload_size = u16::from_be_bytes([packet[2], packet[3]]);
    let pc_id = u16::from_be_bytes([packet[4], packet[5]]);
    let seq_id = u16::from_be_bytes([packet[6], packet[7]]);

    let frame_id = packet[9];
    let subframe_id = packet[10] >> 4;
    let slot_id = ((packet[10] & 0x0F) << 2) | (packet[11] >> 6);
    let symbol_id = packet[11] & 0x3F;

    // Bytes 12..16: sectionId(12) | rb(1) | symInc(1) | startPrbu(10) | numPrbu(8)
    let sec_word = u32::from_be_bytes([packet[12], packet[13], packet[14], packet[15]]);
    let start_prbu = ((sec_word >> 8) & 0x03FF) as u16;
    let raw_num_prbu = (sec_word & 0xFF) as u16;
    let num_prbu = if raw_num_prbu == 0 { 256 } else { raw_num_prbu };

    let required_bytes = ORAN_UPLANE_HEADER_BYTES
        .checked_add(usize::from(num_prbu) * BFP9_BYTES_PER_PRB)
        .ok_or(FronthaulError::GridOutOfBounds)?;
    if packet.len() < required_bytes {
        return Err(FronthaulError::TruncatedPrbPayload {
            expected: required_bytes,
            actual: packet.len(),
        });
    }

    Ok(OranUplaneHeader {
        ecpri_rev,
        msg_type,
        payload_size,
        pc_id,
        seq_id,
        frame_id,
        subframe_id,
        slot_id,
        symbol_id,
        start_prbu,
        num_prbu,
    })
}

#[inline]
fn extract_signed_9bit(data: &[u8], bit_offset: usize) -> i16 {
    let byte_idx = bit_offset >> 3;
    let bit_in_byte = bit_offset & 7;
    let hi = u16::from(data[byte_idx]);
    let lo = u16::from(data[byte_idx + 1]);
    let word = (hi << 8) | lo;
    let raw9 = (word >> (16 - 9 - bit_in_byte)) & 0x01FF;
    // Sign-extend 9-bit two's complement to i16.
    if (raw9 & 0x0100) != 0 {
        (raw9 | 0xFE00) as i16
    } else {
        raw9 as i16
    }
}

#[inline]
fn write_signed_9bit(data: &mut [u8], bit_offset: usize, val: i16) {
    let raw9 = (val as u16) & 0x01FF;
    let byte_idx = bit_offset >> 3;
    let bit_in_byte = bit_offset & 7;
    let shift = 16 - 9 - bit_in_byte;
    let mask = 0x01FF_u16 << shift;
    let existing = u16::from_be_bytes([data[byte_idx], data[byte_idx + 1]]);
    let merged = (existing & !mask) | (raw9 << shift);
    let out = merged.to_be_bytes();
    data[byte_idx] = out[0];
    data[byte_idx + 1] = out[1];
}

/// Decompress one O-RAN Split 7.2x BFP9 eCPRI U-Plane packet directly into a page-locked
/// FP32 OFDM I/Q tensor slice (`[1, 2*N_rx, N_sym, N_sc]`) with zero heap allocations.
pub fn decompress_ecpri_bfp9_into_f32(
    packet: &[u8],
    shape: OfdmGridShape,
    rx_ant_idx: usize,
    dst_iq: &mut [f32],
) -> Result<OranUplaneHeader, FronthaulError> {
    let hdr = parse_oran_uplane_header(packet)?;
    let sym = usize::from(hdr.symbol_id);
    let start_sc = usize::from(hdr.start_prbu) * SUBCARRIERS_PER_PRB;
    let num_prb = usize::from(hdr.num_prbu);
    let end_sc = start_sc + num_prb * SUBCARRIERS_PER_PRB;

    if rx_ant_idx >= shape.num_rx_ant
        || sym >= shape.num_ofdm_symbols
        || end_sc > shape.num_subcarriers
        || dst_iq.len() < shape.iq_len()
    {
        return Err(FronthaulError::GridOutOfBounds);
    }

    let plane = shape.num_ofdm_symbols * shape.num_subcarriers;
    let re_base = rx_ant_idx * plane + sym * shape.num_subcarriers + start_sc;
    let im_base = (shape.num_rx_ant + rx_ant_idx) * plane + sym * shape.num_subcarriers + start_sc;

    let prb_bytes = &packet[ORAN_UPLANE_HEADER_BYTES..];
    for prb in 0..num_prb {
        let blk = &prb_bytes[prb * BFP9_BYTES_PER_PRB..(prb + 1) * BFP9_BYTES_PER_PRB];
        let exp = blk[0] & 0x0F;
        // Scale factor maps 9-bit signed mantissa [-256, 255] with BFP exponent back to unit IQ scale.
        let scale = f32::from_bits(((127_u32 + u32::from(exp)) - 8) << 23) * (1.0 / 256.0);
        let mantissa_bytes = &blk[1..28];
        for re_idx in 0..SUBCARRIERS_PER_PRB {
            let bit_off = re_idx * 18;
            let i_q = extract_signed_9bit(mantissa_bytes, bit_off);
            let q_q = extract_signed_9bit(mantissa_bytes, bit_off + 9);
            let dst_off = prb * SUBCARRIERS_PER_PRB + re_idx;
            dst_iq[re_base + dst_off] = f32::from(i_q) * scale;
            dst_iq[im_base + dst_off] = f32::from(q_q) * scale;
        }
    }
    Ok(hdr)
}

/// Decompress one O-RAN Split 7.2x BFP9 eCPRI U-Plane packet directly into a half-bandwidth
/// page-locked FP16 OFDM I/Q tensor slice (`[1, 2*N_rx, N_sym, N_sc]`) with zero heap allocations.
pub fn decompress_ecpri_bfp9_into_f16(
    packet: &[u8],
    shape: OfdmGridShape,
    rx_ant_idx: usize,
    dst_iq: &mut [F16],
) -> Result<OranUplaneHeader, FronthaulError> {
    let hdr = parse_oran_uplane_header(packet)?;
    let sym = usize::from(hdr.symbol_id);
    let start_sc = usize::from(hdr.start_prbu) * SUBCARRIERS_PER_PRB;
    let num_prb = usize::from(hdr.num_prbu);
    let end_sc = start_sc + num_prb * SUBCARRIERS_PER_PRB;

    if rx_ant_idx >= shape.num_rx_ant
        || sym >= shape.num_ofdm_symbols
        || end_sc > shape.num_subcarriers
        || dst_iq.len() < shape.iq_len()
    {
        return Err(FronthaulError::GridOutOfBounds);
    }

    let plane = shape.num_ofdm_symbols * shape.num_subcarriers;
    let re_base = rx_ant_idx * plane + sym * shape.num_subcarriers + start_sc;
    let im_base = (shape.num_rx_ant + rx_ant_idx) * plane + sym * shape.num_subcarriers + start_sc;

    let prb_bytes = &packet[ORAN_UPLANE_HEADER_BYTES..];
    for prb in 0..num_prb {
        let blk = &prb_bytes[prb * BFP9_BYTES_PER_PRB..(prb + 1) * BFP9_BYTES_PER_PRB];
        let exp = blk[0] & 0x0F;
        let scale = f32::from_bits(((127_u32 + u32::from(exp)) - 8) << 23) * (1.0 / 256.0);
        let mantissa_bytes = &blk[1..28];
        for re_idx in 0..SUBCARRIERS_PER_PRB {
            let bit_off = re_idx * 18;
            let i_q = extract_signed_9bit(mantissa_bytes, bit_off);
            let q_q = extract_signed_9bit(mantissa_bytes, bit_off + 9);
            let dst_off = prb * SUBCARRIERS_PER_PRB + re_idx;
            dst_iq[re_base + dst_off] = F16::from_f32(f32::from(i_q) * scale);
            dst_iq[im_base + dst_off] = F16::from_f32(f32::from(q_q) * scale);
        }
    }
    Ok(hdr)
}

/// Encode one OFDM symbol's PRBs from an FP32 I/Q grid into a valid O-RAN Split 7.2x BFP9
/// eCPRI U-Plane packet inside `out_buf` (zero heap allocations). Returns written byte count.
#[allow(clippy::too_many_arguments)]
pub fn encode_ecpri_bfp9_symbol(
    shape: OfdmGridShape,
    src_iq: &[f32],
    rx_ant_idx: usize,
    symbol_id: u8,
    start_prbu: u16,
    num_prbu: u16,
    frame_id: u8,
    slot_id: u8,
    seq_id: u16,
    out_buf: &mut [u8],
) -> Result<usize, FronthaulError> {
    let sym = usize::from(symbol_id);
    let num_prb = usize::from(num_prbu);
    let start_sc = usize::from(start_prbu) * SUBCARRIERS_PER_PRB;
    let end_sc = start_sc + num_prb * SUBCARRIERS_PER_PRB;
    let total_bytes = ORAN_UPLANE_HEADER_BYTES + num_prb * BFP9_BYTES_PER_PRB;

    if rx_ant_idx >= shape.num_rx_ant
        || sym >= shape.num_ofdm_symbols
        || num_prb == 0
        || num_prb > 256
        || end_sc > shape.num_subcarriers
        || src_iq.len() < shape.iq_len()
    {
        return Err(FronthaulError::GridOutOfBounds);
    }
    if out_buf.len() < total_bytes {
        return Err(FronthaulError::PacketTooShort {
            actual: out_buf.len(),
            required: total_bytes,
        });
    }

    out_buf[..total_bytes].fill(0);
    let payload_size = (total_bytes - 4) as u16;
    out_buf[0] = 0x10; // eCPRI Rev 1
    out_buf[1] = ECPRI_MSG_TYPE_IQ_DATA;
    out_buf[2..4].copy_from_slice(&payload_size.to_be_bytes());
    out_buf[4..6].copy_from_slice(&(rx_ant_idx as u16).to_be_bytes());
    out_buf[6..8].copy_from_slice(&seq_id.to_be_bytes());
    out_buf[8] = 0x00; // UL, payloadVer=0, filterIdx=0
    out_buf[9] = frame_id;
    out_buf[10] = (slot_id >> 2) & 0x0F;
    out_buf[11] = ((slot_id & 0x03) << 6) | (symbol_id & 0x3F);

    let encoded_num_prbu = if num_prbu == 256 { 0_u32 } else { u32::from(num_prbu) };
    let sec_word = (u32::from(start_prbu & 0x03FF) << 8) | encoded_num_prbu;
    out_buf[12..16].copy_from_slice(&sec_word.to_be_bytes());

    let plane = shape.num_ofdm_symbols * shape.num_subcarriers;
    let re_base = rx_ant_idx * plane + sym * shape.num_subcarriers + start_sc;
    let im_base = (shape.num_rx_ant + rx_ant_idx) * plane + sym * shape.num_subcarriers + start_sc;

    for prb in 0..num_prb {
        let mut max_abs = 0.0_f32;
        for re_idx in 0..SUBCARRIERS_PER_PRB {
            let off = prb * SUBCARRIERS_PER_PRB + re_idx;
            max_abs = max_abs
                .max(src_iq[re_base + off].abs())
                .max(src_iq[im_base + off].abs());
        }
        // Choose smallest BFP exponent in 0..=15 so max_abs fits within [-255, 255] * scale.
        let mut exp: u8 = 0;
        while exp < 15 {
            let scale = f32::from_bits(((127_u32 + u32::from(exp)) - 8) << 23) * (1.0 / 256.0);
            if max_abs <= 254.0 * scale {
                break;
            }
            exp += 1;
        }
        let inv_scale =
            1.0 / (f32::from_bits(((127_u32 + u32::from(exp)) - 8) << 23) * (1.0 / 256.0));

        let blk = &mut out_buf[ORAN_UPLANE_HEADER_BYTES + prb * BFP9_BYTES_PER_PRB
            ..ORAN_UPLANE_HEADER_BYTES + (prb + 1) * BFP9_BYTES_PER_PRB];
        blk[0] = exp & 0x0F;
        let mantissa_bytes = &mut blk[1..28];
        for re_idx in 0..SUBCARRIERS_PER_PRB {
            let off = prb * SUBCARRIERS_PER_PRB + re_idx;
            let i_q = (src_iq[re_base + off] * inv_scale)
                .round()
                .clamp(-256.0, 255.0) as i16;
            let q_q = (src_iq[im_base + off] * inv_scale)
                .round()
                .clamp(-256.0, 255.0) as i16;
            let bit_off = re_idx * 18;
            write_signed_9bit(mantissa_bytes, bit_off, i_q);
            write_signed_9bit(mantissa_bytes, bit_off + 9, q_q);
        }
    }

    Ok(total_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bfp9_ecpri_roundtrip_f32_and_f16() {
        let shape = OfdmGridShape::nr_pusch_compact(); // 6 RB = 72 SC
        let mut src = vec![0.0_f32; shape.iq_len()];
        for (i, v) in src.iter_mut().enumerate() {
            *v = ((i as f32) * 0.13).sin() * 0.85;
        }

        let mut pkt = [0_u8; ORAN_UPLANE_HEADER_BYTES + 6 * BFP9_BYTES_PER_PRB];
        let written = encode_ecpri_bfp9_symbol(shape, &src, 1, 5, 0, 6, 42, 3, 7, &mut pkt)
            .expect("encode BFP9");
        assert_eq!(written, pkt.len());

        let mut dst_f32 = vec![0.0_f32; shape.iq_len()];
        let hdr = decompress_ecpri_bfp9_into_f32(&pkt, shape, 1, &mut dst_f32).expect("decode f32");
        assert_eq!(hdr.frame_id, 42);
        assert_eq!(hdr.slot_id, 3);
        assert_eq!(hdr.symbol_id, 5);
        assert_eq!(hdr.num_prbu, 6);

        let plane = shape.num_ofdm_symbols * shape.num_subcarriers;
        for sc in 0..72 {
            let re_idx = plane + 5 * 72 + sc;
            let im_idx = 3 * plane + 5 * 72 + sc;
            assert!((dst_f32[re_idx] - src[re_idx]).abs() < 1.5e-2);
            assert!((dst_f32[im_idx] - src[im_idx]).abs() < 1.5e-2);
        }

        let mut dst_f16 = vec![F16::default(); shape.iq_len()];
        decompress_ecpri_bfp9_into_f16(&pkt, shape, 1, &mut dst_f16).expect("decode f16");
        for sc in 0..72 {
            let re_idx = plane + 5 * 72 + sc;
            assert!((dst_f16[re_idx].to_f32() - src[re_idx]).abs() < 2.0e-2);
        }
    }

    #[test]
    fn malformed_ecpri_packets_never_panic() {
        let shape = OfdmGridShape::nr_pusch_compact();
        let mut dst = vec![0.0_f32; shape.iq_len()];

        // Empty and truncated headers
        for len in 0..ORAN_UPLANE_HEADER_BYTES {
            let buf = vec![0_u8; len];
            assert!(matches!(
                decompress_ecpri_bfp9_into_f32(&buf, shape, 0, &mut dst),
                Err(FronthaulError::PacketTooShort { .. })
            ));
        }

        // Unsupported eCPRI message type
        let mut bad_type = [0_u8; 64];
        bad_type[1] = 0x05;
        assert_eq!(
            parse_oran_uplane_header(&bad_type),
            Err(FronthaulError::UnsupportedMsgType(0x05))
        );

        // Truncated PRB payload (claims 6 PRBs = 168B payload, only 20B supplied)
        let mut trunc = [0_u8; 20];
        trunc[0] = 0x10;
        trunc[15] = 6;
        assert!(matches!(
            decompress_ecpri_bfp9_into_f32(&trunc, shape, 0, &mut dst),
            Err(FronthaulError::TruncatedPrbPayload { .. })
        ));
    }
}
