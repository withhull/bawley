//! Tensor element formats: decoding for the type set BawleyCore executes.
//!
//! Supported in Stage 0: F32, F16, BF16, Q8_0, Q4_0, Q4_1. Everything else
//! is refused with `UNSUPPORTED_QUANTIZATION` listing what is supported —
//! never substituted. Block sizes come from the pinned GGML table in
//! `bawley-manifest`.

use bawley_manifest::error::{BawleyError, ErrorCode, Result};
use bawley_manifest::ggml;

/// Conversion from IEEE 754 binary16 bits.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = (bits >> 15) & 1;
    let exp = (bits >> 10) & 0x1f;
    let mant = bits & 0x3ff;
    let value = match (exp, mant) {
        (0, 0) => 0.0,
        (0, m) => (m as f32) * 2.0f32.powi(-24),
        (31, 0) => f32::INFINITY,
        (31, _) => f32::NAN,
        (e, m) => (1.0 + m as f32 / 1024.0) * 2.0f32.powi(e as i32 - 15),
    };
    if sign == 1 {
        -value
    } else {
        value
    }
}

/// Conversion from bfloat16 bits (low 16 bits of the f32 pattern).
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Conversion from OCP FP8 E4M3FN (`GGML_TYPE_F8_E4M3`, type_id 43):
/// 1 sign bit, 4 exponent bits (bias 7), 3 mantissa bits; `0x7F`/`0xFF` = NaN.
pub fn fp8_e4m3_to_f32(byte: u8) -> f32 {
    let sign = (byte >> 7) & 1;
    let exp = (byte >> 3) & 0x0f;
    let mant = byte & 0x07;
    let value = if exp == 0x0f && mant == 0x07 {
        f32::NAN
    } else if exp == 0 {
        (mant as f32) * 2.0f32.powi(-9)
    } else {
        (1.0 + (mant as f32) / 8.0) * 2.0f32.powi(exp as i32 - 7)
    };
    if sign == 1 {
        -value
    } else {
        value
    }
}

fn read_u16(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

/// Convert OCP MXFP4 E8M0 exponent byte to `0.5 * 2^(x - 127)` (`GGML_E8M0_TO_FP32_HALF`).
pub fn e8m0_to_fp32_half(x: u8) -> f32 {
    let bits: u32 = if x < 2 {
        0x0020_0000u32 << x
    } else {
        ((x - 1) as u32) << 23
    };
    f32::from_bits(bits)
}

const KVALUES_MXFP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Non-linear 4-bit quantization table shared by `IQ4_NL` (type 20) and `IQ4_XS` (type 23).
const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Unpack one 6-bit unsigned scale (`0..63`) from a 12-byte `Q3_K` scales array.
#[inline]
fn q3k_scale_raw(scales: &[u8], is: usize) -> u32 {
    if is < 4 {
        (scales[is] & 0x0f) as u32 | (((scales[8 + is] & 0x03) as u32) << 4)
    } else if is < 8 {
        (scales[is] & 0x0f) as u32 | ((((scales[4 + is] >> 2) & 0x03) as u32) << 4)
    } else if is < 12 {
        (scales[is - 8] >> 4) as u32 | ((((scales[is] >> 4) & 0x03) as u32) << 4)
    } else {
        (scales[is - 8] >> 4) as u32 | ((((scales[is - 4] >> 6) & 0x03) as u32) << 4)
    }
}

/// Types Bawley executes (plus F8_E4M3 for host-streamed lookup tables).
pub fn is_supported(type_id: u32) -> bool {
    matches!(
        type_id,
        0 | 1 | 2 | 3 | 6 | 7 | 8 | 10 | 11 | 12 | 13 | 14 | 15 | 20 | 23 | 30 | 39 | 43
    )
}

pub fn supported_type_names() -> &'static str {
    "F32, F16, BF16, F8_E4M3, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ4_NL, IQ4_XS, MXFP4"
}

/// Decode one 6-bit (scale, min) pair from a Q4_K/Q5_K scale block
/// exactly as llama.cpp b11695's `get_scale_min_k4` does (the same
/// packing backs both formats).
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u32, u32) {
    if j < 4 {
        ((q[j] & 63) as u32, (q[j + 4] & 63) as u32)
    } else {
        (
            ((q[j + 4] & 0xF) as u32) | (((q[j - 4] >> 6) as u32) << 4),
            ((q[j + 4] >> 4) as u32) | (((q[j] >> 6) as u32) << 4),
        )
    }
}

/// Decode `bytes` (a whole number of blocks) of `type_id` into `out`
/// (extended, not cleared). Returns the element count written. Malformed
/// (not block-aligned) byte slices are rejected with a typed error — a
/// trailing partial block is never silently dropped.
pub fn dequant_into(type_id: u32, bytes: &[u8], out: &mut Vec<f32>) -> Result<usize> {
    let info = ggml::lookup(type_id).ok_or_else(|| unsupported(type_id))?;
    if !is_supported(type_id) {
        return Err(unsupported(type_id));
    }
    if !(bytes.len() as u64).is_multiple_of(info.block_bytes) {
        return Err(BawleyError::new(
            ErrorCode::InvalidArtifact,
            format!(
                "packed {} data is {} bytes, not a multiple of the {}-byte block size",
                ggml::type_name(type_id),
                bytes.len(),
                info.block_bytes
            ),
        )
        .with_action("Re-import the artifact; block geometry is validated at inspection."));
    }
    let blocks = bytes.len() as u64 / info.block_bytes;
    let elems = (blocks * info.block_elems) as usize;
    out.reserve(elems);
    match type_id {
        0 => {
            let (chunks, rest) = bytes.as_chunks::<4>();
            debug_assert!(rest.is_empty(), "block-aligned above");
            for [b0, b1, b2, b3] in chunks {
                out.push(f32::from_le_bytes([*b0, *b1, *b2, *b3]));
            }
        }
        1 => {
            let (chunks, rest) = bytes.as_chunks::<2>();
            debug_assert!(rest.is_empty(), "block-aligned above");
            for [b0, b1] in chunks {
                out.push(f16_to_f32(u16::from_le_bytes([*b0, *b1])));
            }
        }
        30 => {
            let (chunks, rest) = bytes.as_chunks::<2>();
            debug_assert!(rest.is_empty(), "block-aligned above");
            for [b0, b1] in chunks {
                out.push(bf16_to_f32(u16::from_le_bytes([*b0, *b1])));
            }
        }
        43 => {
            for &b in bytes {
                out.push(fp8_e4m3_to_f32(b));
            }
        }
        8 => {
            // Q8_0: [f16 d][i8 qs; 32]
            let (chunks, rest) = bytes.as_chunks::<34>();
            debug_assert!(rest.is_empty(), "block-aligned above");
            for block in chunks {
                let d = f16_to_f32(read_u16(block, 0));
                for q in &block[2..34] {
                    out.push(d * (*q as i8) as f32);
                }
            }
        }
        2 => {
            // Q4_0: [f16 d][u8 qs; 16]; low nibble = element j,
            // high nibble = element j+16 (llama.cpp layout).
            let (chunks, rest) = bytes.as_chunks::<18>();
            debug_assert!(rest.is_empty(), "block-aligned above");
            for block in chunks {
                let d = f16_to_f32(read_u16(block, 0));
                let qs = &block[2..18];
                for &b in qs {
                    out.push(d * ((b & 0x0f) as i32 - 8) as f32);
                }
                for &b in qs {
                    out.push(d * ((b >> 4) as i32 - 8) as f32);
                }
            }
        }
        6 => {
            // Q5_0: [f16 d][u8 qh; 4][u8 qs; 16] (22 bytes per 32 elements).
            let (chunks, rest) = bytes.as_chunks::<22>();
            debug_assert!(rest.is_empty(), "block-aligned above");
            for block in chunks {
                let d = f16_to_f32(read_u16(block, 0));
                let qh = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
                let qs = &block[6..22];
                for (j, &b) in qs.iter().enumerate() {
                    let xh = ((qh >> j) << 4) & 0x10;
                    let x0 = (((b & 0x0f) as u32 | xh) as i32) - 16;
                    out.push(d * x0 as f32);
                }
                for (j, &b) in qs.iter().enumerate() {
                    let xh = (qh >> (j + 12)) & 0x10;
                    let x1 = (((b >> 4) as u32 | xh) as i32) - 16;
                    out.push(d * x1 as f32);
                }
            }
        }
        7 => {
            // Q5_1: [f16 d][f16 m][u8 qh; 4][u8 qs; 16] (24 bytes per 32 elements).
            let (chunks, rest) = bytes.as_chunks::<24>();
            debug_assert!(rest.is_empty(), "block-aligned above");
            for block in chunks {
                let d = f16_to_f32(read_u16(block, 0));
                let m = f16_to_f32(read_u16(block, 2));
                let qh = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
                let qs = &block[8..24];
                for (j, &b) in qs.iter().enumerate() {
                    let xh = ((qh >> j) << 4) & 0x10;
                    let x0 = (b & 0x0f) as u32 | xh;
                    out.push(d * x0 as f32 + m);
                }
                for (j, &b) in qs.iter().enumerate() {
                    let xh = (qh >> (j + 12)) & 0x10;
                    let x1 = (b >> 4) as u32 | xh;
                    out.push(d * x1 as f32 + m);
                }
            }
        }
        39 => {
            // MXFP4: [u8 e][u8 qs; 16] (17 bytes per 32 elements).
            let (chunks, rest) = bytes.as_chunks::<17>();
            debug_assert!(rest.is_empty(), "block-aligned above");
            for block in chunks {
                let d = e8m0_to_fp32_half(block[0]);
                let qs = &block[1..17];
                for &b in qs {
                    out.push(d * (KVALUES_MXFP4[(b & 0x0f) as usize] as f32));
                }
                for &b in qs {
                    out.push(d * (KVALUES_MXFP4[(b >> 4) as usize] as f32));
                }
            }
        }
        12 => {
            // Q4_K: [f16 d][f16 dmin][u8 scales; 12][u8 qs; 128]; 256
            // values per super-block, eight 32-value slices; slice k
            // reads bytes [32*(k/2), +32) low (even k) or high (odd k)
            // nibbles with its own (scale, min) pair from the packed
            // 6-bit form (llama.cpp b11695 dequantize_row_q4_K).
            let (chunks, rest) = bytes.as_chunks::<144>();
            debug_assert!(rest.is_empty(), "block-aligned above");
            for block in chunks {
                let d = f16_to_f32(read_u16(block, 0));
                let dmin = f16_to_f32(read_u16(block, 2));
                let scales = &block[4..16];
                let qs = &block[16..144];
                for k in 0..8usize {
                    let (a, mn) = get_scale_min_k4(k, scales);
                    let base = 32 * (k / 2);
                    let (lo, m) = (d * a as f32, dmin * mn as f32);
                    if k % 2 == 0 {
                        for i in 0..32 {
                            out.push(lo * (qs[base + i] & 0x0f) as f32 - m);
                        }
                    } else {
                        for i in 0..32 {
                            out.push(lo * (qs[base + i] >> 4) as f32 - m);
                        }
                    }
                }
            }
        }
        13 => {
            // Q5_K: [f16 d][f16 dmin][u8 scales; 12][u8 qh; 32][u8 qs;
            // 128]; 256 values per super-block. Same slice/scale layout
            // as Q4_K; slice k's high bit sits in qh[k%32] at shift
            // 2*(k/2) + (k%2) (llama.cpp b11695 dequantize_row_q5_K).
            let (chunks, rest) = bytes.as_chunks::<176>();
            debug_assert!(rest.is_empty(), "block-aligned above");
            for block in chunks {
                let d = f16_to_f32(read_u16(block, 0));
                let dmin = f16_to_f32(read_u16(block, 2));
                let scales = &block[4..16];
                let qh = &block[16..48];
                let qs = &block[48..176];
                for k in 0..8usize {
                    let (a, mn) = get_scale_min_k4(k, scales);
                    let (lo, m) = (d * a as f32, dmin * mn as f32);
                    let base = 32 * (k / 2);
                    let shift = 2 * (k / 2) + (k % 2);
                    if k % 2 == 0 {
                        for i in 0..32 {
                            let nib = (qs[base + i] & 0x0f) as u32;
                            let hb = ((qh[i] >> shift) & 1) as u32;
                            out.push(lo * (nib | (hb << 4)) as f32 - m);
                        }
                    } else {
                        for i in 0..32 {
                            let nib = (qs[base + i] >> 4) as u32;
                            let hb = ((qh[i] >> shift) & 1) as u32;
                            out.push(lo * (nib | (hb << 4)) as f32 - m);
                        }
                    }
                }
            }
        }
        14 => {
            // Q6_K: [u8 ql; 128][u8 qh; 64][i8 scales; 16][f16 d]; 256
            // values per super-block. Value v: c = (v%256)/128,
            // jj = (v%128)/32, l = v%32; ql byte 64c + 32*(jj%2) + l
            // (low nibble for jj < 2, high otherwise), qh byte 32c + l
            // at bit shift 2jj; x = d * scales[v%256/16] * (q - 32)
            // (llama.cpp b11695 dequantize_row_q6_K).
            let (chunks, rest) = bytes.as_chunks::<210>();
            debug_assert!(rest.is_empty(), "block-aligned above");
            for block in chunks {
                let ql = &block[0..128];
                let qh = &block[128..192];
                let scales = &block[192..208];
                let d = f16_to_f32(read_u16(block, 208));
                for v in 0..256usize {
                    let c = v / 128;
                    let jj = (v % 128) / 32;
                    let l = v % 32;
                    let nib = if jj < 2 {
                        (ql[64 * c + 32 * (jj % 2) + l] & 0x0f) as u32
                    } else {
                        (ql[64 * c + 32 * (jj % 2) + l] >> 4) as u32
                    };
                    let h = ((qh[32 * c + l] >> (2 * jj)) & 3) as u32;
                    let s = scales[v / 16] as i8;
                    out.push(d * s as f32 * ((nib | (h << 4)) as f32 - 32.0));
                }
            }
        }
        10 => {
            // Q2_K: [u8 scales; 16][u8 qs; 64][f16 d][f16 dmin] = 84 bytes per 256 elements.
            let (chunks, rest) = bytes.as_chunks::<84>();
            debug_assert!(rest.is_empty(), "block-aligned above");
            for block in chunks {
                let scales = &block[0..16];
                let qs = &block[16..80];
                let d = f16_to_f32(read_u16(block, 80));
                let dmin = f16_to_f32(read_u16(block, 82));
                for v in 0..256usize {
                    let half = v / 128;
                    let sub32 = (v % 128) / 32;
                    let in32 = v % 32;
                    let sc = (scales[v / 16] & 0x0f) as f32;
                    let mn = (scales[v / 16] >> 4) as f32;
                    let q2 = ((qs[32 * half + in32] >> (2 * sub32)) & 0x03) as f32;
                    out.push(d * sc * q2 - dmin * mn);
                }
            }
        }
        11 => {
            // Q3_K: [u8 hmask; 32][u8 qs; 64][u8 scales; 12][f16 d] = 110 bytes per 256 elements.
            let (chunks, rest) = bytes.as_chunks::<110>();
            debug_assert!(rest.is_empty(), "block-aligned above");
            for block in chunks {
                let hmask = &block[0..32];
                let qs = &block[32..96];
                let scales = &block[96..108];
                let d = f16_to_f32(read_u16(block, 108));
                for v in 0..256usize {
                    let half = v / 128;
                    let sub32 = (v % 128) / 32;
                    let in32 = v % 32;
                    let hbit = (hmask[in32] >> (v / 32)) & 1;
                    let q_low = ((qs[32 * half + in32] >> (2 * sub32)) & 0x03) as i32;
                    let q3 = q_low - if hbit != 0 { 0 } else { 4 };
                    let sc = q3k_scale_raw(scales, v / 16) as i32 - 32;
                    out.push(d * (sc as f32) * (q3 as f32));
                }
            }
        }
        15 => {
            // Q8_K: [f32 d][i8 qs; 256][i16 bsums; 16] = 292 bytes per 256 elements.
            let (chunks, rest) = bytes.as_chunks::<292>();
            debug_assert!(rest.is_empty(), "block-aligned above");
            for block in chunks {
                let d = f32::from_le_bytes([block[0], block[1], block[2], block[3]]);
                for &q in &block[4..260] {
                    out.push(d * (q as i8 as f32));
                }
            }
        }
        20 => {
            // IQ4_NL: [f16 d][u8 qs; 16] = 18 bytes per 32 elements.
            let (chunks, rest) = bytes.as_chunks::<18>();
            debug_assert!(rest.is_empty(), "block-aligned above");
            for block in chunks {
                let d = f16_to_f32(read_u16(block, 0));
                let qs = &block[2..18];
                for &b in qs {
                    out.push(d * (KVALUES_IQ4NL[(b & 0x0f) as usize] as f32));
                }
                for &b in qs {
                    out.push(d * (KVALUES_IQ4NL[(b >> 4) as usize] as f32));
                }
            }
        }
        23 => {
            // IQ4_XS: [f16 d][u16 scales_h][u8 scales_l; 4][u8 qs; 128] = 136 bytes per 256 elements.
            let (chunks, rest) = bytes.as_chunks::<136>();
            debug_assert!(rest.is_empty(), "block-aligned above");
            for block in chunks {
                let d = f16_to_f32(read_u16(block, 0));
                let scales_h = read_u16(block, 2);
                let scales_l = &block[4..8];
                let qs = &block[8..136];
                for ib in 0..8usize {
                    let ls_lo = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f) as u32;
                    let ls_hi = (((scales_h >> (2 * ib)) & 0x03) as u32) << 4;
                    let dl = d * ((ls_lo | ls_hi) as i32 - 32) as f32;
                    let q = &qs[16 * ib..16 * (ib + 1)];
                    for &b in q {
                        out.push(dl * (KVALUES_IQ4NL[(b & 0x0f) as usize] as f32));
                    }
                    for &b in q {
                        out.push(dl * (KVALUES_IQ4NL[(b >> 4) as usize] as f32));
                    }
                }
            }
        }
        3 => {
            // Q4_1: [f16 d][f16 m][u8 qs; 16]; x = d*q + m.
            let (chunks, rest) = bytes.as_chunks::<20>();
            debug_assert!(rest.is_empty(), "block-aligned above");
            for block in chunks {
                let d = f16_to_f32(read_u16(block, 0));
                let m = f16_to_f32(read_u16(block, 2));
                let qs = &block[4..20];
                for &b in qs {
                    out.push(d * (b & 0x0f) as f32 + m);
                }
                for &b in qs {
                    out.push(d * (b >> 4) as f32 + m);
                }
            }
        }
        _ => unreachable!("guarded by is_supported"),
    }
    Ok(elems)
}

/// IEEE binary16 encoding with round-to-nearest-even (mirrors ggml's
/// `GGML_CPU_FP32_TO_FP16` conversion used for activation scales and the
/// llama.cpp-CPU numerical profile).
pub fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x7f_ffff;
    if exp >= 0x1f {
        // Overflow to inf (f16 range is exceeded): saturate like hardware.
        return sign | 0x7c00;
    }
    if exp <= 0 {
        if exp < -10 {
            return sign; // underflow to zero
        }
        let m = mant | 0x80_0000;
        let shift = (14 - exp) as u32;
        let half = (m >> shift) & 0x3ff;
        // Round-to-nearest-even on the dropped bits.
        let rem = m & ((1 << shift) - 1);
        let halfway = 1 << (shift - 1);
        let round_up = rem > halfway || (rem == halfway && (half & 1) == 1);
        let half = half + round_up as u32;
        return sign | half as u16;
    }
    // Normal range: round-to-nearest-even on the 13 dropped mantissa bits.
    let rounded = mant + 0x0fff + ((mant >> 13) & 1);
    if rounded & 0x80_0000 != 0 {
        let exp = exp + 1;
        if exp >= 0x1f {
            return sign | 0x7c00;
        }
        return sign | ((exp as u16) << 10);
    }
    sign | ((exp as u16) << 10) | ((rounded >> 13) as u16)
}

/// Quantize a row of activations to Q8_0 exactly as ggml's
/// `quantize_row_q8_0` does: per 32-element block, `d = amax/127`, the
/// stored scale is the f16 rounding of `d`, and values are
/// round-to-nearest-even of `x * (1/d)`.
pub fn quantize_row_q8_0(x: &[f32], blocks_qs: &mut Vec<[i8; 32]>, blocks_d: &mut Vec<f32>) {
    blocks_qs.clear();
    blocks_d.clear();
    for chunk in x.chunks(32) {
        let mut amax = 0.0f32;
        for v in chunk {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let d_f16 = f16_to_f32(f32_to_f16_bits(d));
        let mut qs = [0i8; 32];
        for (i, v) in chunk.iter().enumerate() {
            let q = (v * id).round_ties_even().clamp(-127.0, 127.0) as i8;
            qs[i] = q;
        }
        // Blocks shorter than 32 cannot occur for supported geometries (rows
        // are validated block-aligned); if they did, callers would see the
        // zero tail rather than corrupted data.
        blocks_qs.push(qs);
        blocks_d.push(d_f16);
    }
}

fn unsupported(type_id: u32) -> BawleyError {
    BawleyError::new(
        ErrorCode::UnsupportedQuantization,
        format!(
            "bawleycore does not execute tensor type {} in this build (supported: {})",
            ggml::type_name(type_id),
            supported_type_names()
        ),
    )
    .with_action(
        "Choose an artifact within the supported type set, or wait for its kernel work package (K01/K04).",
    )
}

/// Row geometry of a 2D weight: `dims[0]` elements per row, `dims[1]` rows
/// (GGUF stores `dims[0]` fastest). Quantized rows must be block aligned to
/// be splittable; otherwise the whole tensor is one block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowGeometry {
    pub elems_per_row: u64,
    pub bytes_per_row: u64,
    pub rows: u64,
    /// Rows per `block_bytes` chunk (>= 1).
    pub rows_per_chunk: u64,
}

pub fn row_geometry(type_id: u32, dims: &[u64], block_bytes: u64) -> Option<RowGeometry> {
    if dims.len() != 2 {
        return None;
    }
    let info = ggml::lookup(type_id)?;
    let (elems_per_row, rows) = (dims[0], dims[1]);
    if elems_per_row == 0 || elems_per_row % info.block_elems != 0 {
        return None;
    }
    let blocks_per_row = elems_per_row / info.block_elems;
    let bytes_per_row = blocks_per_row.checked_mul(info.block_bytes)?;
    let rows_per_chunk = (block_bytes / bytes_per_row.max(1)).max(1);
    Some(RowGeometry {
        elems_per_row,
        bytes_per_row,
        rows,
        rows_per_chunk,
    })
}

/// Row geometry for 1D tensors (norm weights): one row.
pub fn vector_geometry(type_id: u32, elems: u64, block_bytes: u64) -> Option<RowGeometry> {
    row_geometry(type_id, &[elems, 1], block_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_known_values() {
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!(f16_to_f32(0x7C00).is_infinite());
        assert!(f16_to_f32(0x7C01).is_nan());
        // Smallest positive subnormal: 2^-24.
        assert!((f16_to_f32(0x0001) - 2.0f32.powi(-24)).abs() < 1e-12);
    }

    #[test]
    fn bf16_known_values() {
        assert_eq!(bf16_to_f32(0x3F80), 1.0);
        assert_eq!(bf16_to_f32(0xC000), -2.0);
    }

    #[test]
    fn f32_and_f16_dequant() {
        let mut out = Vec::new();
        let bytes: Vec<u8> = [1.0f32, -0.5, 2.25]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let n = dequant_into(0, &bytes, &mut out).unwrap();
        assert_eq!(n, 3);
        assert_eq!(out, vec![1.0, -0.5, 2.25]);

        let mut out = Vec::new();
        let bytes: Vec<u8> = [0x3C00u16, 0xC000]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let n = dequant_into(1, &bytes, &mut out).unwrap();
        assert_eq!(n, 2);
        assert_eq!(out, vec![1.0, -2.0]);
    }

    #[test]
    fn q8_0_layout_and_scaling() {
        // d = 0.5 (f16 0x3800), qs = [-1, 2, 0, ...].
        let mut block = Vec::new();
        block.extend_from_slice(&0x3800u16.to_le_bytes());
        block.extend_from_slice(&[-1i8, 2].iter().map(|v| *v as u8).collect::<Vec<_>>());
        block.extend_from_slice(&[0u8; 30]);
        let mut out = Vec::new();
        let n = dequant_into(8, &block, &mut out).unwrap();
        assert_eq!(n, 32);
        assert_eq!(out[0], -0.5);
        assert_eq!(out[1], 1.0);
        assert_eq!(out[2], 0.0);
    }

    #[test]
    fn q4_0_nibble_order_matches_llama_cpp() {
        // d = 1.0 (0x3C00); qs[0] = 0x21 -> element0 = 1-8 = -7, element16 =
        // 2-8 = -6. All other nibbles 0x88 -> 0.
        let mut block = Vec::new();
        block.extend_from_slice(&0x3C00u16.to_le_bytes());
        let mut qs = [0x88u8; 16];
        qs[0] = 0x21;
        block.extend_from_slice(&qs);
        let mut out = Vec::new();
        let n = dequant_into(2, &block, &mut out).unwrap();
        assert_eq!(n, 32);
        assert_eq!(out[0], -7.0);
        assert_eq!(out[16], -6.0);
        assert_eq!(out[1], 0.0);
        assert_eq!(out[17], 0.0);
    }

    #[test]
    fn q4_1_affine_layout() {
        // d = 1.0, m = 2.0; low nibble 3 -> 3+2 = 5; high nibble 4 -> 6.
        let mut block = Vec::new();
        block.extend_from_slice(&0x3C00u16.to_le_bytes());
        block.extend_from_slice(&0x4000u16.to_le_bytes());
        let mut qs = [0u8; 16];
        qs[0] = 0x43;
        block.extend_from_slice(&qs);
        let mut out = Vec::new();
        let n = dequant_into(3, &block, &mut out).unwrap();
        assert_eq!(n, 32);
        assert_eq!(out[0], 5.0);
        assert_eq!(out[16], 6.0);
    }

    #[test]
    fn unsupported_types_are_refused_with_the_supported_list() {
        // IQ2_XXS (type 16) is known to the layout table but outside the
        // executed set; the message must list what IS supported.
        let err = dequant_into(16, &[0u8; 66], &mut Vec::new()).unwrap_err();
        assert_eq!(err.code(), ErrorCode::UnsupportedQuantization);
        assert!(err.message().contains("F16"), "{}", err.message());
        assert!(err.message().contains("Q4_K"), "{}", err.message());
        assert!(err.message().contains("Q6_K"), "{}", err.message());
        assert!(err.message().contains("IQ4_XS"), "{}", err.message());
        assert!(!err.message().contains("IQ2_XXS;"), "{}", err.message());
    }

    #[test]
    fn f32_to_f16_matches_known_values() {
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(1.0), 0x3c00);
        assert_eq!(f32_to_f16_bits(-2.0), 0xc000);
        assert_eq!(f32_to_f16_bits(65504.0), 0x7bff);
        assert_eq!(f32_to_f16_bits(100000.0), 0x7c00, "saturates to inf");
        assert_eq!(f32_to_f16_bits(5.96e-8), 0x0001, "smallest subnormal");
        // Round-to-nearest-even: 1 + 2^-11 exactly halfway -> even mantissa.
        let halfway = 1.0 + 2.0f32.powi(-11);
        assert_eq!(f32_to_f16_bits(halfway), 0x3c00);
        let above = 1.0 + 2.0f32.powi(-11) + 2.0f32.powi(-13);
        assert_eq!(f32_to_f16_bits(above), 0x3c01);
    }

    #[test]
    fn q8_0_activation_quantization_matches_ggml_rules() {
        let mut x = vec![0.0f32; 32];
        x[0] = 127.0;
        x[1] = -63.5;
        x[2] = 1.0;
        let mut qs = Vec::new();
        let mut ds = Vec::new();
        quantize_row_q8_0(&x, &mut qs, &mut ds);
        assert_eq!(qs.len(), 1);
        assert_eq!(ds, vec![1.0f32], "d = amax/127 = 1.0");
        assert_eq!(qs[0][0], 127);
        assert_eq!(qs[0][1], -64, "(-63.5).round_ties_even() = -64");
        assert_eq!(qs[0][2], 1);
        assert_eq!(qs[0][3], 0);
        // Two blocks quantize independently.
        let x2: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) / 10.0).collect();
        quantize_row_q8_0(&x2, &mut qs, &mut ds);
        assert_eq!(qs.len(), 2);
        assert_eq!(ds.len(), 2);
    }

    #[test]
    fn row_geometry_requires_block_alignment() {
        // F16 128-elem rows are always splittable.
        let g = row_geometry(1, &[128, 512], 4 << 20).unwrap();
        assert_eq!(g.elems_per_row, 128);
        assert_eq!(g.bytes_per_row, 256);
        assert_eq!(g.rows, 512);
        assert_eq!(g.rows_per_chunk, (4 << 20) / 256);

        // Q4_0 rows of 100 elements are not block aligned (100 % 32 != 0).
        assert!(row_geometry(2, &[100, 8], 4 << 20).is_none());

        // Q4_0 rows of 256 elements: 8 blocks x 18 bytes = 144 bytes/row.
        let g = row_geometry(2, &[256, 16], 1024).unwrap();
        assert_eq!(g.bytes_per_row, 144);
        assert_eq!(g.rows_per_chunk, 7);
    }
}
