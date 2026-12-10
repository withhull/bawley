//! KV cache estimation (PRD §14).
//!
//! For grouped-query attention the illustrative estimate is
//! `2 x layers x seq x kv_heads x head_dim x bytes_per_element`.
//! This module computes the exact analog from the resolved geometry:
//! `layers x seq x kv_heads x (key_length + value_length) x bytes`.

use bawley_manifest::adapter::KvGeometry;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvStorageLayout {
    pub block_bytes: u32,
    pub block_elems: u32,
}

impl KvStorageLayout {
    pub const F32: Self = Self {
        block_bytes: 4,
        block_elems: 1,
    };
    pub const F16: Self = Self {
        block_bytes: 2,
        block_elems: 1,
    };
    /// Packed Q8_0 KV cache (ADR-014 item 4): 34 bytes per 32 elements.
    pub const Q8_0: Self = Self {
        block_bytes: 34,
        block_elems: 32,
    };

    pub const fn from_bytes_per_element(bytes: u32) -> Self {
        Self {
            block_bytes: bytes,
            block_elems: 1,
        }
    }

    pub fn describe(self) -> String {
        if self.block_elems == 1 {
            format!("{} bytes per element", self.block_bytes)
        } else {
            format!(
                "{} bytes per {}-element block ({:.4} bytes/element)",
                self.block_bytes,
                self.block_elems,
                self.block_bytes as f64 / self.block_elems as f64
            )
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KvEstimate {
    pub total_bytes: u64,
    /// Bytes per sequence position; used by streaming cost models.
    pub per_token_bytes: u64,
}

/// Estimate KV payload for `total_tokens` positions under a block-packed
/// layout (e.g. f32 = 4/1, f16 = 2/1, q8_0 = 34/32). Rejects overflow or
/// indivisible head dimensions rather than rounding or wrapping.
pub fn estimate_kv_bytes_layout(
    kv: &KvGeometry,
    total_tokens: u64,
    layout: KvStorageLayout,
) -> Option<KvEstimate> {
    if layout.block_elems == 0 {
        return None;
    }
    let be = layout.block_elems as u64;
    if !kv.key_length.is_multiple_of(be) || !kv.value_length.is_multiple_of(be) {
        return None;
    }
    let k_blocks = kv.key_length / be;
    let v_blocks = kv.value_length / be;
    let per_token = kv
        .layers
        .checked_mul(kv.kv_head_count)?
        .checked_mul(k_blocks.checked_add(v_blocks)?)?
        .checked_mul(layout.block_bytes as u64)?;
    let total = per_token.checked_mul(total_tokens)?;
    Some(KvEstimate {
        total_bytes: total,
        per_token_bytes: per_token,
    })
}

/// Estimate KV payload for `total_tokens` positions. Rejects overflow rather
/// than wrapping.
pub fn estimate_kv_bytes(
    kv: &KvGeometry,
    total_tokens: u64,
    bytes_per_element: u32,
) -> Option<KvEstimate> {
    estimate_kv_bytes_layout(
        kv,
        total_tokens,
        KvStorageLayout::from_bytes_per_element(bytes_per_element),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_prd_worked_example() {
        // 80 layers, 8 KV heads, head dim 128, 16-bit, 8192 tokens = 2.5GiB.
        let kv = KvGeometry {
            layers: 80,
            attention_layers: 80,
            state_bytes: 0,
            head_count: 64,
            kv_head_count: 8,
            head_dim: 128,
            key_length: 128,
            value_length: 128,
        };
        let est = estimate_kv_bytes(&kv, 8192, 2).unwrap();
        let gib = est.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        assert!((gib - 2.5).abs() < 0.01, "expected ~2.5GiB, got {gib}");
    }

    #[test]
    fn scales_linearly_with_sequence() {
        let kv = KvGeometry {
            layers: 28,
            attention_layers: 28,
            state_bytes: 0,
            head_count: 16,
            kv_head_count: 8,
            head_dim: 128,
            key_length: 128,
            value_length: 128,
        };
        let a = estimate_kv_bytes(&kv, 1024, 2).unwrap();
        let b = estimate_kv_bytes(&kv, 2048, 2).unwrap();
        assert_eq!(a.total_bytes * 2, b.total_bytes);
        assert_eq!(a.per_token_bytes, 28 * 8 * 256 * 2);
    }

    #[test]
    fn asymmetric_key_value_lengths_are_supported() {
        let kv = KvGeometry {
            layers: 1,
            attention_layers: 1,
            state_bytes: 0,
            head_count: 1,
            kv_head_count: 1,
            head_dim: 128,
            key_length: 128,
            value_length: 64,
        };
        let est = estimate_kv_bytes(&kv, 10, 2).unwrap();
        assert_eq!(est.per_token_bytes, (128 + 64) * 2);
    }

    #[test]
    fn overflow_is_rejected() {
        let kv = KvGeometry {
            layers: u64::MAX,
            attention_layers: u64::MAX,
            state_bytes: 0,
            head_count: 1,
            kv_head_count: 2,
            head_dim: 1,
            key_length: 1,
            value_length: 1,
        };
        assert!(estimate_kv_bytes(&kv, 2, 2).is_none());
    }

    #[test]
    fn q8_0_kv_layout_prices_exact_34_bytes_per_32_elements() {
        let kv = KvGeometry {
            layers: 28,
            attention_layers: 28,
            state_bytes: 0,
            head_count: 16,
            kv_head_count: 8,
            head_dim: 128,
            key_length: 128,
            value_length: 128,
        };
        let f16 = estimate_kv_bytes_layout(&kv, 16_384, KvStorageLayout::F16).unwrap();
        let q8 = estimate_kv_bytes_layout(&kv, 16_384, KvStorageLayout::Q8_0).unwrap();
        assert_eq!(q8.per_token_bytes, 28 * 8 * (4 + 4) * 34);
        assert_eq!(q8.total_bytes * 64, f16.total_bytes * 34);
        // Indivisible head_dim is rejected cleanly (never silently rounded).
        let bad = KvGeometry {
            key_length: 16,
            value_length: 16,
            ..kv
        };
        assert!(estimate_kv_bytes_layout(&bad, 1024, KvStorageLayout::Q8_0).is_none());
    }
}
