//! Qwen 3.8 / Qwen 4 (`qwen4exp`) verbatim math helpers:
//! - Off-GPU Per-Layer N-Gram Embedding (PLE / Engram) host hash, lazy row gather,
//!   signed-sqrt sigmoid gating, and dilated causal depthwise 1-D convolution;
//! - Qwen Sparse Attention (QSA) raw/pooled indexer key state, lightning indexer
//!   scoring, top-K block + tail selection, and exact masked GQA attention.
//!
//! All equations are derived verbatim from `ggml-org/llama.cpp/src/models/qwen4exp.cpp`.

use bawley_manifest::error::{BawleyError, ErrorCode, Result};
use bawley_manifest::ggml;

use super::graph::PleSpec;
use super::WeightSource;

/// Compute the exact `ple_n_heads` row indices into `per_layer_token_embd.weight`
/// for token `tokens[pos]` using its predecessors `tokens[..pos]` (verbatim from
/// `llm_graph_input_qwen4exp_ple::set_input` in `qwen4exp.cpp:1348-1374`).
///
/// An EOS token anywhere in the predecessor window resets everything at or before
/// it to `eos_token_id`; missing predecessors before sequence start read as `eos_token_id`.
/// The token itself being EOS does not cut its own context.
pub fn compute_ple_rows(spec: &PleSpec, tokens: &[u32], pos: usize) -> Vec<u32> {
    let n_gram = spec.ngram_size;
    let per_gram = spec.heads_per_ngram;
    let n_heads = (n_gram - 1) * per_gram;
    let eos = spec.eos_token_id;
    let mut ctx = vec![eos; n_gram];
    ctx[0] = tokens[pos];
    let mut cut = false;
    for s in 1..n_gram {
        if cut || pos < s {
            cut = true;
            ctx[s] = eos;
        } else {
            let t = tokens[pos - s];
            if t == eos {
                cut = true;
                ctx[s] = eos;
            } else {
                ctx[s] = t;
            }
        }
    }
    let mut rows = Vec::with_capacity(n_heads);
    for n in 2..=n_gram {
        let mut mixed = (ctx[0] as u64).wrapping_mul(spec.multipliers[0]);
        for (&tok_j, &mult_j) in ctx[1..n].iter().zip(&spec.multipliers[1..n]) {
            mixed ^= (tok_j as u64).wrapping_mul(mult_j);
        }
        let base = (n - 2) * per_gram;
        for g in 0..per_gram {
            let h_i = base + g;
            let vocab = spec.head_vocab_sizes[h_i] as u64;
            let offset = spec.head_offsets[h_i] as u64;
            rows.push((mixed % vocab + offset) as u32);
        }
    }
    rows
}

/// Lazily gather `ple_n_heads` rows per token for positions `start_pos..start_pos + count`
/// from the off-GPU `per_layer_token_embd.weight` tensor via bounded positional reads
/// (zero GPU VRAM for the table). Returns `[count, ple_n_heads * head_dim]` f32s.
pub fn read_ple_embeddings(
    spec: &PleSpec,
    src: &dyn WeightSource,
    table_scale: Option<f32>,
    tokens: &[u32],
    start_pos: usize,
    count: usize,
) -> Result<Vec<f32>> {
    let type_id = src.tensor_type_id(spec.table.index)?;
    let row_bytes = ggml::tensor_bytes(type_id, spec.head_dim as u64)? as usize;
    let n_heads = (spec.ngram_size - 1) * spec.heads_per_ngram;
    let total_floats = count * n_heads * spec.head_dim;
    let mut out = Vec::with_capacity(total_floats);
    let mut raw = vec![0u8; row_bytes];
    let scale = table_scale.unwrap_or(1.0);
    for i in 0..count {
        let rows = compute_ple_rows(spec, tokens, start_pos + i);
        for row in rows {
            let off = (row as u64).checked_mul(row_bytes as u64).ok_or_else(|| {
                BawleyError::new(ErrorCode::InvalidArtifact, "PLE table row offset overflow")
            })?;
            src.read_tensor_into(spec.table.index, off, &mut raw)?;
            let start = out.len();
            crate::tensor::dequant_into(type_id, &raw, &mut out)?;
            if table_scale.is_some() {
                for v in &mut out[start..] {
                    *v *= scale;
                }
            }
        }
    }
    Ok(out)
}

/// Exact host state for the single PLE layer's dilated causal depthwise 1-D conv
/// (`hist = (conv_kernel - 1) * ngram_size` previous steps of `[hc * hidden]` floats).
pub struct PleConvState {
    pub hc: usize,
    pub hidden: usize,
    pub kernel: usize,
    pub dilation: usize,
    /// Ring buffer of the last `hist = (kernel - 1) * dilation` normalized gated
    /// frames, oldest first: `history[t * hc_dim + ch]`.
    pub history: Vec<f32>,
    /// Depthwise conv weights `[kernel, hc_dim]` in GGUF layout `w[ch * kernel + k]`.
    pub conv_w: Vec<f32>,
}

impl PleConvState {
    pub fn new(hc: usize, hidden: usize, kernel: usize, dilation: usize, conv_w: Vec<f32>) -> Self {
        let hist = kernel.saturating_sub(1) * dilation;
        Self {
            hc,
            hidden,
            kernel,
            dilation,
            history: vec![0.0f32; hist * hc * hidden],
            conv_w,
        }
    }

    pub fn reset(&mut self) {
        self.history.fill(0.0);
    }

    /// Execute PLE gating, `ple_norm_conv` grouped RMSNorm, dilated causal depthwise
    /// conv1d + SiLU, and residual add `res_hc += gated + conv_out` over `n` sequential
    /// tokens (matching `llama_model_qwen4exp::graph::build_ple` verbatim).
    ///
    /// Inputs:
    /// - `key_normed`: `[n, hc, hidden]` (already grouped-RMSNormed with `ple_norm_key`)
    /// - `query_normed`: `[n, hc, hidden]` (already grouped-RMSNormed with `ple_norm_query`)
    /// - `value`: `[n, hidden]`
    /// - `norm_conv_w`: `[hc, hidden]`
    /// - `res_hc`: `[n, hc, hidden]` updated in place!
    #[allow(clippy::too_many_arguments)]
    pub fn apply_chunk(
        &mut self,
        n: usize,
        eps: f32,
        key_normed: &[f32],
        query_normed: &[f32],
        value: &[f32],
        norm_conv_w: &[f32],
        res_hc: &mut [f32],
    ) {
        let hc = self.hc;
        let hidden = self.hidden;
        let hc_dim = hc * hidden;
        let inv_sqrt_d = 1.0f32 / (hidden as f32).sqrt();
        let hist_len = self.kernel.saturating_sub(1) * self.dilation;
        let mut gated = vec![0.0f32; hc_dim];
        let mut normed = vec![0.0f32; hc_dim];
        let mut padded = vec![0.0f32; (hist_len + n) * hc_dim];
        if hist_len > 0 {
            padded[..hist_len * hc_dim].copy_from_slice(&self.history);
        }
        let mut all_gated = vec![0.0f32; n * hc_dim];

        for t in 0..n {
            let hc_off = t * hc_dim;
            let v_row = &value[t * hidden..(t + 1) * hidden];
            for c in 0..hc {
                let off = hc_off + c * hidden;
                let mut dot = 0.0f32;
                for d in 0..hidden {
                    dot += key_normed[off + d] * query_normed[off + d];
                }
                let s = dot * inv_sqrt_d;
                let sgn = if s > 0.0 {
                    1.0f32
                } else if s < 0.0 {
                    -1.0f32
                } else {
                    0.0f32
                };
                let mag = s.abs().max(1e-6).sqrt();
                let gate = 1.0f32 / (1.0f32 + (-(sgn * mag)).exp());
                let dst = &mut gated[c * hidden..(c + 1) * hidden];
                for d in 0..hidden {
                    dst[d] = v_row[d] * gate;
                }
                // Grouped RMSNorm with `ple_norm_conv` over stream `c`.
                let sumsq: f32 = dst.iter().map(|v| v * v).sum();
                let rms = 1.0f32 / (sumsq / hidden as f32 + eps).sqrt();
                let w_c = &norm_conv_w[c * hidden..(c + 1) * hidden];
                let n_dst = &mut normed[c * hidden..(c + 1) * hidden];
                for d in 0..hidden {
                    n_dst[d] = dst[d] * rms * w_c[d];
                }
            }
            all_gated[hc_off..hc_off + hc_dim].copy_from_slice(&gated);
            padded[(hist_len + t) * hc_dim..(hist_len + t + 1) * hc_dim].copy_from_slice(&normed);
        }

        // Dilated causal depthwise conv1d:
        // out[t, ch] = sum_{k=0..K-1} w[ch * K + k] * padded[hist_len + t - (K - 1 - k) * dil, ch]
        for t in 0..n {
            let hc_off = t * hc_dim;
            for ch in 0..hc_dim {
                let mut acc = 0.0f32;
                for k in 0..self.kernel {
                    let back = (self.kernel - 1 - k) * self.dilation;
                    let src_t = hist_len + t - back;
                    acc += self.conv_w[ch * self.kernel + k] * padded[src_t * hc_dim + ch];
                }
                let conv_out = acc / (1.0f32 + (-acc).exp());
                res_hc[hc_off + ch] += all_gated[hc_off + ch] + conv_out;
            }
        }

        // Save the last `hist_len` normalized frames for the next step/chunk.
        if hist_len > 0 {
            let start = n * hc_dim;
            self.history
                .copy_from_slice(&padded[start..start + hist_len * hc_dim]);
        }
    }
}

/// Apply partial NeoX split-half RoPE in place to `n_heads` heads of dimension `head_dim`
/// at sequence position `pos` (matches `qwen35_ops::rope_partial_in_place` verbatim).
pub fn rope_partial_neox(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rope_dims: usize,
    inv_freq: &[f32],
    pos: usize,
) {
    let half = rope_dims / 2;
    let p = pos as f32;
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let theta = p * inv_freq[i];
            let (s, c) = theta.sin_cos();
            let x0 = x[base + i];
            let x1 = x[base + i + half];
            x[base + i] = x0 * c - x1 * s;
            x[base + i + half] = x0 * s + x1 * c;
        }
    }
}

/// RMSNorm in place on a single slice `x` with weight `w` and epsilon `eps`.
pub fn rmsnorm_slice(x: &mut [f32], w: &[f32], eps: f32) {
    let cols = x.len();
    let sumsq: f32 = x.iter().map(|v| v * v).sum();
    let rms = 1.0f32 / (sumsq / cols as f32 + eps).sqrt();
    for (v, &wt) in x.iter_mut().zip(w) {
        *v = *v * rms * wt;
    }
}

/// Host state for one QSA layer's block-pooled lightning indexer (`qwen4exp`).
pub struct QsaIndexerState {
    pub n_head: usize,
    pub head_dim: usize,
    pub top_k: usize,
    pub compress_ratio: usize,
    pub rope_dims: usize,
    pub eps: f32,
    pub inv_freq: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    /// Raw indexer keys `[capacity, head_dim]` (before norm and before RoPE).
    pub raw_k: Vec<f32>,
    /// Pooled indexer keys `[capacity / compress_ratio, head_dim]` (normed + rotated
    /// to each block's first member position `b * compress_ratio`).
    pub pooled_k: Vec<f32>,
}

impl QsaIndexerState {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        capacity: usize,
        n_head: usize,
        head_dim: usize,
        top_k: usize,
        compress_ratio: usize,
        rope_dims: usize,
        rope_base: f32,
        eps: f32,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
    ) -> Self {
        let idx_rope_dims = rope_dims.min(head_dim);
        let half = idx_rope_dims / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| rope_base.powf(-(2.0 * i as f32) / idx_rope_dims as f32))
            .collect();
        let max_blocks = capacity / compress_ratio.max(1);
        Self {
            n_head,
            head_dim,
            top_k,
            compress_ratio,
            rope_dims: idx_rope_dims,
            eps,
            inv_freq,
            q_norm,
            k_norm,
            raw_k: vec![0.0f32; capacity * head_dim],
            pooled_k: vec![0.0f32; max_blocks * head_dim],
        }
    }

    pub fn reset(&mut self) {
        self.raw_k.fill(0.0);
        self.pooled_k.fill(0.0);
    }

    /// Record raw indexer key at `pos`, pool any completed block, and return
    /// `Some(selected_positions)` when sparse top-K masking drops at least one
    /// block (`n_full_blocks > top_k / compress_ratio`), or `None` when 100% of
    /// causal positions `0..=pos` are retained.
    pub fn record_and_select(
        &mut self,
        pos: usize,
        k_raw: &[f32],
        q_raw: &[f32],
    ) -> Option<Vec<usize>> {
        let d = self.head_dim;
        let r = self.compress_ratio;
        self.raw_k[pos * d..(pos + 1) * d].copy_from_slice(k_raw);

        // Pool block `b` when its last member `(b + 1) * r - 1 == pos` arrives.
        if (pos + 1).is_multiple_of(r) {
            let b = (pos + 1) / r - 1;
            let mut mean = vec![0.0f32; d];
            for m in 0..r {
                let src = &self.raw_k[(b * r + m) * d..(b * r + m + 1) * d];
                for i in 0..d {
                    mean[i] += src[i];
                }
            }
            let inv_r = 1.0f32 / r as f32;
            for v in &mut mean {
                *v *= inv_r;
            }
            rmsnorm_slice(&mut mean, &self.k_norm, self.eps);
            rope_partial_neox(&mut mean, 1, d, self.rope_dims, &self.inv_freq, b * r);
            self.pooled_k[b * d..(b + 1) * d].copy_from_slice(&mean);
        }

        let n_full = (pos + 1) / r;
        let max_blocks = self.top_k / r;
        if n_full <= max_blocks {
            // Every visible position is kept: identical to dense causal attention.
            return None;
        }

        // Norm and rotate indexer queries at `pos`.
        let mut q = q_raw.to_vec();
        for h in 0..self.n_head {
            rmsnorm_slice(&mut q[h * d..(h + 1) * d], &self.q_norm, self.eps);
        }
        rope_partial_neox(&mut q, self.n_head, d, self.rope_dims, &self.inv_freq, pos);

        // Lightning indexer score: unweighted sum of rectified head dot products * 1/sqrt(d).
        let scale = 1.0f32 / (d as f32).sqrt();
        let mut scores: Vec<(usize, f32)> = Vec::with_capacity(n_full);
        for b in 0..n_full {
            let kb = &self.pooled_k[b * d..(b + 1) * d];
            let mut s = 0.0f32;
            for h in 0..self.n_head {
                let qh = &q[h * d..(h + 1) * d];
                let mut dot = 0.0f32;
                for i in 0..d {
                    dot += qh[i] * kb[i];
                }
                if dot > 0.0 {
                    s += dot;
                }
            }
            scores.push((b, s * scale));
        }
        scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scores.truncate(max_blocks);

        let mut selected = Vec::with_capacity(max_blocks * r + r);
        for (b, _) in scores {
            for m in 0..r {
                selected.push(b * r + m);
            }
        }
        for p in (n_full * r)..=pos {
            selected.push(p);
        }
        selected.sort_unstable();
        Some(selected)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::graph::Tensor;

    #[test]
    fn ple_ngram_hash_resets_window_at_eos_verbatim() {
        let spec = PleSpec {
            layer_idx: 1,
            table: Tensor { index: 0 },
            table_scale: None,
            key: Tensor { index: 0 },
            value: Tensor { index: 0 },
            norm_key: Tensor { index: 0 },
            norm_query: Tensor { index: 0 },
            norm_conv: Tensor { index: 0 },
            conv1d: Tensor { index: 0 },
            ngram_size: 3,
            heads_per_ngram: 2,
            head_dim: 8,
            conv_kernel: 2,
            eos_token_id: 99,
            multipliers: vec![131, 137, 139],
            head_offsets: vec![0, 100, 200, 300],
            head_vocab_sizes: vec![100, 100, 100, 100],
        };
        // Token at pos=0 has no predecessor -> ctx = [10, 99, 99]
        let r0 = compute_ple_rows(&spec, &[10, 20, 99, 10], 0);
        // Token at pos=3 follows EOS at pos=2 -> ctx = [10, 99, 99] (identical!)
        let r3 = compute_ple_rows(&spec, &[10, 20, 99, 10], 3);
        assert_eq!(
            r0, r3,
            "EOS in predecessor window must reset n-gram context"
        );
        // Verify exact formula for n=2 and n=3
        let m2 = (10u64 * 131) ^ (99u64 * 137);
        let m3 = m2 ^ (99u64 * 139);
        assert_eq!(r0[0], (m2 % 100) as u32);
        assert_eq!(r0[1], (m2 % 100 + 100) as u32);
        assert_eq!(r0[2], (m3 % 100 + 200) as u32);
        assert_eq!(r0[3], (m3 % 100 + 300) as u32);
    }

    #[test]
    fn qsa_indexer_keeps_all_positions_up_to_top_k_and_selects_top_blocks_plus_tail() {
        let mut st = QsaIndexerState::new(
            16,
            2,
            4,
            4, // top_k = 4 -> 2 blocks of compress_ratio = 2
            2,
            4,
            10_000.0,
            1e-6,
            vec![1.0; 4],
            vec![1.0; 4],
        );
        // Positions 0..5: n_full <= 2 for pos=0..4 (returns None), pos=5 has n_full=3 > 2!
        for p in 0..5 {
            let k = vec![(p + 1) as f32, 0.0, 0.0, 0.0];
            let q = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
            assert!(
                st.record_and_select(p, &k, &q).is_none(),
                "pos {p} fits inside top_k=4"
            );
        }
        // Position 5 completes block 2 -> n_full = 3 > 2 blocks -> selects 2 blocks = 4 positions!
        let sel5 = st
            .record_and_select(
                5,
                &[1.0, 0.0, 0.0, 0.0],
                &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            )
            .expect("pos 5 must trigger sparse selection");
        assert_eq!(sel5.len(), 4);
        // Position 6 has incomplete tail [6] -> selects 2 blocks (4) + tail (1) = 5 positions including 6!
        let sel6 = st
            .record_and_select(
                6,
                &[1.0, 0.0, 0.0, 0.0],
                &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            )
            .expect("pos 6 must trigger sparse selection");
        assert_eq!(sel6.len(), 5);
        assert!(sel6.contains(&6), "incomplete tail must always be retained");
    }
}
