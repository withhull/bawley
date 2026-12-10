//! Dedicated bidirectional embedding encoder for `bert` (BERT, BGE, E5,
//! all-MiniLM) and `nomic-bert` (`nomic-embed-text-v1` / `v1.5`) GGUF models.
//!
//! Unlike causal decoder-only LLMs, bidirectional encoders run full unmasked
//! self-attention across all input tokens (`0..seq_len`), post-LayerNorm with
//! bias, optional learned positional and token-type embeddings (`bert`) or
//! NeoX RoPE (`nomic-bert`), GELU or SwiGLU FFNs, and Mean or CLS pooling.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use bawley_manifest::error::{BawleyError, ErrorCode, Result};
use bawley_manifest::gguf::GgufInspection;

use crate::tensor;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolingType {
    Mean,
    Cls,
}

#[derive(Debug, Clone)]
struct DenseMat {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}

impl DenseMat {
    fn matvec(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(out.len(), self.rows);
        for (r, dst) in out.iter_mut().enumerate() {
            let row = &self.data[r * self.cols..(r + 1) * self.cols];
            let mut sum = 0.0f32;
            for (&w, &v) in row.iter().zip(x.iter()) {
                sum += w * v;
            }
            *dst = sum;
        }
    }
}

#[derive(Debug, Clone)]
struct LayerNorm {
    weight: Vec<f32>,
    bias: Option<Vec<f32>>,
}

impl LayerNorm {
    fn apply_in_place(&self, x: &mut [f32], eps: f32) {
        let n = x.len() as f32;
        let mean = x.iter().copied().sum::<f32>() / n;
        let var = x
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f32>()
            / n;
        let inv_std = 1.0 / (var + eps).sqrt();
        for (i, v) in x.iter_mut().enumerate() {
            let normed = (*v - mean) * inv_std * self.weight[i];
            *v = match &self.bias {
                Some(b) => normed + b[i],
                None => normed,
            };
        }
    }
}

enum AttnProj {
    Split {
        q: DenseMat,
        q_bias: Option<Vec<f32>>,
        k: DenseMat,
        k_bias: Option<Vec<f32>>,
        v: DenseMat,
        v_bias: Option<Vec<f32>>,
    },
    FusedQkv {
        qkv: DenseMat,
        qkv_bias: Option<Vec<f32>>,
    },
}

enum EncoderFfn {
    Gelu {
        up: DenseMat,
        up_bias: Option<Vec<f32>>,
        down: DenseMat,
        down_bias: Option<Vec<f32>>,
    },
    SwiGlu {
        gate: DenseMat,
        up: DenseMat,
        down: DenseMat,
    },
}

struct EncoderLayer {
    attn: AttnProj,
    attn_out: DenseMat,
    attn_out_bias: Option<Vec<f32>>,
    attn_norm: LayerNorm,
    ffn: EncoderFfn,
    ffn_norm: LayerNorm,
}

pub struct BidirectionalEncoder {
    arch: String,
    hidden: usize,
    vocab: usize,
    n_heads: usize,
    head_dim: usize,
    max_context: usize,
    eps: f32,
    rope_freq_base: Option<f32>,
    pooling: PoolingType,
    token_embd: DenseMat,
    position_embd: Option<DenseMat>,
    token_type_row0: Option<Vec<f32>>,
    embd_norm: Option<LayerNorm>,
    layers: Vec<EncoderLayer>,
    weight_bytes: u64,
}

impl BidirectionalEncoder {
    pub fn architecture(&self) -> &str {
        &self.arch
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    pub fn weight_bytes(&self) -> u64 {
        self.weight_bytes
    }

    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    pub fn load(insp: &GgufInspection, path: &Path, context_cap: usize) -> Result<Self> {
        let arch = insp.arch_id().ok_or_else(|| {
            BawleyError::new(ErrorCode::InvalidArtifact, "missing general.architecture")
        })?;
        if arch != "bert" && arch != "nomic-bert" {
            return Err(BawleyError::new(
                ErrorCode::UnsupportedArchitecture,
                format!("BidirectionalEncoder does not support architecture {arch:?}"),
            ));
        }

        let u32_meta = |suffix: &str| -> Result<usize> {
            let key = format!("{arch}.{suffix}");
            insp.get_u64(&key).map(|v| v as usize).ok_or_else(|| {
                BawleyError::new(
                    ErrorCode::InvalidArtifact,
                    format!("missing required encoder metadata key {key}"),
                )
            })
        };
        let f64_meta = |key: &str| -> Option<f64> { insp.get(key).and_then(|v| v.as_f64()) };
        let find_tensor = |name: &str| insp.tensors.iter().find(|t| t.name == name);

        let n_layers = u32_meta("block_count")?;
        let hidden = u32_meta("embedding_length")?;
        let n_heads = u32_meta("attention.head_count")?;
        let ctx_len = u32_meta("context_length")?;
        if n_heads == 0 || !hidden.is_multiple_of(n_heads) {
            return Err(BawleyError::new(
                ErrorCode::InvalidArtifact,
                format!("encoder hidden {hidden} is not divisible by head_count {n_heads}"),
            ));
        }
        let head_dim = hidden / n_heads;
        let eps = f64_meta(&format!("{arch}.attention.layer_norm_epsilon")).unwrap_or(1e-12) as f32;
        let rope_freq_base = if arch == "nomic-bert" {
            Some(f64_meta(&format!("{arch}.rope.freq_base")).unwrap_or(1000.0) as f32)
        } else {
            f64_meta(&format!("{arch}.rope.freq_base")).map(|v| v as f32)
        };
        let pooling = match insp.get_u64(&format!("{arch}.pooling_type")).unwrap_or(1) {
            2 => PoolingType::Cls,
            _ => PoolingType::Mean,
        };

        let mut file = File::open(path)?;
        let mut weight_bytes = 0u64;

        let read_vec = |file: &mut File,
                        name: &str,
                        expected: usize,
                        total_bytes: &mut u64|
         -> Result<Vec<f32>> {
            let t = find_tensor(name).ok_or_else(|| {
                BawleyError::new(
                    ErrorCode::InvalidArtifact,
                    format!("missing required encoder tensor {name}"),
                )
            })?;
            let mut raw = vec![0u8; t.byte_size as usize];
            file.seek(SeekFrom::Start(insp.data_start + t.offset))?;
            file.read_exact(&mut raw)?;
            *total_bytes = total_bytes.saturating_add(t.byte_size);
            let mut out = Vec::with_capacity(expected);
            tensor::dequant_into(t.type_id, &raw, &mut out)?;
            if out.len() != expected {
                return Err(BawleyError::new(
                    ErrorCode::InvalidArtifact,
                    format!(
                        "encoder tensor {name} has {} elements, expected {expected}",
                        out.len()
                    ),
                ));
            }
            Ok(out)
        };

        let read_opt_vec = |file: &mut File,
                            name: &str,
                            expected: usize,
                            total_bytes: &mut u64|
         -> Result<Option<Vec<f32>>> {
            if find_tensor(name).is_none() {
                return Ok(None);
            }
            read_vec(file, name, expected, total_bytes).map(Some)
        };

        let read_mat = |file: &mut File, name: &str, total_bytes: &mut u64| -> Result<DenseMat> {
            let t = find_tensor(name).ok_or_else(|| {
                BawleyError::new(
                    ErrorCode::InvalidArtifact,
                    format!("missing required encoder matrix {name}"),
                )
            })?;
            if t.dims.len() != 2 {
                return Err(BawleyError::new(
                    ErrorCode::InvalidArtifact,
                    format!("encoder matrix {name} must be 2-D, got {:?}", t.dims),
                ));
            }
            let cols = t.dims[0] as usize;
            let rows = t.dims[1] as usize;
            let mut raw = vec![0u8; t.byte_size as usize];
            file.seek(SeekFrom::Start(insp.data_start + t.offset))?;
            file.read_exact(&mut raw)?;
            *total_bytes = total_bytes.saturating_add(t.byte_size);
            let mut data = Vec::with_capacity(rows * cols);
            tensor::dequant_into(t.type_id, &raw, &mut data)?;
            if data.len() != rows * cols {
                return Err(BawleyError::new(
                    ErrorCode::InvalidArtifact,
                    format!(
                        "encoder matrix {name} decoded {} values, expected {}",
                        data.len(),
                        rows * cols
                    ),
                ));
            }
            Ok(DenseMat { rows, cols, data })
        };

        let token_embd = read_mat(&mut file, "token_embd.weight", &mut weight_bytes)?;
        if token_embd.cols != hidden {
            return Err(BawleyError::new(
                ErrorCode::InvalidArtifact,
                format!(
                    "token_embd.weight cols {} != hidden {hidden}",
                    token_embd.cols
                ),
            ));
        }
        let vocab = token_embd.rows;

        let position_embd = if find_tensor("position_embd.weight").is_some() {
            Some(read_mat(
                &mut file,
                "position_embd.weight",
                &mut weight_bytes,
            )?)
        } else {
            None
        };
        let token_type_row0 = if let Some(t) = find_tensor("token_types.weight") {
            let mut raw = vec![0u8; t.byte_size as usize];
            file.seek(SeekFrom::Start(insp.data_start + t.offset))?;
            file.read_exact(&mut raw)?;
            weight_bytes = weight_bytes.saturating_add(t.byte_size);
            let mut full = Vec::new();
            tensor::dequant_into(t.type_id, &raw, &mut full)?;
            if full.len() < hidden {
                return Err(BawleyError::new(
                    ErrorCode::InvalidArtifact,
                    "token_types.weight has fewer than hidden elements",
                ));
            }
            Some(full[..hidden].to_vec())
        } else {
            None
        };
        let embd_norm = if find_tensor("token_embd_norm.weight").is_some() {
            Some(LayerNorm {
                weight: read_vec(
                    &mut file,
                    "token_embd_norm.weight",
                    hidden,
                    &mut weight_bytes,
                )?,
                bias: read_opt_vec(&mut file, "token_embd_norm.bias", hidden, &mut weight_bytes)?,
            })
        } else {
            None
        };

        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let p = format!("blk.{l}");
            let attn = if find_tensor(&format!("{p}.attn_qkv.weight")).is_some() {
                let qkv = read_mat(
                    &mut file,
                    &format!("{p}.attn_qkv.weight"),
                    &mut weight_bytes,
                )?;
                let qkv_bias = read_opt_vec(
                    &mut file,
                    &format!("{p}.attn_qkv.bias"),
                    qkv.rows,
                    &mut weight_bytes,
                )?;
                AttnProj::FusedQkv { qkv, qkv_bias }
            } else {
                let q = read_mat(&mut file, &format!("{p}.attn_q.weight"), &mut weight_bytes)?;
                let k = read_mat(&mut file, &format!("{p}.attn_k.weight"), &mut weight_bytes)?;
                let v = read_mat(&mut file, &format!("{p}.attn_v.weight"), &mut weight_bytes)?;
                let q_bias = read_opt_vec(
                    &mut file,
                    &format!("{p}.attn_q.bias"),
                    q.rows,
                    &mut weight_bytes,
                )?;
                let k_bias = read_opt_vec(
                    &mut file,
                    &format!("{p}.attn_k.bias"),
                    k.rows,
                    &mut weight_bytes,
                )?;
                let v_bias = read_opt_vec(
                    &mut file,
                    &format!("{p}.attn_v.bias"),
                    v.rows,
                    &mut weight_bytes,
                )?;
                AttnProj::Split {
                    q,
                    q_bias,
                    k,
                    k_bias,
                    v,
                    v_bias,
                }
            };
            let attn_out = read_mat(
                &mut file,
                &format!("{p}.attn_output.weight"),
                &mut weight_bytes,
            )?;
            let attn_out_bias = read_opt_vec(
                &mut file,
                &format!("{p}.attn_output.bias"),
                attn_out.rows,
                &mut weight_bytes,
            )?;
            let attn_norm = LayerNorm {
                weight: read_vec(
                    &mut file,
                    &format!("{p}.attn_output_norm.weight"),
                    hidden,
                    &mut weight_bytes,
                )?,
                bias: read_opt_vec(
                    &mut file,
                    &format!("{p}.attn_output_norm.bias"),
                    hidden,
                    &mut weight_bytes,
                )?,
            };
            let ffn = if find_tensor(&format!("{p}.ffn_gate.weight")).is_some() {
                let gate = read_mat(
                    &mut file,
                    &format!("{p}.ffn_gate.weight"),
                    &mut weight_bytes,
                )?;
                let up = read_mat(&mut file, &format!("{p}.ffn_up.weight"), &mut weight_bytes)?;
                let down = read_mat(
                    &mut file,
                    &format!("{p}.ffn_down.weight"),
                    &mut weight_bytes,
                )?;
                EncoderFfn::SwiGlu { gate, up, down }
            } else {
                let up = read_mat(&mut file, &format!("{p}.ffn_up.weight"), &mut weight_bytes)?;
                let up_bias = read_opt_vec(
                    &mut file,
                    &format!("{p}.ffn_up.bias"),
                    up.rows,
                    &mut weight_bytes,
                )?;
                let down = read_mat(
                    &mut file,
                    &format!("{p}.ffn_down.weight"),
                    &mut weight_bytes,
                )?;
                let down_bias = read_opt_vec(
                    &mut file,
                    &format!("{p}.ffn_down.bias"),
                    down.rows,
                    &mut weight_bytes,
                )?;
                EncoderFfn::Gelu {
                    up,
                    up_bias,
                    down,
                    down_bias,
                }
            };
            let ffn_norm = LayerNorm {
                weight: read_vec(
                    &mut file,
                    &format!("{p}.layer_output_norm.weight"),
                    hidden,
                    &mut weight_bytes,
                )?,
                bias: read_opt_vec(
                    &mut file,
                    &format!("{p}.layer_output_norm.bias"),
                    hidden,
                    &mut weight_bytes,
                )?,
            };
            layers.push(EncoderLayer {
                attn,
                attn_out,
                attn_out_bias,
                attn_norm,
                ffn,
                ffn_norm,
            });
        }

        let max_context = ctx_len.min(context_cap.max(1));
        Ok(Self {
            arch,
            hidden,
            vocab,
            n_heads,
            head_dim,
            max_context,
            eps,
            rope_freq_base,
            pooling,
            token_embd,
            position_embd,
            token_type_row0,
            embd_norm,
            layers,
            weight_bytes,
        })
    }

    pub fn embed_tokens(&self, tokens: &[u32], normalize: bool) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                "cannot embed an empty token sequence",
            ));
        }
        if tokens.len() > self.max_context {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                format!(
                    "embedding input length {} exceeds encoder context {}",
                    tokens.len(),
                    self.max_context
                ),
            ));
        }
        let seq = tokens.len();
        let h = self.hidden;
        let mut x = vec![0.0f32; seq * h];

        // 1. Token + positional + token-type embeddings + embedding LayerNorm.
        for (pos, &tok) in tokens.iter().enumerate() {
            let tid = tok as usize;
            if tid >= self.vocab {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    format!("token id {tok} is outside encoder vocab {}", self.vocab),
                ));
            }
            let row = &mut x[pos * h..(pos + 1) * h];
            row.copy_from_slice(&self.token_embd.data[tid * h..(tid + 1) * h]);
            if let Some(pos_emb) = &self.position_embd {
                if pos >= pos_emb.rows {
                    return Err(BawleyError::new(
                        ErrorCode::InvalidRequest,
                        format!(
                            "token position {pos} exceeds position_embd rows {}",
                            pos_emb.rows
                        ),
                    ));
                }
                let pe = &pos_emb.data[pos * h..(pos + 1) * h];
                for (dst, &p) in row.iter_mut().zip(pe.iter()) {
                    *dst += p;
                }
            }
            if let Some(tt0) = &self.token_type_row0 {
                for (dst, &t) in row.iter_mut().zip(tt0.iter()) {
                    *dst += t;
                }
            }
            if let Some(norm) = &self.embd_norm {
                norm.apply_in_place(row, self.eps);
            }
        }

        // 2. Bidirectional transformer layers.
        let mut q_all = vec![0.0f32; seq * h];
        let mut k_all = vec![0.0f32; seq * h];
        let mut v_all = vec![0.0f32; seq * h];
        let mut attn_concat = vec![0.0f32; seq * h];
        let mut proj_buf = vec![0.0f32; h];
        let mut scores = vec![0.0f32; seq];
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();

        for layer in &self.layers {
            // Q, K, V projections for every token in the sequence.
            match &layer.attn {
                AttnProj::Split {
                    q,
                    q_bias,
                    k,
                    k_bias,
                    v,
                    v_bias,
                } => {
                    for pos in 0..seq {
                        let xr = &x[pos * h..(pos + 1) * h];
                        let qr = &mut q_all[pos * h..(pos + 1) * h];
                        let kr = &mut k_all[pos * h..(pos + 1) * h];
                        let vr = &mut v_all[pos * h..(pos + 1) * h];
                        q.matvec(xr, qr);
                        k.matvec(xr, kr);
                        v.matvec(xr, vr);
                        if let Some(b) = q_bias {
                            add_bias(qr, b);
                        }
                        if let Some(b) = k_bias {
                            add_bias(kr, b);
                        }
                        if let Some(b) = v_bias {
                            add_bias(vr, b);
                        }
                    }
                }
                AttnProj::FusedQkv { qkv, qkv_bias } => {
                    let mut tmp = vec![0.0f32; 3 * h];
                    for pos in 0..seq {
                        let xr = &x[pos * h..(pos + 1) * h];
                        qkv.matvec(xr, &mut tmp);
                        if let Some(b) = qkv_bias {
                            add_bias(&mut tmp, b);
                        }
                        q_all[pos * h..(pos + 1) * h].copy_from_slice(&tmp[0..h]);
                        k_all[pos * h..(pos + 1) * h].copy_from_slice(&tmp[h..2 * h]);
                        v_all[pos * h..(pos + 1) * h].copy_from_slice(&tmp[2 * h..3 * h]);
                    }
                }
            }

            // Optional NeoX RoPE (Nomic-BERT).
            if let Some(freq_base) = self.rope_freq_base {
                for pos in 0..seq {
                    apply_neox_rope(
                        &mut q_all[pos * h..(pos + 1) * h],
                        self.n_heads,
                        self.head_dim,
                        pos,
                        freq_base,
                    );
                    apply_neox_rope(
                        &mut k_all[pos * h..(pos + 1) * h],
                        self.n_heads,
                        self.head_dim,
                        pos,
                        freq_base,
                    );
                }
            }

            // Full bidirectional multi-head self-attention (NO causal mask).
            attn_concat.fill(0.0);
            for head in 0..self.n_heads {
                let ho = head * self.head_dim;
                for qi in 0..seq {
                    let qv = &q_all[qi * h + ho..qi * h + ho + self.head_dim];
                    let mut max_s = f32::NEG_INFINITY;
                    for kj in 0..seq {
                        let kv = &k_all[kj * h + ho..kj * h + ho + self.head_dim];
                        let mut dot = 0.0f32;
                        for d in 0..self.head_dim {
                            dot += qv[d] * kv[d];
                        }
                        let s = dot * scale;
                        scores[kj] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut denom = 0.0f32;
                    for s in &mut scores[..seq] {
                        *s = (*s - max_s).exp();
                        denom += *s;
                    }
                    let inv = 1.0 / denom;
                    let out_h = &mut attn_concat[qi * h + ho..qi * h + ho + self.head_dim];
                    for vj in 0..seq {
                        let w = scores[vj] * inv;
                        let vv = &v_all[vj * h + ho..vj * h + ho + self.head_dim];
                        for d in 0..self.head_dim {
                            out_h[d] += w * vv[d];
                        }
                    }
                }
            }

            // Attention output projection + residual + post-LayerNorm.
            for pos in 0..seq {
                layer
                    .attn_out
                    .matvec(&attn_concat[pos * h..(pos + 1) * h], &mut proj_buf);
                if let Some(b) = &layer.attn_out_bias {
                    add_bias(&mut proj_buf, b);
                }
                let xr = &mut x[pos * h..(pos + 1) * h];
                for (dst, &p) in xr.iter_mut().zip(proj_buf.iter()) {
                    *dst += p;
                }
                layer.attn_norm.apply_in_place(xr, self.eps);
            }

            // FFN + residual + post-LayerNorm.
            match &layer.ffn {
                EncoderFfn::Gelu {
                    up,
                    up_bias,
                    down,
                    down_bias,
                } => {
                    let mut mid = vec![0.0f32; up.rows];
                    for pos in 0..seq {
                        let xr = &mut x[pos * h..(pos + 1) * h];
                        up.matvec(xr, &mut mid);
                        if let Some(b) = up_bias {
                            add_bias(&mut mid, b);
                        }
                        for v in &mut mid {
                            *v = gelu_exact(*v);
                        }
                        down.matvec(&mid, &mut proj_buf);
                        if let Some(b) = down_bias {
                            add_bias(&mut proj_buf, b);
                        }
                        for (dst, &p) in xr.iter_mut().zip(proj_buf.iter()) {
                            *dst += p;
                        }
                        layer.ffn_norm.apply_in_place(xr, self.eps);
                    }
                }
                EncoderFfn::SwiGlu { gate, up, down } => {
                    let mut g = vec![0.0f32; gate.rows];
                    let mut u = vec![0.0f32; up.rows];
                    for pos in 0..seq {
                        let xr = &mut x[pos * h..(pos + 1) * h];
                        gate.matvec(xr, &mut g);
                        up.matvec(xr, &mut u);
                        for (gv, &uv) in g.iter_mut().zip(u.iter()) {
                            *gv = silu(*gv) * uv;
                        }
                        down.matvec(&g, &mut proj_buf);
                        for (dst, &p) in xr.iter_mut().zip(proj_buf.iter()) {
                            *dst += p;
                        }
                        layer.ffn_norm.apply_in_place(xr, self.eps);
                    }
                }
            }
        }

        // 3. Pooling (Mean or CLS) + optional L2 normalization.
        let mut pooled = vec![0.0f32; h];
        match self.pooling {
            PoolingType::Cls => {
                pooled.copy_from_slice(&x[0..h]);
            }
            PoolingType::Mean => {
                for pos in 0..seq {
                    for d in 0..h {
                        pooled[d] += x[pos * h + d];
                    }
                }
                let inv = 1.0 / seq as f32;
                for v in &mut pooled {
                    *v *= inv;
                }
            }
        }
        if normalize {
            let norm = pooled.iter().map(|&v| v * v).sum::<f32>().sqrt();
            if norm > 0.0 {
                let inv = 1.0 / norm;
                for v in &mut pooled {
                    *v *= inv;
                }
            }
        }
        Ok(pooled)
    }
}

#[inline]
fn add_bias(dst: &mut [f32], bias: &[f32]) {
    for (d, &b) in dst.iter_mut().zip(bias.iter()) {
        *d += b;
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn gelu_exact(x: f32) -> f32 {
    // Tanh-approximated GELU matching PyTorch/GGML (`0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`).
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x)).tanh())
}

fn apply_neox_rope(vec: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, freq_base: f32) {
    let half = head_dim / 2;
    let p = pos as f32;
    for head in 0..n_heads {
        let base = head * head_dim;
        for i in 0..half {
            let theta = p * freq_base.powf(-2.0 * (i as f32) / (head_dim as f32));
            let (sin_t, cos_t) = theta.sin_cos();
            let x0 = vec[base + i];
            let x1 = vec[base + i + half];
            vec[base + i] = x0 * cos_t - x1 * sin_t;
            vec[base + i + half] = x0 * sin_t + x1 * cos_t;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bawley_manifest::gguf::{inspect, Limits};

    fn write_synthetic_encoder(path: &Path, arch: &str, pooling_type: u32) {
        let hidden = 16usize;
        let ffn = 32usize;
        let vocab = 32usize;
        let max_pos = 16usize;
        let n_heads = 2usize;

        let mut kv_bytes = Vec::new();
        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        let push_kv_str = |buf: &mut Vec<u8>, k: &str, v: &str| {
            push_str(buf, k);
            buf.extend_from_slice(&8u32.to_le_bytes());
            push_str(buf, v);
        };
        let push_kv_u32 = |buf: &mut Vec<u8>, k: &str, v: u32| {
            push_str(buf, k);
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        };
        let push_kv_f32 = |buf: &mut Vec<u8>, k: &str, v: f32| {
            push_str(buf, k);
            buf.extend_from_slice(&6u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        };
        let mut kv_count = 0u64;
        push_kv_str(&mut kv_bytes, "general.architecture", arch);
        kv_count += 1;
        push_kv_u32(&mut kv_bytes, &format!("{arch}.block_count"), 1);
        kv_count += 1;
        push_kv_u32(
            &mut kv_bytes,
            &format!("{arch}.context_length"),
            max_pos as u32,
        );
        kv_count += 1;
        push_kv_u32(
            &mut kv_bytes,
            &format!("{arch}.embedding_length"),
            hidden as u32,
        );
        kv_count += 1;
        push_kv_u32(
            &mut kv_bytes,
            &format!("{arch}.attention.head_count"),
            n_heads as u32,
        );
        kv_count += 1;
        push_kv_u32(
            &mut kv_bytes,
            &format!("{arch}.feed_forward_length"),
            ffn as u32,
        );
        kv_count += 1;
        push_kv_f32(
            &mut kv_bytes,
            &format!("{arch}.attention.layer_norm_epsilon"),
            1e-12,
        );
        kv_count += 1;
        push_kv_u32(&mut kv_bytes, &format!("{arch}.pooling_type"), pooling_type);
        kv_count += 1;
        push_kv_str(&mut kv_bytes, "tokenizer.ggml.model", "bert");
        kv_count += 1;
        push_kv_u32(&mut kv_bytes, "tokenizer.ggml.bos_token_id", 1);
        kv_count += 1;
        push_kv_u32(&mut kv_bytes, "tokenizer.ggml.eos_token_id", 2);
        kv_count += 1;
        push_kv_u32(&mut kv_bytes, "tokenizer.ggml.unknown_token_id", 0);
        kv_count += 1;

        // Tokenizer tokens array
        push_str(&mut kv_bytes, "tokenizer.ggml.tokens");
        kv_bytes.extend_from_slice(&9u32.to_le_bytes()); // array
        kv_bytes.extend_from_slice(&8u32.to_le_bytes()); // string
        kv_bytes.extend_from_slice(&(vocab as u64).to_le_bytes());
        let words = [
            "[UNK]", "[CLS]", "[SEP]", "hello", "world", "embed", "##ding", "test", "rust",
        ];
        for i in 0..vocab {
            let s = words
                .get(i)
                .copied()
                .map(|w| w.to_string())
                .unwrap_or_else(|| format!("tok{i}"));
            push_str(&mut kv_bytes, &s);
        }
        kv_count += 1;

        let make_vals = |seed: usize, len: usize| -> Vec<f32> {
            (0..len)
                .map(|i| (((i * 13 + seed * 7 + 3) % 23) as f32 - 11.0) * 0.05)
                .collect()
        };
        let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = vec![
            (
                "token_embd.weight".into(),
                vec![hidden as u64, vocab as u64],
                make_vals(1, hidden * vocab),
            ),
            (
                "token_types.weight".into(),
                vec![hidden as u64, 2],
                make_vals(2, hidden * 2),
            ),
            (
                "token_embd_norm.weight".into(),
                vec![hidden as u64],
                vec![1.0; hidden],
            ),
            (
                "token_embd_norm.bias".into(),
                vec![hidden as u64],
                vec![0.0; hidden],
            ),
            (
                "blk.0.attn_output.weight".into(),
                vec![hidden as u64, hidden as u64],
                make_vals(6, hidden * hidden),
            ),
            (
                "blk.0.attn_output_norm.weight".into(),
                vec![hidden as u64],
                vec![1.0; hidden],
            ),
            (
                "blk.0.attn_output_norm.bias".into(),
                vec![hidden as u64],
                vec![0.0; hidden],
            ),
            (
                "blk.0.layer_output_norm.weight".into(),
                vec![hidden as u64],
                vec![1.0; hidden],
            ),
            (
                "blk.0.layer_output_norm.bias".into(),
                vec![hidden as u64],
                vec![0.0; hidden],
            ),
        ];

        if arch == "bert" {
            tensors.push((
                "position_embd.weight".into(),
                vec![hidden as u64, max_pos as u64],
                make_vals(3, hidden * max_pos),
            ));
            tensors.push((
                "blk.0.attn_q.weight".into(),
                vec![hidden as u64, hidden as u64],
                make_vals(4, hidden * hidden),
            ));
            tensors.push((
                "blk.0.attn_k.weight".into(),
                vec![hidden as u64, hidden as u64],
                make_vals(5, hidden * hidden),
            ));
            tensors.push((
                "blk.0.attn_v.weight".into(),
                vec![hidden as u64, hidden as u64],
                make_vals(7, hidden * hidden),
            ));
            tensors.push((
                "blk.0.ffn_up.weight".into(),
                vec![hidden as u64, ffn as u64],
                make_vals(8, hidden * ffn),
            ));
            tensors.push((
                "blk.0.ffn_down.weight".into(),
                vec![ffn as u64, hidden as u64],
                make_vals(9, ffn * hidden),
            ));
        } else {
            // nomic-bert: fused QKV + SwiGLU
            tensors.push((
                "blk.0.attn_qkv.weight".into(),
                vec![hidden as u64, (3 * hidden) as u64],
                make_vals(4, hidden * 3 * hidden),
            ));
            tensors.push((
                "blk.0.ffn_gate.weight".into(),
                vec![hidden as u64, ffn as u64],
                make_vals(8, hidden * ffn),
            ));
            tensors.push((
                "blk.0.ffn_up.weight".into(),
                vec![hidden as u64, ffn as u64],
                make_vals(9, hidden * ffn),
            ));
            tensors.push((
                "blk.0.ffn_down.weight".into(),
                vec![ffn as u64, hidden as u64],
                make_vals(10, ffn * hidden),
            ));
        }

        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&kv_count.to_le_bytes());
        out.extend_from_slice(&kv_bytes);

        let mut data_section = Vec::new();
        for (name, dims, vals) in &tensors {
            while data_section.len() % 32 != 0 {
                data_section.push(0);
            }
            let offset = data_section.len() as u64;
            push_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&0u32.to_le_bytes()); // F32
            out.extend_from_slice(&offset.to_le_bytes());
            for &v in vals {
                data_section.extend_from_slice(&v.to_le_bytes());
            }
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        out.extend_from_slice(&data_section);
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn bert_and_nomic_bert_encoders_are_bidirectional_and_normalized() {
        let dir = tempfile::tempdir().unwrap();
        for (arch, pooling) in [("bert", 2u32), ("nomic-bert", 1u32)] {
            let p = dir.path().join(format!("{arch}.gguf"));
            write_synthetic_encoder(&p, arch, pooling);
            let insp = inspect(&p, &Limits::default()).unwrap();
            let enc = BidirectionalEncoder::load(&insp, &p, 16).unwrap();

            // Verify bidirectional attention: changing the trailing token MUST
            // change even CLS (position 0) embeddings (impossible under causal masking).
            let e1 = enc.embed_tokens(&[1, 3, 4, 2], true).unwrap();
            let e2 = enc.embed_tokens(&[1, 3, 5, 2], true).unwrap();
            assert_eq!(e1.len(), 16);
            let norm1: f32 = e1.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!(
                (norm1 - 1.0).abs() < 1e-5,
                "{arch}: expected unit L2 norm, got {norm1}"
            );
            assert_ne!(
                e1, e2,
                "{arch}: bidirectional encoder must reflect trailing token in pooled output"
            );

            // WordPiece tokenizer round-trip on the synthetic bert vocab.
            let tok = crate::tokenizer::Tokenizer::from_gguf(&insp).unwrap();
            assert_eq!(tok.model, crate::tokenizer::TokenizerModel::WordPiece);
            assert!(tok.encode_is_exact());
            let ids = tok.encode("Hello embedding!", true).unwrap();
            // [CLS]=1, "hello"=3, "embed"=5, "##ding"=6, "!"->[UNK]=0, [SEP]=2
            assert_eq!(ids, vec![1, 3, 5, 6, 0, 2]);
        }
    }
}
