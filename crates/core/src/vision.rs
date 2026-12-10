//! Multimodal vision encoder (`mmproj` GGUF) for Bawley.
//!
//! Loads standard `llama.cpp` `mmproj` GGUF files (`clip.vision.*` metadata +
//! `v.*` ViT vision transformer weights + `mm.*` multimodal projector) used by
//! Gemma 3/4, Qwen2/3.5-VL, and LLaVA/CLIP-ViT multimodal models. Decodes PNG,
//! JPEG, WebP, HEIC, GIF, TIFF, BMP (via Apple ImageIO) and PPM (P6) images,
//! resizes and normalizes to the projector's grid, runs the ViT + multimodal
//! projector, and returns `[n_img_tokens, text_hidden]` embeddings for direct
//! prefill into [`crate::engine::metal::EngineModel::prefill_embeds`].

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use bawley_manifest::error::{BawleyError, ErrorCode, Result};
use bawley_manifest::gguf::{inspect, GgufInspection, Limits};

use crate::tensor;

#[derive(Debug, Clone)]
pub struct RgbImage {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

/// Decode PPM (P6) or any Apple ImageIO-supported format (PNG, JPEG, WebP,
/// BMP, GIF, TIFF, HEIC) into packed 24-bit RGB.
pub fn decode_image(bytes: &[u8]) -> Result<RgbImage> {
    if bytes.starts_with(b"P6") {
        if let Some(img) = decode_ppm_p6(bytes) {
            return Ok(img);
        }
    }
    let (width, height, data) = bawley_metal::decode_image_rgb(bytes)?;
    Ok(RgbImage {
        width,
        height,
        data,
    })
}

fn decode_ppm_p6(bytes: &[u8]) -> Option<RgbImage> {
    let mut i = 2usize;
    let mut header_nums = Vec::with_capacity(3);
    while header_nums.len() < 3 && i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let s = std::str::from_utf8(&bytes[start..i]).ok()?;
        header_nums.push(s.parse::<u32>().ok()?);
    }
    if header_nums.len() != 3 || header_nums[2] != 255 || i >= bytes.len() {
        return None;
    }
    // Single whitespace separator after maxval.
    i += 1;
    let w = header_nums[0];
    let h = header_nums[1];
    let need = (w as usize).checked_mul(h as usize)?.checked_mul(3)?;
    if bytes.len() - i < need {
        return None;
    }
    Some(RgbImage {
        width: w,
        height: h,
        data: bytes[i..i + need].to_vec(),
    })
}

/// Bilinear resize + CLIP channel normalization to `[3, target, target]` CHW f32.
fn preprocess_chw(img: &RgbImage, target: usize, mean: [f32; 3], std: [f32; 3]) -> Vec<f32> {
    let mut out = vec![0.0f32; 3 * target * target];
    let sw = img.width as f32;
    let sh = img.height as f32;
    for y in 0..target {
        let sy = ((y as f32 + 0.5) * sh / target as f32 - 0.5).clamp(0.0, (sh - 1.0).max(0.0));
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(img.height.saturating_sub(1) as usize);
        let fy = sy - y0 as f32;
        for x in 0..target {
            let sx = ((x as f32 + 0.5) * sw / target as f32 - 0.5).clamp(0.0, (sw - 1.0).max(0.0));
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(img.width.saturating_sub(1) as usize);
            let fx = sx - x0 as f32;
            let w = img.width as usize;
            let i00 = (y0 * w + x0) * 3;
            let i10 = (y0 * w + x1) * 3;
            let i01 = (y1 * w + x0) * 3;
            let i11 = (y1 * w + x1) * 3;
            for c in 0..3 {
                let top = img.data[i00 + c] as f32 * (1.0 - fx) + img.data[i10 + c] as f32 * fx;
                let bot = img.data[i01 + c] as f32 * (1.0 - fx) + img.data[i11 + c] as f32 * fx;
                let px = (top * (1.0 - fy) + bot * fy) / 255.0;
                out[c * target * target + y * target + x] = (px - mean[c]) / std[c];
            }
        }
    }
    out
}

#[derive(Debug, Clone)]
struct VMat {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}

impl VMat {
    fn matvec(&self, x: &[f32], out: &mut [f32]) {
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
struct VLayerNorm {
    weight: Vec<f32>,
    bias: Option<Vec<f32>>,
}

impl VLayerNorm {
    fn apply(&self, x: &[f32], out: &mut [f32], eps: f32) {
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
        let inv = 1.0 / (var + eps).sqrt();
        for (i, dst) in out.iter_mut().enumerate() {
            let y = (x[i] - mean) * inv * self.weight[i];
            *dst = match &self.bias {
                Some(b) => y + b[i],
                None => y,
            };
        }
    }
}

struct VitBlock {
    ln1: VLayerNorm,
    q: VMat,
    q_bias: Option<Vec<f32>>,
    k: VMat,
    k_bias: Option<Vec<f32>>,
    v: VMat,
    v_bias: Option<Vec<f32>>,
    attn_out: VMat,
    attn_out_bias: Option<Vec<f32>>,
    ln2: VLayerNorm,
    ffn_up: VMat,
    ffn_up_bias: Option<Vec<f32>>,
    ffn_down: VMat,
    ffn_down_bias: Option<Vec<f32>>,
}

enum Projector {
    Linear {
        w: VMat,
        b: Option<Vec<f32>>,
    },
    Mlp {
        w0: VMat,
        b0: Option<Vec<f32>>,
        w2: VMat,
        b2: Option<Vec<f32>>,
    },
}

pub struct VisionEncoder {
    image_size: usize,
    patch_size: usize,
    hidden: usize,
    n_heads: usize,
    head_dim: usize,
    text_hidden: usize,
    eps: f32,
    use_quick_gelu: bool,
    image_mean: [f32; 3],
    image_std: [f32; 3],
    patch_weight: VMat, // [hidden, 3 * patch_size * patch_size]
    patch_bias: Option<Vec<f32>>,
    class_embd: Option<Vec<f32>>,
    position_embd: Option<VMat>,
    pre_ln: Option<VLayerNorm>,
    blocks: Vec<VitBlock>,
    post_ln: Option<VLayerNorm>,
    projector: Projector,
    weight_bytes: u64,
}

impl VisionEncoder {
    pub fn weight_bytes(&self) -> u64 {
        self.weight_bytes
    }

    pub fn text_hidden(&self) -> usize {
        self.text_hidden
    }

    pub fn image_tokens(&self) -> usize {
        let grid = self.image_size / self.patch_size;
        grid * grid
    }

    pub fn load(mmproj_path: &Path, expected_text_hidden: usize) -> Result<Self> {
        let insp = inspect(mmproj_path, &Limits::default())?;
        Self::from_inspection(&insp, mmproj_path, expected_text_hidden)
    }

    fn from_inspection(
        insp: &GgufInspection,
        path: &Path,
        expected_text_hidden: usize,
    ) -> Result<Self> {
        let u32_meta = |key: &str| -> Result<usize> {
            insp.get_u64(key).map(|v| v as usize).ok_or_else(|| {
                BawleyError::new(
                    ErrorCode::InvalidArtifact,
                    format!("mmproj missing required metadata key {key}"),
                )
            })
        };
        let f64_meta = |key: &str| -> Option<f64> { insp.get(key).and_then(|v| v.as_f64()) };
        let find_t = |name: &str| insp.tensors.iter().find(|t| t.name == name);

        let image_size = u32_meta("clip.vision.image_size")?;
        let patch_size = u32_meta("clip.vision.patch_size")?;
        if patch_size == 0 || !image_size.is_multiple_of(patch_size) {
            return Err(BawleyError::new(
                ErrorCode::InvalidArtifact,
                format!(
                    "mmproj image_size {image_size} is not divisible by patch_size {patch_size}"
                ),
            ));
        }
        let hidden = u32_meta("clip.vision.embedding_length")?;
        let n_heads = u32_meta("clip.vision.attention.head_count")?;
        if n_heads == 0 || !hidden.is_multiple_of(n_heads) {
            return Err(BawleyError::new(
                ErrorCode::InvalidArtifact,
                format!("mmproj vision hidden {hidden} not divisible by head_count {n_heads}"),
            ));
        }
        let head_dim = hidden / n_heads;
        let n_layers = u32_meta("clip.vision.block_count")?;
        let eps = f64_meta("clip.vision.attention.layer_norm_epsilon").unwrap_or(1e-6) as f32;
        let use_quick_gelu = insp
            .get("clip.use_gelu")
            .and_then(|v| v.as_bool())
            .map(|g| !g)
            .unwrap_or(false);

        let read_triple = |key: &str, default: [f32; 3]| -> [f32; 3] {
            insp.get(key)
                .and_then(|v| v.as_array())
                .filter(|a| a.len() == 3)
                .map(|a| {
                    [
                        a[0].as_f64().unwrap_or(default[0] as f64) as f32,
                        a[1].as_f64().unwrap_or(default[1] as f64) as f32,
                        a[2].as_f64().unwrap_or(default[2] as f64) as f32,
                    ]
                })
                .unwrap_or(default)
        };
        let image_mean = read_triple(
            "clip.vision.image_mean",
            [0.48145466, 0.4578275, 0.40821073],
        );
        let image_std = read_triple(
            "clip.vision.image_std",
            [0.26862954, 0.261_302_6, 0.275_777_1],
        );

        let mut file = File::open(path)?;
        let mut weight_bytes = 0u64;

        let read_vec =
            |file: &mut File, name: &str, expected: usize, total: &mut u64| -> Result<Vec<f32>> {
                let t = find_t(name).ok_or_else(|| {
                    BawleyError::new(
                        ErrorCode::InvalidArtifact,
                        format!("mmproj missing required tensor {name}"),
                    )
                })?;
                let mut raw = vec![0u8; t.byte_size as usize];
                file.seek(SeekFrom::Start(insp.data_start + t.offset))?;
                file.read_exact(&mut raw)?;
                *total = total.saturating_add(t.byte_size);
                let mut out = Vec::with_capacity(expected);
                tensor::dequant_into(t.type_id, &raw, &mut out)?;
                if out.len() != expected {
                    return Err(BawleyError::new(
                        ErrorCode::InvalidArtifact,
                        format!(
                            "mmproj tensor {name} has {} elems, expected {expected}",
                            out.len()
                        ),
                    ));
                }
                Ok(out)
            };

        let read_opt_vec = |file: &mut File,
                            name: &str,
                            expected: usize,
                            total: &mut u64|
         -> Result<Option<Vec<f32>>> {
            if find_t(name).is_none() {
                return Ok(None);
            }
            read_vec(file, name, expected, total).map(Some)
        };

        let read_mat = |file: &mut File, name: &str, total: &mut u64| -> Result<VMat> {
            let t = find_t(name).ok_or_else(|| {
                BawleyError::new(
                    ErrorCode::InvalidArtifact,
                    format!("mmproj missing required matrix {name}"),
                )
            })?;
            let elems: u64 = t.dims.iter().product();
            let (cols, rows) = if t.dims.len() == 2 {
                (t.dims[0] as usize, t.dims[1] as usize)
            } else if t.dims.len() == 4 {
                // Conv2D patch_embd [patch_w, patch_h, 3, hidden] -> [3*patch*patch, hidden]
                let c = (t.dims[0] * t.dims[1] * t.dims[2]) as usize;
                (c, t.dims[3] as usize)
            } else {
                return Err(BawleyError::new(
                    ErrorCode::InvalidArtifact,
                    format!("mmproj matrix {name} has unsupported dims {:?}", t.dims),
                ));
            };
            let mut raw = vec![0u8; t.byte_size as usize];
            file.seek(SeekFrom::Start(insp.data_start + t.offset))?;
            file.read_exact(&mut raw)?;
            *total = total.saturating_add(t.byte_size);
            let mut data = Vec::with_capacity(elems as usize);
            tensor::dequant_into(t.type_id, &raw, &mut data)?;
            Ok(VMat { rows, cols, data })
        };

        let patch_weight = read_mat(&mut file, "v.patch_embd.weight", &mut weight_bytes)?;
        let patch_dim = 3 * patch_size * patch_size;
        if patch_weight.rows != hidden || patch_weight.cols != patch_dim {
            return Err(BawleyError::new(
                ErrorCode::InvalidArtifact,
                format!(
                    "v.patch_embd.weight shape ({}, {}) != ({hidden}, {patch_dim})",
                    patch_weight.rows, patch_weight.cols
                ),
            ));
        }
        let patch_bias = read_opt_vec(&mut file, "v.patch_embd.bias", hidden, &mut weight_bytes)?;
        let class_embd = read_opt_vec(&mut file, "v.class_embd", hidden, &mut weight_bytes)?;
        let position_embd = if find_t("v.position_embd.weight").is_some() {
            Some(read_mat(
                &mut file,
                "v.position_embd.weight",
                &mut weight_bytes,
            )?)
        } else {
            None
        };
        let pre_ln = if find_t("v.pre_ln.weight").is_some() {
            Some(VLayerNorm {
                weight: read_vec(&mut file, "v.pre_ln.weight", hidden, &mut weight_bytes)?,
                bias: read_opt_vec(&mut file, "v.pre_ln.bias", hidden, &mut weight_bytes)?,
            })
        } else {
            None
        };

        let mut blocks = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let p = format!("v.blk.{l}");
            let ln1 = VLayerNorm {
                weight: read_vec(
                    &mut file,
                    &format!("{p}.ln1.weight"),
                    hidden,
                    &mut weight_bytes,
                )?,
                bias: read_opt_vec(
                    &mut file,
                    &format!("{p}.ln1.bias"),
                    hidden,
                    &mut weight_bytes,
                )?,
            };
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
            let attn_out = read_mat(
                &mut file,
                &format!("{p}.attn_out.weight"),
                &mut weight_bytes,
            )?;
            let attn_out_bias = read_opt_vec(
                &mut file,
                &format!("{p}.attn_out.bias"),
                attn_out.rows,
                &mut weight_bytes,
            )?;
            let ln2 = VLayerNorm {
                weight: read_vec(
                    &mut file,
                    &format!("{p}.ln2.weight"),
                    hidden,
                    &mut weight_bytes,
                )?,
                bias: read_opt_vec(
                    &mut file,
                    &format!("{p}.ln2.bias"),
                    hidden,
                    &mut weight_bytes,
                )?,
            };
            let ffn_up = read_mat(&mut file, &format!("{p}.ffn_up.weight"), &mut weight_bytes)?;
            let ffn_up_bias = read_opt_vec(
                &mut file,
                &format!("{p}.ffn_up.bias"),
                ffn_up.rows,
                &mut weight_bytes,
            )?;
            let ffn_down = read_mat(
                &mut file,
                &format!("{p}.ffn_down.weight"),
                &mut weight_bytes,
            )?;
            let ffn_down_bias = read_opt_vec(
                &mut file,
                &format!("{p}.ffn_down.bias"),
                ffn_down.rows,
                &mut weight_bytes,
            )?;
            blocks.push(VitBlock {
                ln1,
                q,
                q_bias,
                k,
                k_bias,
                v,
                v_bias,
                attn_out,
                attn_out_bias,
                ln2,
                ffn_up,
                ffn_up_bias,
                ffn_down,
                ffn_down_bias,
            });
        }

        let post_ln = if find_t("v.post_ln.weight").is_some() {
            Some(VLayerNorm {
                weight: read_vec(&mut file, "v.post_ln.weight", hidden, &mut weight_bytes)?,
                bias: read_opt_vec(&mut file, "v.post_ln.bias", hidden, &mut weight_bytes)?,
            })
        } else {
            None
        };

        let (projector, text_hidden) = if find_t("mm.2.weight").is_some() {
            let w0 = read_mat(&mut file, "mm.0.weight", &mut weight_bytes)?;
            let b0 = read_opt_vec(&mut file, "mm.0.bias", w0.rows, &mut weight_bytes)?;
            let w2 = read_mat(&mut file, "mm.2.weight", &mut weight_bytes)?;
            let b2 = read_opt_vec(&mut file, "mm.2.bias", w2.rows, &mut weight_bytes)?;
            let out_dim = w2.rows;
            (Projector::Mlp { w0, b0, w2, b2 }, out_dim)
        } else if find_t("mm.0.weight").is_some() {
            let w = read_mat(&mut file, "mm.0.weight", &mut weight_bytes)?;
            let b = read_opt_vec(&mut file, "mm.0.bias", w.rows, &mut weight_bytes)?;
            let out_dim = w.rows;
            (Projector::Linear { w, b }, out_dim)
        } else if find_t("mm.input_projection.weight").is_some() {
            let w = read_mat(&mut file, "mm.input_projection.weight", &mut weight_bytes)?;
            let out_dim = w.rows;
            (Projector::Linear { w, b: None }, out_dim)
        } else {
            return Err(BawleyError::new(
                ErrorCode::UnsupportedArchitecture,
                "mmproj contains no recognized multimodal projector (expected mm.0/mm.2 or mm.input_projection)",
            ));
        };

        if text_hidden != expected_text_hidden {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                format!(
                    "mmproj projector output dim ({text_hidden}) does not match target model hidden size ({expected_text_hidden})"
                ),
            )
            .with_action("Use the mmproj GGUF built for this exact model family and size."));
        }

        Ok(Self {
            image_size,
            patch_size,
            hidden,
            n_heads,
            head_dim,
            text_hidden,
            eps,
            use_quick_gelu,
            image_mean,
            image_std,
            patch_weight,
            patch_bias,
            class_embd,
            position_embd,
            pre_ln,
            blocks,
            post_ln,
            projector,
            weight_bytes,
        })
    }

    /// Encode raw image bytes into `(n_tokens, flat_embeds)` where
    /// `flat_embeds.len() == n_tokens * text_hidden`.
    pub fn encode_image(&self, raw_bytes: &[u8]) -> Result<(usize, Vec<f32>)> {
        let img = decode_image(raw_bytes)?;
        let chw = preprocess_chw(&img, self.image_size, self.image_mean, self.image_std);
        let grid = self.image_size / self.patch_size;
        let n_patches = grid * grid;
        let has_cls = self.class_embd.is_some();
        let seq = n_patches + usize::from(has_cls);
        let h = self.hidden;
        let ps = self.patch_size;
        let patch_dim = 3 * ps * ps;

        let mut x = vec![0.0f32; seq * h];
        let mut patch_vec = vec![0.0f32; patch_dim];
        let patch_start = usize::from(has_cls);
        if let Some(cls) = &self.class_embd {
            x[0..h].copy_from_slice(cls);
        }
        for py in 0..grid {
            for px in 0..grid {
                let mut k = 0usize;
                for c in 0..3 {
                    let plane = c * self.image_size * self.image_size;
                    for dy in 0..ps {
                        let row_off = plane + (py * ps + dy) * self.image_size + px * ps;
                        for dx in 0..ps {
                            patch_vec[k] = chw[row_off + dx];
                            k += 1;
                        }
                    }
                }
                let tok = patch_start + py * grid + px;
                let dst = &mut x[tok * h..(tok + 1) * h];
                self.patch_weight.matvec(&patch_vec, dst);
                if let Some(b) = &self.patch_bias {
                    v_add_bias(dst, b);
                }
            }
        }

        // Positional embeddings + optional pre-LN.
        if let Some(pos_emb) = &self.position_embd {
            let n_pos = seq.min(pos_emb.rows);
            for t in 0..n_pos {
                let dst = &mut x[t * h..(t + 1) * h];
                let pe = &pos_emb.data[t * h..(t + 1) * h];
                v_add_bias(dst, pe);
            }
        }
        if let Some(ln) = &self.pre_ln {
            let mut tmp = vec![0.0f32; h];
            for t in 0..seq {
                let row = &mut x[t * h..(t + 1) * h];
                ln.apply(row, &mut tmp, self.eps);
                row.copy_from_slice(&tmp);
            }
        }

        // ViT blocks (pre-LayerNorm, bidirectional MHA, GELU/QuickGELU MLP).
        let mut norm_buf = vec![0.0f32; seq * h];
        let mut q_all = vec![0.0f32; seq * h];
        let mut k_all = vec![0.0f32; seq * h];
        let mut v_all = vec![0.0f32; seq * h];
        let mut attn_concat = vec![0.0f32; seq * h];
        let mut proj = vec![0.0f32; h];
        let mut scores = vec![0.0f32; seq];
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();

        for blk in &self.blocks {
            for t in 0..seq {
                blk.ln1.apply(
                    &x[t * h..(t + 1) * h],
                    &mut norm_buf[t * h..(t + 1) * h],
                    self.eps,
                );
                let nr = &norm_buf[t * h..(t + 1) * h];
                let qr = &mut q_all[t * h..(t + 1) * h];
                let kr = &mut k_all[t * h..(t + 1) * h];
                let vr = &mut v_all[t * h..(t + 1) * h];
                blk.q.matvec(nr, qr);
                blk.k.matvec(nr, kr);
                blk.v.matvec(nr, vr);
                if let Some(b) = &blk.q_bias {
                    v_add_bias(qr, b);
                }
                if let Some(b) = &blk.k_bias {
                    v_add_bias(kr, b);
                }
                if let Some(b) = &blk.v_bias {
                    v_add_bias(vr, b);
                }
            }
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
            for t in 0..seq {
                blk.attn_out
                    .matvec(&attn_concat[t * h..(t + 1) * h], &mut proj);
                if let Some(b) = &blk.attn_out_bias {
                    v_add_bias(&mut proj, b);
                }
                v_add_bias(&mut x[t * h..(t + 1) * h], &proj);
            }
            let mut mid = vec![0.0f32; blk.ffn_up.rows];
            for t in 0..seq {
                blk.ln2.apply(
                    &x[t * h..(t + 1) * h],
                    &mut norm_buf[t * h..(t + 1) * h],
                    self.eps,
                );
                blk.ffn_up.matvec(&norm_buf[t * h..(t + 1) * h], &mut mid);
                if let Some(b) = &blk.ffn_up_bias {
                    v_add_bias(&mut mid, b);
                }
                for v in &mut mid {
                    *v = if self.use_quick_gelu {
                        *v / (1.0 + (-1.702 * *v).exp())
                    } else {
                        0.5 * *v * (1.0 + (0.797_884_6 * (*v + 0.044_715 * *v * *v * *v)).tanh())
                    };
                }
                blk.ffn_down.matvec(&mid, &mut proj);
                if let Some(b) = &blk.ffn_down_bias {
                    v_add_bias(&mut proj, b);
                }
                v_add_bias(&mut x[t * h..(t + 1) * h], &proj);
            }
        }

        if let Some(ln) = &self.post_ln {
            let mut tmp = vec![0.0f32; h];
            for t in 0..seq {
                let row = &mut x[t * h..(t + 1) * h];
                ln.apply(row, &mut tmp, self.eps);
                row.copy_from_slice(&tmp);
            }
        }

        // Drop CLS token (standard LLaVA/CLIP projection operates on patch tokens) and project to text_hidden.
        let mut projected = vec![0.0f32; n_patches * self.text_hidden];
        match &self.projector {
            Projector::Linear { w, b } => {
                for p in 0..n_patches {
                    let src = &x[(patch_start + p) * h..(patch_start + p + 1) * h];
                    let dst = &mut projected[p * self.text_hidden..(p + 1) * self.text_hidden];
                    w.matvec(src, dst);
                    if let Some(bias) = b {
                        v_add_bias(dst, bias);
                    }
                }
            }
            Projector::Mlp { w0, b0, w2, b2 } => {
                let mut mid = vec![0.0f32; w0.rows];
                for p in 0..n_patches {
                    let src = &x[(patch_start + p) * h..(patch_start + p + 1) * h];
                    let dst = &mut projected[p * self.text_hidden..(p + 1) * self.text_hidden];
                    w0.matvec(src, &mut mid);
                    if let Some(bias) = b0 {
                        v_add_bias(&mut mid, bias);
                    }
                    for v in &mut mid {
                        *v = 0.5
                            * *v
                            * (1.0 + (0.797_884_6 * (*v + 0.044_715 * *v * *v * *v)).tanh());
                    }
                    w2.matvec(&mid, dst);
                    if let Some(bias) = b2 {
                        v_add_bias(dst, bias);
                    }
                }
            }
        }
        Ok((n_patches, projected))
    }
}

#[inline]
fn v_add_bias(dst: &mut [f32], bias: &[f32]) {
    for (d, &b) in dst.iter_mut().zip(bias.iter()) {
        *d += b;
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn write_synthetic_mmproj(path: &Path, text_hidden: usize) {
        let img_size = 8usize;
        let patch_size = 4usize; // 2x2 = 4 image tokens
        let v_hidden = 16usize;
        let v_ffn = 32usize;
        let n_heads = 2usize;

        let mut kv = Vec::new();
        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        let push_u32 = |buf: &mut Vec<u8>, k: &str, v: u32| {
            push_str(buf, k);
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        };
        let push_f32 = |buf: &mut Vec<u8>, k: &str, v: f32| {
            push_str(buf, k);
            buf.extend_from_slice(&6u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        };
        let push_s = |buf: &mut Vec<u8>, k: &str, v: &str| {
            push_str(buf, k);
            buf.extend_from_slice(&8u32.to_le_bytes());
            push_str(buf, v);
        };
        push_s(&mut kv, "general.architecture", "clip");
        push_u32(&mut kv, "clip.vision.image_size", img_size as u32);
        push_u32(&mut kv, "clip.vision.patch_size", patch_size as u32);
        push_u32(&mut kv, "clip.vision.embedding_length", v_hidden as u32);
        push_u32(&mut kv, "clip.vision.feed_forward_length", v_ffn as u32);
        push_u32(&mut kv, "clip.vision.attention.head_count", n_heads as u32);
        push_u32(&mut kv, "clip.vision.block_count", 1);
        push_f32(&mut kv, "clip.vision.attention.layer_norm_epsilon", 1e-6);
        let kv_count = 8u64;

        let vals = |seed: usize, len: usize| -> Vec<f32> {
            (0..len)
                .map(|i| (((i * 11 + seed * 7 + 5) % 19) as f32 - 9.0) * 0.04)
                .collect()
        };
        let patch_dim = 3 * patch_size * patch_size;
        let tensors: Vec<(&str, Vec<u64>, Vec<f32>)> = vec![
            (
                "v.patch_embd.weight",
                vec![patch_size as u64, patch_size as u64, 3, v_hidden as u64],
                vals(1, patch_dim * v_hidden),
            ),
            ("v.class_embd", vec![v_hidden as u64], vals(2, v_hidden)),
            (
                "v.position_embd.weight",
                vec![v_hidden as u64, 5],
                vals(3, v_hidden * 5),
            ),
            (
                "v.blk.0.ln1.weight",
                vec![v_hidden as u64],
                vec![1.0; v_hidden],
            ),
            (
                "v.blk.0.attn_q.weight",
                vec![v_hidden as u64, v_hidden as u64],
                vals(4, v_hidden * v_hidden),
            ),
            (
                "v.blk.0.attn_k.weight",
                vec![v_hidden as u64, v_hidden as u64],
                vals(5, v_hidden * v_hidden),
            ),
            (
                "v.blk.0.attn_v.weight",
                vec![v_hidden as u64, v_hidden as u64],
                vals(6, v_hidden * v_hidden),
            ),
            (
                "v.blk.0.attn_out.weight",
                vec![v_hidden as u64, v_hidden as u64],
                vals(7, v_hidden * v_hidden),
            ),
            (
                "v.blk.0.ln2.weight",
                vec![v_hidden as u64],
                vec![1.0; v_hidden],
            ),
            (
                "v.blk.0.ffn_up.weight",
                vec![v_hidden as u64, v_ffn as u64],
                vals(8, v_hidden * v_ffn),
            ),
            (
                "v.blk.0.ffn_down.weight",
                vec![v_ffn as u64, v_hidden as u64],
                vals(9, v_ffn * v_hidden),
            ),
            (
                "v.post_ln.weight",
                vec![v_hidden as u64],
                vec![1.0; v_hidden],
            ),
            (
                "mm.0.weight",
                vec![v_hidden as u64, text_hidden as u64],
                vals(10, v_hidden * text_hidden),
            ),
            (
                "mm.2.weight",
                vec![text_hidden as u64, text_hidden as u64],
                vals(11, text_hidden * text_hidden),
            ),
        ];

        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&kv_count.to_le_bytes());
        out.extend_from_slice(&kv);
        let mut data = Vec::new();
        for (name, dims, v) in &tensors {
            while data.len() % 32 != 0 {
                data.push(0);
            }
            let off = data.len() as u64;
            push_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&off.to_le_bytes());
            for &f in v {
                data.extend_from_slice(&f.to_le_bytes());
            }
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        out.extend_from_slice(&data);
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn vision_encoder_encodes_ppm_and_validates_hidden_dim() {
        let dir = tempfile::tempdir().unwrap();
        let mmproj = dir.path().join("mmproj.gguf");
        write_synthetic_mmproj(&mmproj, 64);

        // Wrong target hidden fails closed.
        assert!(VisionEncoder::load(&mmproj, 32).is_err());

        let enc = VisionEncoder::load(&mmproj, 64).unwrap();
        assert_eq!(enc.image_tokens(), 4);

        // Two distinct PPM images produce distinct finite [4, 64] vision embeddings.
        let mut ppm1 = b"P6\n4 4\n255\n".to_vec();
        ppm1.extend((0..4 * 4 * 3).map(|i| (i * 5) as u8));
        let mut ppm2 = b"P6\n4 4\n255\n".to_vec();
        ppm2.extend((0..4 * 4 * 3).map(|i| (255 - i * 3) as u8));

        let (n1, e1) = enc.encode_image(&ppm1).unwrap();
        let (n2, e2) = enc.encode_image(&ppm2).unwrap();
        assert_eq!(n1, 4);
        assert_eq!(n2, 4);
        assert_eq!(e1.len(), 4 * 64);
        assert!(e1.iter().all(|v| v.is_finite()));
        assert_ne!(
            e1, e2,
            "different images must produce different vision embeddings"
        );
    }
}
