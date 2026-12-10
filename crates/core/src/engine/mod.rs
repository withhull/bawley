//! The unified layer engine (ADR-011).
//!
//! Adapters resolve an artifact into a typed [`ModelGraph`]; the engine
//! executes any graph from shared blocks (attention variants, Gated
//! DeltaNet, SwiGLU, RMSNorm). Model math lives only in those blocks; the
//! engine owns command buffers, chunked prefill, sessions, preflight
//! planning and profiling. Weights are reached only through
//! [`WeightSource`], the seam where Phase 2 streaming plugs in.

pub mod adapters;
pub mod graph;
pub mod metal;
pub mod prefix_disk;
pub mod qwen4;

pub use graph::{
    AttentionSpec, FfnSpec, GatedDeltaNetSpec, LayerSpec, MixerSpec, ModelGraph, MtpSpec, Tensor,
};

use bawley_manifest::error::{BawleyError, ErrorCode, Result};

/// Read access to an artifact's tensors by inspection index. Blocks see
/// weights only through this trait.
pub trait WeightSource {
    fn tensor_type_id(&self, tensor_index: usize) -> Result<u32>;
    /// `(in_dim, out_dim)` in GGUF order (`out_dim` 1 for vectors).
    fn tensor_dims(&self, tensor_index: usize) -> Result<(u64, u64)>;
    /// Third dimension for stacked 3-D tensors (`1` for 1-D/2-D, `expert_count`
    /// for MoE expert weight stacks `[in_dim, out_dim, expert_count]`).
    fn tensor_slices(&self, _tensor_index: usize) -> Result<u64> {
        Ok(1)
    }
    fn tensor_bytes(&self, tensor_index: usize) -> Result<u64>;
    /// Fill `dst` with `dst.len()` bytes of the tensor from `offset`
    /// (bounded staging; the caller sizes `dst`).
    fn read_tensor_into(&self, tensor_index: usize, offset: u64, dst: &mut [u8]) -> Result<()>;
    /// A whole small vector, dequantized to f32 (norms, gates, kernels).
    fn read_vector(&self, tensor_index: usize) -> Result<Vec<f32>>;
}

/// Any GGUF artifact's tensors over opened, verified file handle(s):
/// geometry from the inspection plus bounded positional reads. Supports both
/// single-file and multi-shard (`-00001-of-0000N.gguf`) GGUFs. Family
/// independent (adapters bind tensors by index).
pub struct GgufWeights {
    files: Vec<std::fs::File>,
    meta: Vec<crate::qwen35_forward::TensorMeta>,
}

impl GgufWeights {
    /// Build over an opened handle from an inspection of exactly these
    /// bytes (the executor checks the inspection's hashes against the
    /// import record and verifies the handle's content digest first).
    pub fn with_inspection(
        file: &std::fs::File,
        insp: &bawley_manifest::gguf::GgufInspection,
    ) -> Result<Self> {
        let mut files = Vec::with_capacity(insp.shard_paths.len().max(1));
        files.push(file.try_clone().map_err(|e| {
            BawleyError::new(
                ErrorCode::StorageLost,
                format!("cannot clone the verified artifact handle: {e}"),
            )
        })?);
        for shard_path in insp.shard_paths.iter().skip(1) {
            let f = std::fs::File::open(shard_path).map_err(|e| {
                BawleyError::new(
                    ErrorCode::StorageLost,
                    format!("cannot open GGUF shard {shard_path}: {e}"),
                )
            })?;
            files.push(f);
        }
        Ok(Self {
            files,
            meta: crate::qwen35_forward::build_tensor_meta(insp)?,
        })
    }

    fn meta_of(&self, tensor_index: usize) -> Result<&crate::qwen35_forward::TensorMeta> {
        self.meta.get(tensor_index).ok_or_else(|| {
            BawleyError::new(
                ErrorCode::Internal,
                format!("tensor index {tensor_index} is outside the inspected range"),
            )
        })
    }
}

impl WeightSource for GgufWeights {
    fn tensor_type_id(&self, tensor_index: usize) -> Result<u32> {
        Ok(self.meta_of(tensor_index)?.type_id)
    }

    fn tensor_dims(&self, tensor_index: usize) -> Result<(u64, u64)> {
        let m = self.meta_of(tensor_index)?;
        Ok((m.in_dim, m.out_dim))
    }

    fn tensor_slices(&self, tensor_index: usize) -> Result<u64> {
        Ok(self.meta_of(tensor_index)?.slice_count)
    }

    fn tensor_bytes(&self, tensor_index: usize) -> Result<u64> {
        Ok(self.meta_of(tensor_index)?.byte_size)
    }

    fn read_tensor_into(&self, tensor_index: usize, offset: u64, dst: &mut [u8]) -> Result<()> {
        use std::os::unix::fs::FileExt;
        let m = *self.meta_of(tensor_index)?;
        if offset + dst.len() as u64 > m.byte_size {
            return Err(BawleyError::new(
                ErrorCode::Internal,
                format!("tensor {tensor_index} read past its {} bytes", m.byte_size),
            ));
        }
        let file = self.files.get(m.shard_index).ok_or_else(|| {
            BawleyError::new(
                ErrorCode::Internal,
                format!(
                    "tensor {tensor_index} references missing shard {}",
                    m.shard_index
                ),
            )
        })?;
        let mut done = 0usize;
        while done < dst.len() {
            let n = file
                .read_at(&mut dst[done..], m.offset + offset + done as u64)
                .map_err(|e| {
                    BawleyError::new(ErrorCode::StorageLost, format!("artifact read failed: {e}"))
                })?;
            if n == 0 {
                return Err(BawleyError::new(
                    ErrorCode::StorageLost,
                    "artifact ended early while reading a tensor",
                ));
            }
            done += n;
        }
        Ok(())
    }

    fn read_vector(&self, tensor_index: usize) -> Result<Vec<f32>> {
        let m = *self.meta_of(tensor_index)?;
        let mut bytes = vec![0u8; m.byte_size as usize];
        self.read_tensor_into(tensor_index, 0, &mut bytes)?;
        let mut out = Vec::new();
        crate::tensor::dequant_into(m.type_id, &bytes, &mut out)?;
        Ok(out)
    }
}

impl<T: crate::qwen35_forward::TensorSource + ?Sized> WeightSource for T {
    fn tensor_type_id(&self, tensor_index: usize) -> Result<u32> {
        crate::qwen35_forward::TensorSource::tensor_type_id(self, tensor_index)
    }

    fn tensor_dims(&self, tensor_index: usize) -> Result<(u64, u64)> {
        crate::qwen35_forward::TensorSource::tensor_dims(self, tensor_index)
    }

    fn tensor_bytes(&self, tensor_index: usize) -> Result<u64> {
        crate::qwen35_forward::TensorSource::tensor_bytes(self, tensor_index)
    }

    fn read_tensor_into(&self, tensor_index: usize, offset: u64, dst: &mut [u8]) -> Result<()> {
        crate::qwen35_forward::TensorSource::read_tensor_into(self, tensor_index, offset, dst)
    }

    fn read_vector(&self, tensor_index: usize) -> Result<Vec<f32>> {
        crate::qwen35_forward::TensorSource::read_vector(self, tensor_index)
    }
}

#[cfg(test)]
mod multi_shard_tests {
    use super::*;

    fn write_min_gguf_shard(
        path: &std::path::Path,
        split_no: u16,
        split_count: u16,
        total_tensors: u32,
        tensor_name: &str,
        values: &[f32],
    ) {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes()); // tensor_count in this shard
        out.extend_from_slice(&4u64.to_le_bytes()); // kv_count
        let write_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        // general.alignment = 32
        write_str(&mut out, "general.alignment");
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&32u32.to_le_bytes());
        // split.no (u16 -> type 2)
        write_str(&mut out, "split.no");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&split_no.to_le_bytes());
        // split.count (u16 -> type 2)
        write_str(&mut out, "split.count");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&split_count.to_le_bytes());
        // split.tensors.count (u32 -> type 4)
        write_str(&mut out, "split.tensors.count");
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&total_tensors.to_le_bytes());
        // Single F32 1D tensor at offset 0.
        write_str(&mut out, tensor_name);
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(values.len() as u64).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // F32
        out.extend_from_slice(&0u64.to_le_bytes()); // offset 0
                                                    // Align to 32 bytes.
        let rem = out.len() % 32;
        if rem != 0 {
            out.resize(out.len() + (32 - rem), 0);
        }
        for v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(path, &out).unwrap();
    }

    #[test]
    fn multi_shard_gguf_inspects_and_reads_tensors_across_shards() {
        let dir = tempfile::tempdir().unwrap();
        let s1 = dir.path().join("qwen4-00001-of-00002.gguf");
        let s2 = dir.path().join("qwen4-00002-of-00002.gguf");
        let v1 = vec![1.25f32, -2.5, 3.75, 4.0];
        let v2 = vec![-0.5f32, 8.25, -16.0, 32.5];
        write_min_gguf_shard(&s1, 0, 2, 2, "blk.0.attn_norm.weight", &v1);
        write_min_gguf_shard(&s2, 1, 2, 2, "blk.1.attn_norm.weight", &v2);

        // Pointing at shard 2 directly is refused clearly.
        let err = bawley_manifest::gguf::inspect(&s2, &bawley_manifest::gguf::Limits::default())
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::InvalidArtifact);

        // Inspecting shard 1 merges both shards cleanly.
        let insp =
            bawley_manifest::gguf::inspect(&s1, &bawley_manifest::gguf::Limits::default()).unwrap();
        assert_eq!(insp.shard_paths.len(), 2);
        assert_eq!(insp.tensors.len(), 2);
        assert_eq!(insp.tensors[0].shard_index, 0);
        assert_eq!(insp.tensors[1].shard_index, 1);

        let f1 = std::fs::File::open(&s1).unwrap();
        let weights = GgufWeights::with_inspection(&f1, &insp).unwrap();
        assert_eq!(weights.read_vector(0).unwrap(), v1);
        assert_eq!(weights.read_vector(1).unwrap(), v2);
    }
}
