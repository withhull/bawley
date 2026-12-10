//! BawleyCore Metal path: typed Rust handles over the narrow BawleyCore–Metal C
//! ABI (ADR-007).
//!
//! One `MetalContext` owns one device, one command queue, and the compiled
//! pipeline states for the operations implemented so far (Q8_0 packed
//! matrix-vector decode plus F16/F32 utility operations). Buffers are RAII
//! handles: they hold the context alive, release through the ABI on drop,
//! and the context reports live allocated bytes and dispatch completion
//! counts so callers account for real GPU resources instead of assuming
//! them.
//!
//! The MSL kernels are compiled from `native/metal/kernels.metal` at this
//! exact repository revision; correctness is validated against the CPU
//! scalar reference (tolerance-registered — GPU reduction order differs
//! from the CPU sequence) before any tuning.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::sync::{Arc, Mutex};

use bawley_manifest::error::{BawleyError, ErrorCode, Result};

/// The MSL source shipped with this revision, compiled at context creation.
pub const KERNELS_MSL: &str = include_str!("../../../native/metal/kernels.metal");

/// Largest batch [`MetalContext::q8_0_gemm_mma`] accepts
/// (`CH_METAL_GEMM_MMA_MAX_BATCH`); the other GEMMs accept up to
/// [`GEMM_MAX_BATCH`].
pub const GEMM_MMA_MAX_BATCH: u32 = 512;
/// Largest batch of the per-row GEMMs (`q8_0_gemm`, `f16_gemm`).
pub const GEMM_MAX_BATCH: u32 = 32;

/// The split-K attention ABI's maximum slice groups per (KV head, row).
/// Partials scratch sizing is `rows * heads * ATTENTION_SK_SLICES *
/// (head_dim + 2)` f32 elements; the dispatch validates against this
/// same constant. The kernels derive each row's ACTIVE slice count from
/// its absolute position (mode-independent, bit-stable across prefill
/// and decode).
pub const ATTENTION_SK_SLICES: u32 = 16;

const ERR_CAP: usize = 512;

#[cfg(target_os = "macos")]
mod imp {
    use super::*;

    #[repr(C)]
    pub struct TmMetalCtx {
        _private: [u8; 0],
    }
    #[repr(C)]
    pub struct TmMetalBuffer {
        _private: [u8; 0],
    }

    /// `ch_metal_qwen35_kv_store_{f16,f32}_chunk`.
    pub type KvChunkFn = unsafe extern "C" fn(
        *mut TmMetalCtx,
        *mut TmMetalBuffer,
        *mut TmMetalBuffer,
        *mut TmMetalBuffer,
        *mut TmMetalBuffer,
        u32,
        u32,
        u32,
        u32,
        u32,
        *mut c_char,
        usize,
    ) -> c_int;
    /// `ch_metal_qwen35_attention_{f16,f32}_chunk`.
    pub type AttnChunkFn = unsafe extern "C" fn(
        *mut TmMetalCtx,
        *mut TmMetalBuffer,
        *mut TmMetalBuffer,
        *mut TmMetalBuffer,
        *mut TmMetalBuffer,
        *mut TmMetalBuffer,
        u32,
        u32,
        u32,
        u32,
        u32,
        f32,
        u32,
        u32,
        *mut c_char,
        usize,
    ) -> c_int;

    pub const CH_METAL_ERR_NO_DEVICE: c_int = -1;
    pub const CH_METAL_ERR_SOURCE: c_int = -2;
    pub const CH_METAL_ERR_ALLOC: c_int = -3;
    pub const CH_METAL_ERR_BOUNDS: c_int = -4;
    pub const CH_METAL_ERR_UNSUPPORTED: c_int = -5;
    pub const CH_METAL_ERR_INTERNAL: c_int = -6;

    extern "C" {
        pub fn ch_metal_available() -> c_int;
        pub fn ch_metal_runtime_info() -> *const c_char;
        pub fn ch_metal_create(
            msl_source: *const c_char,
            err: *mut c_char,
            err_cap: usize,
        ) -> *mut TmMetalCtx;
        pub fn ch_metal_destroy(ctx: *mut TmMetalCtx);
        pub fn ch_metal_buffer_new(
            ctx: *mut TmMetalCtx,
            bytes: usize,
            shared: c_int,
            err: *mut c_char,
            err_cap: usize,
        ) -> *mut TmMetalBuffer;
        pub fn ch_metal_buffer_free(ctx: *mut TmMetalCtx, buffer: *mut TmMetalBuffer);
        pub fn ch_metal_buffer_len(ctx: *const TmMetalCtx, buffer: *const TmMetalBuffer) -> usize;
        pub fn ch_metal_upload(
            ctx: *mut TmMetalCtx,
            dst: *mut TmMetalBuffer,
            off: usize,
            src: *const c_void,
            len: usize,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_buffer_zero(
            ctx: *mut TmMetalCtx,
            buffer: *mut TmMetalBuffer,
            off: usize,
            len: usize,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_download(
            ctx: *mut TmMetalCtx,
            src: *mut TmMetalBuffer,
            off: usize,
            dst: *mut c_void,
            len: usize,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_download_after(
            ctx: *mut TmMetalCtx,
            src: *mut TmMetalBuffer,
            off: usize,
            dst: *mut c_void,
            len: usize,
            completed_target: u64,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_f32_scale(
            ctx: *mut TmMetalCtx,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            factor: f32,
            n: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_f32_axpy(
            ctx: *mut TmMetalCtx,
            a: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            alpha: f32,
            n: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_f32_add_bias(
            ctx: *mut TmMetalCtx,
            y: *mut TmMetalBuffer,
            bias: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_silu_f32(
            ctx: *mut TmMetalCtx,
            x: *mut TmMetalBuffer,
            n: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_grouped_rmsnorm_f32(
            ctx: *mut TmMetalCtx,
            x: *mut TmMetalBuffer,
            weight: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            tokens: u32,
            hc: u32,
            cols: u32,
            eps: f32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_hc_pre_gated_f32(
            ctx: *mut TmMetalCtx,
            xn: *mut TmMetalBuffer,
            gate: *mut TmMetalBuffer,
            mixed: *mut TmMetalBuffer,
            tokens: u32,
            hc: u32,
            hidden: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_hc_post_combine_f32(
            ctx: *mut TmMetalCtx,
            res_hc: *mut TmMetalBuffer,
            block_out: *mut TmMetalBuffer,
            inject: *mut TmMetalBuffer,
            tokens: u32,
            hc: u32,
            hidden: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_cast_f16_f32(
            ctx: *mut TmMetalCtx,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            n: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_cast_f32_f16(
            ctx: *mut TmMetalCtx,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            n: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_q8_0_gemv(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_q4_0_gemv(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_q4_0_row_f32(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            out: *mut TmMetalBuffer,
            row: u32,
            cols: u32,
            out_off: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_q4_0_gemm_mma(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            batch: u32,
            x_off: u32,
            y_off: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_q4_0_gemm_mma_f16op(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            batch: u32,
            x_off: u32,
            y_off: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_q4_0_gemm(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            batch: u32,
            x_off: u32,
            y_off: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_fence(ctx: *mut TmMetalCtx, err: *mut c_char, err_cap: usize) -> c_int;
        pub fn ch_metal_begin_group(
            ctx: *mut TmMetalCtx,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_end_group(ctx: *mut TmMetalCtx, err: *mut c_char, err_cap: usize) -> c_int;
        pub fn ch_metal_abort_group(
            ctx: *mut TmMetalCtx,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_q8_0_row_f32(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            out: *mut TmMetalBuffer,
            row: u32,
            cols: u32,
            out_off: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_f16_gemv(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_f32_gemv(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_rmsnorm_f32(
            ctx: *mut TmMetalCtx,
            x: *mut TmMetalBuffer,
            weight: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            eps: f32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_norm_add_f32(
            ctx: *mut TmMetalCtx,
            x: *mut TmMetalBuffer,
            weight: *mut TmMetalBuffer,
            res: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            eps: f32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_qk_norm_f32(
            ctx: *mut TmMetalCtx,
            q: *mut TmMetalBuffer,
            q_weight: *mut TmMetalBuffer,
            q_out: *mut TmMetalBuffer,
            k: *mut TmMetalBuffer,
            k_weight: *mut TmMetalBuffer,
            k_out: *mut TmMetalBuffer,
            q_rows: u32,
            k_rows: u32,
            cols: u32,
            eps: f32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_f16_row_f32(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            out: *mut TmMetalBuffer,
            row: u32,
            cols: u32,
            out_off: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_silu_mul_f32(
            ctx: *mut TmMetalCtx,
            gate: *mut TmMetalBuffer,
            up: *mut TmMetalBuffer,
            out: *mut TmMetalBuffer,
            n: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_gelu_tanh_mul_f32(
            ctx: *mut TmMetalCtx,
            gate: *mut TmMetalBuffer,
            up: *mut TmMetalBuffer,
            out: *mut TmMetalBuffer,
            n: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_swiglu_oai_mul_f32(
            ctx: *mut TmMetalCtx,
            gate: *mut TmMetalBuffer,
            up: *mut TmMetalBuffer,
            out: *mut TmMetalBuffer,
            n: u32,
            alpha: f32,
            limit: f32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_situ_mul_f32(
            ctx: *mut TmMetalCtx,
            gate: *mut TmMetalBuffer,
            up: *mut TmMetalBuffer,
            out: *mut TmMetalBuffer,
            n: u32,
            beta: f32,
            linear_beta: f32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_swiglu_clamp_mul_f32(
            ctx: *mut TmMetalCtx,
            gate: *mut TmMetalBuffer,
            up: *mut TmMetalBuffer,
            out: *mut TmMetalBuffer,
            n: u32,
            limit: f32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_f32_softcap(
            ctx: *mut TmMetalCtx,
            x: *mut TmMetalBuffer,
            n: u32,
            cap: f32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_attention_sinks_chunk(
            ctx: *mut TmMetalCtx,
            q: *mut TmMetalBuffer,
            k_cache: *mut TmMetalBuffer,
            v_cache: *mut TmMetalBuffer,
            out: *mut TmMetalBuffer,
            scratch: *mut TmMetalBuffer,
            sinks: *mut TmMetalBuffer,
            heads: u32,
            pos0: u32,
            cap: u32,
            head_dim: u32,
            group: u32,
            scale: f32,
            n: u32,
            window: u32,
            kv_fmt: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_q8_0_gemm(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            batch: u32,
            x_off: u32,
            y_off: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_q8_0_gemm_mma(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            batch: u32,
            x_off: u32,
            y_off: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_q8_0_gemm_mma_f16op(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            batch: u32,
            x_off: u32,
            y_off: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_f16_gemm(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            batch: u32,
            x_off: u32,
            y_off: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_f32_gemm(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            batch: u32,
            x_off: u32,
            y_off: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_f32_gemm_mma(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            batch: u32,
            x_off: u32,
            y_off: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_f32_gemm_mma_f16op(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            batch: u32,
            x_off: u32,
            y_off: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        #[allow(clippy::too_many_arguments)]
        pub fn ch_metal_gemv_off(
            ctx: *mut TmMetalCtx,
            type_id: u32,
            w: *mut TmMetalBuffer,
            w_off_bytes: u64,
            x: *mut TmMetalBuffer,
            x_off_bytes: u64,
            y: *mut TmMetalBuffer,
            y_off_bytes: u64,
            rows: u32,
            cols: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        #[allow(clippy::too_many_arguments)]
        pub fn ch_metal_row_f32_type(
            ctx: *mut TmMetalCtx,
            type_id: u32,
            w: *mut TmMetalBuffer,
            out: *mut TmMetalBuffer,
            row: u32,
            cols: u32,
            out_off: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        #[allow(clippy::too_many_arguments)]
        pub fn ch_metal_gemm_type(
            ctx: *mut TmMetalCtx,
            type_id: u32,
            w: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            batch: u32,
            x_off: u32,
            y_off: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        #[allow(clippy::too_many_arguments)]
        pub fn ch_metal_f32_axpy_off(
            ctx: *mut TmMetalCtx,
            a: *mut TmMetalBuffer,
            a_off_bytes: u64,
            y: *mut TmMetalBuffer,
            y_off_bytes: u64,
            alpha: f32,
            n: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_decode_image_rgb(
            data: *const u8,
            len: usize,
            out_w: *mut u32,
            out_h: *mut u32,
            out_rgb: *mut *mut u8,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_free_image_rgb(buf: *mut u8);
        pub fn ch_metal_qwen35_conv_step(
            ctx: *mut TmMetalCtx,
            hist: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            w: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            channels: u32,
            kernel: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_qwen35_conv_shift(
            ctx: *mut TmMetalCtx,
            hist: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            channels: u32,
            kernel: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_qwen35_l2norm_heads(
            ctx: *mut TmMetalCtx,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            eps: f32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        #[allow(clippy::too_many_arguments)]
        pub fn ch_metal_qwen35_beta_decay(
            ctx: *mut TmMetalCtx,
            raw_beta: *mut TmMetalBuffer,
            alpha: *mut TmMetalBuffer,
            dt_bias: *mut TmMetalBuffer,
            ssm_a: *mut TmMetalBuffer,
            beta_out: *mut TmMetalBuffer,
            gate_out: *mut TmMetalBuffer,
            n: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        #[allow(clippy::too_many_arguments)]
        pub fn ch_metal_qwen35_gdn_step(
            ctx: *mut TmMetalCtx,
            q: *mut TmMetalBuffer,
            k: *mut TmMetalBuffer,
            v: *mut TmMetalBuffer,
            gate: *mut TmMetalBuffer,
            beta: *mut TmMetalBuffer,
            state: *mut TmMetalBuffer,
            out: *mut TmMetalBuffer,
            heads: u32,
            k_dim: u32,
            v_dim: u32,
            q_scale: f32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        #[allow(clippy::too_many_arguments)]
        pub fn ch_metal_qwen35_gated_norm(
            ctx: *mut TmMetalCtx,
            o: *mut TmMetalBuffer,
            z: *mut TmMetalBuffer,
            weight: *mut TmMetalBuffer,
            out: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            eps: f32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        #[allow(clippy::too_many_arguments)]
        pub fn ch_metal_qwen35_q_gate_split(
            ctx: *mut TmMetalCtx,
            qg: *mut TmMetalBuffer,
            q_out: *mut TmMetalBuffer,
            gate_out: *mut TmMetalBuffer,
            heads: u32,
            head_dim: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        #[allow(clippy::too_many_arguments)]
        pub fn ch_metal_qwen35_rope_partial(
            ctx: *mut TmMetalCtx,
            q: *mut TmMetalBuffer,
            k: *mut TmMetalBuffer,
            inv_freq: *mut TmMetalBuffer,
            pos: u32,
            n_q_heads: u32,
            n_kv_heads: u32,
            head_dim: u32,
            n_rot: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        #[allow(clippy::too_many_arguments)]
        pub fn ch_metal_qwen35_kv_store_f16(
            ctx: *mut TmMetalCtx,
            k_src: *mut TmMetalBuffer,
            v_src: *mut TmMetalBuffer,
            k_cache: *mut TmMetalBuffer,
            v_cache: *mut TmMetalBuffer,
            pos: u32,
            cap: u32,
            head_dim: u32,
            kv_heads: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        #[allow(clippy::too_many_arguments)]
        pub fn ch_metal_qwen35_attention_f16(
            ctx: *mut TmMetalCtx,
            q: *mut TmMetalBuffer,
            k_cache: *mut TmMetalBuffer,
            v_cache: *mut TmMetalBuffer,
            out: *mut TmMetalBuffer,
            scratch: *mut TmMetalBuffer,
            heads: u32,
            pos: u32,
            cap: u32,
            head_dim: u32,
            group: u32,
            scale: f32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_qwen35_attn_gate(
            ctx: *mut TmMetalCtx,
            attn: *mut TmMetalBuffer,
            gate: *mut TmMetalBuffer,
            n: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_qwen35_silu(
            ctx: *mut TmMetalCtx,
            x: *mut TmMetalBuffer,
            n: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_qwen35_split_qkv(
            ctx: *mut TmMetalCtx,
            y: *mut TmMetalBuffer,
            q: *mut TmMetalBuffer,
            k: *mut TmMetalBuffer,
            v: *mut TmMetalBuffer,
            width: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_committed_dispatches(ctx: *const TmMetalCtx) -> u64;
        pub fn ch_metal_completed_dispatches(ctx: *const TmMetalCtx) -> u64;
        pub fn ch_metal_last_gpu_ms(ctx: *const TmMetalCtx) -> f64;
        pub fn ch_metal_argmax_f32(
            ctx: *mut TmMetalCtx,
            x: *mut TmMetalBuffer,
            n: u32,
            partial: *mut TmMetalBuffer,
            out: *mut TmMetalBuffer,
            out_index: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_qwen35_conv_chunk(
            ctx: *mut TmMetalCtx,
            hist: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            w: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            channels: u32,
            kern: u32,
            n: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_qwen35_split_qkv_chunk(
            ctx: *mut TmMetalCtx,
            y: *mut TmMetalBuffer,
            q: *mut TmMetalBuffer,
            k: *mut TmMetalBuffer,
            v: *mut TmMetalBuffer,
            width: u32,
            n: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_qwen35_beta_decay_chunk(
            ctx: *mut TmMetalCtx,
            raw_beta: *mut TmMetalBuffer,
            alpha: *mut TmMetalBuffer,
            dt_bias: *mut TmMetalBuffer,
            ssm_a: *mut TmMetalBuffer,
            beta_out: *mut TmMetalBuffer,
            gate_out: *mut TmMetalBuffer,
            per: u32,
            n: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_qwen35_gdn_chunk(
            ctx: *mut TmMetalCtx,
            q: *mut TmMetalBuffer,
            k: *mut TmMetalBuffer,
            v: *mut TmMetalBuffer,
            gate: *mut TmMetalBuffer,
            beta: *mut TmMetalBuffer,
            state: *mut TmMetalBuffer,
            out: *mut TmMetalBuffer,
            heads: u32,
            k_dim: u32,
            v_dim: u32,
            q_scale: f32,
            n: u32,
            qk_stride: u32,
            v_stride: u32,
            g_stride: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_qwen35_gdn_chunk_snap(
            ctx: *mut TmMetalCtx,
            q: *mut TmMetalBuffer,
            k: *mut TmMetalBuffer,
            v: *mut TmMetalBuffer,
            gate: *mut TmMetalBuffer,
            beta: *mut TmMetalBuffer,
            state: *mut TmMetalBuffer,
            out: *mut TmMetalBuffer,
            snap: *mut TmMetalBuffer,
            snap_t: u32,
            snap_stride: u32,
            heads: u32,
            k_dim: u32,
            v_dim: u32,
            q_scale: f32,
            n: u32,
            qk_stride: u32,
            v_stride: u32,
            g_stride: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_qwen35_conv_chunk_shift(
            ctx: *mut TmMetalCtx,
            hist: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            channels: u32,
            kern: u32,
            n: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_set_gdn_chunk_generic(ctx: *mut TmMetalCtx, generic: c_int) -> c_int;
        pub fn ch_metal_argmax_f32_off(
            ctx: *mut TmMetalCtx,
            x: *mut TmMetalBuffer,
            x_off: u32,
            n: u32,
            partial: *mut TmMetalBuffer,
            out: *mut TmMetalBuffer,
            out_index: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_qwen35_conv_step_off(
            ctx: *mut TmMetalCtx,
            hist: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            x_off: u32,
            w: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            y_off: u32,
            channels: u32,
            kern: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_qwen35_gdn_step_off(
            ctx: *mut TmMetalCtx,
            q: *mut TmMetalBuffer,
            qk_off: u32,
            k: *mut TmMetalBuffer,
            v: *mut TmMetalBuffer,
            v_off: u32,
            gate: *mut TmMetalBuffer,
            g_off: u32,
            beta: *mut TmMetalBuffer,
            state: *mut TmMetalBuffer,
            out: *mut TmMetalBuffer,
            out_off: u32,
            heads: u32,
            k_dim: u32,
            v_dim: u32,
            q_scale: f32,
            qk_stride: u32,
            v_stride: u32,
            g_stride: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_qwen35_rope_partial_off(
            ctx: *mut TmMetalCtx,
            q: *mut TmMetalBuffer,
            q_off: u32,
            k: *mut TmMetalBuffer,
            k_off: u32,
            inv_freq: *mut TmMetalBuffer,
            pos: u32,
            n_q_heads: u32,
            n_kv_heads: u32,
            head_dim: u32,
            n_rot: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_qwen35_rope_interleaved_off(
            ctx: *mut TmMetalCtx,
            q: *mut TmMetalBuffer,
            q_off: u32,
            k: *mut TmMetalBuffer,
            k_off: u32,
            inv_freq: *mut TmMetalBuffer,
            pos: u32,
            n_q_heads: u32,
            n_kv_heads: u32,
            head_dim: u32,
            n_rot: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_qwen35_kv_store_off(
            ctx: *mut TmMetalCtx,
            k_src: *mut TmMetalBuffer,
            k_off: u32,
            v_src: *mut TmMetalBuffer,
            v_off: u32,
            k_cache: *mut TmMetalBuffer,
            v_cache: *mut TmMetalBuffer,
            pos: u32,
            cap: u32,
            head_dim: u32,
            kv_heads: u32,
            f32_cache: c_int,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_qwen35_attention_off(
            ctx: *mut TmMetalCtx,
            q: *mut TmMetalBuffer,
            q_off: u32,
            k_cache: *mut TmMetalBuffer,
            v_cache: *mut TmMetalBuffer,
            out: *mut TmMetalBuffer,
            out_off: u32,
            scratch: *mut TmMetalBuffer,
            heads: u32,
            pos: u32,
            cap: u32,
            head_dim: u32,
            group: u32,
            scale: f32,
            window: u32,
            f32_cache: c_int,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_qwen35_rope_partial_chunk(
            ctx: *mut TmMetalCtx,
            q: *mut TmMetalBuffer,
            k: *mut TmMetalBuffer,
            inv_freq: *mut TmMetalBuffer,
            pos0: u32,
            n_q_heads: u32,
            n_kv_heads: u32,
            head_dim: u32,
            n_rot: u32,
            n: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_qwen35_rope_interleaved_chunk(
            ctx: *mut TmMetalCtx,
            q: *mut TmMetalBuffer,
            k: *mut TmMetalBuffer,
            inv_freq: *mut TmMetalBuffer,
            pos0: u32,
            n_q_heads: u32,
            n_kv_heads: u32,
            head_dim: u32,
            n_rot: u32,
            n: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_qwen35_kv_store_f16_chunk(
            ctx: *mut TmMetalCtx,
            k_src: *mut TmMetalBuffer,
            v_src: *mut TmMetalBuffer,
            k_cache: *mut TmMetalBuffer,
            v_cache: *mut TmMetalBuffer,
            pos0: u32,
            cap: u32,
            head_dim: u32,
            kv_heads: u32,
            n: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_qwen35_kv_store_f32_chunk(
            ctx: *mut TmMetalCtx,
            k_src: *mut TmMetalBuffer,
            v_src: *mut TmMetalBuffer,
            k_cache: *mut TmMetalBuffer,
            v_cache: *mut TmMetalBuffer,
            pos0: u32,
            cap: u32,
            head_dim: u32,
            kv_heads: u32,
            n: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_qwen35_kv_store_q8_0_chunk(
            ctx: *mut TmMetalCtx,
            k_src: *mut TmMetalBuffer,
            v_src: *mut TmMetalBuffer,
            k_cache: *mut TmMetalBuffer,
            v_cache: *mut TmMetalBuffer,
            pos0: u32,
            cap: u32,
            head_dim: u32,
            kv_heads: u32,
            n: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_qwen35_attention_f32_chunk(
            ctx: *mut TmMetalCtx,
            q: *mut TmMetalBuffer,
            k_cache: *mut TmMetalBuffer,
            v_cache: *mut TmMetalBuffer,
            out: *mut TmMetalBuffer,
            scratch: *mut TmMetalBuffer,
            heads: u32,
            pos0: u32,
            cap: u32,
            head_dim: u32,
            group: u32,
            scale: f32,
            n: u32,
            window: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_qwen35_attention_q8_0_chunk(
            ctx: *mut TmMetalCtx,
            q: *mut TmMetalBuffer,
            k_cache: *mut TmMetalBuffer,
            v_cache: *mut TmMetalBuffer,
            out: *mut TmMetalBuffer,
            scratch: *mut TmMetalBuffer,
            heads: u32,
            pos0: u32,
            cap: u32,
            head_dim: u32,
            group: u32,
            scale: f32,
            n: u32,
            window: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_qwen35_attention_f16_chunk(
            ctx: *mut TmMetalCtx,
            q: *mut TmMetalBuffer,
            k_cache: *mut TmMetalBuffer,
            v_cache: *mut TmMetalBuffer,
            out: *mut TmMetalBuffer,
            scratch: *mut TmMetalBuffer,
            heads: u32,
            pos0: u32,
            cap: u32,
            head_dim: u32,
            group: u32,
            scale: f32,
            n: u32,
            window: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_row_indirect_f32(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            type_id: u32,
            rows: u32,
            cols: u32,
            ids: *mut TmMetalBuffer,
            slot: u32,
            out: *mut TmMetalBuffer,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_copy_f32(
            ctx: *mut TmMetalCtx,
            src: *mut TmMetalBuffer,
            src_off: u32,
            dst: *mut TmMetalBuffer,
            dst_off: u32,
            n: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_gpu_nanos_total(ctx: *const TmMetalCtx) -> u64;
        pub fn ch_metal_profile_set(ctx: *mut TmMetalCtx, enabled: c_int) -> c_int;
        pub fn ch_metal_counter_sampling_supported(ctx: *mut TmMetalCtx) -> c_int;
        pub fn ch_metal_profile_read(
            ctx: *mut TmMetalCtx,
            index: u32,
            name: *mut c_char,
            name_cap: usize,
            nanos: *mut u64,
            count: *mut u64,
        ) -> c_int;
        pub fn ch_metal_allocated_bytes(ctx: *const TmMetalCtx) -> u64;
        pub fn ch_metal_in_flight_bytes(ctx: *const TmMetalCtx) -> u64;
        pub fn ch_metal_q4_1_gemv(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_q4_k_gemv(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_q5_k_gemv(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_q6_k_gemv(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_q4_k_row_f32(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            out: *mut TmMetalBuffer,
            row: u32,
            cols: u32,
            out_off: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_q5_k_row_f32(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            out: *mut TmMetalBuffer,
            row: u32,
            cols: u32,
            out_off: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_q6_k_row_f32(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            out: *mut TmMetalBuffer,
            row: u32,
            cols: u32,
            out_off: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_q4_k_gemm(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            batch: u32,
            x_off: u32,
            y_off: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_q5_k_gemm(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            batch: u32,
            x_off: u32,
            y_off: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_q6_k_gemm(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            batch: u32,
            x_off: u32,
            y_off: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_q4_k_gemm_mma(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            batch: u32,
            x_off: u32,
            y_off: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_q5_k_gemm_mma(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            batch: u32,
            x_off: u32,
            y_off: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_q4_k_gemm_mma_f16op(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            batch: u32,
            x_off: u32,
            y_off: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_q5_k_gemm_mma_f16op(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            batch: u32,
            x_off: u32,
            y_off: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_q6_k_gemm_mma(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            batch: u32,
            x_off: u32,
            y_off: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_q6_k_gemm_mma_f16op(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            batch: u32,
            x_off: u32,
            y_off: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_q4_1_row_f32(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            out: *mut TmMetalBuffer,
            row: u32,
            cols: u32,
            out_off: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_q4_1_gemm_mma(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            batch: u32,
            x_off: u32,
            y_off: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_q4_1_gemm_mma_f16op(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            batch: u32,
            x_off: u32,
            y_off: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
        pub fn ch_metal_q4_1_gemm(
            ctx: *mut TmMetalCtx,
            w: *mut TmMetalBuffer,
            x: *mut TmMetalBuffer,
            y: *mut TmMetalBuffer,
            rows: u32,
            cols: u32,
            batch: u32,
            x_off: u32,
            y_off: u32,
            err: *mut c_char,
            err_cap: usize,
        ) -> c_int;
    }
}

/// Decode PNG, JPEG, WebP, HEIC, GIF, TIFF, or BMP image bytes into packed
/// 24-bit RGB `(width, height, rgb_bytes)` using Apple ImageIO/CoreGraphics.
pub fn decode_image_rgb(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
    if bytes.is_empty() {
        return Err(BawleyError::new(
            ErrorCode::InvalidRequest,
            "image payload is empty",
        ));
    }
    #[cfg(target_os = "macos")]
    {
        let mut w = 0u32;
        let mut h = 0u32;
        let mut ptr: *mut u8 = std::ptr::null_mut();
        let mut err = [0 as c_char; ERR_CAP];
        // SAFETY: `bytes` is a valid slice; `w`, `h`, `ptr`, and `err` are valid writable outputs.
        let code = unsafe {
            imp::ch_metal_decode_image_rgb(
                bytes.as_ptr(),
                bytes.len(),
                &mut w,
                &mut h,
                &mut ptr,
                err.as_mut_ptr(),
                ERR_CAP,
            )
        };
        if code != 0 {
            // SAFETY: `err` is NUL-terminated by `ch_metal_decode_image_rgb`.
            let msg = unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy();
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                format!("image decode failed: {msg}"),
            ));
        }
        let len = (w as usize)
            .checked_mul(h as usize)
            .and_then(|p| p.checked_mul(3))
            .ok_or_else(|| BawleyError::new(ErrorCode::InvalidRequest, "image size overflow"))?;
        // SAFETY: `ptr` was allocated with `len` bytes by `ch_metal_decode_image_rgb` and freed immediately below.
        let rgb = unsafe {
            let slice = std::slice::from_raw_parts(ptr, len);
            let vec = slice.to_vec();
            imp::ch_metal_free_image_rgb(ptr);
            vec
        };
        Ok((w, h, rgb))
    }
    #[cfg(not(target_os = "macos"))]
    {
        Err(BawleyError::new(
            ErrorCode::UnsupportedArchitecture,
            "native ImageIO decoding is only available on macOS",
        ))
    }
}

/// Cheap availability probe: is a Metal device present on this machine?
pub fn probe() -> Probe {
    #[cfg(target_os = "macos")]
    {
        // SAFETY: both calls are side-effect free; the info pointer is a
        // static string owned by the C layer.
        let available = unsafe { imp::ch_metal_available() } == 1;
        let info = unsafe { CStr::from_ptr(imp::ch_metal_runtime_info()) }
            .to_string_lossy()
            .into_owned();
        Probe { available, info }
    }
    #[cfg(not(target_os = "macos"))]
    {
        Probe {
            available: false,
            info: "Metal is only available on macOS".to_string(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Probe {
    pub available: bool,
    pub info: String,
}

struct ContextInner {
    #[cfg(target_os = "macos")]
    raw: *mut imp::TmMetalCtx,
    /// Serializes dispatches: the ABI's `pending` bookkeeping is not
    /// concurrent; the Metal objects themselves are thread-safe.
    lock: Mutex<()>,
}

// SAFETY: the raw context is only touched under `lock` (buffer creation and
// drops take the same lock), and the C layer's completion counters are
// atomics. Ownership can move between threads; concurrent dispatch is
// serialized by the mutex rather than relying on queue thread-safety alone.
unsafe impl Send for ContextInner {}
unsafe impl Sync for ContextInner {}

impl Drop for ContextInner {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        unsafe {
            // SAFETY: created by ch_metal_create; all buffers hold an Arc to
            // this inner and have been dropped before the last reference.
            imp::ch_metal_destroy(self.raw);
        }
    }
}

fn err_text(buf: &[c_char]) -> String {
    let text = unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    if text.is_empty() {
        "unknown error".to_string()
    } else {
        text
    }
}

fn metal_error(code: c_int, text: String, context: &str) -> BawleyError {
    #[cfg(target_os = "macos")]
    let mapped = match code {
        imp::CH_METAL_ERR_NO_DEVICE => ErrorCode::Unavailable,
        imp::CH_METAL_ERR_ALLOC => ErrorCode::Unavailable,
        imp::CH_METAL_ERR_BOUNDS | imp::CH_METAL_ERR_UNSUPPORTED => ErrorCode::InvalidRequest,
        imp::CH_METAL_ERR_SOURCE => ErrorCode::Internal,
        imp::CH_METAL_ERR_INTERNAL => ErrorCode::Internal,
        _ => ErrorCode::Internal,
    };
    #[cfg(not(target_os = "macos"))]
    let (mapped, _) = (ErrorCode::Unavailable, code);
    BawleyError::new(mapped, format!("Metal {context}: {text}"))
}

/// Bytes of scratch [`MetalContext::argmax_f32`] needs (64 value/index
/// pairs).
pub const ARGMAX_PARTIAL_BYTES: usize = 512;
/// [`MetalContext::argmax_f32`]'s result when every input was NaN.
pub const ARGMAX_NONE: u32 = u32::MAX;

/// One device, one command queue, and the compiled pipeline states.
#[derive(Clone)]
pub struct MetalContext {
    inner: Arc<ContextInner>,
}

impl MetalContext {
    /// Open a context with the repository's MSL kernels.
    pub fn open() -> Result<Self> {
        Self::open_with_source(KERNELS_MSL)
    }

    /// Open a context compiling exactly `msl_source` (tests use this to
    /// exercise the failure path; production always uses [`KERNELS_MSL`]).
    pub fn open_with_source(msl_source: &str) -> Result<Self> {
        #[cfg(not(target_os = "macos"))]
        {
            let _ = msl_source;
            return Err(BawleyError::new(
                ErrorCode::Unavailable,
                "Metal contexts are only available on macOS",
            ));
        }
        #[cfg(target_os = "macos")]
        {
            let source = CString::new(msl_source).map_err(|_| {
                BawleyError::new(ErrorCode::InvalidRequest, "MSL source contains a NUL byte")
            })?;
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: source is a valid NUL-terminated string; err points to
            // a writable buffer of ERR_CAP bytes.
            let raw = unsafe { imp::ch_metal_create(source.as_ptr(), err.as_mut_ptr(), ERR_CAP) };
            if raw.is_null() {
                let mut text = err_text(&err);
                if !probe().available {
                    text = format!("no Metal device available ({text})");
                }
                return Err(
                    metal_error(imp::CH_METAL_ERR_NO_DEVICE, text, "create").with_action(
                        "Ensure the machine has a Metal-capable GPU and the process may use it.",
                    ),
                );
            }
            Ok(Self {
                inner: Arc::new(ContextInner {
                    raw,
                    lock: Mutex::new(()),
                }),
            })
        }
    }

    fn guard(&self) -> std::sync::MutexGuard<'_, ()> {
        self.inner.lock.lock().expect("metal context lock")
    }

    /// Live bytes currently allocated in buffers from this context.
    pub fn allocated_bytes(&self) -> u64 {
        #[cfg(target_os = "macos")]
        unsafe {
            // SAFETY: raw is valid while the inner lives.
            imp::ch_metal_allocated_bytes(self.inner.raw)
        }
        #[cfg(not(target_os = "macos"))]
        {
            0
        }
    }

    pub fn committed_dispatches(&self) -> u64 {
        #[cfg(target_os = "macos")]
        unsafe {
            imp::ch_metal_committed_dispatches(self.inner.raw)
        }
        #[cfg(not(target_os = "macos"))]
        {
            0
        }
    }

    pub fn completed_dispatches(&self) -> u64 {
        #[cfg(target_os = "macos")]
        unsafe {
            imp::ch_metal_completed_dispatches(self.inner.raw)
        }
        #[cfg(not(target_os = "macos"))]
        {
            0
        }
    }

    /// Bytes leased by pending command buffers: physically alive until
    /// their completion, even after the owning handles were freed.
    pub fn in_flight_bytes(&self) -> u64 {
        #[cfg(target_os = "macos")]
        unsafe {
            // SAFETY: raw is valid while the inner lives.
            imp::ch_metal_in_flight_bytes(self.inner.raw)
        }
        #[cfg(not(target_os = "macos"))]
        {
            0
        }
    }

    /// Conservative upper bound on live GPU bytes: handle-live plus
    /// in-flight (see the ABI note — a buffer in both sets is counted
    /// twice, so this never understates).
    pub fn live_gpu_bytes(&self) -> u64 {
        self.allocated_bytes()
            .saturating_add(self.in_flight_bytes())
    }

    /// GPU milliseconds of the most recently completed dispatch.
    pub fn last_gpu_ms(&self) -> f64 {
        #[cfg(target_os = "macos")]
        unsafe {
            imp::ch_metal_last_gpu_ms(self.inner.raw)
        }
        #[cfg(not(target_os = "macos"))]
        {
            0.0
        }
    }

    /// Cumulative GPU nanoseconds over every completed command buffer.
    /// Wall time minus this over the same span is host/dispatch time.
    pub fn gpu_nanos_total(&self) -> u64 {
        #[cfg(target_os = "macos")]
        unsafe {
            // SAFETY: raw is valid while the inner lives.
            imp::ch_metal_gpu_nanos_total(self.inner.raw)
        }
        #[cfg(not(target_os = "macos"))]
        {
            0
        }
    }

    /// Enable or disable per-operator GPU time attribution (profiling
    /// only); either call clears the table. Ungrouped dispatches are
    /// attributed per operator from command-buffer GPU timestamps.
    /// Grouped (shared command-buffer) dispatches are attributed per
    /// operator from dispatch-boundary counter samples when
    /// [`Self::grouped_profiling_supported`] is true — deltas between
    /// consecutive samples fold at the next fence; without counter
    /// sampling the whole group lands in the "group" label.
    pub fn set_profiling(&self, enabled: bool) {
        #[cfg(target_os = "macos")]
        unsafe {
            // SAFETY: raw is valid while the inner lives; the call only
            // touches the context's lock-protected profile table.
            imp::ch_metal_profile_set(self.inner.raw, enabled as c_int);
        }
        #[cfg(not(target_os = "macos"))]
        let _ = enabled;
    }

    /// 1 when the device supports dispatch-boundary counter sampling, so
    /// [`Self::set_profiling`] attributes per-operator GPU time inside
    /// grouped (shared-command-buffer) dispatches as well; 0 means
    /// grouped mode has no per-operator data (ungrouped attribution still
    /// works). Paravirtualized GPUs may not support it.
    pub fn grouped_profiling_supported(&self) -> bool {
        #[cfg(target_os = "macos")]
        {
            // SAFETY: raw is valid while the inner lives; the call only
            // reads a capability flag.
            unsafe { imp::ch_metal_counter_sampling_supported(self.inner.raw) != 0 }
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }

    /// Per-operator GPU time recorded since profiling was enabled:
    /// `(label, gpu_nanos, command_buffers)` in first-seen order.
    pub fn profile_snapshot(&self) -> Vec<(String, u64, u64)> {
        let mut out = Vec::new();
        #[cfg(target_os = "macos")]
        for index in 0u32.. {
            let mut name = [0 as c_char; 40];
            let (mut nanos, mut count) = (0u64, 0u64);
            // SAFETY: raw is valid; the name buffer and out-pointers are
            // valid for the declared capacities.
            let found = unsafe {
                imp::ch_metal_profile_read(
                    self.inner.raw,
                    index,
                    name.as_mut_ptr(),
                    name.len(),
                    &mut nanos,
                    &mut count,
                )
            };
            if found == 0 {
                break;
            }
            // SAFETY: the ABI NUL-terminates within the capacity.
            let label = unsafe { std::ffi::CStr::from_ptr(name.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            out.push((label, nanos, count));
        }
        out
    }

    /// Allocate a GPU buffer. `shared` buffers are CPU-accessible (unified
    /// memory on Apple Silicon); private buffers are GPU-only.
    pub fn buffer(&self, bytes: usize, shared: bool) -> Result<MetalBuffer> {
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (bytes, shared);
            return Err(BawleyError::new(
                ErrorCode::Unavailable,
                "Metal buffers are only available on macOS",
            ));
        }
        #[cfg(target_os = "macos")]
        {
            if bytes == 0 {
                return Err(BawleyError::new(
                    ErrorCode::InvalidRequest,
                    "zero-length Metal buffers are refused (allocation must be explicit)",
                ));
            }
            let _guard = self.guard();
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw is valid under the lock; err is a writable buffer.
            let raw = unsafe {
                imp::ch_metal_buffer_new(
                    self.inner.raw,
                    bytes,
                    if shared { 1 } else { 0 },
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            if raw.is_null() {
                return Err(metal_error(
                    imp::CH_METAL_ERR_ALLOC,
                    err_text(&err),
                    "buffer",
                ));
            }
            Ok(MetalBuffer {
                ctx: self.inner.clone(),
                raw,
            })
        }
    }

    fn operate(
        &self,
        name: &str,
        op: impl FnOnce(*mut imp::TmMetalCtx) -> (c_int, [c_char; ERR_CAP]),
    ) -> Result<()> {
        #[cfg(not(target_os = "macos"))]
        {
            let _ = op;
            return Err(BawleyError::new(
                ErrorCode::Unavailable,
                format!("Metal {name} is only available on macOS"),
            ));
        }
        #[cfg(target_os = "macos")]
        {
            let _guard = self.guard();
            let (code, err) = op(self.inner.raw);
            if code != 0 {
                return Err(metal_error(code, err_text(&err), name));
            }
            Ok(())
        }
    }

    /// y = x * factor over `n` elements.
    pub fn f32_scale(&self, x: &MetalBuffer, y: &MetalBuffer, factor: f32, n: u32) -> Result<()> {
        self.check_pair(x, y)?;
        let xc = x.raw;
        let yc = y.raw;
        self.operate("f32_scale", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_f32_scale(ctx, xc, yc, factor, n, err.as_mut_ptr(), ERR_CAP)
            };
            (code, err)
        })
    }

    /// y = y + alpha * a over `n` elements.
    /// Greedy argmax of `x[..n]` into `out[out_index]` (u32), exactly the
    /// CPU rule (`sampling::argmax`): NaN skipped, largest wins, ties to the
    /// lowest index; [`ARGMAX_NONE`] when every entry is NaN. `partial`
    /// needs [`ARGMAX_PARTIAL_BYTES`]. Encodable inside a dispatch group.
    pub fn argmax_f32(
        &self,
        x: &MetalBuffer,
        n: u32,
        partial: &MetalBuffer,
        out: &MetalBuffer,
        out_index: u32,
    ) -> Result<()> {
        for (buffer, name) in [(x, "x"), (partial, "partial"), (out, "out")] {
            self.check_owned(buffer, name)?;
        }
        let (xc, pc, oc) = (x.raw, partial.raw, out.raw);
        self.operate("argmax_f32", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_argmax_f32(ctx, xc, n, pc, oc, out_index, err.as_mut_ptr(), ERR_CAP)
            };
            (code, err)
        })
    }

    /// [`Self::argmax_f32`] starting at f32 element offset `x_off` in `x`.
    pub fn argmax_f32_off(
        &self,
        x: &MetalBuffer,
        x_off: u32,
        n: u32,
        partial: &MetalBuffer,
        out: &MetalBuffer,
        out_index: u32,
    ) -> Result<()> {
        for (buffer, name) in [(x, "x"), (partial, "partial"), (out, "out")] {
            self.check_owned(buffer, name)?;
        }
        let (xc, pc, oc) = (x.raw, partial.raw, out.raw);
        self.operate("argmax_f32", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_argmax_f32_off(
                    ctx,
                    xc,
                    x_off,
                    n,
                    pc,
                    oc,
                    out_index,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Single-row causal convolution + history shift at f32 offsets `x_off`/`y_off`.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen35_conv_step_off(
        &self,
        hist: &MetalBuffer,
        x: &MetalBuffer,
        x_off: u32,
        w: &MetalBuffer,
        y: &MetalBuffer,
        y_off: u32,
        channels: u32,
        kern: u32,
    ) -> Result<()> {
        for (b, name) in [(hist, "hist"), (x, "x"), (w, "w"), (y, "y")] {
            self.check_owned(b, name)?;
        }
        let (hc, xc, wc, yc) = (hist.raw, x.raw, w.raw, y.raw);
        self.operate("qwen35_conv_step_off", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_qwen35_conv_step_off(
                    ctx,
                    hc,
                    xc,
                    x_off,
                    wc,
                    yc,
                    y_off,
                    channels,
                    kern,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Single-row Gated DeltaNet step with f32 element offsets into batched buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen35_gdn_step_off(
        &self,
        q: &MetalBuffer,
        qk_off: u32,
        k: &MetalBuffer,
        v: &MetalBuffer,
        v_off: u32,
        gate: &MetalBuffer,
        g_off: u32,
        beta: &MetalBuffer,
        state: &MetalBuffer,
        out: &MetalBuffer,
        out_off: u32,
        heads: u32,
        k_dim: u32,
        v_dim: u32,
        q_scale: f32,
        strides: (u32, u32, u32),
    ) -> Result<()> {
        for (b, name) in [
            (q, "q"),
            (k, "k"),
            (v, "v"),
            (gate, "gate"),
            (beta, "beta"),
            (state, "state"),
            (out, "out"),
        ] {
            self.check_owned(b, name)?;
        }
        let r = (q.raw, k.raw, v.raw, gate.raw, beta.raw, state.raw, out.raw);
        self.operate("qwen35_gdn_step_off", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_qwen35_gdn_step_off(
                    ctx,
                    r.0,
                    qk_off,
                    r.1,
                    r.2,
                    v_off,
                    r.3,
                    g_off,
                    r.4,
                    r.5,
                    r.6,
                    out_off,
                    heads,
                    k_dim,
                    v_dim,
                    q_scale,
                    strides.0,
                    strides.1,
                    strides.2,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Single-row partial RoPE at f32 element offsets `q_off`/`k_off`.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen35_rope_partial_off(
        &self,
        q: &MetalBuffer,
        q_off: u32,
        k: &MetalBuffer,
        k_off: u32,
        inv_freq: &MetalBuffer,
        pos: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        n_rot: u32,
    ) -> Result<()> {
        for (b, name) in [(q, "q"), (k, "k"), (inv_freq, "inv_freq")] {
            self.check_owned(b, name)?;
        }
        let r = (q.raw, k.raw, inv_freq.raw);
        self.operate("qwen35_rope_partial_off", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_qwen35_rope_partial_off(
                    ctx,
                    r.0,
                    q_off,
                    r.1,
                    k_off,
                    r.2,
                    pos,
                    n_q_heads,
                    n_kv_heads,
                    head_dim,
                    n_rot,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Single-row interleaved RoPE (Llama/Mistral) at f32 offsets `q_off`/`k_off`.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen35_rope_interleaved_off(
        &self,
        q: &MetalBuffer,
        q_off: u32,
        k: &MetalBuffer,
        k_off: u32,
        inv_freq: &MetalBuffer,
        pos: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        n_rot: u32,
    ) -> Result<()> {
        for (b, name) in [(q, "q"), (k, "k"), (inv_freq, "inv_freq")] {
            self.check_owned(b, name)?;
        }
        let r = (q.raw, k.raw, inv_freq.raw);
        self.operate("qwen35_rope_interleaved_off", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_qwen35_rope_interleaved_off(
                    ctx,
                    r.0,
                    q_off,
                    r.1,
                    k_off,
                    r.2,
                    pos,
                    n_q_heads,
                    n_kv_heads,
                    head_dim,
                    n_rot,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Chunk interleaved RoPE (Llama/Mistral) for `n` rows at positions `pos0..pos0+n`.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen35_rope_interleaved_chunk(
        &self,
        q: &MetalBuffer,
        k: &MetalBuffer,
        inv_freq: &MetalBuffer,
        pos0: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        n_rot: u32,
        n: u32,
    ) -> Result<()> {
        for (b, name) in [(q, "q"), (k, "k"), (inv_freq, "inv_freq")] {
            self.check_owned(b, name)?;
        }
        let r = (q.raw, k.raw, inv_freq.raw);
        self.operate("qwen35_rope_interleaved_chunk", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_qwen35_rope_interleaved_chunk(
                    ctx,
                    r.0,
                    r.1,
                    r.2,
                    pos0,
                    n_q_heads,
                    n_kv_heads,
                    head_dim,
                    n_rot,
                    n,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Single-row KV store at f32 element offsets `k_off`/`v_off` with
    /// explicit format (`0 = f16`, `1 = f32`, `2 = q8_0`).
    #[allow(clippy::too_many_arguments)]
    pub fn qwen35_kv_store_off_fmt(
        &self,
        k_src: &MetalBuffer,
        k_off: u32,
        v_src: &MetalBuffer,
        v_off: u32,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        pos: u32,
        cap: u32,
        head_dim: u32,
        kv_heads: u32,
        kv_fmt: i32,
    ) -> Result<()> {
        for (b, name) in [
            (k_src, "k_src"),
            (v_src, "v_src"),
            (k_cache, "k_cache"),
            (v_cache, "v_cache"),
        ] {
            self.check_owned(b, name)?;
        }
        let r = (k_src.raw, v_src.raw, k_cache.raw, v_cache.raw);
        self.operate("qwen35_kv_store_off", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_qwen35_kv_store_off(
                    ctx,
                    r.0,
                    k_off,
                    r.1,
                    v_off,
                    r.2,
                    r.3,
                    pos,
                    cap,
                    head_dim,
                    kv_heads,
                    kv_fmt as c_int,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Single-row KV store at f32 element offsets `k_off`/`v_off`.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen35_kv_store_off(
        &self,
        k_src: &MetalBuffer,
        k_off: u32,
        v_src: &MetalBuffer,
        v_off: u32,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        pos: u32,
        cap: u32,
        head_dim: u32,
        kv_heads: u32,
        f32_cache: bool,
    ) -> Result<()> {
        self.qwen35_kv_store_off_fmt(
            k_src,
            k_off,
            v_src,
            v_off,
            k_cache,
            v_cache,
            pos,
            cap,
            head_dim,
            kv_heads,
            i32::from(f32_cache),
        )
    }

    /// Single-row attention at f32 element offsets `q_off`/`out_off` with
    /// explicit format (`0 = f16`, `1 = f32`, `2 = q8_0`).
    #[allow(clippy::too_many_arguments)]
    pub fn qwen35_attention_off_fmt(
        &self,
        q: &MetalBuffer,
        q_off: u32,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        out: &MetalBuffer,
        out_off: u32,
        scratch: &MetalBuffer,
        heads: u32,
        pos: u32,
        cap: u32,
        head_dim: u32,
        group: u32,
        scale: f32,
        window: u32,
        kv_fmt: i32,
    ) -> Result<()> {
        for (b, name) in [
            (q, "q"),
            (k_cache, "k_cache"),
            (v_cache, "v_cache"),
            (out, "out"),
            (scratch, "scratch"),
        ] {
            self.check_owned(b, name)?;
        }
        let r = (q.raw, k_cache.raw, v_cache.raw, out.raw, scratch.raw);
        self.operate("qwen35_attention_off", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_qwen35_attention_off(
                    ctx,
                    r.0,
                    q_off,
                    r.1,
                    r.2,
                    r.3,
                    out_off,
                    r.4,
                    heads,
                    pos,
                    cap,
                    head_dim,
                    group,
                    scale,
                    window,
                    kv_fmt as c_int,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Single-row attention at f32 element offsets `q_off`/`out_off`.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen35_attention_off(
        &self,
        q: &MetalBuffer,
        q_off: u32,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        out: &MetalBuffer,
        out_off: u32,
        scratch: &MetalBuffer,
        heads: u32,
        pos: u32,
        cap: u32,
        head_dim: u32,
        group: u32,
        scale: f32,
        window: u32,
        f32_cache: bool,
    ) -> Result<()> {
        self.qwen35_attention_off_fmt(
            q,
            q_off,
            k_cache,
            v_cache,
            out,
            out_off,
            scratch,
            heads,
            pos,
            cap,
            head_dim,
            group,
            scale,
            window,
            i32::from(f32_cache),
        )
    }

    /// Causal convolution over `n` token rows `[n, channels]` with the
    /// carried history, then the history refresh (exactly
    /// `qwen35_conv_step` + `qwen35_conv_shift` applied n times).
    #[allow(clippy::too_many_arguments)]
    pub fn qwen35_conv_chunk(
        &self,
        hist: &MetalBuffer,
        x: &MetalBuffer,
        w: &MetalBuffer,
        y: &MetalBuffer,
        channels: u32,
        kern: u32,
        n: u32,
    ) -> Result<()> {
        for (b, name) in [(hist, "hist"), (x, "x"), (w, "w"), (y, "y")] {
            self.check_owned(b, name)?;
        }
        let (hc, xc, wc, yc) = (hist.raw, x.raw, w.raw, y.raw);
        self.operate("qwen35_conv_chunk", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_qwen35_conv_chunk(
                    ctx,
                    hc,
                    xc,
                    wc,
                    yc,
                    channels,
                    kern,
                    n,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Per-token q/k/v split of `[n, 3*width]` rows.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen35_split_qkv_chunk(
        &self,
        y: &MetalBuffer,
        q: &MetalBuffer,
        k: &MetalBuffer,
        v: &MetalBuffer,
        width: u32,
        n: u32,
    ) -> Result<()> {
        for (b, name) in [(y, "y"), (q, "q"), (k, "k"), (v, "v")] {
            self.check_owned(b, name)?;
        }
        let (yc, qc, kc, vc) = (y.raw, q.raw, k.raw, v.raw);
        self.operate("qwen35_split_qkv_chunk", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_qwen35_split_qkv_chunk(
                    ctx,
                    yc,
                    qc,
                    kc,
                    vc,
                    width,
                    n,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// `qwen35_beta_decay` over `[n, per]` rows (per-head biases by
    /// column).
    #[allow(clippy::too_many_arguments)]
    pub fn qwen35_beta_decay_chunk(
        &self,
        raw_beta: &MetalBuffer,
        alpha: &MetalBuffer,
        dt_bias: &MetalBuffer,
        ssm_a: &MetalBuffer,
        beta_out: &MetalBuffer,
        gate_out: &MetalBuffer,
        per: u32,
        n: u32,
    ) -> Result<()> {
        for (b, name) in [
            (raw_beta, "raw_beta"),
            (alpha, "alpha"),
            (dt_bias, "dt_bias"),
            (ssm_a, "ssm_a"),
            (beta_out, "beta_out"),
            (gate_out, "gate_out"),
        ] {
            self.check_owned(b, name)?;
        }
        let r = (
            raw_beta.raw,
            alpha.raw,
            dt_bias.raw,
            ssm_a.raw,
            beta_out.raw,
            gate_out.raw,
        );
        self.operate("qwen35_beta_decay_chunk", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_qwen35_beta_decay_chunk(
                    ctx,
                    r.0,
                    r.1,
                    r.2,
                    r.3,
                    r.4,
                    r.5,
                    per,
                    n,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// The delta rule over `n` tokens (exactly `qwen35_gdn_step` n times),
    /// with explicit per-token row strides.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen35_gdn_chunk(
        &self,
        q: &MetalBuffer,
        k: &MetalBuffer,
        v: &MetalBuffer,
        gate: &MetalBuffer,
        beta: &MetalBuffer,
        state: &MetalBuffer,
        out: &MetalBuffer,
        heads: u32,
        k_dim: u32,
        v_dim: u32,
        q_scale: f32,
        n: u32,
        strides: (u32, u32, u32),
    ) -> Result<()> {
        for (b, name) in [
            (q, "q"),
            (k, "k"),
            (v, "v"),
            (gate, "gate"),
            (beta, "beta"),
            (state, "state"),
            (out, "out"),
        ] {
            self.check_owned(b, name)?;
        }
        let r = (q.raw, k.raw, v.raw, gate.raw, beta.raw, state.raw, out.raw);
        self.operate("qwen35_gdn_chunk", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_qwen35_gdn_chunk(
                    ctx,
                    r.0,
                    r.1,
                    r.2,
                    r.3,
                    r.4,
                    r.5,
                    r.6,
                    heads,
                    k_dim,
                    v_dim,
                    q_scale,
                    n,
                    strides.0,
                    strides.1,
                    strides.2,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// `qwen35_gdn_chunk` that also writes the state after every row
    /// `t <= snap_t` to `snap` slot `t` (strided rollback points of a
    /// multi-token speculative verify). `snap_stride` 0 is the legacy
    /// single-slot ABI: only row `snap_t` lands at offset 0 — callers
    /// that pass one state-sized buffer must keep `snap_t` at its
    /// historical row.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen35_gdn_chunk_snap(
        &self,
        q: &MetalBuffer,
        k: &MetalBuffer,
        v: &MetalBuffer,
        gate: &MetalBuffer,
        beta: &MetalBuffer,
        state: &MetalBuffer,
        out: &MetalBuffer,
        snap: (&MetalBuffer, u32),
        snap_stride: u32,
        heads: u32,
        k_dim: u32,
        v_dim: u32,
        q_scale: f32,
        n: u32,
        strides: (u32, u32, u32),
    ) -> Result<()> {
        for (b, name) in [
            (q, "q"),
            (k, "k"),
            (v, "v"),
            (gate, "gate"),
            (beta, "beta"),
            (state, "state"),
            (out, "out"),
            (snap.0, "snap"),
        ] {
            self.check_owned(b, name)?;
        }
        let r = (
            q.raw, k.raw, v.raw, gate.raw, beta.raw, state.raw, out.raw, snap.0.raw,
        );
        let snap_t = snap.1;
        self.operate("qwen35_gdn_chunk_snap", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_qwen35_gdn_chunk_snap(
                    ctx,
                    r.0,
                    r.1,
                    r.2,
                    r.3,
                    r.4,
                    r.5,
                    r.6,
                    r.7,
                    snap_t,
                    snap_stride,
                    heads,
                    k_dim,
                    v_dim,
                    q_scale,
                    n,
                    strides.0,
                    strides.1,
                    strides.2,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// The history refresh of `qwen35_conv_chunk` on its own: shift the
    /// `[kern-1, channels]` history by the `n` rows of `x`.
    /// The history refresh of `qwen35_conv_chunk` on its own: shift the
    /// `[kern-1, channels]` history by the `n` rows of `x`.
    pub fn qwen35_conv_chunk_shift(
        &self,
        hist: &MetalBuffer,
        x: &MetalBuffer,
        channels: u32,
        kern: u32,
        n: u32,
    ) -> Result<()> {
        self.check_owned(hist, "hist")?;
        self.check_owned(x, "x")?;
        let (hc, xc) = (hist.raw, x.raw);
        self.operate("qwen35_conv_chunk_shift", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_qwen35_conv_chunk_shift(
                    ctx,
                    hc,
                    xc,
                    channels,
                    kern,
                    n,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Testing switch: run the generic device-memory recurrence kernel
    /// instead of the register-resident specialization (bit-identical).
    pub fn set_gdn_chunk_generic(&self, generic: bool) {
        #[cfg(target_os = "macos")]
        unsafe {
            // SAFETY: raw is valid while the inner lives; the call only sets
            // a dispatch-selection flag.
            imp::ch_metal_set_gdn_chunk_generic(self.inner.raw, generic as c_int);
        }
        #[cfg(not(target_os = "macos"))]
        let _ = generic;
    }

    /// Partial split-half RoPE over `n` chunk rows at positions `pos0+t`.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen35_rope_partial_chunk(
        &self,
        q: &MetalBuffer,
        k: &MetalBuffer,
        inv_freq: &MetalBuffer,
        pos0: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        n_rot: u32,
        n: u32,
    ) -> Result<()> {
        for (b, name) in [(q, "q"), (k, "k"), (inv_freq, "inv_freq")] {
            self.check_owned(b, name)?;
        }
        let (qc, kc, fc) = (q.raw, k.raw, inv_freq.raw);
        self.operate("qwen35_rope_partial_chunk", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_qwen35_rope_partial_chunk(
                    ctx,
                    qc,
                    kc,
                    fc,
                    pos0,
                    n_q_heads,
                    n_kv_heads,
                    head_dim,
                    n_rot,
                    n,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Packed f16 KV store of `n` chunk rows at positions `pos0+t`.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen35_kv_store_f16_chunk(
        &self,
        k_src: &MetalBuffer,
        v_src: &MetalBuffer,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        pos0: u32,
        cap: u32,
        head_dim: u32,
        kv_heads: u32,
        n: u32,
    ) -> Result<()> {
        self.qwen35_kv_store_chunk(
            k_src, v_src, k_cache, v_cache, pos0, cap, head_dim, kv_heads, n, false,
        )
    }

    /// KV store of `n` chunk rows into a packed Q8_0 cache (34 bytes per 32
    /// elements; requires `head_dim % 32 == 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn qwen35_kv_store_q8_0_chunk(
        &self,
        k_src: &MetalBuffer,
        v_src: &MetalBuffer,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        pos0: u32,
        cap: u32,
        head_dim: u32,
        kv_heads: u32,
        n: u32,
    ) -> Result<()> {
        for (b, name) in [
            (k_src, "k_src"),
            (v_src, "v_src"),
            (k_cache, "k_cache"),
            (v_cache, "v_cache"),
        ] {
            self.check_owned(b, name)?;
        }
        let r = (k_src.raw, v_src.raw, k_cache.raw, v_cache.raw);
        self.operate("qwen35_kv_store_q8_0_chunk", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_qwen35_kv_store_q8_0_chunk(
                    ctx,
                    r.0,
                    r.1,
                    r.2,
                    r.3,
                    pos0,
                    cap,
                    head_dim,
                    kv_heads,
                    n,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// KV store of `n` chunk rows at positions `pos0+t` into a packed f16
    /// cache, or an f32 cache (exact copies) when `f32_cache`.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen35_kv_store_chunk(
        &self,
        k_src: &MetalBuffer,
        v_src: &MetalBuffer,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        pos0: u32,
        cap: u32,
        head_dim: u32,
        kv_heads: u32,
        n: u32,
        f32_cache: bool,
    ) -> Result<()> {
        for (b, name) in [
            (k_src, "k_src"),
            (v_src, "v_src"),
            (k_cache, "k_cache"),
            (v_cache, "v_cache"),
        ] {
            self.check_owned(b, name)?;
        }
        let r = (k_src.raw, v_src.raw, k_cache.raw, v_cache.raw);
        let (label, f) = if f32_cache {
            (
                "qwen35_kv_store_f32_chunk",
                imp::ch_metal_qwen35_kv_store_f32_chunk as imp::KvChunkFn,
            )
        } else {
            (
                "qwen35_kv_store_f16_chunk",
                imp::ch_metal_qwen35_kv_store_f16_chunk as imp::KvChunkFn,
            )
        };
        self.operate(label, move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                f(
                    ctx,
                    r.0,
                    r.1,
                    r.2,
                    r.3,
                    pos0,
                    cap,
                    head_dim,
                    kv_heads,
                    n,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Causal attention for `n` chunk queries (query t at position
    /// `pos0+t`), with the per-token kernel's code; all chunk K/V must be
    /// stored first.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen35_attention_f16_chunk(
        &self,
        q: &MetalBuffer,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        out: &MetalBuffer,
        scratch: &MetalBuffer,
        heads: u32,
        pos0: u32,
        cap: u32,
        head_dim: u32,
        group: u32,
        scale: f32,
        n: u32,
    ) -> Result<()> {
        self.qwen35_attention_chunk(
            q, k_cache, v_cache, out, scratch, heads, pos0, cap, head_dim, group, scale, n, 0,
            false,
        )
    }

    /// Causal attention over a packed Q8_0 KV cache (34 bytes per 32 elements;
    /// requires `head_dim % 32 == 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn qwen35_attention_q8_0_chunk(
        &self,
        q: &MetalBuffer,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        out: &MetalBuffer,
        scratch: &MetalBuffer,
        heads: u32,
        pos0: u32,
        cap: u32,
        head_dim: u32,
        group: u32,
        scale: f32,
        n: u32,
        window: u32,
    ) -> Result<()> {
        for (b, name) in [
            (q, "q"),
            (k_cache, "k_cache"),
            (v_cache, "v_cache"),
            (out, "out"),
            (scratch, "scratch"),
        ] {
            self.check_owned(b, name)?;
        }
        let r = (q.raw, k_cache.raw, v_cache.raw, out.raw, scratch.raw);
        self.operate("qwen35_attention_q8_0_chunk", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_qwen35_attention_q8_0_chunk(
                    ctx,
                    r.0,
                    r.1,
                    r.2,
                    r.3,
                    r.4,
                    heads,
                    pos0,
                    cap,
                    head_dim,
                    group,
                    scale,
                    n,
                    window,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// [`Self::qwen35_attention_f16_chunk`] over a packed f16 cache, or an
    /// f32 cache when `f32_cache`.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen35_attention_chunk(
        &self,
        q: &MetalBuffer,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        out: &MetalBuffer,
        scratch: &MetalBuffer,
        heads: u32,
        pos0: u32,
        cap: u32,
        head_dim: u32,
        group: u32,
        scale: f32,
        n: u32,
        window: u32,
        f32_cache: bool,
    ) -> Result<()> {
        for (b, name) in [
            (q, "q"),
            (k_cache, "k_cache"),
            (v_cache, "v_cache"),
            (out, "out"),
            (scratch, "scratch"),
        ] {
            self.check_owned(b, name)?;
        }
        let r = (q.raw, k_cache.raw, v_cache.raw, out.raw, scratch.raw);
        let (label, f) = if f32_cache {
            (
                "qwen35_attention_f32_chunk",
                imp::ch_metal_qwen35_attention_f32_chunk as imp::AttnChunkFn,
            )
        } else {
            (
                "qwen35_attention_f16_chunk",
                imp::ch_metal_qwen35_attention_f16_chunk as imp::AttnChunkFn,
            )
        };
        self.operate(label, move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                f(
                    ctx,
                    r.0,
                    r.1,
                    r.2,
                    r.3,
                    r.4,
                    heads,
                    pos0,
                    cap,
                    head_dim,
                    group,
                    scale,
                    n,
                    window,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// `out = row ids[slot]` of `w` (`type_id` 8 = Q8_0, 1 = F16; `rows` x
    /// `cols`) as f32: an embedding lookup of a token chosen on the device.
    /// An id `>= rows` (the [`ARGMAX_NONE`] marker) writes zeros.
    #[allow(clippy::too_many_arguments)]
    pub fn row_indirect_f32(
        &self,
        w: &MetalBuffer,
        type_id: u32,
        rows: u32,
        cols: u32,
        ids: &MetalBuffer,
        slot: u32,
        out: &MetalBuffer,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (ids, "ids"), (out, "out")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, ic, oc) = (w.raw, ids.raw, out.raw);
        self.operate("row_indirect", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_row_indirect_f32(
                    ctx,
                    wc,
                    type_id,
                    rows,
                    cols,
                    ic,
                    slot,
                    oc,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// `dst[dst_off + i] = src[src_off + i]` for `i < n` f32 elements
    /// (bit-exact; encodable inside a dispatch group).
    pub fn copy_f32(
        &self,
        src: &MetalBuffer,
        src_off: u32,
        dst: &MetalBuffer,
        dst_off: u32,
        n: u32,
    ) -> Result<()> {
        self.check_pair(src, dst)?;
        let sc = src.raw;
        let dc = dst.raw;
        self.operate("copy_f32", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_copy_f32(ctx, sc, src_off, dc, dst_off, n, err.as_mut_ptr(), ERR_CAP)
            };
            (code, err)
        })
    }

    pub fn f32_axpy(&self, a: &MetalBuffer, y: &MetalBuffer, alpha: f32, n: u32) -> Result<()> {
        self.check_pair(a, y)?;
        let ac = a.raw;
        let yc = y.raw;
        self.operate("f32_axpy", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code =
                unsafe { imp::ch_metal_f32_axpy(ctx, ac, yc, alpha, n, err.as_mut_ptr(), ERR_CAP) };
            (code, err)
        })
    }

    /// Add 1-D `bias[cols]` to each of `rows` rows in `y` (`y[r, c] += bias[c]`).
    pub fn f32_add_bias(
        &self,
        y: &MetalBuffer,
        bias: &MetalBuffer,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        self.check_pair(y, bias)?;
        let yc = y.raw;
        let bc = bias.raw;
        self.operate("f32_add_bias", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_f32_add_bias(ctx, yc, bc, rows, cols, err.as_mut_ptr(), ERR_CAP)
            };
            (code, err)
        })
    }

    /// In-place `x[i] = silu(x[i])` over `n` f32 elements.
    pub fn silu_f32(&self, x: &MetalBuffer, n: u32) -> Result<()> {
        self.check_owned(x, "x")?;
        let xc = x.raw;
        self.operate("silu_f32", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            let code = unsafe { imp::ch_metal_silu_f32(ctx, xc, n, err.as_mut_ptr(), ERR_CAP) };
            (code, err)
        })
    }

    /// Per-stream grouped RMSNorm over `[cols, hc, tokens]` with weight `[cols, hc]`.
    #[allow(clippy::too_many_arguments)]
    pub fn grouped_rmsnorm_f32(
        &self,
        x: &MetalBuffer,
        weight: &MetalBuffer,
        y: &MetalBuffer,
        tokens: u32,
        hc: u32,
        cols: u32,
        eps: f32,
    ) -> Result<()> {
        self.check_pair(x, weight)?;
        self.check_owned(y, "y")?;
        let (xc, wc, yc) = (x.raw, weight.raw, y.raw);
        self.operate("grouped_rmsnorm_f32", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            let code = unsafe {
                imp::ch_metal_grouped_rmsnorm_f32(
                    ctx,
                    xc,
                    wc,
                    yc,
                    tokens,
                    hc,
                    cols,
                    eps,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Hyper-connection pre-mix gated collapse (`qwen4exp`).
    #[allow(clippy::too_many_arguments)]
    pub fn hc_pre_gated_f32(
        &self,
        xn: &MetalBuffer,
        gate: &MetalBuffer,
        mixed: &MetalBuffer,
        tokens: u32,
        hc: u32,
        hidden: u32,
    ) -> Result<()> {
        self.check_pair(xn, gate)?;
        self.check_owned(mixed, "mixed")?;
        let (xc, gc, mc) = (xn.raw, gate.raw, mixed.raw);
        self.operate("hc_pre_gated_f32", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            let code = unsafe {
                imp::ch_metal_hc_pre_gated_f32(
                    ctx,
                    xc,
                    gc,
                    mc,
                    tokens,
                    hc,
                    hidden,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Hyper-connection post-combine residual scatter add (`qwen4exp`).
    #[allow(clippy::too_many_arguments)]
    pub fn hc_post_combine_f32(
        &self,
        res_hc: &MetalBuffer,
        block_out: &MetalBuffer,
        inject: &MetalBuffer,
        tokens: u32,
        hc: u32,
        hidden: u32,
    ) -> Result<()> {
        self.check_pair(res_hc, block_out)?;
        self.check_owned(inject, "inject")?;
        let (rc, bc, ic) = (res_hc.raw, block_out.raw, inject.raw);
        self.operate("hc_post_combine_f32", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            let code = unsafe {
                imp::ch_metal_hc_post_combine_f32(
                    ctx,
                    rc,
                    bc,
                    ic,
                    tokens,
                    hc,
                    hidden,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Offset-aware f32 AXPY: `y[y_off_bytes..] += alpha * a[a_off_bytes..]`
    /// over `n` f32 elements (used for MoE expert accumulation and batched rows).
    pub fn f32_axpy_off(
        &self,
        a: &MetalBuffer,
        a_off_bytes: u64,
        y: &MetalBuffer,
        y_off_bytes: u64,
        alpha: f32,
        n: u32,
    ) -> Result<()> {
        self.check_pair(a, y)?;
        let (ac, yc) = (a.raw, y.raw);
        self.operate("f32_axpy_off", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_f32_axpy_off(
                    ctx,
                    ac,
                    a_off_bytes,
                    yc,
                    y_off_bytes,
                    alpha,
                    n,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Offset-aware GEMV over any supported GGML weight `type_id` (`0=F32`,
    /// `1=F16`, `2=Q4_0`, `3=Q4_1`, `6=Q5_0`, `7=Q5_1`, `8=Q8_0`, `12=Q4_K`,
    /// `13=Q5_K`, `14=Q6_K`, `30=BF16`, `39=MXFP4`), binding `w`, `x`, and `y`
    /// at explicit byte offsets.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_off(
        &self,
        type_id: u32,
        w: &MetalBuffer,
        w_off_bytes: u64,
        x: &MetalBuffer,
        x_off_bytes: u64,
        y: &MetalBuffer,
        y_off_bytes: u64,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        for b in [w, x, y] {
            self.check_buffer(b)?;
        }
        let (wc, xc, yc) = (w.raw, x.raw, y.raw);
        self.operate("gemv_off", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_gemv_off(
                    ctx,
                    type_id,
                    wc,
                    w_off_bytes,
                    xc,
                    x_off_bytes,
                    yc,
                    y_off_bytes,
                    rows,
                    cols,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Dequantize row `row` of a packed matrix of GGML `type_id` (`6=Q5_0`,
    /// `7=Q5_1`, `30=BF16`, `39=MXFP4`) into `out[out_off..out_off+cols]`.
    pub fn row_f32_type(
        &self,
        type_id: u32,
        w: &MetalBuffer,
        out: &MetalBuffer,
        row: u32,
        cols: u32,
        out_off: u32,
    ) -> Result<()> {
        self.check_pair(w, out)?;
        let (wc, oc) = (w.raw, out.raw);
        self.operate("row_f32_type", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_row_f32_type(
                    ctx,
                    type_id,
                    wc,
                    oc,
                    row,
                    cols,
                    out_off,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Batched GEMM `Y[b, :] = W . X[b, :]` for GGML `type_id` (`6=Q5_0`,
    /// `7=Q5_1`, `30=BF16`, `39=MXFP4`) for any `batch >= 1`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_type(
        &self,
        type_id: u32,
        w: &MetalBuffer,
        x: &MetalBuffer,
        y: &MetalBuffer,
        rows: u32,
        cols: u32,
        batch: u32,
        x_off: u32,
        y_off: u32,
    ) -> Result<()> {
        for b in [w, x, y] {
            self.check_buffer(b)?;
        }
        let (wc, xc, yc) = (w.raw, x.raw, y.raw);
        self.operate("gemm_type", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_gemm_type(
                    ctx,
                    type_id,
                    wc,
                    xc,
                    yc,
                    rows,
                    cols,
                    batch,
                    x_off,
                    y_off,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// y = (f32) x over `n` binary16 elements.
    pub fn cast_f16_to_f32(&self, x: &MetalBuffer, y: &MetalBuffer, n: u32) -> Result<()> {
        self.check_pair(x, y)?;
        let xc = x.raw;
        let yc = y.raw;
        self.operate("cast_f16_f32", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code =
                unsafe { imp::ch_metal_cast_f16_f32(ctx, xc, yc, n, err.as_mut_ptr(), ERR_CAP) };
            (code, err)
        })
    }

    /// y = (half) x over `n` f32 elements (round-to-nearest-even).
    pub fn cast_f32_to_f16(&self, x: &MetalBuffer, y: &MetalBuffer, n: u32) -> Result<()> {
        self.check_pair(x, y)?;
        let xc = x.raw;
        let yc = y.raw;
        self.operate("cast_f32_f16", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code =
                unsafe { imp::ch_metal_cast_f32_f16(ctx, xc, yc, n, err.as_mut_ptr(), ERR_CAP) };
            (code, err)
        })
    }

    /// Packed Q8_0 matrix-vector decode: y[r] = dot(dequant(w_row_r), x).
    /// `w` holds `rows * cols / 32` blocks of 34 bytes; `cols` is a positive
    /// multiple of 32.
    pub fn q8_0_gemv(
        &self,
        w: &MetalBuffer,
        x: &MetalBuffer,
        y: &MetalBuffer,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (x, "x"), (y, "y")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, xc, yc) = (w.raw, x.raw, y.raw);
        self.operate("q8_0_gemv", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_q8_0_gemv(ctx, wc, xc, yc, rows, cols, err.as_mut_ptr(), ERR_CAP)
            };
            (code, err)
        })
    }

    /// Q4_0 matvec (`y = W x`), the Q8_0 kernel's structure with the
    /// nibble dequant (value = d * (nibble - 8); low nibble is element j,
    /// high is j+16).
    pub fn q4_0_gemv(
        &self,
        w: &MetalBuffer,
        x: &MetalBuffer,
        y: &MetalBuffer,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (x, "x"), (y, "y")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, xc, yc) = (w.raw, x.raw, y.raw);
        self.operate("q4_0_gemv", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_q4_0_gemv(ctx, wc, xc, yc, rows, cols, err.as_mut_ptr(), ERR_CAP)
            };
            (code, err)
        })
    }

    /// Dequantize one Q4_0 row into `out` at `out_off`.
    pub fn q4_0_row_f32(
        &self,
        w: &MetalBuffer,
        out: &MetalBuffer,
        row: u32,
        cols: u32,
        out_off: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (out, "out")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, oc) = (w.raw, out.raw);
        self.operate("q4_0_row_f32", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_q4_0_row_f32(
                    ctx,
                    wc,
                    oc,
                    row,
                    cols,
                    out_off,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Batched Q4_0 GEMM on the SIMD-group matrix units (f32 operands).
    #[allow(clippy::too_many_arguments)]
    pub fn q4_0_gemm_mma(
        &self,
        w: &MetalBuffer,
        x: &MetalBuffer,
        y: &MetalBuffer,
        rows: u32,
        cols: u32,
        batch: u32,
        x_off: u32,
        y_off: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (x, "x"), (y, "y")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, xc, yc) = (w.raw, x.raw, y.raw);
        self.operate("q4_0_gemm_mma", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_q4_0_gemm_mma(
                    ctx,
                    wc,
                    xc,
                    yc,
                    rows,
                    cols,
                    batch,
                    x_off,
                    y_off,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// [`Self::q4_0_gemm_mma`] with f16 operand tiles (metal-f16-act).
    #[allow(clippy::too_many_arguments)]
    pub fn q4_0_gemm_mma_f16op(
        &self,
        w: &MetalBuffer,
        x: &MetalBuffer,
        y: &MetalBuffer,
        rows: u32,
        cols: u32,
        batch: u32,
        x_off: u32,
        y_off: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (x, "x"), (y, "y")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, xc, yc) = (w.raw, x.raw, y.raw);
        self.operate("q4_0_gemm_mma_f16op", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_q4_0_gemm_mma_f16op(
                    ctx,
                    wc,
                    xc,
                    yc,
                    rows,
                    cols,
                    batch,
                    x_off,
                    y_off,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Per-row Q4_0 GEMM in slices of at most 32 tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn q4_0_gemm(
        &self,
        w: &MetalBuffer,
        x: &MetalBuffer,
        y: &MetalBuffer,
        rows: u32,
        cols: u32,
        batch: u32,
        x_off: u32,
        y_off: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (x, "x"), (y, "y")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, xc, yc) = (w.raw, x.raw, y.raw);
        self.operate("q4_0_gemm", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_q4_0_gemm(
                    ctx,
                    wc,
                    xc,
                    yc,
                    rows,
                    cols,
                    batch,
                    x_off,
                    y_off,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    pub fn q4_1_gemv(
        &self,
        w: &MetalBuffer,
        x: &MetalBuffer,
        y: &MetalBuffer,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (x, "x"), (y, "y")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, xc, yc) = (w.raw, x.raw, y.raw);
        self.operate("q4_1_gemv", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_q4_1_gemv(ctx, wc, xc, yc, rows, cols, err.as_mut_ptr(), ERR_CAP)
            };
            (code, err)
        })
    }

    /// Dequantize one Q4_0 row into `out` at `out_off`.
    pub fn q4_1_row_f32(
        &self,
        w: &MetalBuffer,
        out: &MetalBuffer,
        row: u32,
        cols: u32,
        out_off: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (out, "out")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, oc) = (w.raw, out.raw);
        self.operate("q4_1_row_f32", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_q4_1_row_f32(
                    ctx,
                    wc,
                    oc,
                    row,
                    cols,
                    out_off,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Batched Q4_0 GEMM on the SIMD-group matrix units (f32 operands).
    #[allow(clippy::too_many_arguments)]
    pub fn q4_1_gemm_mma(
        &self,
        w: &MetalBuffer,
        x: &MetalBuffer,
        y: &MetalBuffer,
        rows: u32,
        cols: u32,
        batch: u32,
        x_off: u32,
        y_off: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (x, "x"), (y, "y")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, xc, yc) = (w.raw, x.raw, y.raw);
        self.operate("q4_1_gemm_mma", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_q4_1_gemm_mma(
                    ctx,
                    wc,
                    xc,
                    yc,
                    rows,
                    cols,
                    batch,
                    x_off,
                    y_off,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// [`Self::q4_1_gemm_mma`] with f16 operand tiles (metal-f16-act).
    #[allow(clippy::too_many_arguments)]
    pub fn q4_1_gemm_mma_f16op(
        &self,
        w: &MetalBuffer,
        x: &MetalBuffer,
        y: &MetalBuffer,
        rows: u32,
        cols: u32,
        batch: u32,
        x_off: u32,
        y_off: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (x, "x"), (y, "y")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, xc, yc) = (w.raw, x.raw, y.raw);
        self.operate("q4_1_gemm_mma_f16op", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_q4_1_gemm_mma_f16op(
                    ctx,
                    wc,
                    xc,
                    yc,
                    rows,
                    cols,
                    batch,
                    x_off,
                    y_off,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Q4_K (K-quant) matvec: `y[r] = dot(w_row_r, x)`; `w` holds
    /// 256-value super-blocks of 144 bytes, `cols` a multiple of 256.
    pub fn q4_k_gemv(
        &self,
        w: &MetalBuffer,
        x: &MetalBuffer,
        y: &MetalBuffer,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (x, "x"), (y, "y")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, xc, yc) = (w.raw, x.raw, y.raw);
        self.operate("q4_k_gemv", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_q4_k_gemv(ctx, wc, xc, yc, rows, cols, err.as_mut_ptr(), ERR_CAP)
            };
            (code, err)
        })
    }

    /// Q5_K (K-quant) matvec: `y[r] = dot(w_row_r, x)`; `w` holds
    /// 256-value super-blocks of 176 bytes, `cols` a multiple of 256.
    pub fn q5_k_gemv(
        &self,
        w: &MetalBuffer,
        x: &MetalBuffer,
        y: &MetalBuffer,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (x, "x"), (y, "y")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, xc, yc) = (w.raw, x.raw, y.raw);
        self.operate("q5_k_gemv", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_q5_k_gemv(ctx, wc, xc, yc, rows, cols, err.as_mut_ptr(), ERR_CAP)
            };
            (code, err)
        })
    }

    /// Q6_K (K-quant) matvec: `y[r] = dot(w_row_r, x)`; `w` holds
    /// 256-value super-blocks of 210 bytes, `cols` a multiple of 256.
    pub fn q6_k_gemv(
        &self,
        w: &MetalBuffer,
        x: &MetalBuffer,
        y: &MetalBuffer,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (x, "x"), (y, "y")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, xc, yc) = (w.raw, x.raw, y.raw);
        self.operate("q6_k_gemv", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_q6_k_gemv(ctx, wc, xc, yc, rows, cols, err.as_mut_ptr(), ERR_CAP)
            };
            (code, err)
        })
    }

    /// Dequantize one Q4_K row into `out` at `out_off`.
    pub fn q4_k_row_f32(
        &self,
        w: &MetalBuffer,
        out: &MetalBuffer,
        row: u32,
        cols: u32,
        out_off: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (out, "out")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, oc) = (w.raw, out.raw);
        self.operate("q4_k_row", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_q4_k_row_f32(
                    ctx,
                    wc,
                    oc,
                    row,
                    cols,
                    out_off,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }
    /// Dequantize one Q5_K row into `out` at `out_off`.
    pub fn q5_k_row_f32(
        &self,
        w: &MetalBuffer,
        out: &MetalBuffer,
        row: u32,
        cols: u32,
        out_off: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (out, "out")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, oc) = (w.raw, out.raw);
        self.operate("q4_k_row", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_q5_k_row_f32(
                    ctx,
                    wc,
                    oc,
                    row,
                    cols,
                    out_off,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Dequantize one Q6_K row into `out` at `out_off`.
    pub fn q6_k_row_f32(
        &self,
        w: &MetalBuffer,
        out: &MetalBuffer,
        row: u32,
        cols: u32,
        out_off: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (out, "out")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, oc) = (w.raw, out.raw);
        self.operate("q6_k_row", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_q6_k_row_f32(
                    ctx,
                    wc,
                    oc,
                    row,
                    cols,
                    out_off,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Batched Q4_K GEMV projection (`batch <= 32` rows of `x`).
    #[allow(clippy::too_many_arguments)]
    pub fn q4_k_gemm(
        &self,
        w: &MetalBuffer,
        x: &MetalBuffer,
        y: &MetalBuffer,
        rows: u32,
        cols: u32,
        batch: u32,
        x_off: u32,
        y_off: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (x, "x"), (y, "y")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, xc, yc) = (w.raw, x.raw, y.raw);
        self.operate("q4_k_gemm", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_q4_k_gemm(
                    ctx,
                    wc,
                    xc,
                    yc,
                    rows,
                    cols,
                    batch,
                    x_off,
                    y_off,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }
    /// Batched Q5_K GEMV projection (`batch <= 32` rows of `x`).
    #[allow(clippy::too_many_arguments)]
    pub fn q5_k_gemm(
        &self,
        w: &MetalBuffer,
        x: &MetalBuffer,
        y: &MetalBuffer,
        rows: u32,
        cols: u32,
        batch: u32,
        x_off: u32,
        y_off: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (x, "x"), (y, "y")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, xc, yc) = (w.raw, x.raw, y.raw);
        self.operate("q5_k_gemm", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_q5_k_gemm(
                    ctx,
                    wc,
                    xc,
                    yc,
                    rows,
                    cols,
                    batch,
                    x_off,
                    y_off,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Batched Q6_K GEMV projection (`batch <= 32` rows of `x`).
    #[allow(clippy::too_many_arguments)]
    pub fn q6_k_gemm(
        &self,
        w: &MetalBuffer,
        x: &MetalBuffer,
        y: &MetalBuffer,
        rows: u32,
        cols: u32,
        batch: u32,
        x_off: u32,
        y_off: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (x, "x"), (y, "y")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, xc, yc) = (w.raw, x.raw, y.raw);
        self.operate("q6_k_gemm", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_q6_k_gemm(
                    ctx,
                    wc,
                    xc,
                    yc,
                    rows,
                    cols,
                    batch,
                    x_off,
                    y_off,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Batched Q4_K GEMM on the SIMD-group matrix units (f32 operands).
    #[allow(clippy::too_many_arguments)]
    pub fn q4_k_gemm_mma(
        &self,
        w: &MetalBuffer,
        x: &MetalBuffer,
        y: &MetalBuffer,
        rows: u32,
        cols: u32,
        batch: u32,
        x_off: u32,
        y_off: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (x, "x"), (y, "y")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, xc, yc) = (w.raw, x.raw, y.raw);
        self.operate("q4_k_gemm_mma", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_q4_k_gemm_mma(
                    ctx,
                    wc,
                    xc,
                    yc,
                    rows,
                    cols,
                    batch,
                    x_off,
                    y_off,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }
    /// Batched Q5_K GEMM on the SIMD-group matrix units (f32 operands).
    #[allow(clippy::too_many_arguments)]
    pub fn q5_k_gemm_mma(
        &self,
        w: &MetalBuffer,
        x: &MetalBuffer,
        y: &MetalBuffer,
        rows: u32,
        cols: u32,
        batch: u32,
        x_off: u32,
        y_off: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (x, "x"), (y, "y")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, xc, yc) = (w.raw, x.raw, y.raw);
        self.operate("q5_k_gemm_mma", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_q5_k_gemm_mma(
                    ctx,
                    wc,
                    xc,
                    yc,
                    rows,
                    cols,
                    batch,
                    x_off,
                    y_off,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// [`Self::q4_k_gemm_mma`] with f16 operand tiles (metal-f16-act).
    #[allow(clippy::too_many_arguments)]
    pub fn q4_k_gemm_mma_f16op(
        &self,
        w: &MetalBuffer,
        x: &MetalBuffer,
        y: &MetalBuffer,
        rows: u32,
        cols: u32,
        batch: u32,
        x_off: u32,
        y_off: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (x, "x"), (y, "y")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, xc, yc) = (w.raw, x.raw, y.raw);
        self.operate("q4_k_gemm_mma_f16op", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_q4_k_gemm_mma_f16op(
                    ctx,
                    wc,
                    xc,
                    yc,
                    rows,
                    cols,
                    batch,
                    x_off,
                    y_off,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }
    /// [`Self::q4_k_gemm_mma`] with f16 operand tiles (metal-f16-act).
    #[allow(clippy::too_many_arguments)]
    pub fn q5_k_gemm_mma_f16op(
        &self,
        w: &MetalBuffer,
        x: &MetalBuffer,
        y: &MetalBuffer,
        rows: u32,
        cols: u32,
        batch: u32,
        x_off: u32,
        y_off: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (x, "x"), (y, "y")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, xc, yc) = (w.raw, x.raw, y.raw);
        self.operate("q5_k_gemm_mma_f16op", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_q5_k_gemm_mma_f16op(
                    ctx,
                    wc,
                    xc,
                    yc,
                    rows,
                    cols,
                    batch,
                    x_off,
                    y_off,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Batched Q6_K GEMM on the SIMD-group matrix units (f32 operands).
    #[allow(clippy::too_many_arguments)]
    pub fn q6_k_gemm_mma(
        &self,
        w: &MetalBuffer,
        x: &MetalBuffer,
        y: &MetalBuffer,
        rows: u32,
        cols: u32,
        batch: u32,
        x_off: u32,
        y_off: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (x, "x"), (y, "y")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, xc, yc) = (w.raw, x.raw, y.raw);
        self.operate("q6_k_gemm_mma", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_q6_k_gemm_mma(
                    ctx,
                    wc,
                    xc,
                    yc,
                    rows,
                    cols,
                    batch,
                    x_off,
                    y_off,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// [`Self::q6_k_gemm_mma`] with f16 operand tiles (metal-f16-act).
    #[allow(clippy::too_many_arguments)]
    pub fn q6_k_gemm_mma_f16op(
        &self,
        w: &MetalBuffer,
        x: &MetalBuffer,
        y: &MetalBuffer,
        rows: u32,
        cols: u32,
        batch: u32,
        x_off: u32,
        y_off: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (x, "x"), (y, "y")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, xc, yc) = (w.raw, x.raw, y.raw);
        self.operate("q6_k_gemm_mma_f16op", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_q6_k_gemm_mma_f16op(
                    ctx,
                    wc,
                    xc,
                    yc,
                    rows,
                    cols,
                    batch,
                    x_off,
                    y_off,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Per-row Q4_0 GEMM in slices of at most 32 tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn q4_1_gemm(
        &self,
        w: &MetalBuffer,
        x: &MetalBuffer,
        y: &MetalBuffer,
        rows: u32,
        cols: u32,
        batch: u32,
        x_off: u32,
        y_off: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (x, "x"), (y, "y")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, xc, yc) = (w.raw, x.raw, y.raw);
        self.operate("q4_1_gemm", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_q4_1_gemm(
                    ctx,
                    wc,
                    xc,
                    yc,
                    rows,
                    cols,
                    batch,
                    x_off,
                    y_off,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Open a grouped-encoding scope: subsequent operations encode into one
    /// command buffer, committed (and completion-tracked) by `end_group`
    /// instead of one command buffer per operator.
    pub fn begin_group(&self) -> Result<()> {
        self.operate("begin_group", |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: caller holds the lock; ctx is valid.
            let code = unsafe { imp::ch_metal_begin_group(ctx, err.as_mut_ptr(), ERR_CAP) };
            (code, err)
        })
    }

    /// Commit the open group: one command buffer, one completion.
    pub fn end_group(&self) -> Result<()> {
        self.operate("end_group", |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: caller holds the lock; ctx is valid.
            let code = unsafe { imp::ch_metal_end_group(ctx, err.as_mut_ptr(), ERR_CAP) };
            (code, err)
        })
    }

    /// Discard the open group's work without committing it (cancellation at
    /// a step boundary; no partial GPU work is ever submitted).
    pub fn abort_group(&self) -> Result<()> {
        self.operate("abort_group", |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: caller holds the lock; ctx is valid.
            let code = unsafe { imp::ch_metal_abort_group(ctx, err.as_mut_ptr(), ERR_CAP) };
            (code, err)
        })
    }

    /// Q35-2A: one decode step of the depthwise causal convolution
    /// (`hist` = previous kernel-1 rows channel-major; `w` in GGUF order,
    /// taps fastest). Returns the convolution output row in `y`.
    pub fn qwen35_conv_step(
        &self,
        hist: &MetalBuffer,
        x: &MetalBuffer,
        w: &MetalBuffer,
        y: &MetalBuffer,
        channels: u32,
        kernel: u32,
    ) -> Result<()> {
        for buffer in [hist, x, w, y] {
            self.check_buffer(buffer)?;
        }
        let (hc, xc, wc, yc) = (hist.raw, x.raw, w.raw, y.raw);
        self.operate("qwen35_conv_step", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_qwen35_conv_step(
                    ctx,
                    hc,
                    xc,
                    wc,
                    yc,
                    channels,
                    kernel,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Q35-2A: advance the convolution history (shift down, append `x`).
    pub fn qwen35_conv_shift(
        &self,
        hist: &MetalBuffer,
        x: &MetalBuffer,
        channels: u32,
        kernel: u32,
    ) -> Result<()> {
        for buffer in [hist, x] {
            self.check_buffer(buffer)?;
        }
        let (hc, xc) = (hist.raw, x.raw);
        self.operate("qwen35_conv_shift", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_qwen35_conv_shift(
                    ctx,
                    hc,
                    xc,
                    channels,
                    kernel,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Q35-2A: per-head L2 norm with the epsilon inside the root.
    pub fn qwen35_l2norm_heads(
        &self,
        x: &MetalBuffer,
        y: &MetalBuffer,
        rows: u32,
        cols: u32,
        eps: f32,
    ) -> Result<()> {
        self.check_pair(x, y)?;
        let (xc, yc) = (x.raw, y.raw);
        self.operate("qwen35_l2norm_heads", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_qwen35_l2norm_heads(
                    ctx,
                    xc,
                    yc,
                    rows,
                    cols,
                    eps,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Q35-2A: per-head sigmoid beta and `ssm_a * softplus(alpha + dt)`.
    #[allow(clippy::too_many_arguments)] // mirrors the C ABI arity
    pub fn qwen35_beta_decay(
        &self,
        raw_beta: &MetalBuffer,
        alpha: &MetalBuffer,
        dt_bias: &MetalBuffer,
        ssm_a: &MetalBuffer,
        beta_out: &MetalBuffer,
        gate_out: &MetalBuffer,
        n: u32,
    ) -> Result<()> {
        for buffer in [raw_beta, alpha, dt_bias, ssm_a, beta_out, gate_out] {
            self.check_buffer(buffer)?;
        }
        let (bc, ac, dc, sc, boc, goc) = (
            raw_beta.raw,
            alpha.raw,
            dt_bias.raw,
            ssm_a.raw,
            beta_out.raw,
            gate_out.raw,
        );
        self.operate("qwen35_beta_decay", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_qwen35_beta_decay(
                    ctx,
                    bc,
                    ac,
                    dc,
                    sc,
                    boc,
                    goc,
                    n,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Q35-2A: one token of the delta rule; `state` [heads, k_dim, v_dim]
    /// f32 is updated in place.
    #[allow(clippy::too_many_arguments)]
    pub fn qwen35_gdn_step(
        &self,
        q: &MetalBuffer,
        k: &MetalBuffer,
        v: &MetalBuffer,
        gate: &MetalBuffer,
        beta: &MetalBuffer,
        state: &MetalBuffer,
        out: &MetalBuffer,
        heads: u32,
        k_dim: u32,
        v_dim: u32,
        q_scale: f32,
    ) -> Result<()> {
        for buffer in [q, k, v, gate, beta, state, out] {
            self.check_buffer(buffer)?;
        }
        let (qc, kc, vc, gc, bc, sc, oc) =
            (q.raw, k.raw, v.raw, gate.raw, beta.raw, state.raw, out.raw);
        self.operate("qwen35_gdn_step", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_qwen35_gdn_step(
                    ctx,
                    qc,
                    kc,
                    vc,
                    gc,
                    bc,
                    sc,
                    oc,
                    heads,
                    k_dim,
                    v_dim,
                    q_scale,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Q35-2A: gated output normalization (RMS norm with weights x SiLU(z)).
    #[allow(clippy::too_many_arguments)] // mirrors the C ABI arity
    pub fn qwen35_gated_norm(
        &self,
        o: &MetalBuffer,
        z: &MetalBuffer,
        weight: &MetalBuffer,
        out: &MetalBuffer,
        rows: u32,
        cols: u32,
        eps: f32,
    ) -> Result<()> {
        for buffer in [o, z, weight, out] {
            self.check_buffer(buffer)?;
        }
        let (oc, zc, wc, yc) = (o.raw, z.raw, weight.raw, out.raw);
        self.operate("qwen35_gated_norm", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_qwen35_gated_norm(
                    ctx,
                    oc,
                    zc,
                    wc,
                    yc,
                    rows,
                    cols,
                    eps,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Q35-2B: split the joint Q projection into q and gate planes.
    #[allow(clippy::too_many_arguments)] // mirrors the C ABI arity
    pub fn qwen35_q_gate_split(
        &self,
        qg: &MetalBuffer,
        q_out: &MetalBuffer,
        gate_out: &MetalBuffer,
        heads: u32,
        head_dim: u32,
    ) -> Result<()> {
        for buffer in [qg, q_out, gate_out] {
            self.check_buffer(buffer)?;
        }
        let (gc, qc, tc) = (qg.raw, q_out.raw, gate_out.raw);
        self.operate("qwen35_q_gate_split", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_qwen35_q_gate_split(
                    ctx,
                    gc,
                    qc,
                    tc,
                    heads,
                    head_dim,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Q35-2B: partial split-half RoPE over the first `n_rot` dims.
    #[allow(clippy::too_many_arguments)] // mirrors the C ABI arity
    pub fn qwen35_rope_partial(
        &self,
        q: &MetalBuffer,
        k: &MetalBuffer,
        inv_freq: &MetalBuffer,
        pos: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        n_rot: u32,
    ) -> Result<()> {
        for buffer in [q, k, inv_freq] {
            self.check_buffer(buffer)?;
        }
        let (qc, kc, fc) = (q.raw, k.raw, inv_freq.raw);
        self.operate("qwen35_rope_partial", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_qwen35_rope_partial(
                    ctx,
                    qc,
                    kc,
                    fc,
                    pos,
                    n_q_heads,
                    n_kv_heads,
                    head_dim,
                    n_rot,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Q35-2B: store K/V rows as true packed f16 entries.
    #[allow(clippy::too_many_arguments)] // mirrors the C ABI arity
    pub fn qwen35_kv_store_f16(
        &self,
        k_src: &MetalBuffer,
        v_src: &MetalBuffer,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        pos: u32,
        cap: u32,
        head_dim: u32,
        kv_heads: u32,
    ) -> Result<()> {
        for buffer in [k_src, v_src, k_cache, v_cache] {
            self.check_buffer(buffer)?;
        }
        let (ks, vs, kc2, vc2) = (k_src.raw, v_src.raw, k_cache.raw, v_cache.raw);
        self.operate("qwen35_kv_store_f16", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_qwen35_kv_store_f16(
                    ctx,
                    ks,
                    vs,
                    kc2,
                    vc2,
                    pos,
                    cap,
                    head_dim,
                    kv_heads,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Q35-2B: causal GQA attention over the packed f16 cache.
    #[allow(clippy::too_many_arguments)] // mirrors the C ABI arity
    pub fn qwen35_attention_f16(
        &self,
        q: &MetalBuffer,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        out: &MetalBuffer,
        scratch: &MetalBuffer,
        heads: u32,
        pos: u32,
        cap: u32,
        head_dim: u32,
        group: u32,
        scale: f32,
    ) -> Result<()> {
        for buffer in [q, k_cache, v_cache, out, scratch] {
            self.check_buffer(buffer)?;
        }
        let (qc, kc, vc, oc, sc) = (q.raw, k_cache.raw, v_cache.raw, out.raw, scratch.raw);
        self.operate("qwen35_attention_f16", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_qwen35_attention_f16(
                    ctx,
                    qc,
                    kc,
                    vc,
                    oc,
                    sc,
                    heads,
                    pos,
                    cap,
                    head_dim,
                    group,
                    scale,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Q35-2B: apply the sigmoid output gate to the attention result.
    pub fn qwen35_attn_gate(&self, attn: &MetalBuffer, gate: &MetalBuffer, n: u32) -> Result<()> {
        self.check_pair(attn, gate)?;
        let (ac, gc) = (attn.raw, gate.raw);
        self.operate("qwen35_attn_gate", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_qwen35_attn_gate(ctx, ac, gc, n, err.as_mut_ptr(), ERR_CAP)
            };
            (code, err)
        })
    }

    /// Q35-2B: silu in place (conv output activation).
    pub fn qwen35_silu(&self, x: &MetalBuffer, n: u32) -> Result<()> {
        self.check_buffer(x)?;
        let xc = x.raw;
        self.operate("qwen35_silu", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handle was validated against this context.
            let code = unsafe { imp::ch_metal_qwen35_silu(ctx, xc, n, err.as_mut_ptr(), ERR_CAP) };
            (code, err)
        })
    }

    /// Q35-2B: split the conv output into q, k, v planes.
    pub fn qwen35_split_qkv(
        &self,
        y: &MetalBuffer,
        q: &MetalBuffer,
        k: &MetalBuffer,
        v: &MetalBuffer,
        width: u32,
    ) -> Result<()> {
        for buffer in [y, q, k, v] {
            self.check_buffer(buffer)?;
        }
        let (yc, qc, kc, vc) = (y.raw, q.raw, k.raw, v.raw);
        self.operate("qwen35_split_qkv", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_qwen35_split_qkv(
                    ctx,
                    yc,
                    qc,
                    kc,
                    vc,
                    width,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Dequantize one packed Q8_0 matrix row to f32 at `out_off` elements.
    pub fn q8_0_row(
        &self,
        w: &MetalBuffer,
        out: &MetalBuffer,
        row: u32,
        cols: u32,
        out_off: u32,
    ) -> Result<()> {
        self.check_pair(w, out)?;
        let (wc, oc) = (w.raw, out.raw);
        self.operate("q8_0_row", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_q8_0_row_f32(
                    ctx,
                    wc,
                    oc,
                    row,
                    cols,
                    out_off,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// F16 matvec (fixture/F16-twin artifacts).
    pub fn f16_gemv(
        &self,
        w: &MetalBuffer,
        x: &MetalBuffer,
        y: &MetalBuffer,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (x, "x"), (y, "y")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, xc, yc) = (w.raw, x.raw, y.raw);
        self.operate("f16_gemv", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_f16_gemv(ctx, wc, xc, yc, rows, cols, err.as_mut_ptr(), ERR_CAP)
            };
            (code, err)
        })
    }
    /// F32 matvec (unsloth K-quant GDN projections) (fixture/F16-twin artifacts).
    pub fn f32_gemv(
        &self,
        w: &MetalBuffer,
        x: &MetalBuffer,
        y: &MetalBuffer,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (x, "x"), (y, "y")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, xc, yc) = (w.raw, x.raw, y.raw);
        self.operate("f32_gemv", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_f32_gemv(ctx, wc, xc, yc, rows, cols, err.as_mut_ptr(), ERR_CAP)
            };
            (code, err)
        })
    }

    /// Dequantize one F16 matrix row to f32 at `out_off` elements.
    pub fn f16_row(
        &self,
        w: &MetalBuffer,
        out: &MetalBuffer,
        row: u32,
        cols: u32,
        out_off: u32,
    ) -> Result<()> {
        self.check_pair(w, out)?;
        let (wc, oc) = (w.raw, out.raw);
        self.operate("f16_row", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_f16_row_f32(
                    ctx,
                    wc,
                    oc,
                    row,
                    cols,
                    out_off,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Row-wise RMSNorm: y[row] = rmsnorm(x[row], weight, eps).
    pub fn rmsnorm(
        &self,
        x: &MetalBuffer,
        weight: &MetalBuffer,
        y: &MetalBuffer,
        rows: u32,
        cols: u32,
        eps: f32,
    ) -> Result<()> {
        for (buffer, name) in [(x, "x"), (weight, "weight"), (y, "y")] {
            self.check_owned(buffer, name)?;
        }
        let (xc, wc, yc) = (x.raw, weight.raw, y.raw);
        self.operate("rmsnorm", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_rmsnorm_f32(
                    ctx,
                    xc,
                    wc,
                    yc,
                    rows,
                    cols,
                    eps,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// y[row] = rmsnorm(x[row], weight) + res[row]: the fused post-block
    /// norm + residual add. Replaces the rmsnorm + axpy pair (which read
    /// and wrote the row three times) with one pass: reads x and res,
    /// writes y. Per-row arithmetic mirrors [`Self::rmsnorm`], then adds
    /// the residual elementwise exactly like [`Self::f32_axpy`] with
    /// alpha 1. Both engine paths that the bit-identity gates compare use
    /// this kernel, so the pair's numerics stay stable across chunk and
    /// per-token execution.
    #[allow(clippy::too_many_arguments)]
    pub fn norm_add(
        &self,
        x: &MetalBuffer,
        weight: &MetalBuffer,
        res: &MetalBuffer,
        y: &MetalBuffer,
        rows: u32,
        cols: u32,
        eps: f32,
    ) -> Result<()> {
        for (buffer, name) in [(x, "x"), (weight, "weight"), (res, "res"), (y, "y")] {
            self.check_owned(buffer, name)?;
        }
        let (xc, wc, rc, yc) = (x.raw, weight.raw, res.raw, y.raw);
        self.operate("norm_add", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_norm_add_f32(
                    ctx,
                    xc,
                    wc,
                    rc,
                    yc,
                    rows,
                    cols,
                    eps,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// One launch for the per-head Q/K RMS norms of an attention core:
    /// rows `[0, q_rows)` normalize `q` with `q_weight`, rows
    /// `[q_rows, q_rows + k_rows)` normalize `k` with `k_weight`.
    /// Per-row arithmetic is exactly [`Self::rmsnorm`]'s (no add, so no
    /// contraction): bit-identical to the two rmsnorm launches it
    /// replaces.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm(
        &self,
        q: &MetalBuffer,
        q_weight: &MetalBuffer,
        q_out: &MetalBuffer,
        k: &MetalBuffer,
        k_weight: &MetalBuffer,
        k_out: &MetalBuffer,
        q_rows: u32,
        k_rows: u32,
        cols: u32,
        eps: f32,
    ) -> Result<()> {
        for (buffer, name) in [
            (q, "q"),
            (q_weight, "q_weight"),
            (q_out, "q_out"),
            (k, "k"),
            (k_weight, "k_weight"),
            (k_out, "k_out"),
        ] {
            self.check_owned(buffer, name)?;
        }
        let (qc, qwc, qoc, kc, kwc, koc) = (
            q.raw,
            q_weight.raw,
            q_out.raw,
            k.raw,
            k_weight.raw,
            k_out.raw,
        );
        self.operate("qk_norm", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_qk_norm_f32(
                    ctx,
                    qc,
                    qwc,
                    qoc,
                    kc,
                    kwc,
                    koc,
                    q_rows,
                    k_rows,
                    cols,
                    eps,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// out[i] = silu(gate[i]) * up[i].
    pub fn silu_mul(
        &self,
        gate: &MetalBuffer,
        up: &MetalBuffer,
        out: &MetalBuffer,
        n: u32,
    ) -> Result<()> {
        for (buffer, name) in [(gate, "gate"), (up, "up"), (out, "out")] {
            self.check_owned(buffer, name)?;
        }
        let (gc, uc, oc) = (gate.raw, up.raw, out.raw);
        self.operate("silu_mul", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_silu_mul_f32(ctx, gc, uc, oc, n, err.as_mut_ptr(), ERR_CAP)
            };
            (code, err)
        })
    }

    /// GeGLU gate: `out[i] = gelu_tanh(gate[i]) * up[i]` (ggml's tanh form).
    pub fn gelu_tanh_mul(
        &self,
        gate: &MetalBuffer,
        up: &MetalBuffer,
        out: &MetalBuffer,
        n: u32,
    ) -> Result<()> {
        for (buffer, name) in [(gate, "gate"), (up, "up"), (out, "out")] {
            self.check_owned(buffer, name)?;
        }
        let (gc, uc, oc) = (gate.raw, up.raw, out.raw);
        self.operate("gelu_tanh_mul", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_gelu_tanh_mul_f32(ctx, gc, uc, oc, n, err.as_mut_ptr(), ERR_CAP)
            };
            (code, err)
        })
    }

    /// OpenAI SwiGLU (`gpt-oss` / `minimax-m3`):
    /// `x = min(gate[i], limit); y = clamp(up[i], -limit, limit);`
    /// `out[i] = (x / (1 + exp(-alpha * x))) * (y + 1)`.
    pub fn swiglu_oai_mul(
        &self,
        gate: &MetalBuffer,
        up: &MetalBuffer,
        out: &MetalBuffer,
        n: u32,
        alpha: f32,
        limit: f32,
    ) -> Result<()> {
        for (buffer, name) in [(gate, "gate"), (up, "up"), (out, "out")] {
            self.check_owned(buffer, name)?;
        }
        let (gc, uc, oc) = (gate.raw, up.raw, out.raw);
        self.operate("swiglu_oai_mul", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_swiglu_oai_mul_f32(
                    ctx,
                    gc,
                    uc,
                    oc,
                    n,
                    alpha,
                    limit,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// SiTU gated activation (`inkling2`):
    /// `out[i] = (beta * tanh(gate[i] / beta) * sigmoid(gate[i])) * (lb > 0 ? lb * tanh(up[i] / lb) : up[i])`.
    pub fn situ_mul(
        &self,
        gate: &MetalBuffer,
        up: &MetalBuffer,
        out: &MetalBuffer,
        n: u32,
        beta: f32,
        linear_beta: f32,
    ) -> Result<()> {
        for (buffer, name) in [(gate, "gate"), (up, "up"), (out, "out")] {
            self.check_owned(buffer, name)?;
        }
        let (gc, uc, oc) = (gate.raw, up.raw, out.raw);
        self.operate("situ_mul", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_situ_mul_f32(
                    ctx,
                    gc,
                    uc,
                    oc,
                    n,
                    beta,
                    linear_beta,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Clamped SwiGLU gated activation (`glm5-next` / `deepseek4` / `deepseek41`):
    /// `g = min(gate[i], limit); u = clamp(up[i], -limit, limit); out[i] = silu(g) * u`.
    pub fn swiglu_clamp_mul(
        &self,
        gate: &MetalBuffer,
        up: &MetalBuffer,
        out: &MetalBuffer,
        n: u32,
        limit: f32,
    ) -> Result<()> {
        for (buffer, name) in [(gate, "gate"), (up, "up"), (out, "out")] {
            self.check_owned(buffer, name)?;
        }
        let (gc, uc, oc) = (gate.raw, up.raw, out.raw);
        self.operate("swiglu_clamp_mul", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_swiglu_clamp_mul_f32(
                    ctx,
                    gc,
                    uc,
                    oc,
                    n,
                    limit,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Logit softcapping (`gemma4` / `inkling2`): `x[i] = cap * tanh(x[i] / cap)`.
    pub fn f32_softcap(&self, x: &MetalBuffer, n: u32, cap: f32) -> Result<()> {
        self.check_owned(x, "x")?;
        let xc = x.raw;
        self.operate("f32_softcap", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handle was validated against this context.
            let code =
                unsafe { imp::ch_metal_f32_softcap(ctx, xc, n, cap, err.as_mut_ptr(), ERR_CAP) };
            (code, err)
        })
    }

    /// Causal/SWA attention with learned per-head attention sinks (`gpt-oss`).
    /// `kv_fmt`: `0 = F16`, `1 = F32`, `2 = Q8_0`.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_sinks_chunk(
        &self,
        q: &MetalBuffer,
        k_cache: &MetalBuffer,
        v_cache: &MetalBuffer,
        out: &MetalBuffer,
        scratch: &MetalBuffer,
        sinks: &MetalBuffer,
        heads: u32,
        pos0: u32,
        cap: u32,
        head_dim: u32,
        group: u32,
        scale: f32,
        n: u32,
        window: u32,
        kv_fmt: u32,
    ) -> Result<()> {
        for (buffer, name) in [
            (q, "q"),
            (k_cache, "k_cache"),
            (v_cache, "v_cache"),
            (out, "out"),
            (scratch, "scratch"),
            (sinks, "sinks"),
        ] {
            self.check_owned(buffer, name)?;
        }
        let (qc, kc, vc, oc, sc, skc) = (
            q.raw,
            k_cache.raw,
            v_cache.raw,
            out.raw,
            scratch.raw,
            sinks.raw,
        );
        self.operate("attention_sinks_chunk", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_attention_sinks_chunk(
                    ctx,
                    qc,
                    kc,
                    vc,
                    oc,
                    sc,
                    skc,
                    heads,
                    pos0,
                    cap,
                    head_dim,
                    group,
                    scale,
                    n,
                    window,
                    kv_fmt,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// [`Self::q8_0_gemm`] for batch 1..=[`GEMM_MMA_MAX_BATCH`] on the
    /// SIMD-group matrix units (f32 tiles), one launch for the whole batch.
    /// Tolerance-qualified against the CPU reference; not bit-identical to
    /// the GEMV (different summation order).
    #[allow(clippy::too_many_arguments)]
    pub fn q8_0_gemm_mma(
        &self,
        w: &MetalBuffer,
        x: &MetalBuffer,
        y: &MetalBuffer,
        rows: u32,
        cols: u32,
        batch: u32,
        x_off: u32,
        y_off: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (x, "x"), (y, "y")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, xc, yc) = (w.raw, x.raw, y.raw);
        self.operate("q8_0_gemm_mma", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_q8_0_gemm_mma(
                    ctx,
                    wc,
                    xc,
                    yc,
                    rows,
                    cols,
                    batch,
                    x_off,
                    y_off,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// [`Self::q8_0_gemm_mma`] with f16 operand tiles: the declared
    /// `metal-f16-act` profile (ADR-010) — dequantized weights and
    /// activations are rounded to half when staged, the matrix multiply
    /// runs in half, accumulation stays f32 (llama.cpp `kernel_mul_mm`
    /// numerics). Tolerance-qualified separately against the f32
    /// reference.
    #[allow(clippy::too_many_arguments)]
    pub fn q8_0_gemm_mma_f16op(
        &self,
        w: &MetalBuffer,
        x: &MetalBuffer,
        y: &MetalBuffer,
        rows: u32,
        cols: u32,
        batch: u32,
        x_off: u32,
        y_off: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (x, "x"), (y, "y")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, xc, yc) = (w.raw, x.raw, y.raw);
        self.operate("q8_0_gemm_mma_f16op", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_q8_0_gemm_mma_f16op(
                    ctx,
                    wc,
                    xc,
                    yc,
                    rows,
                    cols,
                    batch,
                    x_off,
                    y_off,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Batched packed Q8_0 GEMM: Y[b, :] = W . X[b, :] for b < batch.
    /// Per-token accumulation matches the single-token GEMV, so batch=1 is
    /// bit-identical to it.
    #[allow(clippy::too_many_arguments)]
    pub fn q8_0_gemm(
        &self,
        w: &MetalBuffer,
        x: &MetalBuffer,
        y: &MetalBuffer,
        rows: u32,
        cols: u32,
        batch: u32,
        x_off: u32,
        y_off: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (x, "x"), (y, "y")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, xc, yc) = (w.raw, x.raw, y.raw);
        self.operate("q8_0_gemm", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_q8_0_gemm(
                    ctx,
                    wc,
                    xc,
                    yc,
                    rows,
                    cols,
                    batch,
                    x_off,
                    y_off,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Batched F16 GEMM.
    #[allow(clippy::too_many_arguments)]
    pub fn f16_gemm(
        &self,
        w: &MetalBuffer,
        x: &MetalBuffer,
        y: &MetalBuffer,
        rows: u32,
        cols: u32,
        batch: u32,
        x_off: u32,
        y_off: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (x, "x"), (y, "y")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, xc, yc) = (w.raw, x.raw, y.raw);
        self.operate("f16_gemm", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_f16_gemm(
                    ctx,
                    wc,
                    xc,
                    yc,
                    rows,
                    cols,
                    batch,
                    x_off,
                    y_off,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }
    /// Mid-batch F32 GEMV projection (`batch <= 32` rows of `x`).
    #[allow(clippy::too_many_arguments)]
    pub fn f32_gemm(
        &self,
        w: &MetalBuffer,
        x: &MetalBuffer,
        y: &MetalBuffer,
        rows: u32,
        cols: u32,
        batch: u32,
        x_off: u32,
        y_off: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (x, "x"), (y, "y")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, xc, yc) = (w.raw, x.raw, y.raw);
        self.operate("f32_gemm", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_f32_gemm(
                    ctx,
                    wc,
                    xc,
                    yc,
                    rows,
                    cols,
                    batch,
                    x_off,
                    y_off,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }
    /// F32 mul_mm on the SIMD-group matrix units (f32 operands); the
    /// unsloth K-quant GDN projections' prefill path.
    #[allow(clippy::too_many_arguments)]
    pub fn f32_gemm_mma(
        &self,
        w: &MetalBuffer,
        x: &MetalBuffer,
        y: &MetalBuffer,
        rows: u32,
        cols: u32,
        batch: u32,
        x_off: u32,
        y_off: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (x, "x"), (y, "y")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, xc, yc) = (w.raw, x.raw, y.raw);
        self.operate("f32_gemm_mma", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_f32_gemm_mma(
                    ctx,
                    wc,
                    xc,
                    yc,
                    rows,
                    cols,
                    batch,
                    x_off,
                    y_off,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }
    /// [`Self::f32_gemm_mma`] with f16 operand tiles (metal-f16-act).
    #[allow(clippy::too_many_arguments)]
    pub fn f32_gemm_mma_f16op(
        &self,
        w: &MetalBuffer,
        x: &MetalBuffer,
        y: &MetalBuffer,
        rows: u32,
        cols: u32,
        batch: u32,
        x_off: u32,
        y_off: u32,
    ) -> Result<()> {
        for (buffer, name) in [(w, "weights"), (x, "x"), (y, "y")] {
            self.check_owned(buffer, name)?;
        }
        let (wc, xc, yc) = (w.raw, x.raw, y.raw);
        self.operate("f32_gemm_mma_f16op", move |ctx| {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handles were validated against this context.
            let code = unsafe {
                imp::ch_metal_f32_gemm_mma_f16op(
                    ctx,
                    wc,
                    xc,
                    yc,
                    rows,
                    cols,
                    batch,
                    x_off,
                    y_off,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            (code, err)
        })
    }

    /// Block until every committed dispatch has completed.
    pub fn fence(&self) -> Result<()> {
        self.operate("fence", |_ctx| {
            #[cfg(target_os = "macos")]
            {
                let mut err = [0 as c_char; ERR_CAP];
                // SAFETY: caller holds the lock; raw is valid.
                let code = unsafe { imp::ch_metal_fence(_ctx, err.as_mut_ptr(), ERR_CAP) };
                (code, err)
            }
            #[cfg(not(target_os = "macos"))]
            {
                (0, [0 as c_char; ERR_CAP])
            }
        })
    }

    fn check_owned(&self, buffer: &MetalBuffer, name: &str) -> Result<()> {
        if !Arc::ptr_eq(&self.inner, &buffer.ctx) {
            return Err(BawleyError::new(
                ErrorCode::InvalidRequest,
                format!("Metal {name} buffer belongs to a different context"),
            ));
        }
        Ok(())
    }

    fn check_pair(&self, x: &MetalBuffer, y: &MetalBuffer) -> Result<()> {
        self.check_owned(x, "input")?;
        self.check_owned(y, "output")
    }

    fn check_buffer(&self, x: &MetalBuffer) -> Result<()> {
        self.check_owned(x, "buffer")
    }
}

/// RAII GPU buffer handle. Holds its context alive; releases the device
/// allocation on drop.
pub struct MetalBuffer {
    ctx: Arc<ContextInner>,
    #[cfg(target_os = "macos")]
    raw: *mut imp::TmMetalBuffer,
}

// SAFETY: same discipline as ContextInner — every ABI call goes through the
// context lock, and the buffer's own handle is only used inside those calls
// or while the holder has exclusive access.
unsafe impl Send for MetalBuffer {}
unsafe impl Sync for MetalBuffer {}

impl MetalBuffer {
    pub fn len(&self) -> usize {
        #[cfg(target_os = "macos")]
        unsafe {
            imp::ch_metal_buffer_len(self.ctx.raw, self.raw)
        }
        #[cfg(not(target_os = "macos"))]
        {
            0
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Host -> device copy (shared buffers only).
    /// Zero `len` bytes at `offset` without a host staging allocation:
    /// shared storage is zeroed in place, private storage uses a GPU fill.
    pub fn zero(&self, offset: usize, len: usize) -> Result<()> {
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (offset, len);
            return Err(BawleyError::new(ErrorCode::Unavailable, "no Metal"));
        }
        #[cfg(target_os = "macos")]
        {
            let _guard = self.ctx.lock.lock().expect("metal lock");
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: raw handle was validated against this context.
            let code = unsafe {
                imp::ch_metal_buffer_zero(
                    self.ctx.raw,
                    self.raw,
                    offset,
                    len,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            if code != 0 {
                return Err(metal_error(code, err_text(&err), "buffer_zero"));
            }
            Ok(())
        }
    }

    pub fn upload(&self, offset: usize, data: &[u8]) -> Result<()> {
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (offset, data);
            return Err(BawleyError::new(ErrorCode::Unavailable, "no Metal"));
        }
        #[cfg(target_os = "macos")]
        {
            let _guard = self.ctx.lock.lock().expect("metal lock");
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: handles valid; data slice pointer/len valid for read.
            let code = unsafe {
                imp::ch_metal_upload(
                    self.ctx.raw,
                    self.raw,
                    offset,
                    data.as_ptr() as *const c_void,
                    data.len(),
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            if code != 0 {
                return Err(metal_error(code, err_text(&err), "upload"));
            }
            Ok(())
        }
    }

    /// Device -> host copy (shared buffers only).
    pub fn download(&self, offset: usize, dst: &mut [u8]) -> Result<()> {
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (offset, dst);
            return Err(BawleyError::new(ErrorCode::Unavailable, "no Metal"));
        }
        #[cfg(target_os = "macos")]
        {
            let _guard = self.ctx.lock.lock().expect("metal lock");
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: handles valid; dst slice pointer/len valid for write.
            let code = unsafe {
                imp::ch_metal_download(
                    self.ctx.raw,
                    self.raw,
                    offset,
                    dst.as_mut_ptr() as *mut c_void,
                    dst.len(),
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            if code != 0 {
                return Err(metal_error(code, err_text(&err), "download"));
            }
            Ok(())
        }
    }

    /// Copy `dst.len()` bytes from `offset` once the first
    /// `completed_target` committed command buffers have completed, without
    /// waiting for later work. The caller guarantees no later in-flight work
    /// touches this range (pipelined decode reads the token slot of a step
    /// while the next step, writing the other slot, runs).
    pub fn download_after(
        &self,
        offset: usize,
        dst: &mut [u8],
        completed_target: u64,
    ) -> Result<()> {
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (offset, dst, completed_target);
            return Err(BawleyError::new(ErrorCode::Unavailable, "no Metal"));
        }
        #[cfg(target_os = "macos")]
        {
            let mut err = [0 as c_char; ERR_CAP];
            // SAFETY: handles valid; dst slice pointer/len valid for write.
            // No lock: the wait must not block encoding of later work, and
            // the call only reads atomics and the shared contents.
            let code = unsafe {
                imp::ch_metal_download_after(
                    self.ctx.raw,
                    self.raw,
                    offset,
                    dst.as_mut_ptr() as *mut c_void,
                    dst.len(),
                    completed_target,
                    err.as_mut_ptr(),
                    ERR_CAP,
                )
            };
            if code != 0 {
                return Err(metal_error(code, err_text(&err), "download_after"));
            }
            Ok(())
        }
    }
}

#[cfg(target_os = "macos")]
impl Drop for MetalBuffer {
    fn drop(&mut self) {
        let _guard = self.ctx.lock.lock().expect("metal lock");
        // SAFETY: created by ch_metal_buffer_new against this context; freed
        // exactly once because Drop runs once.
        unsafe { imp::ch_metal_buffer_free(self.ctx.raw, self.raw) };
    }
}

#[cfg(test)]
mod tests;
