//! BawleyCore: experimental custom native executor (ADR-005).
//!
//! Stage 0 is deliberately narrow and honest: dense Qwen3 GGUF artifacts,
//! scalar f32 reference kernels, bounded weight streaming through a block
//! loader with explicit buffer ownership and fence-based release. It is the
//! numerical oracle later Metal kernels are validated against, and the
//! vehicle for proving the 8 GB streaming architecture before optimizing it.
//!
//! BawleyCore never changes the model: same artifact (identity-verified),
//! same token IDs, same declared numerical profile. Custom Metal kernels are
//! added only after profiling identifies measurable gaps.

pub mod completion;
pub mod encoder;
pub mod engine;
pub mod forward;
pub mod kernels;
pub mod loader;
pub mod model;
pub mod qwen35;
pub mod qwen35_forward;
pub mod qwen35_gpu;
pub mod qwen35_kv;
pub mod qwen35_ops;
pub mod tensor;
pub mod tokenizer;
pub mod vision;

/// Deterministic sampling transforms and the RNG live in the backend
/// contract (`bawley_backend::sampling`) so every engine selects tokens
/// under the identical declared policy; re-exported here for existing paths.
pub use bawley_backend::sampling;

pub use completion::{CompletionTracker, Lease};
pub use executor::BawleyCore;
pub use kernels::{KernelSelection, ResolvedKernels};
pub use loader::{
    BlockLoader, BlockPolicy, LoaderSnapshot, ResidencySample, ResolvedStorage, StorageSelection,
    TensorEntry, WeightBlock,
};

mod executor;

/// Build identity for engine records: package version, build profile,
/// target architecture, and source revision. Kernel implementation and
/// storage choices are runtime-resolved and recorded per load
/// (stats/identity) — a build id alone never identifies them.
pub fn format_build_id() -> String {
    format!(
        "bawley-core {} ({}, {}, rev {})",
        env!("CARGO_PKG_VERSION"),
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
        std::env::consts::ARCH,
        env!("BAWLEY_SOURCE_REV")
    )
}

/// Return freed heap pages to the OS. macOS's allocator keeps freed large
/// blocks dirty in its caches, and they count toward the process
/// footprint; after loading (which builds and drops the full tokenizer and
/// GGUF metadata) the worker hands them back.
pub fn release_freed_heap() {
    #[cfg(target_os = "macos")]
    {
        extern "C" {
            fn malloc_zone_pressure_relief(zone: *mut std::ffi::c_void, goal: usize) -> usize;
        }
        // SAFETY: a null zone means every zone and goal 0 means "as much as
        // possible"; the call only returns free pages to the OS and never
        // touches live allocations.
        unsafe {
            malloc_zone_pressure_relief(std::ptr::null_mut(), 0);
        }
    }
}
