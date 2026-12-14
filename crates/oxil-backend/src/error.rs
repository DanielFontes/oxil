//! Typed errors produced by compute backends.

use thiserror::Error;

/// Errors returned by [`crate::ComputeBackend`] operations.
#[derive(Debug, Error)]
pub enum BackendError {
    /// No Metal GPU device is available on this host.
    #[error("Metal GPU backend is unavailable on this host")]
    GpuUnavailable,

    /// Loaded `libmlx.dylib` runtime version is C++ ABI-incompatible with compile-time headers.
    #[error(
        "incompatible libmlx runtime version: loaded {runtime}, but oxil was compiled against libmlx {compiled} (C++ ABI mismatch can segfault during Metal warmup). Fix: {fix_hint} (unsafe override: OXIL_ALLOW_MLX_MISMATCH=1)"
    )]
    IncompatibleMlxVersion {
        /// Version reported by loaded `libmlx.dylib` (`mlx::core::version()`).
        runtime: String,
        /// Version from compile-time `mlx/version.h` macros.
        compiled: String,
        /// Actionable shell command to align `libmlx` and `oxil`.
        fix_hint: String,
    },

    /// Caller passed an invalid tensor shape or mismatched payload length.
    #[error("invalid tensor shape: {0}")]
    InvalidShape(String),

    /// Underlying libmlx C++ call raised an exception.
    #[error("libmlx operation failed: {0}")]
    MlxFault(String),
}

impl From<cxx::Exception> for BackendError {
    fn from(err: cxx::Exception) -> Self {
        Self::MlxFault(err.what().to_owned())
    }
}
