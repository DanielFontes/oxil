//! Typed errors produced by compute backends.

use thiserror::Error;

/// Errors returned by [`crate::ComputeBackend`] operations.
#[derive(Debug, Error)]
pub enum BackendError {
    /// No Metal GPU device is available on this host.
    #[error("Metal GPU backend is unavailable on this host")]
    GpuUnavailable,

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
