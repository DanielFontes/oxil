//! Strongly-typed domain identifiers and memory quantities shared across `oxil`.

use std::fmt;

/// Unique token identifier in a model vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TokenId(pub u32);

/// Zero-based transformer or hybrid layer index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LayerIdx(pub usize);

/// Zero-based attention or linear-attention head index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct HeadIdx(pub usize);

/// Memory budget or usage quantity expressed in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub struct ByteBudget(pub u64);

impl ByteBudget {
    /// Creates a byte budget from gibibytes.
    #[must_use]
    pub const fn from_gib(gib: u64) -> Self {
        Self(gib.saturating_mul(1024 * 1024 * 1024))
    }

    /// Returns the raw byte count.
    #[must_use]
    pub const fn as_bytes(self) -> u64 {
        self.0
    }

    /// Returns the budget expressed in gibibytes.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn as_gib(self) -> f64 {
        self.0 as f64 / (1024.0 * 1024.0 * 1024.0)
    }
}

impl fmt::Display for ByteBudget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:.2} GiB", self.as_gib())
    }
}

/// Snapshot of active and peak Metal memory reported by the backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryStats {
    /// Bytes actively referenced by evaluated arrays.
    pub active: ByteBudget,
    /// Peak active bytes since process start.
    pub peak: ByteBudget,
}

/// Validated tensor shape using non-negative dimensions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorShape(Vec<usize>);

impl TensorShape {
    /// Creates a validated tensor shape from dimension extents.
    #[must_use]
    pub fn new(dims: Vec<usize>) -> Self {
        Self(dims)
    }

    /// Returns the slice of dimensions.
    #[must_use]
    pub fn dims(&self) -> &[usize] {
        &self.0
    }

    /// Total number of scalar elements in the tensor.
    #[must_use]
    pub fn elem_count(&self) -> Option<usize> {
        self.0.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d))
    }
}
