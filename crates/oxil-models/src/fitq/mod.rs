//! Universal FITQ v1.0 trellis quantization codec, container reader, and `oQh` v2 loader.
//!
//! Implements the FITQ Specification v1.0 (`FORMAT.md`, Copyright 2026 Morrowmake, CC BY 4.0)
//! together with the open `oQh` format v2 `.safetensors` checkpoint convention.

pub mod code;
pub mod container;
mod container_checks;
mod container_validate;
pub mod json_scan;
pub mod oqh;
pub mod rotation;
pub mod sha256;
pub mod weights;

pub use code::{
    TrellisCode, check_ring_pad_bits, decode_packed_rows, decode_ring, decode_tile, f16_is_finite,
    f16_is_zero, f16_to_f32, q_to_rotated_weight, repack_tile_row, repack_tile_words, row_words,
    tile_word_order, unrepack_tile_words,
};
pub use container::{
    DecodedFitqTensor, FITQ_CONTAINER_VERSION, FITQ_MAGIC, FitqDrafterMeta, FitqFile, FitqHeader,
    FitqNames, FitqPartSpan, FitqSourceFile, FitqTensorKind, FitqTensorRecord,
};
pub use oqh::{
    OqhConfig, OqhTensorSpec, deduce_oqh_v2_spec, dequantize_oqh_v2_dense_cpu,
    validate_no_oqh_v1_keys,
};
pub use rotation::{
    FitqExactDType, f8_e4m3_to_f32, f8_e5m2_to_f32, fwht_f64_in_place, rowwise_ok, unpack_signs,
    unrotate_f64_to_f32,
};
pub(crate) use weights::TrellisWarmupSig;
pub use weights::{
    Plain8Linear, TrellisLinear, TrellisMixedSwitchLinear, TrellisSwitchLinear,
    hash_u32_slice_blake3,
};

/// Normalized checkpoint tensor path layout across MLX `.safetensors` and native `.fitq` models.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelLayout {
    /// Optional top-level wrapper prefix (e.g. `"language_model"` or `""`).
    pub root_prefix: String,
    /// Prefix immediately before `<layer_idx>` (e.g. `"language_model.model.layers."`).
    pub layers_prefix: String,
    /// Relative subpath under a layer for routed experts (e.g. `"mlp.switch_mlp"` or `"mlp.experts"`).
    pub experts_subpath: String,
    /// Full tensor key or prefix for token embeddings.
    pub embedding_key: String,
    /// Full tensor key or prefix for the output language-modeling head.
    pub head_key: String,
    /// `true` when loaded from a single `.fitq` container instead of `.safetensors`.
    pub is_fitq: bool,
}
