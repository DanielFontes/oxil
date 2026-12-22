//! Universal FITQ v1.0 trellis quantization codec, container reader, and `oQh` v2 loader.
//!
//! Implements the FITQ Specification v1.0 (`FORMAT.md`, Copyright 2026 Morrowmake, CC BY 4.0)
//! together with the open `oQh` format v2 `.safetensors` checkpoint convention.

pub mod code;
pub mod container;
mod container_checks;
mod container_validate;
pub mod encode_batch;
pub mod encode_bits;
pub mod encode_matrix;
pub mod encode_trellis;
pub mod json_scan;
pub mod ldlq;
pub mod ldlq_diag;
pub mod loader;
mod loader_moe;
pub mod mmap_table;
pub mod oqh;
pub mod oqh_writer;
pub mod rotation;
pub mod sha256;
pub mod weights;
pub mod writer;
mod writer_schema;

pub use code::{
    TrellisCode, check_ring_pad_bits, decode_packed_rows, decode_ring, decode_tile, f16_is_finite,
    f16_is_zero, f16_to_f32, q_to_rotated_weight, repack_tile_row, repack_tile_words, row_words,
    tile_word_order, unrepack_tile_words,
};
pub use container::{
    DecodedFitqTensor, FITQ_CONTAINER_VERSION, FITQ_MAGIC, FitqDrafterMeta, FitqFile, FitqHeader,
    FitqNames, FitqPartSpan, FitqSourceFile, FitqTensorKind, FitqTensorRecord,
};
pub use encode_batch::encode_batch_packed_matrices;
pub use encode_bits::{
    EncodedU8Rows, FITQ_MAX_SCALE_F16, FITQ_MIN_SCALE_F16, best_f16_ls_scale, encode_plain8_matrix,
    encode_u8_rows, f32_to_f16_rne, f32_to_fitq_scale_f16, pack_coarse_syms, pack_fine_quads,
};
pub use encode_matrix::{
    CpuTrellisBackend, EncodedPackedMatrix, EncodedPackedRows, FitqTileBackend,
    MetalTrellisBackend, encode_packed_matrix, encode_packedrow_table,
};
pub use encode_trellis::{FitqEffort, TrellisScratch, encode_ring, encode_tile};
pub use ldlq::{
    Block16LdlqPlan, compute_block16_ldlt, encode_batch_packed_ldlq, eval_hessian_sqnr_db,
    rotate_hessian_in,
};
pub use ldlq_diag::{encode_batch_packed_diag_ldlq, walsh_diag_hessian_block};
pub use loader::FitqWeightSource;
pub(crate) use mmap_table::decode_fitq_ram_rows;
pub use mmap_table::{
    MmapFitqRowKind, MmapFitqTable, gather_sharded_fitq_rows, gather_sharded_fitq_rows_shaped,
};
pub use oqh::{
    OqhConfig, OqhTensorSpec, deduce_oqh_v2_spec, dequantize_oqh_v2_dense_cpu,
    validate_no_oqh_v1_keys,
};
pub use oqh_writer::OqhV2ShardWriter;
pub use oxil_metal::blas_sgemm_f32;
pub use rotation::{
    FitqExactDType, f8_e4m3_to_f32, f8_e5m2_to_f32, fwht_f64_in_place, generate_signs, pack_signs,
    rotate_f64_to_f32, rowwise_ok, unpack_signs, unrotate_f64_to_f32,
};
pub(crate) use weights::TrellisWarmupSig;
pub use weights::{
    Plain8Linear, TrellisLinear, TrellisMixedSwitchLinear, TrellisSwitchLinear,
    hash_u32_slice_blake3,
};
pub use writer::{FitqStreamWriter, FitqWriterBuilder};
