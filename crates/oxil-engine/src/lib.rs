//! Inference scheduler, admission control, and Apple Silicon memory safety for `oxil`.

mod batch_hot;
mod batch_scheduler;
mod batch_slot;
mod batch_spec;
#[cfg(test)]
mod batch_tests;
mod batch_waiting_prefix;
mod decode_dispatch;
mod emitter;
mod grammar;
mod grammar_lex;
mod grammar_m5;
mod grammar_schema;
mod grammar_schema_mask;
#[cfg(test)]
mod grammar_schema_ref_tests;
#[cfg(test)]
mod grammar_tests;
mod grammar_tool;
mod grammar_types;
#[cfg(test)]
mod grammar_ws_tests;
mod hot_pool;
mod hot_prefill;
mod media_cache;
mod media_predecode;
mod memory;
mod reclaim;
mod runtime;
mod sampler;
mod single_turn;
mod telemetry;
mod think_loop_guard;
mod types;
mod worker;

pub use grammar::validate_constraint;
pub use grammar_m5::Mistral5ConstrainedDecoder;
pub use grammar_types::{StructuredOutputConstraint, ToolConstraintSpec};
pub use memory::{
    MemoryGuard, MemoryGuardConfig, MemoryPressureLevel, current_disk_read_bytes,
    current_phys_footprint, default_hot_checkpoints, default_hot_pool_bytes,
    default_hot_pool_slots, default_max_batch_size, default_memory_ceiling, est_stream_cache_bytes,
    macos_vm_pressure_level, physical_memory_bytes,
};
pub use sampler::{SamplingParams, StopSequenceFilter, ThinkStreamSplitter, TokenSampler};
pub use types::{
    ChatInferenceRequest, DecodeStepInput, EngineConfig, EngineError, FinishReason,
    GenerationEvent, GenerationRequest, InferenceMetrics, LoadedModelInfo, RequestId, UsageStats,
};
pub use worker::InferenceEngine;

#[cfg(test)]
mod tests {
    use super::*;
    use oxil_backend::ByteBudget;

    #[test]
    fn darwin_phys_footprint_is_non_zero() {
        let footprint = current_phys_footprint();
        #[cfg(target_os = "macos")]
        assert!(footprint.as_bytes() > 0);
        #[cfg(not(target_os = "macos"))]
        let _ = footprint;
    }

    #[test]
    fn memory_guard_enforces_soft_and_hard_watermarks() {
        let guard = MemoryGuard::new(MemoryGuardConfig::with_ceiling(ByteBudget::from_gib(10)));

        assert_eq!(
            guard.evaluate(ByteBudget::from_gib(5), ByteBudget::from_gib(6)),
            MemoryPressureLevel::Ok
        );
        assert_eq!(
            guard.evaluate(ByteBudget::from_gib(4), ByteBudget::from_gib(9)),
            MemoryPressureLevel::Soft
        );
        assert_eq!(
            guard.evaluate(ByteBudget::from_gib(10), ByteBudget::from_gib(8)),
            MemoryPressureLevel::Hard
        );

        // Soft pressure (90%) is admitted so the worker can reclaim caches instead of deadlocking.
        assert!(
            guard
                .check_admission(ByteBudget::from_gib(9), ByteBudget::from_gib(1))
                .is_ok()
        );
        // Hard pressure (>= 95%) rejects immediately with HTTP 503 + Retry-After.
        let admission = guard.check_admission(ByteBudget::from_gib(10), ByteBudget::from_gib(1));
        assert!(matches!(
            admission,
            Err(EngineError::MemoryPressure {
                retry_after_secs: 2,
                ..
            })
        ));
    }
}
