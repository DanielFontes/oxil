//! Composable `Qwen4-35B-A3B` (`qwen4_moe`) hybrid decoder model.

mod adaptive_policy;
mod adaptive_spec;
mod attention;
mod batch_spec;
mod cache;
mod cache_tq4;
mod decode;
mod dflash;
mod dflash_adaptive_l1;
mod dflash_config;
mod dflash_conv;
mod dflash_decode;
mod dflash_direct;
mod dflash_layer;
mod dflash_selector;
mod dflash_taps;
mod direct_batch;
mod direct_inspect;
mod direct_plan;
mod direct_prefill;
mod direct_scratch;
mod direct_spec_ops;
mod direct_target;
mod gdn;
mod hot_mtp;
mod hot_session;
mod hot_snap;
mod hyper_conn;
mod hypic;
mod hypic_gdn_stream;
mod hypic_ops;
mod hypic_probe;
mod hypic_stream;
mod moe;
mod mrope;
mod mtp;
mod mtp_decode;
mod mtp_sampled;
mod multimodal;
mod oracle;
mod packed_prefill;
mod ple;
mod ple_backing;
mod ple_config;
mod ple_ram;
pub(crate) mod prompt_lookup;
mod qsa_indexer;
mod serving;
mod serving_chunked;
mod spec_calibrator;
mod spec_tree;
mod spec_tree_builder;
mod spec_tree_stochastic;
mod spec_verify;
mod vision;
mod vision_mode;
mod warmup;

use std::path::Path;

use oxil_backend::{ComputeBackend, MlxBackend, Tensor, TokenId};

use crate::ModelError;
use crate::config::{LayerKind, ModelArchitecture, ModelConfig, Qwen4MoeTextConfig};
use crate::row_cache::RowCacheStats;
use crate::vision_config::{VisionConfig, VisionSpecialTokens};
use crate::weights::{EmbeddingWeights, LinearWeights, WeightStore};

use attention::FullAttentionLayer;
use gdn::GatedDeltaNetLayer;
use hyper_conn::GatedResidual;
use moe::SparseMoeLayer;
use ple::PleLayer;

pub use adaptive_spec::{decode_adaptive_dual_streaming, decode_adaptive_dual_streaming_yieldable};
pub use batch_spec::{
    BATCH_SPEC_MIN_ACCEPT_EMA, BatchSpecLaneBudgetInput, DFlashBatchLaneRequest,
    QWEN4_BATCH_SPEC_MAX_ROWS, Qwen4BatchCommitLaneInput, Qwen4BatchCommitResult,
    Qwen4BatchDraftBlock, Qwen4BatchSpecLaneInput, Qwen4BatchSpecVerifyState,
    plan_qwen4_batch_spec_lens,
};
pub use cache::{AttentionLayerCache, GdnLayerCache, LayerCache, Qwen4Cache};
pub use cache_tq4::KvQuantMode;
pub use dflash::DFlash2DraftModel;
pub use dflash_adaptive_l1::{
    decode_adaptive_dflash_l1_streaming, decode_adaptive_dflash_l1_streaming_yieldable,
};
pub use dflash_config::{DFlashConfig, DFlashKvRing, DFlashKvSnap, DFlashTapMode};
pub use dflash_direct::active_direct_metal_tag;
pub use direct_batch::{BatchDecodeOut, BatchLogitsMode, DIRECT_BATCH_MAX_STREAMS};
pub use hot_mtp::{HotMtpSnap, HotMtpState};
pub use hot_snap::HotSessionSnapshot;
pub use hypic::{HypicPrefillReport, HypicRecordStats};
pub use mrope::{
    MropePositions, VisualGrid, build_mrope_positions, compute_interleaved_mrope_cos_sin,
};
pub use mtp::MtpDraftModel;
pub use mtp_decode::{MtpDecodeStats, SpecDecodeOutcome};
pub use mtp_sampled::MtpSampleConfig;
pub use multimodal::VisualSpan;
pub use oracle::{
    LayerTrace, LogitOracleMetrics, compare_layer_traces, compute_logit_oracle_metrics,
};
pub use ple_config::{
    DEFAULT_PLE_ROW_CACHE_BYTES, PLE_AUTO_MMAP_HIGH_PRECISION_RAM_BYTES,
    PLE_AUTO_MMAP_THRESHOLD_BYTES, PleOffloadMode, Qwen4LoadOptions, ResolvedPleBacking,
};
pub use serving::ServingPrefillOutput;
pub use serving_chunked::{ChunkedPrefillDone, ChunkedPrefillDriver};
pub use vision::Qwen4VisionTower;
pub use vision_mode::{
    COMPACT_VISION_IDLE_TURNS, ResolvedVisionMode, VISION_TOWER_EST_BYTES, VisionMode,
};

pub(super) enum AttentionBranch {
    Gdn(GatedDeltaNetLayer),
    Full(FullAttentionLayer),
}

pub(super) struct Qwen4DecoderLayer {
    pub(super) ple: Option<PleLayer>,
    pub(super) attn_hc: GatedResidual,
    pub(super) attn_branch: AttentionBranch,
    pub(super) mlp_hc: GatedResidual,
    pub(super) mlp: SparseMoeLayer,
}

#[derive(Clone, Copy)]
pub(super) struct CaptureOptions {
    pub(super) seam_tokens: usize,
    pub(super) capture_gdn: bool,
}

impl Qwen4DecoderLayer {
    #[allow(clippy::type_complexity)]
    pub(super) fn forward_prefill_step_tapped(
        &self,
        backend: &MlxBackend,
        hyper: &Tensor,
        pending: Option<(Tensor, Tensor)>,
        tokens: &[TokenId],
        layer_cache: &mut LayerCache,
        tap: Option<(DFlashTapMode, usize, usize)>,
    ) -> Result<(Tensor, Option<(Tensor, Tensor)>, Option<Tensor>), ModelError> {
        self.forward_prefill_step_mrope(backend, hyper, pending, tokens, layer_cache, tap, None)
    }

    fn forward(
        &self,
        backend: &MlxBackend,
        hidden_states: &Tensor,
        tokens: &[TokenId],
        layer_cache: &mut LayerCache,
    ) -> Result<Tensor, ModelError> {
        let (after_attn, pending, _) = self.forward_prefill_step_tapped(
            backend,
            hidden_states,
            None,
            tokens,
            layer_cache,
            None,
        )?;
        match pending {
            Some((branch, inj)) => GatedResidual::inject(backend, &after_attn, &branch, &inj),
            None => Ok(after_attn),
        }
    }
}

static NEXT_MODEL_UID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Complete text backbone for `Qwen4-35B-A3B` (`qwen4_moe`) loaded from MLX safetensors.
pub struct Qwen4MoeModel {
    pub(super) model_uid: u64,
    pub(super) config: Qwen4MoeTextConfig,
    pub(super) embed_tokens: EmbeddingWeights,
    pub(super) layers: Vec<Qwen4DecoderLayer>,
    pub(super) hyper_connection_mixer: GatedResidual,
    pub(super) lm_head: LinearWeights,
    pub(super) vision_tower: Option<Qwen4VisionTower>,
    pub(super) vision_config: Option<VisionConfig>,
    pub(super) vision_mode: Option<ResolvedVisionMode>,
    pub(super) vision_tokens: VisionSpecialTokens,
    pub(crate) direct_plan: std::sync::Mutex<Option<direct_target::DirectQwen4Cache>>,
}

impl Qwen4MoeModel {
    /// Loads a `Qwen4-35B-A3B` checkpoint directory directly from MLX `.safetensors` shards.
    pub fn load(model_dir: &Path) -> Result<Self, ModelError> {
        Self::load_with_options(model_dir, Qwen4LoadOptions::default())
    }

    /// Loads a `Qwen4-35B-A3B` checkpoint with explicit PLE backing (`Ram` or `Mmap`) and cache budget.
    pub fn load_with_options(
        model_dir: &Path,
        options: Qwen4LoadOptions,
    ) -> Result<Self, ModelError> {
        Ok(Self::load_with_options_and_mtp(model_dir, options, false)?.0)
    }

    /// Loads a `Qwen4-35B-A3B` checkpoint and optionally its bundled [`MtpDraftModel`] from a
    /// single [`WeightStore`] pass (avoiding duplicate `.fitq` / safetensors mapping at boot).
    #[allow(clippy::too_many_lines)]
    pub fn load_with_options_and_mtp(
        model_dir: &Path,
        options: Qwen4LoadOptions,
        load_mtp: bool,
    ) -> Result<(Self, Option<MtpDraftModel>), ModelError> {
        let model_cfg = ModelConfig::from_dir(model_dir)?;
        let _ = oxil_backend::oxil_metal::probe_caps();
        let ModelArchitecture::Qwen4Moe(text_cfg) = model_cfg.architecture else {
            return Err(ModelError::UnsupportedArchitecture(model_cfg.model_id));
        };
        let quant = &model_cfg.quantization;
        let mut store = WeightStore::open(model_dir)?;

        let layout = resolve_qwen4_layout(&store);
        let embed_tokens = store.take_embedding(&layout.embed, quant)?;
        let backend = MlxBackend::new()?;
        let mut layers = Vec::with_capacity(text_cfg.num_hidden_layers);
        for idx in 0..text_cfg.num_hidden_layers {
            let l_prefix = format!("{}.{idx}", layout.layers);
            let ple = text_cfg
                .ple_layer_ids
                .iter()
                .position(|&id| id == idx + 1)
                .map(|ple_idx| {
                    PleLayer::load(
                        &backend,
                        &mut store,
                        &format!("{l_prefix}.ple"),
                        &text_cfg,
                        quant,
                        ple_idx,
                        options.ple_backing,
                        options.ple_row_cache_bytes,
                    )
                })
                .transpose()?;
            let attn_hc = GatedResidual::load(
                &backend,
                &mut store,
                &format!("{l_prefix}.attn_hyper_connection"),
                &text_cfg,
                quant,
                true,
            )?;
            let attn_branch = match text_cfg.layer_types[idx] {
                LayerKind::LinearAttention => AttentionBranch::Gdn(GatedDeltaNetLayer::load(
                    &backend,
                    &mut store,
                    &format!("{l_prefix}.linear_attn"),
                    &text_cfg,
                    quant,
                )?),
                LayerKind::FullAttention => AttentionBranch::Full(FullAttentionLayer::load(
                    &backend,
                    &mut store,
                    &format!("{l_prefix}.self_attn"),
                    &text_cfg,
                    quant,
                )?),
            };
            let mlp_hc = GatedResidual::load(
                &backend,
                &mut store,
                &format!("{l_prefix}.mlp_hyper_connection"),
                &text_cfg,
                quant,
                true,
            )?;
            let mlp = SparseMoeLayer::load(
                &backend,
                &mut store,
                &format!("{l_prefix}.mlp"),
                &text_cfg,
                quant,
            )?;
            // Drain transient weight-fusion concat buffers per layer to stay safe on 64 GB RAM.
            backend.clear_cache();

            layers.push(Qwen4DecoderLayer {
                ple,
                attn_hc,
                attn_branch,
                mlp_hc,
                mlp,
            });
        }

        let hyper_connection_mixer = GatedResidual::load(
            &backend,
            &mut store,
            &join_prefix(&layout.model, "hyper_connection_mixer"),
            &text_cfg,
            quant,
            false,
        )?;
        let lm_head = store.take_linear(&layout.head, quant)?;
        let has_vision_weights =
            model_cfg.vision.is_some() && vision::resolve_vision_prefix(&store).is_some();
        let vision_mode = has_vision_weights.then_some(options.vision_mode);
        let vision_config = if has_vision_weights && options.vision_mode != ResolvedVisionMode::Off
        {
            model_cfg.vision.clone()
        } else {
            None
        };
        let vision_tower =
            if options.vision_mode == ResolvedVisionMode::Eager && vision_config.is_some() {
                Qwen4VisionTower::load_optional_with_quant(
                    &backend,
                    &mut store,
                    vision_config.as_ref(),
                    quant,
                )?
            } else {
                None
            };
        let mtp = if load_mtp {
            MtpDraftModel::load_optional_from_store(&backend, &mut store, &text_cfg, quant)?
        } else {
            None
        };
        // Drop the load-time WeightStore before warmup so large `.fitq` / safetensors mmaps are
        // unmapped immediately while PLE `PreadFile` handles stay live.
        drop(store);
        let mut ev = backend.eval_batch();
        embed_tokens.push_eval(&mut ev);
        lm_head.push_eval(&mut ev);
        ev.eval()?;
        backend.clear_cache();

        let model = Self {
            model_uid: NEXT_MODEL_UID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            config: *text_cfg,
            embed_tokens,
            layers,
            hyper_connection_mixer,
            lm_head,
            vision_tower,
            vision_config,
            vision_mode,
            vision_tokens: model_cfg.vision_tokens,
            direct_plan: std::sync::Mutex::new(None),
        };
        // Skip `OxilDetachedResidency` (`"oxil.detached.weights"`, 500 ms `requestResidency` loop)
        // when Direct Metal (`oxil-metal`) is enabled so `OxilContext`'s sharded weight residency
        // is the single residency owner. Exotic shapes that decline Direct Metal during warmup
        // fall back to `register_resident_weights` inside `warmup_direct_metal_path`.
        if !(direct_plan::direct_qwen4_enabled()
            && oxil_backend::oxil_metal::probe_caps().has_residency_set)
        {
            model.register_resident_weights(&backend);
        }
        model.warmup_quest_shaders(&backend)?;
        Ok((model, mtp))
    }

    pub(super) fn register_resident_weights(&self, backend: &MlxBackend) {
        for layer in &self.layers {
            layer.attn_hc.register_resident(backend);
            match &layer.attn_branch {
                AttentionBranch::Gdn(gdn) => gdn.register_resident(backend),
                AttentionBranch::Full(fa) => fa.register_resident(backend),
            }
            layer.mlp_hc.register_resident(backend);
            layer.mlp.register_resident(backend);
        }
        self.hyper_connection_mixer.register_resident(backend);
        self.lm_head.register_resident(backend);
        backend.touch_residency();
    }

    /// Returns `true` when at least one PLE layer streams rows via zero-copy `mmap`.
    #[must_use]
    pub fn ple_is_mmap(&self) -> bool {
        self.layers
            .iter()
            .filter_map(|l| l.ple.as_ref())
            .any(PleLayer::is_mmap)
    }

    /// Returns LRU row cache telemetry for the primary `mmap`-backed PLE layer, if any.
    #[must_use]
    pub fn ple_cache_stats(&self) -> Option<RowCacheStats> {
        self.layers
            .iter()
            .filter_map(|l| l.ple.as_ref())
            .find_map(PleLayer::cache_stats)
    }

    /// Allocates a fresh sequence cache matching this model's hybrid layer layout.
    #[must_use]
    pub fn new_cache(&self) -> Qwen4Cache {
        Qwen4Cache::new(&self.config)
    }

    /// Allocates a fresh sequence cache with the requested [`KvQuantMode`].
    #[must_use]
    pub fn new_cache_with_kv_mode(&self, kv_mode: KvQuantMode) -> Qwen4Cache {
        Qwen4Cache::new_with_kv_mode(&self.config, kv_mode)
    }

    /// Returns whether this model's activation tensors use `F16` (`true`) instead of `BF16`.
    pub(crate) fn act_is_f16(&self, backend: &MlxBackend) -> bool {
        backend
            .inspect_metal_buf(&self.hyper_connection_mixer.hc_norm)
            .is_ok_and(|info| info.dtype == 1)
    }

    /// Allocates and pre-reserves exact KV, QSA, and `Quest` buffers for `total_tokens` (`+256` headroom).
    pub fn new_cache_reserved(
        &self,
        backend: &MlxBackend,
        kv_mode: KvQuantMode,
        total_tokens: usize,
    ) -> Result<Qwen4Cache, ModelError> {
        let mut cache = Qwen4Cache::new_with_kv_mode(&self.config, kv_mode);
        cache.reserve_tokens_typed(
            backend,
            &self.config,
            total_tokens,
            self.act_is_f16(backend),
        )?;
        Ok(cache)
    }

    /// Runs embedding and all 40 decoder layers without projecting `lm_head`, updating `cache`.
    pub fn forward_hidden(
        &self,
        backend: &MlxBackend,
        tokens: &[TokenId],
        cache: &mut Qwen4Cache,
        probe_layers: usize,
    ) -> Result<(Tensor, Vec<Vec<f32>>), ModelError> {
        let (hidden, probes, _) = self.forward_hidden_tapped(
            backend,
            tokens,
            cache,
            probe_layers,
            &[],
            DFlashTapMode::LayerOutputMean,
        )?;
        Ok((hidden, probes))
    }

    /// Projects only the final sequence position of `hidden` through `hyper_connection_mixer`
    /// and `lm_head`, avoiding `[1, L, vocab]` allocation during long prefill.
    pub fn logits_for_last_token(
        &self,
        backend: &MlxBackend,
        hidden: &Tensor,
    ) -> Result<Tensor, ModelError> {
        let shape = hidden.shape();
        let batch = i32::try_from(shape.first().copied().unwrap_or(1))
            .map_err(|_| ModelError::InvalidShape("batch overflows i32".into()))?;
        let seq_len = i32::try_from(shape.get(1).copied().unwrap_or(1))
            .map_err(|_| ModelError::InvalidShape("seq_len overflows i32".into()))?;
        let width = i32::try_from(shape.get(2).copied().unwrap_or(1))
            .map_err(|_| ModelError::InvalidShape("width overflows i32".into()))?;
        let last_hidden = if seq_len > 1 {
            backend.slice(hidden, &[0, seq_len - 1, 0], &[batch, seq_len, width])?
        } else {
            hidden.clone()
        };
        let mixed = self
            .hyper_connection_mixer
            .mix_only(backend, &last_hidden)?;
        self.lm_head.forward(backend, &mixed)
    }

    /// Runs forward pass returning `[1, 1, vocab_size]` logits and optional activation probes.
    pub fn forward_with_probes(
        &self,
        backend: &MlxBackend,
        tokens: &[TokenId],
        cache: &mut Qwen4Cache,
        probe_layers: usize,
    ) -> Result<(Tensor, Vec<Vec<f32>>), ModelError> {
        if tokens.len() == 1 && probe_layers == 0 {
            return Ok((
                self.forward_decode_one(backend, tokens[0], cache)?,
                Vec::new(),
            ));
        }
        if tokens.len() > 1
            && probe_layers == 0
            && let Some(logits) =
                self.try_forward_prefill_logits_direct(backend, tokens, cache, false)?
        {
            return Ok((logits, Vec::new()));
        }
        let (hidden, probes) = self.forward_hidden(backend, tokens, cache, probe_layers)?;
        Ok((self.logits_for_last_token(backend, &hidden)?, probes))
    }

    /// Runs a single prefill or decode forward pass returning final-token `[1, 1, vocab_size]` logits.
    pub fn forward(
        &self,
        backend: &MlxBackend,
        tokens: &[TokenId],
        cache: &mut Qwen4Cache,
    ) -> Result<Tensor, ModelError> {
        Ok(self.forward_with_probes(backend, tokens, cache, 0)?.0)
    }

    /// Runs a 1-token direct Metal greedy decode step returning the exact FP32 argmax token ID
    /// (matching speculative `DFlash2`/`MTP` greedy parity and skipping `[1, V]` logits writes).
    /// Returns `Ok(None)` when Direct Metal is unavailable and the caller should fall back to `forward`.
    pub fn forward_greedy_token(
        &self,
        backend: &MlxBackend,
        token: TokenId,
        cache: &mut Qwen4Cache,
    ) -> Result<Option<TokenId>, ModelError> {
        self.try_forward_decode_greedy_direct(backend, token, cache)
    }
}

struct Qwen4TensorLayout {
    model: String,
    embed: String,
    layers: String,
    head: String,
}

fn resolve_qwen4_layout(store: &WeightStore) -> Qwen4TensorLayout {
    if let Some(names) = store.fitq_names() {
        let embed = names
            .embedding
            .strip_suffix(".weight")
            .unwrap_or(&names.embedding)
            .to_owned();
        let layers = names.layers.trim_end_matches('.').to_owned();
        let model = if let Some(prefix) = layers.strip_suffix(".layers") {
            prefix.to_owned()
        } else if layers == "layers" {
            String::new()
        } else if let Some(prefix) = embed.strip_suffix(".embed_tokens") {
            prefix.to_owned()
        } else if embed == "embed_tokens" {
            String::new()
        } else {
            "model".to_owned()
        };
        let head = names
            .head
            .strip_suffix(".weight")
            .unwrap_or(&names.head)
            .to_owned();
        return Qwen4TensorLayout {
            model,
            embed,
            layers,
            head,
        };
    }
    if store.contains("language_model.model.embed_tokens.weight") {
        return Qwen4TensorLayout {
            model: "language_model.model".to_owned(),
            embed: "language_model.model.embed_tokens".to_owned(),
            layers: "language_model.model.layers".to_owned(),
            head: "language_model.lm_head".to_owned(),
        };
    }
    if store.contains("model.language_model.embed_tokens.weight") {
        return Qwen4TensorLayout {
            model: "model.language_model".to_owned(),
            embed: "model.language_model.embed_tokens".to_owned(),
            layers: "model.language_model.layers".to_owned(),
            head: "lm_head".to_owned(),
        };
    }
    Qwen4TensorLayout {
        model: "model".to_owned(),
        embed: "model.embed_tokens".to_owned(),
        layers: "model.layers".to_owned(),
        head: "lm_head".to_owned(),
    }
}

fn join_prefix(root: &str, suffix: &str) -> String {
    if root.is_empty() {
        suffix.to_owned()
    } else {
        format!("{root}.{suffix}")
    }
}

impl Drop for Qwen4MoeModel {
    fn drop(&mut self) {
        oxil_backend::oxil_metal::clear_weight_residency();
        if let Ok(backend) = MlxBackend::new() {
            backend.clear_residency();
        }
    }
}

#[cfg(test)]
#[path = "fitq_test_builder.rs"]
mod fitq_test_builder;

#[cfg(test)]
#[path = "fitq_native_e2e_tests.rs"]
mod fitq_native_e2e_tests;

#[cfg(test)]
#[path = "oqh_e2e_tests.rs"]
mod oqh_e2e_tests;

#[cfg(test)]
#[path = "oracle_tests.rs"]
mod oracle_tests;

#[cfg(test)]
#[path = "direct_verify_tests.rs"]
mod direct_verify_tests;

#[cfg(test)]
#[path = "direct_dense_moe_tests.rs"]
mod direct_dense_moe_tests;

#[cfg(test)]
#[path = "direct_batch_tests.rs"]
mod direct_batch_tests;

#[cfg(test)]
#[path = "direct_prefill_tests.rs"]
mod direct_prefill_tests;
