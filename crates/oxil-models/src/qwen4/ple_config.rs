//! Configuration, auto-offload policy, and deterministic hash parameters for Qwen4 PLE tables.

use std::fmt;

use crate::ModelError;
use crate::config::Qwen4MoeTextConfig;
use crate::qwen4::vision_mode::ResolvedVisionMode;
use crate::weights::WeightStore;

/// Default RAM budget for the compact quantized PLE row LRU cache (32 MiB slab = ~465K 4-bit rows).
pub const DEFAULT_PLE_ROW_CACHE_BYTES: usize = 32 * 1024 * 1024;

/// Unified RAM threshold at or below which [`PleOffloadMode::Auto`] offloads PLE to `mmap` (52 GiB,
/// covering 24 / 32 / 36 / 48 GiB Macs so an IDE + browser never push 48 GiB machines into swap).
pub const PLE_AUTO_MMAP_THRESHOLD_BYTES: u64 = 52 * 1024 * 1024 * 1024;

/// Unified RAM threshold at or below which [`PleOffloadMode::Auto`] also offloads PLE to `mmap`
/// for heavy 6-bit / 8-bit checkpoints (covering 64 GiB Macs where full-RAM 6/8-bit exceeds 45-58 GiB).
pub const PLE_AUTO_MMAP_HIGH_PRECISION_RAM_BYTES: u64 = 80 * 1024 * 1024 * 1024;

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const PLE_LAYER_PRIME: u64 = 10_007;

/// Policy controlling whether Qwen4's ~11.5-12.8 GB PLE n-gram table stays in GPU RAM
/// or streams on demand from NVMe via zero-copy `mmap`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PleOffloadMode {
    /// Keep PLE in GPU RAM with `> 52 GiB` available (4-bit) and `> 80 GiB` installed (6/8-bit);
    /// stream via read-only `mmap` below those thresholds (`KL = 0`, `-10.8..21 GiB` RAM, no writes).
    #[default]
    Auto,
    /// Keep all PLE n-gram shards resident in unified GPU memory (recommended on 64 GB+ Macs for 4-bit, or 96 GB+ for 6/8-bit).
    Ram,
    /// Stream PLE n-gram rows on demand via read-only `mmap` + bounded RAM LRU cache (`-11.5..12.8 GB` RAM).
    Mmap,
}

/// Concrete resolved PLE table storage backing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedPleBacking {
    /// Full PLE table resident in unified GPU RAM.
    Ram,
    /// PLE rows streamed on demand from `mmap` with bounded LRU cache.
    Mmap,
}

/// Model loading options controlling PLE table storage, row cache sizing, and vision residency.
#[derive(Debug, Clone, Copy)]
pub struct Qwen4LoadOptions {
    /// Whether PLE n-gram tables stay in GPU RAM or stream via zero-copy `mmap`.
    pub ple_backing: ResolvedPleBacking,
    /// RAM budget in bytes for the compact quantized PLE row LRU cache when `mmap` is active.
    pub ple_row_cache_bytes: usize,
    /// Vision encoder loading policy (`Eager`, `Lazy`, or `Off`).
    pub vision_mode: ResolvedVisionMode,
}

impl Default for Qwen4LoadOptions {
    fn default() -> Self {
        Self {
            ple_backing: ResolvedPleBacking::Ram,
            ple_row_cache_bytes: DEFAULT_PLE_ROW_CACHE_BYTES,
            vision_mode: ResolvedVisionMode::Eager,
        }
    }
}

impl PleOffloadMode {
    /// Resolves `Auto` against total physical unified memory (`0` = unknown, defaults to `Ram`).
    #[must_use]
    pub fn resolve(self, total_ram_bytes: u64) -> ResolvedPleBacking {
        self.resolve_for_model(total_ram_bytes, None)
    }

    /// Resolves `Auto` against installed unified RAM, the RAM actually available right now, and
    /// the optional model quantization bit-width.
    ///
    /// - `<= 52 GiB` installed or available (e.g. a 64 GB Mac hosting a 16 GB VM): `Mmap`.
    /// - `<= 80 GiB` Macs (64 GB) loading 6-bit or 8-bit checkpoints: `Mmap` (avoids 45-58 GB swap).
    /// - Otherwise: `Ram`.
    #[must_use]
    pub fn resolve_for_model(
        self,
        total_ram_bytes: u64,
        default_bits: Option<u8>,
    ) -> ResolvedPleBacking {
        self.resolve_live(total_ram_bytes, live_avail_ram_bytes(), default_bits)
    }

    /// [`Self::resolve_for_model`] with an explicit available-RAM reading (`0` = unknown).
    #[must_use]
    pub const fn resolve_live(
        self,
        total_ram_bytes: u64,
        avail_ram_bytes: u64,
        default_bits: Option<u8>,
    ) -> ResolvedPleBacking {
        match self {
            Self::Ram => ResolvedPleBacking::Ram,
            Self::Mmap => ResolvedPleBacking::Mmap,
            Self::Auto => {
                let low_ram = total_ram_bytes <= PLE_AUTO_MMAP_THRESHOLD_BYTES
                    || (avail_ram_bytes > 0 && avail_ram_bytes <= PLE_AUTO_MMAP_THRESHOLD_BYTES);
                let high_prec_tight = total_ram_bytes <= PLE_AUTO_MMAP_HIGH_PRECISION_RAM_BYTES
                    && matches!(default_bits, Some(b) if b >= 6);
                if total_ram_bytes > 0 && (low_ram || high_prec_tight) {
                    ResolvedPleBacking::Mmap
                } else {
                    ResolvedPleBacking::Ram
                }
            }
        }
    }

    /// Parses `"auto"`, `"ram"`, or `"mmap"` (case-insensitive).
    #[must_use]
    pub fn from_label(label: &str) -> Option<Self> {
        match label.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "ram" => Some(Self::Ram),
            "mmap" => Some(Self::Mmap),
            _ => None,
        }
    }

    /// Canonical lowercase label for CLI, config, and `/health`.
    #[must_use]
    pub const fn as_label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Ram => "ram",
            Self::Mmap => "mmap",
        }
    }
}

/// Free RAM headroom plus this process's own footprint (`0` if unavailable).
#[cfg(not(test))]
#[allow(unsafe_code)]
fn live_avail_ram_bytes() -> u64 {
    let headroom = oxil_backend::oxil_metal::free_ram_headroom_bytes();
    if headroom == 0 {
        return 0;
    }
    #[cfg(target_os = "macos")]
    {
        let mut info = std::mem::MaybeUninit::<libc::rusage_info_v4>::zeroed();
        // SAFETY: `proc_pid_rusage` initializes `info` for `RUSAGE_INFO_V4` when returning 0.
        let rc = unsafe {
            libc::proc_pid_rusage(
                libc::getpid(),
                libc::RUSAGE_INFO_V4,
                info.as_mut_ptr().cast::<libc::rusage_info_t>(),
            )
        };
        if rc == 0 {
            // SAFETY: returned 0, so the struct is fully initialized.
            return headroom.saturating_add(unsafe { info.assume_init() }.ri_phys_footprint);
        }
    }
    headroom
}

/// Unit tests resolve against installed RAM only, independent of host load.
#[cfg(test)]
const fn live_avail_ram_bytes() -> u64 {
    0
}

impl fmt::Display for PleOffloadMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_label())
    }
}

impl ResolvedPleBacking {
    /// Canonical lowercase label for logs and `/health`.
    #[must_use]
    pub const fn as_label(self) -> &'static str {
        match self {
            Self::Ram => "ram",
            Self::Mmap => "mmap",
        }
    }
}

/// Hash multipliers and per-head vocabulary sizes/offsets for PLE n-gram indexing.
pub(super) struct PleHashParams {
    pub(super) layer_multipliers: Vec<i64>,
    pub(super) head_vocab_sizes: Vec<i64>,
    pub(super) head_offsets: Vec<i64>,
}

/// Loads saved PLE hash metadata tensors from `store`, or derives them deterministically from
/// `config` when checkpoints (such as per-head 3-bit MLX exports) omit metadata buffers.
pub(super) fn load_or_derive_hash_params(
    store: &mut WeightStore,
    emb_prefix: &str,
    config: &Qwen4MoeTextConfig,
    ple_layer_index: usize,
) -> Result<PleHashParams, ModelError> {
    let mult_key = format!("{emb_prefix}.layer_multipliers");
    let vocab_key = format!("{emb_prefix}.ngram_heads_vocab_sizes");
    let off_key = format!("{emb_prefix}.ngram_heads_offsets");
    if store.contains(&mult_key) && store.contains(&vocab_key) && store.contains(&off_key) {
        return Ok(PleHashParams {
            layer_multipliers: store.take_tensor(&mult_key)?.to_vec_i64()?,
            head_vocab_sizes: store.take_tensor(&vocab_key)?.to_vec_i64()?,
            head_offsets: store.take_tensor(&off_key)?.to_vec_i64()?,
        });
    }
    Ok(derive_hash_params(config, ple_layer_index))
}

pub(super) fn derive_hash_params(
    config: &Qwen4MoeTextConfig,
    ple_layer_index: usize,
) -> PleHashParams {
    let total_heads = config.ngram_size.saturating_sub(1) * config.heads_per_ngram;
    let max_long = i64::MAX.cast_unsigned();
    let vocab = u64::try_from(config.vocab_size.max(1)).unwrap_or(1);
    let half_bound = ((max_long / vocab) / 2).max(1);
    let ple_idx_u64 = u64::try_from(ple_layer_index).unwrap_or(0);
    let base_seed = config
        .seed
        .wrapping_add(PLE_LAYER_PRIME.wrapping_mul(ple_idx_u64));

    let mut layer_multipliers = Vec::with_capacity(config.ngram_size);
    for idx in 0..config.ngram_size {
        let idx_u64 = u64::try_from(idx + 1).unwrap_or(1);
        let value = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(idx_u64));
        let mult = 2u64
            .wrapping_mul(splitmix64(value) % half_bound)
            .wrapping_add(1);
        layer_multipliers.push(mult.cast_signed());
    }

    let mut head_vocab_sizes = Vec::with_capacity(total_heads);
    let mut head_offsets = Vec::with_capacity(total_heads);
    let mut running = 0i64;
    let start = config.ngram_vocab_size_base.saturating_sub(1);
    for head_idx in 0..total_heads {
        let global_head_idx = ple_layer_index * total_heads + head_idx;
        let prime = find_nth_prime_after(start, global_head_idx + 1);
        let size = i64::try_from(prime).unwrap_or(i64::MAX);
        head_vocab_sizes.push(size);
        head_offsets.push(running);
        running = running.saturating_add(size);
    }
    PleHashParams {
        layer_multipliers,
        head_vocab_sizes,
        head_offsets,
    }
}

const fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(SPLITMIX_GAMMA);
    value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_M1);
    value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_M2);
    value ^ (value >> 31)
}

fn is_prime(value: usize) -> bool {
    if value < 2 {
        return false;
    }
    if value.is_multiple_of(2) {
        return value == 2;
    }
    let limit = value.isqrt();
    let mut d = 3usize;
    while d <= limit {
        if value.is_multiple_of(d) {
            return false;
        }
        d += 2;
    }
    true
}

fn find_nth_prime_after(start: usize, count: usize) -> usize {
    let mut prime = start;
    for _ in 0..count {
        prime += 1;
        while !is_prime(prime) {
            prime += 1;
        }
    }
    prime
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{ModelArchitecture, ModelConfig};

    #[test]
    fn ple_offload_auto_policy_uses_52_gib_and_high_precision_thresholds() {
        let gib = 1024u64 * 1024 * 1024;
        assert_eq!(
            PleOffloadMode::Auto.resolve(24 * gib),
            ResolvedPleBacking::Mmap
        );
        assert_eq!(
            PleOffloadMode::Auto.resolve(32 * gib),
            ResolvedPleBacking::Mmap
        );
        assert_eq!(
            PleOffloadMode::Auto.resolve(36 * gib),
            ResolvedPleBacking::Mmap
        );
        assert_eq!(
            PleOffloadMode::Auto.resolve(48 * gib),
            ResolvedPleBacking::Mmap
        );
        assert_eq!(
            PleOffloadMode::Auto.resolve(64 * gib),
            ResolvedPleBacking::Ram
        );
        assert_eq!(
            PleOffloadMode::Auto.resolve_for_model(64 * gib, Some(4)),
            ResolvedPleBacking::Ram
        );
        assert_eq!(
            PleOffloadMode::Auto.resolve_for_model(64 * gib, Some(6)),
            ResolvedPleBacking::Mmap
        );
        assert_eq!(
            PleOffloadMode::Auto.resolve_for_model(64 * gib, Some(8)),
            ResolvedPleBacking::Mmap
        );
        assert_eq!(
            PleOffloadMode::Auto.resolve_for_model(96 * gib, Some(8)),
            ResolvedPleBacking::Ram
        );
        assert_eq!(PleOffloadMode::Auto.resolve(0), ResolvedPleBacking::Ram);
        // A 64 GB Mac hosting a 16 GB VM has ~48 GiB available.
        assert_eq!(
            PleOffloadMode::Auto.resolve_live(64 * gib, 48 * gib, Some(4)),
            ResolvedPleBacking::Mmap
        );
        assert_eq!(
            PleOffloadMode::Ram.resolve_live(64 * gib, 48 * gib, Some(4)),
            ResolvedPleBacking::Ram
        );
        assert_eq!(
            PleOffloadMode::Mmap.resolve(128 * gib),
            ResolvedPleBacking::Mmap
        );
        assert_eq!(
            PleOffloadMode::Ram.resolve(24 * gib),
            ResolvedPleBacking::Ram
        );
    }

    #[test]
    fn derived_ple_hash_params_match_qwen4_35b_checkpoint_exact() -> Result<(), ModelError> {
        let sample = r#"{
            "model_type": "qwen4_moe",
            "text_config": {
                "hidden_size": 2048,
                "num_hidden_layers": 4,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "max_position_embeddings": 1048576,
                "ple_layer_ids": [2],
                "ngram_vocab_size_base": 10000000,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "vocab_size": 248320
            }
        }"#;
        let cfg = ModelConfig::from_json_str("qwen4", sample)?;
        let ModelArchitecture::Qwen4Moe(text) = cfg.architecture else {
            return Err(ModelError::UnsupportedArchitecture("expected qwen4".into()));
        };
        let params = derive_hash_params(&text, 0);
        assert_eq!(
            params.layer_multipliers,
            vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]
        );
        assert_eq!(params.head_vocab_sizes.len(), 16);
        assert_eq!(params.head_vocab_sizes[0], 10_000_019);
        assert_eq!(params.head_vocab_sizes[15], 10_000_339);
        assert_eq!(params.head_offsets[0], 0);
        assert_eq!(params.head_offsets[15], 150_002_747);
        Ok(())
    }
}
