//! Mistral 5 SSD admission and chunk recording.

use oxil_kv::{
    M5ChunkMeta, M5ChunkRecord, M5S1_FLAG_HAS_GDP, M5S1_FLAG_HAS_HYPIC, M5S1_FLAG_HAS_MTP,
    SsdWriteConfig, SsdWritePolicy,
};

use super::chunking::M5PromptChunk;
use super::hot_pool::Mistral5SessionManager;

impl Mistral5SessionManager {
    /// Entry point for the batch prefill path: only writes when `OXIL_SSD_POLICY=always` AND the
    /// full prompt meets the configured `OXIL_SSD_MIN_TOKENS` threshold.
    pub(crate) fn maybe_record_chunk_to_ssd(
        &self,
        slot_id: u32,
        chunk: &M5PromptChunk,
        prompt_tokens: usize,
        hypic_bytes: Vec<u8>,
        anchor32_hash: u64,
    ) -> Option<(Vec<u8>, bool)> {
        batch_prefill_admits_ssd(SsdWriteConfig::from_env(), prompt_tokens)
            .then(|| self.record_chunk_to_ssd(slot_id, chunk, hypic_bytes, anchor32_hash))
            .flatten()
    }

    /// Stages one chunk for the SSD, skipping the KV copy when its content is already stored.
    pub(super) fn record_chunk_to_ssd(
        &self,
        slot_id: u32,
        chunk: &M5PromptChunk,
        hypic_bytes: Vec<u8>,
        anchor32_hash: u64,
    ) -> Option<(Vec<u8>, bool)> {
        let ssd = self.ssd.as_ref()?;
        let has_hypic = !hypic_bytes.is_empty();
        let eng = self.model.engine();
        let include_mtp = self.model.mtp_enabled();
        let layers = usize::try_from(self.layout.num_dsa_layers).ok()? + usize::from(include_mtp);
        let rows = layers * chunk.len;
        let tok_start = u32::try_from(chunk.start).ok()?;
        let tok_len = u32::try_from(chunk.len).ok()?;

        // Lengths and digests are filled in by `put_async` / the encoder.
        let meta = M5ChunkMeta {
            flags: M5S1_FLAG_HAS_GDP
                | if include_mtp { M5S1_FLAG_HAS_MTP } else { 0 }
                | if has_hypic { M5S1_FLAG_HAS_HYPIC } else { 0 },
            kv_mode: self.layout.kv_mode,
            tok_start,
            tok_len,
            num_dsa_layers: self.layout.num_dsa_layers,
            num_gdp_layers: self.layout.num_gdp_layers,
            dsa_kv_row_bytes: self.layout.dsa_kv_row_bytes,
            dsa_idx_row_bytes: self.layout.dsa_idx_row_bytes,
            model_fingerprint: *self.model.model_fingerprint(),
            prefix_hash: chunk.prefix_hash,
            content_hash: chunk.content_hash,
            kv_len: 0,
            idx_len: 0,
            gdp_len: 0,
            hypic_len: 0,
            kv_idx_blake3: [0u8; 32],
            gdp_blake3: [0u8; 32],
            hypic_blake3: [0u8; 32],
            anchor32_hash: if has_hypic { anchor32_hash } else { 0 },
        };
        if ssd.covers_content(&meta) {
            return None;
        }
        let mut kv_bytes = vec![0u8; rows * usize::try_from(self.layout.dsa_kv_row_bytes).ok()?];
        let mut idx_bytes = vec![0u8; rows * usize::try_from(self.layout.dsa_idx_row_bytes).ok()?];
        eng.slice_kv_copy(
            slot_id,
            tok_start,
            tok_len,
            include_mtp,
            &mut kv_bytes,
            &mut idx_bytes,
        )
        .ok()?;
        let gdp_bytes = self.capture_gdp_snapshot(slot_id).ok()?;
        let rec = M5ChunkRecord {
            meta,
            kv_bytes,
            idx_bytes,
            gdp_bytes: gdp_bytes.clone(),
            hypic_bytes,
        };
        let queued = ssd.put_async(rec).unwrap_or(false);
        Some((gdp_bytes, queued))
    }
}

pub(crate) fn batch_prefill_admits_ssd(cfg: SsdWriteConfig, prompt_tokens: usize) -> bool {
    matches!(cfg.policy, SsdWritePolicy::Always) && cfg.admits_prompt(prompt_tokens)
}

#[cfg(test)]
mod batch_ssd_tests {
    use super::batch_prefill_admits_ssd;
    use oxil_kv::{SsdWriteConfig, SsdWritePolicy};

    #[test]
    fn batch_prefill_respects_min_prompt_tokens_under_always_policy() {
        let always = SsdWriteConfig {
            policy: SsdWritePolicy::Always,
            min_prompt_tokens: 16_384,
            min_chunk_tokens: 512,
        };
        assert!(!batch_prefill_admits_ssd(always, 0));
        assert!(!batch_prefill_admits_ssd(always, 4_096));
        assert!(!batch_prefill_admits_ssd(always, 16_383));
        assert!(batch_prefill_admits_ssd(always, 16_384));
        assert!(batch_prefill_admits_ssd(always, 32_768));

        let eviction = SsdWriteConfig {
            policy: SsdWritePolicy::Eviction,
            ..always
        };
        assert!(!batch_prefill_admits_ssd(eviction, 32_768));

        let off = SsdWriteConfig {
            policy: SsdWritePolicy::Off,
            ..always
        };
        assert!(!batch_prefill_admits_ssd(off, 32_768));
    }
}
