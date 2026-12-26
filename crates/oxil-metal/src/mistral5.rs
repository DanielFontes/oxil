//! Safe Rust wrapper over the pure Direct Metal 4 Mistral 5 (`NemoChonk`) execution engine.

use crate::{MetalError, ffi::raw, ffi_m5::raw_m5};

pub use raw::{
    M5BlockDesc, M5DraftOut, M5EngineInitDesc, M5ExpertDesc, M5FitqExpertDesc, M5LinearDesc,
    M5MemStats, M5MtpDesc, M5StepOut, M5TensorRef,
};
pub use raw_m5::M5StateLayout;

/// Compiles all 27 Mistral 5 Metal 3/4 shaders into the binary archive and runs the MXFP4 kernel self-test.
#[must_use]
pub fn selftest() -> bool {
    raw::oxil_metal_m5_selftest()
}

/// Runs the standalone GPU Metal 4 HYPIC-M5 GDP H=3 affine composition parity self-test.
/// Returns relative L2 error (`< 1e-3`) against exact sequential `oxil_m5_gdp_recur_h3`.
#[must_use]
pub fn verify_hypic_gdp() -> f32 {
    raw_m5::oxil_metal_m5_verify_hypic_gdp()
}

/// Runs the standalone GPU Metal 4 continuous-batching (`BM=8` MMA + batched GDP) parity self-test.
#[must_use]
pub fn verify_batch_kernels() -> f32 {
    raw_m5::oxil_metal_m5_verify_batch_kernels()
}

/// GPU-vs-FP32-CPU parity of the MLX affine (2/3/4/5/6/8-bit, `gs` 32/64/128) trunk linears,
/// `lm_head` argmax and stacked `switch_mlp` `MoE` pipelines. Returns the worst relative L2 error.
#[must_use]
pub fn verify_affine() -> f32 {
    raw_m5::oxil_metal_m5_verify_affine()
}

/// Runs the production Metal `oxil_ggml_dequant_to_bf16` kernel on raw GGML blocks for parity testing.
pub fn ggml_eval_dequant(
    ggml_type: u32,
    rows: u32,
    cols: u32,
    w_raw: &[u8],
    out_bf16: &mut [u16],
) -> Result<(), MetalError> {
    raw_m5::oxil_metal_ggml_eval_dequant(ggml_type, rows, cols, w_raw, out_bf16)?;
    Ok(())
}

/// Runs the production Metal GGML linear (`T=1`, `T=4`, `T>=16` tile->MMA) and optional `lm_head_argmax`.
#[allow(clippy::too_many_arguments)]
pub fn ggml_eval_linear(
    ggml_type: u32,
    t: u32,
    n: u32,
    k: u32,
    apply_relu2: bool,
    clamp_scale: f32,
    x_bf16: &[u16],
    w_raw: &[u8],
    out_f32: &mut [f32],
    out_argmax: &mut [u32],
) -> Result<(), MetalError> {
    raw_m5::oxil_metal_ggml_eval_linear(
        ggml_type,
        t,
        n,
        k,
        apply_relu2,
        clamp_scale,
        x_bf16,
        w_raw,
        out_f32,
        out_argmax,
    )?;
    Ok(())
}

/// Runs the production Metal GGML MoE pipeline (`T=1`, `T=2..15` dedup, `T>=16` grouped MMA).
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub fn ggml_eval_moe(
    t: u32,
    num_experts: u32,
    top_k: u32,
    latent_dim: u32,
    inter_dim: u32,
    w1_type: u32,
    w2_type: u32,
    clamp_scale: f32,
    x_bf16: &[u16],
    topk_ids: &[u32],
    topk_weights: &[f32],
    w1_raw: &[u8],
    w2_raw: &[u8],
    out_bf16: &mut [u16],
) -> Result<(), MetalError> {
    raw_m5::oxil_metal_ggml_eval_moe(
        t,
        num_experts,
        top_k,
        latent_dim,
        inter_dim,
        w1_type,
        w2_type,
        clamp_scale,
        x_bf16,
        topk_ids,
        topk_weights,
        w1_raw,
        w2_raw,
        out_bf16,
    )?;
    Ok(())
}

/// Runs the real Mistral 5 FITQ MoE Metal 4 pipeline on synthetic packed expert weights for
/// exact 0-ULP GPU-vs-CPU parity verification across all 7 trellis codes (`t2..t6`) and `T=1,4,16`.
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub fn verify_fitq_moe(
    t: u32,
    num_experts: u32,
    top_k: u32,
    latent_dim: u32,
    inter_dim: u32,
    w1_code: u32,
    w2_code: u32,
    w1_rot_in: u32,
    w2_rot_in: u32,
    force_mixed: bool,
    clamp_scale: f32,
    x_bf16: &[u16],
    topk_ids: &[u32],
    topk_weights: &[f32],
    w1_words: &[u32],
    w1_rscale: &[f32],
    w1_isign: &[u32],
    w1_osign: &[u32],
    w2_words: &[u32],
    w2_rscale: &[f32],
    w2_isign: &[u32],
    w2_osign: &[u32],
    out_bf16: &mut [u16],
) -> Result<(), MetalError> {
    raw::oxil_metal_m5_verify_fitq_moe(
        t,
        num_experts,
        top_k,
        latent_dim,
        inter_dim,
        w1_code,
        w2_code,
        w1_rot_in,
        w2_rot_in,
        force_mixed,
        clamp_scale,
        x_bf16,
        topk_ids,
        topk_weights,
        w1_words,
        w1_rscale,
        w1_isign,
        w1_osign,
        w2_words,
        w2_rscale,
        w2_isign,
        w2_osign,
        out_bf16,
    )?;
    Ok(())
}

/// Owned handle to a zero-copy Direct Metal 4 Mistral 5 engine (`Send + Sync`, mutex-guarded in C++).
pub struct Mistral5MetalEngine {
    handle: u64,
}

impl Mistral5MetalEngine {
    /// Creates a Direct Metal 4 Mistral 5 engine from validated shard paths and tensor offsets.
    pub fn create(init: &M5EngineInitDesc) -> Result<Self, MetalError> {
        let handle = raw::oxil_metal_m5_create(init)?;
        Ok(Self { handle })
    }

    /// Resets GDP recurrent/conv states and DSA/MTP KV cache lengths to `0`.
    pub fn reset_cache(&self) -> Result<(), MetalError> {
        raw::oxil_metal_m5_reset_cache(self.handle)?;
        Ok(())
    }

    /// Runs a forward pass on `tokens` (`1..=512` tokens for prefill, `1` for decode, `1..=4` for verify).
    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    pub fn forward(
        &self,
        tokens: &[u32],
        copy_last_logits: bool,
        copy_all_logits: bool,
        save_spec_snapshots: bool,
        sync_mtp_prefill: bool,
        out_logits: &mut [f32],
    ) -> Result<M5StepOut, MetalError> {
        Ok(raw::oxil_metal_m5_forward(
            self.handle,
            tokens,
            copy_last_logits,
            copy_all_logits,
            save_spec_snapshots,
            sync_mtp_prefill,
            out_logits,
        )?)
    }

    /// Runs an intermediate prefill chunk (`1..=1024` tokens) skipping the wasted `lm_head` +
    /// argmax while still computing `final_h`, updating KV/GDP state, and syncing MTP prefill.
    pub fn forward_no_head(
        &self,
        tokens: &[u32],
        sync_mtp_prefill: bool,
    ) -> Result<(), MetalError> {
        raw_m5::oxil_metal_m5_forward_no_head(self.handle, tokens, sync_mtp_prefill)?;
        Ok(())
    }

    /// Runs a multimodal forward pass substituting `mm_embeds_bf16` at every `tokens[t] == img_token_id`
    /// position in BOTH trunk Wide Residual streams and `sync_mtp_prefill`, returning last argmax token ID.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_mm(
        &self,
        tokens: &[u32],
        img_token_id: u32,
        mm_embeds_bf16: &[u16],
        copy_last_logits: bool,
        sync_mtp_prefill: bool,
        out_logits: &mut [f32],
    ) -> Result<u32, MetalError> {
        Ok(raw_m5::oxil_metal_m5_forward_mm(
            self.handle,
            tokens,
            img_token_id,
            mm_embeds_bf16,
            copy_last_logits,
            sync_mtp_prefill,
            out_logits,
        )?)
    }

    /// Executes one lockstep continuous-batching decode step across `B` (`1..=32`) isolated slots,
    /// returning `[B]` argmax token IDs and optionally copying `[B * vocab_size]` FP32 logits.
    pub fn forward_batch(
        &self,
        slot_ids: &[u32],
        tokens: &[u32],
        copy_logits: bool,
        out_logits: &mut [f32],
    ) -> Result<Vec<u32>, MetalError> {
        Ok(raw_m5::oxil_metal_m5_forward_batch(
            self.handle,
            slot_ids,
            tokens,
            copy_logits,
            out_logits,
        )?)
    }

    /// Executes one shared-weight speculative MTP verify step across `B` (`1..=4`) isolated slots x
    /// `verify_len` (`2..=4`) tokens per slot, returning `[B * verify_len]` argmax token IDs and
    /// optionally copying `[B * verify_len * vocab_size]` FP32 logits.
    pub fn forward_batch_mtp(
        &self,
        slot_ids: &[u32],
        tokens: &[u32],
        verify_len: u32,
        copy_logits: bool,
        out_logits: &mut [f32],
    ) -> Result<Vec<u32>, MetalError> {
        Ok(raw_m5::oxil_metal_m5_forward_batch_mtp(
            self.handle,
            slot_ids,
            tokens,
            verify_len,
            copy_logits,
            out_logits,
        )?)
    }

    /// Runs `depth` (`1..=3`) sequential MTP draft steps in a single Metal 4 command buffer.
    pub fn mtp_draft(&self, first_token: u32, depth: u32) -> Result<M5DraftOut, MetalError> {
        Ok(raw::oxil_metal_m5_mtp_draft(
            self.handle,
            first_token,
            depth,
        )?)
    }

    /// Commits `accepted_tokens` (`1..=L`) from the last speculative verify step and syncs MTP KV cache.
    pub fn commit_spec(&self, accepted_tokens: &[u32]) -> Result<(), MetalError> {
        raw::oxil_metal_m5_commit_spec(self.handle, accepted_tokens)?;
        Ok(())
    }

    /// Fused single-CB `commit_spec` + first MTP draft step followed by remaining draft steps.
    pub fn commit_spec_and_mtp_draft(
        &self,
        accepted_tokens: &[u32],
        first_token: u32,
        depth: u32,
    ) -> Result<M5DraftOut, MetalError> {
        Ok(raw::oxil_metal_m5_commit_spec_and_mtp_draft(
            self.handle,
            accepted_tokens,
            first_token,
            depth,
        )?)
    }

    /// Returns live memory usage, KV positions, and Metal 4 status.
    pub fn mem_stats(&self) -> Result<M5MemStats, MetalError> {
        Ok(raw::oxil_metal_m5_mem_stats(self.handle)?)
    }

    /// Copies the last committed post-norm hidden state `[dim]` into `out_hidden` (FP32).
    pub fn copy_last_hidden(&self, out_hidden: &mut [f32]) -> Result<(), MetalError> {
        raw::oxil_metal_m5_copy_last_hidden(self.handle, out_hidden)?;
        Ok(())
    }

    /// Allocates a new isolated session slot (`HotSessionPool` / `parked_side` / batching).
    pub fn slot_create(&self, initial_kv_cap: u32) -> Result<u32, MetalError> {
        Ok(raw_m5::oxil_metal_m5_slot_create(
            self.handle,
            initial_kv_cap,
        )?)
    }

    /// Destroys a session slot (`slot_id != 0`) and immediately releases its Metal buffers.
    pub fn slot_destroy(&self, slot_id: u32) -> Result<(), MetalError> {
        raw_m5::oxil_metal_m5_slot_destroy(self.handle, slot_id)?;
        Ok(())
    }

    /// Binds `slot_id` as the active session slot for `forward` / `mtp_draft` / `commit_spec`.
    pub fn slot_bind(&self, slot_id: u32) -> Result<(), MetalError> {
        raw_m5::oxil_metal_m5_slot_bind(self.handle, slot_id)?;
        Ok(())
    }

    /// Returns the currently bound active `slot_id`.
    pub fn slot_active(&self) -> Result<u32, MetalError> {
        Ok(raw_m5::oxil_metal_m5_slot_active(self.handle)?)
    }

    /// Returns `kv_pos` of `slot_id`.
    pub fn slot_kv_pos(&self, slot_id: u32) -> Result<u32, MetalError> {
        Ok(raw_m5::oxil_metal_m5_slot_kv_pos(self.handle, slot_id)?)
    }

    /// Returns `mtp_kv_pos` of `slot_id`.
    pub fn slot_mtp_kv_pos(&self, slot_id: u32) -> Result<u32, MetalError> {
        Ok(raw_m5::oxil_metal_m5_slot_mtp_kv_pos(self.handle, slot_id)?)
    }

    /// Returns exact live unified RAM bytes owned by `slot_id`.
    pub fn slot_mem_bytes(&self, slot_id: u32) -> Result<u64, MetalError> {
        Ok(raw_m5::oxil_metal_m5_slot_mem_bytes(self.handle, slot_id)?)
    }

    /// Resets `slot_id`'s GDP states and KV positions to `0`.
    pub fn slot_reset(&self, slot_id: u32) -> Result<(), MetalError> {
        raw_m5::oxil_metal_m5_slot_reset(self.handle, slot_id)?;
        Ok(())
    }

    /// Clones `0..prefix_tokens` of DSA/MTP KV (and GDP states if full match) between slots (`HotFork`).
    pub fn slot_clone_prefix(
        &self,
        src_slot: u32,
        dst_slot: u32,
        prefix_tokens: u32,
    ) -> Result<(), MetalError> {
        raw_m5::oxil_metal_m5_slot_clone_prefix(self.handle, src_slot, dst_slot, prefix_tokens)?;
        Ok(())
    }

    /// Returns exact byte geometry of GDP snapshots and per-token DSA KV rows.
    pub fn state_layout(&self) -> Result<M5StateLayout, MetalError> {
        Ok(raw_m5::oxil_metal_m5_state_layout(self.handle)?)
    }

    /// Snapshots all 32 GDP `conv_state` + `ssm_state` + `saved_hidden` (`27.10 MiB`) of `slot_id`.
    pub fn snapshot_gdp(&self, slot_id: u32, out_gdp: &mut [u8]) -> Result<(), MetalError> {
        raw_m5::oxil_metal_m5_snapshot_gdp(self.handle, slot_id, out_gdp)?;
        Ok(())
    }

    /// Restores 32 GDP states + `saved_hidden` and sets `(kv_pos, mtp_kv_pos)` (`< 0.5 ms` Esc rewind).
    pub fn restore_gdp(
        &self,
        slot_id: u32,
        in_gdp: &[u8],
        kv_pos: u32,
        mtp_kv_pos: u32,
    ) -> Result<(), MetalError> {
        raw_m5::oxil_metal_m5_restore_gdp(self.handle, slot_id, in_gdp, kv_pos, mtp_kv_pos)?;
        Ok(())
    }

    /// Copies `[tok_start .. tok_start + tok_len)` of DSA (+ optional MTP) KV & indexer rows.
    #[allow(clippy::too_many_arguments)]
    pub fn slice_kv_copy(
        &self,
        slot_id: u32,
        tok_start: u32,
        tok_len: u32,
        include_mtp: bool,
        out_kv: &mut [u8],
        out_idx: &mut [u8],
    ) -> Result<(), MetalError> {
        raw_m5::oxil_metal_m5_slice_kv_copy(
            self.handle,
            slot_id,
            tok_start,
            tok_len,
            include_mtp,
            out_kv,
            out_idx,
        )?;
        Ok(())
    }

    /// Loads DSA (+ optional MTP) KV & indexer rows into `[tok_dst .. tok_dst + tok_len)`.
    #[allow(clippy::too_many_arguments)]
    pub fn slice_kv_load(
        &self,
        slot_id: u32,
        tok_dst: u32,
        tok_len: u32,
        include_mtp: bool,
        in_kv: &[u8],
        in_idx: &[u8],
    ) -> Result<(), MetalError> {
        raw_m5::oxil_metal_m5_slice_kv_load(
            self.handle,
            slot_id,
            tok_dst,
            tok_len,
            include_mtp,
            in_kv,
            in_idx,
        )?;
        Ok(())
    }

    /// Begins recording an exact H=3 GDP right-affine transition for the next chunk (skipping `seam_skip_tokens`).
    pub fn hypic_begin_chunk(&self, seam_skip_tokens: u32) -> Result<(), MetalError> {
        raw_m5::oxil_metal_m5_hypic_begin_chunk(self.handle, seam_skip_tokens)?;
        Ok(())
    }

    /// Aborts any in-progress HYPIC-M5 GDP affine recording cleanly.
    pub fn hypic_abort_chunk(&self) -> Result<(), MetalError> {
        raw_m5::oxil_metal_m5_hypic_abort_chunk(self.handle)?;
        Ok(())
    }

    /// Snapshots selected GDP layers' `ssm_state` (`[layers, 24, 64, 128]` BF16) for `DriftGuard`.
    pub fn snapshot_gdp_probes(
        &self,
        slot_id: u32,
        layer_indices: &[u32],
        out_bf16: &mut [u16],
    ) -> Result<(), MetalError> {
        raw_m5::oxil_metal_m5_snapshot_gdp_probes(self.handle, slot_id, layer_indices, out_bf16)?;
        Ok(())
    }

    /// Finalizes GDP affine recording and returns compact `M5H1` binary blob (FP16 + conv + hidden + probes).
    pub fn hypic_finish_chunk(
        &self,
        slot_id: u32,
        seam_probe_bytes: &[u8],
    ) -> Result<Vec<u8>, MetalError> {
        Ok(raw_m5::oxil_metal_m5_hypic_finish_chunk(
            self.handle,
            slot_id,
            seam_probe_bytes,
        )?)
    }

    /// Composes an `M5H1` GDP affine transition in-place on GPU (`S_out = S_in @ A + B`, `~0.2 ms`).
    pub fn hypic_compose_chunk(
        &self,
        slot_id: u32,
        blob: &[u8],
        new_kv_pos: u32,
        new_mtp_kv_pos: u32,
    ) -> Result<(), MetalError> {
        raw_m5::oxil_metal_m5_hypic_compose_chunk(
            self.handle,
            slot_id,
            blob,
            new_kv_pos,
            new_mtp_kv_pos,
        )?;
        Ok(())
    }
}

impl Drop for Mistral5MetalEngine {
    fn drop(&mut self) {
        raw::oxil_metal_m5_destroy(self.handle);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m5_metal4_shaders_and_mxfp4_selftest() {
        assert!(
            selftest(),
            "Mistral 5 Metal 4 shader compilation + MXFP4 selftest failed"
        );
    }

    #[test]
    fn m5_metal4_hypic_gdp_affine_exact_parity() {
        let rel_l2 = verify_hypic_gdp();
        assert!(
            rel_l2.is_finite() && rel_l2 < 1e-3,
            "HYPIC-M5 GDP H=3 GPU affine composition rel L2 error too high: {rel_l2}"
        );
    }

    #[test]
    fn m5_metal4_batch_kernels_exact_parity() {
        let rel_l2 = verify_batch_kernels();
        assert!(
            rel_l2.is_finite() && rel_l2 < 1e-5,
            "Mistral 5 batched BM=8 MMA parity error too high: {rel_l2}"
        );
    }
}
