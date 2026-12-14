//! 2-level GPU RoPE-aware admissible `Quest`-QSA top-K selector scaling up to `1,048,576` tokens.

use crate::ComputeBackend;
use crate::MlxBackend;
use crate::error::BackendError;
use crate::ffi_extra::raw_extra;
use crate::tensor::Tensor;

/// Runtime geometry for 2-level `Quest`-QSA top-K selection.
#[derive(Debug, Clone, Copy)]
pub struct QsaQuestSelectParams {
    /// Total valid pooled blocks in `pooled_keys_buf` (up to `262,144` for 1M tokens).
    pub valid_blocks: i32,
    /// Total complete super-pages materialized in `page_bounds_buf`.
    pub valid_pages: i32,
    /// Number of previously cached tokens prior to `q_rot`.
    pub past_len: i32,
    /// Tokens pooled per QSA block (`4` on `Qwen4-35B-A3B`).
    pub compress_ratio: i32,
    /// Final exact top-K blocks selected per query (`512` on `Qwen4-35B-A3B`).
    pub block_topk: i32,
    /// Pooled blocks grouped per `Quest` super-page (`16` -> 64 tokens/page).
    pub page_blocks: i32,
    /// Super-pages retained in Stage 1 (`1,024` -> `16,384` candidate blocks).
    pub page_topk: i32,
}

impl MlxBackend {
    /// Computes packed RoPE-aware `[k_min(128) | k_max(128) | r_max_rope(32)]` super-page bounds
    /// for pages `[start_page..end_page)` (`[B, 1, n_pages, 288]`).
    pub fn qsa_build_quest_pages(
        &self,
        pooled_keys_buf: &Tensor,
        start_page: i32,
        end_page: i32,
        page_blocks: i32,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw_extra::op_qsa_build_quest_pages(
            &pooled_keys_buf.inner,
            start_page,
            end_page,
            page_blocks,
        )?))
    }

    /// Selects strictly ascending `int32[L_q, block_topk]` QSA blocks via 2-level GPU
    /// RoPE-aware Cauchy-Schwarz + box `Quest` pruning and O(1)-register streaming radix top-K.
    pub fn qsa_select_topk_quest(
        &self,
        q_rot: &Tensor,
        pooled_keys_buf: &Tensor,
        page_bounds_buf: &Tensor,
        params: QsaQuestSelectParams,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw_extra::op_qsa_select_topk_quest(
            &q_rot.inner,
            &pooled_keys_buf.inner,
            &page_bounds_buf.inner,
            params.valid_blocks,
            params.valid_pages,
            params.past_len,
            params.compress_ratio,
            params.block_topk,
            params.page_blocks,
            params.page_topk,
        )?))
    }

    /// Pre-compiles all 1-stage exact and 2-level `Quest` (decode + MMA prefill) Metal shaders
    /// using small `device`-space dummy buffers (`~2.5 MB`, immediately freed), eliminating the
    /// one-time `~360 ms` JIT pause when crossing `131,076` tokens during live decode.
    pub fn warmup_quest_shaders(&self, idx_heads: i32, idx_dim: i32) -> Result<(), BackendError> {
        let valid_blocks = 8_192i32;
        let valid_pages = valid_blocks / 16;
        let k_pool = self.cast_bf16(&self.zeros_f32(&[1, 1, valid_blocks, idx_dim])?)?;
        let bounds = self.qsa_build_quest_pages(&k_pool, 0, valid_pages, 16)?;
        let q_dec = self.cast_bf16(&self.zeros_f32(&[1, idx_heads, 1, idx_dim])?)?;
        let q_pre = self.cast_bf16(&self.zeros_f32(&[1, idx_heads, 16, idx_dim])?)?;
        let past_dec = valid_blocks * 4 - 1;
        let past_pre = valid_blocks * 4 - 16;

        let exact_dec =
            self.qsa_select_topk_blocks(&q_dec, &k_pool, valid_blocks, past_dec, 4, 512)?;
        let exact_pre =
            self.qsa_select_topk_blocks(&q_pre, &k_pool, valid_blocks, past_pre, 4, 512)?;
        let quest_dec = self.qsa_select_topk_quest(
            &q_dec,
            &k_pool,
            &bounds,
            QsaQuestSelectParams {
                valid_blocks,
                valid_pages,
                past_len: past_dec,
                compress_ratio: 4,
                block_topk: 512,
                page_blocks: 16,
                page_topk: 256,
            },
        )?;
        let quest_pre = self.qsa_select_topk_quest(
            &q_pre,
            &k_pool,
            &bounds,
            QsaQuestSelectParams {
                valid_blocks,
                valid_pages,
                past_len: past_pre,
                compress_ratio: 4,
                block_topk: 512,
                page_blocks: 16,
                page_topk: 256,
            },
        )?;

        let mut ev = self.eval_batch();
        ev.push(&exact_dec);
        ev.push(&exact_pre);
        ev.push(&quest_dec);
        ev.push(&quest_pre);
        ev.eval()?;
        self.synchronize()?;
        self.clear_cache();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;

    #[test]
    fn quest_shader_warmup_eliminates_cold_jit_pause() -> Result<(), BackendError> {
        let backend = crate::require_metal_backend!();
        backend.warmup_quest_shaders(4, 128)?;

        // Verify zero JIT pause at real >131K scale (33,024 blocks = 132,096 tokens).
        let n_blk = 33_024i32;
        let n_pages = n_blk / 16;
        let k_pool = backend.cast_bf16(&backend.zeros_f32(&[1, 1, n_blk, 128])?)?;
        let bounds = backend.qsa_build_quest_pages(&k_pool, 0, n_pages, 16)?;
        let q_dec = backend.cast_bf16(&backend.zeros_f32(&[1, 4, 1, 128])?)?;
        let q_pre = backend.cast_bf16(&backend.zeros_f32(&[1, 4, 16, 128])?)?;
        backend.eval(&bounds)?;
        backend.synchronize()?;

        let t0 = Instant::now();
        let d = backend.qsa_select_topk_quest(
            &q_dec,
            &k_pool,
            &bounds,
            QsaQuestSelectParams {
                valid_blocks: n_blk,
                valid_pages: n_pages,
                past_len: n_blk * 4 - 1,
                compress_ratio: 4,
                block_topk: 512,
                page_blocks: 16,
                page_topk: 1_024,
            },
        )?;
        let p = backend.qsa_select_topk_quest(
            &q_pre,
            &k_pool,
            &bounds,
            QsaQuestSelectParams {
                valid_blocks: n_blk,
                valid_pages: n_pages,
                past_len: n_blk * 4 - 16,
                compress_ratio: 4,
                block_topk: 512,
                page_blocks: 16,
                page_topk: 1_024,
            },
        )?;
        let mut ev = backend.eval_batch();
        ev.push(&d);
        ev.push(&p);
        ev.eval()?;
        backend.synchronize()?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        eprintln!("post-warmup 132K 2-level Quest (decode+prefill): {elapsed_ms:.2} ms");
        // Shared virtualized CI macOS runners execute all Metal unit tests concurrently; allow
        // 500 ms headroom under CI contention while still catching any real ~1.5-4 s cold JIT pause.
        let max_ms = if std::env::var_os("CI").is_some() {
            500.0
        } else {
            50.0
        };
        assert!(
            elapsed_ms < max_ms,
            "post-warmup 2-level Quest at 132K took {elapsed_ms:.2} ms (limit {max_ms:.0} ms; JIT pause not eliminated)"
        );
        Ok(())
    }
}
