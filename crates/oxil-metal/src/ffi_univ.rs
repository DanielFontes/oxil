//! `cxx` FFI bridge for OXIL's Universal Direct Metal 4 Transformer + DFlash-2 engine.
//!
//! Completely isolated from Qwen4 (`ffi.rs`) and Mistral 5 (`ffi_m5.rs`) — zero edits to
//! existing engines, zero `libmlx` dependencies.

#[allow(
    unsafe_code,
    missing_docs,
    clippy::clone_on_copy,
    clippy::similar_names,
    clippy::too_many_arguments
)]
#[cxx::bridge(namespace = "oxil::metal")]
pub(crate) mod raw_univ {
    #[derive(Debug, Default)]
    struct UnivVerification {
        argmax: Vec<u32>,
        nodes: [u32; 16],
        parents: [u32; 16],
        tree_depth: u32,
        ids: Vec<u32>,
        offsets: [u32; 17],
    }
    /// Linear weight: MLX affine/dense (`weight_format=0`), FP8 E4M3 (`1`), or raw GGML (`2`).
    #[derive(Debug, Clone, Copy, Default)]
    struct UnivLinearDesc {
        w_shard: u32,
        w_off: u64,
        s_shard: u32,
        s_off: u64,
        b_shard: u32,
        b_off: u64,
        rows: u32,
        cols: u32,
        bits: u32,
        gs: u32,
        weight_format: u32,
        ggml_type: u32,
        scale_block_r: u32,
        scale_block_c: u32,
        scale_dtype: u32,
        is_f16: bool,
        present: bool,
    }

    /// 1D weight vector (RMSNorm scale or conv base kernel) mapped from a shard.
    #[derive(Debug, Clone, Copy, Default)]
    struct UnivBufDesc {
        shard: u32,
        off: u64,
        is_f16: bool,
        is_f32: bool,
        present: bool,
    }

    /// Single Transformer decoder layer weight & attention configuration.
    #[derive(Debug, Clone, Copy, Default)]
    struct UnivLayerDesc {
        input_norm: UnivBufDesc,
        post_attn_norm: UnivBufDesc,
        pre_ffn_norm: UnivBufDesc,
        post_ffn_norm: UnivBufDesc,
        q_proj: UnivLinearDesc,
        k_proj: UnivLinearDesc,
        v_proj: UnivLinearDesc,
        o_proj: UnivLinearDesc,
        attn_gate_proj: UnivLinearDesc,
        q_norm: UnivBufDesc,
        k_norm: UnivBufDesc,
        gate_proj: UnivLinearDesc,
        up_proj: UnivLinearDesc,
        down_proj: UnivLinearDesc,
        rope_theta: f32,
        sliding_window: u32,
        is_sliding: bool,
        has_rope: bool,
    }

    /// Single `DFlash2` companion draft layer (with optional dynamic grouped convolutions).
    #[derive(Debug, Clone, Copy, Default)]
    struct UnivDFlashLayerDesc {
        input_norm: UnivBufDesc,
        post_attn_norm: UnivBufDesc,
        q_proj: UnivLinearDesc,
        k_proj: UnivLinearDesc,
        v_proj: UnivLinearDesc,
        o_proj: UnivLinearDesc,
        q_norm: UnivBufDesc,
        k_norm: UnivBufDesc,
        gate_proj: UnivLinearDesc,
        up_proj: UnivLinearDesc,
        down_proj: UnivLinearDesc,
        attn_conv_base: UnivBufDesc,
        attn_conv_proj: UnivLinearDesc,
        mlp_conv_base: UnivBufDesc,
        mlp_conv_proj: UnivLinearDesc,
    }

    /// Optional `DFlash2` companion block-diffusion drafter (`block_size <= 16`).
    #[derive(Debug, Clone, Default)]
    struct UnivDFlashDesc {
        enabled: bool,
        num_layers: u32,
        n_q: u32,
        n_kv: u32,
        head_dim: u32,
        hidden_size: u32,
        inter_size: u32,
        block_size: u32,
        mask_token_id: u32,
        max_ctx: u32,
        conv_taps: u32,
        conv_group_size: u32,
        rope_theta: f32,
        rms_eps: f32,
        target_layer_ids: Vec<u32>,
        fc: UnivLinearDesc,
        hidden_norm: UnivBufDesc,
        final_norm: UnivBufDesc,
        selector_rank: u32,
        selector_top_k: u32,
        selector_hidden_proj: UnivLinearDesc,
        selector_pred_cb: UnivBufDesc,
        selector_succ_cb: UnivBufDesc,
        layers: Vec<UnivDFlashLayerDesc>,
    }

    /// Complete zero-copy initialization descriptor for a Universal Direct Metal 4 model.
    #[derive(Debug, Clone, Default)]
    struct UnivInitDesc {
        shard_paths: Vec<String>,
        hidden_size: u32,
        intermediate_size: u32,
        vocab_size: u32,
        num_layers: u32,
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        rms_norm_eps: f32,
        post_norm_eps: f32,
        attn_scale: f32,
        qk_scale_factor: f32,
        embed_scale: f32,
        output_multiplier: f32,
        final_logit_softcap: f32,
        norm_embed_weightless: bool,
        layer_norms_zero_centered: bool,
        final_norm_zero_centered: bool,
        qk_norm_mode: u32,
        use_gelu_tanh: bool,
        interleaved_rope: bool,
        kv_mode: u32,
        embed_tokens: UnivLinearDesc,
        final_norm: UnivBufDesc,
        lm_head: UnivLinearDesc,
        layers: Vec<UnivLayerDesc>,
        dflash: UnivDFlashDesc,
    }

    /// Full `S x K x K` (`S <= 15`, `K in {1, 16}`) bilinear `DFlash2` candidate lattice.
    #[derive(Debug, Clone, Default)]
    struct UnivDraftLatticeOut {
        cand_ids: Vec<u32>,
        cand_probs: Vec<f32>,
        pair_scores: Vec<f32>,
        n_slots: u32,
        k_cand: u32,
    }

    /// GPU greedy tree acceptance + asynchronous 3-stage `draft_ahead` launch metadata.
    #[derive(Debug, Clone, Default)]
    struct UnivTreeKickOut {
        keep: u32,
        accepted: u32,
        next_anchor_id: u32,
        hit_eos: u32,
        commit_idx: Vec<u32>,
        kicked_ahead: bool,
    }

    /// Per-row GPU exact sampling descriptor for zero-readback `decode_step_sampled`.
    #[derive(Debug, Clone, Copy, Default)]
    struct UnivSampleRowDesc {
        temperature: f32,
        top_p: f32,
        min_p: f32,
        top_k: u32,
        repetition_penalty: f32,
        frequency_penalty: f32,
        presence_penalty: f32,
        u_draw: f32,
        u_accept: f32,
        draft_child_id: u32,
        row_flags: u32,
        lane_id: u32,
        lane_row_first: u32,
        ancestors_mask: u32,
        mask_row_idx: u32,
        exclude_eos: [u32; 4],
    }

    /// Zero-readback GPU-sampled output tokens and Leviathan acceptance flags.
    #[derive(Debug, Clone, Default)]
    struct UnivSampleOut {
        tokens: Vec<u32>,
        accepted: Vec<u32>,
    }

    /// Per-lane descriptor for ragged `B=1..32` Universal speculative verify (`sum(len) <= 64`).
    #[derive(Debug, Clone, Copy, Default)]
    struct UnivBatchSpecLaneDesc {
        slot_id: u32,
        row_off: u32,
        len: u32,
    }

    /// Per-lane descriptor for 1-CB Universal batched KV path commit + DFlash2 scatter + draft.
    #[derive(Debug, Clone, Copy, Default)]
    struct UnivBatchDFlashLaneDesc {
        slot_id: u32,
        keep: u32,
        commit_idx: [u32; 16],
        anchor_id: u32,
        draft_block_size: u32,
        scatter_taps: bool,
    }

    /// Packed per-lane draft blocks returned by `oxil_metal_univ_dflash_batch_commit_draft`.
    #[derive(Debug, Clone, Default)]
    struct UnivBatchDFlashOut {
        draft_ids: Vec<u32>,
        lane_off: Vec<u32>,
        lane_len: Vec<u32>,
    }

    unsafe extern "C++" {
        include!("oxil_univ.hpp");
        include!("oxil_univ_runtime.hpp");

        fn oxil_metal_univ_create(desc: &UnivInitDesc, splash: bool, cache: &str) -> Result<u64>;
        fn oxil_metal_univ_destroy(handle: u64);
        fn oxil_metal_univ_reset(handle: u64) -> Result<()>;
        fn oxil_metal_univ_compare_ane(handle: u64, tokens: &[u32]) -> Result<bool>;
        fn oxil_metal_univ_truncate(handle: u64, keep_pos: u32) -> Result<()>;
        fn oxil_metal_univ_kv_pos(handle: u64) -> Result<u32>;
        fn oxil_metal_univ_kv_bytes(handle: u64) -> Result<u64>;
        fn oxil_metal_univ_kv_mode(handle: u64) -> Result<u32>;
        fn oxil_metal_univ_using_metal4(handle: u64) -> Result<bool>;
        fn oxil_metal_univ_m4_fallback_reason(handle: u64) -> Result<String>;
        fn oxil_metal_univ_min_nocopy_align(handle: u64) -> Result<u32>;
        fn oxil_metal_univ_vocab_observe(handle: u64, token_ids: &[u32]) -> Result<()>;
        fn oxil_metal_univ_prefill(
            handle: u64,
            token_ids: &[u32],
            return_logits: bool,
            out_logits: &mut [f32],
        ) -> Result<u32>;
        fn oxil_metal_univ_prefill_chunk(
            handle: u64,
            token_ids: &[u32],
            capture_taps: bool,
            return_logits: bool,
            out_logits: &mut [f32],
        ) -> Result<u32>;
        fn oxil_metal_univ_decode_step(
            handle: u64,
            token_ids: &[u32],
            return_logits: bool,
            out_logits: &mut [f32],
        ) -> Result<Vec<u32>>;
        fn oxil_metal_univ_decode_tree_step(
            handle: u64,
            token_ids: &[u32],
            parents: &[i8],
            return_logits: bool,
            out_logits: &mut [f32],
        ) -> Result<Vec<u32>>;
        fn oxil_metal_univ_decode_tree_step_and_kick_ahead(
            handle: u64,
            token_ids: &[u32],
            parents: &[i8],
            remaining_budget: u32,
            eos_ids: &[u32],
            draft_block_size: u32,
        ) -> Result<UnivTreeKickOut>;
        #[allow(clippy::too_many_arguments)]
        fn oxil_metal_univ_decode_tree_step_sampled_and_kick_ahead(
            handle: u64,
            token_ids: &[u32],
            parents: &[i8],
            rows: &[UnivSampleRowDesc],
            penalty_words: &[u32],
            penalty_stride: u32,
            constraint_mask: &[u32],
            mask_words_per_row: u32,
            remaining_budget: u32,
            eos_ids: &[u32],
            draft_block_size: u32,
            sampled_chain: bool,
        ) -> Result<UnivTreeKickOut>;
        fn oxil_metal_univ_decode_step_sampled(
            handle: u64,
            token_ids: &[u32],
            parents: &[i8],
            rows: &[UnivSampleRowDesc],
            penalty_words: &[u32],
            penalty_stride: u32,
            constraint_mask: &[u32],
            mask_words_per_row: u32,
        ) -> Result<UnivSampleOut>;
        fn oxil_metal_univ_verify(
            handle: u64,
            draft: &[u32],
            logits: &mut [f32],
            tree: bool,
            sparse_temp: f32,
        ) -> Result<UnivVerification>;
        fn oxil_metal_univ_select_leaf(handle: u64, leaf: u32) -> Result<()>;
        fn oxil_metal_univ_dflash_draft(
            handle: u64,
            anchor_id: u32,
            block_size: u32,
        ) -> Result<Vec<u32>>;
        fn oxil_metal_univ_dflash_commit_and_draft(
            handle: u64,
            n_accepted: u32,
            anchor_id: u32,
            block_size: u32,
        ) -> Result<Vec<u32>>;
        fn oxil_metal_univ_dflash_draft_lattice(
            handle: u64,
            anchor_id: u32,
            block_size: u32,
        ) -> Result<UnivDraftLatticeOut>;
        fn oxil_metal_univ_dflash_finish_ahead_lattice(
            handle: u64,
            anchor_id: u32,
            block_size: u32,
        ) -> Result<UnivDraftLatticeOut>;
        fn oxil_metal_univ_dflash_commit_tree_and_draft_lattice(
            handle: u64,
            commit_idx: &[u32],
            anchor_id: u32,
            block_size: u32,
        ) -> Result<UnivDraftLatticeOut>;
        fn oxil_metal_univ_dflash_cancel_ahead(handle: u64) -> Result<()>;
        fn oxil_metal_univ_optimal_dflash_block(handle: u64) -> Result<u32>;
        fn oxil_metal_univ_adaptive_block(handle: u64) -> Result<bool>;
        fn oxil_metal_univ_dflash_commit(handle: u64, n_accepted: u32) -> Result<()>;
        fn oxil_metal_univ_slot_create(
            handle: u64,
            initial_kv_cap: u32,
            with_dflash: bool,
        ) -> Result<u32>;
        fn oxil_metal_univ_slot_destroy(handle: u64, slot_id: u32) -> Result<()>;
        fn oxil_metal_univ_slot_bind(handle: u64, slot_id: u32) -> Result<()>;
        fn oxil_metal_univ_slot_active(handle: u64) -> Result<u32>;
        fn oxil_metal_univ_slot_kv_pos(handle: u64, slot_id: u32) -> Result<u32>;
        fn oxil_metal_univ_slot_mem_bytes(handle: u64, slot_id: u32) -> Result<u64>;
        fn oxil_metal_univ_slot_reset(handle: u64, slot_id: u32) -> Result<()>;
        fn oxil_metal_univ_slot_truncate(handle: u64, slot_id: u32, keep_pos: u32) -> Result<()>;
        fn oxil_metal_univ_slot_reserve_kv(handle: u64, slot_id: u32, min_cap: u32) -> Result<()>;
        fn oxil_metal_univ_slot_clone_prefix(
            handle: u64,
            src_slot: u32,
            dst_slot: u32,
            prefix_tokens: u32,
        ) -> Result<bool>;
        fn oxil_metal_univ_forward_batch(
            handle: u64,
            slot_ids: &[u32],
            tokens: &[u32],
            return_logits: bool,
            out_logits: &mut [f32],
        ) -> Result<Vec<u32>>;
        fn oxil_metal_univ_decode_batch_sampled(
            handle: u64,
            slot_ids: &[u32],
            tokens: &[u32],
            rows: &[UnivSampleRowDesc],
            penalty_words: &[u32],
            penalty_stride: u32,
            constraint_mask: &[u32],
            mask_words_per_row: u32,
        ) -> Result<UnivSampleOut>;
        fn oxil_metal_univ_forward_batch_spec(
            handle: u64,
            lanes: &[UnivBatchSpecLaneDesc],
            tokens: &[u32],
            parents: &[i8],
            rows: &[UnivSampleRowDesc],
            penalty_words: &[u32],
            penalty_stride: u32,
            constraint_mask: &[u32],
            mask_words_per_row: u32,
            capture_taps: bool,
        ) -> Result<UnivSampleOut>;
        fn oxil_metal_univ_dflash_batch_commit_draft(
            handle: u64,
            lanes: &[UnivBatchDFlashLaneDesc],
        ) -> Result<UnivBatchDFlashOut>;
        fn oxil_metal_univ_selftest() -> bool;
    }
}
