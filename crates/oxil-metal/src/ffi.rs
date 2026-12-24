//! `cxx` bridge exposing the pure Apple Metal 3.1/3.2/4.0 execution runtime.

#[allow(
    unsafe_code,
    missing_docs,
    clippy::clone_on_copy,
    clippy::similar_names,
    clippy::too_many_arguments
)]
#[cxx::bridge(namespace = "oxil::metal")]
pub(crate) mod raw {
    struct MetalCapsRaw {
        device_name: String,
        apple_family: u32,
        gpu_cores: u32,
        os_major: u32,
        os_minor: u32,
        os_patch: u32,
        recommended_working_set_bytes: u64,
        has_metal32_bfloat: bool,
        has_metal4_queue: bool,
        has_metal4_nax: bool,
        has_residency_set: bool,
        binary_archive_active: bool,
        tier: u32,
    }

    struct PerfDiagRaw {
        apple_family: u32,
        gpu_cores: u32,
        working_set_bytes: u64,
        hw_working_set_bytes: u64,
        weight_residency_bytes: u64,
        max_residency_bytes: u64,
        residency_capped: bool,
        residency_pinned: bool,
        m4_feedback_enabled: bool,
        thermal_state: String,
        low_power_mode: bool,
        cb_commits: u64,
        cb_gpu_timed_commits: u64,
        cb_mean_wait_ms: f64,
        cb_mean_gpu_ms: f64,
        cb_overhead_ms: f64,
        cb_max_wait_ms: f64,
    }

    struct QgemmBenchOut {
        median_us: f64,
        achieved_gb_s: f64,
        used_metal4: bool,
    }

    #[derive(Clone)]
    struct DFlashLinearDesc {
        kind: u32,
        w_buf: u64,
        w_off: u64,
        s_buf: u64,
        s_off: u64,
        b_buf: u64,
        b_off: u64,
        out_features: u32,
        in_features: u32,
        bits: u32,
        group_size: u32,
        is_f16: bool,
        code_id: u32,
        rot_in: u32,
        rot_out: u32,
        rscale_buf: u64,
        rscale_off: u64,
        isign_buf: u64,
        isign_off: u64,
        osign_buf: u64,
        osign_off: u64,
        shared_isign: bool,
        is_mixed: bool,
        expert_codes_buf: u64,
        expert_codes_off: u64,
        word_offsets_buf: u64,
        word_offsets_off: u64,
        row_words: u32,
    }

    #[derive(Clone)]
    struct DFlashConvDesc {
        present: bool,
        taps: u32,
        num_groups: u32,
        group_size: u32,
        base_s0_buf: u64,
        base_s0_off: u64,
        base_s1_buf: u64,
        base_s1_off: u64,
        kernel_proj: DFlashLinearDesc,
    }

    #[derive(Clone)]
    struct DFlashLayerDesc {
        input_ln_buf: u64,
        input_ln_off: u64,
        post_attn_ln_buf: u64,
        post_attn_ln_off: u64,
        q_norm_buf: u64,
        q_norm_off: u64,
        k_norm_buf: u64,
        k_norm_off: u64,
        attn_conv: DFlashConvDesc,
        mlp_conv: DFlashConvDesc,
        qkv_proj: DFlashLinearDesc,
        kv_proj: DFlashLinearDesc,
        o_proj: DFlashLinearDesc,
        gate_up_proj: DFlashLinearDesc,
        down_proj: DFlashLinearDesc,
    }

    #[derive(Clone)]
    struct DFlashPlanDesc {
        hidden_size: u32,
        vocab_size: u32,
        intermediate_size: u32,
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        block_size: u32,
        mask_token_id: u32,
        selector_rank: u32,
        selector_top_k: u32,
        rope_theta: f32,
        rms_norm_eps: f32,
        output_multiplier: f32,
        softcap: f32,
        is_causal: bool,
        norms_is_f16: bool,
        embed_tokens: DFlashLinearDesc,
        lm_head: DFlashLinearDesc,
        fc: DFlashLinearDesc,
        hidden_norm_buf: u64,
        hidden_norm_off: u64,
        norm_buf: u64,
        norm_off: u64,
        sel_hidden_proj: DFlashLinearDesc,
        sel_pred_cb_buf: u64,
        sel_pred_cb_off: u64,
        sel_succ_cb_buf: u64,
        sel_succ_cb_off: u64,
        layers: Vec<DFlashLayerDesc>,
    }

    struct DFlashStepOut {
        cand_ids: Vec<u32>,
        unary_logits: Vec<f32>,
        pair_scores: Vec<f32>,
    }

    #[derive(Clone)]
    struct Qwen4HcDesc {
        hc_norm_buf: u64,
        hc_norm_off: u64,
        norm_groups: u32,
        hc_lowrank: u32,
        has_fused_inject: bool,
        down_proj: Vec<DFlashLinearDesc>,
        up_proj: DFlashLinearDesc,
    }

    #[derive(Clone)]
    struct Qwen4PleDesc {
        present: bool,
        ple_embed_dim: u32,
        state_len: u32,
        kernel_size: u32,
        dilation: u32,
        kv_proj: Vec<DFlashLinearDesc>,
        norm_key_buf: u64,
        norm_key_off: u64,
        norm_key_groups: u32,
        norm_query_buf: u64,
        norm_query_off: u64,
        norm_query_groups: u32,
        norm_conv_buf: u64,
        norm_conv_off: u64,
        norm_conv_groups: u32,
        conv1d_w_buf: u64,
        conv1d_w_off: u64,
    }

    #[derive(Clone)]
    struct Qwen4GdnDesc {
        num_k_heads: u32,
        num_v_heads: u32,
        head_dim: u32,
        use_sigmoid_gate: bool,
        a_log_dtype: u32,
        in_proj_all: Vec<DFlashLinearDesc>,
        conv1d_w_buf: u64,
        conv1d_w_off: u64,
        a_log_buf: u64,
        a_log_off: u64,
        dt_bias_buf: u64,
        dt_bias_off: u64,
        norm_w_buf: u64,
        norm_w_off: u64,
        out_proj: DFlashLinearDesc,
    }

    #[derive(Clone)]
    struct Qwen4QsaDesc {
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        idx_heads: u32,
        idx_dim: u32,
        compress_ratio: u32,
        block_topk: u32,
        rope_theta: f32,
        scale: f32,
        qkv_idx_proj: Vec<DFlashLinearDesc>,
        q_norm_buf: u64,
        q_norm_off: u64,
        k_norm_buf: u64,
        k_norm_off: u64,
        q_idx_ln_buf: u64,
        q_idx_ln_off: u64,
        k_idx_ln_buf: u64,
        k_idx_ln_off: u64,
        o_proj: DFlashLinearDesc,
    }

    #[derive(Clone)]
    struct Qwen4MoeDesc {
        num_experts: u32,
        top_k: u32,
        intermediate_size: u32,
        norm_topk_prob: bool,
        has_packed_sg: bool,
        router: DFlashLinearDesc,
        sh_gate: DFlashLinearDesc,
        rt_gate_up: DFlashLinearDesc,
        rt_down: DFlashLinearDesc,
        sh_gate_up: DFlashLinearDesc,
        sh_down: DFlashLinearDesc,
    }

    #[derive(Clone)]
    struct Qwen4LayerDesc {
        is_full_attn: bool,
        attn_hc: Qwen4HcDesc,
        mlp_hc: Qwen4HcDesc,
        ple: Qwen4PleDesc,
        gdn: Qwen4GdnDesc,
        qsa: Qwen4QsaDesc,
        moe: Qwen4MoeDesc,
    }

    #[derive(Clone)]
    struct Qwen4PlanDesc {
        hidden_size: u32,
        hc_count: u32,
        vocab_size: u32,
        rms_norm_eps: f32,
        act_is_f16: bool,
        embed_tokens: DFlashLinearDesc,
        final_hc: Qwen4HcDesc,
        lm_head: DFlashLinearDesc,
        layers: Vec<Qwen4LayerDesc>,
    }

    #[derive(Clone)]
    struct Qwen4LayerCacheDesc {
        // GDN slots (valid when !is_full_attn)
        gdn_state_buf: u64,
        gdn_state_off: u64,
        gdn_conv_buf: u64,
        gdn_conv_off: u64,
        gdn_has_state: bool,
        ple_conv_buf: u64,
        ple_conv_off: u64,
        // QSA slots (valid when is_full_attn)
        kv_is_tq4: bool,
        kv_cap: u32,
        kv_offset: u32,
        rope_offset: i32,
        k_main_buf: u64,
        k_main_off: u64,
        k_sc_buf: u64,
        k_sc_off: u64,
        v_main_buf: u64,
        v_main_off: u64,
        v_sc_buf: u64,
        v_sc_off: u64,
        raw_tail_buf: u64,
        raw_tail_off: u64,
        raw_tail_len: u32,
        pooled_buf: u64,
        pooled_off: u64,
        pooled_blocks: u32,
        quest_buf: u64,
        quest_off: u64,
        quest_pages: u32,
        quest_page_blocks: u32,
        quest_page_topk: u32,
    }

    struct Qwen4StepOut {
        argmax_tokens: Vec<u32>,
        taps_mtl_buf: u64,
        taps_offset: u64,
        taps_is_f16: bool,
        snap_gen: u64,
    }

    struct Qwen4CommitOut {
        taps_mtl_buf: u64,
        taps_offset: u64,
        taps_is_f16: bool,
    }

    #[derive(Clone, Default)]
    struct M5TensorRef {
        shard_idx: u32,
        byte_offset: u64,
        dtype: u32,
    }

    #[derive(Clone, Default)]
    struct M5LinearDesc {
        w_shard: u32,
        w_offset: u64,
        s_shard: u32,
        s_offset: u64,
        b_shard: u32,
        b_offset: u64,
        out_dim: u32,
        in_dim: u32,
        format: u32,
        sb_is_f16: bool,
    }

    #[derive(Clone, Default)]
    struct M5ExpertDesc {
        w1_shard: u32,
        w1_off: u64,
        s1_shard: u32,
        s1_off: u64,
        b1_shard: u32,
        b1_off: u64,
        w2_shard: u32,
        w2_off: u64,
        s2_shard: u32,
        s2_off: u64,
        b2_shard: u32,
        b2_off: u64,
    }

    #[derive(Clone, Default)]
    struct M5FitqExpertDesc {
        w1_words_shard: u32,
        w1_words_off: u64,
        w1_rscale_shard: u32,
        w1_rscale_off: u64,
        w1_isign_shard: u32,
        w1_isign_off: u64,
        w1_osign_shard: u32,
        w1_osign_off: u64,
        w1_code: u8,
        w1_rot_in: u16,
        w2_words_shard: u32,
        w2_words_off: u64,
        w2_rscale_shard: u32,
        w2_rscale_off: u64,
        w2_isign_shard: u32,
        w2_isign_off: u64,
        w2_osign_shard: u32,
        w2_osign_off: u64,
        w2_code: u8,
        w2_rot_in: u16,
    }

    #[derive(Clone, Default)]
    struct M5BlockDesc {
        block_idx: u32,
        is_dsa: bool,
        ffn_kind: u8,
        use_sparse: bool,
        has_indexer: bool,
        attn_read_logit: M5TensorRef,
        attn_write_logit: M5TensorRef,
        attn_ret_logit: M5TensorRef,
        attn_norm: M5TensorRef,
        gdp_wq: M5LinearDesc,
        gdp_wk: M5LinearDesc,
        gdp_wv: M5LinearDesc,
        gdp_wo_gate: M5LinearDesc,
        gdp_w_decay: M5LinearDesc,
        gdp_w_beta: M5LinearDesc,
        gdp_wo: M5LinearDesc,
        gdp_q_conv: M5TensorRef,
        gdp_k_conv: M5TensorRef,
        gdp_v_conv: M5TensorRef,
        gdp_a_log: M5TensorRef,
        gdp_dt_bias: M5TensorRef,
        gdp_o_norm: M5TensorRef,
        dsa_wq: M5LinearDesc,
        dsa_wk: M5LinearDesc,
        dsa_wv: M5LinearDesc,
        dsa_wo: M5LinearDesc,
        idx_q_ln_w: M5TensorRef,
        idx_q_ln_b: M5TensorRef,
        idx_k_ln_w: M5TensorRef,
        idx_k_ln_b: M5TensorRef,
        idx_wq_b: M5LinearDesc,
        idx_wk: M5LinearDesc,
        idx_w_proj: M5LinearDesc,
        ffn_read_logit: M5TensorRef,
        ffn_write_logit: M5TensorRef,
        ffn_ret_logit: M5TensorRef,
        ffn_norm: M5TensorRef,
        dense_w1: M5LinearDesc,
        dense_w2: M5LinearDesc,
        shortcut_read_logit: M5TensorRef,
        shortcut_norm: M5TensorRef,
        moe_gate: M5LinearDesc,
        moe_router_bias: M5TensorRef,
        moe_down: M5LinearDesc,
        moe_up: M5LinearDesc,
        moe_latent_norm: M5TensorRef,
        shared_w1: M5LinearDesc,
        shared_w2: M5LinearDesc,
        expert_format: u8,
        experts: Vec<M5ExpertDesc>,
        fitq_experts: Vec<M5FitqExpertDesc>,
        /// Affine `switch_mlp` layout (`expert_format == 3`): `w1 | w2 << 16`, each
        /// `bits | log2(group_size) << 4 | f16_scales << 8`.
        expert_meta: u32,
    }

    #[derive(Clone, Default)]
    struct M5MtpDesc {
        enabled: bool,
        depth: u32,
        is_moe: bool,
        shortcut_moe: bool,
        norm_e: M5TensorRef,
        norm_h: M5TensorRef,
        final_norm: M5TensorRef,
        input_proj: M5LinearDesc,
        attn_norm: M5TensorRef,
        ffn_norm: M5TensorRef,
        dsa_wq: M5LinearDesc,
        dsa_wk: M5LinearDesc,
        dsa_wv: M5LinearDesc,
        dsa_wo: M5LinearDesc,
        idx_q_ln_w: M5TensorRef,
        idx_q_ln_b: M5TensorRef,
        idx_k_ln_w: M5TensorRef,
        idx_k_ln_b: M5TensorRef,
        idx_wq_b: M5LinearDesc,
        idx_wk: M5LinearDesc,
        idx_w_proj: M5LinearDesc,
        shortcut_norm: M5TensorRef,
        moe_gate: M5LinearDesc,
        moe_router_bias: M5TensorRef,
        moe_down: M5LinearDesc,
        moe_up: M5LinearDesc,
        moe_latent_norm: M5TensorRef,
        shared_w1: M5LinearDesc,
        shared_w2: M5LinearDesc,
        expert_format: u8,
        experts: Vec<M5ExpertDesc>,
        fitq_experts: Vec<M5FitqExpertDesc>,
        /// Affine `switch_mlp` layout (`expert_format == 3`): `w1 | w2 << 16`, each
        /// `bits | log2(group_size) << 4 | f16_scales << 8`.
        expert_meta: u32,
    }

    #[derive(Clone)]
    struct M5EngineInitDesc {
        shard_paths: Vec<String>,
        dim: u32,
        hidden_dim: u32,
        vocab_size: u32,
        n_heads: u32,
        head_dim: u32,
        num_residuals: u32,
        gdp_heads: u32,
        gdp_num_householder: u32,
        dsa_topk: u32,
        dsa_idx_heads: u32,
        dsa_idx_dim: u32,
        moe_num_experts: u32,
        moe_top_k: u32,
        moe_latent_dim: u32,
        moe_inter_dim: u32,
        kv_mode: u32,
        has_gdp_lower_bound: bool,
        gdp_lower_bound: f32,
        moe_bias_on_score: bool,
        quantize_trunk_fp8: bool,
        norm_eps: f32,
        dsa_ln_eps: f32,
        relu2_clamp: f32,
        wide_max_forget: f32,
        moe_routed_scale: f32,
        tok_embeddings: M5TensorRef,
        tok_emb_scales: M5TensorRef,
        tok_emb_biases: M5TensorRef,
        tok_emb_bits: u32,
        tok_emb_gs: u32,
        tok_emb_sb_f16: bool,
        wide_readout_logit: M5TensorRef,
        final_norm: M5TensorRef,
        lm_head: M5LinearDesc,
        blocks: Vec<M5BlockDesc>,
        mtp: M5MtpDesc,
    }

    struct M5StepOut {
        argmax_tokens: Vec<u32>,
        kv_pos: u32,
        gpu_ms: f64,
    }

    struct M5DraftOut {
        draft_tokens: Vec<u32>,
        gpu_ms: f64,
    }

    struct M5MemStats {
        mapped_shard_bytes: u64,
        owned_weight_bytes: u64,
        kv_cache_bytes: u64,
        gdp_state_bytes: u64,
        kv_pos: u32,
        mtp_kv_pos: u32,
        used_metal4: bool,
    }

    unsafe extern "C++" {
        include!("oxil_qgemm.hpp");
        include!("oxil_dflash.hpp");
        include!("oxil_qwen4.hpp");
        include!("oxil_mistral5.hpp");
        include!("oxil_fitq_encode.hpp");

        fn oxil_metal_probe_caps() -> MetalCapsRaw;
        fn oxil_metal_perf_diag_snapshot() -> PerfDiagRaw;
        fn oxil_metal_verify_offset8_parity(
            m: u32,
            n: u32,
            k: u32,
            bits: u32,
            gs: u32,
        ) -> Result<f64>;
        fn oxil_metal_free_ram_headroom_bytes() -> u64;
        fn oxil_metal_selftest() -> bool;
        fn oxil_metal_qwen4_selftest() -> bool;
        fn oxil_metal_qwen4_warmup_sparse(act_is_f16: bool);
        fn oxil_metal_dflash_warmup_long_ctx();

        fn oxil_metal_pin_weight(mtl_buf: u64);
        fn oxil_metal_commit_weights();
        fn oxil_metal_clear_transient_residency();
        fn oxil_metal_clear_weights();
        fn oxil_metal_resident_count() -> u64;

        #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
        fn oxil_metal_dflash_step(
            plan: &DFlashPlanDesc,
            ctx_hidden_buf: u64,
            ctx_hidden_off: u64,
            ctx_is_f16: bool,
            n_ctx: u32,
            write_head: u32,
            start_pos: i32,
            ring_k_bufs: &[u64],
            ring_k_offs: &[u64],
            ring_v_bufs: &[u64],
            ring_v_offs: &[u64],
            ring_is_f16: bool,
            max_ctx: u32,
            new_ctx_len: u32,
            anchor_id: u32,
            pos_offset: i32,
            vocab_prefix: u32,
            vocab_tail_start: u32,
            vocab_sub_n: u32,
            ctx_stable: bool,
            prefer_metal4: bool,
        ) -> Result<DFlashStepOut>;

        #[allow(clippy::too_many_arguments)]
        fn oxil_metal_qwen4_forward_step(
            plan: &Qwen4PlanDesc,
            caches: &[Qwen4LayerCacheDesc],
            tok_ids: &[u32],
            parents: &[i8],
            ple_emb_buf: u64,
            ple_emb_off: u64,
            ple_emb_is_f16: bool,
            ple_emb_inline: &[u16],
            tap_layers: &[u32],
            tap_mode: u32,
            logits_out_buf: u64,
            logits_out_off: u64,
            oracle_out_buf: u64,
            oracle_out_off: u64,
            hidden_out_buf: u64,
            hidden_out_off: u64,
            in_place_commit: bool,
            prefer_metal4: bool,
        ) -> Result<Qwen4StepOut>;

        #[allow(clippy::too_many_arguments)]
        fn oxil_metal_qwen4_commit_step(
            plan: &Qwen4PlanDesc,
            caches: &[Qwen4LayerCacheDesc],
            commit_indices: &[u32],
            expected_snap_gen: u64,
            taps_out_buf: u64,
            taps_out_off: u64,
            hidden_out_buf: u64,
            hidden_out_off: u64,
            scratch_stable: bool,
            prefer_metal4: bool,
            sync_wait: bool,
        ) -> Result<Qwen4CommitOut>;

        fn oxil_metal_qwen4_sync() -> Result<()>;

        #[allow(clippy::too_many_arguments)]
        fn oxil_metal_qwen4_forward_batch_step(
            plan: &Qwen4PlanDesc,
            stream_ids: &[u64],
            caches_flat: &[Qwen4LayerCacheDesc],
            tok_ids: &[u32],
            ple_emb_buf: u64,
            ple_emb_off: u64,
            ple_emb_is_f16: bool,
            ple_emb_inline: &[u16],
            logits_out_buf: u64,
            logits_out_off: u64,
            compute_argmax: bool,
            prefer_metal4: bool,
        ) -> Result<Qwen4StepOut>;

        fn oxil_metal_qwen4_clear_batch_residency();

        #[allow(clippy::too_many_arguments)]
        fn oxil_metal_qgemm_raw(
            x_buf: u64,
            x_off: u64,
            w_buf: u64,
            w_off: u64,
            s_buf: u64,
            s_off: u64,
            b_buf: u64,
            b_off: u64,
            y_buf: u64,
            y_off: u64,
            m: u32,
            n: u32,
            k: u32,
            bits: u32,
            gs: u32,
            prefix_rows: u32,
            tail_start: u32,
            prefer_metal4: bool,
        ) -> Result<()>;

        #[allow(clippy::too_many_arguments)]
        fn oxil_metal_lm_head_argmax_raw(
            x_buf: u64,
            x_off: u64,
            w_buf: u64,
            w_off: u64,
            s_buf: u64,
            s_off: u64,
            b_buf: u64,
            b_off: u64,
            m: u32,
            n: u32,
            k: u32,
            bits: u32,
            gs: u32,
            prefer_metal4: bool,
        ) -> Result<Vec<u32>>;

        #[allow(clippy::too_many_arguments)]
        fn oxil_metal_bench_qgemm(
            m: u32,
            n: u32,
            k: u32,
            bits: u32,
            gs: u32,
            iters: u32,
            prefer_metal4: bool,
            variant: u32,
        ) -> Result<QgemmBenchOut>;

        #[allow(clippy::too_many_arguments)]
        fn oxil_metal_verify_parity(
            m: u32,
            n: u32,
            k: u32,
            bits: u32,
            gs: u32,
            prefer_metal4: bool,
            variant: u32,
        ) -> Result<f64>;

        fn oxil_metal_verify_v018_kernels() -> Result<()>;
        fn oxil_metal_verify_v019_kernels() -> Result<()>;
        fn oxil_metal_verify_v021_kernels() -> Result<()>;

        fn oxil_metal_m5_selftest() -> bool;
        fn oxil_metal_m5_create(init: &M5EngineInitDesc) -> Result<u64>;
        fn oxil_metal_m5_destroy(handle: u64);
        fn oxil_metal_m5_reset_cache(handle: u64) -> Result<()>;
        #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
        fn oxil_metal_m5_forward(
            handle: u64,
            tokens: &[u32],
            copy_last_logits: bool,
            copy_all_logits: bool,
            save_spec_snapshots: bool,
            sync_mtp_prefill: bool,
            out_logits: &mut [f32],
        ) -> Result<M5StepOut>;
        fn oxil_metal_m5_mtp_draft(handle: u64, first_token: u32, depth: u32)
        -> Result<M5DraftOut>;
        fn oxil_metal_m5_commit_spec(handle: u64, accepted_tokens: &[u32]) -> Result<()>;
        fn oxil_metal_m5_commit_spec_and_mtp_draft(
            handle: u64,
            accepted_tokens: &[u32],
            first_token: u32,
            depth: u32,
        ) -> Result<M5DraftOut>;
        fn oxil_metal_m5_mem_stats(handle: u64) -> Result<M5MemStats>;
        fn oxil_metal_m5_copy_last_hidden(handle: u64, out_hidden: &mut [f32]) -> Result<()>;

        #[allow(clippy::too_many_arguments)]
        fn oxil_metal_m5_verify_fitq_moe(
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
        ) -> Result<()>;

        fn oxil_metal_fitq_encode_tiles(
            code_id: u32,
            effort_id: u32,
            targets: &[f32],
            weights: &[f32],
            out_words: &mut [u32],
        ) -> Result<()>;

        #[allow(clippy::too_many_arguments)]
        fn oxil_blas_sgemm_f32(
            trans_a: bool,
            trans_b: bool,
            rows: u32,
            cols: u32,
            inner: u32,
            alpha: f32,
            mat_a: &[f32],
            lda: u32,
            mat_b: &[f32],
            ldb: u32,
            beta: f32,
            mat_c: &mut [f32],
            ldc: u32,
        ) -> Result<()>;
    }
}
