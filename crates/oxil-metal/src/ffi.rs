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

    unsafe extern "C++" {
        include!("oxil_qgemm.hpp");
        include!("oxil_dflash.hpp");
        include!("oxil_qwen4.hpp");

        fn oxil_metal_probe_caps() -> MetalCapsRaw;
        fn oxil_metal_selftest() -> bool;
        fn oxil_metal_qwen4_selftest() -> bool;

        fn oxil_metal_pin_weight(mtl_buf: u64);
        fn oxil_metal_commit_weights();
        fn oxil_metal_clear_weights();
        fn oxil_metal_resident_count() -> u64;

        #[allow(clippy::too_many_arguments)]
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
            prefer_metal4: bool,
        ) -> Result<DFlashStepOut>;

        #[allow(clippy::too_many_arguments)]
        fn oxil_metal_qwen4_forward_step(
            plan: &Qwen4PlanDesc,
            caches: &[Qwen4LayerCacheDesc],
            tok_ids: &[u32],
            trunk_len: u32,
            fork_idx: u32,
            ple_emb_buf: u64,
            ple_emb_off: u64,
            ple_emb_is_f16: bool,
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
            trunk_len: u32,
            fork_idx: u32,
            expected_snap_gen: u64,
            taps_out_buf: u64,
            taps_out_off: u64,
            prefer_metal4: bool,
            sync_wait: bool,
        ) -> Result<Qwen4CommitOut>;

        fn oxil_metal_qwen4_sync() -> Result<()>;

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
    }
}
