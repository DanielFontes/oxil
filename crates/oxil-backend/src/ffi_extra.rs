//! Secondary `cxx` FFI bridge for Pillar C compression ops (per-row INT8 GDN & `TurboQuant` 4-bit KV).

#[allow(unsafe_code, clippy::too_many_arguments)]
#[cxx::bridge(namespace = "oxil::bridge")]
pub(crate) mod raw_extra {
    unsafe extern "C++" {
        include!("bridge.hpp");
        include!("kernels_pillar_c.hpp");

        type MlxArray = crate::ffi::raw::MlxArray;
        type MlxArrayPair = crate::ffi::raw::MlxArrayPair;
        type MlxEvalList = crate::ffi::raw::MlxEvalList;
        type SafetensorsMap = crate::ffi::raw::SafetensorsMap;
        type SafetensorsExport;
        type QsaDecodePrepOut;
        type MoeSortOut;
        type GdnVerifyL2Out;
        type DFlashSelectOut;

        fn op_quantize_per_row_int8(x: &MlxArray) -> Result<UniquePtr<MlxArrayPair>>;
        fn op_dequantize_per_row_int8(
            q: &MlxArray,
            scales: &MlxArray,
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_gdn_slice_heads_bf16(
            tensor_4d: &MlxArray,
            active_v_heads: &[i32],
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_gdn_compose_affine_dedup(
            s_in: &MlxArray,
            s_end_bf16: &MlxArray,
            m_active_bf16: &MlxArray,
            u_active_bf16: &MlxArray,
            active_v_heads: &[i32],
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_gdn_zero_v_transition(
            k: &MlxArray,
            g: &MlxArray,
            beta: &MlxArray,
            active_v_heads: &[i32],
            m_prev: &MlxArray,
            has_prev: bool,
            prev_pos: &[i32],
        ) -> Result<UniquePtr<MlxArray>>;

        fn op_tq4_pack(x: &MlxArray, block_offset: i32) -> Result<UniquePtr<MlxArrayPair>>;
        fn op_tq4_rerotate_assemble(
            k_rope_i8: &MlxArray,
            k_rope_scales: &MlxArray,
            static_codes: &MlxArray,
            static_scales: &MlxArray,
            offset: i32,
            rope_theta: f32,
        ) -> Result<UniquePtr<MlxArrayPair>>;
        fn op_tq4_unpack(
            codes: &MlxArray,
            scales: &MlxArray,
            block_offset: i32,
            out_bf16: bool,
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_qsa_tq4_attention(
            queries: &MlxArray,
            k_codes_buf: &MlxArray,
            k_scales_buf: &MlxArray,
            v_codes_buf: &MlxArray,
            v_scales_buf: &MlxArray,
            top_blocks: &MlxArray,
            has_sparse: bool,
            past_len: i32,
            compress_ratio: i32,
            scale: f32,
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_qsa_tq4_attention_tree(
            queries: &MlxArray,
            k_codes_buf: &MlxArray,
            k_scales_buf: &MlxArray,
            v_codes_buf: &MlxArray,
            v_scales_buf: &MlxArray,
            top_blocks: &MlxArray,
            has_sparse: bool,
            past_len: i32,
            compress_ratio: i32,
            scale: f32,
            trunk_len: i32,
            fork_idx: i32,
        ) -> Result<UniquePtr<MlxArray>>;

        fn op_quantized_embedding_single_row(
            row_idx: i32,
            w: &MlxArray,
            scales: &MlxArray,
            biases: &MlxArray,
            has_biases: bool,
            group_size: i32,
            bits: i32,
            mode: &str,
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_dequantize_affine(
            w: &MlxArray,
            scales: &MlxArray,
            biases: &MlxArray,
            has_biases: bool,
            group_size: i32,
            bits: i32,
            mode: &str,
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_qsa_decode_prep(
            fused: &MlxArray,
            q_norm: &MlxArray,
            k_norm: &MlxArray,
            q_idx_norm: &MlxArray,
            num_heads: i32,
            num_kv_heads: i32,
            head_dim: i32,
            idx_heads: i32,
            idx_dim: i32,
            offset: i32,
            rope_theta: f32,
            eps: f32,
            emit_pre_rope: bool,
        ) -> Result<UniquePtr<QsaDecodePrepOut>>;
        fn op_qsa_decode_prep_tree(
            fused: &MlxArray,
            q_norm: &MlxArray,
            k_norm: &MlxArray,
            q_idx_norm: &MlxArray,
            num_heads: i32,
            num_kv_heads: i32,
            head_dim: i32,
            idx_heads: i32,
            idx_dim: i32,
            offset: i32,
            rope_theta: f32,
            eps: f32,
            emit_pre_rope: bool,
            trunk_len: i32,
            fork_idx: i32,
        ) -> Result<UniquePtr<QsaDecodePrepOut>>;
        fn op_qsa_decode_gate(
            attn: &MlxArray,
            fused: &MlxArray,
            num_heads: i32,
            head_dim: i32,
        ) -> Result<UniquePtr<MlxArray>>;
        fn qsa_prep_take_q(out: Pin<&mut QsaDecodePrepOut>) -> UniquePtr<MlxArray>;
        fn qsa_prep_take_k(out: Pin<&mut QsaDecodePrepOut>) -> UniquePtr<MlxArray>;
        fn qsa_prep_take_v(out: Pin<&mut QsaDecodePrepOut>) -> UniquePtr<MlxArray>;
        fn qsa_prep_take_q_idx(out: Pin<&mut QsaDecodePrepOut>) -> UniquePtr<MlxArray>;
        fn qsa_prep_take_k_idx(out: Pin<&mut QsaDecodePrepOut>) -> UniquePtr<MlxArray>;
        fn qsa_prep_take_pre_rope_k(out: Pin<&mut QsaDecodePrepOut>) -> UniquePtr<MlxArray>;

        fn op_qsa_pool_aligned_blocks(
            aligned_raw_keys: &MlxArray,
            k_layernorm: &MlxArray,
            block_offset: i32,
            compress_ratio: i32,
            rope_dims: i32,
            rope_theta: f32,
            eps: f32,
        ) -> Result<UniquePtr<MlxArray>>;

        fn op_qsa_build_quest_pages(
            pooled_keys_buf: &MlxArray,
            start_page: i32,
            end_page: i32,
            page_blocks: i32,
        ) -> Result<UniquePtr<MlxArray>>;

        fn op_qsa_select_topk_quest(
            q_rot: &MlxArray,
            pooled_keys_buf: &MlxArray,
            page_bounds_buf: &MlxArray,
            valid_blocks: i32,
            valid_pages: i32,
            past_len: i32,
            compress_ratio: i32,
            block_topk: i32,
            page_blocks: i32,
            page_topk: i32,
        ) -> Result<UniquePtr<MlxArray>>;

        fn safetensors_map_new() -> UniquePtr<SafetensorsMap>;
        fn safetensors_map_insert(map: Pin<&mut SafetensorsMap>, key: &str, arr: &MlxArray);
        fn save_safetensors_file(path: &str, map: &SafetensorsMap) -> Result<()>;
        fn safetensors_prepare_export(
            map: Pin<&mut SafetensorsMap>,
        ) -> Result<UniquePtr<SafetensorsExport>>;
        fn safetensors_export_header(exp: &SafetensorsExport) -> String;
        fn safetensors_export_count(exp: &SafetensorsExport) -> usize;
        fn safetensors_export_ptr(exp: &SafetensorsExport, idx: usize) -> u64;
        fn safetensors_export_nbytes(exp: &SafetensorsExport, idx: usize) -> u64;

        fn op_argmax_tokens(logits: &MlxArray) -> Result<Vec<i32>>;
        fn op_logits_tail_pruned(
            logits: &MlxArray,
            cutoff_delta: f32,
            top_k: i32,
        ) -> Result<Vec<u64>>;
        fn op_logits_tail_pruned_per_row(
            logits: &MlxArray,
            cutoffs: &[f32],
            top_ks: &[i32],
        ) -> Result<Vec<u64>>;

        fn op_moe_sort_tokens_with_inv(
            x: &MlxArray,
            indices: &MlxArray,
        ) -> Result<UniquePtr<MoeSortOut>>;
        fn op_moe_route_and_sort_small(
            x: &MlxArray,
            router_logits: &MlxArray,
            top_k: i32,
        ) -> Result<UniquePtr<MoeSortOut>>;
        fn moe_sort_take_x(out: Pin<&mut MoeSortOut>) -> UniquePtr<MlxArray>;
        fn moe_sort_take_idx(out: Pin<&mut MoeSortOut>) -> UniquePtr<MlxArray>;
        fn moe_sort_take_inv(out: Pin<&mut MoeSortOut>) -> UniquePtr<MlxArray>;
        fn moe_sort_take_scores(out: Pin<&mut MoeSortOut>) -> UniquePtr<MlxArray>;
        fn op_moe_unsort_combine_prefill(
            sorted_y: &MlxArray,
            inv_order: &MlxArray,
            scores: &MlxArray,
            shared_out: &MlxArray,
            shared_gate_logit: &MlxArray,
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_hc_inject_and_norm(
            hyper_in: &MlxArray,
            branch: &MlxArray,
            inj: &MlxArray,
            hc_norm: &MlxArray,
            eps: f32,
        ) -> Result<UniquePtr<MlxArrayPair>>;

        fn op_gdn_verify_l2_with_s1(
            q: &MlxArray,
            k: &MlxArray,
            v: &MlxArray,
            g: &MlxArray,
            beta: &MlxArray,
            initial_state: &MlxArray,
            has_state: bool,
        ) -> Result<UniquePtr<GdnVerifyL2Out>>;
        fn op_gdn_verify_multi(
            q: &MlxArray,
            k: &MlxArray,
            v: &MlxArray,
            g: &MlxArray,
            beta: &MlxArray,
            initial_state: &MlxArray,
            has_state: bool,
            steps: i32,
        ) -> Result<UniquePtr<MlxArrayPair>>;
        fn op_gdn_verify_multi_tree(
            q: &MlxArray,
            k: &MlxArray,
            v: &MlxArray,
            g: &MlxArray,
            beta: &MlxArray,
            initial_state: &MlxArray,
            has_state: bool,
            steps: i32,
            trunk_len: i32,
            fork_idx: i32,
        ) -> Result<UniquePtr<MlxArrayPair>>;
        fn op_gdn_verify_rollback(
            k: &MlxArray,
            v: &MlxArray,
            g: &MlxArray,
            beta: &MlxArray,
            initial_state: &MlxArray,
            has_state: bool,
            steps: i32,
        ) -> Result<UniquePtr<MlxArray>>;
        fn gdn_l2_take_output(out: Pin<&mut GdnVerifyL2Out>) -> UniquePtr<MlxArray>;
        fn gdn_l2_take_s1(out: Pin<&mut GdnVerifyL2Out>) -> UniquePtr<MlxArray>;
        fn gdn_l2_take_s2(out: Pin<&mut GdnVerifyL2Out>) -> UniquePtr<MlxArray>;

        fn op_qmv_q6_l2(
            x: &MlxArray,
            w: &MlxArray,
            scales: &MlxArray,
            biases: &MlxArray,
        ) -> Result<UniquePtr<MlxArray>>;

        fn op_qmv_small_batch(
            x: &MlxArray,
            w: &MlxArray,
            scales: &MlxArray,
            biases: &MlxArray,
            group_size: i32,
            bits: i32,
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_qmv_small_batch_narrow_vocab(
            x: &MlxArray,
            w: &MlxArray,
            scales: &MlxArray,
            biases: &MlxArray,
            group_size: i32,
            bits: i32,
            prefix_rows: i32,
            tail_start: i32,
            tail_rows: i32,
        ) -> Result<UniquePtr<MlxArray>>;
        #[allow(clippy::too_many_arguments)]
        fn op_moe_grouped_l8(
            x: &MlxArray,
            router_logits: &MlxArray,
            shared_gate_logit: &MlxArray,
            rgu_w: &MlxArray,
            rgu_s: &MlxArray,
            rgu_b: &MlxArray,
            rdn_w: &MlxArray,
            rdn_s: &MlxArray,
            rdn_b: &MlxArray,
            sgu_w: &MlxArray,
            sgu_s: &MlxArray,
            sgu_b: &MlxArray,
            sdn_w: &MlxArray,
            sdn_s: &MlxArray,
            sdn_b: &MlxArray,
            top_k: i32,
            qspec: &[i32],
        ) -> Result<UniquePtr<MlxArray>>;

        fn op_dflash_grouped_conv(
            x: &MlxArray,
            delta_f32: &MlxArray,
            base_f32: &MlxArray,
            taps: i32,
            num_groups: i32,
            group_size: i32,
        ) -> Result<UniquePtr<MlxArray>>;
        #[allow(clippy::too_many_arguments)]
        fn op_dflash_grouped_conv_packed(
            x: &MlxArray,
            proj: &MlxArray,
            base_f32: &MlxArray,
            residual: &MlxArray,
            has_residual: bool,
            side: i32,
            taps: i32,
            num_groups: i32,
            group_size: i32,
        ) -> Result<UniquePtr<MlxArray>>;

        fn op_dflash_select_gpu(
            logits: &MlxArray,
            h_proj: &MlxArray,
            pred_cb: &MlxArray,
            succ_cb: &MlxArray,
            anchor_id: i32,
            out_mult: f32,
            softcap: f32,
            vocab_prefix: i32,
            vocab_tail_start: i32,
        ) -> Result<UniquePtr<DFlashSelectOut>>;
        fn dflash_sel_take_ids(out: Pin<&mut DFlashSelectOut>) -> UniquePtr<MlxArray>;
        fn dflash_sel_take_unary(out: Pin<&mut DFlashSelectOut>) -> UniquePtr<MlxArray>;
        fn dflash_sel_take_pair(out: Pin<&mut DFlashSelectOut>) -> UniquePtr<MlxArray>;
        fn op_dflash_ring_attn(
            q: &MlxArray,
            ring_k: &MlxArray,
            ring_v: &MlxArray,
            blk_k: &MlxArray,
            blk_v: &MlxArray,
            ctx_len: i32,
            scale: f32,
            is_causal: bool,
        ) -> Result<UniquePtr<MlxArray>>;
        #[allow(clippy::too_many_arguments)]
        fn op_dflash_qkv_prep(
            qkv: &MlxArray,
            q_norm: &MlxArray,
            k_norm: &MlxArray,
            num_heads: i32,
            num_kv_heads: i32,
            head_dim: i32,
            offset: i32,
            rope_theta: f32,
            eps: f32,
        ) -> Result<UniquePtr<DFlashSelectOut>>;

        fn op_layer_norm(
            x: &MlxArray,
            weight: &MlxArray,
            bias: &MlxArray,
            eps: f32,
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_gelu(x: &MlxArray, approximate_tanh: bool) -> Result<UniquePtr<MlxArray>>;
        fn op_apply_cos_sin_rope(
            x: &MlxArray,
            cos: &MlxArray,
            sin: &MlxArray,
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_concat_list(list: &MlxEvalList, axis: i32) -> Result<UniquePtr<MlxArray>>;
        fn array_from_raw_bytes(
            data: &[u8],
            shape: &[i32],
            dtype_code: i32,
        ) -> Result<UniquePtr<MlxArray>>;
        fn array_append_rows_raw_bytes(
            table: &MlxArray,
            rows: &[i32],
            out: &mut Vec<u8>,
        ) -> Result<i32>;
    }
}
