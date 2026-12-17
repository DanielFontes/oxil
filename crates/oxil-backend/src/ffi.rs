//! Low-level cxx FFI boundary to `libmlx`.
//!
//! All unsafe FFI declarations in `oxil-backend` are confined to this private module.

#[allow(unsafe_code, clippy::too_many_arguments)]
#[cxx::bridge(namespace = "oxil::bridge")]
pub(crate) mod raw {
    unsafe extern "C++" {
        include!("bridge.hpp");
        include!("kernels.hpp");

        type MlxArray;
        type MlxArrayPair;
        type MlxEvalList;
        type SafetensorsMap;
        type GdnDecodePrepOut;
        type HcDecodeOut;
        type QuantizedTriple;

        fn mlx_version() -> String;
        fn mlx_compiled_version() -> String;
        fn gpu_is_available() -> bool;
        fn active_memory_bytes() -> u64;
        fn peak_memory_bytes() -> u64;
        fn reset_peak_memory();
        fn recommended_working_set_bytes() -> u64;
        fn clear_gpu_cache();
        fn eval_array(arr: &MlxArray) -> Result<()>;
        fn synchronize_default_stream() -> Result<()>;

        fn load_safetensors_file(path: &str) -> Result<UniquePtr<SafetensorsMap>>;
        fn safetensors_keys(map: &SafetensorsMap) -> Vec<String>;
        fn safetensors_contains(map: &SafetensorsMap, key: &str) -> bool;
        fn safetensors_take(
            map: Pin<&mut SafetensorsMap>,
            key: &str,
        ) -> Result<UniquePtr<MlxArray>>;

        fn pair_take_first(pair: Pin<&mut MlxArrayPair>) -> Result<UniquePtr<MlxArray>>;
        fn pair_take_second(pair: Pin<&mut MlxArrayPair>) -> Result<UniquePtr<MlxArray>>;

        fn array_from_f32(data: &[f32], shape: &[i32]) -> Result<UniquePtr<MlxArray>>;
        fn array_from_i32(data: &[i32], shape: &[i32]) -> Result<UniquePtr<MlxArray>>;
        fn array_from_i64(data: &[i64], shape: &[i32]) -> Result<UniquePtr<MlxArray>>;
        fn array_zeros_like_dtype(
            shape: &[i32],
            dtype_ref: &MlxArray,
        ) -> Result<UniquePtr<MlxArray>>;
        fn array_zeros_f32(shape: &[i32]) -> Result<UniquePtr<MlxArray>>;
        fn array_zeros_dtype(shape: &[i32], dtype_code: i32) -> Result<UniquePtr<MlxArray>>;
        fn array_clone(arr: &MlxArray) -> UniquePtr<MlxArray>;
        fn array_to_f32(arr: &MlxArray) -> Result<Vec<f32>>;
        fn array_to_i64(arr: &MlxArray) -> Result<Vec<i64>>;
        fn array_shape(arr: &MlxArray) -> Vec<i32>;
        fn array_nbytes(arr: &MlxArray) -> u64;

        fn op_reshape(arr: &MlxArray, shape: &[i32]) -> Result<UniquePtr<MlxArray>>;
        fn op_transpose(arr: &MlxArray, axes: &[i32]) -> Result<UniquePtr<MlxArray>>;
        fn op_slice(arr: &MlxArray, start: &[i32], stop: &[i32]) -> Result<UniquePtr<MlxArray>>;
        fn op_concat2(a: &MlxArray, b: &MlxArray, axis: i32) -> Result<UniquePtr<MlxArray>>;
        fn op_tile(arr: &MlxArray, reps: &[i32]) -> Result<UniquePtr<MlxArray>>;
        fn op_expand_dims(arr: &MlxArray, axis: i32) -> Result<UniquePtr<MlxArray>>;
        fn op_squeeze(arr: &MlxArray, axis: i32) -> Result<UniquePtr<MlxArray>>;
        fn op_take_axis(
            arr: &MlxArray,
            indices: &MlxArray,
            axis: i32,
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_take_along_axis(
            arr: &MlxArray,
            indices: &MlxArray,
            axis: i32,
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_cast_f32(arr: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn op_cast_like(arr: &MlxArray, target: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn op_scatter_add_rows(
            base: &MlxArray,
            row_indices: &MlxArray,
            values: &MlxArray,
        ) -> Result<UniquePtr<MlxArray>>;

        fn op_add(lhs: &MlxArray, rhs: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn op_sub(lhs: &MlxArray, rhs: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn op_mul(lhs: &MlxArray, rhs: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn op_div(lhs: &MlxArray, rhs: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn op_scale(arr: &MlxArray, scalar: f32) -> Result<UniquePtr<MlxArray>>;
        fn op_sigmoid(arr: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn op_silu(arr: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn op_sign_sqrt_clamped(arr: &MlxArray, eps: f32) -> Result<UniquePtr<MlxArray>>;
        fn op_sum_axis(arr: &MlxArray, axis: i32, keepdims: bool) -> Result<UniquePtr<MlxArray>>;
        fn op_mean_axis(arr: &MlxArray, axis: i32, keepdims: bool) -> Result<UniquePtr<MlxArray>>;
        fn op_softmax(arr: &MlxArray, axis: i32, precise: bool) -> Result<UniquePtr<MlxArray>>;
        fn op_topk_indices(arr: &MlxArray, k: i32) -> Result<UniquePtr<MlxArray>>;
        fn op_argmax_last_token(logits: &MlxArray) -> Result<i32>;

        fn op_matmul(lhs: &MlxArray, rhs: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn op_linear_dense(x: &MlxArray, weight: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn op_quantized_matmul(
            x: &MlxArray,
            w: &MlxArray,
            scales: &MlxArray,
            biases: &MlxArray,
            has_biases: bool,
            group_size: i32,
            bits: i32,
            mode: &str,
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_quantized_embedding(
            indices: &MlxArray,
            w: &MlxArray,
            scales: &MlxArray,
            biases: &MlxArray,
            has_biases: bool,
            group_size: i32,
            bits: i32,
            mode: &str,
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_gather_qmm(
            x: &MlxArray,
            w: &MlxArray,
            scales: &MlxArray,
            biases: &MlxArray,
            has_biases: bool,
            rhs_indices: &MlxArray,
            group_size: i32,
            bits: i32,
            mode: &str,
            sorted_indices: bool,
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_gather_mm(
            x: &MlxArray,
            w: &MlxArray,
            rhs_indices: &MlxArray,
            sorted_indices: bool,
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_rms_norm(
            input: &MlxArray,
            weight: &MlxArray,
            eps: f32,
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_zero_centered_rms_norm(
            input: &MlxArray,
            weight: &MlxArray,
            group_size: i32,
            eps: f32,
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_rms_norm_gated(
            input: &MlxArray,
            weight: &MlxArray,
            gate: &MlxArray,
            eps: f32,
            use_sigmoid: bool,
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_conv1d(
            input: &MlxArray,
            weight: &MlxArray,
            stride: i32,
            padding: i32,
            dilation: i32,
            groups: i32,
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_rope(
            input: &MlxArray,
            dims: i32,
            base: f32,
            offset: i32,
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_sdpa(
            q: &MlxArray,
            k: &MlxArray,
            v: &MlxArray,
            scale: f32,
            causal: bool,
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_sdpa_masked(
            q: &MlxArray,
            k: &MlxArray,
            v: &MlxArray,
            scale: f32,
            bool_mask: &MlxArray,
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_gdn_normalize_qk(q: &MlxArray, k: &MlxArray) -> Result<UniquePtr<MlxArrayPair>>;
        fn op_gdn_compute_g_beta(
            a_log: &MlxArray,
            a: &MlxArray,
            b: &MlxArray,
            dt_bias: &MlxArray,
        ) -> Result<UniquePtr<MlxArrayPair>>;
        fn op_gated_delta_update(
            q: &MlxArray,
            k: &MlxArray,
            v: &MlxArray,
            g: &MlxArray,
            beta: &MlxArray,
            initial_state: &MlxArray,
            has_state: bool,
        ) -> Result<UniquePtr<MlxArrayPair>>;

        fn op_qsa_pool_keys(
            raw_keys: &MlxArray,
            k_layernorm: &MlxArray,
            start_block: i32,
            compress_ratio: i32,
            rope_dims: i32,
            rope_theta: f32,
            eps: f32,
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_qsa_build_mask(
            query: &MlxArray,
            pooled_keys: &MlxArray,
            past_len: i32,
            key_len: i32,
            compress_ratio: i32,
            block_topk: i32,
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_moe_sort_tokens(x: &MlxArray, indices: &MlxArray) -> Result<UniquePtr<MlxArrayPair>>;
        fn op_moe_unsort_output(
            sorted_y: &MlxArray,
            original_indices: &MlxArray,
            batch: i32,
            seq_len: i32,
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_gdn_chunk_gamma(g: &MlxArray) -> Result<Vec<f32>>;
        fn op_gdn_gamma_tensor(g: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn op_cast_bf16(x: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn eval_list_new() -> UniquePtr<MlxEvalList>;
        fn eval_list_push(list: Pin<&mut MlxEvalList>, arr: &MlxArray);
        fn eval_list_run(list: Pin<&mut MlxEvalList>) -> Result<()>;
        fn op_gdn_extract_affine_active(
            k: &MlxArray,
            g: &MlxArray,
            beta: &MlxArray,
            s_start: &MlxArray,
            s_end: &MlxArray,
            active_v_heads: &[i32],
            store_bf16: bool,
        ) -> Result<UniquePtr<MlxArrayPair>>;
        fn op_gdn_extract_full_from_body(
            k_seam: &MlxArray,
            g_seam: &MlxArray,
            beta_seam: &MlxArray,
            m_body: &MlxArray,
            s_start: &MlxArray,
            s_end: &MlxArray,
            active_body_heads: &[i32],
            active_full_heads: &[i32],
            store_bf16: bool,
        ) -> Result<UniquePtr<MlxArrayPair>>;
        fn op_gdn_compose_affine_active(
            s_in: &MlxArray,
            m_active: &MlxArray,
            u_all: &MlxArray,
            active_v_heads: &[i32],
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_rel_l2_diff(approx: &MlxArray, reference: &MlxArray) -> Result<f32>;
        fn op_rel_l2_diff_tensor(
            approx: &MlxArray,
            reference: &MlxArray,
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_kl_divergence_last_token(
            approx_logits: &MlxArray,
            ref_logits: &MlxArray,
        ) -> Result<f64>;

        fn op_zero_centered_rms_norm_metal(
            input: &MlxArray,
            weight: &MlxArray,
            group_size: i32,
            eps: f32,
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_rms_norm_gated_metal(
            input: &MlxArray,
            weight: &MlxArray,
            gate: &MlxArray,
            eps: f32,
            use_sigmoid: bool,
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_rms_norm_gated_fused_metal(
            input: &MlxArray,
            weight: &MlxArray,
            fused: &MlxArray,
            z_offset: i32,
            eps: f32,
            use_sigmoid: bool,
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_hc_mix_streams(
            up: &MlxArray,
            normed: &MlxArray,
            hc_count: i32,
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_hc_inject(
            hyper_input: &MlxArray,
            branch: &MlxArray,
            injection_weights: &MlxArray,
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_hc_down_silu_inject(
            raw_down_inj: &MlxArray,
            down_dim: i32,
            hc_count: i32,
        ) -> Result<UniquePtr<MlxArrayPair>>;
        fn op_swiglu_split(gate_up: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn op_slice_update_inplace(
            src: Pin<&mut MlxArray>,
            update: &MlxArray,
            start: &[i32],
            stop: &[i32],
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_gdn_decode_prep(
            conv_state: &MlxArray,
            fused_qkvzba: &MlxArray,
            conv_weight: &MlxArray,
            a_log: &MlxArray,
            dt_bias: &MlxArray,
            key_heads: i32,
            value_heads: i32,
            head_dim: i32,
            z_dim: i32,
        ) -> Result<UniquePtr<GdnDecodePrepOut>>;
        fn op_gdn_decode_prep_tree(
            conv_state: &MlxArray,
            fused_qkvzba: &MlxArray,
            conv_weight: &MlxArray,
            a_log: &MlxArray,
            dt_bias: &MlxArray,
            key_heads: i32,
            value_heads: i32,
            head_dim: i32,
            z_dim: i32,
            trunk_len: i32,
            fork_idx: i32,
        ) -> Result<UniquePtr<GdnDecodePrepOut>>;
        fn gdn_prep_take_conv(out: Pin<&mut GdnDecodePrepOut>) -> Result<UniquePtr<MlxArray>>;
        fn gdn_prep_take_q(out: Pin<&mut GdnDecodePrepOut>) -> Result<UniquePtr<MlxArray>>;
        fn gdn_prep_take_k(out: Pin<&mut GdnDecodePrepOut>) -> Result<UniquePtr<MlxArray>>;
        fn gdn_prep_take_v(out: Pin<&mut GdnDecodePrepOut>) -> Result<UniquePtr<MlxArray>>;
        fn gdn_prep_take_g(out: Pin<&mut GdnDecodePrepOut>) -> Result<UniquePtr<MlxArray>>;
        fn gdn_prep_take_beta(out: Pin<&mut GdnDecodePrepOut>) -> Result<UniquePtr<MlxArray>>;

        fn op_moe_decode_fused(
            x: &MlxArray,
            router_w: &MlxArray,
            router_s: &MlxArray,
            router_b: &MlxArray,
            r_gu_w: &MlxArray,
            r_gu_s: &MlxArray,
            r_gu_b: &MlxArray,
            r_d_w: &MlxArray,
            r_d_s: &MlxArray,
            r_d_b: &MlxArray,
            sh_gu_w: &MlxArray,
            sh_gu_s: &MlxArray,
            sh_gu_b: &MlxArray,
            sh_d_w: &MlxArray,
            sh_d_s: &MlxArray,
            sh_d_b: &MlxArray,
            gate_w: &MlxArray,
            gate_s: &MlxArray,
            gate_b: &MlxArray,
            qspec: &[i32],
        ) -> Result<UniquePtr<MlxArray>>;

        fn op_hc_decode_fused(
            hyper_in: &MlxArray,
            prev_branch: &MlxArray,
            prev_inj: &MlxArray,
            has_write: bool,
            emit_updated_hyper: bool,
            hc_norm: &MlxArray,
            down_w: &MlxArray,
            down_s: &MlxArray,
            down_b: &MlxArray,
            up_w: &MlxArray,
            up_s: &MlxArray,
            up_b: &MlxArray,
            hidden_size: i32,
            lowrank_dim: i32,
            has_inject: bool,
            eps: f32,
            qspec: &[i32],
        ) -> Result<UniquePtr<HcDecodeOut>>;
        fn hc_decode_take_mixed(out: Pin<&mut HcDecodeOut>) -> Result<UniquePtr<MlxArray>>;
        fn hc_decode_take_inj(out: Pin<&mut HcDecodeOut>) -> Result<UniquePtr<MlxArray>>;
        fn hc_decode_take_hyper(out: Pin<&mut HcDecodeOut>) -> Result<UniquePtr<MlxArray>>;

        fn op_quantize_affine(
            w: &MlxArray,
            group_size: i32,
            bits: i32,
        ) -> Result<UniquePtr<QuantizedTriple>>;
        fn qtriple_take_weight(q: Pin<&mut QuantizedTriple>) -> Result<UniquePtr<MlxArray>>;
        fn qtriple_take_scales(q: Pin<&mut QuantizedTriple>) -> Result<UniquePtr<MlxArray>>;
        fn qtriple_take_biases(q: Pin<&mut QuantizedTriple>) -> Result<UniquePtr<MlxArray>>;

        fn op_qsa_select_topk_blocks(
            q_rot: &MlxArray,
            pooled_keys_buf: &MlxArray,
            valid_blocks: i32,
            past_len: i32,
            compress_ratio: i32,
            block_topk: i32,
        ) -> Result<UniquePtr<MlxArray>>;
        fn op_qsa_sparse_attention(
            queries: &MlxArray,
            keys_buf: &MlxArray,
            values_buf: &MlxArray,
            top_blocks: &MlxArray,
            past_len: i32,
            compress_ratio: i32,
            scale: f32,
        ) -> Result<UniquePtr<MlxArray>>;
    }
}
