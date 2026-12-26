//! Secondary `cxx` FFI bridge for Mistral 5 extended capabilities:
//! - Multi-slot `M5SessionSlot` pool (`HotSessionPool` + `parked_side` + `Esc` rewind + `HotFork`)
//! - Raw GDP/DSA KV snapshot, restore, and NoPE slice load/copy (NVMe `M5S1` + HYPIC-M5)
//! - (Upcoming Steps 4-6: HYPIC-M5 affine GDP, lazy 30-block Vision ViT, Continuous Batching `B=1..32`)

#[allow(
    unsafe_code,
    missing_docs,
    clippy::clone_on_copy,
    clippy::similar_names,
    clippy::too_many_arguments
)]
#[cxx::bridge(namespace = "oxil::metal")]
pub(crate) mod raw_m5 {
    /// Exact byte sizes and geometry of a Mistral 5 session slot's recurrent + KV state.
    #[derive(Debug, Clone, Copy, Default)]
    struct M5StateLayout {
        gdp_snapshot_bytes: u64,
        num_gdp_layers: u32,
        num_dsa_layers: u32,
        dsa_kv_row_bytes: u32,
        dsa_idx_row_bytes: u32,
        kv_mode: u32,
        has_mtp: bool,
        dim: u32,
    }

    #[derive(Debug, Clone, Copy, Default)]
    struct M5VisionLayerDesc {
        attn_norm_off: u64,
        wq_off: u64,
        wq_scale_off: u64,
        wk_off: u64,
        wk_scale_off: u64,
        wv_off: u64,
        wv_scale_off: u64,
        wo_off: u64,
        wo_scale_off: u64,
        ffn_norm_off: u64,
        w1_off: u64,
        w1_scale_off: u64,
        w2_off: u64,
        w2_scale_off: u64,
        w3_off: u64,
        w3_scale_off: u64,
    }

    #[derive(Debug, Clone)]
    struct M5VisionInitDesc {
        shard_path: String,
        hidden_dim: u32,
        intermediate_dim: u32,
        num_heads: u32,
        patch_size: u32,
        out_dim: u32,
        rope_theta: f32,
        norm_eps: f32,
        patch_conv_off: u64,
        ln_pre_off: u64,
        pre_mm_norm_off: u64,
        patch_merger_off: u64,
        patch_merger_scale_off: u64,
        adapter_w_in_off: u64,
        adapter_w_in_scale_off: u64,
        adapter_w_out_off: u64,
        adapter_w_out_scale_off: u64,
        layers: Vec<M5VisionLayerDesc>,
    }

    unsafe extern "C++" {
        include!("oxil_mistral5_state.hpp");
        include!("oxil_mistral5_vision.hpp");
        include!("oxil_mistral5_affine.hpp");
        include!("oxil_ggml.hpp");

        fn oxil_metal_m5_slot_create(handle: u64, initial_kv_cap: u32) -> Result<u32>;
        fn oxil_metal_m5_slot_destroy(handle: u64, slot_id: u32) -> Result<()>;
        fn oxil_metal_m5_slot_bind(handle: u64, slot_id: u32) -> Result<()>;
        fn oxil_metal_m5_slot_active(handle: u64) -> Result<u32>;
        fn oxil_metal_m5_slot_kv_pos(handle: u64, slot_id: u32) -> Result<u32>;
        fn oxil_metal_m5_slot_mtp_kv_pos(handle: u64, slot_id: u32) -> Result<u32>;
        fn oxil_metal_m5_slot_mem_bytes(handle: u64, slot_id: u32) -> Result<u64>;
        fn oxil_metal_m5_slot_reset(handle: u64, slot_id: u32) -> Result<()>;
        fn oxil_metal_m5_slot_clone_prefix(
            handle: u64,
            src_slot: u32,
            dst_slot: u32,
            prefix_tokens: u32,
        ) -> Result<()>;
        fn oxil_metal_m5_state_layout(handle: u64) -> Result<M5StateLayout>;
        fn oxil_metal_m5_snapshot_gdp(handle: u64, slot_id: u32, out_gdp: &mut [u8]) -> Result<()>;
        fn oxil_metal_m5_restore_gdp(
            handle: u64,
            slot_id: u32,
            in_gdp: &[u8],
            kv_pos: u32,
            mtp_kv_pos: u32,
        ) -> Result<()>;
        #[allow(clippy::too_many_arguments)]
        fn oxil_metal_m5_slice_kv_copy(
            handle: u64,
            slot_id: u32,
            tok_start: u32,
            tok_len: u32,
            include_mtp: bool,
            out_kv: &mut [u8],
            out_idx: &mut [u8],
        ) -> Result<()>;
        #[allow(clippy::too_many_arguments)]
        fn oxil_metal_m5_slice_kv_load(
            handle: u64,
            slot_id: u32,
            tok_dst: u32,
            tok_len: u32,
            include_mtp: bool,
            in_kv: &[u8],
            in_idx: &[u8],
        ) -> Result<()>;

        fn oxil_metal_m5_hypic_begin_chunk(handle: u64, seam_skip_tokens: u32) -> Result<()>;
        fn oxil_metal_m5_hypic_abort_chunk(handle: u64) -> Result<()>;
        fn oxil_metal_m5_snapshot_gdp_probes(
            handle: u64,
            slot_id: u32,
            layer_indices: &[u32],
            out_bf16: &mut [u16],
        ) -> Result<()>;
        fn oxil_metal_m5_hypic_finish_chunk(
            handle: u64,
            slot_id: u32,
            seam_probe_bytes: &[u8],
        ) -> Result<Vec<u8>>;
        fn oxil_metal_m5_hypic_compose_chunk(
            handle: u64,
            slot_id: u32,
            blob: &[u8],
            new_kv_pos: u32,
            new_mtp_kv_pos: u32,
        ) -> Result<()>;
        fn oxil_metal_m5_verify_hypic_gdp() -> f32;
        fn oxil_metal_m5_forward_no_head(
            handle: u64,
            tokens: &[u32],
            sync_mtp_prefill: bool,
        ) -> Result<()>;
        fn oxil_metal_m5_forward_mm(
            handle: u64,
            tokens: &[u32],
            img_token_id: u32,
            mm_embeds_bf16: &[u16],
            copy_last_logits: bool,
            sync_mtp_prefill: bool,
            out_logits: &mut [f32],
        ) -> Result<u32>;
        fn oxil_metal_m5_forward_batch(
            handle: u64,
            slot_ids: &[u32],
            tokens: &[u32],
            copy_logits: bool,
            out_logits: &mut [f32],
        ) -> Result<Vec<u32>>;
        fn oxil_metal_m5_forward_batch_mtp(
            handle: u64,
            slot_ids: &[u32],
            tokens: &[u32],
            verify_len: u32,
            copy_logits: bool,
            out_logits: &mut [f32],
        ) -> Result<Vec<u32>>;
        fn oxil_metal_m5_verify_batch_kernels() -> f32;
        fn oxil_metal_m5_verify_affine() -> f32;

        fn oxil_metal_m5_vision_create(desc: &M5VisionInitDesc) -> Result<u64>;
        fn oxil_metal_m5_vision_destroy(handle: u64);
        fn oxil_metal_m5_vision_warmup(handle: u64) -> Result<()>;
        fn oxil_metal_m5_vision_evict(handle: u64) -> Result<()>;
        fn oxil_metal_m5_vision_is_resident(handle: u64) -> Result<bool>;
        fn oxil_metal_m5_vision_encode(
            handle: u64,
            img_chw_f32: &[f32],
            gh: u32,
            gw: u32,
        ) -> Result<Vec<u16>>;
        fn oxil_metal_m5_verify_vision_vit() -> f32;
        fn oxil_metal_m5_verify_vision_vit_fp8() -> f32;

        fn oxil_metal_ggml_eval_dequant(
            ggml_type: u32,
            rows: u32,
            cols: u32,
            w_raw: &[u8],
            out_bf16: &mut [u16],
        ) -> Result<()>;
        #[allow(clippy::too_many_arguments)]
        fn oxil_metal_ggml_eval_linear(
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
        ) -> Result<()>;
        #[allow(clippy::too_many_arguments)]
        fn oxil_metal_ggml_eval_moe(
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
        ) -> Result<()>;
    }
}
