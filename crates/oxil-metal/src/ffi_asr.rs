//! `cxx` FFI bridge for OXIL's native Direct Metal 4 Cohere Transcribe 2.0 Nano ASR engine.
//!
//! Completely isolated from Qwen4, Mistral 5, and Universal LLM engines (`0 MiB` idle RAM).

#[allow(
    unsafe_code,
    missing_docs,
    clippy::clone_on_copy,
    clippy::similar_names,
    clippy::too_many_arguments
)]
#[cxx::bridge(namespace = "oxil::metal")]
pub(crate) mod raw_asr {
    /// Byte offsets inside the single BF16 `model.safetensors` for one Conformer encoder layer.
    #[derive(Debug, Clone, Copy, Default)]
    struct CohereEncLayerDesc {
        norm_ff1: u64,
        ff1_gate_w: u64,
        ff1_gate_b: u64,
        ff1_up_w: u64,
        ff1_up_b: u64,
        ff1_down_w: u64,
        ff1_down_b: u64,
        norm_attn: u64,
        q_w: u64,
        k_w: u64,
        v_w: u64,
        o_w: u64,
        o_b: u64,
        q_norm: u64,
        k_norm: u64,
        norm_conv: u64,
        pw1_w: u64,
        pw1_b: u64,
        dw_w: u64,
        dw_b: u64,
        bn_w: u64,
        bn_b: u64,
        bn_mean: u64,
        bn_var: u64,
        pw2_w: u64,
        pw2_b: u64,
        norm_ff2: u64,
        ff2_gate_w: u64,
        ff2_gate_b: u64,
        ff2_up_w: u64,
        ff2_up_b: u64,
        ff2_down_w: u64,
        ff2_down_b: u64,
    }

    /// Byte offsets inside `model.safetensors` for one Transformer decoder layer.
    #[derive(Debug, Clone, Copy, Default)]
    struct CohereDecLayerDesc {
        self_norm: u64,
        self_q_w: u64,
        self_k_w: u64,
        self_v_w: u64,
        self_o_w: u64,
        self_q_norm: u64,
        self_k_norm: u64,
        cross_norm: u64,
        cross_q_w: u64,
        cross_k_w: u64,
        cross_v_w: u64,
        cross_o_w: u64,
        cross_q_norm: u64,
        cross_k_norm: u64,
        ffn_norm: u64,
        ffn_gate_w: u64,
        ffn_up_w: u64,
        ffn_down_w: u64,
    }

    /// Full Cohere Transcribe 2.0 Nano initialization descriptor.
    struct CohereAsrInitDesc {
        safetensors_path: String,
        enc_dim: u32,
        enc_ff: u32,
        enc_heads: u32,
        enc_head_dim: u32,
        conv_kernel: u32,
        sub_channels: u32,
        num_mel_bins: u32,
        dec_dim: u32,
        dec_ff: u32,
        dec_heads: u32,
        dec_kv_heads: u32,
        dec_head_dim: u32,
        vocab_size: u32,
        rms_eps: f32,
        rope_theta: f32,
        eos_token_id: u32,
        nospeech_token_id: u32,
        // Subsampler offsets
        conv0_w: u64,
        conv0_b: u64,
        conv2_w: u64,
        conv2_b: u64,
        conv3_w: u64,
        conv3_b: u64,
        conv5_w: u64,
        conv5_b: u64,
        conv6_w: u64,
        conv6_b: u64,
        sub_out_w: u64,
        sub_out_b: u64,
        // Top-level encoder / bridge / decoder offsets
        enc_final_norm: u64,
        encoder_bridge_w: u64,
        dec_embed_w: u64,
        dec_final_norm: u64,
        enc_layers: Vec<CohereEncLayerDesc>,
        dec_layers: Vec<CohereDecLayerDesc>,
    }

    unsafe extern "C++" {
        include!("oxil-metal/cpp/oxil_cohere_asr.hpp");

        fn cohere_asr_create(desc: &CohereAsrInitDesc) -> Result<u64>;
        fn cohere_asr_transcribe(
            handle: u64,
            mel_f32: &[f32],
            num_frames: u32,
            prompt_ids: &[u32],
            max_tokens: u32,
        ) -> Result<Vec<u32>>;
        fn cohere_asr_destroy(handle: u64) -> Result<()>;
    }
}
