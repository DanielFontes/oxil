use super::*;
use oxil_models::{ReasoningEffort, UnivFamily};

fn mk_job(prompt_len: usize) -> UnivBatchJob {
    let (tx, _rx) = mpsc::unbounded_channel();
    UnivBatchJob {
        prompt_ids: vec![1u32; prompt_len],
        prefilled_user: false,
        params: UniversalGenParams {
            max_tokens: 32,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            presence_penalty: 0.0,
            seed: Some(7),
            reasoning_effort: ReasoningEffort::Off,
            enable_thinking: false,
            stop: Vec::new(),
        },
        cancel: CancellationToken::new(),
        event_tx: tx,
    }
}

#[test]
fn solo_fast_lane_unblocks_tiny_side_call_ahead_of_huge_cold_prefill_only() {
    let mut q = VecDeque::from([mk_job(8_000), mk_job(320)]);
    let picked = pop_solo_fast_lane(&mut q, 8);
    assert_eq!(picked.map(|j| j.prompt_ids.len()), Some(320));
    assert_eq!(q.len(), 1);

    // B=4 short swarm -> must NOT serialize; returns None so all 4 batch together!
    let mut swarm = VecDeque::from([mk_job(120), mk_job(130), mk_job(140), mk_job(150)]);
    assert!(pop_solo_fast_lane(&mut swarm, 8).is_none());

    // B=2 long swarm -> must NOT serialize; returns None so both batch together!
    let mut long_swarm = VecDeque::from([mk_job(4_000), mk_job(4_500)]);
    assert!(pop_solo_fast_lane(&mut long_swarm, 8).is_none());

    // max_batch_size == 1 -> ALWAYS pops front so B=1 keeps DFlash2 + HotLive!
    let mut s1 = VecDeque::from([mk_job(120), mk_job(130)]);
    assert_eq!(
        pop_solo_fast_lane(&mut s1, 1).map(|j| j.prompt_ids.len()),
        Some(120)
    );
}

#[test]
fn needs_logits_detects_both_sampling_and_presence_penalty() {
    let mut p = mk_job(10).params;
    assert!(!needs_logits(&p));
    p.presence_penalty = 1.5;
    assert!(needs_logits(&p));
    p.presence_penalty = 0.0;
    p.temperature = 0.7;
    assert!(needs_logits(&p));
}

#[test]
fn apply_batch_step_preserves_row_alignment_after_early_eos() -> Result<(), oxil_models::ModelError>
{
    let dir = std::env::temp_dir().join(format!("oxil-univ-batch-test-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    // Base64 tokens: 0="a", 1="b", 2="c", 3="d"
    std::fs::write(
        dir.join("tiktoken.model"),
        "YQ== 0\nYg== 1\nYw== 2\nZA== 3\n",
    )
    .ok();
    let tok = Qwen4Tokenizer::load(&dir)?;
    let _ = std::fs::remove_dir_all(&dir);

    let cfg = UniversalConfig {
        model_id: "test-univ".into(),
        family: UnivFamily::Qwen3,
        hidden_size: 16,
        intermediate_size: 32,
        vocab_size: 4,
        num_layers: 1,
        num_heads: 2,
        num_kv_heads: 1,
        head_dim: 8,
        max_position_embeddings: 1024,
        rms_norm_eps: 1e-6,
        post_norm_eps: 1e-6,
        attn_scale: 0.25,
        qk_scale_factor: 1.0,
        embed_scale: 1.0,
        output_multiplier: 1.0,
        final_logit_softcap: 0.0,
        norm_embed_weightless: false,
        layer_norms_zero_centered: false,
        final_norm_zero_centered: false,
        qk_norm_mode: 0,
        use_gelu_tanh: false,
        interleaved_rope: false,
        tie_word_embeddings: false,
        quant_bits: 4,
        quant_group_size: 64,
        bos_token_id: None,
        eos_token_ids: vec![3],
        default_temperature: 0.0,
        default_top_p: 1.0,
        default_top_k: 0,
        default_min_p: 0.0,
        layer_schedule: Vec::new(),
    };

    let (tx0, rx0) = mpsc::unbounded_channel();
    let (tx1, rx1) = mpsc::unbounded_channel();
    let (tx2, rx2) = mpsc::unbounded_channel();
    let mut j0 = mk_job(4);
    j0.event_tx = tx0;
    let mut j1 = mk_job(4);
    j1.event_tx = tx1;
    j1.params.presence_penalty = 5.0; // forces logits row lookup
    let mut j2 = mk_job(4);
    j2.event_tx = tx2;
    let mk_stream = |slot: u32, job: UnivBatchJob| {
        let mut st = UnivDecodeState::new_after_prefill(
            &cfg,
            &tok,
            &job.prompt_ids,
            0,
            false,
            0,
            SplitMix64::new(7),
            &job.params,
            1.0,
            &mut |_| {},
        );
        st.next_tok = 0;
        ActiveUnivStream {
            slot,
            job,
            state: st,
            is_parked_side: false,
        }
    };
    let mut active = vec![mk_stream(10, j0), mk_stream(20, j1), mk_stream(30, j2)];
    // Row 0 -> EOS(3), Row 1 -> logits peak on token 2 (token 0 penalized), Row 2 -> argmax 1.
    let argmax = [3u32, 0u32, 1u32];
    let logits = [
        0.0_f32, 0.0, 0.0, 10.0, // row 0 (unused by greedy)
        1.0, 0.0, 3.0, -5.0, // row 1 -> token 2 wins!
        0.0, 9.0, 0.0, 0.0, // row 2
    ];
    let mut committed = Vec::new();
    apply_batch_step_outputs(
        &mut active,
        &argmax,
        &logits,
        true,
        &cfg,
        &tok,
        1.0,
        0,
        &mut |slot, toks, _| committed.push((slot, toks.len())),
    );
    assert_eq!(committed.len(), 1);
    assert_eq!(committed[0].0, 10);
    assert_eq!(active.len(), 2);
    assert_eq!(active[0].slot, 20);
    assert_eq!(active[0].state.next_tok, 2);
    assert_eq!(active[1].slot, 30);
    assert_eq!(active[1].state.next_tok, 1);

    // Dropping stream 20's receiver cancels it on the next step while sibling stream 30 continues!
    drop(rx1);
    let argmax2 = [0u32, 2u32];
    apply_batch_step_outputs(
        &mut active,
        &argmax2,
        &[],
        false,
        &cfg,
        &tok,
        1.0,
        0,
        &mut |slot, toks, _| committed.push((slot, toks.len())),
    );
    assert_eq!(active.len(), 1);
    assert_eq!(active[0].slot, 30);
    assert_eq!(active[0].state.next_tok, 2);
    drop((rx0, rx2));
    Ok(())
}
