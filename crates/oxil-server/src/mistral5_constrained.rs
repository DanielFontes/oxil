//! Grammar-constrained single-stream execution for Mistral 5 (`response_format`,
//! `output_config.format`, and forced `tool_choice` on both `OpenAI` and Anthropic routes).

use std::sync::Arc;
use std::time::Instant;

use oxil_engine::{Mistral5ConstrainedDecoder, StructuredOutputConstraint};
use oxil_models::{
    M5PrefillReport, Mistral5DecodeStats, Mistral5SessionManager, ModelError, SplitMix64,
};

use crate::mistral5_batch::{M5BatchJob, M5StreamEvent};

/// Executes a grammar-constrained Mistral 5 request on the dedicated batch worker thread,
/// reusing `HotFork` / `M5S1` SSD prefixes and committing long slots back to `HotSessionPool`.
pub(crate) fn run_constrained_job(
    sessions: &Arc<Mistral5SessionManager>,
    job: M5BatchJob,
    constraint: &StructuredOutputConstraint,
) {
    let model = sessions.model();
    let mut decoder = match Mistral5ConstrainedDecoder::new(&model.tokenizer, constraint) {
        Ok(d) => d,
        Err(e) => {
            let _ = job
                .event_tx
                .send(M5StreamEvent::Error(ModelError::InvalidShape(
                    e.to_string(),
                )));
            return;
        }
    };
    let cancel_ref = &job.cancel;
    let tx_ref = &job.event_tx;
    let prep = match sessions.prepare_batch_slot(
        &job.prepared.prompt_ids,
        job.prepared.as_multimodal(),
        job.max_tokens,
        true,
        || cancel_ref.is_cancelled() || tx_ref.is_closed(),
    ) {
        Ok(Some(p)) => p,
        Ok(None) => {
            let _ = job.event_tx.send(M5StreamEvent::Done {
                stats: Mistral5DecodeStats {
                    prompt_tokens: job.prepared.prompt_ids.len(),
                    ..Mistral5DecodeStats::default()
                },
                prefill: M5PrefillReport {
                    prompt_tokens: job.prepared.prompt_ids.len(),
                    cancelled_in_prefill: true,
                    ..M5PrefillReport::default()
                },
            });
            return;
        }
        Err(err) => {
            let _ = job.event_tx.send(M5StreamEvent::Error(err));
            return;
        }
    };

    let eos = model.tokenizer.eos_id().0;
    let mut rng = SplitMix64::new(job.sample.seed);
    let mut stats = Mistral5DecodeStats {
        prompt_tokens: job.prepared.prompt_ids.len(),
        prefill_ms: prep.prefill.prefill_ms + prep.prefill.ssd_hydrate_ms,
        mtp_used: false,
        ..Mistral5DecodeStats::default()
    };
    let t_dec = Instant::now();
    if job.max_tokens > 0 {
        let mut cur_tok = decoder.select_next_token(
            &model.tokenizer,
            &prep.first_logits,
            job.sample,
            &mut rng,
            job.max_tokens,
        );
        stats.completion_tokens = 1;
        let mut keep_going = job.event_tx.send(M5StreamEvent::Token(cur_tok)).is_ok()
            && cur_tok != eos
            && job.max_tokens > 1
            && !job.cancel.is_cancelled();
        let mut logits_row = vec![0.0f32; model.config.vocab_size];
        let slot_id = prep.slot.slot_id();
        let eng = model.engine();
        while keep_going && stats.completion_tokens < job.max_tokens {
            if job.cancel.is_cancelled() || job.event_tx.is_closed() {
                break;
            }
            let t_st = Instant::now();
            if let Err(e) = eng
                .slot_bind(slot_id)
                .and_then(|()| eng.forward(&[cur_tok], true, false, false, false, &mut logits_row))
            {
                let _ = job
                    .event_tx
                    .send(M5StreamEvent::Error(ModelError::UnsupportedFormat(
                        e.to_string(),
                    )));
                return;
            }
            stats.verify_ms += t_st.elapsed().as_secs_f64() * 1000.0;
            stats.verify_steps += 1;
            let remaining = job.max_tokens.saturating_sub(stats.completion_tokens);
            let next_tok = decoder.select_next_token(
                &model.tokenizer,
                &logits_row,
                job.sample,
                &mut rng,
                remaining,
            );
            stats.completion_tokens += 1;
            let ok = job.event_tx.send(M5StreamEvent::Token(next_tok)).is_ok();
            keep_going = ok && next_tok != eos && !job.cancel.is_cancelled();
            cur_tok = next_tok;
        }
    }
    stats.decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let _ = job.event_tx.send(M5StreamEvent::Done {
        stats,
        prefill: prep.prefill,
    });
    sessions.commit_batch_slot(
        prep.slot,
        job.prepared.prompt_ids,
        job.prepared.media_spans,
        prep.prefill_checkpoint,
    );
}
