//! Multi-domain calibration corpus runner (`--mode calibrate`) and held-out multi-token
//! Perplexity + exact FP32 full-vocab KL divergence evaluator (`--mode ppl-kl`) for Mistral 5.

use std::error::Error;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::time::Instant;

use oxil_models::Mistral5Model;
use serde::{Deserialize, Serialize};

use crate::mistral5_bench::{Mistral5BenchOpts, compute_kl_f32};

use crate::mistral5_cal_corpus::{CAL_PASSAGES, EVAL_DOMAINS};
const PPL_MAGIC: &[u8; 8] = b"M5PPL1\0\0";

#[derive(Debug, Serialize)]
struct CalibrateReport {
    model_dir: String,
    passages: usize,
    total_tokens: usize,
    elapsed_ms: f64,
    prefill_tok_s: f64,
    cal_dump_dir: Option<String>,
}

#[derive(Debug, Serialize)]
struct DomainPplSummary {
    domain: String,
    eval_tokens: usize,
    ppl: f64,
    ref_ppl: Option<f64>,
    mean_kl: Option<f64>,
    max_kl: Option<f64>,
    top1_agreement: Option<f64>,
    top5_agreement: Option<f64>,
}

#[derive(Debug, Serialize)]
struct PplKlReport {
    model_dir: String,
    kv_mode: String,
    used_metal4: bool,
    eval_tokens: usize,
    overall_ppl: f64,
    ref_overall_ppl: Option<f64>,
    ppl_delta: Option<f64>,
    ppl_ratio: Option<f64>,
    mean_kl: Option<f64>,
    median_kl: Option<f64>,
    p95_kl: Option<f64>,
    max_kl: Option<f64>,
    top1_agreement: Option<f64>,
    top5_agreement: Option<f64>,
    elapsed_ms: f64,
    domains: Vec<DomainPplSummary>,
}

#[derive(Debug, Deserialize)]
struct CustomCalPassage {
    label: String,
    text: String,
    #[serde(default)]
    tokens: Option<usize>,
}

/// Runs the diverse multi-domain calibration corpus (~4.5K tokens, or custom JSON via
/// `OXIL_M5_CAL_CORPUS_JSON`) through Mistral 5 prefill.
/// Set `OXIL_M5_CAL_DUMP_DIR`, `OXIL_M5_ACT_DUMP_DIR`, or `OXIL_M5_W2_DIAG_DIR` to collect stats.
#[allow(clippy::cast_precision_loss)]
pub fn run_mistral5_calibrate(
    model: &Mistral5Model,
    opts: &Mistral5BenchOpts,
) -> Result<(), Box<dyn Error>> {
    for var in [
        "OXIL_M5_CAL_DUMP_DIR",
        "OXIL_M5_ACT_DUMP_DIR",
        "OXIL_M5_W2_DIAG_DIR",
    ] {
        if let Ok(ref dir) = std::env::var(var)
            && !dir.is_empty()
        {
            std::fs::create_dir_all(dir)?;
        }
    }
    let cal_chunk = opts.chunk_size.clamp(16, 512);
    let t0 = Instant::now();
    let bos = model.tokenizer.bos_id().0;
    let mut total_tokens = 0usize;
    let target_per_passage = 512usize;

    let passages: Vec<(String, String, usize)> = if let Ok(ref path) =
        std::env::var("OXIL_M5_CAL_CORPUS_JSON")
        && !path.is_empty()
    {
        let raw = std::fs::read_to_string(path)?;
        let parsed: Vec<CustomCalPassage> = serde_json::from_str(&raw)?;
        parsed
            .into_iter()
            .map(|p| (p.label, p.text, p.tokens.unwrap_or(target_per_passage)))
            .collect()
    } else {
        CAL_PASSAGES
            .iter()
            .map(|&(l, t)| (l.to_owned(), t.to_owned(), target_per_passage))
            .collect()
    };

    for (idx, (label, text, target_tok)) in passages.iter().enumerate() {
        let mut ids: Vec<u32> = Vec::with_capacity(*target_tok + 64);
        ids.push(bos);
        ids.extend(
            model
                .tokenizer
                .encode_ordinary(text)
                .into_iter()
                .map(|t| t.0),
        );
        if ids.len() < *target_tok {
            let (_, next_text, _) = &passages[(idx + 1) % passages.len()];
            ids.extend(
                model
                    .tokenizer
                    .encode_ordinary("\n\n---\n\n")
                    .into_iter()
                    .map(|t| t.0),
            );
            ids.extend(
                model
                    .tokenizer
                    .encode_ordinary(next_text)
                    .into_iter()
                    .map(|t| t.0),
            );
        }
        ids.truncate(*target_tok);
        model.reset_cache()?;
        let _ = model.prefill(&ids, cal_chunk, false, false)?;
        total_tokens += ids.len();
        eprintln!(
            "[calibrate] {}/{} ({label}): {} tok (cumul={total_tokens})",
            idx + 1,
            passages.len(),
            ids.len()
        );
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let report = CalibrateReport {
        model_dir: opts.model_dir.display().to_string(),
        passages: passages.len(),
        total_tokens,
        elapsed_ms,
        prefill_tok_s: if elapsed_ms > 0.0 {
            total_tokens as f64 / (elapsed_ms / 1000.0)
        } else {
            0.0
        },
        cal_dump_dir: std::env::var("OXIL_M5_CAL_DUMP_DIR").ok(),
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn token_nll(logits: &[f32], target: u32) -> Result<f64, Box<dyn Error>> {
    if logits.is_empty() || !logits.iter().all(|v| v.is_finite()) {
        return Err("non-finite logits encountered during PPL/KL evaluation".into());
    }
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum_exp = 0.0_f64;
    for &v in logits {
        sum_exp += f64::from(v - max_v).exp();
    }
    let log_z = f64::from(max_v) + sum_exp.ln();
    let t_idx = (target as usize).min(logits.len().saturating_sub(1));
    let nll = log_z - f64::from(logits[t_idx]);
    if !nll.is_finite() {
        return Err("non-finite NLL encountered during PPL/KL evaluation".into());
    }
    Ok(nll.max(0.0))
}

fn top5_ids(logits: &[f32]) -> [usize; 5] {
    let mut best_v = [f32::NEG_INFINITY; 5];
    let mut best_i = [0usize; 5];
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v[4] {
            let mut pos = 4;
            while pos > 0 && v > best_v[pos - 1] {
                best_v[pos] = best_v[pos - 1];
                best_i[pos] = best_i[pos - 1];
                pos -= 1;
            }
            best_v[pos] = v;
            best_i[pos] = i;
        }
    }
    best_i
}

#[derive(Debug, Deserialize)]
struct CustomEvalDomain {
    domain: String,
    prefix: String,
    cont: String,
    tokens: usize,
}

type EvalDomainSeq = (String, Vec<u32>, Vec<u32>);

fn load_eval_domains(model: &Mistral5Model) -> Result<Vec<EvalDomainSeq>, Box<dyn Error>> {
    let bos = model.tokenizer.bos_id().0;
    let encode_pair = |prefix: &str, cont: &str, max_tok: usize| -> (Vec<u32>, Vec<u32>) {
        let mut pref_ids = vec![bos];
        pref_ids.extend(
            model
                .tokenizer
                .encode_ordinary(prefix)
                .into_iter()
                .map(|t| t.0),
        );
        let mut cont_ids: Vec<u32> = model
            .tokenizer
            .encode_ordinary(cont)
            .into_iter()
            .map(|t| t.0)
            .collect();
        cont_ids.truncate(max_tok);
        (pref_ids, cont_ids)
    };
    if let Ok(path) = std::env::var("OXIL_M5_PPL_JSON")
        && !path.is_empty()
    {
        let raw = std::fs::read_to_string(&path)?;
        let specs: Vec<CustomEvalDomain> = serde_json::from_str(&raw)?;
        return Ok(specs
            .into_iter()
            .map(|s| {
                let (p, c) = encode_pair(&s.prefix, &s.cont, s.tokens);
                (s.domain, p, c)
            })
            .collect());
    }
    Ok(EVAL_DOMAINS
        .iter()
        .map(|&(domain, prefix, cont)| {
            let (p, c) = encode_pair(prefix, cont, 64);
            (domain.to_owned(), p, c)
        })
        .collect())
}

/// Evaluates held-out multi-domain Perplexity (`PPL`) and exact full-vocab FP32 KL divergence.
/// Defaults to `256` tokens (`4` domains x `64`); set `OXIL_M5_PPL_JSON` for custom long corpora.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn run_mistral5_ppl_kl(
    model: &Mistral5Model,
    opts: &Mistral5BenchOpts,
) -> Result<(), Box<dyn Error>> {
    let t0 = Instant::now();
    let vocab = model.config.vocab_size;
    let tokenized_domains = load_eval_domains(model)?;
    let planned_eval_tokens: usize = tokenized_domains.iter().map(|(_, _, c)| c.len()).sum();

    let mut dump_w = match opts.dump_logits {
        Some(ref p) => {
            let mut w = BufWriter::new(File::create(p)?);
            w.write_all(PPL_MAGIC)?;
            w.write_all(&u32::try_from(planned_eval_tokens)?.to_le_bytes())?;
            w.write_all(&u32::try_from(vocab)?.to_le_bytes())?;
            Some(w)
        }
        None => None,
    };

    let mut cmp_r = match opts.compare_logits {
        Some(ref p) => {
            let mut r = BufReader::new(File::open(p)?);
            let mut magic = [0u8; 8];
            r.read_exact(&mut magic)?;
            if &magic != PPL_MAGIC {
                return Err(format!("{}: invalid M5PPL1 magic", p.display()).into());
            }
            let mut hdr = [0u8; 8];
            r.read_exact(&mut hdr)?;
            let n_ref = u32::from_le_bytes(hdr[0..4].try_into()?) as usize;
            let v_ref = u32::from_le_bytes(hdr[4..8].try_into()?) as usize;
            if v_ref != vocab {
                return Err(format!("vocab mismatch: ref={v_ref} vs model={vocab}").into());
            }
            if n_ref != planned_eval_tokens {
                return Err(format!(
                    "eval token count mismatch: ref={n_ref} vs current={planned_eval_tokens}"
                )
                .into());
            }
            Some((r, n_ref))
        }
        None => None,
    };

    let mut ref_row = vec![0.0_f32; vocab];
    let mut ref_bytes = vec![0u8; vocab * 4];
    let mut chunk_logits = vec![0.0_f32; 4 * vocab];

    let mut total_nll = 0.0_f64;
    let mut total_ref_nll = 0.0_f64;
    let mut total_eval = 0usize;
    let mut all_kls = Vec::with_capacity(planned_eval_tokens);
    let mut total_top1 = 0usize;
    let mut total_top5 = 0usize;
    let mut domain_summaries = Vec::with_capacity(tokenized_domains.len());

    for (domain, pref_ids, cont_ids) in &tokenized_domains {
        if cont_ids.len() < 4 {
            return Err(format!("eval domain {domain} too short").into());
        }

        // Prefill prefix -> logits predicting cont_ids[0].
        model.reset_cache()?;
        let (_tok0, first_logits, _) = model.prefill(pref_ids, opts.chunk_size, true, false)?;

        let mut dom_nll = 0.0_f64;
        let mut dom_ref_nll = 0.0_f64;
        let mut dom_kls = Vec::with_capacity(cont_ids.len());
        let mut dom_t1 = 0usize;
        let mut dom_t5 = 0usize;

        let mut score_pos = |target_tok: u32, logits: &[f32]| -> Result<(), Box<dyn Error>> {
            let nll = token_nll(logits, target_tok)?;
            dom_nll += nll;
            total_nll += nll;
            total_eval += 1;
            if let Some(ref mut w) = dump_w {
                w.write_all(&target_tok.to_le_bytes())?;
                for &v in logits {
                    w.write_all(&v.to_le_bytes())?;
                }
            }
            if let Some((ref mut r, _)) = cmp_r {
                let mut tb = [0u8; 4];
                r.read_exact(&mut tb)?;
                let ref_tok = u32::from_le_bytes(tb);
                if ref_tok != target_tok {
                    return Err(format!(
                        "token mismatch in {domain}: ref={ref_tok} vs cur={target_tok}"
                    )
                    .into());
                }
                r.read_exact(&mut ref_bytes)?;
                for (dst, c) in ref_row.iter_mut().zip(ref_bytes.as_chunks::<4>().0) {
                    *dst = f32::from_le_bytes(*c);
                }
                let ref_nll = token_nll(&ref_row, target_tok)?;
                dom_ref_nll += ref_nll;
                total_ref_nll += ref_nll;
                let (kl, t1) = compute_kl_f32(&ref_row, logits);
                if !kl.is_finite() {
                    return Err(format!("non-finite KL in {domain}").into());
                }
                dom_kls.push(kl);
                all_kls.push(kl);
                if t1 {
                    dom_t1 += 1;
                    total_top1 += 1;
                }
                let ref_t1 = top5_ids(&ref_row)[0];
                let cand_t5 = top5_ids(logits);
                if cand_t5.contains(&ref_t1) {
                    dom_t5 += 1;
                    total_top5 += 1;
                }
            }
            Ok(())
        };

        score_pos(cont_ids[0], &first_logits)?;

        // Teacher-force cont_ids[0 .. len-1] in T=4 chunks with copy_all_logits=true!
        let mut pos = 0usize;
        while pos + 1 < cont_ids.len() {
            let step = (cont_ids.len() - 1 - pos).min(4);
            let slice = &cont_ids[pos..pos + step];
            let out_buf = &mut chunk_logits[..step * vocab];
            model
                .engine()
                .forward(slice, false, true, false, false, out_buf)
                .map_err(|e| format!("ppl-kl forward failed: {e}"))?;
            for k in 0..step {
                let row = &out_buf[k * vocab..(k + 1) * vocab];
                score_pos(cont_ids[pos + k + 1], row)?;
            }
            pos += step;
        }

        let n = cont_ids.len() as f64;
        domain_summaries.push(DomainPplSummary {
            domain: domain.clone(),
            eval_tokens: cont_ids.len(),
            ppl: (dom_nll / n).exp(),
            ref_ppl: (!dom_kls.is_empty()).then(|| (dom_ref_nll / n).exp()),
            mean_kl: (!dom_kls.is_empty())
                .then(|| dom_kls.iter().sum::<f64>() / dom_kls.len() as f64),
            max_kl: dom_kls.iter().copied().reduce(f64::max),
            top1_agreement: (!dom_kls.is_empty()).then_some(dom_t1 as f64 / n),
            top5_agreement: (!dom_kls.is_empty()).then_some(dom_t5 as f64 / n),
        });
    }

    if let Some(mut w) = dump_w {
        w.flush()?;
    }

    let overall_ppl = (total_nll / total_eval.max(1) as f64).exp();
    let (ref_ppl, ppl_delta, ppl_ratio, mean_kl, median_kl, p95_kl, max_kl, top1, top5) =
        if all_kls.is_empty() {
            (None, None, None, None, None, None, None, None, None)
        } else {
            let rp = (total_ref_nll / total_eval as f64).exp();
            let mut sorted = all_kls.clone();
            sorted.sort_by(f64::total_cmp);
            let mean = all_kls.iter().sum::<f64>() / all_kls.len() as f64;
            let med = sorted[sorted.len() / 2];
            let p95 = sorted[(sorted.len() * 95 / 100).min(sorted.len() - 1)];
            let max = *sorted.last().unwrap_or(&0.0);
            (
                Some(rp),
                Some(overall_ppl - rp),
                Some(overall_ppl / rp),
                Some(mean),
                Some(med),
                Some(p95),
                Some(max),
                Some(total_top1 as f64 / total_eval as f64),
                Some(total_top5 as f64 / total_eval as f64),
            )
        };

    let mem = model.mem_stats()?;
    let report = PplKlReport {
        model_dir: opts.model_dir.display().to_string(),
        kv_mode: match opts.kv_mode {
            oxil_models::Mistral5KvMode::Fp8 => "fp8".to_owned(),
            oxil_models::Mistral5KvMode::Tq4 => "tq4".to_owned(),
        },
        used_metal4: mem.used_metal4,
        eval_tokens: total_eval,
        overall_ppl,
        ref_overall_ppl: ref_ppl,
        ppl_delta,
        ppl_ratio,
        mean_kl,
        median_kl,
        p95_kl,
        max_kl,
        top1_agreement: top1,
        top5_agreement: top5,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        domains: domain_summaries,
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
