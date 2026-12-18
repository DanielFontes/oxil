//! End-to-end live Vision ViT verification harness (`oxil-bench mistral5 --mode vision`).
//!
//! Generates two distinct `224x224` high-contrast synthetic PNGs in a temp directory:
//! - Image A: bright red circle centered on a vivid blue background
//! - Image B: bright green square centered on a pure yellow background (same `224x224` grid!)
//!
//! Verifies on real `NemoChonk-Nano-95B-A7B-Preview`:
//! 1. Lazy ViT encodes Image A, then immediately evicts (`vision_resident == false`, `0 GiB` idle).
//! 2. Model accurately describes Image A (red circle + blue background) with MTP active.
//! 3. Turn-2 follow-up on Image A hits `M5MediaCache` (`0 ms`, `cache_hits == 1`) AND `HotLive`!
//! 4. Switching to Image B (identical `224x224` `[IMG]` token layout, different hash!) MUST NOT
//!    falsely hit `HotLive` and MUST accurately describe Image B (green square + yellow background)!

use std::error::Error;
use std::fs;
use std::sync::Arc;
use std::time::Instant;

use image::{Rgb, RgbImage};
use oxil_backend::TokenId;
use oxil_models::{
    ChatMessage, ChatRole, ContentPart, M5HotPoolConfig, M5ImageGrid, M5MultimodalPrompt,
    MediaInput, MediaKind, Mistral5Model, Mistral5SampleParams, Mistral5SessionManager,
    ReasoningEffort, encode_mistral5_chat_multimodal,
};
use serde_json::json;

use crate::mistral5_bench::Mistral5BenchOpts;

fn write_red_circle_on_blue(path: &std::path::Path) -> Result<(), Box<dyn Error>> {
    let mut img = RgbImage::from_pixel(224, 224, Rgb([20, 60, 235]));
    for y in 0..224u32 {
        for x in 0..224u32 {
            let dx = f32::from(u16::try_from(x).unwrap_or(0)) - 112.0;
            let dy = f32::from(u16::try_from(y).unwrap_or(0)) - 112.0;
            if dx * dx + dy * dy <= 64.0 * 64.0 {
                img.put_pixel(x, y, Rgb([235, 25, 25]));
            }
        }
    }
    img.save(path)?;
    Ok(())
}

fn write_green_square_on_yellow(path: &std::path::Path) -> Result<(), Box<dyn Error>> {
    let mut img = RgbImage::from_pixel(224, 224, Rgb([245, 230, 30]));
    for y in 56..168u32 {
        for x in 56..168u32 {
            img.put_pixel(x, y, Rgb([20, 195, 45]));
        }
    }
    img.save(path)?;
    Ok(())
}

/// Runs live end-to-end Vision ViT accuracy, lazy eviction, `M5MediaCache`, and anti-collision tests.
#[allow(clippy::similar_names)]
pub fn run_vision_verify(
    model: &Arc<Mistral5Model>,
    opts: &Mistral5BenchOpts,
) -> Result<(), Box<dyn Error>> {
    if !model.vision_loaded() {
        return Err(
            "checkpoint has no vision_encoder weights loaded (run --mode vision on NemoChonk-Nano-95B-A7B-Preview)"
                .into(),
        );
    }

    let tmp_dir = std::env::temp_dir().join(format!("oxil-m5-vis-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir)?;
    let img_a_path = tmp_dir.join("red_circle_blue.png");
    let img_b_path = tmp_dir.join("green_square_yellow.png");
    write_red_circle_on_blue(&img_a_path)?;
    write_green_square_on_yellow(&img_b_path)?;

    let vcfg = model
        .config
        .vision
        .as_ref()
        .ok_or("missing vision_encoder config")?;
    let resident_before = model.vision_resident();

    let sessions = Mistral5SessionManager::new(
        Arc::clone(model),
        M5HotPoolConfig {
            max_slots: 4,
            max_checkpoints: 3,
            chunk_tokens: 1024,
            ssd_cache_dir: None,
            ..M5HotPoolConfig::default()
        },
    )?;

    let greedy = Mistral5SampleParams {
        temperature: 0.0,
        ..Mistral5SampleParams::default()
    };
    let max_toks = opts.max_tokens.clamp(24, 96);

    // 1. Encode Image A (cold ViT -> auto-evict)
    let input_a = MediaInput {
        kind: MediaKind::Image,
        source: img_a_path.to_string_lossy().into_owned(),
    };
    let (enc_a, stats_a) = model.encode_images(std::slice::from_ref(&input_a), true)?;
    let resident_after_a = model.vision_resident();

    let msg_a = ChatMessage {
        role: ChatRole::User,
        content: String::new(),
        reasoning_content: None,
        tool_calls: Vec::new(),
        tool_call_id: None,
        parts: vec![
            ContentPart::Media(input_a.clone()),
            ContentPart::Text(
                "What geometric shape and colors are in this image? Reply in one short sentence."
                    .to_owned(),
            ),
        ],
    };
    let grids_a = [M5ImageGrid {
        mh: enc_a[0].mh,
        mw: enc_a[0].mw,
        media_hash: enc_a[0].media_hash,
    }];
    let (tids_a, spans_a) = encode_mistral5_chat_multimodal(
        &model.tokenizer,
        std::slice::from_ref(&msg_a),
        None,
        ReasoningEffort::Off,
        Some(vcfg),
        &grids_a,
    );
    let prompt_a: Vec<u32> = tids_a.iter().map(|t| t.0).collect();
    let mm_a = M5MultimodalPrompt {
        img_token_id: vcfg.image_token_id,
        mm_embeds_bf16: &enc_a[0].embeds_bf16,
        media_spans: &spans_a,
    };
    let t1 = Instant::now();
    let (out_a_toks, dec_a, rep_a) = sessions.generate_session_multimodal(
        &prompt_a,
        Some(mm_a),
        max_toks,
        greedy,
        |_| true,
        || false,
    )?;
    let t1_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let eos = model.tokenizer.eos_id().0;
    let out_a_tids: Vec<TokenId> = out_a_toks
        .iter()
        .copied()
        .filter(|&t| t != eos)
        .map(TokenId)
        .collect();
    let text_a = model.tokenizer.decode(&out_a_tids, false);

    // 2. Turn-2 follow-up on Image A -> MUST hit M5MediaCache (0 ms) AND HotLive!
    let (_enc_a2, stats_a2) = model.encode_images(std::slice::from_ref(&input_a), true)?;
    let msg_a_asst = ChatMessage {
        role: ChatRole::Assistant,
        content: text_a.clone(),
        reasoning_content: None,
        tool_calls: Vec::new(),
        tool_call_id: None,
        parts: Vec::new(),
    };
    let msg_a_t2 = ChatMessage::text(
        ChatRole::User,
        "State only the background color in one word.",
    );
    let (tids_a2, spans_a2) = encode_mistral5_chat_multimodal(
        &model.tokenizer,
        &[msg_a, msg_a_asst, msg_a_t2],
        None,
        ReasoningEffort::Off,
        Some(vcfg),
        &grids_a,
    );
    let prompt_a2: Vec<u32> = tids_a2.iter().map(|t| t.0).collect();
    let mm_a2 = M5MultimodalPrompt {
        img_token_id: vcfg.image_token_id,
        mm_embeds_bf16: &enc_a[0].embeds_bf16,
        media_spans: &spans_a2,
    };
    let (out_a2_toks, dec_a2, rep_a2) = sessions.generate_session_multimodal(
        &prompt_a2,
        Some(mm_a2),
        24,
        greedy,
        |_| true,
        || false,
    )?;
    let out_a2_tids: Vec<TokenId> = out_a2_toks
        .iter()
        .copied()
        .filter(|&t| t != eos)
        .map(TokenId)
        .collect();
    let text_a2 = model.tokenizer.decode(&out_a2_tids, false);

    // 3. Same-grid Image B (224x224 green square on yellow) -> MUST NOT collide with Image A!
    let input_b = MediaInput {
        kind: MediaKind::Image,
        source: img_b_path.to_string_lossy().into_owned(),
    };
    let (enc_b, stats_b) = model.encode_images(std::slice::from_ref(&input_b), true)?;
    let resident_after_b = model.vision_resident();
    let msg_b = ChatMessage {
        role: ChatRole::User,
        content: String::new(),
        reasoning_content: None,
        tool_calls: Vec::new(),
        tool_call_id: None,
        parts: vec![
            ContentPart::Media(input_b),
            ContentPart::Text(
                "What geometric shape and colors are in this image? Reply in one short sentence."
                    .to_owned(),
            ),
        ],
    };
    let grids_b = [M5ImageGrid {
        mh: enc_b[0].mh,
        mw: enc_b[0].mw,
        media_hash: enc_b[0].media_hash,
    }];
    let (tids_b, spans_b) = encode_mistral5_chat_multimodal(
        &model.tokenizer,
        &[msg_b],
        None,
        ReasoningEffort::Off,
        Some(vcfg),
        &grids_b,
    );
    let prompt_b: Vec<u32> = tids_b.iter().map(|t| t.0).collect();
    let mm_b = M5MultimodalPrompt {
        img_token_id: vcfg.image_token_id,
        mm_embeds_bf16: &enc_b[0].embeds_bf16,
        media_spans: &spans_b,
    };
    let (out_b_toks, dec_b, rep_b) = sessions.generate_session_multimodal(
        &prompt_b,
        Some(mm_b),
        max_toks,
        greedy,
        |_| true,
        || false,
    )?;
    let out_b_tids: Vec<TokenId> = out_b_toks
        .iter()
        .copied()
        .filter(|&t| t != eos)
        .map(TokenId)
        .collect();
    let text_b = model.tokenizer.decode(&out_b_tids, false);

    let _ = fs::remove_dir_all(&tmp_dir);

    let a_low = text_a.to_ascii_lowercase();
    let a_ok = a_low.contains("red") && a_low.contains("blue") && a_low.contains("circle");
    let a2_low = text_a2.to_ascii_lowercase();
    let a2_ok = a2_low.contains("blue");
    let b_low = text_b.to_ascii_lowercase();
    let b_ok = b_low.contains("green") && b_low.contains("yellow") && b_low.contains("square");

    let report = json!({
        "mode": "vision",
        "vision_loaded": model.vision_loaded(),
        "resident_before": resident_before,
        "resident_after_a": resident_after_a,
        "resident_after_b": resident_after_b,
        "img_a_grid": [enc_a[0].mh, enc_a[0].mw],
        "img_a_vit_ms": stats_a.encode_ms,
        "img_a_t1_wall_ms": t1_ms,
        "img_a_prefill_ms": rep_a.prefill_ms,
        "img_a_decode_tok_s": dec_a.decode_tok_s(),
        "img_a_al": dec_a.avg_accept_len(),
        "img_a_text": text_a,
        "img_a_accurate": a_ok,
        "t2_media_cache_hits": stats_a2.cache_hits,
        "t2_media_cache_ms": stats_a2.encode_ms,
        "t2_cache_mode": rep_a2.cache_mode.as_str(),
        "t2_cached_tokens": rep_a2.cached_tokens,
        "t2_prefill_ms": rep_a2.prefill_ms,
        "t2_decode_tok_s": dec_a2.decode_tok_s(),
        "t2_text": text_a2,
        "t2_accurate": a2_ok,
        "img_b_vit_ms": stats_b.encode_ms,
        "img_b_cache_mode": rep_b.cache_mode.as_str(),
        "img_b_cached_tokens": rep_b.cached_tokens,
        "img_b_decode_tok_s": dec_b.decode_tok_s(),
        "img_b_text": text_b,
        "img_b_accurate": b_ok,
        "same_grid_collision_prevented": !rep_b.hot_session_hit && rep_b.cached_tokens == 0,
        "all_passed": !resident_before && !resident_after_a && !resident_after_b
            && a_ok && a2_ok && b_ok
            && stats_a2.cache_hits == 1
            && rep_a2.hot_session_hit
            && !rep_b.hot_session_hit,
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
