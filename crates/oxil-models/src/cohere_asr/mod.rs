//! Native zero-Python Rust + Direct Metal 4 runtime for `Cohere Transcribe 2.0 Nano`
//! (`CohereLabs/cohere-transcribe-2.0-nano`, 0.45B params, 912 MB BF16, Apache-2.0, 14 languages).
//!
//! Operates in **strict lazy residency** mode: weights are zero-copy mmapped for the duration of
//! a transcription call and immediately unmapped on drop (`0.0 MiB` RAM retained when idle).

pub mod mel;

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use oxil_metal::cohere_asr::{
    CohereAsrInitDesc, CohereDecLayerDesc, CohereEncLayerDesc, DirectCohereAsrEngine,
};
use serde_json::Value;

use crate::ModelError;

/// Discovers an installed `Cohere Transcribe 2.0 Nano` checkpoint directory on disk.
///
/// Checks `OXIL_ASR_MODEL`, `~/.cache/oxil/models/cohere-transcribe-2.0-nano`,
/// `~/models/CohereLabs/cohere-transcribe-2.0-nano`, `~/models/cohere-transcribe-2.0-nano`,
/// and `~/models/transcribe-nano`.
#[must_use]
pub fn discover_cohere_asr_dir() -> Option<PathBuf> {
    if let Ok(explicit) = env::var("OXIL_ASR_MODEL") {
        let p = PathBuf::from(explicit.trim());
        if is_cohere_asr_dir(&p) {
            return Some(p);
        }
    }
    let home = env::var("HOME").ok().map(PathBuf::from)?;
    let candidates = [
        home.join(".cache/oxil/models/cohere-transcribe-2.0-nano"),
        home.join("models/CohereLabs/cohere-transcribe-2.0-nano"),
        home.join("models/cohere-transcribe-2.0-nano"),
        home.join("models/transcribe-nano"),
        home.join("models/oxil-engine/cohere-transcribe-2.0-nano"),
    ];
    candidates.into_iter().find(|p| is_cohere_asr_dir(p))
}

/// Returns `true` iff `dir` is a valid `cohere_asr_v2` checkpoint (`config.json` + `model.safetensors` + `tokenizer.json`).
#[must_use]
pub fn is_cohere_asr_dir(dir: &Path) -> bool {
    let cfg_path = dir.join("config.json");
    if !cfg_path.is_file()
        || !dir.join("model.safetensors").is_file()
        || !dir.join("tokenizer.json").is_file()
    {
        return false;
    }
    let Ok(raw) = fs::read_to_string(&cfg_path) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<Value>(&raw) else {
        return false;
    };
    v.get("model_type").and_then(Value::as_str) == Some("cohere_asr_v2")
}

/// Lazily loads `Cohere Transcribe 2.0 Nano` on Direct Metal 4, transcribes a 16 kHz mono PCM WAV
/// file (auto-chunking clips > 30s), and immediately unmaps the weights (`0 MiB` RAM retained).
pub fn transcribe_wav_lazy(
    model_dir: &Path,
    wav_path: &Path,
    clean_mode: bool,
    language: Option<&str>,
) -> Result<String, ModelError> {
    let samples = mel::read_pcm16_wav_mono(wav_path)?;
    if samples.len() < mel::HOP_LENGTH * 8 {
        return Ok(String::new());
    }
    let st_path = model_dir.join("model.safetensors");
    let (desc, fb_f32, win_f32) = parse_cohere_checkpoint(model_dir, &st_path)?;
    let tok = CohereAsrTokenizer::load(&model_dir.join("tokenizer.json"))?;
    let prompt_ids = tok.build_prompt_ids(clean_mode, language);

    let mut engine = DirectCohereAsrEngine::create(&desc)
        .map_err(|e| ModelError::UnsupportedFormat(e.to_string()))?;

    let chunks = mel::split_audio_chunks_energy(&samples);
    let mut parts = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        let (mel_f32, num_frames) = mel::extract_log_mel_features(chunk, &fb_f32, &win_f32);
        if num_frames < 8 {
            continue;
        }
        let ids = engine
            .transcribe_chunk(
                &mel_f32,
                u32::try_from(num_frames).unwrap_or(u32::MAX),
                &prompt_ids,
                512,
            )
            .map_err(|e| ModelError::UnsupportedFormat(e.to_string()))?;
        let text = tok.decode(&ids);
        if !text.is_empty() {
            parts.push(text);
        }
    }
    // `engine` drops here -> `madvise(MADV_DONTNEED)` + `munmap` -> 0 MiB idle RAM.
    Ok(parts.join(" "))
}

struct SafetensorsEntry {
    abs_offset: u64,
    byte_len: usize,
}

fn read_safetensors_index(path: &Path) -> Result<HashMap<String, SafetensorsEntry>, ModelError> {
    let mut f = File::open(path)
        .map_err(|e| ModelError::InvalidShape(format!("open {}: {e}", path.display())))?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)
        .map_err(|e| ModelError::InvalidShape(format!("read header len: {e}")))?;
    let hlen = usize::try_from(u64::from_le_bytes(len_buf))
        .map_err(|_| ModelError::InvalidShape("safetensors header too large".into()))?;
    let mut hdr_bytes = vec![0u8; hlen];
    f.read_exact(&mut hdr_bytes)
        .map_err(|e| ModelError::InvalidShape(format!("read safetensors header: {e}")))?;
    let root: Value = serde_json::from_slice(&hdr_bytes)
        .map_err(|e| ModelError::InvalidShape(format!("parse safetensors header: {e}")))?;
    let data_base = 8u64 + hlen as u64;
    let obj = root
        .as_object()
        .ok_or_else(|| ModelError::InvalidShape("safetensors header is not an object".into()))?;
    let mut map = HashMap::with_capacity(obj.len());
    for (k, v) in obj {
        if k == "__metadata__" {
            continue;
        }
        let Some(offs) = v.get("data_offsets").and_then(Value::as_array) else {
            continue;
        };
        if offs.len() != 2 {
            continue;
        }
        let start = offs[0].as_u64().unwrap_or(0);
        let end = offs[1].as_u64().unwrap_or(start);
        map.insert(
            k.clone(),
            SafetensorsEntry {
                abs_offset: data_base + start,
                byte_len: usize::try_from(end.saturating_sub(start)).unwrap_or(0),
            },
        );
    }
    Ok(map)
}

fn read_bf16_tensor_f32(path: &Path, entry: &SafetensorsEntry) -> Result<Vec<f32>, ModelError> {
    let mut f = File::open(path)
        .map_err(|e| ModelError::InvalidShape(format!("open {}: {e}", path.display())))?;
    f.seek(SeekFrom::Start(entry.abs_offset))
        .map_err(|e| ModelError::InvalidShape(format!("seek tensor: {e}")))?;
    let mut raw = vec![0u8; entry.byte_len];
    f.read_exact(&mut raw)
        .map_err(|e| ModelError::InvalidShape(format!("read tensor: {e}")))?;
    let mut out = Vec::with_capacity(raw.len() / 2);
    for &[b0, b1] in raw.as_chunks::<2>().0 {
        let bits = u32::from(u16::from_le_bytes([b0, b1])) << 16;
        out.push(f32::from_bits(bits));
    }
    Ok(out)
}

#[allow(clippy::cast_possible_truncation)]
fn parse_cohere_checkpoint(
    dir: &Path,
    st_path: &Path,
) -> Result<(CohereAsrInitDesc, Vec<f32>, Vec<f32>), ModelError> {
    let cfg_raw = fs::read_to_string(dir.join("config.json"))
        .map_err(|e| ModelError::InvalidShape(format!("read config.json: {e}")))?;
    let cfg: Value = serde_json::from_str(&cfg_raw)
        .map_err(|e| ModelError::InvalidShape(format!("parse config.json: {e}")))?;
    let enc = cfg
        .get("encoder_config")
        .ok_or_else(|| ModelError::InvalidShape("missing encoder_config".into()))?;
    let dec = cfg
        .get("decoder_config")
        .ok_or_else(|| ModelError::InvalidShape("missing decoder_config".into()))?;

    let enc_layers_n = enc
        .get("num_hidden_layers")
        .and_then(Value::as_u64)
        .unwrap_or(24) as usize;
    let dec_layers_n = dec
        .get("num_hidden_layers")
        .and_then(Value::as_u64)
        .unwrap_or(4) as usize;
    let enc_dim = enc
        .get("hidden_size")
        .and_then(Value::as_u64)
        .unwrap_or(768) as u32;
    let enc_heads = enc
        .get("num_attention_heads")
        .and_then(Value::as_u64)
        .unwrap_or(8) as u32;
    let enc_head_dim = enc
        .get("head_dim")
        .and_then(Value::as_u64)
        .map_or(enc_dim / enc_heads.max(1), |v| v as u32);
    let dec_dim = dec
        .get("hidden_size")
        .and_then(Value::as_u64)
        .unwrap_or(1024) as u32;
    let dec_heads = dec
        .get("num_attention_heads")
        .and_then(Value::as_u64)
        .unwrap_or(8) as u32;
    let dec_kv_heads = dec
        .get("num_key_value_heads")
        .and_then(Value::as_u64)
        .unwrap_or(4) as u32;
    let dec_head_dim = dec
        .get("head_dim")
        .and_then(Value::as_u64)
        .map_or(dec_dim / dec_heads.max(1), |v| v as u32);

    let idx = read_safetensors_index(st_path)?;
    let req = |name: &str| -> Result<u64, ModelError> {
        idx.get(name)
            .map(|e| e.abs_offset)
            .ok_or_else(|| ModelError::InvalidShape(format!("missing tensor `{name}`")))
    };

    let fb_entry = idx
        .get("preprocessor.featurizer.fb")
        .ok_or_else(|| ModelError::InvalidShape("missing preprocessor.featurizer.fb".into()))?;
    let fb_f32 = read_bf16_tensor_f32(st_path, fb_entry)?;
    if fb_f32.len() != mel::N_MELS * mel::N_BINS {
        return Err(ModelError::InvalidShape(format!(
            "unexpected mel filterbank length {} (expected {})",
            fb_f32.len(),
            mel::N_MELS * mel::N_BINS
        )));
    }
    let win_f32 = match idx.get("preprocessor.featurizer.window") {
        Some(w) => read_bf16_tensor_f32(st_path, w)?,
        None => mel::symmetric_hann_window(),
    };

    let mut enc_layers = Vec::with_capacity(enc_layers_n);
    for i in 0..enc_layers_n {
        let p = format!("encoder.layers.{i}");
        enc_layers.push(CohereEncLayerDesc {
            norm_ff1: req(&format!("{p}.norm_feed_forward1.weight"))?,
            ff1_gate_w: req(&format!("{p}.feed_forward1.gate_proj.weight"))?,
            ff1_gate_b: req(&format!("{p}.feed_forward1.gate_proj.bias"))?,
            ff1_up_w: req(&format!("{p}.feed_forward1.up_proj.weight"))?,
            ff1_up_b: req(&format!("{p}.feed_forward1.up_proj.bias"))?,
            ff1_down_w: req(&format!("{p}.feed_forward1.down_proj.weight"))?,
            ff1_down_b: req(&format!("{p}.feed_forward1.down_proj.bias"))?,
            norm_attn: req(&format!("{p}.norm_self_att.weight"))?,
            q_w: req(&format!("{p}.self_attn.linear_q.weight"))?,
            k_w: req(&format!("{p}.self_attn.linear_k.weight"))?,
            v_w: req(&format!("{p}.self_attn.linear_v.weight"))?,
            o_w: req(&format!("{p}.self_attn.linear_out.weight"))?,
            o_b: req(&format!("{p}.self_attn.linear_out.bias"))?,
            q_norm: req(&format!("{p}.self_attn.q_norm.weight"))?,
            k_norm: req(&format!("{p}.self_attn.k_norm.weight"))?,
            norm_conv: req(&format!("{p}.norm_conv.weight"))?,
            pw1_w: req(&format!("{p}.conv.pointwise_conv1.weight"))?,
            pw1_b: req(&format!("{p}.conv.pointwise_conv1.bias"))?,
            dw_w: req(&format!("{p}.conv.depthwise_conv.weight"))?,
            dw_b: req(&format!("{p}.conv.depthwise_conv.bias"))?,
            bn_w: req(&format!("{p}.conv.batch_norm.weight"))?,
            bn_b: req(&format!("{p}.conv.batch_norm.bias"))?,
            bn_mean: req(&format!("{p}.conv.batch_norm.running_mean"))?,
            bn_var: req(&format!("{p}.conv.batch_norm.running_var"))?,
            pw2_w: req(&format!("{p}.conv.pointwise_conv2.weight"))?,
            pw2_b: req(&format!("{p}.conv.pointwise_conv2.bias"))?,
            norm_ff2: req(&format!("{p}.norm_feed_forward2.weight"))?,
            ff2_gate_w: req(&format!("{p}.feed_forward2.gate_proj.weight"))?,
            ff2_gate_b: req(&format!("{p}.feed_forward2.gate_proj.bias"))?,
            ff2_up_w: req(&format!("{p}.feed_forward2.up_proj.weight"))?,
            ff2_up_b: req(&format!("{p}.feed_forward2.up_proj.bias"))?,
            ff2_down_w: req(&format!("{p}.feed_forward2.down_proj.weight"))?,
            ff2_down_b: req(&format!("{p}.feed_forward2.down_proj.bias"))?,
        });
    }

    let mut dec_layers = Vec::with_capacity(dec_layers_n);
    for i in 0..dec_layers_n {
        let p = format!("transf_decoder._decoder.layers.{i}");
        dec_layers.push(CohereDecLayerDesc {
            self_norm: req(&format!("{p}.self_norm.weight"))?,
            self_q_w: req(&format!("{p}.self_attention.q_proj.weight"))?,
            self_k_w: req(&format!("{p}.self_attention.k_proj.weight"))?,
            self_v_w: req(&format!("{p}.self_attention.v_proj.weight"))?,
            self_o_w: req(&format!("{p}.self_attention.o_proj.weight"))?,
            self_q_norm: req(&format!("{p}.self_attention.q_norm.weight"))?,
            self_k_norm: req(&format!("{p}.self_attention.k_norm.weight"))?,
            cross_norm: req(&format!("{p}.cross_norm.weight"))?,
            cross_q_w: req(&format!("{p}.cross_attention.q_proj.weight"))?,
            cross_k_w: req(&format!("{p}.cross_attention.k_proj.weight"))?,
            cross_v_w: req(&format!("{p}.cross_attention.v_proj.weight"))?,
            cross_o_w: req(&format!("{p}.cross_attention.o_proj.weight"))?,
            cross_q_norm: req(&format!("{p}.cross_attention.q_norm.weight"))?,
            cross_k_norm: req(&format!("{p}.cross_attention.k_norm.weight"))?,
            ffn_norm: req(&format!("{p}.ffn_norm.weight"))?,
            ffn_gate_w: req(&format!("{p}.ffn.gate_proj.weight"))?,
            ffn_up_w: req(&format!("{p}.ffn.up_proj.weight"))?,
            ffn_down_w: req(&format!("{p}.ffn.down_proj.weight"))?,
        });
    }

    let init_desc = CohereAsrInitDesc {
        safetensors_path: st_path.display().to_string(),
        enc_dim,
        enc_ff: enc
            .get("intermediate_size")
            .and_then(Value::as_u64)
            .unwrap_or(2304) as u32,
        enc_heads,
        enc_head_dim,
        conv_kernel: enc
            .get("conv_kernel_size")
            .and_then(Value::as_u64)
            .unwrap_or(9) as u32,
        sub_channels: enc
            .get("subsampling_conv_channels")
            .and_then(Value::as_u64)
            .unwrap_or(256) as u32,
        num_mel_bins: enc
            .get("num_mel_bins")
            .and_then(Value::as_u64)
            .unwrap_or(128) as u32,
        dec_dim,
        dec_ff: dec
            .get("intermediate_size")
            .and_then(Value::as_u64)
            .unwrap_or(3072) as u32,
        dec_heads,
        dec_kv_heads,
        dec_head_dim,
        vocab_size: cfg
            .get("vocab_size")
            .and_then(Value::as_u64)
            .unwrap_or(16384) as u32,
        rms_eps: enc
            .get("rms_norm_eps")
            .and_then(Value::as_f64)
            .unwrap_or(2.441_406_25e-10) as f32,
        rope_theta: enc
            .pointer("/rope_parameters/rope_theta")
            .and_then(Value::as_f64)
            .unwrap_or(10_000.0) as f32,
        eos_token_id: cfg.get("eos_token_id").and_then(Value::as_u64).unwrap_or(3) as u32,
        nospeech_token_id: 1,
        conv0_w: req("encoder.pre_encode.conv.0.weight")?,
        conv0_b: req("encoder.pre_encode.conv.0.bias")?,
        conv2_w: req("encoder.pre_encode.conv.2.weight")?,
        conv2_b: req("encoder.pre_encode.conv.2.bias")?,
        conv3_w: req("encoder.pre_encode.conv.3.weight")?,
        conv3_b: req("encoder.pre_encode.conv.3.bias")?,
        conv5_w: req("encoder.pre_encode.conv.5.weight")?,
        conv5_b: req("encoder.pre_encode.conv.5.bias")?,
        conv6_w: req("encoder.pre_encode.conv.6.weight")?,
        conv6_b: req("encoder.pre_encode.conv.6.bias")?,
        sub_out_w: req("encoder.pre_encode.out.weight")?,
        sub_out_b: req("encoder.pre_encode.out.bias")?,
        enc_final_norm: req("encoder.final_norm.weight")?,
        encoder_bridge_w: req("transf_decoder._decoder.encoder_bridge.weight")?,
        dec_embed_w: req("transf_decoder._decoder.embedding.token_embedding.weight")?,
        dec_final_norm: req("transf_decoder._decoder.final_norm.weight")?,
        enc_layers,
        dec_layers,
    };

    Ok((init_desc, fb_f32, win_f32))
}

/// Minimal BPE + SentencePiece Metaspace + `<0xXX>` byte-fallback decoder for `cohere-transcribe-2.0-nano`.
pub struct CohereAsrTokenizer {
    id_to_piece: Vec<String>,
    piece_to_id: HashMap<String, u32>,
    special_ids: HashSet<u32>,
}

impl CohereAsrTokenizer {
    /// Loads `tokenizer.json` from a `cohere_asr_v2` checkpoint.
    #[allow(clippy::cast_possible_truncation)]
    pub fn load(path: &Path) -> Result<Self, ModelError> {
        let raw = fs::read_to_string(path)
            .map_err(|e| ModelError::InvalidShape(format!("read tokenizer.json: {e}")))?;
        let root: Value = serde_json::from_str(&raw)
            .map_err(|e| ModelError::InvalidShape(format!("parse tokenizer.json: {e}")))?;
        let vocab = root
            .pointer("/model/vocab")
            .and_then(Value::as_object)
            .ok_or_else(|| ModelError::InvalidShape("tokenizer.json missing model.vocab".into()))?;
        let mut max_id = 0usize;
        for v in vocab.values() {
            if let Some(id) = v.as_u64() {
                max_id = max_id.max(id as usize);
            }
        }
        let mut special_ids = HashSet::new();
        let mut piece_to_id = HashMap::with_capacity(vocab.len() + 256);
        if let Some(added) = root.get("added_tokens").and_then(Value::as_array) {
            for entry in added {
                if let (Some(id), Some(content)) = (
                    entry.get("id").and_then(Value::as_u64),
                    entry.get("content").and_then(Value::as_str),
                ) {
                    max_id = max_id.max(id as usize);
                    piece_to_id.insert(content.to_owned(), id as u32);
                    if entry
                        .get("special")
                        .and_then(Value::as_bool)
                        .unwrap_or(true)
                    {
                        special_ids.insert(id as u32);
                    }
                }
            }
        }
        let mut id_to_piece = vec![String::new(); max_id + 1];
        for (k, v) in vocab {
            if let Some(id) = v.as_u64() {
                let u = id as usize;
                if u < id_to_piece.len() {
                    id_to_piece[u].clone_from(k);
                }
                piece_to_id.entry(k.clone()).or_insert(id as u32);
            }
        }
        for (k, &id) in &piece_to_id {
            let u = id as usize;
            if u < id_to_piece.len() && id_to_piece[u].is_empty() {
                id_to_piece[u].clone_from(k);
            }
        }
        Ok(Self {
            id_to_piece,
            piece_to_id,
            special_ids,
        })
    }

    /// Builds the official `cohere-transcribe-2.0-nano` decoder prompt token sequence.
    #[must_use]
    pub fn build_prompt_ids(&self, clean_mode: bool, language: Option<&str>) -> Vec<u32> {
        let mode_tok = if clean_mode {
            "<|clean|>"
        } else {
            "<|verbatim|>"
        };
        let lang_tok = match language {
            Some(l) if !l.is_empty() && l != "auto" => format!("<|{l}|>"),
            _ => "<|unklang|>".to_owned(),
        };
        let template = [
            "▁",
            "<|startofcontext|>",
            "<|startoftranscript|>",
            "<|pnc|>",
            mode_tok,
            lang_tok.as_str(),
        ];
        template
            .iter()
            .filter_map(|&tok| self.piece_to_id.get(tok).copied())
            .collect()
    }

    /// Decodes generated token IDs into clean UTF-8 text (`▁` -> `' '`, `<0xXX>` byte fallback).
    #[must_use]
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes: Vec<u8> = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if self.special_ids.contains(&id) {
                continue;
            }
            let Some(piece) = self.id_to_piece.get(id as usize) else {
                continue;
            };
            if piece.starts_with("<|") && piece.ends_with("|>") {
                continue;
            }
            if piece.len() == 6
                && piece.starts_with("<0x")
                && piece.ends_with('>')
                && let Ok(b) = u8::from_str_radix(&piece[3..5], 16)
            {
                bytes.push(b);
                continue;
            }
            let replaced = piece.replace('▁', " ");
            bytes.extend_from_slice(replaced.as_bytes());
        }
        let s = String::from_utf8_lossy(&bytes);
        s.strip_prefix(' ').unwrap_or(&s).trim().to_owned()
    }
}
