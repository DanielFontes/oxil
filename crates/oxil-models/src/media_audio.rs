//! Local audio track demuxing (`ffmpeg`/`ffprobe`), local speech-to-text transcription
//! (`whisper-cli`, `mlx_whisper`, `parakeet-mlx`, `whisper`, or `OXIL_ASR_CMD`), and video
//! keyframe extraction for Vision models that accept multi-image inputs (e.g. `Mistral 5`).
//!
//! All processing runs strictly locally with BLAKE3 caching, `64 MiB` media bounds, and
//! loopback / `--allow-local-media` path enforcement inherited from [`crate::media`].

use std::collections::HashMap;
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};

use crate::ModelError;
use crate::chat_template::ChatMessage;
use crate::media::{ContentPart, MediaInput, MediaKind, media_input_key_checked};
use crate::media_video::{TempDirGuard, find_tool, load_media_bytes, resolve_local_path};

const DEFAULT_M5_VIDEO_KEYFRAMES: usize = 8;
const MAX_AUDIO_CACHE_ENTRIES: usize = 64;
const MAX_KEYFRAME_CACHE_ENTRIES: usize = 16;

/// Controls how [`enrich_media_messages`] expands `Video` and `Audio` attachments.
#[derive(Debug, Clone, Copy)]
pub struct AudioEnrichOptions {
    /// Whether local filesystem / `file://` media paths are permitted.
    pub allow_local_paths: bool,
    /// When `true`, expands `MediaKind::Video` into evenly-spaced PNG `MediaKind::Image` keyframes
    /// (enables full video+audio analysis on image-capable ViTs like `Mistral 5`).
    pub expand_video_keyframes: bool,
    /// Maximum extracted keyframes per video when `expand_video_keyframes` is `true`.
    pub max_video_keyframes: usize,
    /// Whether the active model has a vision tower (when `false`, videos degrade cleanly to
    /// metadata + audio transcript instead of failing downstream).
    pub allow_visual_media: bool,
}

impl AudioEnrichOptions {
    /// Preset for `Qwen4` (keeps native temporal `Qwen4VisionTower` video path + appends audio).
    #[must_use]
    pub const fn qwen4(allow_local_paths: bool) -> Self {
        Self {
            allow_local_paths,
            expand_video_keyframes: false,
            max_video_keyframes: DEFAULT_M5_VIDEO_KEYFRAMES,
            allow_visual_media: true,
        }
    }

    /// Preset for `Mistral 5` (expands video into Pixtral ViT keyframes + audio when vision is active).
    #[must_use]
    pub fn mistral5(allow_local_paths: bool, has_vision: bool) -> Self {
        let kf = env::var("OXIL_M5_VIDEO_FRAMES")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map_or(DEFAULT_M5_VIDEO_KEYFRAMES, |n| n.clamp(2, 24));
        Self {
            allow_local_paths,
            expand_video_keyframes: has_vision,
            max_video_keyframes: kf,
            allow_visual_media: has_vision,
        }
    }

    /// Preset for text-only engines (e.g. `Universal / Muse Glimmer` or `--vision off`).
    #[must_use]
    pub const fn text_only(allow_local_paths: bool) -> Self {
        Self {
            allow_local_paths,
            expand_video_keyframes: false,
            max_video_keyframes: 0,
            allow_visual_media: false,
        }
    }
}

/// Extracted audio stream metadata and optional local speech-to-text transcript.
#[derive(Debug, Clone, Default)]
pub struct AudioAnalysis {
    /// Whether an audio stream was detected in the container.
    pub has_audio: bool,
    /// Audio duration in seconds.
    pub duration_secs: Option<f64>,
    /// Audio codec name (e.g. `"aac"`, `"opus"`, `"pcm_s16le"`).
    pub codec: Option<String>,
    /// Number of audio channels.
    pub channels: Option<u32>,
    /// Sample rate in Hz.
    pub sample_rate: Option<u32>,
    /// Mean volume in dB from `ffmpeg volumedetect` (populated when ASR is unavailable).
    pub mean_volume_db: Option<f32>,
    /// Local verbatim speech transcript when an ASR engine is configured.
    pub transcript: Option<String>,
    /// Name of the local ASR backend that produced `transcript`.
    pub backend: Option<String>,
}

impl AudioAnalysis {
    /// Formats a compact, LLM-friendly `[Audio track ...]` text block.
    #[must_use]
    pub fn format_prompt_block(&self) -> String {
        let mut meta = Vec::new();
        if let Some(d) = self.duration_secs {
            meta.push(format!("{d:.1}s"));
        }
        if let Some(ref c) = self.codec {
            meta.push(c.clone());
        }
        if let Some(sr) = self.sample_rate {
            meta.push(format!("{sr}Hz"));
        }
        if let Some(ch) = self.channels {
            meta.push(format!("{ch}ch"));
        }
        if let Some(ref b) = self.backend {
            meta.push(format!("asr={b}"));
        } else if let Some(db) = self.mean_volume_db {
            meta.push(format!("mean {db:.1} dB"));
        }
        let header = if meta.is_empty() {
            "Audio track".to_owned()
        } else {
            format!("Audio track ({})", meta.join(", "))
        };
        if let Some(ref text) = self.transcript
            && !text.trim().is_empty()
        {
            return format!("[{header}]\n{}\n[/Audio track]", text.trim());
        }
        format!(
            "[{header}: local speech-to-text not configured. Run `oxil models pull transcribe-nano` \
             (912 MB Apache-2.0, zero Python, 0 MiB idle RAM) or set `OXIL_ASR_CMD` for verbatim transcripts.]"
        )
    }
}

type KeyframeList = Vec<(f32, String)>;
type KeyframeCache = HashMap<([u8; 32], usize), KeyframeList>;

static AUDIO_CACHE: OnceLock<Mutex<HashMap<[u8; 32], AudioAnalysis>>> = OnceLock::new();
static KEYFRAME_CACHE: OnceLock<Mutex<KeyframeCache>> = OnceLock::new();

/// Fast zero-allocation check returning `true` iff any message carries a `Video` or `Audio` part.
#[must_use]
pub fn has_audio_or_video(messages: &[ChatMessage]) -> bool {
    messages.iter().any(|m| {
        m.parts.iter().any(|p| {
            matches!(
                p,
                ContentPart::Media(mi) if matches!(mi.kind, MediaKind::Video | MediaKind::Audio)
            )
        })
    })
}

/// Expands `MediaKind::Audio` and `MediaKind::Video` parts across `messages` with local audio
/// transcription and (when enabled) video keyframe extraction.
///
/// Text-only and image-only conversations short-circuit immediately with zero syscalls.
pub fn enrich_media_messages(
    messages: Vec<ChatMessage>,
    opts: AudioEnrichOptions,
) -> Result<Vec<ChatMessage>, ModelError> {
    if !has_audio_or_video(&messages) {
        return Ok(messages);
    }
    let mut out = Vec::with_capacity(messages.len());
    for mut msg in messages {
        if !msg.parts.iter().any(|p| {
            matches!(
                p,
                ContentPart::Media(mi) if matches!(mi.kind, MediaKind::Video | MediaKind::Audio)
            )
        }) {
            out.push(msg);
            continue;
        }
        let mut new_parts = Vec::with_capacity(msg.parts.len() + 4);
        let mut has_remaining_visual = false;
        for part in std::mem::take(&mut msg.parts) {
            match part {
                ContentPart::Text(t) => new_parts.push(ContentPart::Text(t)),
                ContentPart::Media(m) if m.kind == MediaKind::Image => {
                    has_remaining_visual = true;
                    new_parts.push(ContentPart::Media(m));
                }
                ContentPart::Media(m) if m.kind == MediaKind::Audio => {
                    let analysis = analyze_audio_media(&m, opts.allow_local_paths, true)?;
                    new_parts.push(ContentPart::Text(format!(
                        "\n{}\n",
                        analysis.format_prompt_block()
                    )));
                }
                ContentPart::Media(m) => {
                    // MediaKind::Video
                    let audio = analyze_audio_media(&m, opts.allow_local_paths, false)?;
                    if opts.expand_video_keyframes {
                        let kf = extract_video_keyframes(
                            &m,
                            opts.allow_local_paths,
                            opts.max_video_keyframes.max(2),
                        )?;
                        for (ts, uri) in kf {
                            new_parts.push(ContentPart::Text(format!("<{ts:.1} seconds>")));
                            new_parts.push(ContentPart::Media(MediaInput {
                                kind: MediaKind::Image,
                                source: uri,
                            }));
                            has_remaining_visual = true;
                        }
                    } else if opts.allow_visual_media {
                        has_remaining_visual = true;
                        new_parts.push(ContentPart::Media(m));
                    } else {
                        let meta = probe_video_summary(&m, opts.allow_local_paths)?;
                        new_parts.push(ContentPart::Text(format!("\n{meta}\n")));
                    }
                    if audio.has_audio {
                        new_parts.push(ContentPart::Text(format!(
                            "\n{}\n",
                            audio.format_prompt_block()
                        )));
                    }
                }
            }
        }
        if has_remaining_visual {
            msg.parts = new_parts;
        } else {
            let mut combined = String::new();
            for p in new_parts {
                if let ContentPart::Text(t) = p {
                    combined.push_str(&t);
                }
            }
            combined.trim().clone_into(&mut msg.content);
            msg.parts.clear();
        }
        out.push(msg);
    }
    Ok(out)
}

/// Analyzes an audio file or video container's audio track (with BLAKE3 caching).
pub fn analyze_audio_media(
    input: &MediaInput,
    allow_local_paths: bool,
    require_audio: bool,
) -> Result<AudioAnalysis, ModelError> {
    let key = media_input_key_checked(input, allow_local_paths)?;
    let cache = AUDIO_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some(hit) = guard.get(&key)
    {
        return Ok(hit.clone());
    }

    let tmp = TempDirGuard::new("oxil-aud")?;
    let src_path = materialize_media_path(&input.source, allow_local_paths, &tmp, "input.bin")?;
    let probed = probe_audio_stream(&src_path);
    if !probed.has_audio {
        if require_audio {
            return Err(ModelError::InvalidShape(
                "no audio stream found in provided audio input".into(),
            ));
        }
        insert_bounded(cache, key, probed.clone(), MAX_AUDIO_CACHE_ENTRIES);
        return Ok(probed);
    }

    let mut analysis = probed;
    let wav_path = tmp.path.join("track_16k.wav");
    if let Ok(ffmpeg) = find_tool("ffmpeg") {
        let status = Command::new(&ffmpeg)
            .args(["-hide_banner", "-loglevel", "error", "-y", "-i"])
            .arg(&src_path)
            .args(["-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le"])
            .arg(&wav_path)
            .status();
        if status.is_ok_and(|s| s.success() && wav_path.is_file()) {
            if let Some((backend, text)) = run_local_asr(&wav_path, &tmp.path) {
                analysis.backend = Some(backend);
                analysis.transcript = Some(text);
            } else {
                analysis.mean_volume_db = probe_mean_volume_db(&ffmpeg, &wav_path);
            }
        }
    }

    insert_bounded(cache, key, analysis.clone(), MAX_AUDIO_CACHE_ENTRIES);
    Ok(analysis)
}

fn materialize_media_path(
    source: &str,
    allow_local_paths: bool,
    tmp: &TempDirGuard,
    default_name: &str,
) -> Result<PathBuf, ModelError> {
    if allow_local_paths && let Some(local) = resolve_local_path(source) {
        return Ok(local);
    }
    let bytes = load_media_bytes(source, allow_local_paths)?;
    let p = tmp.path.join(default_name);
    fs::write(&p, bytes).map_err(|e| ModelError::InvalidShape(format!("media write: {e}")))?;
    Ok(p)
}

fn probe_audio_stream(path: &Path) -> AudioAnalysis {
    let Ok(ffprobe) = find_tool("ffprobe") else {
        return AudioAnalysis::default();
    };
    let Ok(out) = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_name,channels,sample_rate,duration:format=duration",
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(path)
        .output()
    else {
        return AudioAnalysis::default();
    };
    if !out.status.success() {
        return AudioAnalysis::default();
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut info = AudioAnalysis::default();
    let mut format_dur: Option<f64> = None;
    for line in text.lines() {
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let v = v.trim();
        if v.is_empty() || v == "N/A" {
            continue;
        }
        match k.trim() {
            "codec_name" => {
                info.has_audio = true;
                info.codec = Some(v.to_owned());
            }
            "channels" => {
                info.has_audio = true;
                info.channels = v.parse().ok();
            }
            "sample_rate" => {
                info.has_audio = true;
                info.sample_rate = v.parse().ok();
            }
            "duration" => {
                if let Ok(d) = v.parse::<f64>()
                    && d.is_finite()
                    && d > 0.0
                {
                    if info.duration_secs.is_none() {
                        info.duration_secs = Some(d);
                    } else {
                        format_dur = Some(d);
                    }
                }
            }
            _ => {}
        }
    }
    if info.duration_secs.is_none() {
        info.duration_secs = format_dur;
    }
    info
}

fn probe_mean_volume_db(ffmpeg: &Path, wav_path: &Path) -> Option<f32> {
    let out = Command::new(ffmpeg)
        .args(["-hide_banner", "-i"])
        .arg(wav_path)
        .args(["-af", "volumedetect", "-f", "null", "-"])
        .output()
        .ok()?;
    let stderr = String::from_utf8_lossy(&out.stderr);
    for line in stderr.lines() {
        if let Some(idx) = line.find("mean_volume:") {
            let rest = line[idx + 12..].trim();
            if let Some(num) = rest.split_whitespace().next()
                && let Ok(v) = num.parse::<f32>()
            {
                return Some(v);
            }
        }
    }
    None
}

fn run_local_asr(wav_path: &Path, work_dir: &Path) -> Option<(String, String)> {
    // Priority 1: explicit user command (`OXIL_ASR_CMD`), receives WAV path via `$1` & `OXIL_WAV_PATH`.
    if let Ok(cmd) = env::var("OXIL_ASR_CMD")
        && !cmd.trim().is_empty()
        && let Ok(out) = Command::new("/bin/sh")
            .args(["-c", cmd.trim(), "oxil-asr"])
            .arg(wav_path)
            .env("OXIL_WAV_PATH", wav_path)
            .output()
        && out.status.success()
    {
        let text = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        if !text.is_empty() {
            return Some(("custom".to_owned(), text));
        }
    }

    // Priority 2: Native zero-Python Rust + Direct Metal 4 Cohere Transcribe 2.0 Nano (lazy 0 MiB idle).
    if let Some(asr_dir) = crate::cohere_asr::discover_cohere_asr_dir()
        && let Ok(text) = crate::cohere_asr::transcribe_wav_lazy(&asr_dir, wav_path, true, None)
        && !text.is_empty()
    {
        return Some(("cohere-transcribe-2-nano".to_owned(), text));
    }

    // Priority 3: `whisper-cli` / `whisper-cpp` with a local ggml model.
    if let Some(model) = find_whisper_ggml_model() {
        for bin in ["whisper-cli", "whisper-cpp"] {
            if let Ok(exe) = find_tool(bin)
                && let Ok(out) = Command::new(exe)
                    .args(["-m"])
                    .arg(&model)
                    .args(["-f"])
                    .arg(wav_path)
                    .args(["-np", "-nt"])
                    .output()
                && out.status.success()
            {
                let text = String::from_utf8_lossy(&out.stdout).trim().to_owned();
                if !text.is_empty() {
                    return Some((bin.to_owned(), text));
                }
            }
        }
    }

    // Priority 3: `mlx_whisper` / `parakeet-mlx` / `whisper` CLI writing a `.txt` transcript.
    let txt_path = work_dir.join("track_16k.txt");
    for (bin, args) in [
        ("mlx_whisper", ["--output-format", "txt", "--output-dir"]),
        ("parakeet-mlx", ["--output-format", "txt", "--output-dir"]),
        ("whisper", ["--output_format", "txt", "--output_dir"]),
    ] {
        if let Ok(exe) = find_tool(bin)
            && let Ok(status) = Command::new(exe)
                .arg(wav_path)
                .args(args)
                .arg(work_dir)
                .status()
            && status.success()
            && let Ok(raw) = fs::read_to_string(&txt_path)
        {
            let text = raw.trim().to_owned();
            if !text.is_empty() {
                return Some((bin.to_owned(), text));
            }
        }
    }

    None
}

fn find_whisper_ggml_model() -> Option<PathBuf> {
    if let Ok(explicit) = env::var("OXIL_WHISPER_MODEL") {
        let p = PathBuf::from(explicit.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let mut dirs = vec![
        PathBuf::from("/opt/homebrew/share/whisper-cpp"),
        PathBuf::from("/usr/local/share/whisper-cpp"),
    ];
    if let Ok(home) = env::var("HOME") {
        let h = PathBuf::from(home);
        dirs.insert(0, h.join(".cache/oxil/whisper"));
        dirs.insert(1, h.join(".cache/whisper"));
        dirs.insert(2, h.join(".local/share/whisper"));
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    for dir in dirs {
        let Ok(rd) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_file()
                && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("bin"))
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.to_ascii_lowercase().contains("ggml"))
            {
                candidates.push(p);
            }
        }
    }
    // Prefer larger/higher-quality ggml models when multiple are present.
    candidates.sort_by_key(|p| {
        let name = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let rank = if name.contains("large") {
            0
        } else if name.contains("medium") {
            1
        } else if name.contains("small") {
            2
        } else if name.contains("base") {
            3
        } else {
            4
        };
        (rank, name)
    });
    candidates.into_iter().next()
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn extract_video_keyframes(
    input: &MediaInput,
    allow_local_paths: bool,
    max_frames: usize,
) -> Result<KeyframeList, ModelError> {
    let key = (
        media_input_key_checked(input, allow_local_paths)?,
        max_frames,
    );
    let cache = KEYFRAME_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some(hit) = guard.get(&key)
    {
        return Ok(hit.clone());
    }

    let ffmpeg = find_tool("ffmpeg")?;
    let tmp = TempDirGuard::new("oxil-kf")?;
    let video_path = materialize_media_path(&input.source, allow_local_paths, &tmp, "input.mp4")?;
    let (duration, _) = probe_video_meta(&video_path);
    let eff_fps = match duration {
        Some(d) if d > 0.1 => ((max_frames as f64) / d).clamp(0.1, 2.0),
        _ => 1.0,
    };
    let out_pattern = tmp.path.join("kf_%04d.png");
    let vf = format!("fps={eff_fps:.4},scale='min(768,iw)':-2");
    let status = Command::new(&ffmpeg)
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(&video_path)
        .args(["-vf", &vf, "-frames:v", &max_frames.to_string()])
        .arg(&out_pattern)
        .status()
        .map_err(|e| ModelError::InvalidShape(format!("failed to invoke ffmpeg: {e}")))?;
    if !status.success() {
        return Err(ModelError::InvalidShape(format!(
            "ffmpeg keyframe extraction exited with {status}"
        )));
    }
    let mut paths: Vec<PathBuf> = fs::read_dir(&tmp.path)
        .map_err(|e| ModelError::InvalidShape(format!("read keyframes: {e}")))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("kf_"))
                && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("png"))
        })
        .collect();
    paths.sort();
    if paths.is_empty() {
        return Err(ModelError::InvalidShape(
            "ffmpeg extracted 0 video keyframes".into(),
        ));
    }

    let mut frames = Vec::with_capacity(paths.len());
    for (idx, p) in paths.iter().enumerate() {
        let png = fs::read(p)
            .map_err(|e| ModelError::InvalidShape(format!("read keyframe {idx}: {e}")))?;
        let uri = format!("data:image/png;base64,{}", encode_base64(&png));
        let ts = (idx as f64 / eff_fps) as f32;
        frames.push((ts, uri));
    }
    insert_bounded(cache, key, frames.clone(), MAX_KEYFRAME_CACHE_ENTRIES);
    Ok(frames)
}

fn probe_video_summary(input: &MediaInput, allow_local_paths: bool) -> Result<String, ModelError> {
    let _ = media_input_key_checked(input, allow_local_paths)?;
    let tmp = TempDirGuard::new("oxil-vmeta")?;
    let video_path = materialize_media_path(&input.source, allow_local_paths, &tmp, "input.mp4")?;
    let (dur, dims) = probe_video_meta(&video_path);
    let mut buf = String::from("[Video attachment");
    if let Some((w, h)) = dims {
        let _ = write!(buf, " {w}x{h}");
    }
    if let Some(d) = dur {
        let _ = write!(buf, ", {d:.1}s");
    }
    buf.push_str(
        ": visual frames omitted because active model is text-only; load Qwen4 or Mistral 5 with Vision ViT for visual+audio video analysis.]",
    );
    Ok(buf)
}

fn probe_video_meta(path: &Path) -> (Option<f64>, Option<(u32, u32)>) {
    let Ok(ffprobe) = find_tool("ffprobe") else {
        return (None, None);
    };
    let Ok(out) = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height:format=duration",
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(path)
        .output()
    else {
        return (None, None);
    };
    let text = String::from_utf8_lossy(&out.stdout);
    let (mut w, mut h, mut dur) = (None, None, None);
    for line in text.lines() {
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        match k.trim() {
            "width" => w = v.trim().parse().ok(),
            "height" => h = v.trim().parse().ok(),
            "duration" => dur = v.trim().parse().ok(),
            _ => {}
        }
    }
    (dur, w.zip(h))
}

fn insert_bounded<K: Eq + std::hash::Hash, V>(
    cache: &Mutex<HashMap<K, V>>,
    key: K,
    val: V,
    limit: usize,
) {
    if let Ok(mut guard) = cache.lock() {
        if guard.len() >= limit {
            guard.clear();
        }
        guard.insert(key, val);
    }
}

fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = u32::from(*chunk.get(1).unwrap_or(&0));
        let b2 = u32::from(*chunk.get(2).unwrap_or(&0));
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

#[cfg(test)]
#[path = "media_audio_tests.rs"]
mod tests;
