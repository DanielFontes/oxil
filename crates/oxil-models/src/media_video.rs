//! Video frame extraction (`ffmpeg`/`ffprobe`), local/base64 media loading, and temp dir RAII guard.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::ModelError;
use crate::chat_template::{ChatMessage, EncodeSegment};
use crate::media::{
    ContentPart, MediaConfig, MediaKind, ProcessedMedia, pack_frame_pairs, resize_rgb, smart_resize,
};
use crate::pretokenize::decode_base64;
use crate::qwen4::VisualGrid;
use crate::vision_config::VisionConfig;

const VISION_START: &str = "<|vision_start|>";
const VISION_END: &str = "<|vision_end|>";
const IMAGE_PAD: &str = "<|image_pad|>";
const VIDEO_PAD: &str = "<|video_pad|>";

/// Token expansion recipe for one preprocessed image or video.
#[derive(Debug, Clone)]
pub struct MediaExpansion {
    /// Image or video modality.
    pub kind: MediaKind,
    /// Post-merge visual tokens per temporal block (`h_merged * w_merged`).
    pub frame_tokens: usize,
    /// Per-block video timestamps in seconds (empty for still images).
    pub frame_timestamps: Vec<f32>,
}

pub(crate) fn append_msg_body(
    segs: &mut Vec<EncodeSegment>,
    msg: &ChatMessage,
    expansions: Option<&[MediaExpansion]>,
    exp_idx: &mut usize,
) {
    if msg.parts.is_empty() {
        if !msg.content.is_empty() {
            segs.push(EncodeSegment::data(msg.content.clone()));
        }
        return;
    }
    for part in &msg.parts {
        match part {
            ContentPart::Text(t) if !t.is_empty() => segs.push(EncodeSegment::data(t.clone())),
            ContentPart::Text(_) => {}
            ContentPart::Media(m) => {
                let exp = expansions.and_then(|list| list.get(*exp_idx));
                *exp_idx += 1;
                match (m.kind, exp) {
                    (MediaKind::Image, Some(e)) => segs.push(EncodeSegment::special(format!(
                        "{VISION_START}{}{VISION_END}",
                        IMAGE_PAD.repeat(e.frame_tokens)
                    ))),
                    (MediaKind::Video, Some(e)) => {
                        let pads = VIDEO_PAD.repeat(e.frame_tokens);
                        for &ts in &e.frame_timestamps {
                            segs.push(EncodeSegment::data(format!("<{ts:.1} seconds>")));
                            segs.push(EncodeSegment::special(format!(
                                "{VISION_START}{pads}{VISION_END}"
                            )));
                        }
                    }
                    (MediaKind::Image, None) => segs.push(EncodeSegment::special(format!(
                        "{VISION_START}{IMAGE_PAD}{VISION_END}"
                    ))),
                    (MediaKind::Video, None) => segs.push(EncodeSegment::special(format!(
                        "{VISION_START}{VIDEO_PAD}{VISION_END}"
                    ))),
                    (MediaKind::Audio, _) => {}
                }
            }
        }
    }
}

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn resolve_video_input_path(
    source: &str,
    mcfg: &MediaConfig,
    tmp: &TempDirGuard,
) -> Result<PathBuf, ModelError> {
    if let Some(p) = resolve_local_path(source) {
        if !mcfg.allow_local_paths {
            return Err(ModelError::InvalidShape(
                "local media paths are disabled on non-loopback binds; pass a base64 data URI or start oxil-server with --allow-local-media".into(),
            ));
        }
        return Ok(p);
    }
    let bytes = load_media_bytes(source, mcfg.allow_local_paths)?;
    let p = tmp.path.join("input.mp4");
    fs::write(&p, bytes).map_err(|e| ModelError::InvalidShape(format!("video write: {e}")))?;
    Ok(p)
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub(crate) fn preprocess_video(
    source: &str,
    vcfg: &VisionConfig,
    mcfg: &MediaConfig,
) -> Result<ProcessedMedia, ModelError> {
    let ffmpeg = find_tool("ffmpeg")?;
    let tmp = TempDirGuard::new("oxil-vid")?;
    let video_path = resolve_video_input_path(source, mcfg, &tmp)?;
    let duration = probe_video_duration(&video_path);
    let max_f = mcfg.video_max_frames.max(2);
    let eff_fps = match duration {
        Some(d) if d > 0.1 => ((max_f as f64) / d).clamp(0.25, mcfg.video_fps),
        _ => mcfg.video_fps,
    };
    let out_pattern = tmp.path.join("frame_%04d.png");
    let status = Command::new(&ffmpeg)
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(&video_path)
        .args([
            "-vf",
            &format!("fps={eff_fps:.4}"),
            "-frames:v",
            &max_f.to_string(),
        ])
        .arg(&out_pattern)
        .status()
        .map_err(|e| ModelError::InvalidShape(format!("failed to invoke ffmpeg: {e}")))?;
    if !status.success() {
        return Err(ModelError::InvalidShape(format!(
            "ffmpeg frame extraction exited with {status}"
        )));
    }
    let mut paths: Vec<PathBuf> = fs::read_dir(&tmp.path)
        .map_err(|e| ModelError::InvalidShape(format!("read video frames: {e}")))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("frame_"))
                && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("png"))
        })
        .collect();
    paths.sort();
    if paths.is_empty() {
        return Err(ModelError::InvalidShape(
            "ffmpeg extracted 0 video frames".into(),
        ));
    }

    let first = image::open(&paths[0])
        .map_err(|e| ModelError::InvalidShape(format!("decode video frame 0: {e}")))?
        .to_rgb8();
    let (h_bar, w_bar) = smart_resize(
        first.height() as usize,
        first.width() as usize,
        vcfg.image_factor(),
        mcfg.video_min_pixels,
        mcfg.video_max_pixels,
    )?;
    let mut frames = Vec::with_capacity(paths.len() + 1);
    frames.push(resize_rgb(&first, w_bar, h_bar)?);
    for p in &paths[1..] {
        let img = image::open(p)
            .map_err(|e| ModelError::InvalidShape(format!("decode video frame: {e}")))?
            .to_rgb8();
        frames.push(resize_rgb(&img, w_bar, h_bar)?);
    }
    let raw_count = frames.len();
    if frames.len() % vcfg.temporal_patch_size != 0
        && let Some(last) = frames.last().cloned()
    {
        frames.push(last);
    }
    let refs: Vec<&image::RgbImage> = frames.iter().collect();
    let patches_f32 = pack_frame_pairs(&refs, vcfg)?;
    let grid_t = frames.len() / vcfg.temporal_patch_size;
    let grid_h = h_bar / vcfg.patch_size;
    let grid_w = w_bar / vcfg.patch_size;
    let mut timestamps = Vec::with_capacity(grid_t);
    for t in 0..grid_t {
        let f0 = (t * 2).min(raw_count.saturating_sub(1)) as f64 / eff_fps;
        let f1 = (t * 2 + 1).min(raw_count.saturating_sub(1)) as f64 / eff_fps;
        timestamps.push(f64::midpoint(f0, f1) as f32);
    }
    Ok(ProcessedMedia {
        kind: MediaKind::Video,
        patches_f32,
        grid_thw: [grid_t, grid_h, grid_w],
        merged_frame_grid: VisualGrid {
            t: 1,
            h: grid_h / vcfg.spatial_merge_size,
            w: grid_w / vcfg.spatial_merge_size,
        },
        frame_timestamps: timestamps,
    })
}

pub(crate) fn resolve_local_path(source: &str) -> Option<PathBuf> {
    let s = source.trim();
    if let Some(rest) = s.strip_prefix("file://") {
        let p = PathBuf::from(rest);
        return p.is_file().then_some(p);
    }
    if !s.starts_with("data:")
        && !s.starts_with("http://")
        && !s.starts_with("https://")
        && s.len() < 4096
    {
        let p = Path::new(s);
        if p.is_file() {
            return Some(p.to_path_buf());
        }
    }
    None
}

pub(crate) fn looks_like_local_path(source: &str) -> bool {
    let s = source.trim();
    if s.starts_with("file://")
        || s.starts_with("~/")
        || s.starts_with("./")
        || s.starts_with("../")
    {
        return true;
    }
    if s.starts_with("data:") || s.starts_with("http://") || s.starts_with("https://") {
        return false;
    }
    if s.len() < 4096 && s.contains('/') {
        let has_non_b64 = s.bytes().any(|b| {
            !(b.is_ascii_alphanumeric()
                || matches!(b, b'+' | b'/' | b'=' | b' ' | b'\n' | b'\r' | b'\t'))
        });
        let short_abs = s.starts_with('/') && s.len() < 512 && !s.starts_with("/9j/");
        return has_non_b64 || short_abs;
    }
    false
}

pub(crate) fn load_media_bytes(
    source: &str,
    allow_local_paths: bool,
) -> Result<Vec<u8>, ModelError> {
    const MAX_LOCAL_MEDIA_BYTES: u64 = 64 * 1024 * 1024;
    let trimmed = source.trim();
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        return Err(ModelError::InvalidShape(
            "remote HTTP(S) media URLs are disabled for local security; pass a base64 data URI or local file path".into(),
        ));
    }
    if !allow_local_paths && looks_like_local_path(trimmed) {
        return Err(ModelError::InvalidShape(
            "local media paths are disabled on non-loopback binds; pass a base64 data URI or start oxil-server with --allow-local-media".into(),
        ));
    }
    if allow_local_paths && let Some(local) = resolve_local_path(trimmed) {
        use std::io::Read;
        let file = fs::File::open(&local).map_err(|e| {
            ModelError::InvalidShape(format!("failed to read media {}: {e}", local.display()))
        })?;
        if let Ok(meta) = file.metadata()
            && meta.len() > MAX_LOCAL_MEDIA_BYTES
        {
            return Err(ModelError::InvalidShape(format!(
                "media file {} exceeds 64 MiB limit",
                local.display()
            )));
        }
        let mut buf = Vec::new();
        file.take(MAX_LOCAL_MEDIA_BYTES + 1)
            .read_to_end(&mut buf)
            .map_err(|e| {
                ModelError::InvalidShape(format!("failed to read media {}: {e}", local.display()))
            })?;
        if (buf.len() as u64) > MAX_LOCAL_MEDIA_BYTES {
            return Err(ModelError::InvalidShape(format!(
                "media file {} exceeds 64 MiB limit",
                local.display()
            )));
        }
        return Ok(buf);
    }
    let payload = if let Some(rest) = trimmed.strip_prefix("data:") {
        rest.split_once(',')
            .map(|(_, data)| data)
            .ok_or_else(|| ModelError::InvalidShape("malformed data: URI".into()))?
    } else {
        trimmed
    };
    let mut clean: String = payload
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .map(char::from)
        .collect();
    while !clean.len().is_multiple_of(4) {
        clean.push('=');
    }
    decode_base64(&clean)
        .map_err(|e| ModelError::InvalidShape(format!("invalid media base64: {e}")))
}

pub(crate) fn find_tool(name: &str) -> Result<PathBuf, ModelError> {
    for dir in ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"] {
        let cand = Path::new(dir).join(name);
        if cand.is_file() {
            return Ok(cand);
        }
    }
    if let Ok(path_var) = env::var("PATH") {
        for dir in env::split_paths(&path_var) {
            let cand = dir.join(name);
            if cand.is_file() {
                return Ok(cand);
            }
        }
    }
    Err(ModelError::InvalidShape(format!(
        "`{name}` binary not found (install via `brew install ffmpeg` for video support)"
    )))
}

fn probe_video_duration(path: &Path) -> Option<f64> {
    let ffprobe = find_tool("ffprobe").ok()?;
    let out = Command::new(ffprobe)
        .args([
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
        ])
        .arg(path)
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout)
        .trim()
        .parse::<f64>()
        .ok()
}

pub(crate) struct TempDirGuard {
    pub(crate) path: PathBuf,
}

impl TempDirGuard {
    pub(crate) fn new(prefix: &str) -> Result<Self, ModelError> {
        let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = env::temp_dir().join(format!("{prefix}-{}-{id}", std::process::id()));
        fs::create_dir_all(&path)
            .map_err(|e| ModelError::InvalidShape(format!("failed to create temp dir: {e}")))?;
        Ok(Self { path })
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}
