//! Native image (`PNG`/`JPEG` + `sips`/`ffmpeg` fallback) and `smart_resize` preprocessing for `Qwen4`.

use std::env;
use std::fs;
use std::process::Command;

use image::RgbImage;
use image::imageops::FilterType;

use crate::ModelError;
use crate::media_video::{TempDirGuard, find_tool, load_media_bytes, preprocess_video};
use crate::qwen4::VisualGrid;
use crate::vision_config::VisionConfig;

const DEFAULT_IMAGE_MIN_PIXELS: usize = 65_536;
const DEFAULT_IMAGE_MAX_PIXELS: usize = 1_048_576;
const DEFAULT_VIDEO_MIN_PIXELS: usize = 16_384;
const DEFAULT_VIDEO_MAX_PIXELS: usize = 262_144;
const DEFAULT_VIDEO_MAX_FRAMES: usize = 16;
const DEFAULT_VIDEO_FPS: f64 = 2.0;
const MAX_ASPECT_RATIO: f64 = 200.0;

/// Visual modality attached to a chat message content part.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MediaKind {
    /// Still image (`PNG`, `JPEG`, `WebP`, `GIF`, `HEIC`).
    Image,
    /// Video clip (`MP4`, `MOV`, `WebM`, `MKV` decoded via `ffmpeg`).
    Video,
    /// Audio clip (`WAV`, `MP3`, `M4A`, `FLAC`, `OGG`, `AAC` decoded via `ffmpeg` + local ASR).
    Audio,
}

/// Raw multimodal input reference parsed from `OpenAI` or Anthropic JSON requests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MediaInput {
    /// Image or video modality.
    pub kind: MediaKind,
    /// `data:<mime>;base64,...`, raw base64 payload, or local `file://`/filesystem path.
    pub source: String,
}

/// Ordered content item inside a multimodal [`crate::ChatMessage`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContentPart {
    /// Plain text fragment.
    Text(String),
    /// Image or video input fragment.
    Media(MediaInput),
}

/// Preprocessing bounds matching `Qwen4VLProcessor` (`preprocessor_config.json`).
#[derive(Debug, Clone, Copy)]
pub struct MediaConfig {
    /// Minimum pixel count (`h * w`) for still images.
    pub image_min_pixels: usize,
    /// Maximum pixel count (`h * w`) for still images.
    pub image_max_pixels: usize,
    /// Minimum pixel count (`h * w`) per video frame.
    pub video_min_pixels: usize,
    /// Maximum pixel count (`h * w`) per video frame.
    pub video_max_pixels: usize,
    /// Target video sampling rate (frames per second) before capping at `video_max_frames`.
    pub video_fps: f64,
    /// Maximum sampled frames per video (rounded to an even count for `temporal_patch_size = 2`).
    pub video_max_frames: usize,
    /// Whether local filesystem / `file://` media paths are permitted (disabled on non-loopback binds).
    pub allow_local_paths: bool,
}

impl Default for MediaConfig {
    fn default() -> Self {
        let img_max = env::var("OXIL_MAX_IMAGE_PIXELS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&v| v >= DEFAULT_IMAGE_MIN_PIXELS)
            .unwrap_or(DEFAULT_IMAGE_MAX_PIXELS);
        let vid_frames = env::var("OXIL_MAX_VIDEO_FRAMES")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&v| v >= 2)
            .unwrap_or(DEFAULT_VIDEO_MAX_FRAMES);
        Self {
            image_min_pixels: DEFAULT_IMAGE_MIN_PIXELS,
            image_max_pixels: img_max,
            video_min_pixels: DEFAULT_VIDEO_MIN_PIXELS,
            video_max_pixels: DEFAULT_VIDEO_MAX_PIXELS,
            video_fps: DEFAULT_VIDEO_FPS,
            video_max_frames: vid_frames,
            allow_local_paths: true,
        }
    }
}

/// Preprocessed visual patch tensor ready for [`crate::Qwen4VisionTower::encode_patches`].
#[derive(Debug, Clone)]
pub struct ProcessedMedia {
    /// Image or video modality.
    pub kind: MediaKind,
    /// Normalized RGB patches in `(t, bh, bw, mh, mw, t_p, ph, pw, rgb)` order.
    pub patches_f32: Vec<f32>,
    /// Pre-merge patch grid `[grid_t, grid_h, grid_w]`.
    pub grid_thw: [usize; 3],
    /// Post-merge visual grid per emitted `<|vision_start|>...<|vision_end|>` block.
    pub merged_frame_grid: VisualGrid,
    /// Midpoint timestamps in seconds for each temporal block `0..grid_t` (videos only).
    pub frame_timestamps: Vec<f32>,
}

impl ProcessedMedia {
    /// Number of merged LLM tokens per temporal block (`(grid_h / merge) * (grid_w / merge)`).
    #[must_use]
    pub const fn frame_tokens(&self) -> usize {
        self.merged_frame_grid.h * self.merged_frame_grid.w
    }

    /// Number of temporal blocks (`1` for still images, `grid_t` for videos).
    #[must_use]
    pub const fn temporal_blocks(&self) -> usize {
        self.grid_thw[0]
    }
}

/// Computes a deterministic BLAKE3 fingerprint for a [`MediaInput`] (used by `MediaCache`).
///
/// For local file paths, also mixes file byte length, modification timestamp, and Unix inode/ctime
/// so overwritten files never serve stale cached visual embeddings.
#[must_use]
pub fn media_input_key(input: &MediaInput) -> [u8; 32] {
    media_input_key_inner(input, true)
}

/// Validates local-path security policy BEFORE computing a deterministic BLAKE3 fingerprint so
/// disabled local paths can never bypass policy via cache hits or probe local file existence.
pub fn media_input_key_checked(
    input: &MediaInput,
    allow_local_paths: bool,
) -> Result<[u8; 32], ModelError> {
    let trimmed = input.source.trim();
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        return Err(ModelError::InvalidShape(
            "remote HTTP(S) media URLs are disabled for local security; pass a base64 data URI or local file path".into(),
        ));
    }
    if !allow_local_paths && crate::media_video::looks_like_local_path(trimmed) {
        return Err(ModelError::InvalidShape(
            "local media paths are disabled on non-loopback binds; pass a base64 data URI or start oxil-server with --allow-local-media".into(),
        ));
    }
    Ok(media_input_key_inner(input, allow_local_paths))
}

fn media_input_key_inner(input: &MediaInput, allow_local_paths: bool) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(match input.kind {
        MediaKind::Image => b"oxil-media-v1:image:",
        MediaKind::Video => b"oxil-media-v1:video:",
        MediaKind::Audio => b"oxil-media-v1:audio:",
    });
    hasher.update(input.source.as_bytes());
    if allow_local_paths
        && let Some(path) = crate::media_video::resolve_local_path(&input.source)
        && let Ok(meta) = fs::metadata(&path)
    {
        hasher.update(&meta.len().to_le_bytes());
        if let Ok(mtime) = meta.modified()
            && let Ok(dur) = mtime.duration_since(std::time::UNIX_EPOCH)
        {
            hasher.update(&dur.as_secs().to_le_bytes());
            hasher.update(&dur.subsec_nanos().to_le_bytes());
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            hasher.update(&meta.ino().to_le_bytes());
            hasher.update(&meta.ctime().to_le_bytes());
            hasher.update(&meta.ctime_nsec().to_le_bytes());
        }
    }
    *hasher.finalize().as_bytes()
}

/// Official `Qwen2VL` / `Qwen4VL` `smart_resize` rounding `(height, width)` to multiples of `factor`.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize), ModelError> {
    if height == 0 || width == 0 || factor == 0 {
        return Err(ModelError::InvalidShape(format!(
            "invalid image dimensions {width}x{height} (factor={factor})"
        )));
    }
    let ratio = (height.max(width) as f64) / (height.min(width) as f64);
    if ratio > MAX_ASPECT_RATIO {
        return Err(ModelError::InvalidShape(format!(
            "image aspect ratio {ratio:.1} exceeds {MAX_ASPECT_RATIO}"
        )));
    }
    let f = factor as f64;
    let mut h_bar = (((height as f64) / f).round() as usize).max(1) * factor;
    let mut w_bar = (((width as f64) / f).round() as usize).max(1) * factor;
    if h_bar * w_bar > max_pixels {
        let beta = ((height * width) as f64 / (max_pixels as f64)).sqrt();
        h_bar = (((height as f64) / beta / f).floor() as usize).max(1) * factor;
        w_bar = (((width as f64) / beta / f).floor() as usize).max(1) * factor;
    } else if h_bar * w_bar < min_pixels {
        let beta = ((min_pixels as f64) / ((height * width) as f64)).sqrt();
        h_bar = (((height as f64) * beta / f).ceil() as usize).max(1) * factor;
        w_bar = (((width as f64) * beta / f).ceil() as usize).max(1) * factor;
    }
    Ok((h_bar, w_bar))
}

/// Decodes and preprocesses a [`MediaInput`] (image or video) for `Qwen4VisionTower`.
pub fn preprocess_media(
    input: &MediaInput,
    vcfg: &VisionConfig,
    mcfg: &MediaConfig,
) -> Result<ProcessedMedia, ModelError> {
    match input.kind {
        MediaKind::Image => preprocess_image(&input.source, vcfg, mcfg),
        MediaKind::Video => preprocess_video(&input.source, vcfg, mcfg),
        MediaKind::Audio => Err(ModelError::InvalidShape(
            "audio attachments are expanded via media_audio prior to visual encoding".into(),
        )),
    }
}

fn preprocess_image(
    source: &str,
    vcfg: &VisionConfig,
    mcfg: &MediaConfig,
) -> Result<ProcessedMedia, ModelError> {
    let bytes = load_media_bytes(source, mcfg.allow_local_paths)?;
    let img = decode_rgb_image(&bytes)?;
    let (h_bar, w_bar) = smart_resize(
        img.height() as usize,
        img.width() as usize,
        vcfg.image_factor(),
        mcfg.image_min_pixels,
        mcfg.image_max_pixels,
    )?;
    let resized = resize_rgb(&img, w_bar, h_bar)?;
    let patches_f32 = pack_frame_pairs(&[&resized, &resized], vcfg)?;
    let grid_h = h_bar / vcfg.patch_size;
    let grid_w = w_bar / vcfg.patch_size;
    Ok(ProcessedMedia {
        kind: MediaKind::Image,
        patches_f32,
        grid_thw: [1, grid_h, grid_w],
        merged_frame_grid: VisualGrid {
            t: 1,
            h: grid_h / vcfg.spatial_merge_size,
            w: grid_w / vcfg.spatial_merge_size,
        },
        frame_timestamps: Vec::new(),
    })
}

fn decode_rgb_image(bytes: &[u8]) -> Result<RgbImage, ModelError> {
    if let Ok(dyn_img) = image::load_from_memory(bytes) {
        return Ok(dyn_img.to_rgb8());
    }
    let tmp = TempDirGuard::new("oxil-img")?;
    let src = tmp.path.join("in.bin");
    let dst = tmp.path.join("out.png");
    fs::write(&src, bytes).map_err(|e| ModelError::InvalidShape(format!("image write: {e}")))?;
    let converted = Command::new("/usr/bin/sips")
        .args(["-s", "format", "png"])
        .arg(&src)
        .arg("--out")
        .arg(&dst)
        .output()
        .is_ok_and(|o| o.status.success() && dst.is_file())
        || find_tool("ffmpeg").is_ok_and(|ff| {
            Command::new(ff)
                .args(["-hide_banner", "-loglevel", "error", "-y", "-i"])
                .arg(&src)
                .args(["-frames:v", "1"])
                .arg(&dst)
                .status()
                .is_ok_and(|s| s.success() && dst.is_file())
        });
    if converted {
        return image::open(&dst)
            .map(|d| d.to_rgb8())
            .map_err(|e| ModelError::InvalidShape(format!("failed to decode converted PNG: {e}")));
    }
    Err(ModelError::InvalidShape(
        "unsupported or corrupted image bytes (PNG/JPEG native; WebP/HEIC/GIF via sips/ffmpeg)"
            .into(),
    ))
}

/// Packs even-length RGB frames `[F, H, W, 3]` into `(t_blk, bh, bw, mh, mw, tp, ph, pw, c)` floats.
pub(crate) fn pack_frame_pairs(
    frames: &[&RgbImage],
    vcfg: &VisionConfig,
) -> Result<Vec<f32>, ModelError> {
    let (tp, ps, ms) = (
        vcfg.temporal_patch_size,
        vcfg.patch_size,
        vcfg.spatial_merge_size,
    );
    if frames.is_empty() || !frames.len().is_multiple_of(tp) {
        return Err(ModelError::InvalidShape(
            "frame count must be a positive multiple of temporal_patch_size".into(),
        ));
    }
    let (h, w) = (frames[0].height() as usize, frames[0].width() as usize);
    let (grid_t, grid_h, grid_w) = (frames.len() / tp, h / ps, w / ps);
    let mut out = Vec::with_capacity(grid_t * grid_h * grid_w * vcfg.patch_elements());
    for t_blk in 0..grid_t {
        for bh in 0..(grid_h / ms) {
            for bw in 0..(grid_w / ms) {
                for mh in 0..ms {
                    for mw in 0..ms {
                        let (y0, x0) = ((bh * ms + mh) * ps, (bw * ms + mw) * ps);
                        for dt in 0..tp {
                            let buf = frames[t_blk * tp + dt].as_raw();
                            for dy in 0..ps {
                                let row = (y0 + dy) * w * 3;
                                for dx in 0..ps {
                                    let idx = row + (x0 + dx) * 3;
                                    out.push(f32::from(buf[idx]) / 127.5 - 1.0);
                                    out.push(f32::from(buf[idx + 1]) / 127.5 - 1.0);
                                    out.push(f32::from(buf[idx + 2]) / 127.5 - 1.0);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

pub(crate) fn resize_rgb(img: &RgbImage, w: usize, h: usize) -> Result<RgbImage, ModelError> {
    let w_u32 = u32::try_from(w).map_err(|_| ModelError::InvalidShape("width overflow".into()))?;
    let h_u32 = u32::try_from(h).map_err(|_| ModelError::InvalidShape("height overflow".into()))?;
    if img.width() == w_u32 && img.height() == h_u32 {
        Ok(img.clone())
    } else {
        Ok(image::imageops::resize(
            img,
            w_u32,
            h_u32,
            FilterType::CatmullRom,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_resize_respects_factor_and_pixel_bounds() -> Result<(), ModelError> {
        assert_eq!(smart_resize(100, 100, 32, 65_536, 1_048_576)?, (256, 256));
        let (h, w) = smart_resize(2160, 3840, 32, 65_536, 1_048_576)?;
        assert_eq!(h % 32, 0);
        assert_eq!(w % 32, 0);
        assert!(h * w <= 1_048_576 && h * w >= 65_536);
        Ok(())
    }

    #[test]
    fn image_pack_produces_exact_grid_and_normalization() -> Result<(), ModelError> {
        let img = RgbImage::from_fn(64, 32, |x, y| {
            image::Rgb([
                if x < 32 { 255 } else { 0 },
                if y < 16 { 128 } else { 0 },
                0,
            ])
        });
        let vcfg: VisionConfig = serde_json::from_str("{}")?;
        let patches = pack_frame_pairs(&[&img, &img], &vcfg)?;
        assert_eq!(patches.len(), 8 * 1536);
        assert!((patches[0] - 1.0).abs() < 1e-5);
        assert!((patches[2] + 1.0).abs() < 1e-5);
        Ok(())
    }
}
