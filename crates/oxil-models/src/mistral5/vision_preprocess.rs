//! Pixtral / Mistral 5 image decoding, white-background RGBA compositing,
//! `28`-pixel aligned bicubic resizing, and CLIP planar `CHW` FP32 normalization.

use std::fs;
use std::process::Command;

use image::imageops::FilterType;
use image::{DynamicImage, RgbImage, RgbaImage};

use crate::ModelError;
use crate::media_video::{TempDirGuard, find_tool, load_media_bytes};
use crate::mistral5::config::Mistral5VisionConfig;

/// Standard CLIP RGB channel means used by Mistral Pixtral / Mistral 5 `vision_encoder`.
pub const CLIP_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
/// Standard CLIP RGB channel standard deviations used by Mistral Pixtral / Mistral 5 `vision_encoder`.
pub const CLIP_STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];

/// Preprocessed planar `CHW` FP32 image ready for `Mistral5VisionMetalEngine::encode`.
#[derive(Debug, Clone)]
pub struct M5ProcessedImage {
    /// CLIP-normalized planar `[3, gh * patch_size, gw * patch_size]` FP32 pixels.
    pub img_chw_f32: Vec<f32>,
    /// Pre-merge patch grid height (`H / patch_size`, always an even multiple of `spatial_merge_size`).
    pub gh: u32,
    /// Pre-merge patch grid width (`W / patch_size`, always an even multiple of `spatial_merge_size`).
    pub gw: u32,
    /// Post-merge visual grid height (`gh / spatial_merge_size`).
    pub mh: usize,
    /// Post-merge visual grid width (`gw / spatial_merge_size`).
    pub mw: usize,
}

/// Computes `(target_h, target_w)` matching `mistral_common` Pixtral `ImageEncoder._resize_image`:
/// scales down proportionally when either side exceeds `max_image_size`, then aligns each dimension
/// to a positive multiple of `patch_size * spatial_merge_size` (`28`), capped at `max_image_size`.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub fn compute_pixtral_target_size(
    height: usize,
    width: usize,
    vcfg: &Mistral5VisionConfig,
) -> Result<(usize, usize), ModelError> {
    if height == 0 || width == 0 {
        return Err(ModelError::InvalidShape(format!(
            "invalid image dimensions {width}x{height}"
        )));
    }
    let factor = vcfg.patch_size.saturating_mul(vcfg.spatial_merge_size);
    if factor == 0 {
        return Err(ModelError::InvalidShape(
            "vision patch_size * spatial_merge_size must be > 0".into(),
        ));
    }
    let max_side = (vcfg.max_image_size / factor).max(1) * factor;
    let max_f = max_side as f64;
    let mut h_f = height as f64;
    let mut w_f = width as f64;
    if w_f > max_f || h_f > max_f {
        let ratio = (w_f / max_f).max(h_f / max_f);
        w_f = (w_f / ratio).floor().max(1.0);
        h_f = (h_f / ratio).floor().max(1.0);
    }
    let max_tokens = max_side / factor;
    let mh = ((((h_f - 1.0).max(0.0)) / (factor as f64)).floor() as usize + 1).clamp(1, max_tokens);
    let mw = ((((w_f - 1.0).max(0.0)) / (factor as f64)).floor() as usize + 1).clamp(1, max_tokens);
    Ok((mh * factor, mw * factor))
}

/// Decodes and preprocesses a base64/data-URI or local image into CLIP planar `CHW` FP32.
pub fn preprocess_mistral5_image(
    source: &str,
    vcfg: &Mistral5VisionConfig,
    allow_local_paths: bool,
) -> Result<M5ProcessedImage, ModelError> {
    let bytes = load_media_bytes(source, allow_local_paths)?;
    preprocess_mistral5_image_bytes(&bytes, vcfg)
}

/// Decodes raw image bytes (`PNG`/`JPEG` native; `WebP`/`HEIC`/`GIF` via `sips`/`ffmpeg`),
/// composites RGBA over white `(255, 255, 255)`, resizes bicubically, and CLIP-normalizes to `CHW`.
pub fn preprocess_mistral5_image_bytes(
    bytes: &[u8],
    vcfg: &Mistral5VisionConfig,
) -> Result<M5ProcessedImage, ModelError> {
    let dyn_img = decode_dynamic_image(bytes)?;
    let rgb = composite_over_white(&dyn_img);
    let (target_h, target_w) =
        compute_pixtral_target_size(rgb.height() as usize, rgb.width() as usize, vcfg)?;
    let out_h = u32::try_from(target_h)
        .map_err(|_| ModelError::InvalidShape("target image height overflow".into()))?;
    let out_w = u32::try_from(target_w)
        .map_err(|_| ModelError::InvalidShape("target image width overflow".into()))?;
    let resized = if rgb.height() == out_h && rgb.width() == out_w {
        rgb
    } else {
        image::imageops::resize(&rgb, out_w, out_h, FilterType::CatmullRom)
    };
    let img_chw_f32 = rgb_to_clip_chw(&resized);
    let gh = u32::try_from(target_h / vcfg.patch_size)
        .map_err(|_| ModelError::InvalidShape("vision grid height overflow".into()))?;
    let gw = u32::try_from(target_w / vcfg.patch_size)
        .map_err(|_| ModelError::InvalidShape("vision grid width overflow".into()))?;
    let mh = (target_h / vcfg.patch_size) / vcfg.spatial_merge_size;
    let mw = (target_w / vcfg.patch_size) / vcfg.spatial_merge_size;
    Ok(M5ProcessedImage {
        img_chw_f32,
        gh,
        gw,
        mh,
        mw,
    })
}

const MAX_DECODE_PIXELS: u64 = 64_000_000;

fn check_dimensions(w: u32, h: u32) -> Result<(), ModelError> {
    let pixels = u64::from(w).saturating_mul(u64::from(h));
    if w == 0 || h == 0 || pixels > MAX_DECODE_PIXELS {
        return Err(ModelError::InvalidShape(format!(
            "image dimensions {w}x{h} exceed 64 MP safety limit"
        )));
    }
    Ok(())
}

fn decode_dynamic_image(bytes: &[u8]) -> Result<DynamicImage, ModelError> {
    if let Ok(reader) = image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format()
        && reader.format().is_some()
    {
        let (w, h) = reader.into_dimensions().map_err(|e| {
            ModelError::InvalidShape(format!("failed to inspect image header: {e}"))
        })?;
        check_dimensions(w, h)?;
        match image::ImageReader::new(std::io::Cursor::new(bytes))
            .with_guessed_format()
            .map_err(|e| ModelError::InvalidShape(format!("image header error: {e}")))?
            .decode()
        {
            Ok(img) => return Ok(img),
            Err(image::ImageError::Unsupported(_)) => {}
            Err(e) => {
                return Err(ModelError::InvalidShape(format!(
                    "corrupted image payload: {e}"
                )));
            }
        }
    }
    let tmp = TempDirGuard::new("oxil-m5-img")?;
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
        let reader = image::ImageReader::open(&dst)
            .map_err(|e| ModelError::InvalidShape(format!("converted PNG open: {e}")))?
            .with_guessed_format()
            .map_err(|e| ModelError::InvalidShape(format!("converted PNG header: {e}")))?;
        let (w, h) = reader
            .into_dimensions()
            .map_err(|e| ModelError::InvalidShape(format!("converted PNG dims: {e}")))?;
        check_dimensions(w, h)?;
        return image::open(&dst)
            .map_err(|e| ModelError::InvalidShape(format!("failed to decode converted PNG: {e}")));
    }
    Err(ModelError::InvalidShape(
        "unsupported or corrupted image bytes (PNG/JPEG native; WebP/HEIC/GIF via sips/ffmpeg)"
            .into(),
    ))
}

fn composite_over_white(img: &DynamicImage) -> RgbImage {
    if !img.color().has_alpha() {
        return img.to_rgb8();
    }
    let rgba: RgbaImage = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    let mut out = RgbImage::new(w, h);
    let src = rgba.as_raw();
    let dst = out.as_mut();
    for (i, px) in src.as_chunks::<4>().0.iter().enumerate() {
        let a = u16::from(px[3]);
        let inv = 255u16 - a;
        let base = i * 3;
        dst[base] = u8::try_from((u16::from(px[0]) * a + 255 * inv + 127) / 255).unwrap_or(255);
        dst[base + 1] = u8::try_from((u16::from(px[1]) * a + 255 * inv + 127) / 255).unwrap_or(255);
        dst[base + 2] = u8::try_from((u16::from(px[2]) * a + 255 * inv + 127) / 255).unwrap_or(255);
    }
    out
}

fn rgb_to_clip_chw(img: &RgbImage) -> Vec<f32> {
    let width = img.width() as usize;
    let height = img.height() as usize;
    let plane = height * width;
    let mut out = vec![0.0f32; 3 * plane];
    let raw = img.as_raw();
    let inv255 = 1.0f32 / 255.0f32;
    for idx in 0..plane {
        let base = idx * 3;
        let red = f32::from(raw[base]) * inv255;
        let green = f32::from(raw[base + 1]) * inv255;
        let blue = f32::from(raw[base + 2]) * inv255;
        out[idx] = (red - CLIP_MEAN[0]) / CLIP_STD[0];
        out[plane + idx] = (green - CLIP_MEAN[1]) / CLIP_STD[1];
        out[2 * plane + idx] = (blue - CLIP_MEAN[2]) / CLIP_STD[2];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_vcfg() -> Mistral5VisionConfig {
        Mistral5VisionConfig {
            image_token_id: 10,
            image_break_token_id: 12,
            image_end_token_id: 13,
            hidden_size: 2048,
            intermediate_size: 6144,
            num_hidden_layers: 30,
            num_attention_heads: 16,
            spatial_merge_size: 2,
            patch_size: 14,
            max_image_size: 1540,
            rope_theta: 10_000.0,
            norm_eps: 1e-5,
        }
    }

    #[test]
    fn pixtral_target_size_aligns_to_28_and_caps_1540() {
        let cfg = test_vcfg();
        assert_eq!(
            compute_pixtral_target_size(224, 224, &cfg).ok(),
            Some((224, 224))
        );
        assert_eq!(
            compute_pixtral_target_size(512, 512, &cfg).ok(),
            Some((532, 532))
        );
        assert_eq!(
            compute_pixtral_target_size(1080, 1920, &cfg).ok(),
            Some((868, 1540))
        );
    }

    #[test]
    fn rgba_transparent_pixel_composites_over_white_and_normalizes() {
        let mut rgba = RgbaImage::new(28, 28);
        for px in rgba.pixels_mut() {
            *px = image::Rgba([0, 0, 0, 0]);
        }
        let rgb = composite_over_white(&DynamicImage::ImageRgba8(rgba));
        assert_eq!(rgb.get_pixel(0, 0).0, [255, 255, 255]);
        let chw = rgb_to_clip_chw(&rgb);
        assert_eq!(chw.len(), 3 * 28 * 28);
        let expected_r = (1.0 - CLIP_MEAN[0]) / CLIP_STD[0];
        assert!((chw[0] - expected_r).abs() < 1e-5);
    }
}
