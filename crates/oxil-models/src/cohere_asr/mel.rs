//! Pure-Rust audio feature extractor matching `CohereAsrFeatureExtractor` (`cohere_asr_v2`):
//! 16-bit PCM WAV decoding, energy-based 35s chunking, 0.97 preemphasis, 512-point centered STFT,
//! 128-bin log-mel spectrogram using the checkpoint's exact `fb`/`window` tensors, and Bessel
//! per-bin standardization.

use std::f64::consts::PI;
use std::fs;
use std::path::Path;

use crate::ModelError;

/// Target PCM sample rate in Hz (`16 kHz`).
pub const SAMPLE_RATE: usize = 16_000;
/// FFT window size in samples (`512`).
pub const N_FFT: usize = 512;
/// Hann analysis window length in samples (`400`, 25 ms).
pub const WIN_LENGTH: usize = 400;
/// STFT frame hop length in samples (`160`, 10 ms).
pub const HOP_LENGTH: usize = 160;
/// Number of non-redundant FFT frequency bins (`N_FFT / 2 + 1 = 257`).
pub const N_BINS: usize = N_FFT / 2 + 1;
/// Number of log-mel filterbank channels (`128`).
pub const N_MELS: usize = 128;
/// First-order high-pass preemphasis coefficient (`0.97`).
pub const PREEMPHASIS: f32 = 0.97;
/// Maximum audio chunk duration in seconds (`35.0 s`).
pub const MAX_CLIP_SECS: f64 = 35.0;
/// Boundary search window in seconds when splitting long clips (`5.0 s`).
pub const OVERLAP_SEARCH_SECS: f64 = 5.0;
/// Sliding RMS energy window size in samples (`1600`, 100 ms).
pub const MIN_ENERGY_WIN: usize = 1_600;
const LOG_ZERO_GUARD: f32 = 5.960_464_5e-8; // 2^-24
const NORM_EPS: f32 = 1e-5;

/// Reads a mono 16-bit PCM WAV file into `[-1.0, 1.0]` `f32` samples.
pub fn read_pcm16_wav_mono(path: &Path) -> Result<Vec<f32>, ModelError> {
    let bytes = fs::read(path).map_err(|e| {
        ModelError::InvalidShape(format!("failed to read WAV {}: {e}", path.display()))
    })?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(ModelError::InvalidShape(
            "expected RIFF/WAVE 16-bit PCM WAV file".into(),
        ));
    }
    let mut pos = 12usize;
    let mut channels = 1u16;
    let mut bits_per_sample = 16u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        let end = pos.saturating_add(size).min(bytes.len());
        if id == b"fmt " && end - pos >= 16 {
            channels = u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]);
            bits_per_sample = u16::from_le_bytes([bytes[pos + 14], bytes[pos + 15]]);
        } else if id == b"data" {
            data_slice = Some(&bytes[pos..end]);
            break;
        }
        pos = end + (size & 1);
    }

    let raw = data_slice
        .ok_or_else(|| ModelError::InvalidShape("WAV file missing `data` chunk".into()))?;
    if bits_per_sample != 16 {
        return Err(ModelError::InvalidShape(format!(
            "unsupported WAV bit depth {bits_per_sample} (expected 16-bit PCM)"
        )));
    }
    let ch = usize::from(channels.max(1));
    let frame_bytes = ch * 2;
    let n_frames = raw.len() / frame_bytes;
    let mut samples = Vec::with_capacity(n_frames);
    let inv_scale = 1.0_f32 / (32768.0_f32 * f32::from(channels.max(1)));
    for f in 0..n_frames {
        let base = f * frame_bytes;
        let mut sum = 0.0_f32;
        for c in 0..ch {
            let off = base + c * 2;
            let s = i16::from_le_bytes([raw[off], raw[off + 1]]);
            sum += f32::from(s);
        }
        samples.push(sum * inv_scale);
    }
    Ok(samples)
}

/// Splits long waveforms (> 30s) at lowest-energy quiet points inside `[chunk - 5s, chunk]`,
/// matching `CohereAsrFeatureExtractor._split_audio_chunks_energy`.
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub fn split_audio_chunks_energy(waveform: &[f32]) -> Vec<&[f32]> {
    let chunk_size = (MAX_CLIP_SECS * SAMPLE_RATE as f64).round() as usize;
    let fast_threshold =
        ((MAX_CLIP_SECS - OVERLAP_SEARCH_SECS) * SAMPLE_RATE as f64).round() as usize;
    let boundary_ctx = (OVERLAP_SEARCH_SECS * SAMPLE_RATE as f64).round() as usize;
    let total = waveform.len();
    if total == 0 {
        return Vec::new();
    }
    if total <= fast_threshold || total <= chunk_size {
        return vec![waveform];
    }
    let mut out = Vec::new();
    let mut idx = 0usize;
    while idx < total {
        if idx + chunk_size >= total {
            out.push(&waveform[idx..total]);
            break;
        }
        let search_start = (idx + chunk_size).saturating_sub(boundary_ctx).max(idx);
        let search_end = (idx + chunk_size).min(total);
        let split = if search_end <= search_start + MIN_ENERGY_WIN {
            usize::midpoint(search_start, search_end)
        } else {
            let mut best_e = f32::INFINITY;
            let mut best_i = search_start;
            let mut i = search_start;
            while i + MIN_ENERGY_WIN <= search_end {
                let win = &waveform[i..i + MIN_ENERGY_WIN];
                let e: f32 = win.iter().map(|&v| v * v).sum();
                if e < best_e {
                    best_e = e;
                    best_i = i;
                }
                i += MIN_ENERGY_WIN;
            }
            best_i
        };
        let clamped = split.clamp(idx + 1, total);
        out.push(&waveform[idx..clamped]);
        idx = clamped;
    }
    out
}

/// Computes normalized `[T_valid, 128]` log-mel spectrogram matching `CohereAsrFeatureExtractor`.
///
/// `mel_fb` is row-major `[128, 257]` (`preprocessor.featurizer.fb`) and `window` is length `400`
/// (`preprocessor.featurizer.window`, symmetric Hann).
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn extract_log_mel_features(
    samples: &[f32],
    mel_fb: &[f32],
    window: &[f32],
) -> (Vec<f32>, usize) {
    let n = samples.len();
    if n < HOP_LENGTH * 8 {
        return (Vec::new(), 0);
    }

    // 1. Preemphasis: y[0] = x[0], y[t] = x[t] - 0.97 * x[t-1]
    let mut pre = vec![0.0_f32; n];
    pre[0] = samples[0];
    for t in 1..n {
        pre[t] = samples[t] - PREEMPHASIS * samples[t - 1];
    }

    // 2. Centered STFT (`center=True`, `pad_mode="constant"` zero pad `N_FFT/2 = 256` on each side)
    // Valid frame count matches `floor_divide(audio_len + 2*(N_FFT/2) - N_FFT, hop) = n / HOP_LENGTH`.
    let t_valid = n / HOP_LENGTH;
    let pad_left = N_FFT / 2;
    let win_pad = (N_FFT - WIN_LENGTH) / 2; // 56

    let mut mel_raw = vec![0.0_f32; t_valid * N_MELS];
    let mut re = [0.0_f32; N_FFT];
    let mut im = [0.0_f32; N_FFT];
    let mut power = [0.0_f32; N_BINS];

    for frame in 0..t_valid {
        let center_start = frame * HOP_LENGTH;
        re.fill(0.0);
        im.fill(0.0);
        for k in 0..WIN_LENGTH {
            let buf_pos = center_start + win_pad + k;
            if buf_pos >= pad_left && buf_pos < pad_left + n {
                re[win_pad + k] = pre[buf_pos - pad_left] * window[k];
            }
        }
        fft_512_inplace(&mut re, &mut im);
        for b in 0..N_BINS {
            power[b] = re[b] * re[b] + im[b] * im[b];
        }
        let dst = &mut mel_raw[frame * N_MELS..(frame + 1) * N_MELS];
        for (m, dst_m) in dst.iter_mut().enumerate() {
            let fb_row = &mel_fb[m * N_BINS..(m + 1) * N_BINS];
            let mut sum = 0.0_f32;
            for b in 0..N_BINS {
                sum += fb_row[b] * power[b];
            }
            *dst_m = (sum + LOG_ZERO_GUARD).ln();
        }
    }

    // 3. Per-mel-bin normalization with Bessel denominator `(T_valid - 1)`
    if t_valid > 1 {
        let inv_t = 1.0_f32 / (t_valid as f32);
        let inv_tm1 = 1.0_f32 / ((t_valid - 1) as f32);
        for m in 0..N_MELS {
            let mut mean = 0.0_f32;
            for f in 0..t_valid {
                mean += mel_raw[f * N_MELS + m];
            }
            mean *= inv_t;
            let mut var = 0.0_f32;
            for f in 0..t_valid {
                let d = mel_raw[f * N_MELS + m] - mean;
                var += d * d;
            }
            let inv_std = 1.0_f32 / ((var * inv_tm1).sqrt() + NORM_EPS);
            for f in 0..t_valid {
                mel_raw[f * N_MELS + m] = (mel_raw[f * N_MELS + m] - mean) * inv_std;
            }
        }
    }

    (mel_raw, t_valid)
}

/// Generates a symmetric (`periodic=False`) Hann window of length `WIN_LENGTH` (400).
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn symmetric_hann_window() -> Vec<f32> {
    let denom = (WIN_LENGTH - 1) as f64;
    (0..WIN_LENGTH)
        .map(|i| (0.5 - 0.5 * (2.0 * PI * (i as f64) / denom).cos()) as f32)
        .collect()
}

/// In-place iterative Cooley-Tukey radix-2 FFT for `N = 512`.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn fft_512_inplace(re: &mut [f32; N_FFT], im: &mut [f32; N_FFT]) {
    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..N_FFT {
        let mut bit = N_FFT >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= N_FFT {
        let half = len >> 1;
        let angle = -2.0 * PI / (len as f64);
        let wlen_re = angle.cos() as f32;
        let wlen_im = angle.sin() as f32;
        let mut start = 0usize;
        while start < N_FFT {
            let mut w_re = 1.0_f32;
            let mut w_im = 0.0_f32;
            for k in 0..half {
                let u_re = re[start + k];
                let u_im = im[start + k];
                let v_re = re[start + k + half] * w_re - im[start + k + half] * w_im;
                let v_im = re[start + k + half] * w_im + im[start + k + half] * w_re;
                re[start + k] = u_re + v_re;
                im[start + k] = u_im + v_im;
                re[start + k + half] = u_re - v_re;
                im[start + k + half] = u_im - v_im;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
            }
            start += len;
        }
        len <<= 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    fn fft_512_peaks_at_exact_frequency_bin() {
        let mut re = [0.0_f32; N_FFT];
        let mut im = [0.0_f32; N_FFT];
        let bin = 17usize;
        for (n, slot) in re.iter_mut().enumerate() {
            *slot = (2.0 * PI * (bin as f64) * (n as f64) / (N_FFT as f64)).cos() as f32;
        }
        fft_512_inplace(&mut re, &mut im);
        let peak_bin = (0..N_BINS)
            .max_by(|&a, &b| {
                let pa = re[a] * re[a] + im[a] * im[a];
                let pb = re[b] * re[b] + im[b] * im[b];
                pa.total_cmp(&pb)
            })
            .unwrap_or(0);
        assert_eq!(peak_bin, bin);
    }

    #[test]
    fn energy_chunker_splits_45s_waveform_at_quiet_region() {
        let mut wave = vec![0.5_f32; 45 * SAMPLE_RATE];
        // Carve a silent pause at 32.0s..32.5s (inside [30s, 35s] search window)
        for s in &mut wave[32 * SAMPLE_RATE..32 * SAMPLE_RATE + SAMPLE_RATE / 2] {
            *s = 0.0;
        }
        let chunks = split_audio_chunks_energy(&wave);
        assert_eq!(chunks.len(), 2);
        assert!(chunks[0].len() >= 31 * SAMPLE_RATE && chunks[0].len() <= 33 * SAMPLE_RATE);
    }
}
