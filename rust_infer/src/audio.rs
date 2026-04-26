//! WAV loading + mel spectrogram + energy pipeline.
//!
//! Ports `ZEGGS/audio/spectrograms.py` with the defaults from
//! `configs/data_pipeline_conf_v1.json::audio_conf`:
//!   sr=16000, n_fft=800, hop=200, n_mels=80, fmin=20, fmax=7600,
//!   pre_emphasis=false, centered=true, real_amplitude=true,
//!   normalize_mel_bins=true (Slaney), normalize_range=true, min_amp=1e-5.
//!
//! **Not ported:** loudness normalization (`normalize_loudness=true`, pyloudnorm
//! BS.1770 integrated loudness). Callers should pre-normalize WAV loudness or
//! accept that feature scaling will differ slightly from the training set.

use anyhow::{Context, Result};
use ndarray::Array3;
use rustfft::num_complex::Complex32;
use rustfft::FftPlanner;
use std::path::Path;

pub const SR: usize = 16000;
pub const N_FFT: usize = 800;
pub const HOP: usize = 200;
pub const N_MELS: usize = 80;
pub const F_MIN: f32 = 20.0;
pub const F_MAX: f32 = 7600.0;
/// Clip floor on mel amplitudes. The config says `min_clipping=1e-5`, but
/// `spectrograms.py::get_spectrogram_min_amplitude` applies a `real_amplitude`
/// correction that divides by `n_fft` — so the effective clip is 1e-5/800 and
/// the dB dynamic range is −20·log10(1.25e-8) ≈ 158 dB (not 100). Missing this
/// correction was the original cause of the Rust runner's speech encoder
/// producing near-orthogonal output vs. Python (cos ≈ 0.3).
pub const MIN_AMP: f32 = 1e-5 / N_FFT as f32;
pub const TARGET_FPS: f32 = 60.0;

/// Load a mono WAV at 16 kHz. Bails if fs != 16000 (resampling out of scope).
pub fn load_wav(path: &Path) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path).with_context(|| format!("open wav {}", path.display()))?;
    let spec = reader.spec();
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let max = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader.samples::<i32>().map(|s| s.map(|v| v as f32 / max)).collect::<Result<_, _>>()?
        }
    };
    // Downmix multi-channel → mono.
    let mono: Vec<f32> = if spec.channels > 1 {
        let ch = spec.channels as usize;
        samples.chunks_exact(ch).map(|c| c.iter().sum::<f32>() / ch as f32).collect()
    } else {
        samples
    };
    // Resample to 16 kHz if needed. For integer-ratio decimation we use a boxcar
    // average (crude anti-alias), for other ratios fall back to linear interp.
    let sr_in = spec.sample_rate as usize;
    if sr_in == SR { return Ok(mono); }
    if sr_in > SR && sr_in % SR == 0 {
        let k = sr_in / SR;
        let mut out = Vec::with_capacity(mono.len() / k);
        for chunk in mono.chunks_exact(k) {
            out.push(chunk.iter().sum::<f32>() / k as f32);
        }
        return Ok(out);
    }
    // Fallback: linear resample.
    let ratio = SR as f32 / sr_in as f32;
    let n_out = ((mono.len() as f32) * ratio) as usize;
    let mut out = Vec::with_capacity(n_out);
    for i in 0..n_out {
        let x = i as f32 / ratio;
        let lo = x.floor() as usize;
        let hi = (lo + 1).min(mono.len() - 1);
        let f = x - lo as f32;
        out.push(mono[lo] * (1.0 - f) + mono[hi] * f);
    }
    Ok(out)
}

fn hann(n: usize) -> Vec<f32> {
    // scipy.signal.hann defaults to *symmetric* windowing.
    (0..n).map(|i| 0.5 - 0.5*(2.0*std::f32::consts::PI*(i as f32)/((n-1) as f32)).cos()).collect()
}

fn hz_to_mel(f: f32) -> f32 {
    let f_sp = 200.0/3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let log_step = (6.4_f32).ln() / 27.0;
    if f >= min_log_hz { min_log_mel + (f / min_log_hz).ln() / log_step }
    else { f / f_sp }
}

fn mel_to_hz(m: f32) -> f32 {
    let f_sp = 200.0/3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let log_step = (6.4_f32).ln() / 27.0;
    if m >= min_log_mel { min_log_hz * ((m - min_log_mel) * log_step).exp() }
    else { f_sp * m }
}

/// Slaney-style mel filterbank. Returns (n_mels, n_fft/2 + 1).
fn mel_filterbank() -> Vec<Vec<f32>> {
    let n_bins = N_FFT/2 + 1;
    let fft_freqs: Vec<f32> = (0..n_bins).map(|i| (SR as f32 / 2.0) * (i as f32) / ((n_bins - 1) as f32)).collect();
    let min_mel = hz_to_mel(F_MIN);
    let max_mel = hz_to_mel(F_MAX);
    let mels: Vec<f32> = (0..N_MELS+2).map(|i| min_mel + (max_mel - min_mel) * (i as f32) / ((N_MELS + 1) as f32)).collect();
    let mel_f: Vec<f32> = mels.iter().map(|&m| mel_to_hz(m)).collect();
    let fdiff: Vec<f32> = (0..mel_f.len()-1).map(|i| mel_f[i+1] - mel_f[i]).collect();
    let mut w = vec![vec![0.0_f32; n_bins]; N_MELS];
    for i in 0..N_MELS {
        for (k, &ff) in fft_freqs.iter().enumerate() {
            let lower = -(mel_f[i] - ff) / fdiff[i];
            let upper =  (mel_f[i+2] - ff) / fdiff[i+1];
            w[i][k] = lower.min(upper).max(0.0);
        }
        // Slaney normalization.
        let enorm = 2.0 / (mel_f[i+2] - mel_f[i]);
        for k in 0..n_bins { w[i][k] *= enorm; }
    }
    w
}

/// STFT magnitude spectrogram, centered reflection-padded. Returns (n_fft/2+1, T).
fn stft_mag(x: &[f32]) -> Vec<Vec<f32>> {
    let window = hann(N_FFT);
    let pad = N_FFT / 2;
    // Reflect-pad left/right to center the frame.
    let mut padded = Vec::with_capacity(x.len() + 2*pad);
    // np.pad mode='reflect' excludes the boundary sample itself.
    for i in 0..pad { padded.push(x[pad - i]); }
    padded.extend_from_slice(x);
    for i in 0..pad { padded.push(x[x.len().saturating_sub(2 + i)]); }

    let n_frames = if padded.len() % HOP == 0 {
        ((padded.len() - N_FFT) as f32 / HOP as f32).floor() as usize
    } else {
        1 + ((padded.len() - N_FFT) as f32 / HOP as f32).floor() as usize
    };

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(N_FFT);
    let mut scratch = vec![Complex32::new(0.0, 0.0); fft.get_inplace_scratch_len()];

    let nb = N_FFT / 2 + 1;
    let mut out = vec![vec![0.0_f32; n_frames]; nb];
    let mut buf = vec![Complex32::new(0.0, 0.0); N_FFT];

    for t in 0..n_frames {
        let start = t * HOP;
        for i in 0..N_FFT {
            buf[i] = Complex32::new(padded[start + i] * window[i], 0.0);
        }
        fft.process_with_scratch(&mut buf, &mut scratch);
        // |FFT|/n_fft (real_amplitude=true)
        for k in 0..nb {
            out[k][t] = buf[k].norm() / N_FFT as f32;
        }
    }
    out
}

/// Linear spectrogram → mel-scaled. Input (nb, T). Output (n_mels, T).
fn linear_to_mel(lin: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let fb = mel_filterbank();
    let t = lin[0].len();
    let mut out = vec![vec![0.0_f32; t]; N_MELS];
    for m in 0..N_MELS {
        for ti in 0..t {
            let mut s = 0.0_f32;
            for k in 0..lin.len() { s += fb[m][k] * lin[k][ti]; }
            out[m][ti] = s;
        }
    }
    out
}

/// Linear interpolation from src (len N) to M output samples at fractional src
/// indices `step * i` (i in 0..M). Clamped to [0, N-1].
fn interp_linear(src: &[f32], step: f32, m: usize) -> Vec<f32> {
    let n = src.len();
    let mut out = vec![0.0; m];
    for i in 0..m {
        let x = (i as f32) * step;
        if x <= 0.0 { out[i] = src[0]; }
        else if x >= (n-1) as f32 { out[i] = src[n-1]; }
        else {
            let lo = x.floor() as usize;
            let f = x - lo as f32;
            out[i] = src[lo] * (1.0 - f) + src[lo+1] * f;
        }
    }
    out
}

/// End-to-end: WAV samples → audio features (1, T, 81) with T = round(60 * len/sr).
pub fn audio_to_features(samples: &[f32]) -> Array3<f32> {
    let n_frames_target = (TARGET_FPS * samples.len() as f32 / SR as f32).round() as usize;

    // STFT magnitude
    let mag = stft_mag(samples);
    // Mel filterbank
    let mel = linear_to_mel(&mag);

    // Clip, amplitude_to_db, normalize range to [0,1]
    // Per generate.py: mel_spec = log(10**(db/20)) which collapses to db*ln(10)/20.
    // Transpose to (T, n_mels) while at it.
    let t = mel[0].len();
    let dr: f32 = -20.0 * MIN_AMP.log10(); // 100
    let mut log_mel: Vec<Vec<f32>> = vec![vec![0.0; N_MELS]; t]; // [time][mel]
    for ti in 0..t {
        for m in 0..N_MELS {
            let amp = mel[m][ti].abs().max(MIN_AMP);
            let db = 20.0 * amp.log10();
            let db_norm = (db + dr) / dr; // [0, 1]
            // data_pipeline.py then does: mel_spec = 10**(s/20); mel_spec = log(mel_spec)
            // == (s/20) * ln(10)
            log_mel[ti][m] = db_norm / 20.0 * std::f32::consts::LN_10;
        }
    }

    // Energy = L2 norm of exp(log_mel) along mel axis (per time).
    let energy: Vec<f32> = (0..t).map(|ti| {
        let s: f32 = (0..N_MELS).map(|m| { let e = log_mel[ti][m].exp(); e*e }).sum();
        s.sqrt()
    }).collect();

    // Interp both to 60 Hz: source index step = (sr/hop)/anim_fps
    let step = (SR as f32 / HOP as f32) / TARGET_FPS;
    let mut feats = Array3::<f32>::zeros((1, n_frames_target, N_MELS + 1));
    // Interp mel bin by bin (easier to write, same result as multi-dim interp)
    for m in 0..N_MELS {
        let src: Vec<f32> = (0..t).map(|ti| log_mel[ti][m]).collect();
        let interp = interp_linear(&src, step, n_frames_target);
        for (f, v) in interp.iter().enumerate() { feats[[0, f, m]] = *v; }
    }
    let e_interp = interp_linear(&energy, step, n_frames_target);
    for (f, v) in e_interp.iter().enumerate() { feats[[0, f, N_MELS]] = *v; }
    feats
}
