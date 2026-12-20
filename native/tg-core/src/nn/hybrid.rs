use crate::acoustic_split::{
    compute_single_cut_confidence, extract_candidate_peaks_from_curve, fallback_output_with_pins,
    sanitize_pinned_cuts, AcousticClass, AcousticSplitInput, AcousticSplitOutput, SplitGranularity,
};
use crate::nn::features_v2::{prescan_global_energy_profile, GlobalEnergyProfile, FEATURE_DIM_V2};
use crate::nn::tgnn::{
    MicroSegNet, MicroSegPosteriors, MANNER_BURST_ASP, MANNER_FRIC_VL, MANNER_LIQUID_GLIDE,
    MANNER_NASAL, MANNER_OBS_VD, MANNER_SIL, MANNER_STOP_CL, MANNER_VOWEL,
};
use crate::nn::tgnn_v2::{SegNetV2, SegV2Posteriors, VadNetV2, SEG_V2_ATTR_DIM};
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VadSegment {
    pub start: f64,
    pub end: f64,
}

/// Quantized 10 ms (100 Hz) neural frame posteriors for fast interactive client-side VAD postprocessing.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VadPosteriorTrack {
    pub hop_ms: u32,
    pub origin_sec: f64,
    pub num_frames: usize,
    pub p_vad: Vec<u8>,
    pub p_obstruent: Vec<u8>,
    pub p_stop_cl: Vec<u8>,
}

#[inline]
fn quantize_prob_u8(p: f32) -> u8 {
    if !p.is_finite() {
        return 0;
    }
    (p.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct VadParams {
    pub frame_ms: f64,
    pub hop_ms: f64,
    pub min_speech_ms: f64,
    pub merge_gap_ms: f64,
    pub split_gap_ms: f64,
    pub pad_ms: f64,
    pub snap_zero_crossing: bool,
}

impl Default for VadParams {
    fn default() -> Self {
        Self {
            frame_ms: 20.0,
            hop_ms: 10.0,
            min_speech_ms: 60.0,
            merge_gap_ms: 180.0,
            split_gap_ms: 250.0,
            pad_ms: 25.0,
            snap_zero_crossing: true,
        }
    }
}

fn find_zero_crossing(samples: &[f32], sample_rate: u32, t_sec: f64) -> f64 {
    if samples.len() < 2 || sample_rate == 0 {
        return t_sec;
    }
    let fs = sample_rate as f64;
    let center = (t_sec * fs).round() as isize;
    let search_rad = ((0.008 * fs).round() as isize).max(8);
    let lo = (center - search_rad).max(1) as usize;
    let hi = (center + search_rad).min((samples.len() as isize) - 1) as usize;
    let mut best_idx = center.clamp(0, (samples.len() - 1) as isize) as usize;
    let mut best_dist = usize::MAX;
    for i in lo..=hi {
        let prev = samples[i - 1];
        let cur = samples[i];
        if (prev <= 0.0 && cur >= 0.0) || (prev >= 0.0 && cur <= 0.0) {
            let d = i.abs_diff(center.max(0) as usize);
            if d < best_dist {
                best_dist = d;
                best_idx = i;
            }
        }
    }
    (best_idx as f64) / fs
}

/// Exact Rust mirror of `apps/web/src/audio/vad.ts` for apples-to-apples benchmarking.
pub fn detect_speech_segments_dsp(
    mono: &[f32],
    sample_rate: u32,
    params: &VadParams,
) -> Vec<VadSegment> {
    if mono.is_empty() || sample_rate == 0 {
        return Vec::new();
    }
    let fs = sample_rate as f64;
    let duration = (mono.len() as f64) / fs;
    let min_speech_sec = params.min_speech_ms / 1000.0;
    let split_gap_sec = params.split_gap_ms / 1000.0;
    let merge_gap_sec = (params.merge_gap_ms / 1000.0).min(split_gap_sec);
    let pad_sec = params.pad_ms / 1000.0;

    let win_len = ((params.frame_ms / 1000.0) * fs).round().max(16.0) as usize;
    let hop_len = ((params.hop_ms / 1000.0) * fs).round().max(8.0) as usize;
    if mono.len() < win_len {
        return Vec::new();
    }

    let frame_count = (mono.len() - win_len) / hop_len + 1;
    let mut log_e = vec![0.0f64; frame_count];
    let mut zcr = vec![0.0f64; frame_count];

    for f in 0..frame_count {
        let base = f * hop_len;
        let mut sum_sq = 0.0f64;
        let mut crossings = 0usize;
        let mut prev = mono[base] as f64;
        sum_sq += prev * prev;
        for i in 1..win_len {
            let cur = mono[base + i] as f64;
            sum_sq += cur * cur;
            if (prev >= 0.0 && cur < 0.0) || (prev < 0.0 && cur >= 0.0) {
                crossings += 1;
            }
            prev = cur;
        }
        log_e[f] = 10.0 * (sum_sq / (win_len as f64) + 1e-10).log10();
        zcr[f] = (crossings as f64) / ((win_len - 1) as f64);
    }

    let mut sorted_e = log_e.clone();
    sorted_e.sort_by(|a, b| a.total_cmp(b));
    let noise_floor = sorted_e[((frame_count - 1) as f64 * 0.15).floor() as usize];
    let peak_energy = sorted_e[((frame_count - 1) as f64 * 0.95).floor() as usize];
    let dyn_range = peak_energy - noise_floor;
    if dyn_range < 4.5 {
        return Vec::new();
    }

    let high_th = noise_floor + (dyn_range * 0.42).clamp(8.0, 18.0);
    let low_th = noise_floor + (dyn_range * 0.16).clamp(3.5, 9.0);

    let mut noise_zcr_sum = 0.0f64;
    let mut noise_zcr_cnt = 0usize;
    for f in 0..frame_count {
        if log_e[f] <= low_th {
            noise_zcr_sum += zcr[f];
            noise_zcr_cnt += 1;
        }
    }
    let base_zcr = if noise_zcr_cnt > 0 {
        noise_zcr_sum / (noise_zcr_cnt as f64)
    } else {
        0.08
    };
    let zcr_th = (base_zcr * 1.8 + 0.06).clamp(0.18, 0.45);
    let zcr_energy_floor = noise_floor + 2.0;

    let mut active = vec![false; frame_count];
    for f in 0..frame_count {
        if log_e[f] < high_th || active[f] {
            continue;
        }
        active[f] = true;
        let mut l = f as isize - 1;
        while l >= 0 && !active[l as usize] {
            let lu = l as usize;
            if log_e[lu] >= low_th || (log_e[lu] >= zcr_energy_floor && zcr[lu] >= zcr_th) {
                active[lu] = true;
                l -= 1;
            } else {
                break;
            }
        }
        let mut r = f + 1;
        while r < frame_count && !active[r] {
            if log_e[r] >= low_th || (log_e[r] >= zcr_energy_floor && zcr[r] >= zcr_th) {
                active[r] = true;
                r += 1;
            } else {
                break;
            }
        }
    }

    let mut raw: Vec<VadSegment> = Vec::new();
    let mut in_run = false;
    let mut run_start = 0usize;
    for f in 0..=frame_count {
        let on = f < frame_count && active[f];
        if on && !in_run {
            in_run = true;
            run_start = f;
        } else if !on && in_run {
            in_run = false;
            let start = ((run_start * hop_len) as f64) / fs;
            let end = ((((f - 1) * hop_len + win_len) as f64) / fs).min(duration);
            raw.push(VadSegment { start, end });
        }
    }

    finalize_vad_segments(mono, sample_rate, duration, raw, merge_gap_sec, min_speech_sec, pad_sec, params.snap_zero_crossing)
}

/// Extract quantized 10 ms (100 Hz) neural VAD posteriors using a provided `MicroSegNet` model.
/// Runs in 30 s chunks with 0.5 s overlap so arbitrarily long buffers stay memory-bounded.
pub fn extract_vad_posteriors_nn_with_model(
    samples: &[f32],
    sample_rate: u32,
    origin_sec: f64,
    model: &MicroSegNet,
) -> VadPosteriorTrack {
    let safe_origin = if origin_sec.is_finite() {
        origin_sec
    } else {
        0.0
    };
    if samples.is_empty() || sample_rate == 0 {
        return VadPosteriorTrack {
            hop_ms: 10,
            origin_sec: safe_origin,
            num_frames: 0,
            p_vad: Vec::new(),
            p_obstruent: Vec::new(),
            p_stop_cl: Vec::new(),
        };
    }

    let fs = sample_rate as f64;
    let duration = (samples.len() as f64) / fs;
    let total_frames = ((duration * 100.0).round() as usize).max(1);
    let mut p_vad = vec![0u8; total_frames];
    let mut p_obstruent = vec![0u8; total_frames];
    let mut p_stop_cl = vec![0u8; total_frames];

    let chunk_sec = 30.0f64;
    let overlap_sec = 0.5f64;
    let mut t_start = 0.0f64;
    while t_start < duration - 1e-6 {
        let t_end = (t_start + chunk_sec).min(duration);
        let pad_l = (t_start - overlap_sec).max(0.0);
        let pad_r = (t_end + overlap_sec).min(duration);
        let s_lo = (pad_l * fs).floor() as usize;
        let s_hi = ((pad_r * fs).ceil() as usize).min(samples.len());
        if s_hi <= s_lo {
            break;
        }
        let (_, post) = model.forward_pcm(&samples[s_lo..s_hi], sample_rate);
        let f_out_lo = (t_start * 100.0).floor() as usize;
        let f_out_hi = ((t_end * 100.0).ceil() as usize).min(total_frames);
        let offset_frames = ((t_start - pad_l) * 100.0).round() as usize;
        for f in f_out_lo..f_out_hi {
            let local_f = (f - f_out_lo + offset_frames).min(post.num_frames.saturating_sub(1));
            if local_f < post.num_frames {
                let m = &post.manner_probs[local_f * 8..(local_f + 1) * 8];
                let pv = post.vad_speech_10ms[local_f].max(1.0 - m[MANNER_SIL]);
                p_vad[f] = quantize_prob_u8(pv);
                p_obstruent[f] = quantize_prob_u8(m[MANNER_FRIC_VL] + m[MANNER_BURST_ASP]);
                p_stop_cl[f] = quantize_prob_u8(m[MANNER_STOP_CL]);
            }
        }
        t_start = t_end;
    }

    VadPosteriorTrack {
        hop_ms: 10,
        origin_sec: safe_origin,
        num_frames: total_frames,
        p_vad,
        p_obstruent,
        p_stop_cl,
    }
}

/// Extract quantized 10 ms (100 Hz) neural VAD posteriors using the active `TGrid-VAD 2.0` model
/// (falls back to built-in `TGrid-VAD 1.0` when no custom profile is active).
pub fn extract_vad_posteriors_nn(
    samples: &[f32],
    sample_rate: u32,
    origin_sec: f64,
) -> VadPosteriorTrack {
    let model = crate::nn::active_vad2_net();
    extract_vad_posteriors_v2_with_model(samples, sample_rate, origin_sec, None, model.as_ref())
}

/// Extract quantized 10 ms posteriors strictly cropped to the 10 ms global grid covering
/// `[start_sec, end_sec]`, using `padded_samples` starting at `pad_origin_sec` for acoustic context.
pub fn extract_vad_posteriors_nn_window_with_model(
    padded_samples: &[f32],
    sample_rate: u32,
    pad_origin_sec: f64,
    start_sec: f64,
    end_sec: f64,
    model: &MicroSegNet,
) -> VadPosteriorTrack {
    let s0 = if start_sec.is_finite() {
        start_sec.max(0.0)
    } else {
        0.0
    };
    let s1 = if end_sec.is_finite() {
        end_sec.max(s0)
    } else {
        s0
    };
    let f_global_lo = ((s0 * 100.0) + 1e-6).floor().max(0.0) as usize;
    let f_global_hi = ((s1 * 100.0) - 1e-6).ceil().max(0.0) as usize;
    let out_frames = f_global_hi.saturating_sub(f_global_lo);
    let aligned_origin_sec = (f_global_lo as f64) * 0.010;

    if out_frames == 0 || padded_samples.is_empty() || sample_rate == 0 {
        return VadPosteriorTrack {
            hop_ms: 10,
            origin_sec: aligned_origin_sec,
            num_frames: 0,
            p_vad: Vec::new(),
            p_obstruent: Vec::new(),
            p_stop_cl: Vec::new(),
        };
    }

    let safe_pad_origin = if pad_origin_sec.is_finite() {
        pad_origin_sec
    } else {
        0.0
    };
    let full =
        extract_vad_posteriors_nn_with_model(padded_samples, sample_rate, safe_pad_origin, model);
    if full.num_frames == 0 {
        return VadPosteriorTrack {
            hop_ms: 10,
            origin_sec: aligned_origin_sec,
            num_frames: 0,
            p_vad: Vec::new(),
            p_obstruent: Vec::new(),
            p_stop_cl: Vec::new(),
        };
    }

    let mut p_vad = Vec::with_capacity(out_frames);
    let mut p_obstruent = Vec::with_capacity(out_frames);
    let mut p_stop_cl = Vec::with_capacity(out_frames);
    let max_idx = (full.num_frames - 1) as isize;

    for i in 0..out_frames {
        let target_t = aligned_origin_sec + (i as f64) * 0.010;
        let local_f = (((target_t - safe_pad_origin) * 100.0).round() as isize)
            .clamp(0, max_idx) as usize;
        p_vad.push(full.p_vad[local_f]);
        p_obstruent.push(full.p_obstruent[local_f]);
        p_stop_cl.push(full.p_stop_cl[local_f]);
    }

    VadPosteriorTrack {
        hop_ms: 10,
        origin_sec: aligned_origin_sec,
        num_frames: out_frames,
        p_vad,
        p_obstruent,
        p_stop_cl,
    }
}

/// Extract quantized 10 ms posteriors for `[start_sec, end_sec]` with the active `TGrid-VAD 2.0` model
/// and an optional whole-recording `GlobalEnergyProfile`.
pub fn extract_vad_posteriors_nn_window_with_profile(
    padded_samples: &[f32],
    sample_rate: u32,
    pad_origin_sec: f64,
    start_sec: f64,
    end_sec: f64,
    global_profile: Option<GlobalEnergyProfile>,
) -> VadPosteriorTrack {
    let model = crate::nn::active_vad2_net();
    extract_vad_posteriors_v2_window_with_model(
        padded_samples,
        sample_rate,
        pad_origin_sec,
        start_sec,
        end_sec,
        global_profile,
        model.as_ref(),
    )
}

/// Extract quantized 10 ms posteriors for `[start_sec, end_sec]` with the built-in `TGrid-VAD 2.0` model.
pub fn extract_vad_posteriors_nn_window(
    padded_samples: &[f32],
    sample_rate: u32,
    pad_origin_sec: f64,
    start_sec: f64,
    end_sec: f64,
) -> VadPosteriorTrack {
    extract_vad_posteriors_nn_window_with_profile(
        padded_samples,
        sample_rate,
        pad_origin_sec,
        start_sec,
        end_sec,
        None,
    )
}

/// Extract quantized 10 ms (100 Hz) neural VAD posteriors using `TGrid-VAD 2.0` (`VadNetV2`).
/// Uses whole-recording `GlobalEnergyProfile` anchoring and 30 s chunking with 2.0 s overlap
/// (zero chunk-seam discontinuities and zero `1 - P(SIL)` dirty coupling).
/// Single-pass for slices <= 36 s so padded 30 s + 2x2 s chunks from callers are never double-chunked.
pub fn extract_vad_posteriors_v2_with_model(
    samples: &[f32],
    sample_rate: u32,
    origin_sec: f64,
    global_profile: Option<GlobalEnergyProfile>,
    model: &VadNetV2,
) -> VadPosteriorTrack {
    let safe_origin = if origin_sec.is_finite() {
        origin_sec
    } else {
        0.0
    };
    if samples.is_empty() || sample_rate == 0 {
        return VadPosteriorTrack {
            hop_ms: 10,
            origin_sec: safe_origin,
            num_frames: 0,
            p_vad: Vec::new(),
            p_obstruent: Vec::new(),
            p_stop_cl: Vec::new(),
        };
    }

    let profile =
        global_profile.unwrap_or_else(|| prescan_global_energy_profile(samples, sample_rate));
    let fs = sample_rate as f64;
    let duration = (samples.len() as f64) / fs;
    let total_frames = ((duration * 100.0).round() as usize).max(1);
    let mut p_vad = vec![0u8; total_frames];
    let mut p_obstruent = vec![0u8; total_frames];
    let mut p_stop_cl = vec![0u8; total_frames];

    // Single-pass for <= 36 s (prevents double-chunking when caller sends a 30 s + 2x2 s padded chunk)
    if duration <= 36.0 {
        let (_, post) = model.forward_pcm(samples, sample_rate, Some(profile));
        let max_f = post.num_frames.saturating_sub(1);
        if post.num_frames > 0 {
            for f in 0..total_frames {
                let lf = f.min(max_f);
                p_vad[f] = quantize_prob_u8(post.p_vad[lf]);
                p_obstruent[f] = quantize_prob_u8(post.p_obstruent[lf]);
                p_stop_cl[f] = quantize_prob_u8(post.p_stop_cl[lf]);
            }
        }
        return VadPosteriorTrack {
            hop_ms: 10,
            origin_sec: safe_origin,
            num_frames: total_frames,
            p_vad,
            p_obstruent,
            p_stop_cl,
        };
    }

    let chunk_sec = 30.0f64;
    let overlap_sec = 2.0f64;
    let mut t_start = 0.0f64;
    while t_start < duration - 1e-6 {
        let t_end = (t_start + chunk_sec).min(duration);
        let pad_l = (t_start - overlap_sec).max(0.0);
        let pad_r = (t_end + overlap_sec).min(duration);
        let s_lo = (pad_l * fs).floor() as usize;
        let s_hi = ((pad_r * fs).ceil() as usize).min(samples.len());
        if s_hi <= s_lo {
            break;
        }
        let (_, post) = model.forward_pcm(&samples[s_lo..s_hi], sample_rate, Some(profile));
        let f_out_lo = (t_start * 100.0).floor() as usize;
        let f_out_hi = ((t_end * 100.0).ceil() as usize).min(total_frames);
        let offset_frames = ((t_start - pad_l) * 100.0).round() as usize;
        for f in f_out_lo..f_out_hi {
            let local_f = (f - f_out_lo + offset_frames).min(post.num_frames.saturating_sub(1));
            if local_f < post.num_frames {
                p_vad[f] = quantize_prob_u8(post.p_vad[local_f]);
                p_obstruent[f] = quantize_prob_u8(post.p_obstruent[local_f]);
                p_stop_cl[f] = quantize_prob_u8(post.p_stop_cl[local_f]);
            }
        }
        t_start = t_end;
    }

    VadPosteriorTrack {
        hop_ms: 10,
        origin_sec: safe_origin,
        num_frames: total_frames,
        p_vad,
        p_obstruent,
        p_stop_cl,
    }
}

/// Extract quantized 10 ms `TGrid-VAD 2.0` posteriors strictly cropped to `[start_sec, end_sec]`,
/// using `padded_samples` starting at `pad_origin_sec` (recommended >= 2.0 s overlap) and optional
/// whole-recording `GlobalEnergyProfile`.
pub fn extract_vad_posteriors_v2_window_with_model(
    padded_samples: &[f32],
    sample_rate: u32,
    pad_origin_sec: f64,
    start_sec: f64,
    end_sec: f64,
    global_profile: Option<GlobalEnergyProfile>,
    model: &VadNetV2,
) -> VadPosteriorTrack {
    let s0 = if start_sec.is_finite() {
        start_sec.max(0.0)
    } else {
        0.0
    };
    let s1 = if end_sec.is_finite() {
        end_sec.max(s0)
    } else {
        s0
    };
    let f_global_lo = ((s0 * 100.0) + 1e-6).floor().max(0.0) as usize;
    let f_global_hi = ((s1 * 100.0) - 1e-6).ceil().max(0.0) as usize;
    let out_frames = f_global_hi.saturating_sub(f_global_lo);
    let aligned_origin_sec = (f_global_lo as f64) * 0.010;

    if out_frames == 0 || padded_samples.is_empty() || sample_rate == 0 {
        return VadPosteriorTrack {
            hop_ms: 10,
            origin_sec: aligned_origin_sec,
            num_frames: 0,
            p_vad: Vec::new(),
            p_obstruent: Vec::new(),
            p_stop_cl: Vec::new(),
        };
    }

    let safe_pad_origin = if pad_origin_sec.is_finite() {
        pad_origin_sec
    } else {
        0.0
    };
    let full = extract_vad_posteriors_v2_with_model(
        padded_samples,
        sample_rate,
        safe_pad_origin,
        global_profile,
        model,
    );
    if full.num_frames == 0 {
        return VadPosteriorTrack {
            hop_ms: 10,
            origin_sec: aligned_origin_sec,
            num_frames: 0,
            p_vad: Vec::new(),
            p_obstruent: Vec::new(),
            p_stop_cl: Vec::new(),
        };
    }

    let mut p_vad = Vec::with_capacity(out_frames);
    let mut p_obstruent = Vec::with_capacity(out_frames);
    let mut p_stop_cl = Vec::with_capacity(out_frames);
    let max_idx = (full.num_frames - 1) as isize;

    for i in 0..out_frames {
        let target_t = aligned_origin_sec + (i as f64) * 0.010;
        let local_f = (((target_t - safe_pad_origin) * 100.0).round() as isize)
            .clamp(0, max_idx) as usize;
        p_vad.push(full.p_vad[local_f]);
        p_obstruent.push(full.p_obstruent[local_f]);
        p_stop_cl.push(full.p_stop_cl[local_f]);
    }

    VadPosteriorTrack {
        hop_ms: 10,
        origin_sec: aligned_origin_sec,
        num_frames: out_frames,
        p_vad,
        p_obstruent,
        p_stop_cl,
    }
}

/// Detect speech segments using the currently active `VadNetV2` model from `ModelRegistry`.
pub fn detect_speech_segments_active(
    mono: &[f32],
    sample_rate: u32,
    params: &VadParams,
) -> Vec<VadSegment> {
    let model = crate::nn::active_vad2_net();
    detect_speech_segments_vad_v2(mono, sample_rate, params, model.as_ref())
}

/// Detect speech segments using `TGrid-VAD 2.0` (`VadNetV2`) with whole-recording
/// `GlobalEnergyProfile`, 30 s chunking + 2.0 s overlap, hysteresis + obstruent protection +
/// word-internal stop-closure bridging.
pub fn detect_speech_segments_vad_v2(
    mono: &[f32],
    sample_rate: u32,
    params: &VadParams,
    model: &VadNetV2,
) -> Vec<VadSegment> {
    if mono.is_empty() || sample_rate == 0 {
        return Vec::new();
    }
    let fs = sample_rate as f64;
    let duration = (mono.len() as f64) / fs;
    let min_speech_sec = params.min_speech_ms / 1000.0;
    let split_gap_sec = params.split_gap_ms / 1000.0;
    let merge_gap_sec = (params.merge_gap_ms / 1000.0).min(split_gap_sec);
    let pad_sec = params.pad_ms / 1000.0;

    let track = extract_vad_posteriors_v2_with_model(mono, sample_rate, 0.0, None, model);
    let total_frames = track.num_frames;
    if total_frames == 0 {
        return Vec::new();
    }

    let hi_q = (0.44f32 * 255.0).round() as u8;
    let lo_q = (0.16f32 * 255.0).round() as u8;
    let obs_q = (0.12f32 * 255.0).round() as u8;
    let stop_cl_th_q = 0.35f32 * 255.0;

    let mut active = vec![false; total_frames];
    for f in 0..total_frames {
        if track.p_vad[f] < hi_q || active[f] {
            continue;
        }
        active[f] = true;
        let mut l = f as isize - 1;
        while l >= 0 && !active[l as usize] {
            let lu = l as usize;
            if track.p_vad[lu] >= lo_q || track.p_obstruent[lu] >= obs_q {
                active[lu] = true;
                l -= 1;
            } else {
                break;
            }
        }
        let mut r = f + 1;
        while r < total_frames && !active[r] {
            if track.p_vad[r] >= lo_q || track.p_obstruent[r] >= obs_q {
                active[r] = true;
                r += 1;
            } else {
                break;
            }
        }
    }

    // Bridge word-internal stop closures (<= 160 ms with mean P(STOP_CL) >= 0.35)
    let max_stop_gap = 16usize;
    let mut f = 0usize;
    while f < total_frames {
        if !active[f] {
            let g_start = f;
            while f < total_frames && !active[f] {
                f += 1;
            }
            let g_end = f;
            let gap = g_end - g_start;
            if g_start > 0 && g_end < total_frames && gap <= max_stop_gap {
                let sum_stop: u32 = track.p_stop_cl[g_start..g_end]
                    .iter()
                    .map(|&v| v as u32)
                    .sum();
                if (sum_stop as f32) / (gap as f32) >= stop_cl_th_q {
                    for slot in &mut active[g_start..g_end] {
                        *slot = true;
                    }
                }
            }
        } else {
            f += 1;
        }
    }

    let mut raw: Vec<VadSegment> = Vec::new();
    let mut in_run = false;
    let mut run_start = 0usize;
    for i in 0..=total_frames {
        let on = i < total_frames && active[i];
        if on && !in_run {
            in_run = true;
            run_start = i;
        } else if !on && in_run {
            in_run = false;
            let start = (run_start as f64) * 0.010;
            let end = ((i as f64) * 0.010).min(duration);
            raw.push(VadSegment { start, end });
        }
    }

    finalize_vad_segments(
        mono,
        sample_rate,
        duration,
        raw,
        merge_gap_sec,
        min_speech_sec,
        pad_sec,
        params.snap_zero_crossing,
    )
}

/// Neural-hybrid VAD (Section 4.3B) reusing `MicroSegNet` posteriors with 30s chunking + 0.5s overlap.
pub fn detect_speech_segments_nn(
    mono: &[f32],
    sample_rate: u32,
    params: &VadParams,
    model: &MicroSegNet,
) -> Vec<VadSegment> {
    if mono.is_empty() || sample_rate == 0 {
        return Vec::new();
    }
    let fs = sample_rate as f64;
    let duration = (mono.len() as f64) / fs;
    let min_speech_sec = params.min_speech_ms / 1000.0;
    let split_gap_sec = params.split_gap_ms / 1000.0;
    let merge_gap_sec = (params.merge_gap_ms / 1000.0).min(split_gap_sec);
    let pad_sec = params.pad_ms / 1000.0;

    // Run inference in 30s chunks with 0.5s overlap to avoid memory blowup on long recordings
    let total_frames = ((duration * 100.0).round() as usize).max(1);
    let mut p_vad = vec![0.0f32; total_frames];
    let mut p_obstruent = vec![0.0f32; total_frames];
    let mut p_stop_cl = vec![0.0f32; total_frames];

    let chunk_sec = 30.0f64;
    let overlap_sec = 0.5f64;
    let mut t_start = 0.0f64;
    while t_start < duration - 1e-6 {
        let t_end = (t_start + chunk_sec).min(duration);
        let pad_l = (t_start - overlap_sec).max(0.0);
        let pad_r = (t_end + overlap_sec).min(duration);
        let s_lo = (pad_l * fs).floor() as usize;
        let s_hi = ((pad_r * fs).ceil() as usize).min(mono.len());
        if s_hi <= s_lo {
            break;
        }
        let (_, post) = model.forward_pcm(&mono[s_lo..s_hi], sample_rate);
        let f_out_lo = (t_start * 100.0).floor() as usize;
        let f_out_hi = ((t_end * 100.0).ceil() as usize).min(total_frames);
        let offset_frames = ((t_start - pad_l) * 100.0).round() as usize;
        for f in f_out_lo..f_out_hi {
            let local_f = (f - f_out_lo + offset_frames).min(post.num_frames.saturating_sub(1));
            if local_f < post.num_frames {
                let m = &post.manner_probs[local_f * 8..(local_f + 1) * 8];
                let pv = post.vad_speech_10ms[local_f].max(1.0 - m[MANNER_SIL]);
                p_vad[f] = pv;
                p_obstruent[f] = m[MANNER_FRIC_VL] + m[MANNER_BURST_ASP];
                p_stop_cl[f] = m[MANNER_STOP_CL];
            }
        }
        t_start = t_end;
    }

    // Hysteresis probability expansion (calibrated to preserve soft fricatives & whisper)
    let high_prob_th = 0.44f32;
    let low_prob_th = 0.16f32;
    let obs_protect_th = 0.12f32;

    let mut active = vec![false; total_frames];
    for f in 0..total_frames {
        if p_vad[f] < high_prob_th || active[f] {
            continue;
        }
        active[f] = true;
        let mut l = f as isize - 1;
        while l >= 0 && !active[l as usize] {
            let lu = l as usize;
            if p_vad[lu] >= low_prob_th || p_obstruent[lu] >= obs_protect_th {
                active[lu] = true;
                l -= 1;
            } else {
                break;
            }
        }
        let mut r = f + 1;
        while r < total_frames && !active[r] {
            if p_vad[r] >= low_prob_th || p_obstruent[r] >= obs_protect_th {
                active[r] = true;
                r += 1;
            } else {
                break;
            }
        }
    }

    // Bridge word-internal stop closures (< 160 ms with mean P(STOP_CL) >= 0.35)
    let max_stop_gap = 16usize; // 160 ms
    let mut f = 0usize;
    while f < total_frames {
        if !active[f] {
            let g_start = f;
            while f < total_frames && !active[f] {
                f += 1;
            }
            let g_end = f;
            let gap = g_end - g_start;
            if g_start > 0 && g_end < total_frames && gap <= max_stop_gap {
                let mean_stop: f32 =
                    p_stop_cl[g_start..g_end].iter().sum::<f32>() / (gap as f32);
                if mean_stop >= 0.35 {
                    for slot in &mut active[g_start..g_end] {
                        *slot = true;
                    }
                }
            }
        } else {
            f += 1;
        }
    }

    let mut raw: Vec<VadSegment> = Vec::new();
    let mut in_run = false;
    let mut run_start = 0usize;
    for i in 0..=total_frames {
        let on = i < total_frames && active[i];
        if on && !in_run {
            in_run = true;
            run_start = i;
        } else if !on && in_run {
            in_run = false;
            let start = (run_start as f64) * 0.010;
            let end = ((i as f64) * 0.010).min(duration);
            raw.push(VadSegment { start, end });
        }
    }

    finalize_vad_segments(
        mono,
        sample_rate,
        duration,
        raw,
        merge_gap_sec,
        min_speech_sec,
        pad_sec,
        params.snap_zero_crossing,
    )
}

fn finalize_vad_segments(
    mono: &[f32],
    sample_rate: u32,
    duration: f64,
    raw: Vec<VadSegment>,
    merge_gap_sec: f64,
    min_speech_sec: f64,
    pad_sec: f64,
    snap_zc: bool,
) -> Vec<VadSegment> {
    let mut merged: Vec<VadSegment> = Vec::new();
    for seg in raw {
        if let Some(prev) = merged.last_mut() {
            if seg.start - prev.end < merge_gap_sec {
                prev.end = prev.end.max(seg.end);
                continue;
            }
        }
        merged.push(seg);
    }

    let mut padded: Vec<VadSegment> = Vec::new();
    for seg in merged {
        if seg.end - seg.start < min_speech_sec {
            continue;
        }
        let start = (seg.start - pad_sec).clamp(0.0, duration);
        let end = (seg.end + pad_sec).clamp(0.0, duration);
        if end <= start {
            continue;
        }
        if let Some(prev) = padded.last_mut() {
            if start <= prev.end {
                let mid = 0.5 * (prev.end + start);
                prev.end = mid;
                padded.push(VadSegment { start: mid, end });
                continue;
            }
        }
        padded.push(VadSegment { start, end });
    }

    if !snap_zc || padded.is_empty() {
        return padded;
    }

    let mut out = Vec::with_capacity(padded.len());
    for i in 0..padded.len() {
        let seg = padded[i];
        let lo = if i > 0 { padded[i - 1].end } else { 0.0 };
        let hi = if i + 1 < padded.len() {
            padded[i + 1].start
        } else {
            duration
        };
        let s = find_zero_crossing(mono, sample_rate, seg.start).clamp(lo, seg.end);
        let e = find_zero_crossing(mono, sample_rate, seg.end).clamp(s, hi);
        if e - s > 0.005 {
            out.push(VadSegment { start: s, end: e });
        }
    }
    out
}

// =========================================================================
// Hybrid Acoustic Split (Section 4.3A) — Neuro-Symbolic Semi-Markov Viterbi
// =========================================================================

fn equal_cuts(xmin: f64, xmax: f64, k: usize) -> Vec<f64> {
    if k <= 1 {
        return Vec::new();
    }
    let dur = xmax - xmin;
    (1..k)
        .map(|i| xmin + (i as f64 / k as f64) * dur)
        .collect()
}

fn fallback_output(xmin: f64, xmax: f64, k: usize, speech_span: (f64, f64)) -> AcousticSplitOutput {
    let cuts = equal_cuts(xmin, xmax, k);
    let cut_confidences = vec![0.0; cuts.len()];
    AcousticSplitOutput {
        cuts,
        confidence: 0.0,
        fallback_to_equal: true,
        speech_span,
        cut_confidences,
        candidate_peaks: Vec::new(),
    }
}

fn percentile_f64(vals: &[f64], p: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut sorted: Vec<f64> = vals.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return 0.0;
    }
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let pos = p.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn interp_100hz(arr: &[f32], t_rel_sec: f64) -> f64 {
    if arr.is_empty() {
        return 0.0;
    }
    // Frame t center is t * 0.010 + 0.005
    let pos = (t_rel_sec - 0.005) * 100.0;
    let max_idx = (arr.len() - 1) as f64;
    let p = pos.clamp(0.0, max_idx);
    let lo = p.floor() as usize;
    let hi = (lo + 1).min(arr.len() - 1);
    let frac = p - (lo as f64);
    (arr[lo] as f64) * (1.0 - frac) + (arr[hi] as f64) * frac
}

#[inline]
fn interp_200hz(arr: &[f32], t_rel_sec: f64) -> f64 {
    if arr.is_empty() {
        return 0.0;
    }
    // Subframe s center is s * 0.005 + 0.0025
    let pos = (t_rel_sec - 0.0025) * 200.0;
    let max_idx = (arr.len() - 1) as f64;
    let p = pos.clamp(0.0, max_idx);
    let lo = p.floor() as usize;
    let hi = (lo + 1).min(arr.len() - 1);
    let frac = p - (lo as f64);
    (arr[lo] as f64) * (1.0 - frac) + (arr[hi] as f64) * frac
}

#[inline]
fn interp_manner(manner: &[f32], num_frames: usize, t_rel_sec: f64, class_idx: usize) -> f64 {
    if num_frames == 0 {
        return 0.0;
    }
    let pos = (t_rel_sec - 0.005) * 100.0;
    let max_idx = (num_frames - 1) as f64;
    let p = pos.clamp(0.0, max_idx);
    let lo = p.floor() as usize;
    let hi = (lo + 1).min(num_frames - 1);
    let frac = p - (lo as f64);
    (manner[lo * 8 + class_idx] as f64) * (1.0 - frac)
        + (manner[hi * 8 + class_idx] as f64) * frac
}

fn class_posterior(m: &[f64; 8], cls: AcousticClass) -> f64 {
    match cls {
        AcousticClass::VoicelessObs => {
            (m[MANNER_STOP_CL] + m[MANNER_BURST_ASP] + m[MANNER_FRIC_VL]).clamp(1e-3, 1.0)
        }
        AcousticClass::VoicedObs => (m[MANNER_OBS_VD] + 0.35 * m[MANNER_STOP_CL]).clamp(1e-3, 1.0),
        AcousticClass::NasalLiquid => {
            (m[MANNER_NASAL] + m[MANNER_LIQUID_GLIDE]).clamp(1e-3, 1.0)
        }
        AcousticClass::Vowel => m[MANNER_VOWEL].clamp(1e-3, 1.0),
        AcousticClass::Syllable | AcousticClass::Other => (1.0 - m[MANNER_SIL]).clamp(1e-3, 1.0),
    }
}

fn triangular_smooth(x: &[f64], half_width: usize) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![0.0f64; n];
    for i in 0..n {
        let lo = i.saturating_sub(half_width);
        let hi = (i + half_width).min(n - 1);
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (j, &val) in x.iter().enumerate().take(hi + 1).skip(lo) {
            let dist = j.abs_diff(i);
            let w = (half_width + 1 - dist) as f64;
            num += w * val;
            den += w;
        }
        out[i] = if den > 0.0 { num / den } else { x[i] };
    }
    out
}

fn extract_hybrid_nuclei(
    nuc_curve: &[f64],
    n_vs: usize,
    n_ve: usize,
    dt: f64,
) -> Vec<usize> {
    let rad = ((0.025 / dt).round() as usize).max(2);
    let mut cands = Vec::new();
    for m in (n_vs + 1)..n_ve {
        if nuc_curve[m] < 0.32 {
            continue;
        }
        let lo = m.saturating_sub(rad).max(n_vs);
        let hi = (m + rad).min(n_ve);
        let mut is_max = true;
        let mut strict_gt = false;
        for j in lo..=hi {
            if j == m {
                continue;
            }
            if nuc_curve[j] > nuc_curve[m] {
                is_max = false;
                break;
            }
            if nuc_curve[j] < nuc_curve[m] {
                strict_gt = true;
            } else if j < m {
                is_max = false;
                break;
            }
        }
        if is_max && strict_gt {
            cands.push(m);
        }
    }

    let min_gap = ((0.065 / dt).round() as usize).max(2);
    let mut nuclei: Vec<usize> = Vec::new();
    for cand in cands {
        if let Some(&prev) = nuclei.last() {
            let too_close = cand.saturating_sub(prev) < min_gap;
            let valley = nuc_curve[prev..=cand]
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            let dip = nuc_curve[prev].min(nuc_curve[cand]) - valley;
            if too_close || dip < 0.12 {
                if nuc_curve[cand] > nuc_curve[prev] {
                    *nuclei.last_mut().unwrap() = cand;
                }
                continue;
            }
        }
        nuclei.push(cand);
    }
    nuclei
}

/// Hybrid Neuro-Symbolic Acoustic Split (Section 4.3A).
/// Combines `TGrid-MicroSegNet` posteriors with physical DSP energy/STM guardrails
/// and constrained Semi-Markov Viterbi DP + O(1) prefix-sum segmental posterior bonus.
pub fn align_split_boundaries_hybrid(
    input: &AcousticSplitInput<'_>,
    model: &MicroSegNet,
) -> AcousticSplitOutput {
    let k = input.duration_weights.len();
    let xmin = input.xmin;
    let xmax = input.xmax;
    let dur = xmax - xmin;
    let default_span = if xmin.is_finite() && xmax.is_finite() && xmax > xmin {
        (xmin, xmax)
    } else {
        (xmin, xmin)
    };

    if k <= 1
        || !xmin.is_finite()
        || !xmax.is_finite()
        || !input.samples_origin_sec.is_finite()
        || dur <= 0.0
        || input.sample_rate < 4000
        || input.samples.is_empty()
        || input.granularity == SplitGranularity::ToneSplit
    {
        return fallback_output(xmin, xmax, k, default_span);
    }
    let min_dur = (0.040_f64).max(0.015 * (k as f64));
    if dur + 1e-9 < min_dur || dur > 25.0 {
        return fallback_output(xmin, xmax, k, default_span);
    }

    // Weight normalization & class alignment
    let mut w_clean = Vec::with_capacity(k);
    let mut w_sum = 0.0f64;
    for &w in input.duration_weights {
        let wc = if w.is_finite() && w > 0.0 {
            w.clamp(0.15, 6.0)
        } else {
            1.0
        };
        w_clean.push(wc);
        w_sum += wc;
    }
    let probs: Vec<f64> = w_clean.iter().map(|&w| w / w_sum).collect();
    let mut classes = Vec::with_capacity(k);
    for idx in 0..k {
        classes.push(
            input
                .acoustic_classes
                .get(idx)
                .copied()
                .unwrap_or(AcousticClass::Other),
        );
    }

    // Extract padded slice [xmin - 0.50, xmax + 0.50] for TCN receptive-field & stable e_ref context.
    let fs = input.sample_rate as f64;
    let pad_sec = 0.50f64;
    let slice_start_idx = (((xmin - pad_sec - input.samples_origin_sec) * fs).floor() as isize)
        .clamp(0, input.samples.len() as isize) as usize;
    let slice_end_idx = (((xmax + pad_sec - input.samples_origin_sec) * fs).ceil() as isize)
        .clamp(0, input.samples.len() as isize) as usize;
    if slice_end_idx <= slice_start_idx + 16 {
        return fallback_output(xmin, xmax, k, default_span);
    }
    let slice_origin_sec = input.samples_origin_sec + (slice_start_idx as f64) / fs;
    let (nn_feats, post): (_, MicroSegPosteriors) =
        model.forward_pcm(&input.samples[slice_start_idx..slice_end_idx], input.sample_rate);
    if post.num_frames == 0 {
        return fallback_output(xmin, xmax, k, default_span);
    }

    // Frame grid on [xmin, xmax]
    let dt_nom = if dur <= 8.0 { 0.005 } else { 0.010 };
    let m_frames = (k + 2).max((dur / dt_nom).round() as usize + 1);
    let dt = dur / ((m_frames - 1) as f64);
    let frame_times: Vec<f64> = (0..m_frames).map(|m| xmin + (m as f64) * dt).collect();

    // Sample NN posteriors and total energy onto the DP frame grid
    let mut e_act = vec![-100.0f64; m_frames];
    let mut p_speech = vec![0.0f64; m_frames];
    let mut p_syl_bnd = vec![0.0f64; m_frames];
    let mut p_phone_bnd = vec![0.0f64; m_frames];
    let mut p_manner = vec![[0.0f64; 8]; m_frames];
    let mut feat_mel_flux = vec![0.0f64; m_frames];

    for (m, &t) in frame_times.iter().enumerate() {
        let t_rel = t - slice_origin_sec;
        // Energy from NN's canonical 16kHz feature extraction
        let pos100 = ((t_rel - 0.005) * 100.0).clamp(0.0, (nn_feats.num_frames - 1) as f64);
        let lo = pos100.floor() as usize;
        let hi = (lo + 1).min(nn_feats.num_frames - 1);
        let frac = pos100 - (lo as f64);
        e_act[m] = nn_feats.e_tot_db[lo] * (1.0 - frac) + nn_feats.e_tot_db[hi] * frac;
        let flux_lo = nn_feats.data[lo * 32 + 28] as f64;
        let flux_hi = nn_feats.data[hi * 32 + 28] as f64;
        feat_mel_flux[m] = flux_lo * (1.0 - frac) + flux_hi * frac;

        p_speech[m] = interp_100hz(&post.vad_speech_10ms, t_rel);
        p_syl_bnd[m] = interp_100hz(&post.syl_bnd_10ms, t_rel);
        p_phone_bnd[m] = interp_200hz(&post.phone_bnd_5ms, t_rel);
        for c in 0..8 {
            p_manner[m][c] = interp_manner(&post.manner_probs, post.num_frames, t_rel, c);
        }
    }

    // Physical DSP SNR / energy contrast guardrail (preserves 0 dB / white-noise fallback!)
    let e_peak = percentile_f64(&e_act, 0.95);
    let e_floor = percentile_f64(&e_act, 0.05);
    let d_act = e_peak - e_floor;
    let flux_p98 = percentile_f64(&feat_mel_flux, 0.98);
    let flux_p50 = percentile_f64(&feat_mel_flux, 0.50);
    // Estimate DSP STM-like contrast using 24-band Mel delta
    let snr_eff = d_act.max(20.0 * (flux_p98 - flux_p50));
    let max_p_speech = p_speech.iter().copied().fold(0.0f64, f64::max);

    if e_peak < -55.0 || (snr_eff < 8.0 && max_p_speech < 0.70) {
        return fallback_output(xmin, xmax, k, (xmin, xmax));
    }

    // Also run lightweight stationary noise check: if energy dynamic range < 5 dB AND
    // mean voicing < 0.15 AND mean flux < 0.15 -> fallback on pure stationary white noise
    let mean_voicing = {
        let mut s = 0.0f64;
        for f in 0..nn_feats.num_frames {
            s += nn_feats.data[f * 32 + 31] as f64;
        }
        s / (nn_feats.num_frames as f64)
    };
    if d_act < 5.0 && mean_voicing < 0.12 && (flux_p98 - flux_p50) < 0.20 {
        return fallback_output(xmin, xmax, k, (xmin, xmax));
    }

    // Branch routing (identical to acoustic_split.rs)
    let is_branch_b = match input.granularity {
        SplitGranularity::OnsetRime | SplitGranularity::Phone => true,
        SplitGranularity::Syllable | SplitGranularity::Word => false,
        SplitGranularity::Delimiter => {
            let has_subsyllable = classes.iter().any(|c| {
                matches!(
                    c,
                    AcousticClass::VoicelessObs
                        | AcousticClass::VoicedObs
                        | AcousticClass::NasalLiquid
                        | AcousticClass::Vowel
                )
            });
            has_subsyllable && (dur / (k as f64)) < 0.18
        }
        SplitGranularity::ToneSplit => unreachable!(),
    };

    // Step 1: Hybrid speech span & mid-utterance pause detection
    // For short Branch-B (Phone/OnsetRime) word intervals, preserve full [xmin, xmax] span
    // unless clear >60ms true silence sits at edges (avoids trimming weak initial fricatives).
    let theta_sil = if d_act >= 12.0 {
        (e_floor + 5.0).max(e_peak - 28.0)
    } else {
        e_peak - 28.0
    };
    let mut act_score = vec![0.0f64; m_frames];
    for m in 0..m_frames {
        let dsp_prob = sigmoid_f64((e_act[m] - theta_sil) / 3.0);
        let nn_act = p_speech[m].max(1.0 - p_manner[m][MANNER_SIL]);
        act_score[m] = 0.65 * nn_act + 0.35 * dsp_prob;
    }

    let (n_vs, n_ve) = if (is_branch_b && dur < 1.2) || (d_act < 10.0 && act_score.iter().all(|&a| a > 0.30)) {
        (0, m_frames - 1)
    } else {
        let active: Vec<bool> = act_score
            .iter()
            .enumerate()
            .map(|(m, &a)| a >= 0.36 || e_act[m] > theta_sil + 2.0)
            .collect();
        let first_a = active.iter().position(|&a| a);
        let last_a = active.iter().rposition(|&a| a);
        match (first_a, last_a) {
            (Some(mf), Some(ml)) => {
                let lead_pad = (0.010 / dt).round() as usize;
                let trail_pad = (0.015 / dt).round() as usize;
                let vs = if (mf as f64) * dt > 0.060 {
                    mf.saturating_sub(lead_pad)
                } else {
                    0
                };
                let ve = if ((m_frames - 1 - ml) as f64) * dt > 0.060 {
                    (ml + trail_pad).min(m_frames - 1)
                } else {
                    m_frames - 1
                };
                let min_eff = (k + 2).max((0.060 / dt).round() as usize);
                if ve <= vs || (ve - vs) < min_eff {
                    (0, m_frames - 1)
                } else {
                    (vs, ve)
                }
            }
            _ => (0, m_frames - 1),
        }
    };
    let speech_span = (frame_times[n_vs], frame_times[n_ve]);
    let n_eff = n_ve - n_vs;

    // Mid-utterance pause vs stop closure discrimination
    let mut psi = vec![1.0f64; m_frames];
    let mut c_pause_end = vec![0.0f64; m_frames];
    {
        let mut m = n_vs + 1;
        while m < n_ve {
            if act_score[m] < 0.36 || e_act[m] <= theta_sil {
                let p_s = m;
                while m < n_ve && (act_score[m] < 0.36 || e_act[m] <= theta_sil) {
                    m += 1;
                }
                let p_e = m;
                let pause_dur = ((p_e - p_s) as f64) * dt;
                let mean_stop_cl: f64 = p_manner[p_s..p_e]
                    .iter()
                    .map(|v| v[MANNER_STOP_CL])
                    .sum::<f64>()
                    / ((p_e - p_s).max(1) as f64);
                let mean_sil: f64 = p_manner[p_s..p_e]
                    .iter()
                    .map(|v| v[MANNER_SIL])
                    .sum::<f64>()
                    / ((p_e - p_s).max(1) as f64);

                let is_stop_closure = pause_dur < 0.180 && mean_stop_cl > 0.40;
                if !is_stop_closure && pause_dur >= 0.140 && (mean_sil > 0.45 || e_act[p_s] <= theta_sil) {
                    let m_resume = p_e.saturating_sub(1).max(p_s + 1);
                    c_pause_end[m_resume] = 1.0;
                    if m_resume > 0 {
                        c_pause_end[m_resume - 1] = c_pause_end[m_resume - 1].max(0.5);
                    }
                    if m_resume + 1 < m_frames {
                        c_pause_end[m_resume + 1] = c_pause_end[m_resume + 1].max(0.5);
                    }
                    for slot in &mut psi[p_s..m_resume] {
                        *slot = 0.08;
                    }
                }
            } else {
                m += 1;
            }
        }
    }

    let mut c_pref = vec![0.0f64; m_frames];
    for m in (n_vs + 1)..=n_ve {
        c_pref[m] = c_pref[m - 1] + psi[m - 1];
    }
    let c_tot = c_pref[n_ve].max(1e-6);

    // Precompute 24-band STM on DP grid for Branch A (Syllable/Word) DSP term
    let mut mel_grid = vec![[0.0f64; 24]; m_frames];
    for (m, &t) in frame_times.iter().enumerate() {
        let t_rel = t - slice_origin_sec;
        let pos100 = ((t_rel - 0.005) * 100.0).clamp(0.0, (nn_feats.num_frames - 1) as f64);
        let lo = pos100.floor() as usize;
        let hi = (lo + 1).min(nn_feats.num_frames - 1);
        let frac = pos100 - (lo as f64);
        for b in 0..24 {
            let v0 = nn_feats.data[lo * 32 + b] as f64;
            let v1 = nn_feats.data[hi * 32 + b] as f64;
            mel_grid[m][b] = v0 * (1.0 - frac) + v1 * frac;
        }
    }
    // Spectral Transition Measure (STM) on normalized 24-band Mel
    let half_i = ((0.015 / dt).round() as isize).max(2);
    let d_norm: f64 = (1..=half_i).map(|i| 2.0 * ((i * i) as f64)).sum();
    let mut stm = vec![0.0f64; m_frames];
    for m in 0..m_frames {
        let mut sq_sum = 0.0f64;
        for b in 0..24 {
            let mut num = 0.0f64;
            for i in -half_i..=half_i {
                let idx = (m as isize + i).clamp(0, (m_frames - 1) as isize) as usize;
                num += (i as f64) * mel_grid[idx][b];
            }
            let slope = num / d_norm;
            sq_sum += slope * slope;
        }
        stm[m] = (sq_sum / 24.0).sqrt();
    }
    let stm_p20 = percentile_f64(&stm[n_vs..=n_ve], 0.20);
    let stm_p95 = percentile_f64(&stm[n_vs..=n_ve], 0.95);
    let stm_denom = (stm_p95 - stm_p20).max(0.03);
    let stm_hat: Vec<f64> = stm
        .iter()
        .map(|&v| ((v - stm_p20) / stm_denom).clamp(0.0, 1.0))
        .collect();

    let smooth_hw = ((0.015 / dt).round() as usize).max(1);
    let e_smooth = triangular_smooth(&e_act, smooth_hw);
    let ws = ((0.110 / dt).round() as usize).max(1);
    let mut b_dsp = vec![0.0f64; m_frames];
    for m in 0..m_frames {
        let lo = m.saturating_sub(ws);
        let hi = (m + ws).min(m_frames - 1);
        let s_l = e_smooth[lo..=m].iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let s_r = e_smooth[m..=hi].iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let d_dip = ((s_l.min(s_r) - e_smooth[m]) / 14.0).clamp(0.0, 1.0);
        b_dsp[m] = (0.45 * d_dip + 0.55 * stm_hat[m]).clamp(0.0, 1.0);
    }

    // Build boundary scores B_k(m) + optional prefix-sum log posteriors S_c[m]
    let mut b_scores: Vec<Vec<f64>> = Vec::with_capacity(k - 1);
    let mut nuclei_corridors: Option<Vec<(usize, usize)>> = None;
    let mut log_post_pref: Option<Vec<Vec<f64>>> = None;

    if !is_branch_b {
        // Branch A: Syllable / Word
        if input.granularity == SplitGranularity::Syllable {
            let raw_nuc: Vec<f64> = p_manner
                .iter()
                .map(|m| (m[MANNER_VOWEL] + 0.5 * m[MANNER_NASAL]).clamp(0.0, 1.0))
                .collect();
            let nuc_smooth = triangular_smooth(&raw_nuc, smooth_hw);
            let nuclei = extract_hybrid_nuclei(&nuc_smooth, n_vs, n_ve, dt);
            if nuclei.len() == k {
                let mut corrs = Vec::with_capacity(k - 1);
                for idx in 0..(k - 1) {
                    let lo = (nuclei[idx] + 2).min(n_ve - 1);
                    let hi = nuclei[idx + 1].saturating_sub(2).max(n_vs + 1);
                    corrs.push((lo, hi));
                }
                nuclei_corridors = Some(corrs);
            }
        }

        let mut b_syl = vec![0.0f64; m_frames];
        for m in 0..m_frames {
            let nn_bnd = p_syl_bnd[m].max(0.35 * p_phone_bnd[m]);
            let fused = 0.74 * nn_bnd + 0.26 * b_dsp[m].max(c_pause_end[m]);
            b_syl[m] = fused.max(0.85 * c_pause_end[m]).clamp(0.0, 1.0);
        }
        for _ in 0..(k - 1) {
            b_scores.push(b_syl.clone());
        }
    } else {
        // Branch B: Onset-Rime / Phone level — true 5ms Neuro-Symbolic fusion:
        // Fuse native 5ms (15ms short-window) DSP transitions from `acoustic_split.rs`
        // directly with native 5ms neural phone boundary peaks (`p_phone_bnd`) & manner posteriors.
        let b_dsp_native = crate::acoustic_split::compute_native_5ms_branch_b_dsp(
            input,
            &frame_times,
            dt,
            n_vs,
            n_ve,
            &classes,
        )
        .scores;
        let delta_d = ((0.010 / dt).round() as usize).max(1);
        for cut_idx in 0..(k - 1) {
            let c_l = classes[cut_idx];
            let c_r = classes[cut_idx + 1];
            let mut b_curve = vec![0.0f64; m_frames];
            for m in 0..m_frames {
                let m_prev = m.saturating_sub(delta_d);
                let m_next = (m + delta_d).min(m_frames - 1);
                let pl_before = class_posterior(&p_manner[m_prev], c_l);
                let pr_after = class_posterior(&p_manner[m_next], c_r);
                let pl_after = class_posterior(&p_manner[m_next], c_l);
                let pr_before = class_posterior(&p_manner[m_prev], c_r);
                let trans_gain = ((pl_before - pl_after) * 0.5 + (pr_after - pr_before) * 0.5)
                    .clamp(0.0, 1.0);

                let b_dsp_cls = b_dsp_native[cut_idx][m];

                let vot_bonus = if c_l == AcousticClass::VoicelessObs && c_r == AcousticClass::Vowel {
                    let m_l1 = m.saturating_sub(1);
                    let m_r1 = (m + 1).min(m_frames - 1);
                    0.16 * (p_manner[m_l1][MANNER_BURST_ASP] + p_manner[m_l1][MANNER_FRIC_VL])
                        * p_manner[m_r1][MANNER_VOWEL]
                } else {
                    0.0
                };

                b_curve[m] = (0.44 * p_phone_bnd[m]
                    + 0.14 * trans_gain
                    + 0.42 * b_dsp_cls
                    + vot_bonus)
                    .clamp(0.0, 1.0);
            }
            b_scores.push(b_curve);
        }

        // Prefix-sum log-posterior table for each segment k (O(M) precomputation, O(1) query in DP)
        let mut prefs = Vec::with_capacity(k);
        for seg_idx in 0..k {
            let cls = classes[seg_idx];
            let mut pref = vec![0.0f64; m_frames + 1];
            for m in 0..m_frames {
                let p = class_posterior(&p_manner[m], cls);
                pref[m + 1] = pref[m] + p.ln();
            }
            prefs.push(pref);
        }
        log_post_pref = Some(prefs);
    }

    // Global Constrained Semi-Markov Viterbi DP
    let mu_frames: Vec<f64> = probs.iter().map(|&p| p * (n_eff as f64)).collect();
    let mu_active: Vec<f64> = probs.iter().map(|&p| p * c_tot).collect();

    let mut n_bar = vec![0usize; k - 1];
    let mut cum_p = 0.0f64;
    for idx in 0..(k - 1) {
        cum_p += probs[idx];
        let target_c = c_tot * cum_p;
        let mut best_m = n_vs + 1;
        let mut best_diff = f64::INFINITY;
        for m in (n_vs + 1)..n_ve {
            let d = (c_pref[m] - target_c).abs();
            if d < best_diff {
                best_diff = d;
                best_m = m;
            }
        }
        n_bar[idx] = best_m;
    }

    let (tau_floor, r_min) = if is_branch_b {
        (0.020, 0.25)
    } else {
        (0.055, 0.30)
    };
    let d0: Vec<usize> = mu_frames
        .iter()
        .map(|&mu| ((tau_floor / dt).max(r_min * mu).round() as usize).max(1))
        .collect();
    let sum_d0: usize = d0.iter().sum();
    let cap = (0.65 * (n_eff as f64)).floor() as usize;
    let mut d_min: Vec<usize> = if sum_d0 > cap && sum_d0 > 0 {
        d0.iter()
            .map(|&d| (((d as f64) * (cap as f64) / (sum_d0 as f64)).floor() as usize).max(1))
            .collect()
    } else {
        d0
    };
    if d_min.iter().sum::<usize>() >= n_eff {
        d_min.fill(1);
    }

    let mut d_lo = vec![0usize; k - 1];
    let mut d_hi = vec![0usize; k - 1];
    let mut prefix_d = 0usize;
    let total_d: usize = d_min.iter().sum();
    for idx in 0..(k - 1) {
        prefix_d += d_min[idx];
        let suffix_d = total_d - prefix_d;
        d_lo[idx] = n_vs + prefix_d;
        d_hi[idx] = n_ve - suffix_d;
    }

    let mu_bar = (n_eff as f64) / (k as f64);
    let w_half = ((0.080 / dt).round() as usize)
        .max((1.4 * mu_bar).min(0.40 * (n_eff as f64)).round() as usize);

    let mut win_l = vec![0usize; k - 1];
    let mut win_r = vec![0usize; k - 1];
    for idx in 0..(k - 1) {
        let l = d_lo[idx].max(n_bar[idx].saturating_sub(w_half));
        let r = d_hi[idx].min(n_bar[idx].saturating_add(w_half));
        if l <= r {
            win_l[idx] = l;
            win_r[idx] = r;
        } else {
            win_l[idx] = d_lo[idx];
            win_r[idx] = d_hi[idx];
        }
        if let Some(ref corrs) = nuclei_corridors {
            let (cl, cr) = corrs[idx];
            let il = win_l[idx].max(cl);
            let ir = win_r[idx].min(cr);
            if il <= ir {
                win_l[idx] = il;
                win_r[idx] = ir;
            }
        }
    }

    let mut feasible = true;
    for idx in 1..(k - 1) {
        win_l[idx] = win_l[idx].max(win_l[idx - 1] + d_min[idx]);
        if win_l[idx] > win_r[idx] {
            feasible = false;
            break;
        }
    }
    if feasible {
        for idx in (0..(k - 2)).rev() {
            win_r[idx] = win_r[idx].min(win_r[idx + 1].saturating_sub(d_min[idx + 1]));
            if win_l[idx] > win_r[idx] {
                feasible = false;
                break;
            }
        }
    }
    if !feasible {
        win_l.copy_from_slice(&d_lo);
        win_r.copy_from_slice(&d_hi);
    }

    let lambda = if is_branch_b { 0.22 } else { 0.28 };
    let mu_reg_sq = 16.0f64;
    let beta_seg = 0.12f64;

    let dur_penalty = |seg_idx: usize, j: usize, m: usize| -> f64 {
        let delta_c = c_pref[m] - c_pref[j];
        let diff_c = delta_c - mu_active[seg_idx];
        lambda * (diff_c * diff_c) / (mu_active[seg_idx] * mu_active[seg_idx] + mu_reg_sq)
    };

    let seg_bonus = |seg_idx: usize, j: usize, m: usize| -> f64 {
        if let Some(ref prefs) = log_post_pref {
            if m > j {
                let len = (m - j) as f64;
                let s = prefs[seg_idx][m] - prefs[seg_idx][j];
                // Length-neutral mean log-posterior bonus
                return beta_seg * (s / len);
            }
        }
        0.0
    };

    let num_cuts = k - 1;
    let mut dp = vec![vec![f64::NEG_INFINITY; m_frames]; num_cuts];
    let mut ptr = vec![vec![0usize; m_frames]; num_cuts];

    for m in win_l[0]..=win_r[0] {
        dp[0][m] = b_scores[0][m] + seg_bonus(0, n_vs, m) - dur_penalty(0, n_vs, m);
    }

    for cut_idx in 1..num_cuts {
        let seg_idx = cut_idx;
        let min_step = d_min[seg_idx];
        for m in win_l[cut_idx]..=win_r[cut_idx] {
            let j_lo = win_l[cut_idx - 1];
            let j_hi = win_r[cut_idx - 1].min(m.saturating_sub(min_step));
            let mut best_val = f64::NEG_INFINITY;
            let mut best_j = j_lo;
            for j in j_lo..=j_hi {
                let prev = dp[cut_idx - 1][j];
                if !prev.is_finite() {
                    continue;
                }
                let val = prev + seg_bonus(seg_idx, j, m) - dur_penalty(seg_idx, j, m);
                if val > best_val {
                    best_val = val;
                    best_j = j;
                }
            }
            if best_val.is_finite() {
                dp[cut_idx][m] = b_scores[cut_idx][m] + best_val;
                ptr[cut_idx][m] = best_j;
            }
        }
    }

    let last_cut = num_cuts - 1;
    let last_hi = win_r[last_cut].min(n_ve.saturating_sub(d_min[k - 1]));
    let mut best_end_val = f64::NEG_INFINITY;
    let mut best_last_m = win_l[last_cut];
    for j in win_l[last_cut]..=last_hi {
        let prev = dp[last_cut][j];
        if !prev.is_finite() {
            continue;
        }
        let val = prev + seg_bonus(k - 1, j, n_ve) - dur_penalty(k - 1, j, n_ve);
        if val > best_end_val {
            best_end_val = val;
            best_last_m = j;
        }
    }

    if !best_end_val.is_finite() {
        return fallback_output(xmin, xmax, k, speech_span);
    }

    let mut best_frames = vec![0usize; num_cuts];
    best_frames[last_cut] = best_last_m;
    for cut_idx in (1..num_cuts).rev() {
        best_frames[cut_idx - 1] = ptr[cut_idx][best_frames[cut_idx]];
    }

    // Parabolic sub-frame refinement
    let mut t_dp = Vec::with_capacity(num_cuts);
    for cut_idx in 0..num_cuts {
        let n_star = best_frames[cut_idx];
        let b = &b_scores[cut_idx];
        let delta = if n_star >= 1 && n_star + 1 < m_frames {
            let b_prev = b[n_star - 1];
            let b_cur = b[n_star];
            let b_next = b[n_star + 1];
            if b_cur > b_prev.max(b_next) {
                let denom = b_prev - 2.0 * b_cur + b_next;
                if denom.abs() > 1e-12 {
                    (0.5 * (b_prev - b_next) / denom).clamp(-0.35, 0.35)
                } else {
                    0.0
                }
            } else {
                0.0
            }
        } else {
            0.0
        };
        t_dp.push(xmin + ((n_star as f64) + delta) * dt);
    }

    // Confidence & piecewise saturated damping fusion
    let w_loc = ((0.060 / dt).round() as usize).max(6);
    let mut prom_sum = 0.0f64;
    for cut_idx in 0..num_cuts {
        let n_star = best_frames[cut_idx];
        let b = &b_scores[cut_idx];
        let lo = n_star.saturating_sub(w_loc);
        let hi = (n_star + w_loc).min(m_frames - 1);
        let med_loc = percentile_f64(&b[lo..=hi], 0.50);
        let prom = (b[n_star] - med_loc).max(0.0);
        prom_sum += (prom / 0.30).clamp(0.0, 1.0);
    }
    let q_prom = prom_sum / (num_cuts as f64);
    let q_snr = ((snr_eff - 8.0) / 12.0).clamp(0.0, 1.0).max(0.5 * max_p_speech);
    let confidence = (0.35 * q_snr + 0.65 * q_prom).clamp(0.0, 1.0);

    if confidence < 0.18 {
        return fallback_output(xmin, xmax, k, speech_span);
    }

    let gamma = ((confidence - 0.18) / 0.37).clamp(0.0, 1.0);
    let t_eq = equal_cuts(xmin, xmax, k);
    let cuts: Vec<f64> = t_dp
        .iter()
        .zip(t_eq.iter())
        .map(|(&dp_t, &eq_t)| gamma * dp_t + (1.0 - gamma) * eq_t)
        .collect();

    let cut_confidences: Vec<f64> = (0..num_cuts)
        .map(|cut_idx| {
            compute_single_cut_confidence(
                &b_scores[cut_idx],
                best_frames[cut_idx],
                dt,
                0.30,
                q_snr,
                gamma,
            )
        })
        .collect();

    let mut b_final = vec![0.0f64; m_frames];
    for b_curve in &b_scores {
        for m in 0..m_frames {
            if b_curve[m] > b_final[m] {
                b_final[m] = b_curve[m];
            }
        }
    }
    let candidate_peaks =
        extract_candidate_peaks_from_curve(&b_final, xmin, xmax, dt, n_vs, n_ve, &cuts);

    let _ = TAU;
    AcousticSplitOutput {
        cuts,
        confidence,
        fallback_to_equal: false,
        speech_span,
        cut_confidences,
        candidate_peaks,
    }
}

// =========================================================================
// Smart Acoustic Boundary Snap (TGrid-AcouSeg 1.0)
// =========================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum AcousticSnapKind {
    Phone,
    Syllable,
    None,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AcousticSnapPeak {
    pub time_sec: f64,
    pub strength: f32,
    pub kind: AcousticSnapKind,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AcousticSnapResult {
    pub found: bool,
    pub snapped_time_sec: f64,
    pub confidence: f32,
    pub kind: AcousticSnapKind,
}

/// Extract time-ordered, NMS-deduplicated acoustic boundary candidate peaks on `[xmin, xmax]`
/// using the provided `MicroSegNet` model.
pub fn extract_acoustic_snap_peaks_with_model(
    samples: &[f32],
    sample_rate: u32,
    samples_origin_sec: f64,
    xmin: f64,
    xmax: f64,
    model: &MicroSegNet,
) -> Vec<AcousticSnapPeak> {
    if samples.is_empty()
        || sample_rate < 4000
        || !samples_origin_sec.is_finite()
        || !xmin.is_finite()
        || !xmax.is_finite()
        || xmax <= xmin
    {
        return Vec::new();
    }

    let fs = sample_rate as f64;
    let pad_sec = 0.50f64;
    let s_lo = (((xmin - pad_sec - samples_origin_sec) * fs).floor() as isize)
        .clamp(0, samples.len() as isize) as usize;
    let s_hi = (((xmax + pad_sec - samples_origin_sec) * fs).ceil() as isize)
        .clamp(0, samples.len() as isize) as usize;
    if s_hi <= s_lo + 16 {
        return Vec::new();
    }

    let slice_origin_sec = samples_origin_sec + (s_lo as f64) / fs;
    let (nn_feats, post) = model.forward_pcm(&samples[s_lo..s_hi], sample_rate);
    if post.num_frames < 2 || nn_feats.num_frames == 0 {
        return Vec::new();
    }

    // Window-scoped energy, flux, voicing & speech statistics for silence/noise guardrails
    let mut win_e = Vec::new();
    let mut win_flux = Vec::new();
    let mut voicing_sum = 0.0f64;
    let mut voicing_cnt = 0usize;
    let mut max_p_speech = 0.0f64;

    for f in 0..nn_feats.num_frames.min(post.num_frames) {
        let t_f = slice_origin_sec + (f as f64) * 0.010 + 0.005;
        if t_f >= xmin - 0.15 && t_f <= xmax + 0.15 {
            win_e.push(nn_feats.e_tot_db[f]);
            win_flux.push(nn_feats.data[f * 32 + 28] as f64);
            voicing_sum += nn_feats.data[f * 32 + 31] as f64;
            voicing_cnt += 1;
            let p_sp = (post.vad_speech_10ms[f] as f64)
                .max(1.0 - (post.manner_probs[f * 8 + MANNER_SIL] as f64));
            if p_sp > max_p_speech {
                max_p_speech = p_sp;
            }
        }
    }
    if win_e.is_empty() {
        win_e.extend_from_slice(&nn_feats.e_tot_db);
        for f in 0..nn_feats.num_frames.min(post.num_frames) {
            win_flux.push(nn_feats.data[f * 32 + 28] as f64);
            voicing_sum += nn_feats.data[f * 32 + 31] as f64;
            voicing_cnt += 1;
            let p_sp = (post.vad_speech_10ms[f] as f64)
                .max(1.0 - (post.manner_probs[f * 8 + MANNER_SIL] as f64));
            if p_sp > max_p_speech {
                max_p_speech = p_sp;
            }
        }
    }

    let e_peak = percentile_f64(&win_e, 0.95);
    let e_floor = percentile_f64(&win_e, 0.05);
    let d_act = e_peak - e_floor;
    let flux_p98 = percentile_f64(&win_flux, 0.98);
    let flux_p50 = percentile_f64(&win_flux, 0.50);
    let mean_voicing = if voicing_cnt > 0 {
        voicing_sum / (voicing_cnt as f64)
    } else {
        0.0
    };

    // Guardrail 1: pure silence / near-zero signal
    if e_peak < -52.0 || max_p_speech < 0.22 {
        return Vec::new();
    }
    // Guardrail 2: stationary white noise with no speech contrast
    if d_act < 5.0 && mean_voicing < 0.12 && (flux_p98 - flux_p50) < 0.20 && max_p_speech < 0.65 {
        return Vec::new();
    }

    // Build 200 Hz combined boundary probability curve from 5 ms phone_bnd + 10 ms syl_bnd
    let n_sub = post.phone_bnd_5ms.len();
    if n_sub < 3 {
        return Vec::new();
    }
    let mut combined = vec![0.0f32; n_sub];
    for (s, slot) in combined.iter_mut().enumerate() {
        let t_rel = (s as f64) * 0.005 + 0.0025;
        let p_phone = post.phone_bnd_5ms[s];
        let p_syl = interp_100hz(&post.syl_bnd_10ms, t_rel) as f32;
        *slot = p_phone.max(p_syl * 1.05).min(1.0);
    }

    const PEAK_MIN_STRENGTH: f32 = 0.22;
    let mut raw_peaks: Vec<AcousticSnapPeak> = Vec::new();

    for s in 1..(n_sub - 1) {
        let y_cur = combined[s];
        if y_cur < PEAK_MIN_STRENGTH {
            continue;
        }
        let y_prev = combined[s - 1];
        let y_next = combined[s + 1];
        if y_cur < y_prev || y_cur < y_next || (y_cur == y_prev && y_cur == y_next) {
            continue;
        }

        // Local ±30 ms speech & energy activity check (preserves speech onsets/offsets, rejects pure silence)
        let f_center = (s / 2).min(post.num_frames - 1);
        let f_lo = f_center.saturating_sub(3);
        let f_hi = (f_center + 3).min(post.num_frames - 1);
        let mut local_max_e = -120.0f64;
        let mut local_max_speech = 0.0f32;
        for f in f_lo..=f_hi {
            if f < nn_feats.num_frames && nn_feats.e_tot_db[f] > local_max_e {
                local_max_e = nn_feats.e_tot_db[f];
            }
            let sp = post.vad_speech_10ms[f].max(1.0 - post.manner_probs[f * 8 + MANNER_SIL]);
            if sp > local_max_speech {
                local_max_speech = sp;
            }
        }
        if local_max_e < -50.0
            || local_max_speech < 0.25
            || (local_max_e < e_peak - 36.0 && local_max_speech < 0.42)
        {
            continue;
        }

        // 3-point parabolic sub-frame refinement
        let yp = y_prev as f64;
        let yc = y_cur as f64;
        let yn = y_next as f64;
        let denom = yp - 2.0 * yc + yn;
        let delta = if denom < -1e-7 {
            (0.5 * (yp - yn) / denom).clamp(-0.5, 0.5)
        } else {
            0.0
        };
        let t_rel_ref = ((s as f64) + delta) * 0.005 + 0.0025;
        let t_abs = slice_origin_sec + t_rel_ref;
        if t_abs < xmin || t_abs > xmax {
            continue;
        }

        let p_syl_at = interp_100hz(&post.syl_bnd_10ms, t_rel_ref) as f32;
        let p_phone_at = interp_200hz(&post.phone_bnd_5ms, t_rel_ref) as f32;
        let kind = if p_syl_at >= 0.26 && p_syl_at >= 0.65 * p_phone_at {
            AcousticSnapKind::Syllable
        } else {
            AcousticSnapKind::Phone
        };
        let strength = p_phone_at.max(p_syl_at).max(y_cur).clamp(0.0, 1.0);

        raw_peaks.push(AcousticSnapPeak {
            time_sec: t_abs,
            strength,
            kind,
        });
    }

    if raw_peaks.is_empty() {
        return Vec::new();
    }

    // Greedy NMS deduplication: keep strongest peaks separated by >= 15 ms
    raw_peaks.sort_by(|a, b| {
        b.strength
            .total_cmp(&a.strength)
            .then_with(|| {
                let ka = matches!(a.kind, AcousticSnapKind::Syllable);
                let kb = matches!(b.kind, AcousticSnapKind::Syllable);
                kb.cmp(&ka)
            })
            .then_with(|| a.time_sec.total_cmp(&b.time_sec))
    });

    const MIN_PEAK_GAP_SEC: f64 = 0.015;
    let mut kept: Vec<AcousticSnapPeak> = Vec::with_capacity(raw_peaks.len());
    for cand in raw_peaks {
        if kept
            .iter()
            .all(|k| (k.time_sec - cand.time_sec).abs() >= MIN_PEAK_GAP_SEC)
        {
            kept.push(cand);
        }
    }

    kept.sort_by(|a, b| a.time_sec.total_cmp(&b.time_sec));
    kept
}

/// Extract acoustic boundary candidate peaks on `[xmin, xmax]` using the active `TGrid-Seg 2.0` model.
pub fn extract_acoustic_snap_peaks(
    samples: &[f32],
    sample_rate: u32,
    samples_origin_sec: f64,
    xmin: f64,
    xmax: f64,
) -> Vec<AcousticSnapPeak> {
    let model = crate::nn::active_seg2_net();
    extract_acoustic_snap_peaks_seg_v2(
        samples,
        sample_rate,
        samples_origin_sec,
        xmin,
        xmax,
        model.as_ref(),
    )
}

/// Snap a single boundary/point timestamp to the highest-scoring acoustic edge within `target_time_sec ± window_sec`.
pub fn snap_boundary_to_acoustic_edge_with_model(
    samples: &[f32],
    sample_rate: u32,
    samples_origin_sec: f64,
    target_time_sec: f64,
    window_sec: f64,
    model: &MicroSegNet,
) -> AcousticSnapResult {
    if !target_time_sec.is_finite() {
        return AcousticSnapResult {
            found: false,
            snapped_time_sec: 0.0,
            confidence: 0.0,
            kind: AcousticSnapKind::None,
        };
    }

    let win = if window_sec.is_finite() && window_sec > 0.0 {
        window_sec.clamp(0.005, 0.50)
    } else {
        0.045
    };
    let peaks = extract_acoustic_snap_peaks_with_model(
        samples,
        sample_rate,
        samples_origin_sec,
        target_time_sec - win,
        target_time_sec + win,
        model,
    );
    if peaks.is_empty() {
        return AcousticSnapResult {
            found: false,
            snapped_time_sec: target_time_sec,
            confidence: 0.0,
            kind: AcousticSnapKind::None,
        };
    }

    let sigma = (win * 0.65).max(0.012);
    let mut best_peak: Option<AcousticSnapPeak> = None;
    let mut best_score = f64::NEG_INFINITY;
    for peak in peaks {
        let dt = peak.time_sec - target_time_sec;
        let gauss = (-0.5 * (dt / sigma).powi(2)).exp();
        let kind_boost = if peak.kind == AcousticSnapKind::Syllable {
            1.06
        } else {
            1.0
        };
        let score = (peak.strength as f64) * gauss * kind_boost;
        if score > best_score {
            best_score = score;
            best_peak = Some(peak);
        }
    }

    if let Some(peak) = best_peak {
        AcousticSnapResult {
            found: true,
            snapped_time_sec: peak.time_sec,
            confidence: peak.strength,
            kind: peak.kind,
        }
    } else {
        AcousticSnapResult {
            found: false,
            snapped_time_sec: target_time_sec,
            confidence: 0.0,
            kind: AcousticSnapKind::None,
        }
    }
}

/// Snap a single boundary/point timestamp using the active `TGrid-Seg 2.0` model.
pub fn snap_boundary_to_acoustic_edge(
    samples: &[f32],
    sample_rate: u32,
    samples_origin_sec: f64,
    target_time_sec: f64,
    window_sec: f64,
) -> AcousticSnapResult {
    let model = crate::nn::active_seg2_net();
    snap_boundary_to_acoustic_edge_seg_v2(
        samples,
        sample_rate,
        samples_origin_sec,
        target_time_sec,
        window_sec,
        model.as_ref(),
    )
}

// =========================================================================
// TGrid-Seg 2.0 Hybrid Decoder & Smart Acoustic Snap (48-dim + 5-dim Attrs)
// =========================================================================

#[inline]
fn interp_attr(attrs: &[f32], num_frames: usize, t_rel_sec: f64, dim: usize) -> f64 {
    if num_frames == 0 || dim >= SEG_V2_ATTR_DIM {
        return 0.0;
    }
    let pos = ((t_rel_sec - 0.005) * 100.0).clamp(0.0, (num_frames - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(num_frames - 1);
    let frac = pos - (lo as f64);
    let a = attrs[lo * SEG_V2_ATTR_DIM + dim] as f64;
    let b = attrs[hi * SEG_V2_ATTR_DIM + dim] as f64;
    a * (1.0 - frac) + b * frac
}

/// Compute 5-dim cross-lingual articulatory change-rate curve `|Δ(voicing, frication, occlusion, nasality, sonority)|`
/// across `±delta_d` frames, normalized to `[0.0, 1.0]`.
fn compute_articulatory_delta_curve(p_attr: &[[f64; SEG_V2_ATTR_DIM]], delta_d: usize) -> Vec<f64> {
    const W: [f64; SEG_V2_ATTR_DIM] = [1.0, 1.0, 1.1, 0.9, 1.2];
    const NORM: f64 = 2.2;
    let n = p_attr.len();
    let mut out = vec![0.0f64; n];
    if n == 0 {
        return out;
    }
    let d = delta_d.max(1);
    for m in 0..n {
        let lo = m.saturating_sub(d);
        let hi = (m + d).min(n - 1);
        let mut s = 0.0f64;
        for a in 0..SEG_V2_ATTR_DIM {
            s += W[a] * (p_attr[hi][a] - p_attr[lo][a]).abs();
        }
        out[m] = (s / NORM).clamp(0.0, 1.0);
    }
    out
}

#[derive(Debug, Clone, Copy)]
struct DetectedPause {
    p_s: usize,
    #[allow(dead_code)]
    p_e: usize,
    m_resume: usize,
    pause_dur: f64,
}

#[derive(Debug, Clone, Copy)]
struct SegmentAnchor {
    cut_index: usize,
    time_sec: f64,
    frame_idx: usize,
    left_dp_ve: usize,
    is_pinned: bool,
}

fn refine_frame_parabolic(b: &[f64], n_star: usize, xmin: f64, dt: f64) -> f64 {
    let m_frames = b.len();
    let delta = if n_star >= 1 && n_star + 1 < m_frames {
        let b_prev = b[n_star - 1];
        let b_cur = b[n_star];
        let b_next = b[n_star + 1];
        if b_cur > b_prev.max(b_next) {
            let denom = b_prev - 2.0 * b_cur + b_next;
            if denom.abs() > 1e-12 {
                (0.5 * (b_prev - b_next) / denom).clamp(-0.35, 0.35)
            } else {
                0.0
            }
        } else {
            0.0
        }
    } else {
        0.0
    };
    xmin + ((n_star as f64) + delta) * dt
}

fn match_pause_anchors(
    pause_after_indices: &[usize],
    detected_pauses: &[DetectedPause],
    probs: &[f64],
    c_pref: &[f64],
    n_vs: usize,
    n_ve: usize,
    c_tot: f64,
    k: usize,
) -> Vec<(usize, DetectedPause)> {
    if k <= 1 || pause_after_indices.is_empty() || detected_pauses.is_empty() {
        return Vec::new();
    }
    let mut pause_cuts: Vec<usize> = pause_after_indices
        .iter()
        .copied()
        .filter(|&idx| idx < k - 1)
        .collect();
    if pause_cuts.is_empty() {
        return Vec::new();
    }
    pause_cuts.sort_unstable();
    pause_cuts.dedup();

    let m = pause_cuts.len();
    let p = detected_pauses.len();
    if m > 32 || p > 64 {
        return Vec::new();
    }

    let mut cum_p = Vec::with_capacity(m);
    for &cut_idx in &pause_cuts {
        let sum_p: f64 = probs[..=cut_idx].iter().sum();
        cum_p.push(sum_p);
    }
    let c_base = c_pref[n_vs];
    let pause_fracs: Vec<f64> = detected_pauses
        .iter()
        .map(|dp| ((c_pref[dp.m_resume] - c_base) / c_tot.max(1e-6)).clamp(0.0, 1.0))
        .collect();

    const MAX_DEV_EXACT: f64 = 0.25;
    const MAX_DEV_PARTIAL: f64 = 0.22;
    const MIN_MARGIN_PARTIAL: f64 = 0.06;

    let mut matched: Vec<(usize, DetectedPause)> = Vec::new();

    if p == m {
        let all_ok = (0..m).all(|i| (pause_fracs[i] - cum_p[i]).abs() <= MAX_DEV_EXACT);
        if !all_ok {
            return Vec::new();
        }
        for i in 0..m {
            matched.push((pause_cuts[i], detected_pauses[i]));
        }
    } else if p > m {
        // Optimal strictly-increasing assignment of all `m` pause_cuts to `m` of `p` detected pauses
        let mut dp_tab = vec![vec![f64::NEG_INFINITY; p]; m];
        let mut ptr_tab = vec![vec![0usize; p]; m];
        for j in 0..p {
            let dev = (pause_fracs[j] - cum_p[0]).abs();
            if dev <= MAX_DEV_EXACT {
                dp_tab[0][j] = detected_pauses[j].pause_dur.min(1.0) - 1.2 * dev;
            }
        }
        for i in 1..m {
            for j in i..p {
                let dev = (pause_fracs[j] - cum_p[i]).abs();
                if dev > MAX_DEV_EXACT {
                    continue;
                }
                let pair_score = detected_pauses[j].pause_dur.min(1.0) - 1.2 * dev;
                let mut best_prev = f64::NEG_INFINITY;
                let mut best_pj = 0usize;
                for pj in (i - 1)..j {
                    if dp_tab[i - 1][pj] > best_prev {
                        best_prev = dp_tab[i - 1][pj];
                        best_pj = pj;
                    }
                }
                if best_prev.is_finite() {
                    dp_tab[i][j] = best_prev + pair_score;
                    ptr_tab[i][j] = best_pj;
                }
            }
        }
        let mut best_last = f64::NEG_INFINITY;
        let mut best_j = 0usize;
        for j in (m - 1)..p {
            if dp_tab[m - 1][j] > best_last {
                best_last = dp_tab[m - 1][j];
                best_j = j;
            }
        }
        if !best_last.is_finite() {
            return Vec::new();
        }
        let mut chosen = vec![0usize; m];
        chosen[m - 1] = best_j;
        for i in (1..m).rev() {
            chosen[i - 1] = ptr_tab[i][chosen[i]];
        }
        for i in 0..m {
            matched.push((pause_cuts[i], detected_pauses[chosen[i]]));
        }
    } else {
        // Fewer detected pauses than punctuation marks: match each detected pause unambiguously
        let mut last_cut_pos: Option<usize> = None;
        for j in 0..p {
            let mut best_i: Option<usize> = None;
            let mut d1 = f64::INFINITY;
            let mut d2 = f64::INFINITY;
            for i in 0..m {
                let d = (pause_fracs[j] - cum_p[i]).abs();
                if d < d1 {
                    d2 = d1;
                    d1 = d;
                    best_i = Some(i);
                } else if d < d2 {
                    d2 = d;
                }
            }
            if let Some(bi) = best_i {
                let strictly_after = last_cut_pos.map(|prev| bi > prev).unwrap_or(true);
                if strictly_after && d1 <= MAX_DEV_PARTIAL && (d2 - d1) >= MIN_MARGIN_PARTIAL {
                    matched.push((pause_cuts[bi], detected_pauses[j]));
                    last_cut_pos = Some(bi);
                }
            }
        }
    }

    if matched.is_empty() {
        return Vec::new();
    }

    // Verify every resulting sub-segment has enough frame headroom for its segment count
    let mut seg_start = 0usize;
    let mut prev_f = n_vs;
    for &(cut_idx, dp) in &matched {
        let seg_end = cut_idx + 1;
        let sub_k = seg_end - seg_start;
        if dp.m_resume <= prev_f || (dp.m_resume - prev_f) < sub_k {
            return Vec::new();
        }
        seg_start = seg_end;
        prev_f = dp.m_resume;
    }
    let tail_k = k - seg_start;
    if n_ve <= prev_f || (n_ve - prev_f) < tail_k {
        return Vec::new();
    }

    matched
}

/// Computes either exact hard corridors (when `nuclei.len() == sub_k`) or fault-tolerant soft
/// boundary adjustments (valley bonus between adjacent high-confidence nuclei + anti-split penalty
/// within ±15 ms of high-confidence isolated nucleus centers when `0 < |nuclei.len() - sub_k| <= 2`).
#[allow(clippy::too_many_arguments)]
fn compute_syllable_nuclei_guidance(
    nuc_smooth: &[f64],
    e_smooth: &[f64],
    b_base: &[f64],
    e_floor: f64,
    d_act: f64,
    sub_vs: usize,
    sub_ve: usize,
    sub_k: usize,
    dt: f64,
) -> (Option<Vec<(usize, usize)>>, Option<Vec<f64>>) {
    if sub_k <= 1 || sub_ve <= sub_vs + 2 {
        return (None, None);
    }
    let nuclei = extract_hybrid_nuclei(nuc_smooth, sub_vs, sub_ve, dt);
    if nuclei.len() == sub_k {
        let mut corrs = Vec::with_capacity(sub_k - 1);
        for idx in 0..(sub_k - 1) {
            let lo = (nuclei[idx] + 2).min(sub_ve.saturating_sub(1));
            let hi = nuclei[idx + 1].saturating_sub(2).max(sub_vs + 1);
            corrs.push((lo, hi));
        }
        return (Some(corrs), None);
    }

    if nuclei.len() >= 2 && nuclei.len().abs_diff(sub_k) <= 2 {
        let m_frames = nuc_smooth.len();
        let mut soft_adj = vec![0.0f64; m_frames];
        let spread = ((0.015 / dt).round() as usize).max(1);
        let e_span = d_act.max(12.0);

        // 1) Gentle boundary bonus at the energy/sonority valley between adjacent high-confidence nuclei
        for pair in nuclei.windows(2) {
            let n_l = pair[0];
            let n_r = pair[1];
            if nuc_smooth[n_l] < 0.45 || nuc_smooth[n_r] < 0.45 || n_r <= n_l + 2 {
                continue;
            }
            let mut best_v = n_l + 1;
            let mut best_val = f64::INFINITY;
            for m in (n_l + 1)..n_r {
                let e_norm = ((e_smooth[m] - e_floor) / e_span).clamp(0.0, 1.0);
                let combined = 0.65 * nuc_smooth[m] + 0.35 * e_norm;
                if combined < best_val {
                    best_val = combined;
                    best_v = m;
                }
            }
            let dip = nuc_smooth[n_l].min(nuc_smooth[n_r]) - nuc_smooth[best_v];
            if dip >= 0.12 {
                let peak_bonus = 0.14 * (dip / 0.45).clamp(0.35, 1.0);
                let lo = best_v.saturating_sub(spread).max(sub_vs);
                let hi = (best_v + spread).min(sub_ve);
                for (m, slot) in soft_adj.iter_mut().enumerate().take(hi + 1).skip(lo) {
                    let w = 1.0 - (m.abs_diff(best_v) as f64) / ((spread + 1) as f64);
                    *slot = (*slot).max(peak_bonus * w);
                }
            }
        }

        // 2) Gentle anti-split penalty within ±15 ms of high-confidence isolated nucleus centers
        for &n in &nuclei {
            if nuc_smooth[n] >= 0.55 && (nuc_smooth[n] - b_base[n]) >= 0.15 {
                let peak_pen = 0.14 * ((nuc_smooth[n] - 0.45) / 0.45).clamp(0.30, 1.0);
                let lo = n.saturating_sub(spread).max(sub_vs);
                let hi = (n + spread).min(sub_ve);
                for (m, slot) in soft_adj.iter_mut().enumerate().take(hi + 1).skip(lo) {
                    let w = 1.0 - (m.abs_diff(n) as f64) / ((spread + 1) as f64);
                    *slot -= peak_pen * w;
                }
            }
        }

        return (None, Some(soft_adj));
    }

    (None, None)
}

/// Hybrid Neuro-Symbolic Acoustic Split using the currently active `SegNetV2` from `ModelRegistry`.
pub fn align_split_boundaries_active(input: &AcousticSplitInput<'_>) -> AcousticSplitOutput {
    let model = crate::nn::active_seg2_net();
    align_split_boundaries_seg_v2(input, model.as_ref())
}

/// Hybrid Neuro-Symbolic Acoustic Split powered by `TGrid-Seg 2.0`.
/// Fuses 5 ms `phone_bnd_5ms`, 10 ms `syl_bnd_10ms`, 8-class manner posteriors,
/// 5-dim cross-lingual articulatory transition velocity `|Δ(voicing, frication, occlusion, nasality, sonority)|`,
/// and physical 5 ms DSP edges inside Constrained Semi-Markov Viterbi DP.
pub fn align_split_boundaries_seg_v2(
    input: &AcousticSplitInput<'_>,
    model: &SegNetV2,
) -> AcousticSplitOutput {
    let k = input.duration_weights.len();
    let xmin = input.xmin;
    let xmax = input.xmax;
    let dur = xmax - xmin;
    let default_span = if xmin.is_finite() && xmax.is_finite() && xmax > xmin {
        (xmin, xmax)
    } else {
        (xmin, xmin)
    };

    if k <= 1 {
        return fallback_output(xmin, xmax, k, default_span);
    }
    if !xmin.is_finite()
        || !xmax.is_finite()
        || !input.samples_origin_sec.is_finite()
        || dur <= 0.0
        || input.sample_rate < 4000
        || input.samples.is_empty()
        || input.granularity == SplitGranularity::ToneSplit
    {
        return fallback_output_with_pins(xmin, xmax, k, default_span, input.pinned_cuts);
    }
    let min_dur = (0.040_f64).max(0.015 * (k as f64));
    if dur + 1e-9 < min_dur || dur > 25.0 {
        return fallback_output_with_pins(xmin, xmax, k, default_span, input.pinned_cuts);
    }

    let mut w_clean = Vec::with_capacity(k);
    let mut w_sum = 0.0f64;
    for &w in input.duration_weights {
        let wc = if w.is_finite() && w > 0.0 {
            w.clamp(0.15, 6.0)
        } else {
            1.0
        };
        w_clean.push(wc);
        w_sum += wc;
    }
    let probs: Vec<f64> = w_clean.iter().map(|&w| w / w_sum).collect();
    let mut classes = Vec::with_capacity(k);
    for idx in 0..k {
        classes.push(
            input
                .acoustic_classes
                .get(idx)
                .copied()
                .unwrap_or(AcousticClass::Other),
        );
    }

    // Pad ±0.65s around [xmin, xmax] to match SegNetV2's 1.3s receptive field cleanly.
    // Forward inference runs strictly ONCE even when pinned_cuts / pause_after_indices split DP into sub-segments.
    let fs = input.sample_rate as f64;
    let pad_sec = 0.65f64;
    let slice_start_idx = (((xmin - pad_sec - input.samples_origin_sec) * fs).floor() as isize)
        .clamp(0, input.samples.len() as isize) as usize;
    let slice_end_idx = (((xmax + pad_sec - input.samples_origin_sec) * fs).ceil() as isize)
        .clamp(0, input.samples.len() as isize) as usize;
    if slice_end_idx <= slice_start_idx + 16 {
        return fallback_output_with_pins(xmin, xmax, k, default_span, input.pinned_cuts);
    }
    let slice_origin_sec = input.samples_origin_sec + (slice_start_idx as f64) / fs;
    let (nn_feats, post): (_, SegV2Posteriors) =
        model.forward_pcm(&input.samples[slice_start_idx..slice_end_idx], input.sample_rate, None);
    if post.num_frames == 0 || nn_feats.num_frames == 0 {
        return fallback_output_with_pins(xmin, xmax, k, default_span, input.pinned_cuts);
    }

    let dt_nom = if dur <= 8.0 { 0.005 } else { 0.010 };
    let m_frames = (k + 2).max((dur / dt_nom).round() as usize + 1);
    let dt = dur / ((m_frames - 1) as f64);
    let frame_times: Vec<f64> = (0..m_frames).map(|m| xmin + (m as f64) * dt).collect();

    let mut e_act = vec![-100.0f64; m_frames];
    let mut p_speech = vec![0.0f64; m_frames];
    let mut p_syl_bnd = vec![0.0f64; m_frames];
    let mut p_phone_bnd = vec![0.0f64; m_frames];
    let mut p_manner = vec![[0.0f64; 8]; m_frames];
    let mut p_attr = vec![[0.0f64; SEG_V2_ATTR_DIM]; m_frames];
    let mut feat_mel_flux = vec![0.0f64; m_frames];
    let mut mel_grid = vec![[0.0f64; 32]; m_frames];

    for (m, &t) in frame_times.iter().enumerate() {
        let t_rel = t - slice_origin_sec;
        let pos100 = ((t_rel - 0.005) * 100.0).clamp(0.0, (nn_feats.num_frames - 1) as f64);
        let lo = pos100.floor() as usize;
        let hi = (lo + 1).min(nn_feats.num_frames - 1);
        let frac = pos100 - (lo as f64);
        e_act[m] = nn_feats.e_tot_db[lo] * (1.0 - frac) + nn_feats.e_tot_db[hi] * frac;
        let flux_lo = nn_feats.data[lo * FEATURE_DIM_V2 + 42] as f64;
        let flux_hi = nn_feats.data[hi * FEATURE_DIM_V2 + 42] as f64;
        feat_mel_flux[m] = flux_lo * (1.0 - frac) + flux_hi * frac;

        for b in 0..32 {
            let v0 = nn_feats.data[lo * FEATURE_DIM_V2 + b] as f64;
            let v1 = nn_feats.data[hi * FEATURE_DIM_V2 + b] as f64;
            mel_grid[m][b] = v0 * (1.0 - frac) + v1 * frac;
        }

        p_syl_bnd[m] = interp_100hz(&post.syl_bnd_10ms, t_rel);
        p_phone_bnd[m] = interp_200hz(&post.phone_bnd_5ms, t_rel);
        for c in 0..8 {
            p_manner[m][c] = interp_manner(&post.manner_probs, post.num_frames, t_rel, c);
        }
        for a in 0..SEG_V2_ATTR_DIM {
            p_attr[m][a] = interp_attr(&post.articulatory_attrs, post.num_frames, t_rel, a);
        }
        p_speech[m] = (1.0 - p_manner[m][MANNER_SIL]).clamp(0.0, 1.0);
    }

    // Physical DSP SNR / energy contrast guardrails (white-noise & digital-silence safe)
    let e_peak = percentile_f64(&e_act, 0.95);
    let e_floor = percentile_f64(&e_act, 0.05);
    let d_act = e_peak - e_floor;
    let flux_p98 = percentile_f64(&feat_mel_flux, 0.98);
    let flux_p50 = percentile_f64(&feat_mel_flux, 0.50);
    let snr_eff = d_act.max(20.0 * (flux_p98 - flux_p50));
    let max_p_speech = p_speech.iter().copied().fold(0.0f64, f64::max);

    if e_peak < -55.0 || (snr_eff < 8.0 && max_p_speech < 0.70) {
        return fallback_output_with_pins(xmin, xmax, k, (xmin, xmax), input.pinned_cuts);
    }

    let mean_voicing = {
        let mut s = 0.0f64;
        for f in 0..nn_feats.num_frames {
            s += nn_feats.data[f * FEATURE_DIM_V2 + 45] as f64;
        }
        s / (nn_feats.num_frames as f64)
    };
    if d_act < 5.0 && mean_voicing < 0.12 && (flux_p98 - flux_p50) < 0.20 {
        return fallback_output_with_pins(xmin, xmax, k, (xmin, xmax), input.pinned_cuts);
    }

    let is_branch_b = match input.granularity {
        SplitGranularity::OnsetRime | SplitGranularity::Phone => true,
        SplitGranularity::Syllable | SplitGranularity::Word => false,
        SplitGranularity::Delimiter => {
            let has_subsyllable = classes.iter().any(|c| {
                matches!(
                    c,
                    AcousticClass::VoicelessObs
                        | AcousticClass::VoicedObs
                        | AcousticClass::NasalLiquid
                        | AcousticClass::Vowel
                )
            });
            has_subsyllable && (dur / (k as f64)) < 0.18
        }
        SplitGranularity::ToneSplit => unreachable!(),
    };

    let theta_sil = if d_act >= 12.0 {
        (e_floor + 5.0).max(e_peak - 28.0)
    } else {
        e_peak - 28.0
    };
    let mut act_score = vec![0.0f64; m_frames];
    for m in 0..m_frames {
        let dsp_prob = sigmoid_f64((e_act[m] - theta_sil) / 3.0);
        act_score[m] = 0.65 * p_speech[m] + 0.35 * dsp_prob;
    }

    let (n_vs, n_ve) = if (is_branch_b && dur < 1.2)
        || (d_act < 10.0 && act_score.iter().all(|&a| a > 0.30))
    {
        (0, m_frames - 1)
    } else {
        let active: Vec<bool> = act_score
            .iter()
            .enumerate()
            .map(|(m, &a)| a >= 0.36 || e_act[m] > theta_sil + 2.0)
            .collect();
        let first_a = active.iter().position(|&a| a);
        let last_a = active.iter().rposition(|&a| a);
        match (first_a, last_a) {
            (Some(mf), Some(ml)) => {
                let lead_pad = (0.010 / dt).round() as usize;
                let trail_pad = (0.015 / dt).round() as usize;
                let vs = if (mf as f64) * dt > 0.060 {
                    mf.saturating_sub(lead_pad)
                } else {
                    0
                };
                let ve = if ((m_frames - 1 - ml) as f64) * dt > 0.060 {
                    (ml + trail_pad).min(m_frames - 1)
                } else {
                    m_frames - 1
                };
                let min_eff = (k + 2).max((0.060 / dt).round() as usize);
                if ve <= vs || (ve - vs) < min_eff {
                    (0, m_frames - 1)
                } else {
                    (vs, ve)
                }
            }
            _ => (0, m_frames - 1),
        }
    };
    let speech_span = (frame_times[n_vs], frame_times[n_ve]);
    let n_eff = n_ve - n_vs;

    // Mid-utterance pause vs stop closure discrimination (also records non-stop pauses for firewall)
    let mut psi = vec![1.0f64; m_frames];
    let mut c_pause_end = vec![0.0f64; m_frames];
    let mut detected_pauses: Vec<DetectedPause> = Vec::new();
    {
        let mut m = n_vs + 1;
        while m < n_ve {
            if act_score[m] < 0.36 || e_act[m] <= theta_sil {
                let p_s = m;
                while m < n_ve && (act_score[m] < 0.36 || e_act[m] <= theta_sil) {
                    m += 1;
                }
                let p_e = m;
                let pause_dur = ((p_e - p_s) as f64) * dt;
                let mean_stop_cl: f64 = p_manner[p_s..p_e]
                    .iter()
                    .map(|v| v[MANNER_STOP_CL])
                    .sum::<f64>()
                    / ((p_e - p_s).max(1) as f64);
                let mean_sil: f64 = p_manner[p_s..p_e]
                    .iter()
                    .map(|v| v[MANNER_SIL])
                    .sum::<f64>()
                    / ((p_e - p_s).max(1) as f64);

                let is_stop_closure = pause_dur < 0.180 && mean_stop_cl > 0.38;
                if !is_stop_closure
                    && pause_dur >= 0.140
                    && (mean_sil > 0.45 || e_act[p_s] <= theta_sil)
                {
                    let m_resume = p_e.saturating_sub(1).max(p_s + 1);
                    c_pause_end[m_resume] = 1.0;
                    if m_resume > 0 {
                        c_pause_end[m_resume - 1] = c_pause_end[m_resume - 1].max(0.5);
                    }
                    if m_resume + 1 < m_frames {
                        c_pause_end[m_resume + 1] = c_pause_end[m_resume + 1].max(0.5);
                    }
                    for slot in &mut psi[p_s..m_resume] {
                        *slot = 0.08;
                    }
                    detected_pauses.push(DetectedPause {
                        p_s,
                        p_e,
                        m_resume,
                        pause_dur,
                    });
                }
            } else {
                m += 1;
            }
        }
    }

    let mut c_pref = vec![0.0f64; m_frames];
    for m in 1..m_frames {
        c_pref[m] = c_pref[m - 1] + psi[m - 1];
    }
    let c_tot = (c_pref[n_ve] - c_pref[n_vs]).max(1e-6);

    // 32-band STM on DP grid
    let half_i = ((0.015 / dt).round() as isize).max(2);
    let d_norm: f64 = (1..=half_i).map(|i| 2.0 * ((i * i) as f64)).sum();
    let mut stm = vec![0.0f64; m_frames];
    for m in 0..m_frames {
        let mut sq_sum = 0.0f64;
        for b in 0..32 {
            let mut num = 0.0f64;
            for i in -half_i..=half_i {
                let idx = (m as isize + i).clamp(0, (m_frames - 1) as isize) as usize;
                num += (i as f64) * mel_grid[idx][b];
            }
            let slope = num / d_norm;
            sq_sum += slope * slope;
        }
        stm[m] = (sq_sum / 32.0).sqrt();
    }
    let stm_p20 = percentile_f64(&stm[n_vs..=n_ve], 0.20);
    let stm_p95 = percentile_f64(&stm[n_vs..=n_ve], 0.95);
    let stm_denom = (stm_p95 - stm_p20).max(0.03);
    let stm_hat: Vec<f64> = stm
        .iter()
        .map(|&v| ((v - stm_p20) / stm_denom).clamp(0.0, 1.0))
        .collect();

    let smooth_hw = ((0.015 / dt).round() as usize).max(1);
    let e_smooth = triangular_smooth(&e_act, smooth_hw);
    let ws = ((0.110 / dt).round() as usize).max(1);
    let mut b_dsp = vec![0.0f64; m_frames];
    for m in 0..m_frames {
        let lo = m.saturating_sub(ws);
        let hi = (m + ws).min(m_frames - 1);
        let s_l = e_smooth[lo..=m].iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let s_r = e_smooth[m..=hi].iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let d_dip = ((s_l.min(s_r) - e_smooth[m]) / 14.0).clamp(0.0, 1.0);
        b_dsp[m] = (0.45 * d_dip + 0.55 * stm_hat[m]).clamp(0.0, 1.0);
    }

    let delta_d = ((0.010 / dt).round() as usize).max(1);
    let attr_delta = compute_articulatory_delta_curve(&p_attr, delta_d);

    let mut b_scores: Vec<Vec<f64>> = Vec::with_capacity(k - 1);
    let mut nuc_smooth_opt: Option<Vec<f64>> = None;
    let mut log_post_pref: Option<Vec<Vec<f64>>> = None;

    if !is_branch_b {
        // Branch A: Syllable / Word (dialect-universal sonority + vowel/nasal nuclei!)
        if input.granularity == SplitGranularity::Syllable {
            let raw_nuc: Vec<f64> = (0..m_frames)
                .map(|m| {
                    let manner_nuc = (p_manner[m][MANNER_VOWEL] + 0.55 * p_manner[m][MANNER_NASAL])
                        .clamp(0.0, 1.0);
                    let sonority = p_attr[m][4];
                    (0.55 * manner_nuc + 0.45 * sonority).clamp(0.0, 1.0)
                })
                .collect();
            nuc_smooth_opt = Some(triangular_smooth(&raw_nuc, smooth_hw));
        }

        let mut b_syl = vec![0.0f64; m_frames];
        for m in 0..m_frames {
            let nn_bnd = p_syl_bnd[m].max(0.35 * p_phone_bnd[m]);
            let fused = 0.66 * nn_bnd + 0.14 * attr_delta[m] + 0.20 * b_dsp[m].max(c_pause_end[m]);
            b_syl[m] = fused.max(0.85 * c_pause_end[m]).clamp(0.0, 1.0);
        }
        for _ in 0..(k - 1) {
            b_scores.push(b_syl.clone());
        }
    } else {
        // Branch B: Onset-Rime / Phone level — 5 ms neural + 5-dim articulatory velocity + 5 ms DSP
        let dsp5 = crate::acoustic_split::compute_native_5ms_branch_b_dsp(
            input,
            &frame_times,
            dt,
            n_vs,
            n_ve,
            &classes,
        );
        let d_vot_lo = ((0.010 / dt).round() as usize).max(1);
        let d_vot_hi = ((0.020 / dt).round() as usize).max(d_vot_lo + 1);
        let d_look_lo = ((0.025 / dt).round() as usize).max(d_vot_hi);
        let d_look_cap_max = ((0.085 / dt).round() as usize).max(d_look_lo + 2);
        let d_look_cap_min = ((0.045 / dt).round() as usize).max(d_look_lo + 1);

        for cut_idx in 0..(k - 1) {
            let c_l = classes[cut_idx];
            let c_r = classes[cut_idx + 1];
            let is_vl_to_vowel =
                c_l == AcousticClass::VoicelessObs && c_r == AcousticClass::Vowel;
            let mu_r_frames = (probs[cut_idx + 1] * (n_eff as f64) * 1.10).round() as usize;
            let d_look_hi = mu_r_frames.clamp(d_look_cap_min, d_look_cap_max);
            let mut b_curve = vec![0.0f64; m_frames];
            for m in 0..m_frames {
                let m_prev = m.saturating_sub(delta_d);
                let m_next = (m + delta_d).min(m_frames - 1);
                let pl_before = class_posterior(&p_manner[m_prev], c_l);
                let pr_after = class_posterior(&p_manner[m_next], c_r);
                let pl_after = class_posterior(&p_manner[m_next], c_l);
                let pr_before = class_posterior(&p_manner[m_prev], c_r);
                let trans_gain = ((pl_before - pl_after) * 0.5 + (pr_after - pr_before) * 0.5)
                    .clamp(0.0, 1.0);

                let b_dsp_cls = dsp5.scores[cut_idx][m];

                let (vot_gate, vot_bonus) = if is_vl_to_vowel {
                    let r_lo = (m + d_vot_lo).min(m_frames - 1);
                    let r_hi = (m + d_vot_hi).min(m_frames - 1);
                    let r_cnt = (r_hi - r_lo + 1) as f64;
                    let mut r_v = 0.0f64;
                    let mut r_el = 0.0f64;
                    let mut r_tilt = 0.0f64;
                    for j in r_lo..=r_hi {
                        r_v += dsp5.voicing[j];
                        r_el += dsp5.e_low_c[j];
                        r_tilt += dsp5.h_tilt[j];
                    }
                    r_v /= r_cnt;
                    r_el /= r_cnt;
                    r_tilt /= r_cnt;

                    let f_lo = (m + d_look_lo).min(n_ve);
                    let f_hi = (m + d_look_hi).min(n_ve);
                    let mut f_v_max = 0.0f64;
                    let mut f_el_max = f64::NEG_INFINITY;
                    if f_lo <= f_hi {
                        for j in f_lo..=f_hi {
                            if dsp5.voicing[j] > f_v_max {
                                f_v_max = dsp5.voicing[j];
                            }
                            if dsp5.e_low_c[j] > f_el_max {
                                f_el_max = dsp5.e_low_c[j];
                            }
                        }
                    }

                    let r_unvoiced = 1.0 - ((r_v - 0.10) / 0.22).clamp(0.0, 1.0);
                    let local_low_jump = if f_el_max.is_finite() {
                        ((f_el_max - r_el - 11.0) / 10.0).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let r_high_tilt = ((r_tilt + 1.5) / 7.5).clamp(0.0, 1.0);
                    let future_voiced = ((f_v_max - 0.50) / 0.25).clamp(0.0, 1.0);
                    let r_aspiration_spec = r_high_tilt.max(0.85 * local_low_jump);

                    let still_aspiration =
                        (r_unvoiced * r_aspiration_spec * future_voiced).clamp(0.0, 1.0);
                    let gate = (1.0 - 0.65 * still_aspiration).clamp(0.35, 1.0);

                    let m_l1 = m.saturating_sub(1);
                    let m_r1 = (m + 1).min(m_frames - 1);
                    let nn_vot = 0.15
                        * (p_manner[m_l1][MANNER_BURST_ASP] + p_manner[m_l1][MANNER_FRIC_VL])
                        * p_manner[m_r1][MANNER_VOWEL];
                    (gate, nn_vot * gate)
                } else {
                    (1.0, 0.0)
                };

                b_curve[m] = ((0.48 * p_phone_bnd[m] + 0.14 * attr_delta[m] + 0.12 * trans_gain)
                    * vot_gate
                    + 0.26 * b_dsp_cls
                    + vot_bonus)
                    .clamp(0.0, 1.0);
            }
            b_scores.push(b_curve);
        }

        let mut prefs = Vec::with_capacity(k);
        for seg_idx in 0..k {
            let cls = classes[seg_idx];
            let mut pref = vec![0.0f64; m_frames + 1];
            for m in 0..m_frames {
                let p = class_posterior(&p_manner[m], cls);
                pref[m + 1] = pref[m] + p.ln();
            }
            prefs.push(pref);
        }
        log_post_pref = Some(prefs);
    }

    // Build combined boundary curve b_final for unselected candidate peak extraction
    let mut b_final = vec![0.0f64; m_frames];
    for b_curve in &b_scores {
        for m in 0..m_frames {
            if b_curve[m] > b_final[m] {
                b_final[m] = b_curve[m];
            }
        }
    }

    let q_snr = ((snr_eff - 8.0) / 12.0).clamp(0.0, 1.0).max(0.5 * max_p_speech);
    let num_cuts = k - 1;

    // Reusable sub-segment Semi-Markov Viterbi DP (reuses the single NN forward pass above).
    let solve_seg_v2_sub = |seg_start: usize,
                            seg_end: usize,
                            sub_vs: usize,
                            sub_ve: usize,
                            sub_xmin: f64,
                            sub_xmax: f64|
     -> Option<(Vec<f64>, Vec<f64>, f64)> {
        let sub_k = seg_end - seg_start;
        if sub_k <= 1 {
            return Some((Vec::new(), Vec::new(), 1.0));
        }
        let sub_num_cuts = sub_k - 1;
        if sub_ve <= sub_vs || (sub_ve - sub_vs) < sub_k {
            return None;
        }

        let sub_n_eff = sub_ve - sub_vs;
        let sub_w_sum: f64 = w_clean[seg_start..seg_end].iter().sum::<f64>().max(1e-6);
        let sub_probs: Vec<f64> = w_clean[seg_start..seg_end]
            .iter()
            .map(|&w| w / sub_w_sum)
            .collect();
        let sub_c_base = c_pref[sub_vs];
        let sub_c_tot = (c_pref[sub_ve] - sub_c_base).max(1e-6);

        let (nuclei_corridors, nuc_soft_adj) = if let Some(ref nuc_smooth) = nuc_smooth_opt {
            compute_syllable_nuclei_guidance(
                nuc_smooth,
                &e_smooth,
                &b_scores[seg_start],
                e_floor,
                d_act,
                sub_vs,
                sub_ve,
                sub_k,
                dt,
            )
        } else {
            (None, None)
        };

        let mu_frames: Vec<f64> = sub_probs.iter().map(|&p| p * (sub_n_eff as f64)).collect();
        let mu_active: Vec<f64> = sub_probs.iter().map(|&p| p * sub_c_tot).collect();

        let mut n_bar = vec![0usize; sub_num_cuts];
        let mut cum_p = 0.0f64;
        for idx in 0..sub_num_cuts {
            cum_p += sub_probs[idx];
            let target_c = sub_c_tot * cum_p;
            let mut best_m = sub_vs + 1;
            let mut best_diff = f64::INFINITY;
            for m in (sub_vs + 1)..sub_ve {
                let d = ((c_pref[m] - sub_c_base) - target_c).abs();
                if d < best_diff {
                    best_diff = d;
                    best_m = m;
                }
            }
            n_bar[idx] = best_m;
        }

        let (tau_floor, r_min) = if is_branch_b {
            (0.020, 0.25)
        } else {
            (0.055, 0.30)
        };
        let d0: Vec<usize> = mu_frames
            .iter()
            .map(|&mu| ((tau_floor / dt).max(r_min * mu).round() as usize).max(1))
            .collect();
        let sum_d0: usize = d0.iter().sum();
        let cap = (0.65 * (sub_n_eff as f64)).floor() as usize;
        let mut d_min: Vec<usize> = if sum_d0 > cap && sum_d0 > 0 {
            d0.iter()
                .map(|&d| (((d as f64) * (cap as f64) / (sum_d0 as f64)).floor() as usize).max(1))
                .collect()
        } else {
            d0
        };
        if d_min.iter().sum::<usize>() >= sub_n_eff {
            d_min.fill(1);
        }

        let mut d_lo = vec![0usize; sub_num_cuts];
        let mut d_hi = vec![0usize; sub_num_cuts];
        let mut prefix_d = 0usize;
        let total_d: usize = d_min.iter().sum();
        for idx in 0..sub_num_cuts {
            prefix_d += d_min[idx];
            let suffix_d = total_d - prefix_d;
            d_lo[idx] = sub_vs + prefix_d;
            d_hi[idx] = sub_ve - suffix_d;
        }

        let mu_bar = (sub_n_eff as f64) / (sub_k as f64);
        let w_half = ((0.080 / dt).round() as usize)
            .max((1.4 * mu_bar).min(0.40 * (sub_n_eff as f64)).round() as usize);

        let mut win_l = vec![0usize; sub_num_cuts];
        let mut win_r = vec![0usize; sub_num_cuts];
        for idx in 0..sub_num_cuts {
            let l = d_lo[idx].max(n_bar[idx].saturating_sub(w_half));
            let r = d_hi[idx].min(n_bar[idx].saturating_add(w_half));
            if l <= r {
                win_l[idx] = l;
                win_r[idx] = r;
            } else {
                win_l[idx] = d_lo[idx];
                win_r[idx] = d_hi[idx];
            }
            if let Some(ref corrs) = nuclei_corridors {
                let (cl, cr) = corrs[idx];
                let il = win_l[idx].max(cl);
                let ir = win_r[idx].min(cr);
                if il <= ir {
                    win_l[idx] = il;
                    win_r[idx] = ir;
                }
            }
        }

        let mut feasible = true;
        for idx in 1..sub_num_cuts {
            win_l[idx] = win_l[idx].max(win_l[idx - 1] + d_min[idx]);
            if win_l[idx] > win_r[idx] {
                feasible = false;
                break;
            }
        }
        if feasible {
            for idx in (0..sub_num_cuts.saturating_sub(1)).rev() {
                win_r[idx] = win_r[idx].min(win_r[idx + 1].saturating_sub(d_min[idx + 1]));
                if win_l[idx] > win_r[idx] {
                    feasible = false;
                    break;
                }
            }
        }
        if !feasible {
            win_l.copy_from_slice(&d_lo);
            win_r.copy_from_slice(&d_hi);
        }

        let lambda = if is_branch_b { 0.22 } else { 0.28 };
        let mu_reg_sq = 16.0f64;
        let beta_seg = 0.12f64;

        let dur_penalty = |local_seg: usize, j: usize, m: usize| -> f64 {
            let delta_c = c_pref[m] - c_pref[j];
            let diff_c = delta_c - mu_active[local_seg];
            lambda * (diff_c * diff_c) / (mu_active[local_seg] * mu_active[local_seg] + mu_reg_sq)
        };
        let seg_bonus = |local_seg: usize, j: usize, m: usize| -> f64 {
            if let Some(ref prefs) = log_post_pref {
                if m > j {
                    let len = (m - j) as f64;
                    let s = prefs[seg_start + local_seg][m] - prefs[seg_start + local_seg][j];
                    return beta_seg * (s / len);
                }
            }
            0.0
        };
        let dp_b_at = |local_cut: usize, m: usize| -> f64 {
            let base = b_scores[seg_start + local_cut][m];
            if let Some(ref adj) = nuc_soft_adj {
                (base + adj[m]).clamp(0.0, 1.0)
            } else {
                base
            }
        };

        let mut dp = vec![vec![f64::NEG_INFINITY; m_frames]; sub_num_cuts];
        let mut ptr = vec![vec![0usize; m_frames]; sub_num_cuts];

        for m in win_l[0]..=win_r[0] {
            dp[0][m] = dp_b_at(0, m) + seg_bonus(0, sub_vs, m) - dur_penalty(0, sub_vs, m);
        }
        for local_cut in 1..sub_num_cuts {
            let min_step = d_min[local_cut];
            for m in win_l[local_cut]..=win_r[local_cut] {
                let j_lo = win_l[local_cut - 1];
                let j_hi = win_r[local_cut - 1].min(m.saturating_sub(min_step));
                let mut best_val = f64::NEG_INFINITY;
                let mut best_j = j_lo;
                for j in j_lo..=j_hi {
                    let prev = dp[local_cut - 1][j];
                    if !prev.is_finite() {
                        continue;
                    }
                    let val = prev + seg_bonus(local_cut, j, m) - dur_penalty(local_cut, j, m);
                    if val > best_val {
                        best_val = val;
                        best_j = j;
                    }
                }
                if best_val.is_finite() {
                    dp[local_cut][m] = dp_b_at(local_cut, m) + best_val;
                    ptr[local_cut][m] = best_j;
                }
            }
        }

        let last_cut = sub_num_cuts - 1;
        let last_hi = win_r[last_cut].min(sub_ve.saturating_sub(d_min[sub_k - 1]));
        let mut best_end_val = f64::NEG_INFINITY;
        let mut best_last_m = win_l[last_cut];
        for j in win_l[last_cut]..=last_hi {
            let prev = dp[last_cut][j];
            if !prev.is_finite() {
                continue;
            }
            let val = prev + seg_bonus(sub_k - 1, j, sub_ve) - dur_penalty(sub_k - 1, j, sub_ve);
            if val > best_end_val {
                best_end_val = val;
                best_last_m = j;
            }
        }
        if !best_end_val.is_finite() {
            return None;
        }

        let mut best_frames = vec![0usize; sub_num_cuts];
        best_frames[last_cut] = best_last_m;
        for local_cut in (1..sub_num_cuts).rev() {
            best_frames[local_cut - 1] = ptr[local_cut][best_frames[local_cut]];
        }

        let mut t_dp = Vec::with_capacity(sub_num_cuts);
        for local_cut in 0..sub_num_cuts {
            let n_star = best_frames[local_cut];
            t_dp.push(refine_frame_parabolic(
                &b_scores[seg_start + local_cut],
                n_star,
                xmin,
                dt,
            ));
        }

        let w_loc = ((0.060 / dt).round() as usize).max(6);
        let mut prom_sum = 0.0f64;
        for local_cut in 0..sub_num_cuts {
            let n_star = best_frames[local_cut];
            let b = &b_scores[seg_start + local_cut];
            let lo = n_star.saturating_sub(w_loc);
            let hi = (n_star + w_loc).min(m_frames - 1);
            let med_loc = percentile_f64(&b[lo..=hi], 0.50);
            let prom = (b[n_star] - med_loc).max(0.0);
            prom_sum += (prom / 0.30).clamp(0.0, 1.0);
        }
        let q_prom = prom_sum / (sub_num_cuts as f64);
        let sub_conf = (0.35 * q_snr + 0.65 * q_prom).clamp(0.0, 1.0);

        if sub_conf < 0.18 {
            return None;
        }

        let gamma = ((sub_conf - 0.18) / 0.37).clamp(0.0, 1.0);
        let t_eq = equal_cuts(sub_xmin, sub_xmax, sub_k);
        let mut sub_cuts: Vec<f64> = t_dp
            .iter()
            .zip(t_eq.iter())
            .map(|(&dp_t, &eq_t)| gamma * dp_t + (1.0 - gamma) * eq_t)
            .collect();

        let valid_mono = sub_cuts
            .first()
            .map(|&t| t > sub_xmin + 1e-6)
            .unwrap_or(true)
            && sub_cuts
                .last()
                .map(|&t| t < sub_xmax - 1e-6)
                .unwrap_or(true)
            && sub_cuts.windows(2).all(|w| w[0] < w[1]);
        if !valid_mono {
            sub_cuts = t_eq;
        }

        let sub_confs: Vec<f64> = (0..sub_num_cuts)
            .map(|local_cut| {
                compute_single_cut_confidence(
                    &b_scores[seg_start + local_cut],
                    best_frames[local_cut],
                    dt,
                    0.30,
                    q_snr,
                    gamma,
                )
            })
            .collect();

        Some((sub_cuts, sub_confs, sub_conf))
    };

    // Build anchors: explicit `pinned_cuts` take precedence; otherwise apply `pause_after_indices` firewall.
    let valid_pins = sanitize_pinned_cuts(input.pinned_cuts, k, xmin, xmax);
    let anchors: Vec<SegmentAnchor> = if !valid_pins.is_empty() {
        valid_pins
            .iter()
            .map(|p| {
                let pf = (((p.time_sec - xmin) / dt).round() as isize)
                    .clamp(0, (m_frames - 1) as isize) as usize;
                SegmentAnchor {
                    cut_index: p.cut_index,
                    time_sec: p.time_sec,
                    frame_idx: pf,
                    left_dp_ve: pf,
                    is_pinned: true,
                }
            })
            .collect()
    } else if !input.pause_after_indices.is_empty() && !detected_pauses.is_empty() {
        let matched = match_pause_anchors(
            input.pause_after_indices,
            &detected_pauses,
            &probs,
            &c_pref,
            n_vs,
            n_ve,
            c_tot,
            k,
        );
        matched
            .into_iter()
            .map(|(cut_idx, dp)| {
                let t_ref = refine_frame_parabolic(&b_scores[cut_idx], dp.m_resume, xmin, dt)
                    .clamp(xmin + 1e-4, xmax - 1e-4);
                SegmentAnchor {
                    cut_index: cut_idx,
                    time_sec: t_ref,
                    frame_idx: dp.m_resume,
                    left_dp_ve: dp.p_s,
                    is_pinned: false,
                }
            })
            .collect()
    } else {
        Vec::new()
    };

    if anchors.is_empty() {
        let Some((cuts, cut_confidences, confidence)) =
            solve_seg_v2_sub(0, k, n_vs, n_ve, xmin, xmax)
        else {
            return fallback_output(xmin, xmax, k, speech_span);
        };
        let candidate_peaks =
            extract_candidate_peaks_from_curve(&b_final, xmin, xmax, dt, n_vs, n_ve, &cuts);
        return AcousticSplitOutput {
            cuts,
            confidence,
            fallback_to_equal: false,
            speech_span,
            cut_confidences,
            candidate_peaks,
        };
    }

    // Anchored sub-segment DP (handles both explicit `pinned_cuts` and `pause_after_indices` firewall)
    let mut cuts = vec![0.0f64; num_cuts];
    let mut cut_confidences = vec![0.0f64; num_cuts];
    let mut seg_start = 0usize;
    let mut left_t = xmin;
    let mut left_f_opt: Option<usize> = None;
    let mut conf_weight_sum = 0.0f64;
    let mut conf_acc = 0.0f64;

    for idx_anc in 0..=anchors.len() {
        let is_last = idx_anc == anchors.len();
        let (seg_end, right_t, right_f_opt, right_dp_ve_opt) = if is_last {
            (k, xmax, None, None)
        } else {
            let a = anchors[idx_anc];
            (a.cut_index + 1, a.time_sec, Some(a.frame_idx), Some(a.left_dp_ve))
        };

        let sub_k = seg_end - seg_start;
        if sub_k > 1 {
            let sub_vs = match left_f_opt {
                Some(f) => f,
                None => {
                    let rf = right_f_opt.unwrap_or(n_ve);
                    if n_vs + sub_k <= rf { n_vs } else { 0 }
                }
            };
            let sub_ve_hard = match right_f_opt {
                Some(f) => f,
                None => {
                    if n_ve >= sub_vs + sub_k {
                        n_ve
                    } else {
                        m_frames - 1
                    }
                }
            };
            // For a sub-segment ending at an implicit pause anchor, keep interior cuts within
            // active speech ending at `p_s` (`left_dp_ve`) when headroom suffices.
            let sub_ve = match right_dp_ve_opt {
                Some(p_s) if p_s < sub_ve_hard && p_s >= sub_vs + sub_k => p_s,
                _ => sub_ve_hard,
            };
            let sub_eq_xmax = if sub_ve < sub_ve_hard {
                frame_times[sub_ve].clamp(left_t + 1e-4, right_t)
            } else {
                right_t
            };

            if let Some((sub_cuts, sub_confs, sub_conf)) =
                solve_seg_v2_sub(seg_start, seg_end, sub_vs, sub_ve, left_t, sub_eq_xmax)
            {
                for (i, (&t, &c)) in sub_cuts.iter().zip(sub_confs.iter()).enumerate() {
                    cuts[seg_start + i] = t;
                    cut_confidences[seg_start + i] = c;
                }
                let w = (sub_k - 1) as f64;
                conf_acc += sub_conf * w;
                conf_weight_sum += w;
            } else {
                let sub_eq = equal_cuts(left_t, sub_eq_xmax, sub_k);
                for (i, &t) in sub_eq.iter().enumerate() {
                    cuts[seg_start + i] = t;
                    cut_confidences[seg_start + i] = 0.0;
                }
                conf_weight_sum += (sub_k - 1) as f64;
            }
        }

        if !is_last {
            let a = anchors[idx_anc];
            cuts[a.cut_index] = a.time_sec;
            let anchor_conf = if a.is_pinned {
                1.0
            } else {
                compute_single_cut_confidence(
                    &b_scores[a.cut_index],
                    a.frame_idx,
                    dt,
                    0.30,
                    q_snr,
                    1.0,
                )
            };
            cut_confidences[a.cut_index] = anchor_conf;
            conf_acc += anchor_conf;
            conf_weight_sum += 1.0;

            seg_start = seg_end;
            left_t = right_t;
            left_f_opt = right_f_opt;
        }
    }

    let confidence = if conf_weight_sum > 0.0 {
        (conf_acc / conf_weight_sum).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let candidate_peaks =
        extract_candidate_peaks_from_curve(&b_final, xmin, xmax, dt, n_vs, n_ve, &cuts);

    AcousticSplitOutput {
        cuts,
        confidence,
        fallback_to_equal: false,
        speech_span,
        cut_confidences,
        candidate_peaks,
    }
}

/// Extract time-ordered, NMS-deduplicated acoustic boundary candidate peaks on `[xmin, xmax]`
/// using `TGrid-Seg 2.0` (fusing 5 ms phone boundaries, 10 ms syllable boundaries, and 5-dim
/// cross-lingual articulatory change velocity).
pub fn extract_acoustic_snap_peaks_seg_v2(
    samples: &[f32],
    sample_rate: u32,
    samples_origin_sec: f64,
    xmin: f64,
    xmax: f64,
    model: &SegNetV2,
) -> Vec<AcousticSnapPeak> {
    if samples.is_empty()
        || sample_rate < 4000
        || !samples_origin_sec.is_finite()
        || !xmin.is_finite()
        || !xmax.is_finite()
        || xmax <= xmin
    {
        return Vec::new();
    }

    let fs = sample_rate as f64;
    let pad_sec = 0.65f64;
    let s_lo = (((xmin - pad_sec - samples_origin_sec) * fs).floor() as isize)
        .clamp(0, samples.len() as isize) as usize;
    let s_hi = (((xmax + pad_sec - samples_origin_sec) * fs).ceil() as isize)
        .clamp(0, samples.len() as isize) as usize;
    if s_hi <= s_lo + 16 {
        return Vec::new();
    }

    let slice_origin_sec = samples_origin_sec + (s_lo as f64) / fs;
    let (nn_feats, post) = model.forward_pcm(&samples[s_lo..s_hi], sample_rate, None);
    if post.num_frames < 2 || nn_feats.num_frames == 0 {
        return Vec::new();
    }

    let mut win_e = Vec::new();
    let mut win_flux = Vec::new();
    let mut voicing_sum = 0.0f64;
    let mut voicing_cnt = 0usize;
    let mut max_p_speech = 0.0f64;

    for f in 0..nn_feats.num_frames.min(post.num_frames) {
        let t_f = slice_origin_sec + (f as f64) * 0.010 + 0.005;
        if t_f >= xmin - 0.15 && t_f <= xmax + 0.15 {
            win_e.push(nn_feats.e_tot_db[f]);
            win_flux.push(nn_feats.data[f * FEATURE_DIM_V2 + 42] as f64);
            voicing_sum += nn_feats.data[f * FEATURE_DIM_V2 + 45] as f64;
            voicing_cnt += 1;
            let p_sp = (1.0 - post.manner_probs[f * 8 + MANNER_SIL] as f64).clamp(0.0, 1.0);
            if p_sp > max_p_speech {
                max_p_speech = p_sp;
            }
        }
    }
    if win_e.is_empty() {
        win_e.extend_from_slice(&nn_feats.e_tot_db);
        for f in 0..nn_feats.num_frames.min(post.num_frames) {
            win_flux.push(nn_feats.data[f * FEATURE_DIM_V2 + 42] as f64);
            voicing_sum += nn_feats.data[f * FEATURE_DIM_V2 + 45] as f64;
            voicing_cnt += 1;
            let p_sp = (1.0 - post.manner_probs[f * 8 + MANNER_SIL] as f64).clamp(0.0, 1.0);
            if p_sp > max_p_speech {
                max_p_speech = p_sp;
            }
        }
    }

    let e_peak = percentile_f64(&win_e, 0.95);
    let e_floor = percentile_f64(&win_e, 0.05);
    let d_act = e_peak - e_floor;
    let flux_p98 = percentile_f64(&win_flux, 0.98);
    let flux_p50 = percentile_f64(&win_flux, 0.50);
    let mean_voicing = if voicing_cnt > 0 {
        voicing_sum / (voicing_cnt as f64)
    } else {
        0.0
    };

    if e_peak < -52.0 || max_p_speech < 0.22 {
        return Vec::new();
    }
    if d_act < 5.0 && mean_voicing < 0.12 && (flux_p98 - flux_p50) < 0.20 {
        return Vec::new();
    }

    let n_sub = post.phone_bnd_5ms.len();
    if n_sub < 3 {
        return Vec::new();
    }

    // 200 Hz articulatory transition velocity curve
    let mut attrs_200 = vec![[0.0f64; SEG_V2_ATTR_DIM]; n_sub];
    for (s, slot) in attrs_200.iter_mut().enumerate() {
        let t_rel = (s as f64) * 0.005 + 0.0025;
        for a in 0..SEG_V2_ATTR_DIM {
            slot[a] = interp_attr(&post.articulatory_attrs, post.num_frames, t_rel, a);
        }
    }
    let attr_delta_200 = compute_articulatory_delta_curve(&attrs_200, 2);

    let mut combined = vec![0.0f32; n_sub];
    for (s, slot) in combined.iter_mut().enumerate() {
        let t_rel = (s as f64) * 0.005 + 0.0025;
        let p_phone = post.phone_bnd_5ms[s];
        let p_syl = interp_100hz(&post.syl_bnd_10ms, t_rel) as f32;
        let a_d = attr_delta_200[s] as f32;
        *slot = p_phone
            .max(p_syl * 1.05)
            .max(0.70 * p_phone + 0.30 * a_d)
            .min(1.0);
    }

    const PEAK_MIN_STRENGTH: f32 = 0.22;
    let mut raw_peaks: Vec<AcousticSnapPeak> = Vec::new();

    for s in 1..(n_sub - 1) {
        let y_cur = combined[s];
        if y_cur < PEAK_MIN_STRENGTH {
            continue;
        }
        let y_prev = combined[s - 1];
        let y_next = combined[s + 1];
        if y_cur < y_prev || y_cur < y_next || (y_cur == y_prev && y_cur == y_next) {
            continue;
        }

        let f_center = (s / 2).min(post.num_frames - 1);
        let f_lo = f_center.saturating_sub(3);
        let f_hi = (f_center + 3).min(post.num_frames - 1);
        let mut local_max_e = -120.0f64;
        let mut local_max_speech = 0.0f32;
        for f in f_lo..=f_hi {
            if f < nn_feats.num_frames && nn_feats.e_tot_db[f] > local_max_e {
                local_max_e = nn_feats.e_tot_db[f];
            }
            let sp = (1.0 - post.manner_probs[f * 8 + MANNER_SIL]).clamp(0.0, 1.0);
            if sp > local_max_speech {
                local_max_speech = sp;
            }
        }
        if local_max_e < -50.0
            || local_max_speech < 0.25
            || (local_max_e < e_peak - 36.0 && local_max_speech < 0.42)
        {
            continue;
        }

        let yp = y_prev as f64;
        let yc = y_cur as f64;
        let yn = y_next as f64;
        let denom = yp - 2.0 * yc + yn;
        let delta = if denom < -1e-7 {
            (0.5 * (yp - yn) / denom).clamp(-0.5, 0.5)
        } else {
            0.0
        };
        let t_rel_ref = ((s as f64) + delta) * 0.005 + 0.0025;
        let t_abs = slice_origin_sec + t_rel_ref;
        if t_abs < xmin || t_abs > xmax {
            continue;
        }

        let p_syl_at = interp_100hz(&post.syl_bnd_10ms, t_rel_ref) as f32;
        let p_phone_at = interp_200hz(&post.phone_bnd_5ms, t_rel_ref) as f32;
        let kind = if p_syl_at >= 0.26 && p_syl_at >= 0.65 * p_phone_at {
            AcousticSnapKind::Syllable
        } else {
            AcousticSnapKind::Phone
        };
        let strength = p_phone_at.max(p_syl_at).max(y_cur).clamp(0.0, 1.0);

        raw_peaks.push(AcousticSnapPeak {
            time_sec: t_abs,
            strength,
            kind,
        });
    }

    if raw_peaks.is_empty() {
        return Vec::new();
    }

    raw_peaks.sort_by(|a, b| {
        b.strength
            .total_cmp(&a.strength)
            .then_with(|| {
                let ka = matches!(a.kind, AcousticSnapKind::Syllable);
                let kb = matches!(b.kind, AcousticSnapKind::Syllable);
                kb.cmp(&ka)
            })
            .then_with(|| a.time_sec.total_cmp(&b.time_sec))
    });

    const MIN_PEAK_GAP_SEC: f64 = 0.015;
    let mut kept: Vec<AcousticSnapPeak> = Vec::with_capacity(raw_peaks.len());
    for cand in raw_peaks {
        if kept
            .iter()
            .all(|k| (k.time_sec - cand.time_sec).abs() >= MIN_PEAK_GAP_SEC)
        {
            kept.push(cand);
        }
    }
    kept.sort_by(|a, b| a.time_sec.total_cmp(&b.time_sec));
    kept
}

/// Snap a single boundary/point timestamp using `TGrid-Seg 2.0`.
pub fn snap_boundary_to_acoustic_edge_seg_v2(
    samples: &[f32],
    sample_rate: u32,
    samples_origin_sec: f64,
    target_time_sec: f64,
    window_sec: f64,
    model: &SegNetV2,
) -> AcousticSnapResult {
    if !target_time_sec.is_finite() {
        return AcousticSnapResult {
            found: false,
            snapped_time_sec: 0.0,
            confidence: 0.0,
            kind: AcousticSnapKind::None,
        };
    }

    let win = if window_sec.is_finite() && window_sec > 0.0 {
        window_sec.clamp(0.005, 0.50)
    } else {
        0.045
    };
    let peaks = extract_acoustic_snap_peaks_seg_v2(
        samples,
        sample_rate,
        samples_origin_sec,
        target_time_sec - win,
        target_time_sec + win,
        model,
    );
    if peaks.is_empty() {
        return AcousticSnapResult {
            found: false,
            snapped_time_sec: target_time_sec,
            confidence: 0.0,
            kind: AcousticSnapKind::None,
        };
    }

    let sigma = (win * 0.65).max(0.012);
    let mut best_peak: Option<AcousticSnapPeak> = None;
    let mut best_score = f64::NEG_INFINITY;
    for peak in peaks {
        let dt = peak.time_sec - target_time_sec;
        let gauss = (-0.5 * (dt / sigma).powi(2)).exp();
        let kind_boost = if peak.kind == AcousticSnapKind::Syllable {
            1.06
        } else {
            1.0
        };
        let score = (peak.strength as f64) * gauss * kind_boost;
        if score > best_score {
            best_score = score;
            best_peak = Some(peak);
        }
    }

    if let Some(peak) = best_peak {
        AcousticSnapResult {
            found: true,
            snapped_time_sec: peak.time_sec,
            confidence: peak.strength,
            kind: peak.kind,
        }
    } else {
        AcousticSnapResult {
            found: false,
            snapped_time_sec: target_time_sec,
            confidence: 0.0,
            kind: AcousticSnapKind::None,
        }
    }
}

#[cfg(test)]
mod vad_posterior_tests {
    use super::*;

    fn synth_voiced_speech(sample_rate: u32, duration_sec: f64) -> Vec<f32> {
        let n = (sample_rate as f64 * duration_sec).round() as usize;
        let fs = sample_rate as f64;
        let mut out = vec![0.0f32; n];
        for (i, slot) in out.iter_mut().enumerate() {
            let t = i as f64 / fs;
            // Silence [0..0.4s], voiced harmonic vowel-like pulse [0.4..1.2s], silence [1.2..1.8s]
            if (0.40..=1.20).contains(&t) {
                let env = ((t - 0.40) / 0.03).min(1.0).min(((1.20 - t) / 0.03).min(1.0));
                let s = 0.35 * (TAU * 160.0 * t).sin()
                    + 0.28 * (TAU * 480.0 * t).sin()
                    + 0.18 * (TAU * 800.0 * t).sin()
                    + 0.12 * (TAU * 1280.0 * t).sin();
                *slot = (s * env) as f32;
            }
        }
        out
    }

    #[test]
    fn extract_vad_posteriors_handles_empty_and_valid_signal() {
        let empty = extract_vad_posteriors_nn(&[], 16000, 0.0);
        assert_eq!(empty.hop_ms, 10);
        assert_eq!(empty.num_frames, 0);
        assert!(empty.p_vad.is_empty());

        // Stationary 4-sine organ tone must be rejected as non-speech by TGrid-VAD 2.0
        let organ = synth_voiced_speech(16000, 1.8);
        let organ_track = extract_vad_posteriors_nn(&organ, 16000, 0.0);
        assert_eq!(organ_track.hop_ms, 10);
        assert_eq!(organ_track.origin_sec, 0.0);
        assert_eq!(organ_track.num_frames, 180);
        assert_eq!(organ_track.p_vad.len(), 180);
        assert_eq!(organ_track.p_obstruent.len(), 180);
        assert_eq!(organ_track.p_stop_cl.len(), 180);
        let organ_mean: f64 = organ_track.p_vad[50..110].iter().map(|&v| v as f64).sum::<f64>() / 60.0;
        assert!(
            organ_mean < 40.0,
            "constant 4-sine organ tone should be rejected as non-speech, got mean={organ_mean:.1}"
        );

        // Real speech recording must yield high p_vad on speech vs leading/trailing silence
        let sample_wav = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../samples/tts_stress_tests/01_code_switch_fast_pause.wav");
        if let Ok(bytes) = std::fs::read(&sample_wav) {
            if bytes.len() > 44 && &bytes[0..4] == b"RIFF" {
                let sr = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
                let pcm: Vec<f32> = bytes[44..]
                    .chunks_exact(2)
                    .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
                    .collect();
                let mut padded = vec![0.0f32; sr as usize];
                padded.extend_from_slice(&pcm[..pcm.len().min((sr as usize) * 3)]);
                let track = extract_vad_posteriors_nn(&padded, sr, 0.0);
                let sil_mean: f64 = track.p_vad[10..80].iter().map(|&v| v as f64).sum::<f64>() / 70.0;
                let speech_mean: f64 = track.p_vad[140..320].iter().map(|&v| v as f64).sum::<f64>() / 180.0;
                assert!(
                    speech_mean > sil_mean + 150.0,
                    "expected high p_vad on real speech ({speech_mean:.1}) vs silence ({sil_mean:.1})"
                );
            }
        }
    }

    #[test]
    fn extract_vad_posteriors_window_aligns_to_10ms_grid() {
        let pcm = synth_voiced_speech(16000, 1.8);
        let sr = 16000u32;
        let pad_l = 0.0f64;
        let win = extract_vad_posteriors_nn_window(&pcm, sr, pad_l, 0.50, 1.10);
        assert_eq!(win.hop_ms, 10);
        assert!((win.origin_sec - 0.50).abs() < 1e-9);
        assert_eq!(win.num_frames, 60);
        assert_eq!(win.p_vad.len(), 60);
        assert_eq!(win.p_obstruent.len(), 60);
        assert_eq!(win.p_stop_cl.len(), 60);
    }
}

#[cfg(test)]
mod seg_v2_upgrade_tests {
    use super::*;
    use crate::acoustic_split::{AcousticSplitParams, PinnedCut};

    struct LcgRng(u64);
    impl LcgRng {
        fn new(seed: u64) -> Self {
            Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
        }
        fn next_f32(&mut self) -> f32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            let u = (x >> 11) as f64 / ((1u64 << 53) as f64);
            (2.0 * u - 1.0) as f32
        }
    }

    /// Synthesizes a syllable-like CV chunk: unvoiced high-pass burst/frication + voiced formant-like harmonics.
    fn append_cv_syllable(
        out: &mut Vec<f32>,
        rng: &mut LcgRng,
        fs: u32,
        onset_sec: f64,
        vowel_sec: f64,
        f0: f64,
        f1: f64,
        f2: f64,
    ) {
        let n_on = (onset_sec * fs as f64).round() as usize;
        let n_vow = (vowel_sec * fs as f64).round() as usize;
        let mut prev = 0.0f32;
        for i in 0..n_on {
            let w = rng.next_f32() * 0.16;
            let hp = w - 0.94 * prev;
            prev = w;
            let env = ((i as f64) / (0.008 * fs as f64)).min(1.0) as f32;
            out.push(hp * env);
        }
        let dt = 1.0 / (fs as f64);
        for i in 0..n_vow {
            let t = (i as f64) * dt;
            let fade_in = (t / 0.012).min(1.0);
            let fade_out = ((vowel_sec - t) / 0.018).min(1.0).max(0.0);
            let env = fade_in.min(fade_out);
            let s = 0.36 * (TAU * f0 * t).sin()
                + 0.26 * (TAU * f1 * t).sin()
                + 0.16 * (TAU * f2 * t).sin()
                + 0.08 * (TAU * (2.0 * f0) * t).sin();
            out.push((s * env) as f32);
        }
    }

    fn append_silence(out: &mut Vec<f32>, rng: &mut LcgRng, fs: u32, sec: f64) {
        let n = (sec * fs as f64).round() as usize;
        for _ in 0..n {
            out.push(rng.next_f32() * 0.00025);
        }
    }

    #[test]
    fn test_cut_confidences_and_candidate_peaks_invariants() {
        let fs = 16_000u32;
        let mut rng = LcgRng::new(777);
        let mut pcm = Vec::new();
        // 5 distinct CV syllables (1.50 s total), then request K = 3 splits so unselected peaks exist
        append_cv_syllable(&mut pcm, &mut rng, fs, 0.07, 0.23, 175.0, 720.0, 1320.0);
        append_cv_syllable(&mut pcm, &mut rng, fs, 0.08, 0.22, 190.0, 520.0, 2100.0);
        append_cv_syllable(&mut pcm, &mut rng, fs, 0.07, 0.23, 165.0, 680.0, 1200.0);
        append_cv_syllable(&mut pcm, &mut rng, fs, 0.08, 0.22, 200.0, 460.0, 2250.0);
        append_cv_syllable(&mut pcm, &mut rng, fs, 0.07, 0.23, 170.0, 750.0, 1400.0);

        let dur = (pcm.len() as f64) / (fs as f64);
        let input = AcousticSplitInput {
            samples: &pcm,
            sample_rate: fs,
            samples_origin_sec: 0.0,
            xmin: 0.0,
            xmax: dur,
            granularity: SplitGranularity::Syllable,
            duration_weights: &[1.0, 1.0, 1.0],
            acoustic_classes: &[AcousticClass::Syllable; 3],
            f0_frames: None,
            pause_after_indices: &[],
            pinned_cuts: &[],
        };

        let out = align_split_boundaries_active(&input);
        assert!(!out.fallback_to_equal, "expected neural split");
        assert_eq!(out.cuts.len(), 2);
        assert_eq!(out.cut_confidences.len(), out.cuts.len());
        for &c in &out.cut_confidences {
            assert!(
                c.is_finite() && (0.0..=1.0).contains(&c),
                "cut confidence out of range: {c}"
            );
        }

        // Candidate peaks invariants: <= 12, ascending time, strength in [0.25, 1.0], >= 25ms from cuts/edges
        assert!(
            !out.candidate_peaks.is_empty(),
            "expected unselected candidate peaks when 5 syllables split into 3"
        );
        assert!(out.candidate_peaks.len() <= 12);
        for w in out.candidate_peaks.windows(2) {
            assert!(
                w[0].time_sec < w[1].time_sec,
                "candidate_peaks must be sorted by ascending time: {:?}",
                out.candidate_peaks
            );
        }
        for pk in &out.candidate_peaks {
            assert!(
                pk.strength.is_finite() && pk.strength >= 0.25 && pk.strength <= 1.0,
                "candidate peak strength out of [0.25, 1.0]: {:?}",
                pk
            );
            assert!(
                pk.time_sec >= input.xmin + 0.025 - 1e-9 && pk.time_sec <= input.xmax - 0.025 + 1e-9,
                "candidate peak too close to interval edge: {:?}",
                pk
            );
            for &cut_t in &out.cuts {
                assert!(
                    (pk.time_sec - cut_t).abs() >= 0.025 - 1e-9,
                    "candidate peak {:?} within 25 ms of cut {:.4}",
                    pk,
                    cut_t
                );
            }
        }

        // Classic DSP path also fills cut_confidences and candidate_peaks cleanly
        let out_dsp = crate::acoustic_split::align_split_boundaries(&input);
        assert!(!out_dsp.fallback_to_equal);
        assert_eq!(out_dsp.cut_confidences.len(), out_dsp.cuts.len());
        assert!(out_dsp
            .cut_confidences
            .iter()
            .all(|&c| c.is_finite() && (0.0..=1.0).contains(&c)));
    }

    #[test]
    fn test_pinned_cuts_exact_anchor_and_local_recalc() {
        let fs = 16_000u32;
        let mut rng = LcgRng::new(888);
        let mut pcm = Vec::new();
        // 4 clean syllables: boundaries at 0.30, 0.60, 0.90 (total 1.20 s)
        append_cv_syllable(&mut pcm, &mut rng, fs, 0.07, 0.23, 170.0, 700.0, 1300.0);
        append_cv_syllable(&mut pcm, &mut rng, fs, 0.08, 0.22, 185.0, 500.0, 2100.0);
        append_cv_syllable(&mut pcm, &mut rng, fs, 0.07, 0.23, 165.0, 740.0, 1250.0);
        append_cv_syllable(&mut pcm, &mut rng, fs, 0.08, 0.22, 195.0, 480.0, 2200.0);
        let dur = (pcm.len() as f64) / (fs as f64);

        // Pin cut index 1 strictly to 0.612 s
        let pinned_t = 0.612;
        let pins = [PinnedCut {
            cut_index: 1,
            time_sec: pinned_t,
        }];
        let input = AcousticSplitInput {
            samples: &pcm,
            sample_rate: fs,
            samples_origin_sec: 0.0,
            xmin: 0.0,
            xmax: dur,
            granularity: SplitGranularity::Syllable,
            duration_weights: &[1.0, 1.0, 1.0, 1.0],
            acoustic_classes: &[AcousticClass::Syllable; 4],
            f0_frames: None,
            pause_after_indices: &[],
            pinned_cuts: &pins,
        };

        let out = align_split_boundaries_active(&input);
        assert!(!out.fallback_to_equal);
        assert_eq!(out.cuts.len(), 3);
        assert_eq!(out.cut_confidences.len(), 3);
        assert!(
            (out.cuts[1] - pinned_t).abs() < 1e-12,
            "pinned cut must remain exact: expected {pinned_t}, got {}",
            out.cuts[1]
        );
        assert!(
            (out.cut_confidences[1] - 1.0).abs() < 1e-12,
            "pinned cut confidence must be 1.0, got {}",
            out.cut_confidences[1]
        );
        assert!(
            out.cuts[0] > 0.0 && out.cuts[0] < pinned_t && out.cuts[2] > pinned_t && out.cuts[2] < dur,
            "left/right cuts must stay strictly ordered around pin: {:?}",
            out.cuts
        );
        assert!(
            (out.cuts[0] - 0.30).abs() <= 0.040,
            "left sub-segment cut[0] should align near 0.30s, got {:.4}s",
            out.cuts[0]
        );
        assert!(
            (out.cuts[2] - 0.90).abs() <= 0.040,
            "right sub-segment cut[2] should align near 0.90s, got {:.4}s",
            out.cuts[2]
        );
    }

    #[test]
    fn test_pause_after_indices_isolates_two_clauses() {
        let fs = 16_000u32;
        let mut rng = LcgRng::new(999);
        let mut pcm = Vec::new();
        // Clause 1 (expected 3 syllables, but acoustically merged into 1 long continuous vowel [0.00..0.55]
        // so left clause has missing boundaries)
        append_cv_syllable(&mut pcm, &mut rng, fs, 0.05, 0.50, 175.0, 700.0, 1300.0);
        // Clear 0.30 s pause [0.55..0.85]
        append_silence(&mut pcm, &mut rng, fs, 0.30);
        // Clause 2: 3 crisp CV syllables at [0.85..1.15], [1.15..1.45], [1.45..1.75]
        append_cv_syllable(&mut pcm, &mut rng, fs, 0.07, 0.23, 185.0, 500.0, 2150.0);
        append_cv_syllable(&mut pcm, &mut rng, fs, 0.08, 0.22, 165.0, 740.0, 1220.0);
        append_cv_syllable(&mut pcm, &mut rng, fs, 0.07, 0.23, 195.0, 480.0, 2250.0);
        let dur = (pcm.len() as f64) / (fs as f64);

        // Comma/pause after segment index 2 (i.e. cut index 2 separates 3+3 syllables)
        let pause_idx = [2usize];
        let input = AcousticSplitInput {
            samples: &pcm,
            sample_rate: fs,
            samples_origin_sec: 0.0,
            xmin: 0.0,
            xmax: dur,
            granularity: SplitGranularity::Syllable,
            duration_weights: &[1.0; 6],
            acoustic_classes: &[AcousticClass::Syllable; 6],
            f0_frames: None,
            pause_after_indices: &pause_idx,
            pinned_cuts: &[],
        };

        let out = align_split_boundaries_active(&input);
        assert!(!out.fallback_to_equal);
        assert_eq!(out.cuts.len(), 5);
        assert_eq!(out.cut_confidences.len(), 5);
        assert!(out.cuts.windows(2).all(|w| w[0] < w[1]));

        // Pause firewall cut[2] must anchor near pause resume 0.85s
        assert!(
            (out.cuts[2] - 0.85).abs() <= 0.035,
            "pause firewall cut[2] expected near 0.85s, got {:.4}s (all={:?})",
            out.cuts[2],
            out.cuts
        );
        // Left clause cuts [0, 1] must remain strictly before the pause (< 0.60s)
        assert!(
            out.cuts[1] < 0.62,
            "left clause cut[1] should remain inside left speech (< 0.62s), got {:.4}s",
            out.cuts[1]
        );
        // Right clause cuts [3, 4] must remain accurate near 1.15s and 1.45s despite missing left boundaries!
        assert!(
            (out.cuts[3] - 1.15).abs() <= 0.045,
            "right clause cut[3] expected near 1.15s, got {:.4}s (all={:?})",
            out.cuts[3],
            out.cuts
        );
        assert!(
            (out.cuts[4] - 1.45).abs() <= 0.045,
            "right clause cut[4] expected near 1.45s, got {:.4}s (all={:?})",
            out.cuts[4],
            out.cuts
        );
    }

    #[test]
    fn test_soft_nuclei_guidance_and_serde_backward_compat() {
        // Synthetic 3-nucleus curve with sub_k = 4 (|3 - 4| == 1 -> soft guidance activates)
        let m = 120usize; // 0.60s at 5ms
        let dt = 0.005;
        let mut nuc = vec![0.10f64; m];
        let mut e_sm = vec![-25.0f64; m];
        let b_base = vec![0.10f64; m];
        for &center in &[20usize, 60usize, 100usize] {
            for i in 0..m {
                let d = (i as f64 - center as f64) / 8.0;
                let g = (-0.5 * d * d).exp();
                nuc[i] = nuc[i].max(0.10 + 0.80 * g);
                e_sm[i] = e_sm[i].max(-25.0 + 20.0 * g);
            }
        }
        let (corrs_exact, soft_exact) =
            compute_syllable_nuclei_guidance(&nuc, &e_sm, &b_base, -25.0, 20.0, 0, m - 1, 3, dt);
        assert!(corrs_exact.is_some() && soft_exact.is_none());

        let (corrs_soft, soft_adj) =
            compute_syllable_nuclei_guidance(&nuc, &e_sm, &b_base, -25.0, 20.0, 0, m - 1, 4, dt);
        assert!(corrs_soft.is_none());
        let adj = soft_adj.expect("expected soft nuclei adjustment when |nuclei - k| == 1");
        // Valley around frame 40 and 80 should get positive bonus; nucleus center 60 gets negative anti-split penalty
        assert!(adj[40] > 0.02, "expected positive valley bonus at 40, got {}", adj[40]);
        assert!(adj[80] > 0.02, "expected positive valley bonus at 80, got {}", adj[80]);
        assert!(adj[60] < -0.02, "expected negative anti-split penalty at 60, got {}", adj[60]);

        // Serde backward compatibility: old params JSON without pauseAfterIndices / pinnedCuts
        let legacy_json = r#"{
            "sampleRate": 16000,
            "xmin": 0.0,
            "xmax": 1.0,
            "granularity": "syllable",
            "durationWeights": [1.0, 1.0]
        }"#;
        let parsed: AcousticSplitParams =
            serde_json::from_str(legacy_json).expect("legacy AcousticSplitParams must deserialize");
        assert!(parsed.pause_after_indices.is_empty());
        assert!(parsed.pinned_cuts.is_empty());

        // Old AcousticSplitOutput JSON without cutConfidences / candidatePeaks
        let legacy_out_json = r#"{
            "cuts": [0.5],
            "confidence": 0.8,
            "fallbackToEqual": false,
            "speechSpan": [0.0, 1.0]
        }"#;
        let parsed_out: AcousticSplitOutput = serde_json::from_str(legacy_out_json)
            .expect("legacy AcousticSplitOutput must deserialize");
        assert!(parsed_out.cut_confidences.is_empty());
        assert!(parsed_out.candidate_peaks.is_empty());
    }
}
