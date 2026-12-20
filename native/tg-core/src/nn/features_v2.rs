use crate::nn::features::{
    fft_radix2_inplace, resample_to_16k, CANONICAL_SAMPLE_RATE, HOP_SAMPLES, N_FFT,
    SUB_HOP_SAMPLES, WIN_SAMPLES,
};
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

pub const NUM_MEL_BANDS_V2: usize = 32;
pub const FEATURE_DIM_V2: usize = 48;

const NOISE_FLOOR_HALF_WIN: usize = 400; // +/- 4.0 s (8.0 s symmetric window)
const NOISE_FLOOR_STEP: usize = 20; // 0.20 s anchor stride
const NOISE_FLOOR_QUANTILE: f64 = 0.08;

/// Lightweight whole-recording energy statistics used to anchor chunked inference
/// so pure-silence chunks and continuous-speech chunks share a consistent global reference.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GlobalEnergyProfile {
    pub noise_floor_db: f64,
    pub peak_ref_db: f64,
    pub dynamic_range_db: f64,
}

impl Default for GlobalEnergyProfile {
    fn default() -> Self {
        Self {
            noise_floor_db: -80.0,
            peak_ref_db: -20.0,
            dynamic_range_db: 60.0,
        }
    }
}

fn percentile_sorted_f64(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return -100.0;
    }
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let pos = p.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

impl GlobalEnergyProfile {
    /// Construct a `GlobalEnergyProfile` directly from 10 ms frame `e_tot_db` values.
    pub fn from_e_tot(e_tot: &[f64]) -> Self {
        let mut sorted: Vec<f64> = e_tot.iter().copied().filter(|v| v.is_finite()).collect();
        if sorted.is_empty() {
            return Self {
                noise_floor_db: -100.0,
                peak_ref_db: -55.0,
                dynamic_range_db: 0.0,
            };
        }
        sorted.sort_by(|a, b| a.total_cmp(b));
        let noise_floor_db = percentile_sorted_f64(&sorted, 0.10).clamp(-100.0, 0.0);
        let peak_ref_db = percentile_sorted_f64(&sorted, 0.95).clamp(-55.0, 0.0);
        let dynamic_range_db = (peak_ref_db - noise_floor_db).max(0.0);
        Self {
            noise_floor_db,
            peak_ref_db,
            dynamic_range_db,
        }
    }
}

/// Fast whole-recording energy prescan (< 3 ms for 10 min audio at 48 kHz).
/// Computes 20 ms local-DC-removed frame energy every 50 ms without resampling.
pub fn prescan_global_energy_profile(samples: &[f32], sample_rate: u32) -> GlobalEnergyProfile {
    if samples.is_empty() || sample_rate == 0 {
        return GlobalEnergyProfile {
            noise_floor_db: -100.0,
            peak_ref_db: -55.0,
            dynamic_range_db: 0.0,
        };
    }
    let fs = sample_rate as f64;
    let win = ((0.020 * fs).round() as usize).max(16);
    let hop = ((0.050 * fs).round() as usize).max(8);
    let stride = (sample_rate / CANONICAL_SAMPLE_RATE).max(1) as usize;

    let mut frame_db = Vec::new();
    if samples.len() < win {
        let mut sum = 0.0f64;
        let mut sum_sq = 0.0f64;
        let mut cnt = 0usize;
        let mut i = 0usize;
        while i < samples.len() {
            let s = samples[i];
            if s.is_finite() {
                let v = s as f64;
                sum += v;
                sum_sq += v * v;
                cnt += 1;
            }
            i += stride;
        }
        let var = if cnt > 0 {
            let inv = 1.0 / (cnt as f64);
            let mean = sum * inv;
            (sum_sq * inv - mean * mean).max(0.0)
        } else {
            0.0
        };
        frame_db.push(10.0 * (var + 1e-10).log10());
    } else {
        let n_frames = (samples.len() - win) / hop + 1;
        frame_db.reserve(n_frames);
        for f in 0..n_frames {
            let base = f * hop;
            let end = base + win;
            let mut sum = 0.0f64;
            let mut sum_sq = 0.0f64;
            let mut cnt = 0usize;
            let mut idx = base;
            while idx < end {
                let s = samples[idx];
                if s.is_finite() {
                    let v = s as f64;
                    sum += v;
                    sum_sq += v * v;
                    cnt += 1;
                }
                idx += stride;
            }
            let var = if cnt > 0 {
                let inv = 1.0 / (cnt as f64);
                let mean = sum * inv;
                (sum_sq * inv - mean * mean).max(0.0)
            } else {
                0.0
            };
            frame_db.push(10.0 * (var + 1e-10).log10());
        }
    }

    frame_db.sort_by(|a, b| a.total_cmp(b));
    let noise_floor_db = percentile_sorted_f64(&frame_db, 0.10).clamp(-100.0, 0.0);
    let peak_ref_db = percentile_sorted_f64(&frame_db, 0.95).clamp(-55.0, 0.0);
    let dynamic_range_db = (peak_ref_db - noise_floor_db).max(0.0);
    GlobalEnergyProfile {
        noise_floor_db,
        peak_ref_db,
        dynamic_range_db,
    }
}

#[inline]
fn hz_to_mel_htk(hz: f64) -> f64 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

#[inline]
fn mel_to_hz_htk(mel: f64) -> f64 {
    700.0 * (10.0_f64.powf(mel / 2595.0) - 1.0)
}

/// 32-band Mel filterbank over 60–7800 Hz with denser resolution in 2000–7800 Hz
/// (14 bands in 60..2000 Hz, 18 bands in 2000..7800 Hz), area-normalized per triangle
/// and pre-emphasized with 0.97 power gain.
fn build_mel_bank_32() -> Vec<Vec<(usize, f64)>> {
    let half = N_FFT / 2;
    let df = (CANONICAL_SAMPLE_RATE as f64) / (N_FFT as f64);

    let mut g_pre = vec![0.0f64; half + 1];
    for (k, g) in g_pre.iter_mut().enumerate() {
        *g = 1.0 + 0.97 * 0.97 - 2.0 * 0.97 * (TAU * (k as f64) / (N_FFT as f64)).cos();
    }

    let mel_60 = hz_to_mel_htk(60.0);
    let mel_2000 = hz_to_mel_htk(2000.0);
    let mel_7800 = hz_to_mel_htk(7800.0);

    let mut hz_pts = [0.0f64; NUM_MEL_BANDS_V2 + 2];
    for i in 0..=14 {
        let mel = mel_60 + (mel_2000 - mel_60) * (i as f64) / 14.0;
        hz_pts[i] = mel_to_hz_htk(mel);
    }
    for j in 1..=19 {
        let mel = mel_2000 + (mel_7800 - mel_2000) * (j as f64) / 19.0;
        hz_pts[14 + j] = mel_to_hz_htk(mel);
    }

    let mut bank = Vec::with_capacity(NUM_MEL_BANDS_V2);
    for b in 0..NUM_MEL_BANDS_V2 {
        let f_l = hz_pts[b];
        let f_c = hz_pts[b + 1];
        let f_r = hz_pts[b + 2];
        let mut raw_weights = Vec::new();
        let mut w_sum = 0.0f64;
        for k in 0..=half {
            let f = (k as f64) * df;
            let w = if f >= f_l && f <= f_c {
                (f - f_l) / (f_c - f_l).max(1e-9)
            } else if f > f_c && f <= f_r {
                (f_r - f) / (f_r - f_c).max(1e-9)
            } else {
                0.0
            };
            if w > 0.0 {
                raw_weights.push((k, w));
                w_sum += w;
            }
        }
        let mut weights = Vec::new();
        if w_sum > 0.0 {
            let inv_sum = 1.0 / w_sum;
            for (k, w) in raw_weights {
                weights.push((k, w * inv_sum * g_pre[k]));
            }
        } else {
            let k_nearest = ((f_c / df).round() as usize).clamp(0, half);
            weights.push((k_nearest, g_pre[k_nearest]));
        }
        bank.push(weights);
    }
    bank
}

fn build_anchor_indices(t_len: usize) -> Vec<usize> {
    if t_len == 0 {
        return Vec::new();
    }
    let mut anchors = Vec::with_capacity(t_len / NOISE_FLOOR_STEP + 2);
    let mut t = 0usize;
    while t < t_len {
        anchors.push(t);
        t += NOISE_FLOOR_STEP;
    }
    if anchors.last().copied() != Some(t_len - 1) {
        anchors.push(t_len - 1);
    }
    anchors
}

/// Exact O(N) order-statistic sliding P08 noise floor over symmetric +/-4s windows,
/// sampled every 20 frames (0.2s) and linearly interpolated.
fn compute_sliding_p08_1d(vals: &[f64], anchors: &[usize], scratch: &mut Vec<f64>) -> Vec<f64> {
    let t_len = vals.len();
    if t_len == 0 {
        return Vec::new();
    }
    if anchors.len() == 1 {
        return vec![vals[0]; t_len];
    }

    let mut anchor_vals = Vec::with_capacity(anchors.len());
    for &t in anchors {
        let lo = t.saturating_sub(NOISE_FLOOR_HALF_WIN);
        let hi = (t + NOISE_FLOOR_HALF_WIN).min(t_len - 1);
        scratch.clear();
        scratch.extend_from_slice(&vals[lo..=hi]);
        let w_len = scratch.len();
        let k = (((w_len - 1) as f64) * NOISE_FLOOR_QUANTILE).floor() as usize;
        let (_, nth, _) = scratch.select_nth_unstable_by(k, |a, b| a.total_cmp(b));
        anchor_vals.push(*nth);
    }

    let mut out = vec![0.0f64; t_len];
    for i in 0..anchors.len() - 1 {
        let t0 = anchors[i];
        let t1 = anchors[i + 1];
        let v0 = anchor_vals[i];
        let v1 = anchor_vals[i + 1];
        let span = (t1 - t0) as f64;
        for idx in t0..=t1 {
            let alpha = if span > 0.0 {
                ((idx - t0) as f64) / span
            } else {
                0.0
            };
            out[idx] = v0 * (1.0 - alpha) + v1 * alpha;
        }
    }
    out
}

#[inline]
fn snr_norm(val_db: f64, floor_db: f64) -> f32 {
    ((val_db - floor_db).clamp(-5.0, 45.0) / 35.0) as f32
}

/// Extracted 48-dim dual-anchor frame-major features `[T, 48]` at 10 ms hop (100 Hz).
#[derive(Debug, Clone)]
pub struct AcousticFeaturesV2 {
    pub num_frames: usize,
    pub data: Vec<f32>, // length = num_frames * 48
    pub e_tot_db: Vec<f64>,
    pub noise_floor_tot_db: Vec<f64>,
    pub global_profile: GlobalEnergyProfile,
}

/// Extract 48-dim dual-anchor features from arbitrary sample-rate mono PCM.
pub fn extract_features_v2(
    samples: &[f32],
    sample_rate: u32,
    global_profile: Option<GlobalEnergyProfile>,
) -> AcousticFeaturesV2 {
    let x16 = resample_to_16k(samples, sample_rate);
    extract_features_v2_from_clean_16k(&x16, global_profile)
}

/// Extract 48-dim dual-anchor features from DC-removed 16,000 Hz mono PCM.
pub fn extract_features_v2_from_clean_16k(
    x: &[f32],
    global_profile: Option<GlobalEnergyProfile>,
) -> AcousticFeaturesV2 {
    if x.is_empty() {
        return AcousticFeaturesV2 {
            num_frames: 0,
            data: Vec::new(),
            e_tot_db: Vec::new(),
            noise_floor_tot_db: Vec::new(),
            global_profile: global_profile.unwrap_or(GlobalEnergyProfile {
                noise_floor_db: -100.0,
                peak_ref_db: -55.0,
                dynamic_range_db: 0.0,
            }),
        };
    }

    let n = x.len();
    let t_len = ((n + SUB_HOP_SAMPLES) / HOP_SAMPLES).max(1);
    let half_fft = N_FFT / 2;
    let df = (CANONICAL_SAMPLE_RATE as f64) / (N_FFT as f64);

    // Periodic 25 ms Hann window (400 samples)
    let mut hann = [0.0f32; WIN_SAMPLES];
    let mut s_h = 0.0f64;
    for (i, h) in hann.iter_mut().enumerate() {
        let v = 0.5 - 0.5 * (TAU * (i as f64) / (WIN_SAMPLES as f64)).cos();
        *h = v as f32;
        s_h += v * v;
    }
    let power_norm = 1.0 / ((N_FFT as f64) * s_h);

    let mel_bank = build_mel_bank_32();
    let tot_bins: Vec<(usize, f64)> = (0..=half_fft)
        .filter_map(|k| {
            let f = (k as f64) * df;
            if (60.0..=7800.0).contains(&f) {
                Some((k, f))
            } else {
                None
            }
        })
        .collect();
    let vbar_bins: Vec<usize> = (0..=half_fft)
        .filter(|&k| {
            let f = (k as f64) * df;
            (60.0..=350.0).contains(&f)
        })
        .collect();
    let inv_tot_bins = 1.0 / (tot_bins.len() as f64);

    // Store mel_db band-major [NUM_MEL_BANDS_V2][t_len] for cache-friendly P08 tracking
    let mut mel_db_by_band = vec![vec![-100.0f64; t_len]; NUM_MEL_BANDS_V2];
    let mut e_tot = vec![-100.0f64; t_len];
    let mut vbar_ratio = vec![0.0f32; t_len];
    let mut flatness = vec![1.0f32; t_len];
    let mut centroid = vec![0.0f32; t_len];
    let mut sub_e0 = vec![-100.0f64; t_len];
    let mut sub_e1 = vec![-100.0f64; t_len];
    let mut sub_hf0 = vec![-100.0f64; t_len];
    let mut sub_hf1 = vec![-100.0f64; t_len];
    let mut sub_e_mean = vec![-100.0f64; t_len];
    let mut sub_hf_mean = vec![-100.0f64; t_len];
    let mut zcr_norm = vec![0.0f32; t_len];

    let sample_at = |idx: isize| -> f32 {
        if idx >= 0 && (idx as usize) < n {
            x[idx as usize]
        } else {
            0.0
        }
    };

    // Dual-real packed radix-2 FFT
    let mut fft_re = [0.0f32; N_FFT];
    let mut fft_im = [0.0f32; N_FFT];
    let mut p_even = [0.0f64; N_FFT / 2 + 1];
    let mut p_odd = [0.0f64; N_FFT / 2 + 1];

    let mut pair_start = 0usize;
    while pair_start < t_len {
        let has_odd = pair_start + 1 < t_len;
        fft_re.fill(0.0);
        fft_im.fill(0.0);

        let c0 = (pair_start * HOP_SAMPLES + SUB_HOP_SAMPLES) as isize;
        let s0 = c0 - (WIN_SAMPLES as isize) / 2;
        for j in 0..WIN_SAMPLES {
            fft_re[j] = sample_at(s0 + j as isize) * hann[j];
        }

        if has_odd {
            let c1 = ((pair_start + 1) * HOP_SAMPLES + SUB_HOP_SAMPLES) as isize;
            let s1 = c1 - (WIN_SAMPLES as isize) / 2;
            for j in 0..WIN_SAMPLES {
                fft_im[j] = sample_at(s1 + j as isize) * hann[j];
            }
        }

        fft_radix2_inplace(&mut fft_re, &mut fft_im);

        p_even[0] = (fft_re[0] as f64).powi(2) * power_norm;
        p_odd[0] = (fft_im[0] as f64).powi(2) * power_norm;
        p_even[half_fft] = (fft_re[half_fft] as f64).powi(2) * power_norm;
        p_odd[half_fft] = (fft_im[half_fft] as f64).powi(2) * power_norm;

        for kb in 1..half_fft {
            let kp = N_FFT - kb;
            let rk = fft_re[kb] as f64;
            let ik = fft_im[kb] as f64;
            let rkp = fft_re[kp] as f64;
            let ikp = fft_im[kp] as f64;
            let a0 = rk + rkp;
            let b0 = ik - ikp;
            p_even[kb] = 0.5 * (a0 * a0 + b0 * b0) * power_norm;
            if has_odd {
                let a1 = ik + ikp;
                let b1 = rk - rkp;
                p_odd[kb] = 0.5 * (a1 * a1 + b1 * b1) * power_norm;
            }
        }

        let mut store_spec = |t_idx: usize, spec: &[f64]| {
            let mut tot_p = 0.0f64;
            let mut log_sum = 0.0f64;
            let mut freq_num = 0.0f64;
            for &(b, f_hz) in &tot_bins {
                let pb = spec[b];
                tot_p += pb;
                log_sum += (pb + 1e-12).ln();
                freq_num += f_hz * pb;
            }
            e_tot[t_idx] = 10.0 * (tot_p + 1e-10).log10();

            let mut vbar_p = 0.0f64;
            for &b in &vbar_bins {
                vbar_p += spec[b];
            }
            vbar_ratio[t_idx] = (vbar_p / (tot_p + 1e-12)).clamp(0.0, 1.0) as f32;

            let geom = (log_sum * inv_tot_bins).exp();
            let arith = tot_p * inv_tot_bins + 1e-12;
            flatness[t_idx] = (geom / arith).clamp(0.0, 1.0) as f32;

            centroid[t_idx] = ((freq_num / (tot_p + 1e-12)) / 7800.0).clamp(0.0, 1.0) as f32;

            for (b_idx, weights) in mel_bank.iter().enumerate() {
                let mut ms = 0.0f64;
                for &(bin, w) in weights {
                    ms += w * spec[bin];
                }
                mel_db_by_band[b_idx][t_idx] = 10.0 * (ms + 1e-10).log10();
            }
        };

        store_spec(pair_start, &p_even);
        if has_odd {
            store_spec(pair_start + 1, &p_odd);
        }

        pair_start += 2;
    }

    // 5 ms subframes & 25 ms ZCR
    let inv_sub = 1.0 / (SUB_HOP_SAMPLES as f64);
    for t in 0..t_len {
        let base0 = (t * HOP_SAMPLES) as isize;
        let base1 = base0 + (SUB_HOP_SAMPLES as isize);

        let mut e0 = 0.0f64;
        let mut hf0 = 0.0f64;
        for i in 0..SUB_HOP_SAMPLES {
            let cur = sample_at(base0 + i as isize) as f64;
            let prev = sample_at(base0 + i as isize - 1) as f64;
            e0 += cur * cur;
            let d = cur - prev;
            hf0 += d * d;
        }
        let mut e1 = 0.0f64;
        let mut hf1 = 0.0f64;
        for i in 0..SUB_HOP_SAMPLES {
            let cur = sample_at(base1 + i as isize) as f64;
            let prev = sample_at(base1 + i as isize - 1) as f64;
            e1 += cur * cur;
            let d = cur - prev;
            hf1 += d * d;
        }

        let se0 = 10.0 * (e0 * inv_sub + 1e-10).log10();
        let se1 = 10.0 * (e1 * inv_sub + 1e-10).log10();
        let sh0 = 10.0 * (hf0 * inv_sub + 1e-10).log10();
        let sh1 = 10.0 * (hf1 * inv_sub + 1e-10).log10();
        sub_e0[t] = se0;
        sub_e1[t] = se1;
        sub_hf0[t] = sh0;
        sub_hf1[t] = sh1;
        sub_e_mean[t] = 0.5 * (se0 + se1);
        sub_hf_mean[t] = 0.5 * (sh0 + sh1);

        // 25 ms ZCR
        let c = (t * HOP_SAMPLES + SUB_HOP_SAMPLES) as isize;
        let s = c - (WIN_SAMPLES as isize) / 2;
        let mut prev = sample_at(s);
        let mut crossings = 0u32;
        for j in 1..WIN_SAMPLES {
            let cur = sample_at(s + j as isize);
            if (prev >= 0.0 && cur < 0.0) || (prev < 0.0 && cur >= 0.0) {
                crossings += 1;
            }
            prev = cur;
        }
        let zcr = (crossings as f64) / ((WIN_SAMPLES - 1) as f64);
        zcr_norm[t] = (zcr / 0.5).clamp(0.0, 1.0) as f32;
    }

    // Dual-anchor statistics: per-band symmetric +/-4s P08 noise floor + global peak profile
    let anchors = build_anchor_indices(t_len);
    let mut scratch = Vec::with_capacity(NOISE_FLOOR_HALF_WIN * 2 + 1);
    let mut n_mel_by_band = Vec::with_capacity(NUM_MEL_BANDS_V2);
    for b in 0..NUM_MEL_BANDS_V2 {
        n_mel_by_band.push(compute_sliding_p08_1d(&mel_db_by_band[b], &anchors, &mut scratch));
    }
    let n_tot = compute_sliding_p08_1d(&e_tot, &anchors, &mut scratch);
    let n_sub_e = compute_sliding_p08_1d(&sub_e_mean, &anchors, &mut scratch);
    let n_hf = compute_sliding_p08_1d(&sub_hf_mean, &anchors, &mut scratch);

    let profile = global_profile.unwrap_or_else(|| GlobalEnergyProfile::from_e_tot(&e_tot));
    let global_peak_ref = profile.peak_ref_db.clamp(-55.0, 0.0);

    // Noise-floor-gated 4 kHz decimated autocorrelation voicing (fixes e_ref-40 weak-speech bug!)
    const DECIM: usize = 4;
    const N_P: usize = 120;
    const TAU_MIN: usize = 8; // floor(4000 / 450)
    const TAU_MAX: usize = 54; // ceil(4000 / 75)
    let mut u = [0.0f64; N_P];
    let mut voicing = vec![0.0f32; t_len];

    for t in 0..t_len {
        if e_tot[t] <= n_tot[t] + 3.0 || e_tot[t] <= -68.0 {
            voicing[t] = 0.0;
            continue;
        }
        let center = (t * HOP_SAMPLES + SUB_HOP_SAMPLES) as isize;
        let win_start = center - ((N_P * DECIM) as isize) / 2;
        for (i, slot) in u.iter_mut().enumerate() {
            let base = win_start + (i * DECIM) as isize;
            let acc = (sample_at(base) as f64)
                + (sample_at(base + 1) as f64)
                + (sample_at(base + 2) as f64)
                + (sample_at(base + 3) as f64);
            *slot = acc * 0.25;
        }
        let mut r_max = 0.0f64;
        for tau in TAU_MIN..=TAU_MAX {
            let len = N_P - tau;
            let mut num = 0.0f64;
            let mut e1 = 0.0f64;
            let mut e2 = 0.0f64;
            for j in 0..len {
                let a = u[j];
                let b = u[j + tau];
                num += a * b;
                e1 += a * a;
                e2 += b * b;
            }
            let r = num / (e1 * e2 + 1e-12).sqrt();
            if r > r_max {
                r_max = r;
            }
        }
        voicing[t] = ((r_max - 0.35) / 0.40).clamp(0.0, 1.0) as f32;
    }

    // Assemble final [T, 48] feature matrix
    let mut data = vec![0.0f32; t_len * FEATURE_DIM_V2];
    for t in 0..t_len {
        let row = &mut data[t * FEATURE_DIM_V2..(t + 1) * FEATURE_DIM_V2];
        for b in 0..NUM_MEL_BANDS_V2 {
            row[b] = snr_norm(mel_db_by_band[b][t], n_mel_by_band[b][t]);
        }

        // ch[32..36]: abs energy, full-band local SNR, rel global peak, 60-350 Hz voicing bar ratio
        row[32] = ((e_tot[t].clamp(-70.0, 0.0) + 70.0) / 70.0) as f32;
        row[33] = snr_norm(e_tot[t], n_tot[t]);
        row[34] = (((e_tot[t] - global_peak_ref).clamp(-55.0, 5.0) + 25.0) / 30.0) as f32;
        row[35] = vbar_ratio[t];

        // ch[36..42]: 5 ms subframe transients
        row[36] = snr_norm(sub_e0[t], n_sub_e[t]);
        row[37] = snr_norm(sub_e1[t], n_sub_e[t]);
        row[38] = snr_norm(sub_hf0[t], n_hf[t]);
        row[39] = snr_norm(sub_hf1[t], n_hf[t]);
        row[40] = if t > 0 {
            ((sub_e0[t] - sub_e1[t - 1]).clamp(0.0, 30.0) / 30.0) as f32
        } else {
            0.0
        };
        row[41] = ((sub_e1[t] - sub_e0[t]).clamp(0.0, 30.0) / 30.0) as f32;

        // ch[43]: raw Mel high/low spectral tilt (bands 20..32 minus 0..8)
        let mut hi_sum = 0.0f64;
        for b in 20..32 {
            hi_sum += mel_db_by_band[b][t];
        }
        let mut lo_sum = 0.0f64;
        for b in 0..8 {
            lo_sum += mel_db_by_band[b][t];
        }
        row[43] = (((hi_sum / 12.0 - lo_sum / 8.0) / 30.0).clamp(-1.0, 1.0)) as f32;

        row[44] = zcr_norm[t];
        row[45] = voicing[t];
        row[46] = flatness[t];
        row[47] = centroid[t];
    }

    // ch[42]: positive Mel SNR spectral flux
    for t in 1..t_len {
        let prev_off = (t - 1) * FEATURE_DIM_V2;
        let cur_off = t * FEATURE_DIM_V2;
        let mut sq = 0.0f32;
        for b in 0..NUM_MEL_BANDS_V2 {
            let d = (data[cur_off + b] - data[prev_off + b]).max(0.0);
            sq += d * d;
        }
        data[cur_off + 42] = (sq.sqrt() / 3.0).clamp(0.0, 1.0);
    }

    AcousticFeaturesV2 {
        num_frames: t_len,
        data,
        e_tot_db: e_tot,
        noise_floor_tot_db: n_tot,
        global_profile: profile,
    }
}
