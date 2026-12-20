//! 100% On-Device Pure-Rust Frozen-Trunk Head Fine-Tuning for `TGrid-Seg 2.0` (`SegNetV2`)
//! and `TGrid-VAD 1.0` (`VadNetV2`).
//!
//! Zero external ML dependencies; compiles identically on native desktop and `wasm32-unknown-unknown`.
//! Frozen trunks are evaluated ONCE per sample during `add_sample()`, and incremental epoch-by-epoch
//! sessions (`prepare()` -> loop `step_epoch()` -> `finish()`) optimize only the lightweight head
//! layers with analytical backpropagation, Focal BCE + Teacher KD + L2 anchor to pretrained weights,
//! AdamW with global gradient norm clipping, holdout validation checkpointing, and exact INT8
//! `.tgnn v2` re-quantization with honest post-quantization score reporting.

use crate::nn::features_v2::{extract_features_v2, prescan_global_energy_profile};
use crate::nn::tgnn_v2::{
    LayerWeightsF32, SegHeadWeightsF32, SegNetV2, VadHeadWeightsF32, VadNetV2, SEG_V2_OUT_DIM,
};
use serde::{Deserialize, Serialize};
use std::f32::consts::PI;
use std::sync::Arc;

// =========================================================================
// Public Configuration, Progress, and Output Types
// =========================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum FinetuneIntensity {
    Conservative,
    Balanced,
    Thorough,
}

impl Default for FinetuneIntensity {
    fn default() -> Self {
        Self::Balanced
    }
}

impl FinetuneIntensity {
    /// Returns `(total_epochs, base_lr, l2_anchor_lambda)`.
    pub fn hyperparams(self) -> (usize, f32, f32) {
        match self {
            FinetuneIntensity::Conservative => (12, 8e-4, 2e-2),
            FinetuneIntensity::Balanced => (20, 1.2e-3, 1e-2),
            FinetuneIntensity::Thorough => (30, 1.8e-3, 5e-3),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct SegFinetuneConfig {
    pub intensity: FinetuneIntensity,
    pub blank_is_silence: bool,
    pub train_phone: bool,
    pub train_syl: bool,
}

impl Default for SegFinetuneConfig {
    fn default() -> Self {
        Self {
            intensity: FinetuneIntensity::Balanced,
            blank_is_silence: false,
            train_phone: true,
            train_syl: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct VadFinetuneConfig {
    pub intensity: FinetuneIntensity,
    pub blank_is_silence: bool,
}

impl Default for VadFinetuneConfig {
    fn default() -> Self {
        Self {
            intensity: FinetuneIntensity::Balanced,
            blank_is_silence: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SampleStats {
    pub num_frames: usize,
    pub speech_sec: f64,
    pub phone_boundary_count: usize,
    pub syl_boundary_count: usize,
    pub valid_frames: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PrepareSummary {
    pub total_samples: usize,
    pub train_frames: usize,
    pub val_frames: usize,
    pub total_epochs: usize,
    pub before_score: f64,
    pub speech_sec: f64,
    pub boundary_count: usize,
    pub train_phone_active: bool,
    pub train_syl_active: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EpochStepMetrics {
    pub epoch: usize,
    pub total_epochs: usize,
    pub train_loss: f32,
    pub val_score: f64,
    pub best_val_score: f64,
    pub is_best: bool,
    pub done: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FinetuneOutput {
    pub tgnn_bytes: Vec<u8>,
    pub before_score: f64,
    pub after_score: f64,
    pub speech_sec: f64,
    pub boundary_count: usize,
    pub file_count: usize,
    pub improved: bool,
}

// =========================================================================
// Deterministic PRNG (Zero external dependencies, WASM-safe)
// =========================================================================

#[derive(Debug, Clone)]
struct DetRng {
    state: u64,
}

impl DetRng {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut z = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        self.state = z;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[-1.0, 1.0]`.
    #[inline]
    fn next_signed_f32(&mut self) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
        2.0 * u - 1.0
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        let n = slice.len();
        if n <= 1 {
            return;
        }
        for i in (1..n).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

// =========================================================================
// Math, Losses, and Analytical Gradients
// =========================================================================

#[inline(always)]
fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline(always)]
fn bce_with_logits(logit: f32, target: f32) -> f32 {
    let abs_z = logit.abs();
    logit.max(0.0) - logit * target + (-abs_z).exp().ln_1p()
}

/// Numerically stable BCE with logits and exact derivative w.r.t. `logit`.
#[inline(always)]
fn bce_with_logits_and_grad(logit: f32, target: f32) -> (f32, f32) {
    let p = sigmoid_f32(logit);
    let loss = bce_with_logits(logit, target);
    (loss, p - target)
}

/// Focal BCE for soft targets `y in [0, 1]`:
///   `L(z, y) = w(y) * |p - y|^gamma * BCE(z, y)`
/// where `w(y) = 1 + (pos_weight - 1) * y` and `p = sigmoid(z)`.
/// Returns exact `(loss, dL/dz)`.
#[inline(always)]
fn focal_bce_loss_and_grad(logit: f32, target: f32, gamma: f32, pos_weight: f32) -> (f32, f32) {
    let p = sigmoid_f32(logit);
    let bce = bce_with_logits(logit, target);
    let w = 1.0 + (pos_weight - 1.0) * target;
    let diff = p - target;
    let abs_diff = diff.abs();

    if abs_diff < 1e-7 {
        return (0.0, 0.0);
    }

    let focal = abs_diff.powf(gamma);
    let loss = w * focal * bce;

    let dfocal_dp = gamma * abs_diff.powf(gamma - 1.0) * diff.signum();
    let dp_dz = p * (1.0 - p);
    let grad = w * (focal * diff + dfocal_dp * dp_dz * bce);
    (loss, grad)
}

/// Soft Dice loss on sigmoid probabilities over valid frames in a mini-batch:
///   `L_dice = 1 - (2 * sum(p*y) + eps) / (sum(p) + sum(y) + eps)`
/// Accumulates `weight * dL_dice / dlogit[i]` into `out_grads[i]`.
fn soft_dice_loss_and_grads(
    logits: &[f32],
    targets: &[f32],
    valid: &[bool],
    out_grads: &mut [f32],
    weight: f32,
) -> f32 {
    const EPS: f32 = 1.0;
    let n = logits.len();
    let mut sum_inter = 0.0f64;
    let mut sum_p = 0.0f64;
    let mut sum_y = 0.0f64;
    let mut valid_cnt = 0usize;

    for i in 0..n {
        if !valid[i] {
            continue;
        }
        let p = sigmoid_f32(logits[i]) as f64;
        let y = targets[i] as f64;
        sum_inter += p * y;
        sum_p += p;
        sum_y += y;
        valid_cnt += 1;
    }

    if valid_cnt == 0 {
        return 0.0;
    }

    let num = 2.0 * sum_inter + (EPS as f64);
    let den = sum_p + sum_y + (EPS as f64);
    let inv_den2 = 1.0 / (den * den);
    let loss = (1.0 - num / den) as f32;

    for i in 0..n {
        if !valid[i] {
            continue;
        }
        let p = sigmoid_f32(logits[i]) as f64;
        let y = targets[i] as f64;
        let dl_dp = (num - 2.0 * y * den) * inv_den2;
        let dp_dz = p * (1.0 - p);
        out_grads[i] += weight * ((dl_dp * dp_dz) as f32);
    }

    loss * weight
}

#[inline(always)]
fn dot_f32_unrolled(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0usize;
    let n4 = n & !3;
    while i < n4 {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut acc = (s0 + s1) + (s2 + s3);
    while i < n {
        acc += a[i] * b[i];
        i += 1;
    }
    acc
}

#[inline(always)]
fn axpy_f32_unrolled(dst: &mut [f32], src: &[f32], alpha: f32) {
    let n = dst.len().min(src.len());
    let mut i = 0usize;
    let n4 = n & !3;
    while i < n4 {
        dst[i] += alpha * src[i];
        dst[i + 1] += alpha * src[i + 1];
        dst[i + 2] += alpha * src[i + 2];
        dst[i + 3] += alpha * src[i + 3];
        i += 4;
    }
    while i < n {
        dst[i] += alpha * src[i];
        i += 1;
    }
}

// =========================================================================
// Optimizer: AdamW + L2 Anchor + Global Gradient Norm Clipping
// =========================================================================

#[derive(Debug, Clone)]
struct LayerGrads {
    dw: Vec<f32>,
    db: Vec<f32>,
}

impl LayerGrads {
    fn zeros_like(layer: &LayerWeightsF32) -> Self {
        Self {
            dw: vec![0.0f32; layer.weights.len()],
            db: vec![0.0f32; layer.biases.len()],
        }
    }

    fn zero_out(&mut self) {
        self.dw.fill(0.0);
        self.db.fill(0.0);
    }

    fn add_l2_anchor(&mut self, cur: &LayerWeightsF32, anchor: &LayerWeightsF32, lambda: f32) {
        if lambda <= 0.0 {
            return;
        }
        for i in 0..cur.weights.len() {
            self.dw[i] += lambda * (cur.weights[i] - anchor.weights[i]);
        }
        let b_lambda = lambda * 0.1;
        for i in 0..cur.biases.len() {
            self.db[i] += b_lambda * (cur.biases[i] - anchor.biases[i]);
        }
    }

    fn sq_norm(&self) -> f64 {
        let mut s = 0.0f64;
        for &v in &self.dw {
            s += (v as f64) * (v as f64);
        }
        for &v in &self.db {
            s += (v as f64) * (v as f64);
        }
        s
    }

    fn scale(&mut self, factor: f32) {
        for v in &mut self.dw {
            *v *= factor;
        }
        for v in &mut self.db {
            *v *= factor;
        }
    }
}

#[derive(Debug, Clone)]
struct AdamState {
    m_w: Vec<f32>,
    v_w: Vec<f32>,
    m_b: Vec<f32>,
    v_b: Vec<f32>,
    step: u64,
}

impl AdamState {
    fn new(layer: &LayerWeightsF32) -> Self {
        Self {
            m_w: vec![0.0f32; layer.weights.len()],
            v_w: vec![0.0f32; layer.weights.len()],
            m_b: vec![0.0f32; layer.biases.len()],
            v_b: vec![0.0f32; layer.biases.len()],
            step: 0,
        }
    }

    fn apply_step(&mut self, layer: &mut LayerWeightsF32, grads: &LayerGrads, lr: f32) {
        const BETA1: f32 = 0.9;
        const BETA2: f32 = 0.999;
        const EPS: f32 = 1e-8;

        self.step += 1;
        let t = self.step as f64;
        let bc1 = (1.0 - (BETA1 as f64).powf(t)) as f32;
        let bc2 = (1.0 - (BETA2 as f64).powf(t)) as f32;
        let step_size = lr / bc1;
        let inv_sqrt_bc2 = 1.0 / bc2.sqrt();

        for i in 0..layer.weights.len() {
            let g = grads.dw[i];
            let m = BETA1 * self.m_w[i] + (1.0 - BETA1) * g;
            let v = BETA2 * self.v_w[i] + (1.0 - BETA2) * g * g;
            self.m_w[i] = m;
            self.v_w[i] = v;
            let denom = v.sqrt() * inv_sqrt_bc2 + EPS;
            layer.weights[i] -= step_size * m / denom;
        }
        for i in 0..layer.biases.len() {
            let g = grads.db[i];
            let m = BETA1 * self.m_b[i] + (1.0 - BETA1) * g;
            let v = BETA2 * self.v_b[i] + (1.0 - BETA2) * g * g;
            self.m_b[i] = m;
            self.v_b[i] = v;
            let denom = v.sqrt() * inv_sqrt_bc2 + EPS;
            layer.biases[i] -= step_size * m / denom;
        }
    }
}

fn clip_two_layer_grads(g0: &mut LayerGrads, g1: &mut LayerGrads, max_norm: f32) {
    let norm = (g0.sq_norm() + g1.sq_norm()).sqrt() as f32;
    if norm > max_norm && norm.is_finite() {
        let scale = max_norm / norm;
        g0.scale(scale);
        g1.scale(scale);
    }
}

#[inline]
fn scheduled_lr(base_lr: f32, epoch_zero_based: usize, total_epochs: usize) -> f32 {
    if total_epochs <= 1 {
        return base_lr;
    }
    // 1-epoch gentle warmup when total_epochs >= 6, then cosine decay to 0.1 * base_lr
    if total_epochs >= 6 && epoch_zero_based == 0 {
        return base_lr * 0.5;
    }
    let progress = (epoch_zero_based as f32) / ((total_epochs - 1) as f32);
    let cosine = 0.5 * (1.0 + (PI * progress).cos());
    base_lr * (0.10 + 0.90 * cosine)
}

// =========================================================================
// Exact 2-Layer Head Forward & Backward Kernels
// =========================================================================

/// Forward pass of a 2-layer Conv1d(k=3, replicate pad) + ReLU6 -> Pointwise1d(k=1) head
/// on a single frame `t` using its 3 replicate-padded trunk input frames `[x_prev, x_cur, x_next]`
/// packed contiguously into `patch` of length `3 * c_in`.
/// Stores pre-activation `z_out[c_mid]`, post-ReLU6 `h_out[c_mid]`, and logits `y_out[c_out]`.
fn conv_k3_head_forward_frame(
    patch: &[f32],
    l0: &LayerWeightsF32,
    l1: &LayerWeightsF32,
    z_out: &mut [f32],
    h_out: &mut [f32],
    y_out: &mut [f32],
) {
    let row0 = l0.kernel * l0.c_in;
    let c_mid = l0.c_out;
    let c_out = l1.c_out;

    for o in 0..c_mid {
        let w_row = &l0.weights[o * row0..(o + 1) * row0];
        let z = dot_f32_unrolled(patch, w_row) + l0.biases[o];
        z_out[o] = z;
        h_out[o] = z.clamp(0.0, 6.0);
    }
    for m in 0..c_out {
        let w_row = &l1.weights[m * c_mid..(m + 1) * c_mid];
        y_out[m] = dot_f32_unrolled(h_out, w_row) + l1.biases[m];
    }
}

/// Exact analytical backward pass for `conv_k3_head_forward_frame` on a single frame.
/// Accumulates gradients into `g0` and `g1`.
fn conv_k3_head_backward_frame(
    patch: &[f32],
    l1: &LayerWeightsF32,
    z_mid: &[f32],
    h_mid: &[f32],
    dy: &[f32],
    g0: &mut LayerGrads,
    g1: &mut LayerGrads,
    dh_scratch: &mut [f32],
) {
    let c_mid = l1.c_in;
    let c_out = l1.c_out;
    let row0 = patch.len();

    dh_scratch.fill(0.0);
    for m in 0..c_out {
        let dym = dy[m];
        if dym == 0.0 {
            continue;
        }
        g1.db[m] += dym;
        let dw1_row = &mut g1.dw[m * c_mid..(m + 1) * c_mid];
        axpy_f32_unrolled(dw1_row, h_mid, dym);
        let w1_row = &l1.weights[m * c_mid..(m + 1) * c_mid];
        axpy_f32_unrolled(dh_scratch, w1_row, dym);
    }

    for o in 0..c_mid {
        let z = z_mid[o];
        if z > 0.0 && z < 6.0 {
            let dzo = dh_scratch[o];
            if dzo != 0.0 {
                g0.db[o] += dzo;
                let dw0_row = &mut g0.dw[o * row0..(o + 1) * row0];
                axpy_f32_unrolled(dw0_row, patch, dzo);
            }
        }
    }
}

/// Forward pass of a 2-layer Pointwise1d + ReLU6 -> Pointwise1d head on a single frame.
fn pw_head_forward_frame(
    x: &[f32],
    l0: &LayerWeightsF32,
    l1: &LayerWeightsF32,
    z_out: &mut [f32],
    h_out: &mut [f32],
    y_out: &mut [f32],
) {
    let c_in = l0.c_in;
    let c_mid = l0.c_out;
    let c_out = l1.c_out;

    for o in 0..c_mid {
        let w_row = &l0.weights[o * c_in..(o + 1) * c_in];
        let z = dot_f32_unrolled(x, w_row) + l0.biases[o];
        z_out[o] = z;
        h_out[o] = z.clamp(0.0, 6.0);
    }
    for m in 0..c_out {
        let w_row = &l1.weights[m * c_mid..(m + 1) * c_mid];
        y_out[m] = dot_f32_unrolled(h_out, w_row) + l1.biases[m];
    }
}

/// Exact analytical backward pass for `pw_head_forward_frame` on a single frame.
fn pw_head_backward_frame(
    x: &[f32],
    l1: &LayerWeightsF32,
    z_mid: &[f32],
    h_mid: &[f32],
    dy: &[f32],
    g0: &mut LayerGrads,
    g1: &mut LayerGrads,
    dh_scratch: &mut [f32],
) {
    let c_in = x.len();
    let c_mid = l1.c_in;
    let c_out = l1.c_out;

    dh_scratch.fill(0.0);
    for m in 0..c_out {
        let dym = dy[m];
        if dym == 0.0 {
            continue;
        }
        g1.db[m] += dym;
        let dw1_row = &mut g1.dw[m * c_mid..(m + 1) * c_mid];
        axpy_f32_unrolled(dw1_row, h_mid, dym);
        let w1_row = &l1.weights[m * c_mid..(m + 1) * c_mid];
        axpy_f32_unrolled(dh_scratch, w1_row, dym);
    }

    for o in 0..c_mid {
        let z = z_mid[o];
        if z > 0.0 && z < 6.0 {
            let dzo = dh_scratch[o];
            if dzo != 0.0 {
                g0.db[o] += dzo;
                let dw0_row = &mut g0.dw[o * c_in..(o + 1) * c_in];
                axpy_f32_unrolled(dw0_row, x, dzo);
            }
        }
    }
}

/// Pack replicate-padded 3-frame patch `[t-1, t, t+1]` from `trunk [T * c_in]` with optional jitter.
fn fill_conv_k3_patch(
    trunk: &[f32],
    n_frames: usize,
    c_in: usize,
    t: usize,
    jitter_amp: f32,
    rng: Option<&mut DetRng>,
    patch: &mut [f32],
) {
    let t0 = t.saturating_sub(1);
    let t1 = t;
    let t2 = (t + 1).min(n_frames - 1);
    patch[0..c_in].copy_from_slice(&trunk[t0 * c_in..(t0 + 1) * c_in]);
    patch[c_in..2 * c_in].copy_from_slice(&trunk[t1 * c_in..(t1 + 1) * c_in]);
    patch[2 * c_in..3 * c_in].copy_from_slice(&trunk[t2 * c_in..(t2 + 1) * c_in]);
    if jitter_amp > 0.0 {
        if let Some(r) = rng {
            for v in patch.iter_mut() {
                *v += r.next_signed_f32() * jitter_amp;
            }
        }
    }
}

// =========================================================================
// Validation Metrics (Boundary F1@20ms & Frame VAD F1)
// =========================================================================

/// Peak-pick predicted boundary timestamps from a probability curve on a uniform grid
/// with step `hop_sec` and frame-0 center `origin_center_sec`, applying NMS separation `min_gap_sec`.
fn pick_boundary_peaks(
    probs: &[f32],
    valid: &[bool],
    origin_center_sec: f64,
    hop_sec: f64,
    threshold: f32,
    min_gap_sec: f64,
) -> Vec<f64> {
    let n = probs.len();
    if n == 0 {
        return Vec::new();
    }
    let mut cands: Vec<(f64, f32)> = Vec::new();
    for i in 0..n {
        if !valid[i] {
            continue;
        }
        let y = probs[i];
        if y < threshold {
            continue;
        }
        let prev = if i > 0 { probs[i - 1] } else { 0.0 };
        let next = if i + 1 < n { probs[i + 1] } else { 0.0 };
        if y < prev || y < next || (i > 0 && i + 1 < n && y == prev && y == next) {
            continue;
        }
        let delta = if i > 0 && i + 1 < n {
            let denom = (prev as f64) - 2.0 * (y as f64) + (next as f64);
            if denom < -1e-7 {
                (0.5 * ((prev as f64) - (next as f64)) / denom).clamp(-0.5, 0.5)
            } else {
                0.0
            }
        } else {
            0.0
        };
        let t = origin_center_sec + ((i as f64) + delta) * hop_sec;
        cands.push((t, y));
    }

    // Greedy NMS strongest-first
    cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.total_cmp(&b.0)));
    let mut kept: Vec<f64> = Vec::with_capacity(cands.len());
    for (t, _) in cands {
        if kept.iter().all(|&kt| (kt - t).abs() >= min_gap_sec) {
            kept.push(t);
        }
    }
    kept.sort_by(|a, b| a.total_cmp(b));
    kept
}

/// Greedy closest-pair 1-to-1 matching within `tol_sec` (default 20 ms = 0.020 s).
/// Returns `(matched, pred_count, gt_count)`.
fn match_boundaries_within_tol(preds: &[f64], gts: &[f64], tol_sec: f64) -> (usize, usize, usize) {
    if preds.is_empty() || gts.is_empty() {
        return (0, preds.len(), gts.len());
    }
    let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
    for (pi, &pt) in preds.iter().enumerate() {
        for (gi, &gt) in gts.iter().enumerate() {
            let d = (pt - gt).abs();
            if d <= tol_sec {
                pairs.push((d, pi, gi));
            }
        }
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut used_p = vec![false; preds.len()];
    let mut used_g = vec![false; gts.len()];
    let mut matched = 0usize;
    for (_, pi, gi) in pairs {
        if !used_p[pi] && !used_g[gi] {
            used_p[pi] = true;
            used_g[gi] = true;
            matched += 1;
        }
    }
    (matched, preds.len(), gts.len())
}

fn f1_percent(tp: usize, pred: usize, gt: usize) -> f64 {
    if gt == 0 && pred == 0 {
        return 100.0;
    }
    if tp == 0 {
        return 0.0;
    }
    let p = (tp as f64) / (pred as f64);
    let r = (tp as f64) / (gt as f64);
    (2.0 * p * r / (p + r)) * 100.0
}

// =========================================================================
// Chunked Extraction & Session Memory Budget Helpers
// =========================================================================

/// Chunk length for trunk/BiGRU feature extraction (30.0 s at 100 Hz; even for 50 Hz BiGRU parity).
const CHUNK_FRAMES: usize = 3_000;
/// Left/right overlap context per chunk (1.5 s at 100 Hz; even for 50 Hz BiGRU parity).
const OVERLAP_FRAMES: usize = 150;
/// Hard total-frame budget per fine-tuning session (20 min @ 100 Hz -> ~72 MB Seg / ~33 MB VAD),
/// keeping WASM32 linear memory well under ~150 MB even on 30-60 min recordings.
const MAX_SESSION_FRAMES: usize = 120_000;
/// Even block granularity (5.0 s @ 100 Hz) when compacting previously cached samples.
const COMPACT_BLOCK_FRAMES: usize = 500;
/// Frozen teacher silence confidence threshold for VAD pseudo-negative mining when `blank_is_silence == false`.
const VAD_PSEUDO_NEG_TEACHER_TH: f32 = 0.12;

/// Predicts the exact 100 Hz frame count that `extract_features_v2(pcm, sample_rate, ...)` produces
/// without allocating resampled buffers.
fn expected_features_v2_frames(pcm_len: usize, sample_rate: u32) -> usize {
    if pcm_len == 0 || sample_rate == 0 {
        return 0;
    }
    let n16 = if sample_rate == 16_000 {
        pcm_len
    } else {
        ((pcm_len as f64) * 16_000.0 / (sample_rate as f64))
            .round()
            .max(1.0) as usize
    };
    ((n16 + 80) / 160).max(1)
}

/// Partition `[0, total_frames)` into contiguous even-aligned blocks and, when `total_frames > frame_cap`,
/// deterministically subsample blocks (prioritizing annotated blocks) so total kept frames `<= frame_cap`.
///
/// Every returned `(f_lo, f_hi)` satisfies `f_lo % 2 == 0` and every non-last block has even length,
/// guaranteeing exact 50 Hz BiGRU phase alignment across concatenated chunks.
fn select_chunk_ranges<F>(
    total_frames: usize,
    frame_cap: usize,
    preferred_block_frames: usize,
    block_has_annotation: F,
) -> Vec<(usize, usize)>
where
    F: Fn(usize, usize) -> bool,
{
    if total_frames == 0 || frame_cap == 0 {
        return Vec::new();
    }

    let eff_cap = frame_cap.min(total_frames);
    let step = if total_frames <= frame_cap {
        preferred_block_frames.max(2) & !1
    } else if eff_cap >= preferred_block_frames {
        preferred_block_frames.max(2) & !1
    } else {
        // Use a smaller even block so multiple strided segments fit within `eff_cap`
        let half = (eff_cap / 2).max(2);
        let chosen_step = if eff_cap >= COMPACT_BLOCK_FRAMES * 2 {
            half.min(preferred_block_frames).max(COMPACT_BLOCK_FRAMES)
        } else {
            eff_cap.max(2)
        };
        (chosen_step.min(eff_cap.max(2)) & !1).max(2)
    };

    let mut blocks: Vec<(usize, usize)> = Vec::new();
    let mut f = 0usize;
    while f < total_frames {
        let hi = (f + step).min(total_frames);
        blocks.push((f, hi));
        f = hi;
    }

    if total_frames <= frame_cap {
        return blocks;
    }

    let max_blocks = (eff_cap / step).max(1).min(blocks.len());
    if max_blocks >= blocks.len() {
        return blocks;
    }

    let mut ann_indices = Vec::new();
    let mut bg_indices = Vec::new();
    for (idx, &(lo, hi)) in blocks.iter().enumerate() {
        if block_has_annotation(lo, hi) {
            ann_indices.push(idx);
        } else {
            bg_indices.push(idx);
        }
    }

    let mut chosen: Vec<usize> = Vec::with_capacity(max_blocks);
    if ann_indices.is_empty() {
        for i in 0..max_blocks {
            chosen.push((i * blocks.len()) / max_blocks);
        }
    } else if ann_indices.len() >= max_blocks {
        for i in 0..max_blocks {
            chosen.push(ann_indices[(i * ann_indices.len()) / max_blocks]);
        }
    } else {
        chosen.extend_from_slice(&ann_indices);
        let need_bg = (max_blocks - chosen.len()).min(bg_indices.len());
        for i in 0..need_bg {
            chosen.push(bg_indices[(i * bg_indices.len()) / need_bg]);
        }
    }

    chosen.sort_unstable();
    chosen.dedup();
    chosen.into_iter().map(|i| blocks[i]).collect()
}

/// Map sorted original timestamps (sec) into the packed timeline of `ranges` `(f_lo, f_hi)` (100 Hz).
fn remap_bounds_to_ranges(bounds: &[f64], ranges: &[(usize, usize)]) -> Vec<f64> {
    let total_packed: usize = ranges.iter().map(|&(lo, hi)| hi - lo).sum();
    let total_dur = (total_packed as f64) * 0.010;
    let mut out = Vec::new();
    let mut packed_lo = 0usize;
    let last_idx = ranges.len().saturating_sub(1);
    for (idx, &(f_lo, f_hi)) in ranges.iter().enumerate() {
        let c_lo = (f_lo as f64) * 0.010;
        let c_hi = (f_hi as f64) * 0.010;
        let packed_base = (packed_lo as f64) * 0.010;
        for &b in bounds {
            if !b.is_finite() {
                continue;
            }
            let in_range = if idx == last_idx {
                b >= c_lo && b <= c_hi
            } else {
                b >= c_lo && b < c_hi
            };
            if in_range {
                let mapped = packed_base + (b - c_lo);
                if mapped > 1e-4 && mapped < total_dur - 1e-4 {
                    out.push(mapped);
                }
            }
        }
        packed_lo += f_hi - f_lo;
    }
    out.sort_by(|a, b| a.total_cmp(b));
    out.dedup_by(|a, b| (*a - *b).abs() < 1e-4);
    out
}

/// Map original speech spans `(s0, s1)` (sec) into the packed timeline of `ranges` `(f_lo, f_hi)` (100 Hz).
fn remap_spans_to_ranges(spans: &[(f64, f64)], ranges: &[(usize, usize)]) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    let mut packed_lo = 0usize;
    for &(f_lo, f_hi) in ranges {
        let c_lo = (f_lo as f64) * 0.010;
        let c_hi = (f_hi as f64) * 0.010;
        let packed_base = (packed_lo as f64) * 0.010;
        for &(s0, s1) in spans {
            if !s0.is_finite() || !s1.is_finite() || s1 <= s0 {
                continue;
            }
            let ov0 = s0.max(c_lo);
            let ov1 = s1.min(c_hi);
            if ov1 > ov0 + 1e-6 {
                out.push((packed_base + (ov0 - c_lo), packed_base + (ov1 - c_lo)));
            }
        }
        packed_lo += f_hi - f_lo;
    }
    out
}

/// Compute non-contiguous seam frame offsets in the packed timeline of `ranges`.
fn collect_noncontiguous_seams(ranges: &[(usize, usize)]) -> Vec<usize> {
    let mut seams = Vec::new();
    let mut packed_lo = 0usize;
    let mut prev_hi: Option<usize> = None;
    for &(f_lo, f_hi) in ranges {
        if let Some(ph) = prev_hi {
            if f_lo != ph {
                seams.push(packed_lo);
            }
        }
        packed_lo += f_hi - f_lo;
        prev_hi = Some(f_hi);
    }
    seams
}

// =========================================================================
// SegFinetuneSession (TGrid-Seg 2.0 Frozen-Trunk Head Trainer)
// =========================================================================

struct SegCachedSample {
    num_frames: usize,
    trunk_dim: usize,
    trunk: Vec<f32>,          // [T * 144]
    teacher_logits: Vec<f32>, // [T * 3] -> [phone_0, phone_1, syl]
    phone_targets: Vec<f32>,  // [T * 2] soft Gaussian (sigma = 5ms)
    syl_targets: Vec<f32>,    // [T]     soft Gaussian (sigma = 10ms)
    valid_mask: Vec<bool>,    // [T]
    phone_bounds: Vec<f64>,   // interior ground-truth boundaries (sec)
    syl_bounds: Vec<f64>,     // interior ground-truth boundaries (sec)
    has_phone: bool,
    has_syl: bool,
    speech_sec: f64,
}

impl SegCachedSample {
    /// Deterministically compact this cached sample to at most `max_frames` frames
    /// using even-aligned contiguous sub-blocks (prioritizing valid/annotated blocks),
    /// remapping boundary timestamps and masking non-contiguous seams for Conv1d(k=3) safety.
    fn compact_to(&mut self, max_frames: usize) {
        if self.num_frames <= max_frames || max_frames < 4 {
            return;
        }
        let ranges = select_chunk_ranges(
            self.num_frames,
            max_frames,
            COMPACT_BLOCK_FRAMES,
            |lo, hi| self.valid_mask[lo..hi].iter().any(|&v| v),
        );
        if ranges.is_empty() {
            return;
        }
        let new_frames: usize = ranges.iter().map(|&(lo, hi)| hi - lo).sum();
        if new_frames >= self.num_frames {
            return;
        }

        let td = self.trunk_dim;
        let mut new_trunk = Vec::with_capacity(new_frames * td);
        let mut new_teacher = Vec::with_capacity(new_frames * 3);
        let mut new_phone_t = Vec::with_capacity(new_frames * 2);
        let mut new_syl_t = Vec::with_capacity(new_frames);
        let mut new_valid = Vec::with_capacity(new_frames);

        for &(lo, hi) in &ranges {
            new_trunk.extend_from_slice(&self.trunk[lo * td..hi * td]);
            new_teacher.extend_from_slice(&self.teacher_logits[lo * 3..hi * 3]);
            new_phone_t.extend_from_slice(&self.phone_targets[lo * 2..hi * 2]);
            new_syl_t.extend_from_slice(&self.syl_targets[lo..hi]);
            new_valid.extend_from_slice(&self.valid_mask[lo..hi]);
        }

        for seam in collect_noncontiguous_seams(&ranges) {
            if seam > 0 && seam <= new_valid.len() {
                new_valid[seam - 1] = false;
            }
            if seam < new_valid.len() {
                new_valid[seam] = false;
            }
        }

        let new_phone_bounds = remap_bounds_to_ranges(&self.phone_bounds, &ranges);
        let new_syl_bounds = remap_bounds_to_ranges(&self.syl_bounds, &ranges);
        let ratio = (new_frames as f64) / (self.num_frames as f64);

        self.num_frames = new_frames;
        self.trunk = new_trunk;
        self.teacher_logits = new_teacher;
        self.phone_targets = new_phone_t;
        self.syl_targets = new_syl_t;
        self.valid_mask = new_valid;
        self.has_phone = !new_phone_bounds.is_empty();
        self.has_syl = !new_syl_bounds.is_empty();
        self.phone_bounds = new_phone_bounds;
        self.syl_bounds = new_syl_bounds;
        self.speech_sec *= ratio;
    }
}

#[derive(Debug, Clone, Copy)]
struct SegValSlice {
    sample_idx: usize,
    frame_lo: usize,
    frame_hi: usize,
}

pub struct SegFinetuneSession {
    base_net: Arc<SegNetV2>,
    config: SegFinetuneConfig,
    samples: Vec<SegCachedSample>,

    // Prepared state
    prepared: bool,
    train_phone_active: bool,
    train_syl_active: bool,
    train_phone_indices: Vec<(usize, usize)>, // (sample_idx, t)
    train_syl_indices: Vec<(usize, usize)>,   // (sample_idx, t)
    val_slices: Vec<SegValSlice>,
    train_frames_count: usize,
    val_frames_count: usize,

    // Weights & optimizer state
    init_heads: SegHeadWeightsF32,
    cur_heads: SegHeadWeightsF32,
    best_heads: SegHeadWeightsF32,
    adam_p0: AdamState,
    adam_p1: AdamState,
    adam_s0: AdamState,
    adam_s1: AdamState,

    // Schedule & tracking
    total_epochs: usize,
    base_lr: f32,
    l2_anchor: f32,
    current_epoch: usize,
    before_score: f64,
    best_val_score: f64,
    best_val_loss: f64,
    rng: DetRng,
}

impl SegFinetuneSession {
    pub fn new(base_net: Arc<SegNetV2>, config: SegFinetuneConfig) -> Result<Self, String> {
        let init_heads = base_net
            .extract_head_weights_f32()
            .map_err(|e| e.to_string())?;
        let (total_epochs, base_lr, l2_anchor) = config.intensity.hyperparams();
        let adam_p0 = AdamState::new(&init_heads.head_phone_0);
        let adam_p1 = AdamState::new(&init_heads.head_phone_1);
        let adam_s0 = AdamState::new(&init_heads.head_syl_0);
        let adam_s1 = AdamState::new(&init_heads.head_syl_1);

        Ok(Self {
            base_net,
            config,
            samples: Vec::new(),
            prepared: false,
            train_phone_active: false,
            train_syl_active: false,
            train_phone_indices: Vec::new(),
            train_syl_indices: Vec::new(),
            val_slices: Vec::new(),
            train_frames_count: 0,
            val_frames_count: 0,
            cur_heads: init_heads.clone(),
            best_heads: init_heads.clone(),
            init_heads,
            adam_p0,
            adam_p1,
            adam_s0,
            adam_s1,
            total_epochs,
            base_lr,
            l2_anchor,
            current_epoch: 0,
            before_score: 0.0,
            best_val_score: 0.0,
            best_val_loss: f64::INFINITY,
            rng: DetRng::new(0x5E62_F1AE_2026_1130),
        })
    }

    pub fn from_builtin(config: SegFinetuneConfig) -> Result<Self, String> {
        Self::new(Arc::clone(crate::nn::builtin_seg2_arc()), config)
    }

    pub fn from_active(config: SegFinetuneConfig) -> Result<Self, String> {
        Self::new(crate::nn::active_seg2_net(), config)
    }

    pub fn sample_count(&self) -> usize {
        self.samples.len()
    }

    pub fn is_prepared(&self) -> bool {
        self.prepared
    }

    pub fn current_epoch(&self) -> usize {
        self.current_epoch
    }

    pub fn total_epochs(&self) -> usize {
        self.total_epochs
    }

    /// Extract canonical 48-dim `features_v2`, run the frozen `SegNetV2` trunk ONCE in
    /// 30-second overlapping chunks (`1.5 s` context on each side), enforce the session frame
    /// budget (`MAX_SESSION_FRAMES`) to prevent WASM32 OOM on long recordings, and cache
    /// compact trunk representations, teacher logits, soft Gaussian boundary targets, and masks.
    pub fn add_sample(
        &mut self,
        pcm: &[f32],
        sample_rate: u32,
        phone_bounds_sec: &[f64],
        syl_bounds_sec: &[f64],
        speech_spans_sec: &[(f64, f64)],
    ) -> Result<SampleStats, String> {
        if self.prepared {
            return Err("cannot add samples after prepare() has been called".to_string());
        }
        if pcm.is_empty() || sample_rate < 4000 {
            return Err("invalid audio sample: empty PCM or sample_rate < 4000".to_string());
        }

        let total_frames = expected_features_v2_frames(pcm.len(), sample_rate);
        if total_frames < 5 {
            return Err("audio sample too short (< 50 ms)".to_string());
        }
        let raw_duration = (total_frames as f64) * 0.010;
        let profile = prescan_global_energy_profile(pcm, sample_rate);

        // Enforce per-session memory cap before allocating trunk activations
        let next_n = self.samples.len() + 1;
        let existing_frames: usize = self.samples.iter().map(|s| s.num_frames).sum();
        let incoming_cap = if existing_frames + total_frames <= MAX_SESSION_FRAMES {
            total_frames
        } else {
            let per_sample_cap = (MAX_SESSION_FRAMES / next_n).max(16) & !1;
            for s in &mut self.samples {
                if s.num_frames > per_sample_cap {
                    s.compact_to(per_sample_cap);
                }
            }
            let after_compact: usize = self.samples.iter().map(|s| s.num_frames).sum();
            MAX_SESSION_FRAMES.saturating_sub(after_compact).max(16)
        };

        let trunk_dim = self.base_net.header.hidden_dim as usize;
        let (t_len, trunk, teacher_logits, phone_bounds, syl_bounds, effective_spans, seams) =
            if total_frames <= CHUNK_FRAMES && total_frames <= incoming_cap {
                // Short recording within budget: exact single-pass extraction
                let feats = extract_features_v2(pcm, sample_rate, Some(profile));
                let t_len = feats.num_frames;
                if t_len < 5 {
                    return Err("audio sample too short (< 50 ms)".to_string());
                }
                let duration = (t_len as f64) * 0.010;
                let (trunk, full_logits) = self.base_net.forward_trunk_and_logits(&feats.data, t_len);
                debug_assert_eq!(trunk.len(), t_len * trunk_dim);
                debug_assert_eq!(full_logits.len(), t_len * SEG_V2_OUT_DIM);

                let mut teacher_logits = Vec::with_capacity(t_len * 3);
                for t in 0..t_len {
                    let row = &full_logits[t * SEG_V2_OUT_DIM..t * SEG_V2_OUT_DIM + 3];
                    teacher_logits.extend_from_slice(row);
                }

                let clean_bounds = |raw: &[f64]| -> Vec<f64> {
                    let mut out: Vec<f64> = raw
                        .iter()
                        .copied()
                        .filter(|&b| b.is_finite() && b > 1e-4 && b < duration - 1e-4)
                        .collect();
                    out.sort_by(|a, b| a.total_cmp(b));
                    out.dedup_by(|a, b| (*a - *b).abs() < 1e-4);
                    out
                };
                let pb = clean_bounds(phone_bounds_sec);
                let sb = clean_bounds(syl_bounds_sec);
                let spans: Vec<(f64, f64)> = speech_spans_sec.to_vec();
                (t_len, trunk, teacher_logits, pb, sb, spans, Vec::new())
            } else {
                // Chunked 30s extraction with 1.5s context overlap (+ deterministic strided capping if > budget)
                let ranges = select_chunk_ranges(
                    total_frames,
                    incoming_cap,
                    CHUNK_FRAMES,
                    |lo, hi| {
                        let c_lo = (lo as f64) * 0.010;
                        let c_hi = (hi as f64) * 0.010;
                        phone_bounds_sec
                            .iter()
                            .chain(syl_bounds_sec.iter())
                            .any(|&b| b.is_finite() && b >= c_lo && b < c_hi)
                            || speech_spans_sec
                                .iter()
                                .any(|&(s0, s1)| s0.is_finite() && s1.is_finite() && s1 > c_lo && s0 < c_hi)
                    },
                );
                let packed_frames: usize = ranges.iter().map(|&(lo, hi)| hi - lo).sum();
                if packed_frames < 5 {
                    return Err("audio sample too short (< 50 ms)".to_string());
                }

                let fs = sample_rate as f64;
                let mut trunk = Vec::with_capacity(packed_frames * trunk_dim);
                let mut teacher_logits = Vec::with_capacity(packed_frames * 3);

                for &(f_lo, f_hi) in &ranges {
                    let pad_f_lo = f_lo.saturating_sub(OVERLAP_FRAMES);
                    let pad_f_hi = (f_hi + OVERLAP_FRAMES).min(total_frames);
                    let s_lo = (((pad_f_lo as f64) * 0.010 * fs).round() as usize).min(pcm.len());
                    let s_hi = if pad_f_hi >= total_frames {
                        pcm.len()
                    } else {
                        (((pad_f_hi as f64) * 0.010 * fs).round() as usize).min(pcm.len())
                    };
                    if s_hi <= s_lo {
                        let need = f_hi - f_lo;
                        trunk.resize(trunk.len() + need * trunk_dim, 0.0);
                        teacher_logits.resize(teacher_logits.len() + need * 3, 0.0);
                        continue;
                    }
                    let feats = extract_features_v2(&pcm[s_lo..s_hi], sample_rate, Some(profile));
                    let chunk_t = feats.num_frames;
                    let (chunk_trunk, chunk_full_logits) =
                        self.base_net.forward_trunk_and_logits(&feats.data, chunk_t);
                    let offset = f_lo - pad_f_lo;
                    let max_f = chunk_t.saturating_sub(1);
                    for local_idx in 0..(f_hi - f_lo) {
                        let src_f = (offset + local_idx).min(max_f);
                        trunk.extend_from_slice(
                            &chunk_trunk[src_f * trunk_dim..(src_f + 1) * trunk_dim],
                        );
                        teacher_logits.extend_from_slice(
                            &chunk_full_logits[src_f * SEG_V2_OUT_DIM..src_f * SEG_V2_OUT_DIM + 3],
                        );
                    }
                }

                let pb = remap_bounds_to_ranges(phone_bounds_sec, &ranges);
                let sb = remap_bounds_to_ranges(syl_bounds_sec, &ranges);
                let spans = remap_spans_to_ranges(speech_spans_sec, &ranges);
                let seams = collect_noncontiguous_seams(&ranges);
                let _ = raw_duration;
                (packed_frames, trunk, teacher_logits, pb, sb, spans, seams)
            };

        let duration = (t_len as f64) * 0.010;
        debug_assert_eq!(trunk.len(), t_len * trunk_dim);
        debug_assert_eq!(teacher_logits.len(), t_len * 3);

        // Soft Gaussian targets:
        //   phone (200 Hz subframes): sigma = 0.5 frame = 5 ms = 0.005 s
        //   syl   (100 Hz frames):    sigma = 1.0 frame = 10 ms = 0.010 s
        let mut phone_targets = vec![0.0f32; t_len * 2];
        const PHONE_SIGMA: f64 = 0.005;
        let inv_2p2 = 1.0 / (2.0 * PHONE_SIGMA * PHONE_SIGMA);
        for &b in &phone_bounds {
            let center_s = ((b - 0.0025) * 200.0).round() as isize;
            let lo = (center_s - 4).max(0) as usize;
            let hi = (center_s + 4).min((t_len * 2 - 1) as isize) as usize;
            for s in lo..=hi {
                let ts = (s as f64) * 0.005 + 0.0025;
                let dt = ts - b;
                let g = (-dt * dt * inv_2p2).exp() as f32;
                if g > phone_targets[s] {
                    phone_targets[s] = g;
                }
            }
        }

        let mut syl_targets = vec![0.0f32; t_len];
        const SYL_SIGMA: f64 = 0.010;
        let inv_2s2 = 1.0 / (2.0 * SYL_SIGMA * SYL_SIGMA);
        for &b in &syl_bounds {
            let center_f = ((b - 0.005) * 100.0).round() as isize;
            let lo = (center_f - 4).max(0) as usize;
            let hi = (center_f + 4).min((t_len - 1) as isize) as usize;
            for t in lo..=hi {
                let tf = (t as f64) * 0.010 + 0.005;
                let dt = tf - b;
                let g = (-dt * dt * inv_2s2).exp() as f32;
                if g > syl_targets[t] {
                    syl_targets[t] = g;
                }
            }
        }

        // Valid-frame mask respecting `blank_is_silence`
        let mut speech_sec = 0.0f64;
        for &(s0, s1) in &effective_spans {
            if s0.is_finite() && s1.is_finite() && s1 > s0 {
                let c0 = s0.clamp(0.0, duration);
                let c1 = s1.clamp(c0, duration);
                speech_sec += c1 - c0;
            }
        }

        let mut valid_mask = if self.config.blank_is_silence {
            if speech_sec <= 0.0 {
                speech_sec = duration;
            }
            vec![true; t_len]
        } else {
            let mut m = vec![false; t_len];
            for &(s0, s1) in &effective_spans {
                if !s0.is_finite() || !s1.is_finite() || s1 <= s0 {
                    continue;
                }
                let f0 = ((s0 * 100.0).floor() as isize - 2).clamp(0, (t_len - 1) as isize) as usize;
                let f1 = ((s1 * 100.0).ceil() as isize + 2).clamp(0, t_len as isize) as usize;
                for slot in &mut m[f0..f1] {
                    *slot = true;
                }
            }
            // If no explicit speech spans were supplied, mark ±50 ms around annotated boundaries
            if !m.iter().any(|&v| v) {
                for &b in phone_bounds.iter().chain(syl_bounds.iter()) {
                    let c = (b * 100.0).round() as isize;
                    let f0 = (c - 5).clamp(0, (t_len - 1) as isize) as usize;
                    let f1 = (c + 6).clamp(0, t_len as isize) as usize;
                    for slot in &mut m[f0..f1] {
                        *slot = true;
                    }
                }
                if speech_sec <= 0.0 {
                    let valid_cnt = m.iter().filter(|&&v| v).count();
                    speech_sec = (valid_cnt as f64) * 0.010;
                }
            }
            m
        };

        // Mask 1-frame seam at non-contiguous subsampled chunk jumps so Conv1d(k=3) stays pure
        for seam in seams {
            if seam > 0 && seam <= valid_mask.len() {
                valid_mask[seam - 1] = false;
            }
            if seam < valid_mask.len() {
                valid_mask[seam] = false;
            }
        }

        let valid_frames = valid_mask.iter().filter(|&&v| v).count();
        let phone_boundary_count = phone_bounds.len();
        let syl_boundary_count = syl_bounds.len();
        let has_phone = phone_boundary_count > 0;
        let has_syl = syl_boundary_count > 0;

        self.samples.push(SegCachedSample {
            num_frames: t_len,
            trunk_dim,
            trunk,
            teacher_logits,
            phone_targets,
            syl_targets,
            valid_mask,
            phone_bounds,
            syl_bounds,
            has_phone,
            has_syl,
            speech_sec,
        });

        Ok(SampleStats {
            num_frames: t_len,
            speech_sec,
            phone_boundary_count,
            syl_boundary_count,
            valid_frames,
        })
    }

    /// Build the train/validation holdout split and compute baseline quantized `before_score`.
    pub fn prepare(&mut self) -> Result<PrepareSummary, String> {
        if self.samples.is_empty() {
            return Err("cannot prepare SegFinetuneSession with 0 samples".to_string());
        }

        let any_phone = self.samples.iter().any(|s| s.has_phone);
        let any_syl = self.samples.iter().any(|s| s.has_syl);
        self.train_phone_active = self.config.train_phone && any_phone;
        self.train_syl_active = self.config.train_syl && any_syl;

        if !self.train_phone_active && !self.train_syl_active {
            return Err(
                "no annotated phone or syllable boundaries found for the enabled head(s)"
                    .to_string(),
            );
        }

        self.train_phone_indices.clear();
        self.train_syl_indices.clear();
        self.val_slices.clear();

        let n_samples = self.samples.len();
        let mut train_frames_set_count = 0usize;
        let mut val_frames_count = 0usize;

        let sample_ann_count = |s: &SegCachedSample| -> usize {
            let p = if self.train_phone_active {
                s.phone_bounds.len()
            } else {
                0
            };
            let sy = if self.train_syl_active {
                s.syl_bounds.len()
            } else {
                0
            };
            p + sy
        };
        let mut annotated_candidates: Vec<usize> = (0..n_samples)
            .filter(|&i| {
                let s = &self.samples[i];
                sample_ann_count(s) > 0 && s.valid_mask.iter().any(|&v| v)
            })
            .collect();

        if n_samples >= 3 && annotated_candidates.len() >= 2 {
            // Stratified sample-level holdout (~20%, at least 1 annotated sample).
            // Never hold out an empty/unannotated tail file, and preserve at least 1 annotated
            // sample per active head in the training split.
            let n_val = (((n_samples as f64) * 0.20).round() as usize)
                .clamp(1, annotated_candidates.len() - 1);
            let total_phone_samples = self
                .samples
                .iter()
                .filter(|s| s.has_phone && s.valid_mask.iter().any(|&v| v))
                .count();
            let total_syl_samples = self
                .samples
                .iter()
                .filter(|s| s.has_syl && s.valid_mask.iter().any(|&v| v))
                .count();

            annotated_candidates.sort_by_key(|&i| {
                let s = &self.samples[i];
                let covers_all = (!self.train_phone_active || s.has_phone)
                    && (!self.train_syl_active || s.has_syl);
                (covers_all as u8, sample_ann_count(s), i)
            });

            let mut is_val = vec![false; n_samples];
            let mut picked_val = 0usize;
            let mut rem_phone = total_phone_samples;
            let mut rem_syl = total_syl_samples;

            let try_pick = |cand: usize,
                                is_val: &mut [bool],
                                picked_val: &mut usize,
                                rem_phone: &mut usize,
                                rem_syl: &mut usize| {
                if is_val[cand] {
                    return;
                }
                let s = &self.samples[cand];
                if self.train_phone_active && s.has_phone && total_phone_samples >= 2 && *rem_phone <= 1
                {
                    return;
                }
                if self.train_syl_active && s.has_syl && total_syl_samples >= 2 && *rem_syl <= 1 {
                    return;
                }
                is_val[cand] = true;
                *picked_val += 1;
                if s.has_phone {
                    *rem_phone = rem_phone.saturating_sub(1);
                }
                if s.has_syl {
                    *rem_syl = rem_syl.saturating_sub(1);
                }
            };

            // Pick stratified quantiles across annotated candidates (preferring full-coverage samples)
            for k in 0..n_val {
                let pos = ((k * 2 + 1) * annotated_candidates.len()) / (2 * n_val);
                let cand = annotated_candidates[pos.min(annotated_candidates.len() - 1)];
                try_pick(cand, &mut is_val, &mut picked_val, &mut rem_phone, &mut rem_syl);
            }
            if picked_val < n_val {
                for &cand in annotated_candidates.iter().rev() {
                    if picked_val >= n_val {
                        break;
                    }
                    try_pick(cand, &mut is_val, &mut picked_val, &mut rem_phone, &mut rem_syl);
                }
            }

            for (idx, s) in self.samples.iter().enumerate() {
                if !is_val[idx] {
                    for t in 0..s.num_frames {
                        if s.valid_mask[t] {
                            train_frames_set_count += 1;
                            if self.train_phone_active && s.has_phone {
                                self.train_phone_indices.push((idx, t));
                            }
                            if self.train_syl_active && s.has_syl {
                                self.train_syl_indices.push((idx, t));
                            }
                        }
                    }
                } else {
                    self.val_slices.push(SegValSlice {
                        sample_idx: idx,
                        frame_lo: 0,
                        frame_hi: s.num_frames,
                    });
                    val_frames_count += s.valid_mask.iter().filter(|&&v| v).count();
                }
            }
        } else {
            // 1-2 samples (or < 2 annotated samples): hold out last 20% contiguous valid frames
            // with an adaptive guard gap `(span / 8).min(200)` so 3-5s clips retain ~70% train frames.
            for (idx, s) in self.samples.iter().enumerate() {
                let Some(first_v) = s.valid_mask.iter().position(|&v| v) else {
                    continue;
                };
                let last_v = s
                    .valid_mask
                    .iter()
                    .rposition(|&v| v)
                    .unwrap_or(s.num_frames - 1);
                let span = last_v.saturating_sub(first_v) + 1;
                if span < 12 {
                    // Ultra-short sample: keep all valid frames in train
                    for t in 0..s.num_frames {
                        if s.valid_mask[t] {
                            train_frames_set_count += 1;
                            if self.train_phone_active && s.has_phone {
                                self.train_phone_indices.push((idx, t));
                            }
                            if self.train_syl_active && s.has_syl {
                                self.train_syl_indices.push((idx, t));
                            }
                        }
                    }
                    continue;
                }

                let val_len = ((span as f64) * 0.20).round().max(10.0) as usize;
                let val_len = val_len.min(span / 3).max(4);
                let guard = (span / 8).min(200).min(span.saturating_sub(val_len + 4));
                let val_lo = (last_v + 1).saturating_sub(val_len);
                let val_hi = (last_v + 1).min(s.num_frames);
                let train_hi = val_lo.saturating_sub(guard);

                for t in 0..train_hi {
                    if s.valid_mask[t] {
                        train_frames_set_count += 1;
                        if self.train_phone_active && s.has_phone {
                            self.train_phone_indices.push((idx, t));
                        }
                        if self.train_syl_active && s.has_syl {
                            self.train_syl_indices.push((idx, t));
                        }
                    }
                }
                self.val_slices.push(SegValSlice {
                    sample_idx: idx,
                    frame_lo: val_lo,
                    frame_hi: val_hi,
                });
                val_frames_count += s.valid_mask[val_lo..val_hi].iter().filter(|&&v| v).count();
            }
        }

        if self.train_phone_indices.is_empty() && self.train_syl_indices.is_empty() {
            return Err("no valid training frames remain after train/validation split".to_string());
        }

        // Disable an individual head if its train index list ended up empty after split
        if self.train_phone_indices.is_empty() {
            self.train_phone_active = false;
        }
        if self.train_syl_indices.is_empty() {
            self.train_syl_active = false;
        }

        self.train_frames_count = train_frames_set_count;
        self.val_frames_count = val_frames_count;

        // Baseline quantized score on validation split using initial heads.
        // Never initialize `best_val_loss` to 0.0 when validation is empty!
        let (before_score, init_val_loss) =
            if self.val_slices.is_empty() || self.val_frames_count == 0 {
                (0.0, f64::INFINITY)
            } else {
                self.evaluate_heads(&self.init_heads)
            };
        self.before_score = before_score;
        self.best_val_score = before_score;
        self.best_val_loss = init_val_loss;
        self.cur_heads = self.init_heads.clone();
        self.best_heads = self.init_heads.clone();
        self.current_epoch = 0;
        self.prepared = true;

        let speech_sec: f64 = self.samples.iter().map(|s| s.speech_sec).sum();
        let boundary_count: usize = self
            .samples
            .iter()
            .map(|s| {
                let p = if self.train_phone_active {
                    s.phone_bounds.len()
                } else {
                    0
                };
                let sy = if self.train_syl_active {
                    s.syl_bounds.len()
                } else {
                    0
                };
                p + sy
            })
            .sum();

        Ok(PrepareSummary {
            total_samples: n_samples,
            train_frames: self.train_frames_count,
            val_frames: self.val_frames_count,
            total_epochs: self.total_epochs,
            before_score,
            speech_sec,
            boundary_count,
            train_phone_active: self.train_phone_active,
            train_syl_active: self.train_syl_active,
        })
    }

    fn evaluate_heads(&self, heads: &SegHeadWeightsF32) -> (f64, f64) {
        if self.val_slices.is_empty() {
            return (0.0, f64::INFINITY);
        }

        const TOL_SEC: f64 = 0.020;
        const PEAK_TH: f32 = 0.30;

        let mut phone_tp = 0usize;
        let mut phone_pred = 0usize;
        let mut phone_gt = 0usize;
        let mut syl_tp = 0usize;
        let mut syl_pred = 0usize;
        let mut syl_gt = 0usize;

        let mut val_loss_sum = 0.0f64;
        let mut val_loss_cnt = 0usize;
        let mut abs_err_sum = 0.0f64;
        let mut abs_err_cnt = 0usize;

        let c_in = heads.head_phone_0.c_in;
        let mut patch = vec![0.0f32; 3 * c_in];
        let mut z_p = vec![0.0f32; heads.head_phone_0.c_out];
        let mut h_p = vec![0.0f32; heads.head_phone_0.c_out];
        let mut y_p = [0.0f32; 2];
        let mut z_s = vec![0.0f32; heads.head_syl_0.c_out];
        let mut h_s = vec![0.0f32; heads.head_syl_0.c_out];
        let mut y_s = [0.0f32; 1];

        for slice in &self.val_slices {
            let s = &self.samples[slice.sample_idx];
            let lo = slice.frame_lo;
            let hi = slice.frame_hi.min(s.num_frames);
            if hi <= lo {
                continue;
            }
            let n_f = hi - lo;
            let t_lo_sec = (lo as f64) * 0.010;
            let t_hi_sec = (hi as f64) * 0.010;

            if self.train_phone_active && s.has_phone {
                let mut probs_200 = vec![0.0f32; n_f * 2];
                let mut valid_200 = vec![false; n_f * 2];
                for (local_t, t) in (lo..hi).enumerate() {
                    fill_conv_k3_patch(&s.trunk, s.num_frames, s.trunk_dim, t, 0.0, None, &mut patch);
                    conv_k3_head_forward_frame(
                        &patch,
                        &heads.head_phone_0,
                        &heads.head_phone_1,
                        &mut z_p,
                        &mut h_p,
                        &mut y_p,
                    );
                    let p0 = sigmoid_f32(y_p[0]);
                    let p1 = sigmoid_f32(y_p[1]);
                    probs_200[local_t * 2] = p0;
                    probs_200[local_t * 2 + 1] = p1;
                    let v = s.valid_mask[t];
                    valid_200[local_t * 2] = v;
                    valid_200[local_t * 2 + 1] = v;
                    if v {
                        let t0 = s.phone_targets[t * 2];
                        let t1 = s.phone_targets[t * 2 + 1];
                        let (l0, _) = focal_bce_loss_and_grad(y_p[0], t0, 1.5, 4.0);
                        let (l1, _) = focal_bce_loss_and_grad(y_p[1], t1, 1.5, 4.0);
                        val_loss_sum += (l0 + l1) as f64;
                        val_loss_cnt += 2;
                        abs_err_sum += (p0 - t0).abs() as f64 + (p1 - t1).abs() as f64;
                        abs_err_cnt += 2;
                    }
                }
                let preds = pick_boundary_peaks(
                    &probs_200,
                    &valid_200,
                    t_lo_sec + 0.0025,
                    0.005,
                    PEAK_TH,
                    0.015,
                );
                let gts: Vec<f64> = s
                    .phone_bounds
                    .iter()
                    .copied()
                    .filter(|&b| {
                        if b < t_lo_sec || b > t_hi_sec {
                            return false;
                        }
                        let f = ((b * 100.0).floor() as usize).min(s.num_frames - 1);
                        s.valid_mask[f]
                    })
                    .collect();
                let (tp, pc, gc) = match_boundaries_within_tol(&preds, &gts, TOL_SEC);
                phone_tp += tp;
                phone_pred += pc;
                phone_gt += gc;
            }

            if self.train_syl_active && s.has_syl {
                let mut probs_100 = vec![0.0f32; n_f];
                let mut valid_100 = vec![false; n_f];
                for (local_t, t) in (lo..hi).enumerate() {
                    fill_conv_k3_patch(&s.trunk, s.num_frames, s.trunk_dim, t, 0.0, None, &mut patch);
                    conv_k3_head_forward_frame(
                        &patch,
                        &heads.head_syl_0,
                        &heads.head_syl_1,
                        &mut z_s,
                        &mut h_s,
                        &mut y_s,
                    );
                    let ps = sigmoid_f32(y_s[0]);
                    probs_100[local_t] = ps;
                    let v = s.valid_mask[t];
                    valid_100[local_t] = v;
                    if v {
                        let ts = s.syl_targets[t];
                        let (ls, _) = focal_bce_loss_and_grad(y_s[0], ts, 1.5, 6.0);
                        val_loss_sum += ls as f64;
                        val_loss_cnt += 1;
                        abs_err_sum += (ps - ts).abs() as f64;
                        abs_err_cnt += 1;
                    }
                }
                let preds = pick_boundary_peaks(
                    &probs_100,
                    &valid_100,
                    t_lo_sec + 0.005,
                    0.010,
                    PEAK_TH,
                    0.025,
                );
                let gts: Vec<f64> = s
                    .syl_bounds
                    .iter()
                    .copied()
                    .filter(|&b| {
                        if b < t_lo_sec || b > t_hi_sec {
                            return false;
                        }
                        let f = ((b * 100.0).floor() as usize).min(s.num_frames - 1);
                        s.valid_mask[f]
                    })
                    .collect();
                let (tp, pc, gc) = match_boundaries_within_tol(&preds, &gts, TOL_SEC);
                syl_tp += tp;
                syl_pred += pc;
                syl_gt += gc;
            }
        }

        let mean_loss = if val_loss_cnt > 0 {
            val_loss_sum / (val_loss_cnt as f64)
        } else {
            f64::INFINITY
        };

        let mut score_sum = 0.0f64;
        let mut score_heads = 0usize;
        if self.train_phone_active && phone_gt > 0 {
            score_sum += f1_percent(phone_tp, phone_pred, phone_gt);
            score_heads += 1;
        }
        if self.train_syl_active && syl_gt > 0 {
            score_sum += f1_percent(syl_tp, syl_pred, syl_gt);
            score_heads += 1;
        }

        let score = if score_heads > 0 {
            (score_sum / (score_heads as f64)).clamp(0.0, 100.0)
        } else if abs_err_cnt > 0 {
            ((1.0 - abs_err_sum / (abs_err_cnt as f64)) * 100.0).clamp(0.0, 100.0)
        } else {
            0.0
        };

        (score, mean_loss)
    }

    /// Execute a single fine-tuning epoch across all active head(s), returning progress metrics.
    pub fn step_epoch(&mut self) -> Result<EpochStepMetrics, String> {
        if !self.prepared {
            return Err("prepare() must be called before step_epoch()".to_string());
        }
        if self.current_epoch >= self.total_epochs {
            return Ok(EpochStepMetrics {
                epoch: self.current_epoch,
                total_epochs: self.total_epochs,
                train_loss: 0.0,
                val_score: self.best_val_score,
                best_val_score: self.best_val_score,
                is_best: false,
                done: true,
            });
        }

        const BATCH_SIZE: usize = 256;
        const MAX_FRAMES_PER_EPOCH: usize = 12_000;
        const JITTER_AMP: f32 = 0.015;
        const FOCAL_GAMMA: f32 = 1.5;
        const KD_LAMBDA: f32 = 0.25;
        const GRAD_CLIP: f32 = 5.0;

        let lr = scheduled_lr(self.base_lr, self.current_epoch, self.total_epochs);
        let mut loss_sum = 0.0f64;
        let mut loss_cnt = 0usize;

        let c_in = self.cur_heads.head_phone_0.c_in;
        let mut patch = vec![0.0f32; 3 * c_in];

        // 1. Train Phone Head (decoupled)
        if self.train_phone_active {
            let mut order = self.train_phone_indices.clone();
            self.rng.shuffle(&mut order);
            if order.len() > MAX_FRAMES_PER_EPOCH {
                order.truncate(MAX_FRAMES_PER_EPOCH);
            }

            let c_mid = self.cur_heads.head_phone_0.c_out;
            let mut g0 = LayerGrads::zeros_like(&self.cur_heads.head_phone_0);
            let mut g1 = LayerGrads::zeros_like(&self.cur_heads.head_phone_1);
            let mut z_mid = vec![0.0f32; c_mid];
            let mut h_mid = vec![0.0f32; c_mid];
            let mut dh_scratch = vec![0.0f32; c_mid];
            let mut y = [0.0f32; 2];
            let mut dy = [0.0f32; 2];

            for batch in order.chunks(BATCH_SIZE) {
                g0.zero_out();
                g1.zero_out();
                let inv_b = 1.0 / ((batch.len() * 2) as f32);

                for &(s_idx, t) in batch {
                    let s = &self.samples[s_idx];
                    fill_conv_k3_patch(
                        &s.trunk,
                        s.num_frames,
                        s.trunk_dim,
                        t,
                        JITTER_AMP,
                        Some(&mut self.rng),
                        &mut patch,
                    );
                    conv_k3_head_forward_frame(
                        &patch,
                        &self.cur_heads.head_phone_0,
                        &self.cur_heads.head_phone_1,
                        &mut z_mid,
                        &mut h_mid,
                        &mut y,
                    );

                    for sub in 0..2 {
                        let target = s.phone_targets[t * 2 + sub];
                        let teacher_p = sigmoid_f32(s.teacher_logits[t * 3 + sub]);
                        let (l_sup, g_sup) = focal_bce_loss_and_grad(y[sub], target, FOCAL_GAMMA, 4.0);
                        let (l_kd, g_kd) = bce_with_logits_and_grad(y[sub], teacher_p);
                        loss_sum += (l_sup + KD_LAMBDA * l_kd) as f64;
                        loss_cnt += 1;
                        dy[sub] = (g_sup + KD_LAMBDA * g_kd) * inv_b;
                    }

                    conv_k3_head_backward_frame(
                        &patch,
                        &self.cur_heads.head_phone_1,
                        &z_mid,
                        &h_mid,
                        &dy,
                        &mut g0,
                        &mut g1,
                        &mut dh_scratch,
                    );
                }

                g0.add_l2_anchor(
                    &self.cur_heads.head_phone_0,
                    &self.init_heads.head_phone_0,
                    self.l2_anchor,
                );
                g1.add_l2_anchor(
                    &self.cur_heads.head_phone_1,
                    &self.init_heads.head_phone_1,
                    self.l2_anchor,
                );
                clip_two_layer_grads(&mut g0, &mut g1, GRAD_CLIP);
                self.adam_p0
                    .apply_step(&mut self.cur_heads.head_phone_0, &g0, lr);
                self.adam_p1
                    .apply_step(&mut self.cur_heads.head_phone_1, &g1, lr);
            }
        }

        // 2. Train Syllable Head (decoupled)
        if self.train_syl_active {
            let mut order = self.train_syl_indices.clone();
            self.rng.shuffle(&mut order);
            if order.len() > MAX_FRAMES_PER_EPOCH {
                order.truncate(MAX_FRAMES_PER_EPOCH);
            }

            let c_mid = self.cur_heads.head_syl_0.c_out;
            let mut g0 = LayerGrads::zeros_like(&self.cur_heads.head_syl_0);
            let mut g1 = LayerGrads::zeros_like(&self.cur_heads.head_syl_1);
            let mut z_mid = vec![0.0f32; c_mid];
            let mut h_mid = vec![0.0f32; c_mid];
            let mut dh_scratch = vec![0.0f32; c_mid];
            let mut y = [0.0f32; 1];
            let mut dy = [0.0f32; 1];

            for batch in order.chunks(BATCH_SIZE) {
                g0.zero_out();
                g1.zero_out();
                let inv_b = 1.0 / (batch.len() as f32);

                for &(s_idx, t) in batch {
                    let s = &self.samples[s_idx];
                    fill_conv_k3_patch(
                        &s.trunk,
                        s.num_frames,
                        s.trunk_dim,
                        t,
                        JITTER_AMP,
                        Some(&mut self.rng),
                        &mut patch,
                    );
                    conv_k3_head_forward_frame(
                        &patch,
                        &self.cur_heads.head_syl_0,
                        &self.cur_heads.head_syl_1,
                        &mut z_mid,
                        &mut h_mid,
                        &mut y,
                    );

                    let target = s.syl_targets[t];
                    let teacher_p = sigmoid_f32(s.teacher_logits[t * 3 + 2]);
                    let (l_sup, g_sup) = focal_bce_loss_and_grad(y[0], target, FOCAL_GAMMA, 6.0);
                    let (l_kd, g_kd) = bce_with_logits_and_grad(y[0], teacher_p);
                    loss_sum += (l_sup + KD_LAMBDA * l_kd) as f64;
                    loss_cnt += 1;
                    dy[0] = (g_sup + KD_LAMBDA * g_kd) * inv_b;

                    conv_k3_head_backward_frame(
                        &patch,
                        &self.cur_heads.head_syl_1,
                        &z_mid,
                        &h_mid,
                        &dy,
                        &mut g0,
                        &mut g1,
                        &mut dh_scratch,
                    );
                }

                g0.add_l2_anchor(
                    &self.cur_heads.head_syl_0,
                    &self.init_heads.head_syl_0,
                    self.l2_anchor,
                );
                g1.add_l2_anchor(
                    &self.cur_heads.head_syl_1,
                    &self.init_heads.head_syl_1,
                    self.l2_anchor,
                );
                clip_two_layer_grads(&mut g0, &mut g1, GRAD_CLIP);
                self.adam_s0
                    .apply_step(&mut self.cur_heads.head_syl_0, &g0, lr);
                self.adam_s1
                    .apply_step(&mut self.cur_heads.head_syl_1, &g1, lr);
            }
        }

        self.current_epoch += 1;
        let train_loss = if loss_cnt > 0 {
            (loss_sum / (loss_cnt as f64)) as f32
        } else {
            0.0
        };

        let no_val = self.val_slices.is_empty() || self.val_frames_count == 0;
        let (val_score, val_loss) = if no_val {
            (0.0, train_loss as f64)
        } else {
            self.evaluate_heads(&self.cur_heads)
        };
        let is_best = if no_val {
            val_loss.is_finite() && val_loss < self.best_val_loss
        } else {
            val_score > self.best_val_score + 1e-6
                || ((val_score - self.best_val_score).abs() <= 1e-6 && val_loss < self.best_val_loss)
        };
        if is_best {
            self.best_val_score = val_score;
            self.best_val_loss = val_loss;
            self.best_heads = self.cur_heads.clone();
        }

        Ok(EpochStepMetrics {
            epoch: self.current_epoch,
            total_epochs: self.total_epochs,
            train_loss,
            val_score,
            best_val_score: self.best_val_score,
            is_best,
            done: self.current_epoch >= self.total_epochs,
        })
    }

    /// Re-quantize `best_heads` into a valid `.tgnn v2` binary, round-trip verify with
    /// `SegNetV2::from_bytes`, and compute the honest post-quantization `after_score`.
    pub fn finish(&self, model_tag: &str) -> Result<FinetuneOutput, String> {
        if !self.prepared {
            return Err("prepare() must be called before finish()".to_string());
        }

        let tgnn_bytes = self
            .base_net
            .clone_with_updated_heads_to_bytes(&self.best_heads, model_tag);
        let quantized_net = SegNetV2::from_bytes(&tgnn_bytes).map_err(|e| e.to_string())?;
        let quantized_heads = quantized_net
            .extract_head_weights_f32()
            .map_err(|e| e.to_string())?;
        let (after_score, _) = self.evaluate_heads(&quantized_heads);

        let speech_sec: f64 = self.samples.iter().map(|s| s.speech_sec).sum();
        let boundary_count: usize = self
            .samples
            .iter()
            .map(|s| {
                let p = if self.train_phone_active {
                    s.phone_bounds.len()
                } else {
                    0
                };
                let sy = if self.train_syl_active {
                    s.syl_bounds.len()
                } else {
                    0
                };
                p + sy
            })
            .sum();

        Ok(FinetuneOutput {
            tgnn_bytes,
            before_score: self.before_score,
            after_score,
            speech_sec,
            boundary_count,
            file_count: self.samples.len(),
            improved: after_score > self.before_score + 1e-4,
        })
    }
}

// =========================================================================
// VadFinetuneSession (TGrid-VAD 1.0 Frozen-Trunk+BiGRU Head Trainer)
// =========================================================================

struct VadCachedSample {
    num_frames: usize, // 100 Hz frame count
    t_half: usize,     // 50 Hz BiGRU frame count = (num_frames + 1) / 2
    gru_dim: usize,    // 128
    gru_out: Vec<f32>, // [t_half * 128]
    teacher_logits: Vec<f32>, // [num_frames * 3]
    target_vad: Vec<f32>,     // [num_frames] 0.0 or 1.0
    valid_mask: Vec<bool>,    // [num_frames] (false near ±30ms edges or blank when !blank_is_silence)
    speech_sec: f64,
    span_count: usize,
}

impl VadCachedSample {
    /// Deterministically compact this cached VAD sample to at most `max_frames` (100 Hz)
    /// using even-aligned contiguous sub-blocks so 50 Hz BiGRU frames stay phase-aligned.
    fn compact_to(&mut self, max_frames: usize) {
        if self.num_frames <= max_frames || max_frames < 6 {
            return;
        }
        let ranges = select_chunk_ranges(
            self.num_frames,
            max_frames,
            COMPACT_BLOCK_FRAMES,
            |lo, hi| self.valid_mask[lo..hi].iter().any(|&v| v),
        );
        if ranges.is_empty() {
            return;
        }
        let new_frames: usize = ranges.iter().map(|&(lo, hi)| hi - lo).sum();
        if new_frames >= self.num_frames {
            return;
        }
        let new_t_half = (new_frames + 1) / 2;
        let gd = self.gru_dim;

        let mut new_gru = Vec::with_capacity(new_t_half * gd);
        let mut new_teacher = Vec::with_capacity(new_frames * 3);
        let mut new_target = Vec::with_capacity(new_frames);
        let mut new_valid = Vec::with_capacity(new_frames);

        for &(lo, hi) in &ranges {
            let m_lo = lo / 2;
            let m_count = ((hi - lo) + 1) / 2;
            let m_hi = (m_lo + m_count).min(self.t_half);
            new_gru.extend_from_slice(&self.gru_out[m_lo * gd..m_hi * gd]);
            new_teacher.extend_from_slice(&self.teacher_logits[lo * 3..hi * 3]);
            new_target.extend_from_slice(&self.target_vad[lo..hi]);
            new_valid.extend_from_slice(&self.valid_mask[lo..hi]);
        }

        let ratio = (new_frames as f64) / (self.num_frames as f64);
        self.num_frames = new_frames;
        self.t_half = new_gru.len() / gd;
        self.gru_out = new_gru;
        self.teacher_logits = new_teacher;
        self.target_vad = new_target;
        self.valid_mask = new_valid;
        self.speech_sec *= ratio;
    }
}

#[derive(Debug, Clone, Copy)]
struct VadValSlice {
    sample_idx: usize,
    m_lo: usize, // 50 Hz start
    m_hi: usize, // 50 Hz end (exclusive)
}

pub struct VadFinetuneSession {
    base_net: Arc<VadNetV2>,
    config: VadFinetuneConfig,
    samples: Vec<VadCachedSample>,

    prepared: bool,
    train_indices: Vec<(usize, usize)>, // (sample_idx, m_50hz)
    val_slices: Vec<VadValSlice>,
    train_frames_count: usize,
    val_frames_count: usize,

    init_heads: VadHeadWeightsF32,
    cur_heads: VadHeadWeightsF32,
    best_heads: VadHeadWeightsF32,
    adam_hid: AdamState,
    adam_out: AdamState,

    total_epochs: usize,
    base_lr: f32,
    l2_anchor: f32,
    current_epoch: usize,
    before_score: f64,
    best_val_score: f64,
    best_val_loss: f64,
    rng: DetRng,
}

impl VadFinetuneSession {
    pub fn new(base_net: Arc<VadNetV2>, config: VadFinetuneConfig) -> Result<Self, String> {
        let init_heads = base_net
            .extract_head_weights_f32()
            .map_err(|e| e.to_string())?;
        let (total_epochs, base_lr, l2_anchor) = config.intensity.hyperparams();
        let adam_hid = AdamState::new(&init_heads.head_hid);
        let adam_out = AdamState::new(&init_heads.head_out);

        Ok(Self {
            base_net,
            config,
            samples: Vec::new(),
            prepared: false,
            train_indices: Vec::new(),
            val_slices: Vec::new(),
            train_frames_count: 0,
            val_frames_count: 0,
            cur_heads: init_heads.clone(),
            best_heads: init_heads.clone(),
            init_heads,
            adam_hid,
            adam_out,
            total_epochs,
            base_lr,
            l2_anchor,
            current_epoch: 0,
            before_score: 0.0,
            best_val_score: 0.0,
            best_val_loss: f64::INFINITY,
            rng: DetRng::new(0xFA02_F1AE_2026_1130),
        })
    }

    pub fn from_builtin(config: VadFinetuneConfig) -> Result<Self, String> {
        Self::new(Arc::clone(crate::nn::builtin_vad2_arc()), config)
    }

    pub fn from_active(config: VadFinetuneConfig) -> Result<Self, String> {
        Self::new(crate::nn::active_vad2_net(), config)
    }

    pub fn sample_count(&self) -> usize {
        self.samples.len()
    }

    pub fn is_prepared(&self) -> bool {
        self.prepared
    }

    pub fn current_epoch(&self) -> usize {
        self.current_epoch
    }

    pub fn total_epochs(&self) -> usize {
        self.total_epochs
    }

    /// Extract canonical 48-dim `features_v2`, run the frozen `VadNetV2` trunk + BiGRU ONCE in
    /// 30-second overlapping chunks (`1.5 s` context on each side), enforce the session frame
    /// budget (`MAX_SESSION_FRAMES`), cache `gru_out [t_half * 128]`, `teacher_logits [T * 3]`,
    /// 100 Hz VAD target, and `±30 ms` (`±3` frame) transition edge mask.
    ///
    /// When `blank_is_silence == false` and 0 explicit negative frames exist, high-confidence
    /// background/silence pseudo-negatives are mined from the frozen teacher (`p_vad < 0.12`,
    /// outside annotated speech spans, balanced up to `<= pos_frames`) so training and validation
    /// never degenerate to 100% precision/F1.
    pub fn add_sample(
        &mut self,
        pcm: &[f32],
        sample_rate: u32,
        speech_spans_sec: &[(f64, f64)],
    ) -> Result<SampleStats, String> {
        if self.prepared {
            return Err("cannot add samples after prepare() has been called".to_string());
        }
        if pcm.is_empty() || sample_rate < 4000 {
            return Err("invalid audio sample: empty PCM or sample_rate < 4000".to_string());
        }

        let total_frames = expected_features_v2_frames(pcm.len(), sample_rate);
        if total_frames < 6 {
            return Err("audio sample too short (< 60 ms)".to_string());
        }
        let profile = prescan_global_energy_profile(pcm, sample_rate);

        // Enforce per-session memory cap before allocating BiGRU activations
        let next_n = self.samples.len() + 1;
        let existing_frames: usize = self.samples.iter().map(|s| s.num_frames).sum();
        let incoming_cap = if existing_frames + total_frames <= MAX_SESSION_FRAMES {
            total_frames
        } else {
            let per_sample_cap = (MAX_SESSION_FRAMES / next_n).max(16) & !1;
            for s in &mut self.samples {
                if s.num_frames > per_sample_cap {
                    s.compact_to(per_sample_cap);
                }
            }
            let after_compact: usize = self.samples.iter().map(|s| s.num_frames).sum();
            MAX_SESSION_FRAMES.saturating_sub(after_compact).max(16)
        };

        let gru_dim = self.init_heads.head_hid.c_in;
        let (t_len, gru_out, teacher_logits, effective_spans, seams) =
            if total_frames <= CHUNK_FRAMES && total_frames <= incoming_cap {
                // Short recording within budget: exact single-pass extraction
                let feats = extract_features_v2(pcm, sample_rate, Some(profile));
                let t_len = feats.num_frames;
                if t_len < 6 {
                    return Err("audio sample too short (< 60 ms)".to_string());
                }
                let (gru_out, teacher_logits) =
                    self.base_net.forward_gru_and_logits(&feats.data, t_len);
                (t_len, gru_out, teacher_logits, speech_spans_sec.to_vec(), Vec::new())
            } else {
                // Chunked 30s extraction with 1.5s even-aligned context overlap (+ strided cap if > budget)
                let ranges = select_chunk_ranges(
                    total_frames,
                    incoming_cap,
                    CHUNK_FRAMES,
                    |lo, hi| {
                        let c_lo = (lo as f64) * 0.010;
                        let c_hi = (hi as f64) * 0.010;
                        speech_spans_sec
                            .iter()
                            .any(|&(s0, s1)| s0.is_finite() && s1.is_finite() && s1 > c_lo && s0 < c_hi)
                    },
                );
                let packed_frames: usize = ranges.iter().map(|&(lo, hi)| hi - lo).sum();
                if packed_frames < 6 {
                    return Err("audio sample too short (< 60 ms)".to_string());
                }

                let packed_t_half = (packed_frames + 1) / 2;
                let fs = sample_rate as f64;
                let mut gru_out = Vec::with_capacity(packed_t_half * gru_dim);
                let mut teacher_logits = Vec::with_capacity(packed_frames * 3);

                for &(f_lo, f_hi) in &ranges {
                    let pad_f_lo = f_lo.saturating_sub(OVERLAP_FRAMES);
                    let pad_f_hi = (f_hi + OVERLAP_FRAMES).min(total_frames);
                    let s_lo = (((pad_f_lo as f64) * 0.010 * fs).round() as usize).min(pcm.len());
                    let s_hi = if pad_f_hi >= total_frames {
                        pcm.len()
                    } else {
                        (((pad_f_hi as f64) * 0.010 * fs).round() as usize).min(pcm.len())
                    };
                    let need_f = f_hi - f_lo;
                    let need_m = (need_f + 1) / 2;
                    if s_hi <= s_lo {
                        gru_out.resize(gru_out.len() + need_m * gru_dim, 0.0);
                        teacher_logits.resize(teacher_logits.len() + need_f * 3, 0.0);
                        continue;
                    }
                    let feats = extract_features_v2(&pcm[s_lo..s_hi], sample_rate, Some(profile));
                    let chunk_t = feats.num_frames;
                    let chunk_t_half = (chunk_t + 1) / 2;
                    let (chunk_gru, chunk_logits) =
                        self.base_net.forward_gru_and_logits(&feats.data, chunk_t);

                    let offset_f = f_lo - pad_f_lo;
                    let offset_m = offset_f / 2; // exact because both f_lo and OVERLAP_FRAMES are even
                    let max_f = chunk_t.saturating_sub(1);
                    let max_m = chunk_t_half.saturating_sub(1);

                    for local_f in 0..need_f {
                        let src_f = (offset_f + local_f).min(max_f);
                        teacher_logits.extend_from_slice(&chunk_logits[src_f * 3..(src_f + 1) * 3]);
                    }
                    for local_m in 0..need_m {
                        let src_m = (offset_m + local_m).min(max_m);
                        gru_out.extend_from_slice(&chunk_gru[src_m * gru_dim..(src_m + 1) * gru_dim]);
                    }
                }

                let spans = remap_spans_to_ranges(speech_spans_sec, &ranges);
                let seams = collect_noncontiguous_seams(&ranges);
                (packed_frames, gru_out, teacher_logits, spans, seams)
            };

        let duration = (t_len as f64) * 0.010;
        let t_half = (t_len + 1) / 2;
        debug_assert_eq!(gru_out.len(), t_half * gru_dim);
        debug_assert_eq!(teacher_logits.len(), t_len * 3);

        let mut target_vad = vec![0.0f32; t_len];
        let mut speech_sec = 0.0f64;
        let mut span_count = 0usize;
        for &(s0, s1) in &effective_spans {
            if !s0.is_finite() || !s1.is_finite() || s1 <= s0 {
                continue;
            }
            let c0 = s0.clamp(0.0, duration);
            let c1 = s1.clamp(c0, duration);
            if c1 <= c0 {
                continue;
            }
            speech_sec += c1 - c0;
            span_count += 1;
            let f0 = ((c0 * 100.0).floor() as usize).min(t_len);
            let f1 = ((c1 * 100.0).ceil() as usize).min(t_len);
            for slot in &mut target_vad[f0..f1] {
                *slot = 1.0;
            }
        }

        let mut valid_mask = if self.config.blank_is_silence {
            vec![true; t_len]
        } else {
            target_vad.iter().map(|&v| v > 0.5).collect()
        };

        // Mask ±30 ms (±3 frames) around speech/silence transition edges (skipping non-contiguous seams)
        let mut is_seam = vec![false; t_len];
        for seam in seams {
            if seam < t_len {
                is_seam[seam] = true;
            }
        }
        let mut near_transition = vec![false; t_len];
        let mut transitions = Vec::new();
        for t in 1..t_len {
            if is_seam[t] {
                continue;
            }
            if (target_vad[t] > 0.5) != (target_vad[t - 1] > 0.5) {
                transitions.push(t);
            }
        }
        for edge in transitions {
            let lo = edge.saturating_sub(3);
            let hi = (edge + 3).min(t_len);
            for t in lo..hi {
                valid_mask[t] = false;
                near_transition[t] = true;
            }
        }

        // Guard against 0 negative frames when `blank_is_silence == false`:
        // Mine high-confidence silence/background pseudo-negatives from the frozen teacher
        // (p_vad < 0.12, outside annotated speech spans and transition margins), balanced <= pos_frames.
        if !self.config.blank_is_silence {
            let mut pos_frames = 0usize;
            let mut neg_frames = 0usize;
            for t in 0..t_len {
                if valid_mask[t] {
                    if target_vad[t] > 0.5 {
                        pos_frames += 1;
                    } else {
                        neg_frames += 1;
                    }
                }
            }
            if neg_frames == 0 {
                let mut candidates = Vec::new();
                for t in 0..t_len {
                    if target_vad[t] <= 0.5 && !near_transition[t] {
                        let teacher_p = sigmoid_f32(teacher_logits[t * 3]);
                        if teacher_p < VAD_PSEUDO_NEG_TEACHER_TH {
                            candidates.push(t);
                        }
                    }
                }
                if !candidates.is_empty() {
                    let cap = if pos_frames > 0 {
                        pos_frames
                    } else {
                        (t_len / 4).max(1)
                    };
                    if candidates.len() <= cap {
                        for t in candidates {
                            valid_mask[t] = true;
                        }
                    } else {
                        // Deterministic uniform stride across the recording so both train & val get negatives
                        for i in 0..cap {
                            let t = candidates[(i * candidates.len()) / cap];
                            valid_mask[t] = true;
                        }
                    }
                }
            }
        }

        let valid_frames = valid_mask.iter().filter(|&&v| v).count();
        self.samples.push(VadCachedSample {
            num_frames: t_len,
            t_half,
            gru_dim,
            gru_out,
            teacher_logits,
            target_vad,
            valid_mask,
            speech_sec,
            span_count,
        });

        Ok(SampleStats {
            num_frames: t_len,
            speech_sec,
            phone_boundary_count: 0,
            syl_boundary_count: span_count * 2,
            valid_frames,
        })
    }

    /// Build train/validation split and compute baseline quantized VAD F1 (`0..100`).
    pub fn prepare(&mut self) -> Result<PrepareSummary, String> {
        if self.samples.is_empty() {
            return Err("cannot prepare VadFinetuneSession with 0 samples".to_string());
        }

        self.train_indices.clear();
        self.val_slices.clear();

        let n_samples = self.samples.len();
        let mut train_frames_100 = 0usize;
        let mut val_frames_100 = 0usize;

        let sample_pos_neg = |s: &VadCachedSample| -> (usize, usize) {
            let mut pos = 0usize;
            let mut neg = 0usize;
            for t in 0..s.num_frames {
                if s.valid_mask[t] {
                    if s.target_vad[t] > 0.5 {
                        pos += 1;
                    } else {
                        neg += 1;
                    }
                }
            }
            (pos, neg)
        };

        let mut balanced_candidates: Vec<usize> = (0..n_samples)
            .filter(|&i| {
                let (pos, neg) = sample_pos_neg(&self.samples[i]);
                pos > 0 && neg > 0
            })
            .collect();
        let mut speech_candidates: Vec<usize> = (0..n_samples)
            .filter(|&i| {
                let (pos, _) = sample_pos_neg(&self.samples[i]);
                pos > 0
            })
            .collect();

        let candidates = if balanced_candidates.len() >= 2 {
            &mut balanced_candidates
        } else {
            &mut speech_candidates
        };

        if n_samples >= 3 && candidates.len() >= 2 {
            // Stratified sample-level holdout (~20%, at least 1 annotated speech sample).
            // Never hold out an empty/unannotated tail file.
            let n_val = (((n_samples as f64) * 0.20).round() as usize)
                .clamp(1, candidates.len() - 1);
            candidates.sort_by_key(|&i| {
                let (pos, neg) = sample_pos_neg(&self.samples[i]);
                ((pos > 0 && neg > 0) as u8, pos, i)
            });

            let mut is_val = vec![false; n_samples];
            for k in 0..n_val {
                let pos = ((k * 2 + 1) * candidates.len()) / (2 * n_val);
                let cand = candidates[pos.min(candidates.len() - 1)];
                is_val[cand] = true;
            }

            for (idx, s) in self.samples.iter().enumerate() {
                if !is_val[idx] {
                    for m in 0..s.t_half {
                        self.train_indices.push((idx, m));
                    }
                    train_frames_100 += s.valid_mask.iter().filter(|&&v| v).count();
                } else {
                    self.val_slices.push(VadValSlice {
                        sample_idx: idx,
                        m_lo: 0,
                        m_hi: s.t_half,
                    });
                    val_frames_100 += s.valid_mask.iter().filter(|&&v| v).count();
                }
            }
        } else {
            // 1-2 samples (or < 2 annotated samples): hold out last 20% contiguous 50 Hz frames
            // with an adaptive guard gap `(th / 8).min(100)` so short 3-5s clips retain ~70% train frames.
            for (idx, s) in self.samples.iter().enumerate() {
                let th = s.t_half;
                if th < 8 {
                    for m in 0..th {
                        self.train_indices.push((idx, m));
                    }
                    train_frames_100 += s.valid_mask.iter().filter(|&&v| v).count();
                    continue;
                }
                let val_m = ((th as f64) * 0.20).round().max(4.0) as usize;
                let val_m = val_m.min(th / 3).max(2);
                let guard_m = (th / 8).min(100).min(th.saturating_sub(val_m + 2));
                let val_lo = th.saturating_sub(val_m);
                let train_hi = val_lo.saturating_sub(guard_m);

                for m in 0..train_hi {
                    self.train_indices.push((idx, m));
                }
                let f_train_hi = (train_hi * 2).min(s.num_frames);
                train_frames_100 += s.valid_mask[..f_train_hi].iter().filter(|&&v| v).count();

                self.val_slices.push(VadValSlice {
                    sample_idx: idx,
                    m_lo: val_lo,
                    m_hi: th,
                });
                let f_val_lo = (val_lo * 2).min(s.num_frames);
                val_frames_100 += s.valid_mask[f_val_lo..].iter().filter(|&&v| v).count();
            }
        }

        if self.train_indices.is_empty() {
            return Err("no training frames available after train/validation split".to_string());
        }

        self.train_frames_count = train_frames_100;
        self.val_frames_count = val_frames_100;

        let (before_score, init_val_loss) =
            if self.val_slices.is_empty() || self.val_frames_count == 0 {
                (0.0, f64::INFINITY)
            } else {
                self.evaluate_heads(&self.init_heads)
            };
        self.before_score = before_score;
        self.best_val_score = before_score;
        self.best_val_loss = init_val_loss;
        self.cur_heads = self.init_heads.clone();
        self.best_heads = self.init_heads.clone();
        self.current_epoch = 0;
        self.prepared = true;

        let speech_sec: f64 = self.samples.iter().map(|s| s.speech_sec).sum();
        let boundary_count: usize = self.samples.iter().map(|s| s.span_count * 2).sum();

        Ok(PrepareSummary {
            total_samples: n_samples,
            train_frames: self.train_frames_count,
            val_frames: self.val_frames_count,
            total_epochs: self.total_epochs,
            before_score,
            speech_sec,
            boundary_count,
            train_phone_active: false,
            train_syl_active: false,
        })
    }

    fn evaluate_heads(&self, heads: &VadHeadWeightsF32) -> (f64, f64) {
        if self.val_slices.is_empty() {
            return (0.0, f64::INFINITY);
        }

        let c_mid = heads.head_hid.c_out;
        let mut z_mid = vec![0.0f32; c_mid];
        let mut h_mid = vec![0.0f32; c_mid];
        let mut y = [0.0f32; 6];

        let mut tp = 0usize;
        let mut fp = 0usize;
        let mut fn_cnt = 0usize;
        let mut tn = 0usize;
        let mut val_loss_sum = 0.0f64;
        let mut val_loss_cnt = 0usize;

        // Teacher-anchored fallback stats on unlabeled frames in case a validation slice
        // has 0 explicit negative frames (prevents fake 100% precision/F1 degeneration).
        let mut teacher_neg_tn = 0usize;
        let mut teacher_neg_total = 0usize;
        let mut unlabeled_kd_loss_sum = 0.0f64;
        let mut unlabeled_kd_cnt = 0usize;

        for slice in &self.val_slices {
            let s = &self.samples[slice.sample_idx];
            for m in slice.m_lo..slice.m_hi.min(s.t_half) {
                let x = &s.gru_out[m * s.gru_dim..(m + 1) * s.gru_dim];
                pw_head_forward_frame(x, &heads.head_hid, &heads.head_out, &mut z_mid, &mut h_mid, &mut y);

                for sub in 0..2 {
                    let f = m * 2 + sub;
                    if f >= s.num_frames {
                        continue;
                    }
                    let logit_vad = y[sub * 3];
                    if !s.valid_mask[f] {
                        let teacher_p = sigmoid_f32(s.teacher_logits[f * 3]);
                        let (l_kd, _) = bce_with_logits_and_grad(logit_vad, teacher_p);
                        unlabeled_kd_loss_sum += l_kd as f64;
                        unlabeled_kd_cnt += 1;
                        if s.target_vad[f] <= 0.5 && teacher_p < 0.5 {
                            teacher_neg_total += 1;
                            if logit_vad < 0.0 {
                                teacher_neg_tn += 1;
                            }
                        }
                        continue;
                    }
                    let target = s.target_vad[f];
                    let (lv, _) = focal_bce_loss_and_grad(logit_vad, target, 1.5, 1.0);
                    val_loss_sum += lv as f64;
                    val_loss_cnt += 1;

                    let pred_pos = logit_vad >= 0.0; // p_vad >= 0.50
                    let gt_pos = target > 0.5;
                    match (pred_pos, gt_pos) {
                        (true, true) => tp += 1,
                        (true, false) => fp += 1,
                        (false, true) => fn_cnt += 1,
                        (false, false) => tn += 1,
                    }
                }
            }
        }

        let gt_pos_total = tp + fn_cnt;
        let gt_neg_total = tn + fp;

        if val_loss_cnt == 0 {
            return (0.0, f64::INFINITY);
        }

        let mut mean_loss = val_loss_sum / (val_loss_cnt as f64);

        let score = if gt_pos_total > 0 && gt_neg_total > 0 {
            // Standard non-degenerate VAD F1
            f1_percent(tp, tp + fp, gt_pos_total)
        } else if gt_pos_total > 0 && gt_neg_total == 0 {
            // Degenerate 0-negative validation slice: anchor loss to frozen teacher on unlabeled
            // frames and score with balanced accuracy (or teacher-anchored loss score) instead of fake 100% F1.
            if unlabeled_kd_cnt > 0 {
                let kd_mean = unlabeled_kd_loss_sum / (unlabeled_kd_cnt as f64);
                mean_loss = 0.5 * mean_loss + 0.5 * kd_mean;
            }
            if teacher_neg_total > 0 {
                let recall = (tp as f64) / (gt_pos_total as f64);
                let teacher_spec = (teacher_neg_tn as f64) / (teacher_neg_total as f64);
                0.5 * (recall + teacher_spec) * 100.0
            } else {
                ((-mean_loss).exp() * 100.0).clamp(0.0, 99.9)
            }
        } else if gt_neg_total > 0 {
            (tn as f64) / (gt_neg_total as f64) * 100.0
        } else {
            0.0
        };

        (score.clamp(0.0, 100.0), mean_loss)
    }

    /// Execute one epoch training `head_hid (128->64 ReLU6)` + `head_out (64->6)` with
    /// Focal BCE + Soft Dice on `p_vad` + Teacher KD (`0.35`) on `obstruent` & `stop_cl`
    /// + L2 anchor to `W0` + AdamW.
    pub fn step_epoch(&mut self) -> Result<EpochStepMetrics, String> {
        if !self.prepared {
            return Err("prepare() must be called before step_epoch()".to_string());
        }
        if self.current_epoch >= self.total_epochs {
            return Ok(EpochStepMetrics {
                epoch: self.current_epoch,
                total_epochs: self.total_epochs,
                train_loss: 0.0,
                val_score: self.best_val_score,
                best_val_score: self.best_val_score,
                is_best: false,
                done: true,
            });
        }

        const BATCH_50HZ: usize = 256; // 512 frames @ 100 Hz per mini-batch
        const MAX_M_PER_EPOCH: usize = 8_000;
        const JITTER_AMP: f32 = 0.015;
        const FOCAL_GAMMA: f32 = 1.5;
        const DICE_WEIGHT: f32 = 0.35;
        const KD_AUX_WEIGHT: f32 = 0.35;
        const KD_UNLABELED_VAD_WEIGHT: f32 = 0.20;
        const GRAD_CLIP: f32 = 5.0;

        let lr = scheduled_lr(self.base_lr, self.current_epoch, self.total_epochs);
        let mut order = self.train_indices.clone();
        self.rng.shuffle(&mut order);
        if order.len() > MAX_M_PER_EPOCH {
            order.truncate(MAX_M_PER_EPOCH);
        }

        let gru_dim = self.cur_heads.head_hid.c_in;
        let c_mid = self.cur_heads.head_hid.c_out;
        let mut g_hid = LayerGrads::zeros_like(&self.cur_heads.head_hid);
        let mut g_out = LayerGrads::zeros_like(&self.cur_heads.head_out);
        let mut dh_scratch = vec![0.0f32; c_mid];

        let mut loss_sum = 0.0f64;
        let mut loss_cnt = 0usize;

        // Per-batch cached activations for joint Focal BCE + Soft Dice backward
        let mut batch_x = Vec::with_capacity(BATCH_50HZ * gru_dim);
        let mut batch_z = Vec::with_capacity(BATCH_50HZ * c_mid);
        let mut batch_h = Vec::with_capacity(BATCH_50HZ * c_mid);
        let mut batch_y = Vec::with_capacity(BATCH_50HZ * 6);
        let mut batch_dy = Vec::with_capacity(BATCH_50HZ * 6);
        let mut vad_logits = Vec::with_capacity(BATCH_50HZ * 2);
        let mut vad_targets = Vec::with_capacity(BATCH_50HZ * 2);
        let mut vad_valid = Vec::with_capacity(BATCH_50HZ * 2);
        let mut vad_dice_grads = Vec::with_capacity(BATCH_50HZ * 2);

        for batch in order.chunks(BATCH_50HZ) {
            let bn = batch.len();
            g_hid.zero_out();
            g_out.zero_out();

            batch_x.clear();
            batch_z.resize(bn * c_mid, 0.0);
            batch_h.resize(bn * c_mid, 0.0);
            batch_y.resize(bn * 6, 0.0);
            batch_dy.fill(0.0);
            batch_dy.resize(bn * 6, 0.0);
            vad_logits.clear();
            vad_targets.clear();
            vad_valid.clear();

            let mut active_100hz = 0usize;

            // Forward pass across mini-batch
            for (bi, &(s_idx, m)) in batch.iter().enumerate() {
                let s = &self.samples[s_idx];
                let src = &s.gru_out[m * gru_dim..(m + 1) * gru_dim];
                let x_start = batch_x.len();
                batch_x.extend_from_slice(src);
                for v in &mut batch_x[x_start..x_start + gru_dim] {
                    *v += self.rng.next_signed_f32() * JITTER_AMP;
                }

                pw_head_forward_frame(
                    &batch_x[x_start..x_start + gru_dim],
                    &self.cur_heads.head_hid,
                    &self.cur_heads.head_out,
                    &mut batch_z[bi * c_mid..(bi + 1) * c_mid],
                    &mut batch_h[bi * c_mid..(bi + 1) * c_mid],
                    &mut batch_y[bi * 6..(bi + 1) * 6],
                );

                for sub in 0..2 {
                    let f = m * 2 + sub;
                    if f < s.num_frames {
                        active_100hz += 1;
                        vad_logits.push(batch_y[bi * 6 + sub * 3]);
                        vad_targets.push(s.target_vad[f]);
                        vad_valid.push(s.valid_mask[f]);
                    } else {
                        vad_logits.push(0.0);
                        vad_targets.push(0.0);
                        vad_valid.push(false);
                    }
                }
            }

            if active_100hz == 0 {
                continue;
            }
            let inv_f = 1.0 / (active_100hz as f32);

            // Soft Dice on valid p_vad frames in this mini-batch
            vad_dice_grads.clear();
            vad_dice_grads.resize(bn * 2, 0.0);
            let dice_loss = soft_dice_loss_and_grads(
                &vad_logits,
                &vad_targets,
                &vad_valid,
                &mut vad_dice_grads,
                DICE_WEIGHT,
            );
            // Weight batch Dice loss by `active_100hz` so `loss_sum / loss_cnt` matches the exact
            // objective `mean_frame_loss + DICE_WEIGHT * L_dice` whose gradient is applied below.
            loss_sum += (dice_loss as f64) * (active_100hz as f64);

            // Assemble per-channel gradients and run analytical backward
            for (bi, &(s_idx, m)) in batch.iter().enumerate() {
                let s = &self.samples[s_idx];
                let y_row = &batch_y[bi * 6..(bi + 1) * 6];
                let dy_row = &mut batch_dy[bi * 6..(bi + 1) * 6];
                dy_row.fill(0.0);

                for sub in 0..2 {
                    let f = m * 2 + sub;
                    if f >= s.num_frames {
                        continue;
                    }
                    let base_c = sub * 3;
                    let t_row = &s.teacher_logits[f * 3..(f + 1) * 3];

                    // Channel 0: p_vad
                    if s.valid_mask[f] {
                        let (l_f, g_f) =
                            focal_bce_loss_and_grad(y_row[base_c], s.target_vad[f], FOCAL_GAMMA, 1.0);
                        loss_sum += l_f as f64;
                        loss_cnt += 1;
                        dy_row[base_c] = g_f * inv_f + vad_dice_grads[bi * 2 + sub];
                    } else {
                        // Anchor unlabeled/edge frames to teacher p_vad to avoid drift
                        let tp = sigmoid_f32(t_row[0]);
                        let (l_kd, g_kd) = bce_with_logits_and_grad(y_row[base_c], tp);
                        loss_sum += (KD_UNLABELED_VAD_WEIGHT * l_kd) as f64;
                        loss_cnt += 1;
                        dy_row[base_c] = KD_UNLABELED_VAD_WEIGHT * g_kd * inv_f;
                    }

                    // Channels 1 & 2: obstruent & stop_cl Teacher KD (0.35)
                    for aux in 1..=2 {
                        let z_cur = y_row[base_c + aux];
                        let z_tea = t_row[aux];
                        let p_tea = sigmoid_f32(z_tea);
                        let (l_bce, g_bce) = bce_with_logits_and_grad(z_cur, p_tea);
                        let diff = z_cur - z_tea;
                        let l_mse = 0.15 * 0.5 * diff * diff;
                        let g_mse = 0.15 * diff;
                        loss_sum += (KD_AUX_WEIGHT * (l_bce + l_mse)) as f64;
                        dy_row[base_c + aux] = KD_AUX_WEIGHT * (g_bce + g_mse) * inv_f;
                    }
                }

                pw_head_backward_frame(
                    &batch_x[bi * gru_dim..(bi + 1) * gru_dim],
                    &self.cur_heads.head_out,
                    &batch_z[bi * c_mid..(bi + 1) * c_mid],
                    &batch_h[bi * c_mid..(bi + 1) * c_mid],
                    dy_row,
                    &mut g_hid,
                    &mut g_out,
                    &mut dh_scratch,
                );
            }

            g_hid.add_l2_anchor(
                &self.cur_heads.head_hid,
                &self.init_heads.head_hid,
                self.l2_anchor,
            );
            g_out.add_l2_anchor(
                &self.cur_heads.head_out,
                &self.init_heads.head_out,
                self.l2_anchor,
            );
            clip_two_layer_grads(&mut g_hid, &mut g_out, GRAD_CLIP);
            self.adam_hid
                .apply_step(&mut self.cur_heads.head_hid, &g_hid, lr);
            self.adam_out
                .apply_step(&mut self.cur_heads.head_out, &g_out, lr);
        }

        self.current_epoch += 1;
        let train_loss = if loss_cnt > 0 {
            (loss_sum / (loss_cnt as f64)) as f32
        } else {
            0.0
        };

        let no_val = self.val_slices.is_empty() || self.val_frames_count == 0;
        let (val_score, val_loss) = if no_val {
            (0.0, train_loss as f64)
        } else {
            self.evaluate_heads(&self.cur_heads)
        };
        let is_best = if no_val {
            val_loss.is_finite() && val_loss < self.best_val_loss
        } else {
            val_score > self.best_val_score + 1e-6
                || ((val_score - self.best_val_score).abs() <= 1e-6 && val_loss < self.best_val_loss)
        };
        if is_best {
            self.best_val_score = val_score;
            self.best_val_loss = val_loss;
            self.best_heads = self.cur_heads.clone();
        }

        Ok(EpochStepMetrics {
            epoch: self.current_epoch,
            total_epochs: self.total_epochs,
            train_loss,
            val_score,
            best_val_score: self.best_val_score,
            is_best,
            done: self.current_epoch >= self.total_epochs,
        })
    }

    /// Re-quantize `best_heads` into a valid `.tgnn v2` binary, round-trip verify with
    /// `VadNetV2::from_bytes`, and compute the honest post-quantization `after_score`.
    pub fn finish(&self, model_tag: &str) -> Result<FinetuneOutput, String> {
        if !self.prepared {
            return Err("prepare() must be called before finish()".to_string());
        }

        let tgnn_bytes = self
            .base_net
            .clone_with_updated_heads_to_bytes(&self.best_heads, model_tag);
        let quantized_net = VadNetV2::from_bytes(&tgnn_bytes).map_err(|e| e.to_string())?;
        let quantized_heads = quantized_net
            .extract_head_weights_f32()
            .map_err(|e| e.to_string())?;
        let (after_score, _) = self.evaluate_heads(&quantized_heads);

        let speech_sec: f64 = self.samples.iter().map(|s| s.speech_sec).sum();
        let boundary_count: usize = self.samples.iter().map(|s| s.span_count * 2).sum();

        Ok(FinetuneOutput {
            tgnn_bytes,
            before_score: self.before_score,
            after_score,
            speech_sec,
            boundary_count,
            file_count: self.samples.len(),
            improved: after_score > self.before_score + 1e-4,
        })
    }
}

// =========================================================================
// Unit Tests
// =========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::{
        active_models_info, active_seg2_net, active_vad2_net, builtin_seg2_net, builtin_vad2_net,
        inspect_tgnn_bytes, reset_active_seg2_model, reset_active_vad2_model,
        set_active_seg2_model_bytes, set_active_vad2_model_bytes, FEATURE_DIM_V2,
    };
    use std::f64::consts::TAU;

    fn synth_alternating_speech(
        sample_rate: u32,
        duration_sec: f64,
        seed: u64,
    ) -> (Vec<f32>, Vec<(f64, f64)>, Vec<f64>, Vec<f64>) {
        let n = (sample_rate as f64 * duration_sec).round() as usize;
        let fs = sample_rate as f64;
        let mut rng = DetRng::new(seed);
        let mut pcm = vec![0.0f32; n];
        // Tiny background floor
        for slot in &mut pcm {
            *slot = rng.next_signed_f32() * 0.001;
        }

        // Repeat CV syllable pattern every 0.45s: [0.06s fricative] + [0.18s harmonic vowel] + [0.21s pause]
        let mut spans = Vec::new();
        let mut syl_bounds = Vec::new();
        let mut phone_bounds = Vec::new();

        let mut t_cur = 0.25f64;
        let mut idx = 0usize;
        while t_cur + 0.30 < duration_sec {
            let t_cons_start = t_cur;
            let t_vowel_start = t_cur + 0.07;
            let t_end = t_cur + 0.25;
            spans.push((t_cons_start, t_end));
            syl_bounds.push(t_cons_start);
            syl_bounds.push(t_end);
            phone_bounds.push(t_cons_start);
            phone_bounds.push(t_vowel_start);
            phone_bounds.push(t_end);

            let f0 = 145.0 + ((idx % 4) as f64) * 20.0;
            let s0 = (t_cons_start * fs) as usize;
            let s_mid = (t_vowel_start * fs) as usize;
            let s1 = ((t_end * fs) as usize).min(n);

            let mut prev_n = 0.0f32;
            for i in s0..s_mid.min(n) {
                let n0 = rng.next_signed_f32();
                // High-passed fricative noise
                pcm[i] += (n0 - 0.88 * prev_n) * 0.16;
                prev_n = n0;
            }
            for i in s_mid.min(n)..s1 {
                let t = (i as f64) / fs;
                let env = ((t - t_vowel_start) / 0.012)
                    .min(1.0)
                    .min(((t_end - t) / 0.015).min(1.0));
                let v = 0.42 * (TAU * f0 * t).sin()
                    + 0.28 * (TAU * 3.0 * f0 * t).sin()
                    + 0.18 * (TAU * 5.0 * f0 * t).sin()
                    + 0.10 * (TAU * 9.0 * f0 * t).sin();
                pcm[i] += (v * env * 0.55) as f32;
            }

            t_cur += 0.45;
            idx += 1;
        }

        (pcm, spans, phone_bounds, syl_bounds)
    }

    #[test]
    fn test_seg_v2_and_vad_v2_tgnn_roundtrip_serialization_parity() {
        let (pcm, _, _, _) = synth_alternating_speech(16_000, 1.2, 0x1111_2222);
        let feats = extract_features_v2(&pcm, 16_000, None);
        let t_len = feats.num_frames;
        assert!(t_len >= 100);
        assert_eq!(feats.data.len(), t_len * FEATURE_DIM_V2);

        // 1. SegNetV2 round-trip parity (< 1e-4 max logit diff)
        let seg_orig = builtin_seg2_net();
        let (trunk, orig_logits) = seg_orig.forward_trunk_and_logits(&feats.data, t_len);
        assert_eq!(trunk.len(), t_len * (seg_orig.header.hidden_dim as usize));
        assert_eq!(orig_logits.len(), t_len * SEG_V2_OUT_DIM);

        let seg_heads = seg_orig
            .extract_head_weights_f32()
            .expect("extract SegNetV2 heads");
        let seg_bytes = seg_orig.clone_with_updated_heads_to_bytes(&seg_heads, "seg-rt-test");
        let seg_meta = inspect_tgnn_bytes(&seg_bytes).expect("inspect SegNetV2 bytes");
        assert_eq!(seg_meta.kind, "seg");
        assert_eq!(seg_meta.model_tag, "seg-rt-test");

        let seg_reloaded = SegNetV2::from_bytes(&seg_bytes).expect("parse round-tripped SegNetV2");
        let rt_logits = seg_reloaded.forward_features(&feats.data, t_len);
        let mut max_seg_diff = 0.0f32;
        for (&a, &b) in orig_logits.iter().zip(rt_logits.iter()) {
            max_seg_diff = max_seg_diff.max((a - b).abs());
        }
        assert!(
            max_seg_diff < 1e-4,
            "SegNetV2 round-trip max logit diff = {max_seg_diff:.3e} >= 1e-4"
        );

        // 2. VadNetV2 round-trip parity (< 1e-4 max logit diff)
        let vad_orig = builtin_vad2_net();
        let (gru_out, vad_orig_logits) = vad_orig.forward_gru_and_logits(&feats.data, t_len);
        assert_eq!(gru_out.len(), ((t_len + 1) / 2) * 128);
        assert_eq!(vad_orig_logits.len(), t_len * 3);

        let vad_heads = vad_orig
            .extract_head_weights_f32()
            .expect("extract VadNetV2 heads");
        let vad_bytes = vad_orig.clone_with_updated_heads_to_bytes(&vad_heads, "vad-rt-test");
        let vad_meta = inspect_tgnn_bytes(&vad_bytes).expect("inspect VadNetV2 bytes");
        assert_eq!(vad_meta.kind, "vad");
        assert_eq!(vad_meta.model_tag, "vad-rt-test");

        let vad_reloaded = VadNetV2::from_bytes(&vad_bytes).expect("parse round-tripped VadNetV2");
        let vad_rt_logits = vad_reloaded.forward_features(&feats.data, t_len);
        let mut max_vad_diff = 0.0f32;
        for (&a, &b) in vad_orig_logits.iter().zip(vad_rt_logits.iter()) {
            max_vad_diff = max_vad_diff.max((a - b).abs());
        }
        assert!(
            max_vad_diff < 1e-4,
            "VadNetV2 round-trip max logit diff = {max_vad_diff:.3e} >= 1e-4"
        );
    }

    #[test]
    fn test_finite_difference_gradient_check_conv1d_k3_relu6_pw_head() {
        // Small deterministic Conv1d(k=3) + ReLU6 + PW head for exact numerical gradient verification
        let mut rng = DetRng::new(0xABCD_EF01_2345_6789);
        let t_len = 7usize;
        let c_in = 6usize;
        let c_mid = 5usize;
        let c_out = 2usize;

        let trunk: Vec<f32> = (0..t_len * c_in)
            .map(|_| rng.next_signed_f32() * 0.8)
            .collect();
        let targets: Vec<f32> = (0..t_len * c_out)
            .map(|i| if i % 3 == 0 { 0.85 } else { 0.10 })
            .collect();
        let teacher_logits: Vec<f32> = (0..t_len * c_out)
            .map(|_| rng.next_signed_f32() * 0.7)
            .collect();

        let l0 = LayerWeightsF32 {
            c_in,
            c_out: c_mid,
            kernel: 3,
            weights: (0..c_mid * 3 * c_in)
                .map(|_| rng.next_signed_f32() * 0.15)
                .collect(),
            // Exercise all 3 ReLU6 regions (active (0,6), dead <0, saturated >6) strictly away from kinks 0 and 6
            biases: (0..c_mid)
                .map(|o| match o {
                    0 => -2.0,
                    1 => 8.0,
                    _ => 2.5 + rng.next_signed_f32() * 0.4,
                })
                .collect(),
        };
        let l1 = LayerWeightsF32 {
            c_in: c_mid,
            c_out,
            kernel: 1,
            weights: (0..c_out * c_mid)
                .map(|_| rng.next_signed_f32() * 0.25)
                .collect(),
            biases: (0..c_out).map(|_| rng.next_signed_f32() * 0.2).collect(),
        };

        // Run production f32 forward + analytical backward
        let mut an_g0 = LayerGrads::zeros_like(&l0);
        let mut an_g1 = LayerGrads::zeros_like(&l1);
        {
            let mut patch = vec![0.0f32; 3 * c_in];
            let mut z = vec![0.0f32; c_mid];
            let mut h = vec![0.0f32; c_mid];
            let mut dh = vec![0.0f32; c_mid];
            let mut y = vec![0.0f32; c_out];
            let mut dy = vec![0.0f32; c_out];
            for t in 0..t_len {
                fill_conv_k3_patch(&trunk, t_len, c_in, t, 0.0, None, &mut patch);
                conv_k3_head_forward_frame(&patch, &l0, &l1, &mut z, &mut h, &mut y);
                for m in 0..c_out {
                    let tgt = targets[t * c_out + m];
                    let tp = sigmoid_f32(teacher_logits[t * c_out + m]);
                    let (_, gs) = focal_bce_loss_and_grad(y[m], tgt, 1.5, 4.0);
                    let (_, gk) = bce_with_logits_and_grad(y[m], tp);
                    dy[m] = gs + 0.25 * gk;
                }
                conv_k3_head_backward_frame(
                    &patch, &l1, &z, &h, &dy, &mut an_g0, &mut an_g1, &mut dh,
                );
            }
        }

        // High-precision f64 loss oracle for cancellation-free central finite differences (eps = 1e-6)
        let mut w0_64: Vec<f64> = l0.weights.iter().map(|&v| v as f64).collect();
        let mut b0_64: Vec<f64> = l0.biases.iter().map(|&v| v as f64).collect();
        let mut w1_64: Vec<f64> = l1.weights.iter().map(|&v| v as f64).collect();
        let mut b1_64: Vec<f64> = l1.biases.iter().map(|&v| v as f64).collect();
        let eval_f64 = |w0: &[f64], b0: &[f64], w1: &[f64], b1: &[f64]| -> f64 {
            let row0 = 3 * c_in;
            let mut patch = vec![0.0f64; row0];
            let mut h = vec![0.0f64; c_mid];
            let mut total = 0.0f64;
            for t in 0..t_len {
                let t0 = t.saturating_sub(1);
                let t1 = t;
                let t2 = (t + 1).min(t_len - 1);
                for ci in 0..c_in {
                    patch[ci] = trunk[t0 * c_in + ci] as f64;
                    patch[c_in + ci] = trunk[t1 * c_in + ci] as f64;
                    patch[2 * c_in + ci] = trunk[t2 * c_in + ci] as f64;
                }
                for o in 0..c_mid {
                    let mut z = b0[o];
                    for j in 0..row0 {
                        z += w0[o * row0 + j] * patch[j];
                    }
                    h[o] = z.clamp(0.0, 6.0);
                }
                for m in 0..c_out {
                    let mut y = b1[m];
                    for o in 0..c_mid {
                        y += w1[m * c_mid + o] * h[o];
                    }
                    let tgt = targets[t * c_out + m] as f64;
                    let tp = 1.0 / (1.0 + (-(teacher_logits[t * c_out + m] as f64)).exp());
                    let p = 1.0 / (1.0 + (-y).exp());
                    let bce_s = y.max(0.0) - y * tgt + (-y.abs()).exp().ln_1p();
                    let w_pos = 1.0 + (4.0 - 1.0) * tgt;
                    let l_sup = w_pos * (p - tgt).abs().powf(1.5) * bce_s;
                    let bce_k = y.max(0.0) - y * tp + (-y.abs()).exp().ln_1p();
                    total += l_sup + 0.25 * bce_k;
                }
            }
            total
        };

        let eps = 1e-6f64;
        let mut max_rel_err = 0.0f64;
        let mut worst_info = String::new();
        let mut record_err = |tag: &str, idx: usize, num: f64, ana: f64| {
            let rel = (num - ana).abs() / (num.abs().max(ana.abs()).max(1e-5));
            if rel > max_rel_err {
                max_rel_err = rel;
                worst_info = format!(
                    "{tag}[{idx}]: num={num:.6e}, ana={ana:.6e}, abs={:.3e}, rel={rel:.3e}",
                    (num - ana).abs()
                );
            }
        };

        // Check every single parameter of l0.weights, l0.biases, l1.weights, l1.biases!
        for idx in 0..w0_64.len() {
            let orig = w0_64[idx];
            w0_64[idx] = orig + eps;
            let lp = eval_f64(&w0_64, &b0_64, &w1_64, &b1_64);
            w0_64[idx] = orig - eps;
            let lm = eval_f64(&w0_64, &b0_64, &w1_64, &b1_64);
            w0_64[idx] = orig;
            record_err("l0.w", idx, (lp - lm) / (2.0 * eps), an_g0.dw[idx] as f64);
        }
        for idx in 0..b0_64.len() {
            let orig = b0_64[idx];
            b0_64[idx] = orig + eps;
            let lp = eval_f64(&w0_64, &b0_64, &w1_64, &b1_64);
            b0_64[idx] = orig - eps;
            let lm = eval_f64(&w0_64, &b0_64, &w1_64, &b1_64);
            b0_64[idx] = orig;
            record_err("l0.b", idx, (lp - lm) / (2.0 * eps), an_g0.db[idx] as f64);
        }
        for idx in 0..w1_64.len() {
            let orig = w1_64[idx];
            w1_64[idx] = orig + eps;
            let lp = eval_f64(&w0_64, &b0_64, &w1_64, &b1_64);
            w1_64[idx] = orig - eps;
            let lm = eval_f64(&w0_64, &b0_64, &w1_64, &b1_64);
            w1_64[idx] = orig;
            record_err("l1.w", idx, (lp - lm) / (2.0 * eps), an_g1.dw[idx] as f64);
        }
        for idx in 0..b1_64.len() {
            let orig = b1_64[idx];
            b1_64[idx] = orig + eps;
            let lp = eval_f64(&w0_64, &b0_64, &w1_64, &b1_64);
            b1_64[idx] = orig - eps;
            let lm = eval_f64(&w0_64, &b0_64, &w1_64, &b1_64);
            b1_64[idx] = orig;
            record_err("l1.b", idx, (lp - lm) / (2.0 * eps), an_g1.db[idx] as f64);
        }

        assert!(
            max_rel_err < 1e-3,
            "Conv1d(k=3)+ReLU6+PW finite-diff gradient max_rel_err={max_rel_err:.3e} >= 1e-3 ({worst_info})"
        );
    }

    #[test]
    fn test_finite_difference_gradient_check_vad_pw_head_and_soft_dice() {
        let mut rng = DetRng::new(0x7777_8888_9999_AAAA);
        let m_len = 6usize;
        let c_in = 8usize;
        let c_mid = 5usize;
        let c_out = 6usize;

        let gru: Vec<f32> = (0..m_len * c_in)
            .map(|_| rng.next_signed_f32() * 0.7)
            .collect();
        let targets: Vec<f32> = (0..m_len * 2)
            .map(|i| if i % 2 == 0 { 1.0 } else { 0.0 })
            .collect();
        let valid: Vec<bool> = vec![true; m_len * 2];

        let l0 = LayerWeightsF32 {
            c_in,
            c_out: c_mid,
            kernel: 1,
            weights: (0..c_mid * c_in)
                .map(|_| rng.next_signed_f32() * 0.15)
                .collect(),
            // Exercise all 3 ReLU6 regions (active (0,6), dead <0, saturated >6) strictly away from kinks 0 and 6
            biases: (0..c_mid)
                .map(|o| match o {
                    0 => -2.0,
                    1 => 8.0,
                    _ => 2.5 + rng.next_signed_f32() * 0.3,
                })
                .collect(),
        };
        let l1 = LayerWeightsF32 {
            c_in: c_mid,
            c_out,
            kernel: 1,
            weights: (0..c_out * c_mid)
                .map(|_| rng.next_signed_f32() * 0.25)
                .collect(),
            biases: (0..c_out).map(|_| rng.next_signed_f32() * 0.2).collect(),
        };

        // Production f32 forward + analytical backward
        let mut an_g0 = LayerGrads::zeros_like(&l0);
        let mut an_g1 = LayerGrads::zeros_like(&l1);
        {
            let mut zs = vec![0.0f32; m_len * c_mid];
            let mut hs = vec![0.0f32; m_len * c_mid];
            let mut ys = vec![0.0f32; m_len * c_out];
            let mut vad_l = Vec::with_capacity(m_len * 2);
            for m in 0..m_len {
                pw_head_forward_frame(
                    &gru[m * c_in..(m + 1) * c_in],
                    &l0,
                    &l1,
                    &mut zs[m * c_mid..(m + 1) * c_mid],
                    &mut hs[m * c_mid..(m + 1) * c_mid],
                    &mut ys[m * c_out..(m + 1) * c_out],
                );
                vad_l.push(ys[m * c_out]);
                vad_l.push(ys[m * c_out + 3]);
            }
            let mut dice_g = vec![0.0f32; m_len * 2];
            let _ = soft_dice_loss_and_grads(&vad_l, &targets, &valid, &mut dice_g, 0.35);
            let mut dh = vec![0.0f32; c_mid];
            let mut dy = [0.0f32; 6];
            for m in 0..m_len {
                dy.fill(0.0);
                for sub in 0..2 {
                    let (_, gf) = focal_bce_loss_and_grad(
                        ys[m * c_out + sub * 3],
                        targets[m * 2 + sub],
                        1.5,
                        1.0,
                    );
                    dy[sub * 3] = gf + dice_g[m * 2 + sub];
                }
                pw_head_backward_frame(
                    &gru[m * c_in..(m + 1) * c_in],
                    &l1,
                    &zs[m * c_mid..(m + 1) * c_mid],
                    &hs[m * c_mid..(m + 1) * c_mid],
                    &dy,
                    &mut an_g0,
                    &mut an_g1,
                    &mut dh,
                );
            }
        }

        // High-precision f64 loss oracle for cancellation-free central finite differences (eps = 1e-6)
        let mut w0_64: Vec<f64> = l0.weights.iter().map(|&v| v as f64).collect();
        let mut b0_64: Vec<f64> = l0.biases.iter().map(|&v| v as f64).collect();
        let mut w1_64: Vec<f64> = l1.weights.iter().map(|&v| v as f64).collect();
        let mut b1_64: Vec<f64> = l1.biases.iter().map(|&v| v as f64).collect();
        let eval_f64 = |w0: &[f64], b0: &[f64], w1: &[f64], b1: &[f64]| -> f64 {
            let mut h = vec![0.0f64; c_mid];
            let mut sum_inter = 0.0f64;
            let mut sum_p = 0.0f64;
            let mut sum_y = 0.0f64;
            let mut focal_sum = 0.0f64;
            for m in 0..m_len {
                for o in 0..c_mid {
                    let mut z = b0[o];
                    for ci in 0..c_in {
                        z += w0[o * c_in + ci] * (gru[m * c_in + ci] as f64);
                    }
                    h[o] = z.clamp(0.0, 6.0);
                }
                for sub in 0..2 {
                    let ch = sub * 3;
                    let mut y = b1[ch];
                    for o in 0..c_mid {
                        y += w1[ch * c_mid + o] * h[o];
                    }
                    let tgt = targets[m * 2 + sub] as f64;
                    let p = 1.0 / (1.0 + (-y).exp());
                    let bce = y.max(0.0) - y * tgt + (-y.abs()).exp().ln_1p();
                    focal_sum += (p - tgt).abs().powf(1.5) * bce;
                    sum_inter += p * tgt;
                    sum_p += p;
                    sum_y += tgt;
                }
            }
            let dice = 0.35 * (1.0 - (2.0 * sum_inter + 1.0) / (sum_p + sum_y + 1.0));
            focal_sum + dice
        };

        let eps = 1e-6f64;
        let mut max_rel_err = 0.0f64;
        let mut record_err = |num: f64, ana: f64| {
            let rel = (num - ana).abs() / num.abs().max(ana.abs()).max(1e-5);
            max_rel_err = max_rel_err.max(rel);
        };

        for idx in 0..w0_64.len() {
            let orig = w0_64[idx];
            w0_64[idx] = orig + eps;
            let lp = eval_f64(&w0_64, &b0_64, &w1_64, &b1_64);
            w0_64[idx] = orig - eps;
            let lm = eval_f64(&w0_64, &b0_64, &w1_64, &b1_64);
            w0_64[idx] = orig;
            record_err((lp - lm) / (2.0 * eps), an_g0.dw[idx] as f64);
        }
        for idx in 0..b0_64.len() {
            let orig = b0_64[idx];
            b0_64[idx] = orig + eps;
            let lp = eval_f64(&w0_64, &b0_64, &w1_64, &b1_64);
            b0_64[idx] = orig - eps;
            let lm = eval_f64(&w0_64, &b0_64, &w1_64, &b1_64);
            b0_64[idx] = orig;
            record_err((lp - lm) / (2.0 * eps), an_g0.db[idx] as f64);
        }
        for idx in 0..w1_64.len() {
            let orig = w1_64[idx];
            w1_64[idx] = orig + eps;
            let lp = eval_f64(&w0_64, &b0_64, &w1_64, &b1_64);
            w1_64[idx] = orig - eps;
            let lm = eval_f64(&w0_64, &b0_64, &w1_64, &b1_64);
            w1_64[idx] = orig;
            record_err((lp - lm) / (2.0 * eps), an_g1.dw[idx] as f64);
        }
        for idx in 0..b1_64.len() {
            let orig = b1_64[idx];
            b1_64[idx] = orig + eps;
            let lp = eval_f64(&w0_64, &b0_64, &w1_64, &b1_64);
            b1_64[idx] = orig - eps;
            let lm = eval_f64(&w0_64, &b0_64, &w1_64, &b1_64);
            b1_64[idx] = orig;
            record_err((lp - lm) / (2.0 * eps), an_g1.db[idx] as f64);
        }

        assert!(
            max_rel_err < 1e-3,
            "VAD PW+ReLU6+SoftDice finite-diff gradient max_rel_err={max_rel_err:.3e} >= 1e-3"
        );
    }

    #[test]
    fn test_end_to_end_seg_and_vad_finetune_and_registry_hotswap() {
        // Ensure clean registry state before & after test
        reset_active_seg2_model();
        reset_active_vad2_model();

        let info_init = active_models_info();
        assert_eq!(info_init.seg_id, "builtin");
        assert_eq!(info_init.vad_id, "builtin");

        // 1. SegFinetuneSession end-to-end with 3 synthetic samples
        let mut seg_sess = SegFinetuneSession::from_builtin(SegFinetuneConfig {
            intensity: FinetuneIntensity::Conservative,
            blank_is_silence: false,
            train_phone: true,
            train_syl: true,
        })
        .expect("init SegFinetuneSession");

        for i in 0..3u64 {
            let (pcm, spans, pb, sb) = synth_alternating_speech(16_000, 1.8, 1000 + i);
            let stats = seg_sess
                .add_sample(&pcm, 16_000, &pb, &sb, &spans)
                .expect("add seg sample");
            assert!(stats.num_frames >= 170);
            assert!(stats.valid_frames > 0);
        }

        let seg_prep = seg_sess.prepare().expect("prepare SegFinetuneSession");
        assert_eq!(seg_prep.total_samples, 3);
        assert!(seg_prep.train_frames > 0);
        assert!(seg_prep.val_frames > 0);
        assert!(seg_prep.train_phone_active && seg_prep.train_syl_active);

        let mut seg_first_loss = 0.0f32;
        let mut seg_last_loss = 0.0f32;
        for ep in 0..seg_prep.total_epochs {
            let m = seg_sess.step_epoch().expect("step seg epoch");
            assert!(m.train_loss.is_finite());
            if ep == 0 {
                seg_first_loss = m.train_loss;
            }
            seg_last_loss = m.train_loss;
            if ep + 1 == seg_prep.total_epochs {
                assert!(m.done);
            }
        }
        assert!(
            seg_last_loss < seg_first_loss,
            "SegFinetuneSession training loss should decrease: first={seg_first_loss:.4}, last={seg_last_loss:.4}"
        );

        let seg_out = seg_sess.finish("my-dialect-seg").expect("finish SegFinetuneSession");
        assert_eq!(seg_out.file_count, 3);
        assert!(seg_out.before_score.is_finite() && seg_out.after_score.is_finite());

        // Hot-swap into ModelRegistry and verify active_models_info + inspect
        let seg_meta = set_active_seg2_model_bytes("profile-seg-1".to_string(), &seg_out.tgnn_bytes)
            .expect("activate finetuned seg model");
        assert_eq!(seg_meta.kind, "seg");
        assert_eq!(seg_meta.profile_id, "profile-seg-1");
        assert_eq!(seg_meta.model_tag, "my-dialect-seg");
        assert_eq!(active_models_info().seg_id, "profile-seg-1");
        assert_eq!(active_seg2_net().header.model_tag, "my-dialect-seg");

        // Builtin singleton must remain permanently immutable!
        assert_ne!(builtin_seg2_net().header.model_tag, "my-dialect-seg");

        // Reject wrong arch in set_active_vad2_model_bytes
        assert!(set_active_vad2_model_bytes("bad".to_string(), &seg_out.tgnn_bytes).is_err());

        // 2. VadFinetuneSession end-to-end with single sample (tests contiguous tail holdout + guard gap)
        let mut vad_sess = VadFinetuneSession::from_builtin(VadFinetuneConfig {
            intensity: FinetuneIntensity::Conservative,
            blank_is_silence: true,
        })
        .expect("init VadFinetuneSession");

        let (pcm_long, spans_long, _, _) = synth_alternating_speech(16_000, 4.5, 4242);
        let vad_stats = vad_sess
            .add_sample(&pcm_long, 16_000, &spans_long)
            .expect("add vad sample");
        assert!(vad_stats.num_frames >= 440);

        let vad_prep = vad_sess.prepare().expect("prepare VadFinetuneSession");
        assert_eq!(vad_prep.total_samples, 1);
        assert!(vad_prep.train_frames > 0 && vad_prep.val_frames > 0);

        let mut vad_first_loss = 0.0f32;
        let mut vad_last_loss = 0.0f32;
        for ep in 0..vad_prep.total_epochs {
            let m = vad_sess.step_epoch().expect("step vad epoch");
            assert!(m.train_loss.is_finite());
            if ep == 0 {
                vad_first_loss = m.train_loss;
            }
            vad_last_loss = m.train_loss;
        }
        assert!(
            vad_last_loss < vad_first_loss,
            "VadFinetuneSession training loss should decrease: first={vad_first_loss:.4}, last={vad_last_loss:.4}"
        );

        let vad_out = vad_sess.finish("my-room-vad").expect("finish VadFinetuneSession");
        assert_eq!(vad_out.file_count, 1);
        assert!(vad_out.before_score.is_finite() && vad_out.after_score.is_finite());

        let vad_meta = set_active_vad2_model_bytes("profile-vad-1".to_string(), &vad_out.tgnn_bytes)
            .expect("activate finetuned vad model");
        assert_eq!(vad_meta.kind, "vad");
        assert_eq!(vad_meta.model_tag, "my-room-vad");
        assert_eq!(active_models_info().vad_id, "profile-vad-1");
        assert_eq!(active_vad2_net().header.model_tag, "my-room-vad");
        assert_ne!(builtin_vad2_net().header.model_tag, "my-room-vad");

        // Reject wrong arch in set_active_seg2_model_bytes
        assert!(set_active_seg2_model_bytes("bad".to_string(), &vad_out.tgnn_bytes).is_err());

        // Reset back to builtin
        reset_active_seg2_model();
        reset_active_vad2_model();
        let info_reset = active_models_info();
        assert_eq!(info_reset.seg_id, "builtin");
        assert_eq!(info_reset.vad_id, "builtin");
        assert!(std::ptr::eq(active_seg2_net().as_ref(), builtin_seg2_net()));
        assert!(std::ptr::eq(active_vad2_net().as_ref(), builtin_vad2_net()));
    }

    #[test]
    fn test_seg_decoupled_syl_only_preserves_phone_and_manner_heads() {
        let (pcm, spans, _, sb) = synth_alternating_speech(16_000, 3.6, 9001);
        let feats = extract_features_v2(&pcm, 16_000, None);
        let orig_logits = builtin_seg2_net().forward_features(&feats.data, feats.num_frames);

        // Provide ONLY syllable boundaries (empty phone_bounds)
        let mut sess = SegFinetuneSession::from_builtin(SegFinetuneConfig {
            intensity: FinetuneIntensity::Conservative,
            blank_is_silence: false,
            train_phone: true,
            train_syl: true,
        })
        .expect("init syl-only session");
        sess.add_sample(&pcm, 16_000, &[], &sb, &spans)
            .expect("add syl-only sample");
        let prep = sess.prepare().expect("prepare syl-only session");
        assert!(!prep.train_phone_active, "phone head must stay disabled when no phone bounds provided");
        assert!(prep.train_syl_active, "syl head must be active");

        for _ in 0..prep.total_epochs {
            sess.step_epoch().expect("step syl-only epoch");
        }
        let out = sess.finish("syl-only-test").expect("finish syl-only session");
        let reloaded = SegNetV2::from_bytes(&out.tgnn_bytes).expect("parse syl-only .tgnn");
        let new_logits = reloaded.forward_features(&feats.data, feats.num_frames);

        let mut max_phone_diff = 0.0f32;
        let mut max_manner_diff = 0.0f32;
        for t in 0..feats.num_frames {
            let a = &orig_logits[t * SEG_V2_OUT_DIM..(t + 1) * SEG_V2_OUT_DIM];
            let b = &new_logits[t * SEG_V2_OUT_DIM..(t + 1) * SEG_V2_OUT_DIM];
            max_phone_diff = max_phone_diff.max((a[0] - b[0]).abs()).max((a[1] - b[1]).abs());
            for c in 3..SEG_V2_OUT_DIM {
                max_manner_diff = max_manner_diff.max((a[c] - b[c]).abs());
            }
        }
        assert!(
            max_phone_diff < 1e-4,
            "untouched phone head drifted: {max_phone_diff:.3e}"
        );
        assert!(
            max_manner_diff < 1e-4,
            "untouched manner/articulatory head drifted: {max_manner_diff:.3e}"
        );
    }

    #[test]
    fn test_chunked_over_30s_extraction_parity() {
        // 34.0 s clip (> 30s CHUNK_FRAMES) exercises 30s chunked extraction with 1.5s overlap
        // on both SegFinetuneSession and VadFinetuneSession.
        let (pcm, spans, pb, sb) = synth_alternating_speech(16_000, 34.0, 0x3030_5555);
        let profile = prescan_global_energy_profile(&pcm, 16_000);
        let full_feats = extract_features_v2(&pcm, 16_000, Some(profile));
        let t_len = full_feats.num_frames;
        assert!(t_len > CHUNK_FRAMES, "expected >30s frames, got {t_len}");

        // 1. SegFinetuneSession chunked parity vs unchunked reference
        let seg_net = builtin_seg2_net();
        let (ref_trunk, ref_full_logits) = seg_net.forward_trunk_and_logits(&full_feats.data, t_len);

        let mut seg_sess = SegFinetuneSession::from_builtin(SegFinetuneConfig::default())
            .expect("init seg chunk parity session");
        let seg_stats = seg_sess
            .add_sample(&pcm, 16_000, &pb, &sb, &spans)
            .expect("add >30s seg sample");
        assert_eq!(seg_stats.num_frames, t_len);

        let cached_seg = &seg_sess.samples[0];
        let td = cached_seg.trunk_dim;
        assert_eq!(cached_seg.trunk.len(), t_len * td);
        assert_eq!(cached_seg.teacher_logits.len(), t_len * 3);

        // Compare interior frames right across the 30.0s chunk seam (29.0s..31.0s)
        // and inside both chunks. Because `extract_features_v2` uses a +/-4s P08 sliding
        // noise floor and 1.5s chunk overlap, check close numerical parity.
        let mut max_seg_logit_diff = 0.0f32;
        let mut sum_seg_logit_diff = 0.0f64;
        let mut cnt_seg = 0usize;
        for t in 100..(t_len - 100) {
            for c in 0..3 {
                let a = cached_seg.teacher_logits[t * 3 + c];
                let b = ref_full_logits[t * SEG_V2_OUT_DIM + c];
                let d = (a - b).abs();
                max_seg_logit_diff = max_seg_logit_diff.max(d);
                sum_seg_logit_diff += d as f64;
                cnt_seg += 1;
            }
        }
        let mean_seg_logit_diff = sum_seg_logit_diff / (cnt_seg as f64);
        assert!(
            mean_seg_logit_diff < 0.05 && max_seg_logit_diff < 0.50,
            "Seg >30s chunked vs full logit drift too large: mean={mean_seg_logit_diff:.4}, max={max_seg_logit_diff:.4}"
        );
        // Verify trunk cosine similarity across the 30s seam (frame 2995..3005)
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for t in 2990..3010 {
            for d in 0..td {
                let va = cached_seg.trunk[t * td + d] as f64;
                let vb = ref_trunk[t * td + d] as f64;
                dot += va * vb;
                na += va * va;
                nb += vb * vb;
            }
        }
        let cos_sim = dot / (na.sqrt() * nb.sqrt() + 1e-12);
        assert!(
            cos_sim > 0.99,
            "Seg >30s trunk cosine similarity across 30s seam too low: {cos_sim:.5}"
        );

        // 2. VadFinetuneSession chunked parity vs unchunked reference
        let vad_net = builtin_vad2_net();
        let (ref_gru, ref_vad_logits) = vad_net.forward_gru_and_logits(&full_feats.data, t_len);

        let mut vad_sess = VadFinetuneSession::from_builtin(VadFinetuneConfig {
            intensity: FinetuneIntensity::Conservative,
            blank_is_silence: true,
        })
        .expect("init vad chunk parity session");
        let vad_stats = vad_sess
            .add_sample(&pcm, 16_000, &spans)
            .expect("add >30s vad sample");
        assert_eq!(vad_stats.num_frames, t_len);

        let cached_vad = &vad_sess.samples[0];
        assert_eq!(cached_vad.t_half, (t_len + 1) / 2);
        assert_eq!(cached_vad.gru_out.len(), cached_vad.t_half * cached_vad.gru_dim);
        assert_eq!(cached_vad.teacher_logits.len(), t_len * 3);

        let mut sum_vad_p_diff = 0.0f64;
        let mut cnt_vad = 0usize;
        for t in 100..(t_len - 100) {
            let pa = sigmoid_f32(cached_vad.teacher_logits[t * 3]);
            let pb = sigmoid_f32(ref_vad_logits[t * 3]);
            sum_vad_p_diff += (pa - pb).abs() as f64;
            cnt_vad += 1;
        }
        let mean_vad_p_diff = sum_vad_p_diff / (cnt_vad as f64);
        assert!(
            mean_vad_p_diff < 0.03,
            "VAD >30s chunked vs full p_vad mean diff too large: {mean_vad_p_diff:.4}"
        );

        // Verify BiGRU 50 Hz cosine similarity across the 30s seam (m = 1495..1505)
        let gd = cached_vad.gru_dim;
        let mut g_dot = 0.0f64;
        let mut g_na = 0.0f64;
        let mut g_nb = 0.0f64;
        for m in 1495..1505 {
            for d in 0..gd {
                let va = cached_vad.gru_out[m * gd + d] as f64;
                let vb = ref_gru[m * gd + d] as f64;
                g_dot += va * vb;
                g_na += va * va;
                g_nb += vb * vb;
            }
        }
        let gru_cos = g_dot / (g_na.sqrt() * g_nb.sqrt() + 1e-12);
        assert!(
            gru_cos > 0.99,
            "VAD >30s BiGRU cosine similarity across 30s seam too low: {gru_cos:.5}"
        );

        // 3. Verify compact_to strictly caps frames and preserves valid structures
        let mut seg_sample = seg_sess.samples.pop().unwrap();
        seg_sample.compact_to(1_200);
        assert!(seg_sample.num_frames <= 1_200 && seg_sample.num_frames >= 500);
        assert_eq!(seg_sample.trunk.len(), seg_sample.num_frames * seg_sample.trunk_dim);
        assert_eq!(seg_sample.teacher_logits.len(), seg_sample.num_frames * 3);

        let mut vad_sample = vad_sess.samples.pop().unwrap();
        vad_sample.compact_to(1_200);
        assert!(vad_sample.num_frames <= 1_200 && vad_sample.num_frames >= 500);
        assert_eq!(vad_sample.gru_out.len(), vad_sample.t_half * vad_sample.gru_dim);
    }

    #[test]
    fn test_vad_blank_is_silence_false_has_negative_frames_and_guards_eval() {
        let (pcm, spans, _, _) = synth_alternating_speech(16_000, 4.5, 0xBAD0_1234);
        let mut vad_sess = VadFinetuneSession::from_builtin(VadFinetuneConfig {
            intensity: FinetuneIntensity::Conservative,
            blank_is_silence: false,
        })
        .expect("init VadFinetuneSession with blank_is_silence=false");

        let stats = vad_sess
            .add_sample(&pcm, 16_000, &spans)
            .expect("add sample with blank_is_silence=false");
        assert!(stats.valid_frames > 0);

        let s = &vad_sess.samples[0];
        let mut pos_cnt = 0usize;
        let mut neg_cnt = 0usize;
        for t in 0..s.num_frames {
            if s.valid_mask[t] {
                if s.target_vad[t] > 0.5 {
                    pos_cnt += 1;
                } else {
                    neg_cnt += 1;
                }
            }
        }
        assert!(pos_cnt > 0, "expected positive speech frames");
        assert!(
            neg_cnt > 0,
            "blank_is_silence=false must mine teacher pseudo-negatives so neg_frames > 0"
        );
        assert!(
            neg_cnt <= pos_cnt,
            "mined pseudo-negatives ({neg_cnt}) must be balanced <= pos_frames ({pos_cnt})"
        );

        let prep = vad_sess.prepare().expect("prepare VadFinetuneSession");
        assert!(prep.train_frames > 0 && prep.val_frames > 0);
        let step = vad_sess.step_epoch().expect("step epoch");
        assert!(step.train_loss.is_finite());

        // Explicitly verify degenerate 0-negative validation slice does NOT award fake 100% F1
        // to an always-positive head!
        let sample_mut = &mut vad_sess.samples[0];
        for t in 0..sample_mut.num_frames {
            if sample_mut.target_vad[t] <= 0.5 {
                sample_mut.valid_mask[t] = false;
            }
        }
        let mut always_speech_heads = vad_sess.init_heads.clone();
        always_speech_heads.head_out.weights.fill(0.0);
        always_speech_heads.head_out.biases.fill(10.0); // sigmoid(+10) ~= 1.0 everywhere
        let (deg_score, deg_loss) = vad_sess.evaluate_heads(&always_speech_heads);
        assert!(
            deg_score < 95.0,
            "degenerate 0-negative slice must not report fake 100% F1 for all-speech head, got {deg_score:.2}"
        );
        assert!(
            deg_loss.is_finite() && deg_loss > 0.1,
            "degenerate 0-negative slice should reflect teacher-anchored penalty loss, got {deg_loss:.4}"
        );
    }

    #[test]
    fn test_tiny_corpus_span_lt_12_updates_best_heads() {
        // 1. SegFinetuneSession with tiny span (< 12 valid frames -> empty val_slices)
        let (pcm_seg, _, _, _) = synth_alternating_speech(16_000, 0.6, 0x7147_0001);
        let tiny_pb = vec![0.25];
        let tiny_sb = vec![0.25];
        // Tiny speech span of 60 ms -> ~10 frames (< 12) so val_slices is empty!
        let tiny_spans = vec![(0.22, 0.28)];

        let mut seg_sess = SegFinetuneSession::from_builtin(SegFinetuneConfig {
            intensity: FinetuneIntensity::Conservative,
            blank_is_silence: false,
            train_phone: true,
            train_syl: true,
        })
        .expect("init tiny SegFinetuneSession");
        seg_sess
            .add_sample(&pcm_seg, 16_000, &tiny_pb, &tiny_sb, &tiny_spans)
            .expect("add tiny seg sample");
        let seg_prep = seg_sess.prepare().expect("prepare tiny SegFinetuneSession");
        assert_eq!(
            seg_prep.val_frames, 0,
            "tiny span < 12 should produce 0 validation frames"
        );
        assert!(seg_sess.val_slices.is_empty());
        assert!(
            seg_sess.best_val_loss.is_infinite(),
            "best_val_loss must initialize to INFINITY (never 0.0) when val_slices is empty"
        );

        let mut any_best_seg = false;
        for _ in 0..4 {
            let m = seg_sess.step_epoch().expect("step tiny seg epoch");
            if m.is_best {
                any_best_seg = true;
            }
        }
        assert!(
            any_best_seg,
            "tiny-corpus SegFinetuneSession must mark at least one epoch is_best"
        );
        let max_seg_weight_delta = seg_sess
            .best_heads
            .head_phone_1
            .weights
            .iter()
            .zip(seg_sess.init_heads.head_phone_1.weights.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_seg_weight_delta > 1e-6,
            "tiny-corpus SegFinetuneSession best_heads remained frozen at init_heads! delta={max_seg_weight_delta:.3e}"
        );

        // 2. VadFinetuneSession with tiny clip (< 160 ms -> t_half < 8 -> empty val_slices)
        let (pcm_vad, _, _, _) = synth_alternating_speech(16_000, 0.12, 0x7147_0002);
        let mut vad_sess = VadFinetuneSession::from_builtin(VadFinetuneConfig {
            intensity: FinetuneIntensity::Conservative,
            blank_is_silence: true,
        })
        .expect("init tiny VadFinetuneSession");
        vad_sess
            .add_sample(&pcm_vad, 16_000, &[(0.02, 0.08)])
            .expect("add tiny vad sample");
        let vad_prep = vad_sess.prepare().expect("prepare tiny VadFinetuneSession");
        assert_eq!(vad_prep.val_frames, 0);
        assert!(vad_sess.best_val_loss.is_infinite());

        let mut any_best_vad = false;
        for _ in 0..4 {
            let m = vad_sess.step_epoch().expect("step tiny vad epoch");
            if m.is_best {
                any_best_vad = true;
            }
        }
        assert!(any_best_vad, "tiny-corpus VadFinetuneSession must update best_heads");
        let max_vad_weight_delta = vad_sess
            .best_heads
            .head_out
            .weights
            .iter()
            .zip(vad_sess.init_heads.head_out.weights.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_vad_weight_delta > 1e-6,
            "tiny-corpus VadFinetuneSession best_heads remained frozen at init_heads! delta={max_vad_weight_delta:.3e}"
        );
    }

    #[test]
    fn test_adaptive_guard_gap_and_stratified_holdout() {
        // 1. Adaptive guard gap on a 3.5s single clip should retain > 60% training frames
        // (previously a fixed 200-frame guard gap left only ~23% for training).
        let (pcm_short, spans_short, pb_short, sb_short) =
            synth_alternating_speech(16_000, 3.5, 0xA0A0_0001);
        let mut seg_single = SegFinetuneSession::from_builtin(SegFinetuneConfig {
            intensity: FinetuneIntensity::Conservative,
            blank_is_silence: true,
            train_phone: true,
            train_syl: true,
        })
        .expect("init single-clip seg session");
        let st = seg_single
            .add_sample(&pcm_short, 16_000, &pb_short, &sb_short, &spans_short)
            .expect("add 3.5s clip");
        let prep_single = seg_single.prepare().expect("prepare 3.5s clip");
        let train_ratio = (prep_single.train_frames as f64) / (st.valid_frames as f64);
        assert!(
            train_ratio > 0.60,
            "3.5s clip should retain >60% train frames with adaptive guard gap, got {:.1}%",
            train_ratio * 100.0
        );

        // 2. Stratified holdout with >= 3 samples where the tail file is empty/unannotated:
        // validation must pick an annotated sample, NOT the empty tail sample!
        let mut seg_multi = SegFinetuneSession::from_builtin(SegFinetuneConfig {
            intensity: FinetuneIntensity::Conservative,
            blank_is_silence: false,
            train_phone: true,
            train_syl: true,
        })
        .expect("init stratified seg session");
        for i in 0..2u64 {
            let (pcm, spans, pb, sb) = synth_alternating_speech(16_000, 1.8, 700 + i);
            seg_multi
                .add_sample(&pcm, 16_000, &pb, &sb, &spans)
                .expect("add annotated sample");
        }
        // Tail sample #2 has 0 boundaries & 0 speech spans (unannotated file)
        let (pcm_empty, _, _, _) = synth_alternating_speech(16_000, 1.8, 799);
        seg_multi
            .add_sample(&pcm_empty, 16_000, &[], &[], &[])
            .expect("add empty tail sample");

        let prep_multi = seg_multi.prepare().expect("prepare stratified seg session");
        assert!(prep_multi.val_frames > 0);
        assert_eq!(seg_multi.val_slices.len(), 1);
        assert_ne!(
            seg_multi.val_slices[0].sample_idx, 2,
            "stratified holdout must not hold out the unannotated empty tail file"
        );
    }
}
