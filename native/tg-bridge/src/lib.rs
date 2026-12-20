//! Minimal C-ABI bridge exposing `tg-core` capabilities to Python `ctypes`.
//!
//! All exported symbols communicate via UTF-8 JSON C strings allocated by Rust
//! and released with [`tg_bridge_free_string`]. Every FFI entry point is wrapped
//! in [`std::panic::catch_unwind`] so Rust panics never unwind across the C ABI.

use std::ffi::{c_char, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};

use serde::{Deserialize, Serialize};
use tg_core::acoustic_split::{AcousticClass, AcousticSplitInput, SplitGranularity};
use tg_core::model::{CollectionItem, EngineInfo, TextGrid, TierDiagnostics};
use tg_core::nn::{
    active_models_info, active_seg2_net, active_vad2_net, align_split_boundaries_seg_v2,
    builtin_seg2_net, builtin_vad2_net, detect_speech_segments_vad_v2,
    extract_acoustic_snap_peaks_seg_v2, extract_vad_posteriors_v2_with_model,
    snap_boundary_to_acoustic_edge_seg_v2, AcousticSnapKind, AcousticSnapPeak, ActiveModelsInfo,
    TgnnHeader, VadParams, VadSegment, BUILTIN_SEG2_BYTES, BUILTIN_VAD2_BYTES,
};

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ErrorPayload {
    ok: bool,
    error: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct VersionPayload {
    ok: bool,
    bridge_version: &'static str,
    core: EngineInfo,
    capabilities: Vec<&'static str>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ModelMetadataPayload {
    kind: &'static str,
    model_tag: String,
    version: u16,
    arch_id: u16,
    sample_rate: u32,
    hop_samples: u16,
    in_dim: u16,
    out_dim: u16,
    hidden_dim: u16,
    num_layers: u16,
    layer_count: usize,
    weight_bytes: u32,
    channel_count: u32,
    crc32_ieee: u32,
    byte_len: usize,
    initialized: bool,
}

impl ModelMetadataPayload {
    fn from_header(
        kind: &'static str,
        header: &TgnnHeader,
        layer_count: usize,
        byte_len: usize,
    ) -> Self {
        Self {
            kind,
            model_tag: header.model_tag.clone(),
            version: header.version,
            arch_id: header.arch_id,
            sample_rate: header.sample_rate,
            hop_samples: header.hop_samples,
            in_dim: header.in_dim,
            out_dim: header.out_dim,
            hidden_dim: header.hidden_dim,
            num_layers: header.num_layers,
            layer_count,
            weight_bytes: header.weight_bytes,
            channel_count: header.channel_count,
            crc32_ieee: header.crc32_ieee,
            byte_len,
            initialized: true,
        }
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ModelsInfoPayload {
    ok: bool,
    active: ActiveModelsInfo,
    seg: ModelMetadataPayload,
    vad: ModelMetadataPayload,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ParseTextGridPayload {
    ok: bool,
    source_format: String,
    textgrid: TextGrid,
    diagnostics: Vec<TierDiagnostics>,
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct VadV2Options {
    #[serde(alias = "min_speech_sec")]
    min_speech_sec: Option<f64>,
    #[serde(alias = "min_silence_sec")]
    min_silence_sec: Option<f64>,
    threshold: Option<f32>,
    #[serde(alias = "frame_ms")]
    frame_ms: Option<f64>,
    #[serde(alias = "hop_ms")]
    hop_ms: Option<f64>,
    #[serde(alias = "min_speech_ms")]
    min_speech_ms: Option<f64>,
    #[serde(alias = "merge_gap_ms")]
    merge_gap_ms: Option<f64>,
    #[serde(alias = "split_gap_ms")]
    split_gap_ms: Option<f64>,
    #[serde(alias = "pad_ms")]
    pad_ms: Option<f64>,
    #[serde(alias = "pad_sec")]
    pad_sec: Option<f64>,
    #[serde(alias = "snap_zero_crossing")]
    snap_zero_crossing: Option<bool>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct VadV2Payload {
    ok: bool,
    segments: Vec<[f64; 2]>,
    duration_sec: f64,
    used_neural: bool,
    model_tag: String,
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct AlignSplitSegV2Request {
    #[serde(alias = "start_sec")]
    start_sec: Option<f64>,
    #[serde(alias = "end_sec")]
    end_sec: Option<f64>,
    #[serde(alias = "samples_origin_sec")]
    samples_origin_sec: Option<f64>,
    #[serde(alias = "unit_count")]
    unit_count: Option<usize>,
    #[serde(alias = "duration_weights")]
    duration_weights: Option<Vec<f64>>,
    #[serde(alias = "acoustic_classes")]
    acoustic_classes: Option<Vec<String>>,
    granularity: Option<String>,
    #[serde(alias = "allow_fallback")]
    allow_fallback: Option<bool>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct AlignSplitSegV2Payload {
    ok: bool,
    boundaries: Vec<f64>,
    chars_bounds: Vec<[f64; 2]>,
    confidence: f64,
    used_neural: bool,
    fallback_reason: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SnapBoundarySegV2Request {
    #[serde(alias = "target_time")]
    target_time: f64,
    #[serde(alias = "min_time")]
    min_time: f64,
    #[serde(alias = "max_time")]
    max_time: f64,
    #[serde(default, alias = "max_snap_sec")]
    max_snap_sec: Option<f64>,
    #[serde(default, alias = "samples_origin_sec")]
    samples_origin_sec: Option<f64>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SnapBoundarySegV2Payload {
    ok: bool,
    snapped_time: f64,
    original_time: f64,
    delta_ms: f64,
    confidence: f64,
    snapped: bool,
}

fn into_c_string_ptr(json: String) -> *mut c_char {
    match CString::new(json) {
        Ok(cstr) => cstr.into_raw(),
        Err(_) => {
            let fallback = CString::new(
                r#"{"ok":false,"error":"Internal FFI serialization produced interior NUL byte"}"#,
            )
            .expect("static fallback JSON cannot contain NUL");
            fallback.into_raw()
        }
    }
}

fn serialize_json_response<T: Serialize>(value: &T) -> *mut c_char {
    match serde_json::to_string(value) {
        Ok(json) => into_c_string_ptr(json),
        Err(err) => error_json_ptr(format!("JSON serialization error: {err}")),
    }
}

fn error_json_ptr(message: impl Into<String>) -> *mut c_char {
    let payload = ErrorPayload {
        ok: false,
        error: message.into(),
    };
    let json = serde_json::to_string(&payload).unwrap_or_else(|_| {
        r#"{"ok":false,"error":"Failed to serialize error payload"}"#.to_string()
    });
    into_c_string_ptr(json)
}

fn panic_payload_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        format!("Rust panic across FFI boundary: {s}")
    } else if let Some(s) = payload.downcast_ref::<String>() {
        format!("Rust panic across FFI boundary: {s}")
    } else {
        "Rust panic across FFI boundary (unknown payload)".to_string()
    }
}

fn run_ffi_json<F>(f: F) -> *mut c_char
where
    F: FnOnce() -> *mut c_char,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(ptr) => ptr,
        Err(payload) => error_json_ptr(panic_payload_message(payload)),
    }
}

unsafe fn slice_from_raw_samples<'a>(
    samples: *const f32,
    len: usize,
    sample_rate: u32,
) -> Result<&'a [f32], String> {
    if sample_rate == 0 {
        return Err("Invalid argument: sample_rate must be > 0".to_string());
    }
    if len == 0 {
        return Ok(&[]);
    }
    if samples.is_null() {
        return Err("Invalid argument: Null samples pointer with non-zero length".to_string());
    }
    Ok(std::slice::from_raw_parts(samples, len))
}

unsafe fn parse_optional_c_str<'a>(ptr: *const c_char) -> Result<Option<&'a str>, String> {
    if ptr.is_null() {
        return Ok(None);
    }
    CStr::from_ptr(ptr)
        .to_str()
        .map(Some)
        .map_err(|err| format!("Invalid UTF-8 JSON argument: {err}"))
}

fn parse_granularity(raw: Option<&str>) -> Result<SplitGranularity, String> {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        None | Some("") | Some("syllable") => Ok(SplitGranularity::Syllable),
        Some("phone") | Some("phoneme") => Ok(SplitGranularity::Phone),
        Some("word") => Ok(SplitGranularity::Word),
        Some("onset-rime") | Some("onset_rime") => Ok(SplitGranularity::OnsetRime),
        Some("delimiter") => Ok(SplitGranularity::Delimiter),
        Some("tone-split") | Some("tone_split") => Ok(SplitGranularity::ToneSplit),
        Some(other) => Err(format!("Invalid granularity: {other}")),
    }
}

fn parse_acoustic_class(raw: &str) -> AcousticClass {
    match raw.trim().to_ascii_lowercase().as_str() {
        "voiceless-obs" | "voiceless_obs" => AcousticClass::VoicelessObs,
        "voiced-obs" | "voiced_obs" => AcousticClass::VoicedObs,
        "nasal-liquid" | "nasal_liquid" => AcousticClass::NasalLiquid,
        "vowel" => AcousticClass::Vowel,
        "syllable" => AcousticClass::Syllable,
        _ => AcousticClass::Other,
    }
}

fn find_zero_crossing_local(samples: &[f32], sample_rate: u32, t_sec: f64) -> f64 {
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

fn detect_vad_v2_with_threshold(
    mono: &[f32],
    sample_rate: u32,
    params: &VadParams,
    threshold: f32,
    model: &tg_core::nn::VadNetV2,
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

    let hi_f = threshold.clamp(0.05, 0.95);
    let lo_f = (hi_f * 0.36).clamp(0.04, (hi_f * 0.85).max(0.04));
    let obs_f = (hi_f * 0.27).clamp(0.05, 0.25);
    let hi_q = (hi_f * 255.0).round() as u8;
    let lo_q = (lo_f * 255.0).round() as u8;
    let obs_q = (obs_f * 255.0).round() as u8;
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

    if !params.snap_zero_crossing || padded.is_empty() {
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
        let s = find_zero_crossing_local(mono, sample_rate, seg.start).clamp(lo, seg.end);
        let e = find_zero_crossing_local(mono, sample_rate, seg.end).clamp(s, hi);
        if e > s {
            out.push(VadSegment { start: s, end: e });
        }
    }
    out
}

/// Return bridge version, `tg-core` engine metadata, and supported capabilities as JSON.
#[no_mangle]
pub extern "C" fn tg_bridge_version() -> *mut c_char {
    run_ffi_json(|| {
        let payload = VersionPayload {
            ok: true,
            bridge_version: env!("CARGO_PKG_VERSION"),
            core: tg_core::engine_info("c-abi"),
            capabilities: vec![
                "textgrid_parse_long",
                "textgrid_parse_short",
                "textgrid_parse_chronological",
                "textgrid_parse_binary",
                "textgrid_diagnostics",
                "tgnn_v2_seg",
                "tgnn_v2_vad",
                "vad_v2",
                "seg_v2",
                "snap_v2",
            ],
        };
        serialize_json_response(&payload)
    })
}

/// Initialize and verify both embedded `.tgnn v2` models (`SegNetV2` and `VadNetV2`)
/// and return their validated header metadata as JSON.
#[no_mangle]
pub extern "C" fn tg_bridge_models_info_json() -> *mut c_char {
    run_ffi_json(|| {
        let seg_net = builtin_seg2_net();
        let vad_net = builtin_vad2_net();
        let active = active_models_info();

        let payload = ModelsInfoPayload {
            ok: true,
            active,
            seg: ModelMetadataPayload::from_header(
                "seg",
                &seg_net.header,
                seg_net.layers.len(),
                BUILTIN_SEG2_BYTES.len(),
            ),
            vad: ModelMetadataPayload::from_header(
                "vad",
                &vad_net.header,
                vad_net.layers.len(),
                BUILTIN_VAD2_BYTES.len(),
            ),
        };
        serialize_json_response(&payload)
    })
}

/// Parse Praat TextGrid/Collection bytes with `tg_core::codec::parse_praat_bytes`,
/// run `tg_core::ops::scan_diagnostics`, and return `{ok, sourceFormat, textgrid, diagnostics}`
/// or `{ok: false, error}` as JSON.
///
/// # Safety
/// When `len > 0`, `data` must point to a valid readable byte buffer of at least `len` bytes
/// for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn tg_bridge_parse_textgrid_json(
    data: *const u8,
    len: usize,
) -> *mut c_char {
    run_ffi_json(|| {
        if len == 0 {
            return error_json_ptr("Parse error: Empty input");
        }
        if data.is_null() {
            return error_json_ptr("Invalid argument: Null data pointer with non-zero length");
        }

        let bytes = std::slice::from_raw_parts(data, len);
        match tg_core::codec::parse_praat_bytes(bytes, "") {
            Ok(doc) => {
                let source_format = doc.source_format;
                let maybe_tg = doc.items.into_iter().find_map(|item| match item {
                    CollectionItem::TextGrid(tg) => Some(tg),
                    CollectionItem::Sound(_) => None,
                });
                match maybe_tg {
                    Some(tg) => {
                        let diagnostics = tg_core::ops::scan_diagnostics(&tg);
                        let payload = ParseTextGridPayload {
                            ok: true,
                            source_format,
                            textgrid: tg,
                            diagnostics,
                        };
                        serialize_json_response(&payload)
                    }
                    None => error_json_ptr("Parse error: No TextGrid found inside Praat document"),
                }
            }
            Err(err) => error_json_ptr(err.to_string()),
        }
    })
}

/// Run `TGrid-VAD 1.0` (`VadNetV2`) voice activity detection on a zero-copy PCM `f32` buffer.
///
/// # Safety
/// - When `len > 0`, `samples` must point to a valid readable buffer of at least `len` `f32` values.
/// - When non-null, `options_json` must point to a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn tg_bridge_detect_speech_vad_v2_json(
    samples: *const f32,
    len: usize,
    sample_rate: u32,
    options_json: *const c_char,
) -> *mut c_char {
    run_ffi_json(|| {
        let slice = match slice_from_raw_samples(samples, len, sample_rate) {
            Ok(s) => s,
            Err(err) => return error_json_ptr(err),
        };
        let opts: VadV2Options = match parse_optional_c_str(options_json) {
            Ok(Some(s)) if !s.trim().is_empty() => match serde_json::from_str(s) {
                Ok(parsed) => parsed,
                Err(err) => return error_json_ptr(format!("Invalid options_json: {err}")),
            },
            Ok(_) => VadV2Options::default(),
            Err(err) => return error_json_ptr(err),
        };

        let mut params = VadParams::default();
        if let Some(v) = opts.frame_ms {
            if !v.is_finite() || v <= 0.0 {
                return error_json_ptr("Invalid argument: frameMs must be > 0");
            }
            params.frame_ms = v;
        }
        if let Some(v) = opts.hop_ms {
            if !v.is_finite() || v <= 0.0 {
                return error_json_ptr("Invalid argument: hopMs must be > 0");
            }
            params.hop_ms = v;
        }
        if let Some(v) = opts.min_speech_ms {
            if !v.is_finite() || v < 0.0 {
                return error_json_ptr("Invalid argument: minSpeechMs must be >= 0");
            }
            params.min_speech_ms = v;
        }
        if let Some(v) = opts.min_speech_sec {
            if !v.is_finite() || v < 0.0 {
                return error_json_ptr("Invalid argument: minSpeechSec must be >= 0");
            }
            params.min_speech_ms = v * 1000.0;
        }
        if let Some(v) = opts.merge_gap_ms {
            if !v.is_finite() || v < 0.0 {
                return error_json_ptr("Invalid argument: mergeGapMs must be >= 0");
            }
            params.merge_gap_ms = v;
        }
        if let Some(v) = opts.split_gap_ms {
            if !v.is_finite() || v < 0.0 {
                return error_json_ptr("Invalid argument: splitGapMs must be >= 0");
            }
            params.split_gap_ms = v;
        }
        if let Some(v) = opts.min_silence_sec {
            if !v.is_finite() || v < 0.0 {
                return error_json_ptr("Invalid argument: minSilenceSec must be >= 0");
            }
            let ms = v * 1000.0;
            params.merge_gap_ms = ms;
            if opts.split_gap_ms.is_none() {
                params.split_gap_ms = params.split_gap_ms.max(ms);
            }
        }
        if let Some(v) = opts.pad_ms {
            if !v.is_finite() || v < 0.0 {
                return error_json_ptr("Invalid argument: padMs must be >= 0");
            }
            params.pad_ms = v;
        }
        if let Some(v) = opts.pad_sec {
            if !v.is_finite() || v < 0.0 {
                return error_json_ptr("Invalid argument: padSec must be >= 0");
            }
            params.pad_ms = v * 1000.0;
        }
        if let Some(v) = opts.snap_zero_crossing {
            params.snap_zero_crossing = v;
        }

        let model = active_vad2_net();
        let duration_sec = (slice.len() as f64) / (sample_rate as f64);

        let raw_segments = if slice.is_empty() {
            Vec::new()
        } else if let Some(th) = opts.threshold {
            if !th.is_finite() {
                return error_json_ptr("Invalid argument: threshold must be finite");
            }
            detect_vad_v2_with_threshold(slice, sample_rate, &params, th, model.as_ref())
        } else {
            detect_speech_segments_vad_v2(slice, sample_rate, &params, model.as_ref())
        };

        let segments: Vec<[f64; 2]> = raw_segments
            .into_iter()
            .map(|seg| [seg.start, seg.end])
            .collect();

        let payload = VadV2Payload {
            ok: true,
            segments,
            duration_sec,
            used_neural: true,
            model_tag: model.header.model_tag.clone(),
        };
        serialize_json_response(&payload)
    })
}

/// Align internal split boundaries within `[startSec, endSec]` using `TGrid-AcouSeg 2.0` (`SegNetV2`).
/// Callers should pass a context-padded PCM buffer covering `±0.65 s` around `[startSec, endSec]`.
///
/// # Safety
/// - When `len > 0`, `samples` must point to a valid readable buffer of at least `len` `f32` values.
/// - When non-null, `request_json` must point to a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn tg_bridge_align_split_seg_v2_json(
    samples: *const f32,
    len: usize,
    sample_rate: u32,
    request_json: *const c_char,
) -> *mut c_char {
    run_ffi_json(|| {
        let slice = match slice_from_raw_samples(samples, len, sample_rate) {
            Ok(s) => s,
            Err(err) => return error_json_ptr(err),
        };
        let req_str = match parse_optional_c_str(request_json) {
            Ok(Some(s)) if !s.trim().is_empty() => s,
            Ok(_) => return error_json_ptr("Invalid argument: request_json is required"),
            Err(err) => return error_json_ptr(err),
        };
        let req: AlignSplitSegV2Request = match serde_json::from_str(req_str) {
            Ok(parsed) => parsed,
            Err(err) => return error_json_ptr(format!("Invalid request_json: {err}")),
        };

        let samples_origin_sec = req.samples_origin_sec.unwrap_or(0.0);
        if !samples_origin_sec.is_finite() {
            return error_json_ptr("Invalid argument: samplesOriginSec must be finite");
        }
        let duration_sec = (slice.len() as f64) / (sample_rate as f64);
        let xmin = req.start_sec.unwrap_or(samples_origin_sec);
        let xmax = req.end_sec.unwrap_or(samples_origin_sec + duration_sec);
        if !xmin.is_finite() || !xmax.is_finite() || xmax <= xmin {
            return error_json_ptr(format!(
                "Invalid time range: startSec={xmin}, endSec={xmax}"
            ));
        }

        let unit_count = req
            .unit_count
            .or_else(|| req.duration_weights.as_ref().map(|w| w.len()))
            .unwrap_or(0);
        if unit_count == 0 {
            return error_json_ptr("Invalid argument: unitCount must be >= 1");
        }

        let granularity = match parse_granularity(req.granularity.as_deref()) {
            Ok(g) => g,
            Err(err) => return error_json_ptr(err),
        };
        let allow_fallback = req.allow_fallback.unwrap_or(true);

        if unit_count == 1 {
            let payload = AlignSplitSegV2Payload {
                ok: true,
                boundaries: Vec::new(),
                chars_bounds: vec![[xmin, xmax]],
                confidence: 1.0,
                used_neural: false,
                fallback_reason: Some("single_unit".to_string()),
            };
            return serialize_json_response(&payload);
        }

        let weights: Vec<f64> = match req.duration_weights {
            Some(w) if !w.is_empty() => {
                if w.len() != unit_count {
                    return error_json_ptr(format!(
                        "Invalid argument: durationWeights length ({}) != unitCount ({unit_count})",
                        w.len()
                    ));
                }
                w
            }
            _ => vec![1.0; unit_count],
        };

        let default_class = if granularity == SplitGranularity::Syllable {
            AcousticClass::Syllable
        } else {
            AcousticClass::Other
        };
        let mut classes: Vec<AcousticClass> = match req.acoustic_classes {
            Some(raw) if !raw.is_empty() => raw.iter().map(|s| parse_acoustic_class(s)).collect(),
            _ => vec![default_class; unit_count],
        };
        classes.resize(unit_count, default_class);

        let input = AcousticSplitInput {
            samples: slice,
            sample_rate,
            samples_origin_sec,
            xmin,
            xmax,
            granularity,
            duration_weights: &weights,
            acoustic_classes: &classes,
            f0_frames: None,
            pause_after_indices: &[],
            pinned_cuts: &[],
        };

        let model = active_seg2_net();
        let out = align_split_boundaries_seg_v2(&input, model.as_ref());

        let dur = xmax - xmin;
        let min_dur = (0.040_f64).max(0.015 * (unit_count as f64));
        let fallback_reason = if out.fallback_to_equal {
            let reason = if slice.is_empty() {
                "empty_audio"
            } else if sample_rate < 4000 {
                "sample_rate_too_low"
            } else if granularity == SplitGranularity::ToneSplit {
                "tone_split_granularity"
            } else if dur > 25.0 {
                "duration_exceeds_25s"
            } else if dur + 1e-9 < min_dur {
                "duration_too_short"
            } else {
                "fallback_to_equal"
            };
            Some(reason.to_string())
        } else {
            None
        };

        if out.fallback_to_equal && !allow_fallback {
            return error_json_ptr(format!(
                "Neural segmentation fell back to equal split ({})",
                fallback_reason.as_deref().unwrap_or("unknown")
            ));
        }

        let mut chars_bounds = Vec::with_capacity(unit_count);
        let mut prev = xmin;
        for &cut in &out.cuts {
            chars_bounds.push([prev, cut]);
            prev = cut;
        }
        chars_bounds.push([prev, xmax]);

        let payload = AlignSplitSegV2Payload {
            ok: true,
            boundaries: out.cuts,
            chars_bounds,
            confidence: out.confidence,
            used_neural: !out.fallback_to_equal,
            fallback_reason,
        };
        serialize_json_response(&payload)
    })
}

/// Snap a single boundary timestamp to the strongest nearby acoustic edge using `TGrid-AcouSeg 2.0`.
///
/// # Safety
/// - When `len > 0`, `samples` must point to a valid readable buffer of at least `len` `f32` values.
/// - When non-null, `request_json` must point to a valid NUL-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn tg_bridge_snap_boundary_seg_v2_json(
    samples: *const f32,
    len: usize,
    sample_rate: u32,
    request_json: *const c_char,
) -> *mut c_char {
    run_ffi_json(|| {
        let slice = match slice_from_raw_samples(samples, len, sample_rate) {
            Ok(s) => s,
            Err(err) => return error_json_ptr(err),
        };
        let req_str = match parse_optional_c_str(request_json) {
            Ok(Some(s)) if !s.trim().is_empty() => s,
            Ok(_) => return error_json_ptr("Invalid argument: request_json is required"),
            Err(err) => return error_json_ptr(err),
        };
        let req: SnapBoundarySegV2Request = match serde_json::from_str(req_str) {
            Ok(parsed) => parsed,
            Err(err) => return error_json_ptr(format!("Invalid request_json: {err}")),
        };

        if !req.target_time.is_finite() || !req.min_time.is_finite() || !req.max_time.is_finite() {
            return error_json_ptr(
                "Invalid argument: targetTime, minTime, and maxTime must be finite",
            );
        }
        if req.max_time < req.min_time {
            return error_json_ptr(format!(
                "Invalid bounds: maxTime ({}) < minTime ({})",
                req.max_time, req.min_time
            ));
        }

        let samples_origin_sec = req.samples_origin_sec.unwrap_or(0.0);
        if !samples_origin_sec.is_finite() {
            return error_json_ptr("Invalid argument: samplesOriginSec must be finite");
        }
        let max_snap = req.max_snap_sec.unwrap_or(0.08);
        if !max_snap.is_finite() || max_snap <= 0.0 {
            return error_json_ptr("Invalid argument: maxSnapSec must be > 0");
        }
        let win = max_snap.clamp(0.005, 0.50);

        let model = active_seg2_net();
        let res = snap_boundary_to_acoustic_edge_seg_v2(
            slice,
            sample_rate,
            samples_origin_sec,
            req.target_time,
            win,
            model.as_ref(),
        );

        let (snapped_time, confidence, snapped) = if res.found
            && res.snapped_time_sec >= req.min_time
            && res.snapped_time_sec <= req.max_time
        {
            (res.snapped_time_sec, res.confidence as f64, true)
        } else if res.found {
            // A peak was detected inside +-win, but outside [minTime, maxTime]; rescore strictly in range.
            let lo = (req.target_time - win).max(req.min_time);
            let hi = (req.target_time + win).min(req.max_time);
            if hi > lo {
                let peaks = extract_acoustic_snap_peaks_seg_v2(
                    slice,
                    sample_rate,
                    samples_origin_sec,
                    lo,
                    hi,
                    model.as_ref(),
                );
                let sigma = (win * 0.65).max(0.012);
                let mut best_peak: Option<AcousticSnapPeak> = None;
                let mut best_score = f64::NEG_INFINITY;
                for peak in peaks {
                    if peak.time_sec < req.min_time || peak.time_sec > req.max_time {
                        continue;
                    }
                    let dt = peak.time_sec - req.target_time;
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
                    (peak.time_sec, peak.strength as f64, true)
                } else {
                    (req.target_time.clamp(req.min_time, req.max_time), 0.0, false)
                }
            } else {
                (req.target_time.clamp(req.min_time, req.max_time), 0.0, false)
            }
        } else {
            (req.target_time.clamp(req.min_time, req.max_time), 0.0, false)
        };

        let delta_ms = (snapped_time - req.target_time) * 1000.0;
        let payload = SnapBoundarySegV2Payload {
            ok: true,
            snapped_time,
            original_time: req.target_time,
            delta_ms,
            confidence,
            snapped,
        };
        serialize_json_response(&payload)
    })
}

/// Safely free a UTF-8 C string previously allocated and returned by `tg_bridge_*`.
///
/// # Safety
/// `ptr` must either be null or a pointer returned by a `tg_bridge_*` function that has not
/// yet been freed.
#[no_mangle]
pub unsafe extern "C" fn tg_bridge_free_string(ptr: *mut c_char) {
    if ptr.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        drop(CString::from_raw(ptr));
    }));
}
