pub mod features;
pub mod features_v2;
pub mod finetune;
pub mod hybrid;
pub mod tgnn;
pub mod tgnn_v2;

use serde::{Deserialize, Serialize};
use std::sync::{Arc, OnceLock, RwLock};

pub use features::{extract_features, resample_to_16k, AcousticFeatures, FEATURE_DIM};
pub use features_v2::{
    extract_features_v2, extract_features_v2_from_clean_16k, prescan_global_energy_profile,
    AcousticFeaturesV2, GlobalEnergyProfile, FEATURE_DIM_V2, NUM_MEL_BANDS_V2,
};
pub use finetune::{
    EpochStepMetrics, FinetuneIntensity, FinetuneOutput, PrepareSummary, SampleStats,
    SegFinetuneConfig, SegFinetuneSession, VadFinetuneConfig, VadFinetuneSession,
};
pub use hybrid::{
    align_split_boundaries_active, align_split_boundaries_hybrid, align_split_boundaries_seg_v2,
    detect_speech_segments_active, detect_speech_segments_dsp, detect_speech_segments_nn,
    detect_speech_segments_vad_v2, extract_acoustic_snap_peaks, extract_acoustic_snap_peaks_seg_v2,
    extract_acoustic_snap_peaks_with_model, extract_vad_posteriors_nn,
    extract_vad_posteriors_nn_window, extract_vad_posteriors_nn_window_with_profile,
    extract_vad_posteriors_v2_window_with_model, extract_vad_posteriors_v2_with_model,
    snap_boundary_to_acoustic_edge, snap_boundary_to_acoustic_edge_seg_v2,
    snap_boundary_to_acoustic_edge_with_model, AcousticSnapKind, AcousticSnapPeak,
    AcousticSnapResult, VadParams, VadPosteriorTrack, VadSegment,
};
pub use tgnn::{
    crc32_ieee, decode_logits, MicroSegNet, MicroSegPosteriors, TgnnError, TgnnHeader,
    TGNN_HEADER_BYTES, TGNN_MAGIC, TGNN_TOTAL_BYTES,
};
pub use tgnn_v2::{
    decode_seg_v2_logits, decode_vad_v2_logits, LayerDescV2, LayerWeightsF32, SegHeadWeightsF32,
    SegNetV2, SegV2Posteriors, VadHeadWeightsF32, VadNetV2, VadV2Posteriors, SEG_V2_ATTR_DIM,
    SEG_V2_OUT_DIM, TGNN_ARCH_SEG_V2, TGNN_ARCH_VAD_V2, TGNN_VERSION_V2,
};

/// Embedded `TGrid-VAD 1.0` int8 quantized dual-anchor BiGRU voice activity detection weights.
pub const BUILTIN_VAD2_BYTES: &[u8] = include_bytes!("weights/tgrid-vad-1.0.tgnn");

/// Embedded `TGrid-AcouSeg 2.0` int8 quantized multi-head acoustic segmentation weights.
pub const BUILTIN_SEG2_BYTES: &[u8] = include_bytes!("weights/tgrid-seg-2.0.tgnn");

static BUILTIN_VAD2_NET: OnceLock<Arc<VadNetV2>> = OnceLock::new();
static BUILTIN_SEG2_NET: OnceLock<Arc<SegNetV2>> = OnceLock::new();

#[derive(Default)]
struct ModelRegistry {
    active_seg: Option<(String, Arc<SegNetV2>)>,
    active_vad: Option<(String, Arc<VadNetV2>)>,
}

static MODEL_REGISTRY: OnceLock<RwLock<ModelRegistry>> = OnceLock::new();

fn model_registry() -> &'static RwLock<ModelRegistry> {
    MODEL_REGISTRY.get_or_init(|| RwLock::new(ModelRegistry::default()))
}

pub(crate) fn builtin_vad2_arc() -> &'static Arc<VadNetV2> {
    BUILTIN_VAD2_NET.get_or_init(|| {
        Arc::new(
            VadNetV2::from_bytes(BUILTIN_VAD2_BYTES)
                .expect("built-in TGrid-VAD 1.0 weights must be valid .tgnn v2"),
        )
    })
}

pub(crate) fn builtin_seg2_arc() -> &'static Arc<SegNetV2> {
    BUILTIN_SEG2_NET.get_or_init(|| {
        Arc::new(
            SegNetV2::from_bytes(BUILTIN_SEG2_BYTES)
                .expect("built-in TGrid-AcouSeg 2.0 weights must be valid .tgnn v2"),
        )
    })
}

/// Global zero-overhead read-only singleton for the built-in `TGrid-VAD 1.0` model.
pub fn builtin_vad2_net() -> &'static VadNetV2 {
    builtin_vad2_arc().as_ref()
}

/// Global zero-overhead read-only singleton for the built-in `TGrid-AcouSeg 2.0` boundary model.
pub fn builtin_seg2_net() -> &'static SegNetV2 {
    builtin_seg2_arc().as_ref()
}

/// Metadata returned when validating or activating a `.tgnn v2` model profile.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelProfileMeta {
    pub profile_id: String,
    pub kind: String,
    pub model_tag: String,
    pub byte_len: usize,
}

/// Snapshot of currently active segmentation and VAD model profiles.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ActiveModelsInfo {
    pub seg_id: String,
    pub seg_tag: String,
    pub vad_id: String,
    pub vad_tag: String,
}

/// Return an `Arc` handle to the currently active `SegNetV2` (or built-in singleton if unset).
/// Zero weight copying — only an atomic `Arc::clone`.
pub fn active_seg2_net() -> Arc<SegNetV2> {
    if let Ok(guard) = model_registry().read() {
        if let Some((_, ref net)) = guard.active_seg {
            return Arc::clone(net);
        }
    }
    Arc::clone(builtin_seg2_arc())
}

/// Return an `Arc` handle to the currently active `VadNetV2` (or built-in singleton if unset).
/// Zero weight copying — only an atomic `Arc::clone`.
pub fn active_vad2_net() -> Arc<VadNetV2> {
    if let Ok(guard) = model_registry().read() {
        if let Some((_, ref net)) = guard.active_vad {
            return Arc::clone(net);
        }
    }
    Arc::clone(builtin_vad2_arc())
}

/// Validate `.tgnn v2` (`arch_id == 3` & IEEE CRC32) bytes and hot-swap the active `SegNetV2`.
pub fn set_active_seg2_model_bytes(
    profile_id: String,
    bytes: &[u8],
) -> Result<ModelProfileMeta, String> {
    let net = SegNetV2::from_bytes(bytes).map_err(|e| e.to_string())?;
    let meta = ModelProfileMeta {
        profile_id: profile_id.clone(),
        kind: "seg".to_string(),
        model_tag: net.header.model_tag.clone(),
        byte_len: bytes.len(),
    };
    let mut guard = model_registry()
        .write()
        .map_err(|_| "model registry lock poisoned".to_string())?;
    guard.active_seg = Some((profile_id, Arc::new(net)));
    Ok(meta)
}

/// Validate `.tgnn v2` (`arch_id == 2` & IEEE CRC32) bytes and hot-swap the active `VadNetV2`.
pub fn set_active_vad2_model_bytes(
    profile_id: String,
    bytes: &[u8],
) -> Result<ModelProfileMeta, String> {
    let net = VadNetV2::from_bytes(bytes).map_err(|e| e.to_string())?;
    let meta = ModelProfileMeta {
        profile_id: profile_id.clone(),
        kind: "vad".to_string(),
        model_tag: net.header.model_tag.clone(),
        byte_len: bytes.len(),
    };
    let mut guard = model_registry()
        .write()
        .map_err(|_| "model registry lock poisoned".to_string())?;
    guard.active_vad = Some((profile_id, Arc::new(net)));
    Ok(meta)
}

/// Reset the active `SegNetV2` back to the immutable built-in `TGrid-Seg 2.0` model.
pub fn reset_active_seg2_model() {
    if let Ok(mut guard) = model_registry().write() {
        guard.active_seg = None;
    }
}

/// Reset the active `VadNetV2` back to the immutable built-in `TGrid-VAD 1.0` model.
pub fn reset_active_vad2_model() {
    if let Ok(mut guard) = model_registry().write() {
        guard.active_vad = None;
    }
}

/// Validate `.tgnn v2` bytes (CRC32 + architecture + dimensions) and identify whether they are
/// `"seg"` or `"vad"` without mutating the active `ModelRegistry`.
pub fn inspect_tgnn_bytes(bytes: &[u8]) -> Result<ModelProfileMeta, String> {
    if bytes.len() < TGNN_HEADER_BYTES {
        return Err(TgnnError::InvalidLength {
            expected: TGNN_HEADER_BYTES,
            actual: bytes.len(),
        }
        .to_string());
    }
    if &bytes[0..4] != TGNN_MAGIC {
        return Err(TgnnError::InvalidMagic.to_string());
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != TGNN_VERSION_V2 {
        return Err(TgnnError::UnsupportedVersion(version).to_string());
    }
    let arch_id = u16::from_le_bytes([bytes[6], bytes[7]]);
    match arch_id {
        TGNN_ARCH_SEG_V2 => {
            let net = SegNetV2::from_bytes(bytes).map_err(|e| e.to_string())?;
            Ok(ModelProfileMeta {
                profile_id: String::new(),
                kind: "seg".to_string(),
                model_tag: net.header.model_tag,
                byte_len: bytes.len(),
            })
        }
        TGNN_ARCH_VAD_V2 => {
            let net = VadNetV2::from_bytes(bytes).map_err(|e| e.to_string())?;
            Ok(ModelProfileMeta {
                profile_id: String::new(),
                kind: "vad".to_string(),
                model_tag: net.header.model_tag,
                byte_len: bytes.len(),
            })
        }
        other => Err(TgnnError::UnsupportedArch(other).to_string()),
    }
}

/// Return active profile IDs and model tags for both `seg` and `vad` (`"builtin"` when default).
pub fn active_models_info() -> ActiveModelsInfo {
    let default_seg_tag = builtin_seg2_net().header.model_tag.clone();
    let default_vad_tag = builtin_vad2_net().header.model_tag.clone();
    if let Ok(guard) = model_registry().read() {
        let (seg_id, seg_tag) = match guard.active_seg {
            Some((ref id, ref net)) => (id.clone(), net.header.model_tag.clone()),
            None => ("builtin".to_string(), default_seg_tag),
        };
        let (vad_id, vad_tag) = match guard.active_vad {
            Some((ref id, ref net)) => (id.clone(), net.header.model_tag.clone()),
            None => ("builtin".to_string(), default_vad_tag),
        };
        return ActiveModelsInfo {
            seg_id,
            seg_tag,
            vad_id,
            vad_tag,
        };
    }
    ActiveModelsInfo {
        seg_id: "builtin".to_string(),
        seg_tag: default_seg_tag,
        vad_id: "builtin".to_string(),
        vad_tag: default_vad_tag,
    }
}
