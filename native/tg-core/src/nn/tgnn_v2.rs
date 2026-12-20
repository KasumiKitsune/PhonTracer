use crate::nn::features_v2::{
    extract_features_v2, AcousticFeaturesV2, GlobalEnergyProfile, FEATURE_DIM_V2,
};
use crate::nn::tgnn::{crc32_ieee, TgnnError, TgnnHeader, TGNN_HEADER_BYTES, TGNN_MAGIC};

pub const TGNN_VERSION_V2: u16 = 2;
pub const TGNN_ARCH_VAD_V2: u16 = 2;
pub const TGNN_ARCH_SEG_V2: u16 = 3;
pub const TGNN_LAYER_DESC_V2_BYTES: usize = 20;
pub const VAD_V2_OUT_SUBFRAME_DIM: usize = 6; // 2 subframes x [p_vad, p_obstruent, p_stop_cl]
pub const VAD_V2_OUT_FRAME_DIM: usize = 3;
/// `TGrid-Seg 2.0` 100 Hz output logits per frame:
///   [0..2]:   5 ms sub-frame phone boundary logits (+2.5 ms, +7.5 ms)
///   [2]:      10 ms syllable boundary logit
///   [3..11]:  8-class acoustic manner logits
///   [11..16]: 5 continuous cross-lingual articulatory attribute logits
///             [voicing, frication, occlusion, nasality, sonority]
pub const SEG_V2_OUT_DIM: usize = 16;
pub const SEG_V2_ATTR_DIM: usize = 5;

pub const OP_POINTWISE_1D: u8 = 0;
pub const OP_DEPTHWISE_1D: u8 = 1;
pub const OP_CONV_1D: u8 = 2;
pub const OP_LOCAL_SE: u8 = 3;
pub const OP_BIGRU: u8 = 4;
/// Pointwise Conv1d reading `[cur_buf (c_cur), skip_buf (c_skip)]` where `desc.c_in = c_cur + c_skip`.
pub const OP_CONCAT_SKIP_PW: u8 = 5;

pub const ACT_IDENTITY: u8 = 0;
pub const ACT_RELU6: u8 = 1;
pub const ACT_SILU: u8 = 2;
pub const ACT_HARDSWISH: u8 = 3;

pub const RES_NONE: u8 = 0;
pub const RES_PUSH_AND_KEEP: u8 = 1;
pub const RES_POP_AND_ADD: u8 = 2;
pub const RES_WRAP_RESIDUAL: u8 = 3;
/// Like `RES_POP_AND_ADD`, plus saves the post-residual output into `skip_buf`.
pub const RES_POP_ADD_AND_SAVE_SKIP: u8 = 4;
/// Saves this layer's output into `trunk_buf` for multi-head fan-out.
pub const RES_SAVE_TRUNK: u8 = 5;
/// Reads this layer's input from `trunk_buf` (start of a decoupled head).
pub const RES_HEAD_START: u8 = 6;
/// Appends this layer's `[T, c_out]` output into the concatenated multi-head logits buffer.
pub const RES_HEAD_EMIT: u8 = 7;

#[derive(Debug, Clone, Copy)]
pub struct LayerDescV2 {
    pub op_kind: u8,
    pub act_kind: u8,
    pub res_mode: u8,
    pub kernel: u8,
    pub stride: u16,
    pub dilation: u16,
    pub c_in: u16,
    pub c_out: u16,
    pub param_idx: u32,
    pub weight_off: u32,
}

impl LayerDescV2 {
    /// Actual output channel count produced by this layer.
    #[inline]
    pub fn out_channels(&self) -> usize {
        match self.op_kind {
            OP_LOCAL_SE => self.c_in as usize,
            OP_BIGRU => (self.c_out as usize) * 2,
            _ => self.c_out as usize,
        }
    }
}

#[inline]
fn read_u16_le(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

#[inline]
fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
fn read_f32_le(bytes: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline(always)]
fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[inline(always)]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline(always)]
fn apply_act(v: f32, act_kind: u8) -> f32 {
    match act_kind {
        ACT_RELU6 => v.clamp(0.0, 6.0),
        ACT_SILU => v * sigmoid_f32(v),
        ACT_HARDSWISH => v * (v + 3.0).clamp(0.0, 6.0) * (1.0 / 6.0),
        _ => v,
    }
}

/// Dequantized FP32 weights and biases for a single Conv1d or Pointwise1d layer.
/// Weight layout matches `.tgnn v2`:
/// - `OP_POINTWISE_1D` (`kernel = 1`): `[c_out, c_in]` row-major
/// - `OP_CONV_1D`: `[c_out, kernel, c_in]` row-major (row stride = `kernel * c_in`)
#[derive(Debug, Clone)]
pub struct LayerWeightsF32 {
    pub c_in: usize,
    pub c_out: usize,
    pub kernel: usize,
    pub weights: Vec<f32>,
    pub biases: Vec<f32>,
}

/// Dequantized FP32 head weights for `VadNetV2` (`head_hid` 128->64 + `head_out` 64->6).
#[derive(Debug, Clone)]
pub struct VadHeadWeightsF32 {
    pub head_hid: LayerWeightsF32,
    pub head_out: LayerWeightsF32,
}

/// Dequantized FP32 head weights for all 3 decoupled heads of `SegNetV2`.
#[derive(Debug, Clone)]
pub struct SegHeadWeightsF32 {
    pub head_phone_0: LayerWeightsF32,  // Conv1d k=3: [96, 3, 144]
    pub head_phone_1: LayerWeightsF32,  // PW k=1:     [2, 96]
    pub head_syl_0: LayerWeightsF32,    // Conv1d k=3: [64, 3, 144]
    pub head_syl_1: LayerWeightsF32,    // PW k=1:     [1, 64]
    pub head_manner_0: LayerWeightsF32, // PW k=1:     [96, 144]
    pub head_manner_1: LayerWeightsF32, // PW k=1:     [13, 96]
}

fn dequantize_layer_f32(
    weights: &[i8],
    scales: &[f32],
    biases: &[f32],
    desc: &LayerDescV2,
) -> LayerWeightsF32 {
    let c_in = desc.c_in as usize;
    let c_out = desc.c_out as usize;
    let kernel = if desc.op_kind == OP_CONV_1D {
        (desc.kernel as usize).max(1)
    } else {
        1
    };
    let row_len = kernel * c_in;
    let p_idx = desc.param_idx as usize;
    let w_off = desc.weight_off as usize;

    let mut w_f32 = vec![0.0f32; c_out * row_len];
    let mut b_f32 = vec![0.0f32; c_out];
    for o in 0..c_out {
        let sc = scales[p_idx + o];
        b_f32[o] = biases[p_idx + o];
        let src_row = &weights[w_off + o * row_len..w_off + (o + 1) * row_len];
        let dst_row = &mut w_f32[o * row_len..(o + 1) * row_len];
        for j in 0..row_len {
            dst_row[j] = (src_row[j] as f32) * sc;
        }
    }

    LayerWeightsF32 {
        c_in,
        c_out,
        kernel,
        weights: w_f32,
        biases: b_f32,
    }
}

/// Symmetrically per-channel INT8 quantize a layer's FP32 weights and overwrite its slices in place.
fn overwrite_quantized_layer(
    scales: &mut [f32],
    biases: &mut [f32],
    weights: &mut [i8],
    desc: &LayerDescV2,
    layer_w: &LayerWeightsF32,
) {
    let c_in = desc.c_in as usize;
    let c_out = desc.c_out as usize;
    let kernel = if desc.op_kind == OP_CONV_1D {
        (desc.kernel as usize).max(1)
    } else {
        1
    };
    let row_len = kernel * c_in;
    assert_eq!(layer_w.c_in, c_in, "layer c_in mismatch");
    assert_eq!(layer_w.c_out, c_out, "layer c_out mismatch");
    assert_eq!(layer_w.kernel, kernel, "layer kernel mismatch");
    assert_eq!(layer_w.weights.len(), c_out * row_len, "layer weights length mismatch");
    assert_eq!(layer_w.biases.len(), c_out, "layer biases length mismatch");

    let p_idx = desc.param_idx as usize;
    let w_off = desc.weight_off as usize;

    for o in 0..c_out {
        let src_row = &layer_w.weights[o * row_len..(o + 1) * row_len];
        let mut max_abs = 0.0f32;
        for &v in src_row {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let scale = max_abs.max(1e-8) / 127.0;
        let inv_scale = 1.0 / scale;
        scales[p_idx + o] = scale;
        biases[p_idx + o] = layer_w.biases[o];

        let dst_row = &mut weights[w_off + o * row_len..w_off + (o + 1) * row_len];
        for j in 0..row_len {
            let q = (src_row[j] * inv_scale).round().clamp(-127.0, 127.0) as i8;
            dst_row[j] = q;
        }
    }
}

/// Serialize a `.tgnn v2` binary (exact 64-byte header + layer descs + scales + biases + i8 weights + IEEE CRC32).
fn pack_tgnn_v2_bytes(
    header: &TgnnHeader,
    layers: &[LayerDescV2],
    scales: &[f32],
    biases: &[f32],
    weights: &[i8],
    model_tag: &str,
) -> Vec<u8> {
    let n_layers = layers.len();
    let n_channels = scales.len();
    let n_weights = weights.len();
    debug_assert_eq!(n_channels, biases.len());

    let payload_len = n_layers * TGNN_LAYER_DESC_V2_BYTES + n_channels * 8 + n_weights;
    let mut out = Vec::with_capacity(TGNN_HEADER_BYTES + payload_len);
    out.resize(TGNN_HEADER_BYTES, 0u8);

    // Layer descriptors (<BBBBHHHHII)
    for desc in layers {
        out.push(desc.op_kind);
        out.push(desc.act_kind);
        out.push(desc.res_mode);
        out.push(desc.kernel);
        out.extend_from_slice(&desc.stride.to_le_bytes());
        out.extend_from_slice(&desc.dilation.to_le_bytes());
        out.extend_from_slice(&desc.c_in.to_le_bytes());
        out.extend_from_slice(&desc.c_out.to_le_bytes());
        out.extend_from_slice(&desc.param_idx.to_le_bytes());
        out.extend_from_slice(&desc.weight_off.to_le_bytes());
    }

    // Scales (f32 LE)
    for &s in scales {
        out.extend_from_slice(&s.to_le_bytes());
    }
    // Biases (f32 LE)
    for &b in biases {
        out.extend_from_slice(&b.to_le_bytes());
    }
    // Weights (i8 raw bytes)
    out.extend(weights.iter().map(|&w| w as u8));

    let crc = crc32_ieee(&out[TGNN_HEADER_BYTES..]);

    // 64-byte header (<4sHHIHHHHHHIII28s)
    out[0..4].copy_from_slice(TGNN_MAGIC);
    out[4..6].copy_from_slice(&header.version.to_le_bytes());
    out[6..8].copy_from_slice(&header.arch_id.to_le_bytes());
    out[8..12].copy_from_slice(&header.sample_rate.to_le_bytes());
    out[12..14].copy_from_slice(&header.hop_samples.to_le_bytes());
    out[14..16].copy_from_slice(&header.in_dim.to_le_bytes());
    out[16..18].copy_from_slice(&header.out_dim.to_le_bytes());
    out[18..20].copy_from_slice(&header.hidden_dim.to_le_bytes());
    out[20..22].copy_from_slice(&(n_layers as u16).to_le_bytes());
    out[22..24].copy_from_slice(&0u16.to_le_bytes()); // reserved
    out[24..28].copy_from_slice(&(n_weights as u32).to_le_bytes());
    out[28..32].copy_from_slice(&(n_channels as u32).to_le_bytes());
    out[32..36].copy_from_slice(&crc.to_le_bytes());

    let mut tag_end = model_tag.len().min(27);
    while tag_end > 0 && !model_tag.is_char_boundary(tag_end) {
        tag_end -= 1;
    }
    out[36..36 + tag_end].copy_from_slice(&model_tag.as_bytes()[..tag_end]);

    out
}

/// Decoded 10 ms (100 Hz) posteriors produced by `TGrid-VAD 2.0`.
#[derive(Debug, Clone)]
pub struct VadV2Posteriors {
    pub num_frames: usize,
    /// Raw 100 Hz logits `[T * 3]` -> `[logit_vad, logit_obstruent, logit_stop_cl]`
    pub logits: Vec<f32>,
    /// 10 ms calibrated speech probability `[T]`
    pub p_vad: Vec<f32>,
    /// 10 ms voiceless obstruent (fricative / burst / aspiration) protection probability `[T]`
    pub p_obstruent: Vec<f32>,
    /// 10 ms word-internal stop closure probability `[T]`
    pub p_stop_cl: Vec<f32>,
}

/// Parsed zero-dependency `.tgnn v2` sequential neural network (used by `TGrid-VAD 2.0`).
#[derive(Debug, Clone)]
pub struct VadNetV2 {
    pub header: TgnnHeader,
    pub layers: Vec<LayerDescV2>,
    pub scales: Vec<f32>,
    pub biases: Vec<f32>,
    pub weights: Vec<i8>,
    max_channels: usize,
}

impl VadNetV2 {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, TgnnError> {
        if bytes.len() < TGNN_HEADER_BYTES {
            return Err(TgnnError::InvalidLength {
                expected: TGNN_HEADER_BYTES,
                actual: bytes.len(),
            });
        }
        if &bytes[0..4] != TGNN_MAGIC {
            return Err(TgnnError::InvalidMagic);
        }

        let version = read_u16_le(bytes, 4);
        if version != TGNN_VERSION_V2 {
            return Err(TgnnError::UnsupportedVersion(version));
        }
        let arch_id = read_u16_le(bytes, 6);
        if arch_id != TGNN_ARCH_VAD_V2 {
            return Err(TgnnError::UnsupportedArch(arch_id));
        }

        let sample_rate = read_u32_le(bytes, 8);
        let hop_samples = read_u16_le(bytes, 12);
        let in_dim = read_u16_le(bytes, 14);
        let out_dim = read_u16_le(bytes, 16);
        let hidden_dim = read_u16_le(bytes, 18);
        let num_layers = read_u16_le(bytes, 20);
        let weight_bytes = read_u32_le(bytes, 24);
        let channel_count = read_u32_le(bytes, 28);
        let crc32_expected = read_u32_le(bytes, 32);

        if sample_rate != 16_000
            || hop_samples != 160
            || in_dim as usize != FEATURE_DIM_V2
            || out_dim as usize != VAD_V2_OUT_SUBFRAME_DIM
            || hidden_dim == 0
            || num_layers == 0
            || weight_bytes == 0
            || channel_count == 0
        {
            return Err(TgnnError::InvalidDimensions);
        }

        let n_layers = num_layers as usize;
        let n_channels = channel_count as usize;
        let n_weights = weight_bytes as usize;
        let scales_off = TGNN_HEADER_BYTES + n_layers * TGNN_LAYER_DESC_V2_BYTES;
        let biases_off = scales_off + n_channels * 4;
        let weights_off = biases_off + n_channels * 4;
        let expected_total = weights_off + n_weights;

        if bytes.len() != expected_total {
            return Err(TgnnError::InvalidLength {
                expected: expected_total,
                actual: bytes.len(),
            });
        }

        let crc32_actual = crc32_ieee(&bytes[TGNN_HEADER_BYTES..]);
        if crc32_actual != crc32_expected {
            return Err(TgnnError::ChecksumMismatch {
                expected: crc32_expected,
                actual: crc32_actual,
            });
        }

        let tag_raw = &bytes[36..64];
        let tag_end = tag_raw.iter().position(|&b| b == 0).unwrap_or(tag_raw.len());
        let model_tag = String::from_utf8_lossy(&tag_raw[..tag_end]).into_owned();

        let header = TgnnHeader {
            version,
            arch_id,
            sample_rate,
            hop_samples,
            in_dim,
            out_dim,
            hidden_dim,
            num_layers,
            weight_bytes,
            channel_count,
            crc32_ieee: crc32_expected,
            model_tag,
        };

        let mut layers = Vec::with_capacity(n_layers);
        let mut max_channels = FEATURE_DIM_V2.max(hidden_dim as usize);
        for i in 0..n_layers {
            let off = TGNN_HEADER_BYTES + i * TGNN_LAYER_DESC_V2_BYTES;
            let desc = LayerDescV2 {
                op_kind: bytes[off],
                act_kind: bytes[off + 1],
                res_mode: bytes[off + 2],
                kernel: bytes[off + 3],
                stride: read_u16_le(bytes, off + 4),
                dilation: read_u16_le(bytes, off + 6),
                c_in: read_u16_le(bytes, off + 8),
                c_out: read_u16_le(bytes, off + 10),
                param_idx: read_u32_le(bytes, off + 12),
                weight_off: read_u32_le(bytes, off + 16),
            };
            let ci = desc.c_in as usize;
            let co = desc.c_out as usize;
            let (p_needed, w_needed) = match desc.op_kind {
                OP_POINTWISE_1D => {
                    if ci == 0 || co == 0 {
                        return Err(TgnnError::InvalidLayerDesc(i));
                    }
                    (co, ci * co)
                }
                OP_DEPTHWISE_1D => {
                    if ci == 0 || ci != co || desc.kernel == 0 || desc.kernel % 2 == 0 || desc.stride == 0 {
                        return Err(TgnnError::InvalidLayerDesc(i));
                    }
                    (co, (desc.kernel as usize) * co)
                }
                OP_CONV_1D => {
                    if ci == 0 || co == 0 || desc.kernel == 0 || desc.kernel % 2 == 0 || desc.stride == 0 {
                        return Err(TgnnError::InvalidLayerDesc(i));
                    }
                    (co, co * (desc.kernel as usize) * ci)
                }
                OP_LOCAL_SE => {
                    if ci == 0 || co == 0 || desc.kernel == 0 || desc.kernel % 2 == 0 {
                        return Err(TgnnError::InvalidLayerDesc(i));
                    }
                    (co + ci, 2 * ci * co)
                }
                OP_BIGRU => {
                    if ci == 0 || co == 0 {
                        return Err(TgnnError::InvalidLayerDesc(i));
                    }
                    (12 * co, 6 * co * (ci + co))
                }
                _ => return Err(TgnnError::InvalidLayerDesc(i)),
            };
            if (desc.param_idx as usize) + p_needed > n_channels
                || (desc.weight_off as usize) + w_needed > n_weights
            {
                return Err(TgnnError::InvalidLayerDesc(i));
            }
            if desc.res_mode == RES_WRAP_RESIDUAL && desc.out_channels() != ci {
                return Err(TgnnError::InvalidLayerDesc(i));
            }
            max_channels = max_channels.max(ci).max(desc.out_channels());
            layers.push(desc);
        }

        if layers.first().map(|l| l.c_in as usize) != Some(FEATURE_DIM_V2)
            || layers.last().map(|l| l.out_channels()) != Some(VAD_V2_OUT_SUBFRAME_DIM)
        {
            return Err(TgnnError::InvalidDimensions);
        }

        let mut scales = Vec::with_capacity(n_channels);
        let mut biases = Vec::with_capacity(n_channels);
        for i in 0..n_channels {
            scales.push(read_f32_le(bytes, scales_off + i * 4));
            biases.push(read_f32_le(bytes, biases_off + i * 4));
        }

        let weights: Vec<i8> = bytes[weights_off..weights_off + n_weights]
            .iter()
            .map(|&b| b as i8)
            .collect();

        Ok(Self {
            header,
            layers,
            scales,
            biases,
            weights,
            max_channels,
        })
    }

    /// Locate the indices of `[head_hid, head_out]` (the final 2 Pointwise1d layers after BiGRU).
    pub fn head_layer_indices(&self) -> Result<[usize; 2], TgnnError> {
        let n = self.layers.len();
        if n < 3 {
            return Err(TgnnError::InvalidDimensions);
        }
        let i_hid = n - 2;
        let i_out = n - 1;
        let d_hid = &self.layers[i_hid];
        let d_out = &self.layers[i_out];
        if d_hid.op_kind != OP_POINTWISE_1D
            || d_out.op_kind != OP_POINTWISE_1D
            || d_out.c_out as usize != VAD_V2_OUT_SUBFRAME_DIM
            || d_hid.c_out != d_out.c_in
        {
            return Err(TgnnError::InvalidLayerDesc(i_hid));
        }
        Ok([i_hid, i_out])
    }

    /// Dequantize `head_hid` (`[64, 128]`) and `head_out` (`[6, 64]`) into FP32 weights/biases.
    pub fn extract_head_weights_f32(&self) -> Result<VadHeadWeightsF32, TgnnError> {
        let [i_hid, i_out] = self.head_layer_indices()?;
        let head_hid = dequantize_layer_f32(
            &self.weights,
            &self.scales,
            &self.biases,
            &self.layers[i_hid],
        );
        let head_out = dequantize_layer_f32(
            &self.weights,
            &self.scales,
            &self.biases,
            &self.layers[i_out],
        );
        Ok(VadHeadWeightsF32 { head_hid, head_out })
    }

    /// Keep all frozen trunk + BiGRU INT8 bytes/scales/biases untouched, symmetrically per-channel
    /// INT8 re-quantize ONLY `head_hid` and `head_out`, and emit a valid `.tgnn v2` binary with CRC32.
    pub fn clone_with_updated_heads_to_bytes(
        &self,
        updated_heads: &VadHeadWeightsF32,
        model_tag: &str,
    ) -> Vec<u8> {
        let [i_hid, i_out] = self
            .head_layer_indices()
            .expect("VadNetV2 must have valid head_hid/head_out layers");
        let mut scales = self.scales.clone();
        let mut biases = self.biases.clone();
        let mut weights = self.weights.clone();

        overwrite_quantized_layer(
            &mut scales,
            &mut biases,
            &mut weights,
            &self.layers[i_hid],
            &updated_heads.head_hid,
        );
        overwrite_quantized_layer(
            &mut scales,
            &mut biases,
            &mut weights,
            &self.layers[i_out],
            &updated_heads.head_out,
        );

        pack_tgnn_v2_bytes(
            &self.header,
            &self.layers,
            &scales,
            &biases,
            &weights,
            model_tag,
        )
    }

    fn forward_features_internal(
        &self,
        feat: &[f32],
        t_len: usize,
        capture_gru: bool,
    ) -> (Vec<f32>, Vec<f32>) {
        if t_len == 0 {
            return (Vec::new(), Vec::new());
        }
        debug_assert_eq!(feat.len(), t_len * FEATURE_DIM_V2);

        let arena_len = t_len * self.max_channels;
        let mut buf_a = vec![0.0f32; arena_len];
        let mut buf_b = vec![0.0f32; arena_len];
        let mut res_buf = vec![0.0f32; arena_len];
        let mut gru_out = Vec::new();
        let head_start_idx = self.layers.len().saturating_sub(2);

        buf_a[..feat.len()].copy_from_slice(feat);
        let mut a_is_input = true;
        let mut cur_t = t_len;
        let mut res_len = 0usize;

        for (layer_idx, desc) in self.layers.iter().enumerate() {
            let c_in = desc.c_in as usize;
            let c_out_eff = desc.out_channels();
            let p_idx = desc.param_idx as usize;
            let w_off = desc.weight_off as usize;
            let stride = (desc.stride as usize).max(1);
            let next_t = match desc.op_kind {
                OP_CONV_1D | OP_DEPTHWISE_1D if stride > 1 => (cur_t + stride - 1) / stride,
                _ => cur_t,
            };

            let (inp, out) = if a_is_input {
                (&buf_a[..cur_t * c_in], &mut buf_b[..next_t * c_out_eff])
            } else {
                (&buf_b[..cur_t * c_in], &mut buf_a[..next_t * c_out_eff])
            };

            if capture_gru && layer_idx == head_start_idx {
                gru_out = inp.to_vec();
            }

            if desc.res_mode == RES_PUSH_AND_KEEP {
                res_len = cur_t * c_in;
                res_buf[..res_len].copy_from_slice(inp);
            }

            match desc.op_kind {
                OP_POINTWISE_1D => {
                    let co = desc.c_out as usize;
                    let w_slice = &self.weights[w_off..w_off + c_in * co];
                    let sc = &self.scales[p_idx..p_idx + co];
                    let bi = &self.biases[p_idx..p_idx + co];
                    run_pointwise_1d_v2(inp, out, cur_t, c_in, co, w_slice, sc, bi, desc.act_kind);
                }
                OP_DEPTHWISE_1D => {
                    let k = desc.kernel as usize;
                    let d = (desc.dilation as usize).max(1);
                    let w_slice = &self.weights[w_off..w_off + k * c_in];
                    let sc = &self.scales[p_idx..p_idx + c_in];
                    let bi = &self.biases[p_idx..p_idx + c_in];
                    run_depthwise_1d_v2(
                        inp,
                        out,
                        cur_t,
                        next_t,
                        c_in,
                        k,
                        stride,
                        d,
                        w_slice,
                        sc,
                        bi,
                        desc.act_kind,
                    );
                }
                OP_CONV_1D => {
                    let co = desc.c_out as usize;
                    let k = desc.kernel as usize;
                    let d = (desc.dilation as usize).max(1);
                    let w_slice = &self.weights[w_off..w_off + co * k * c_in];
                    let sc = &self.scales[p_idx..p_idx + co];
                    let bi = &self.biases[p_idx..p_idx + co];
                    run_conv_1d_v2(
                        inp,
                        out,
                        cur_t,
                        next_t,
                        c_in,
                        co,
                        k,
                        stride,
                        d,
                        w_slice,
                        sc,
                        bi,
                        desc.act_kind,
                    );
                }
                OP_LOCAL_SE => {
                    let c_mid = desc.c_out as usize;
                    let pool_k = desc.kernel as usize;
                    let w1_len = c_mid * c_in;
                    let w2_len = c_in * c_mid;
                    let w1 = &self.weights[w_off..w_off + w1_len];
                    let w2 = &self.weights[w_off + w1_len..w_off + w1_len + w2_len];
                    let sc1 = &self.scales[p_idx..p_idx + c_mid];
                    let bi1 = &self.biases[p_idx..p_idx + c_mid];
                    let sc2 = &self.scales[p_idx + c_mid..p_idx + c_mid + c_in];
                    let bi2 = &self.biases[p_idx + c_mid..p_idx + c_mid + c_in];
                    run_local_se_1d(
                        inp,
                        out,
                        cur_t,
                        c_in,
                        c_mid,
                        pool_k,
                        w1,
                        sc1,
                        bi1,
                        w2,
                        sc2,
                        bi2,
                        desc.act_kind,
                    );
                }
                OP_BIGRU => {
                    let h = desc.c_out as usize;
                    let g3 = 3 * h;
                    let w_ih_len = g3 * c_in;
                    let w_hh_len = g3 * h;

                    let w_ih_f = &self.weights[w_off..w_off + w_ih_len];
                    let w_hh_f = &self.weights[w_off + w_ih_len..w_off + w_ih_len + w_hh_len];
                    let bwd_off = w_off + w_ih_len + w_hh_len;
                    let w_ih_b = &self.weights[bwd_off..bwd_off + w_ih_len];
                    let w_hh_b = &self.weights[bwd_off + w_ih_len..bwd_off + w_ih_len + w_hh_len];

                    let sc_ih_f = &self.scales[p_idx..p_idx + g3];
                    let bi_ih_f = &self.biases[p_idx..p_idx + g3];
                    let sc_hh_f = &self.scales[p_idx + g3..p_idx + 2 * g3];
                    let bi_hh_f = &self.biases[p_idx + g3..p_idx + 2 * g3];
                    let sc_ih_b = &self.scales[p_idx + 2 * g3..p_idx + 3 * g3];
                    let bi_ih_b = &self.biases[p_idx + 2 * g3..p_idx + 3 * g3];
                    let sc_hh_b = &self.scales[p_idx + 3 * g3..p_idx + 4 * g3];
                    let bi_hh_b = &self.biases[p_idx + 3 * g3..p_idx + 4 * g3];

                    run_bigru_1d(
                        inp,
                        out,
                        cur_t,
                        c_in,
                        h,
                        w_ih_f,
                        sc_ih_f,
                        bi_ih_f,
                        w_hh_f,
                        sc_hh_f,
                        bi_hh_f,
                        w_ih_b,
                        sc_ih_b,
                        bi_ih_b,
                        w_hh_b,
                        sc_hh_b,
                        bi_hh_b,
                    );
                }
                _ => unreachable!(),
            }

            if desc.res_mode == RES_POP_AND_ADD {
                debug_assert_eq!(res_len, next_t * c_out_eff);
                for i in 0..res_len {
                    out[i] += res_buf[i];
                }
            } else if desc.res_mode == RES_WRAP_RESIDUAL {
                let n_el = next_t * c_out_eff;
                for i in 0..n_el {
                    out[i] += inp[i];
                }
            }

            cur_t = next_t;
            a_is_input = !a_is_input;
        }

        // Unpack [cur_t, 6] 50 Hz subframe logits into [t_len, 3] 100 Hz logits
        let final_buf = if a_is_input { &buf_a } else { &buf_b };
        let mut logits_100hz = vec![0.0f32; t_len * VAD_V2_OUT_FRAME_DIM];
        for m in 0..cur_t {
            let src = &final_buf[m * VAD_V2_OUT_SUBFRAME_DIM..(m + 1) * VAD_V2_OUT_SUBFRAME_DIM];
            let f0 = m * 2;
            if f0 < t_len {
                let d0 = &mut logits_100hz[f0 * 3..(f0 + 1) * 3];
                d0[0] = src[0];
                d0[1] = src[1];
                d0[2] = src[2];
            }
            let f1 = f0 + 1;
            if f1 < t_len {
                let d1 = &mut logits_100hz[f1 * 3..(f1 + 1) * 3];
                d1[0] = src[3];
                d1[1] = src[4];
                d1[2] = src[5];
            }
        }
        (gru_out, logits_100hz)
    }

    /// Run stem + 2 ConvNeXt-SE + 2 BiGRU (returning `gru_out [t_half * 128]`) AND
    /// `head_hid + head_out` (returning 100 Hz `logits [n_frames * 3]`).
    pub fn forward_gru_and_logits(&self, features: &[f32], n_frames: usize) -> (Vec<f32>, Vec<f32>) {
        self.forward_features_internal(features, n_frames, true)
    }

    /// Run forward pass on pre-extracted `[t_len, 48]` 100 Hz features and return `[t_len, 3]`
    /// 100 Hz logits `[logit_vad, logit_obstruent, logit_stop_cl]`.
    pub fn forward_features(&self, feat: &[f32], t_len: usize) -> Vec<f32> {
        self.forward_features_internal(feat, t_len, false).1
    }

    /// Extract 48-dim dual-anchor features and run `TGrid-VAD 2.0` inference.
    pub fn forward_pcm(
        &self,
        samples: &[f32],
        sample_rate: u32,
        global_profile: Option<GlobalEnergyProfile>,
    ) -> (AcousticFeaturesV2, VadV2Posteriors) {
        let feats = extract_features_v2(samples, sample_rate, global_profile);
        let logits = self.forward_features(&feats.data, feats.num_frames);
        let post = decode_vad_v2_logits(logits, feats.num_frames);
        (feats, post)
    }
}

pub fn decode_vad_v2_logits(logits: Vec<f32>, num_frames: usize) -> VadV2Posteriors {
    let mut p_vad = vec![0.0f32; num_frames];
    let mut p_obstruent = vec![0.0f32; num_frames];
    let mut p_stop_cl = vec![0.0f32; num_frames];

    for t in 0..num_frames {
        let row = &logits[t * 3..(t + 1) * 3];
        p_vad[t] = sigmoid_f32(row[0]);
        p_obstruent[t] = sigmoid_f32(row[1]);
        p_stop_cl[t] = sigmoid_f32(row[2]);
    }

    VadV2Posteriors {
        num_frames,
        logits,
        p_vad,
        p_obstruent,
        p_stop_cl,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_pointwise_1d_v2(
    inp: &[f32],
    out: &mut [f32],
    t_len: usize,
    c_in: usize,
    c_out: usize,
    w_i8: &[i8],
    scales: &[f32],
    biases: &[f32],
    act_kind: u8,
) {
    for t in 0..t_len {
        let x = &inp[t * c_in..(t + 1) * c_in];
        let y = &mut out[t * c_out..(t + 1) * c_out];
        for o in 0..c_out {
            let w_row = &w_i8[o * c_in..(o + 1) * c_in];
            let mut acc = 0.0f32;
            for i in 0..c_in {
                acc += x[i] * (w_row[i] as f32);
            }
            let val = acc * scales[o] + biases[o];
            y[o] = apply_act(val, act_kind);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_depthwise_1d_v2(
    inp: &[f32],
    out: &mut [f32],
    t_in: usize,
    t_out: usize,
    c: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    w_i8: &[i8],
    scales: &[f32],
    biases: &[f32],
    act_kind: u8,
) {
    let half = (kernel / 2) * dilation;
    let last_t = (t_in - 1) as isize;
    let mut acc_row = vec![0.0f64; c];
    for m in 0..t_out {
        acc_row.fill(0.0);
        let center = (m * stride) as isize;
        for k in 0..kernel {
            let src_t = (center + ((k * dilation) as isize) - (half as isize))
                .clamp(0, last_t) as usize;
            let x = &inp[src_t * c..(src_t + 1) * c];
            let w_tap = &w_i8[k * c..(k + 1) * c];
            for ch in 0..c {
                acc_row[ch] += (x[ch] as f64) * (w_tap[ch] as f64);
            }
        }
        let y = &mut out[m * c..(m + 1) * c];
        for ch in 0..c {
            let val = (acc_row[ch] * (scales[ch] as f64) + (biases[ch] as f64)) as f32;
            y[ch] = apply_act(val, act_kind);
        }
    }
}

/// Full Conv1d with replicate boundary padding and arbitrary stride/dilation.
/// Weights layout: `[c_out, kernel, c_in]` row-major.
#[allow(clippy::too_many_arguments)]
fn run_conv_1d_v2(
    inp: &[f32],
    out: &mut [f32],
    t_in: usize,
    t_out: usize,
    c_in: usize,
    c_out: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    w_i8: &[i8],
    scales: &[f32],
    biases: &[f32],
    act_kind: u8,
) {
    let half = (kernel / 2) * dilation;
    let last_t = (t_in - 1) as isize;
    let kc = kernel * c_in;
    let mut patch = vec![0.0f32; kc];

    for m in 0..t_out {
        let center = (m * stride) as isize;
        for k in 0..kernel {
            let src_t = (center + ((k * dilation) as isize) - (half as isize))
                .clamp(0, last_t) as usize;
            let x = &inp[src_t * c_in..(src_t + 1) * c_in];
            patch[k * c_in..(k + 1) * c_in].copy_from_slice(x);
        }
        let y = &mut out[m * c_out..(m + 1) * c_out];
        for o in 0..c_out {
            let w_row = &w_i8[o * kc..(o + 1) * kc];
            let mut acc = 0.0f32;
            for j in 0..kc {
                acc += patch[j] * (w_row[j] as f32);
            }
            let val = acc * scales[o] + biases[o];
            y[o] = apply_act(val, act_kind);
        }
    }
}

/// Shift-invariant Local Squeeze-Excitation block using replicate-padded sliding average pool
/// of width `pool_k` (O(T * C) via prefix sums) followed by FC1 (act) + FC2 (sigmoid) gating.
#[allow(clippy::too_many_arguments)]
fn run_local_se_1d(
    inp: &[f32],
    out: &mut [f32],
    t_len: usize,
    c: usize,
    c_mid: usize,
    pool_k: usize,
    w1_i8: &[i8],
    sc1: &[f32],
    bi1: &[f32],
    w2_i8: &[i8],
    sc2: &[f32],
    bi2: &[f32],
    act_kind: u8,
) {
    let half = (pool_k / 2) as isize;
    let inv_k = 1.0 / (pool_k as f64);
    let last_t = (t_len - 1) as isize;

    // Prefix sum per channel: prefix[(t+1)*c + ch] = sum_{u=0..=t} inp[u*c + ch]
    let mut prefix = vec![0.0f64; (t_len + 1) * c];
    for t in 0..t_len {
        let prev_off = t * c;
        let cur_off = (t + 1) * c;
        let x = &inp[t * c..(t + 1) * c];
        for ch in 0..c {
            prefix[cur_off + ch] = prefix[prev_off + ch] + (x[ch] as f64);
        }
    }

    let x_first = &inp[0..c];
    let x_last = &inp[(t_len - 1) * c..t_len * c];
    let mut pooled = vec![0.0f32; c];
    let mut mid = vec![0.0f32; c_mid];

    for t in 0..t_len {
        let ti = t as isize;
        let lo = ti - half;
        let hi = ti + half;
        let left_rep = (-lo).max(0) as f64;
        let right_rep = (hi - last_t).max(0) as f64;
        let c_lo = lo.max(0) as usize;
        let c_hi = hi.min(last_t) as usize;
        let p_lo = &prefix[c_lo * c..(c_lo + 1) * c];
        let p_hi = &prefix[(c_hi + 1) * c..(c_hi + 2) * c];

        for ch in 0..c {
            let s = left_rep * (x_first[ch] as f64)
                + (p_hi[ch] - p_lo[ch])
                + right_rep * (x_last[ch] as f64);
            pooled[ch] = (s * inv_k) as f32;
        }

        // FC1: c -> c_mid with act_kind
        for m in 0..c_mid {
            let w_row = &w1_i8[m * c..(m + 1) * c];
            let mut acc = 0.0f64;
            for ch in 0..c {
                acc += (pooled[ch] as f64) * (w_row[ch] as f64);
            }
            let val = (acc * (sc1[m] as f64) + (bi1[m] as f64)) as f32;
            mid[m] = apply_act(val, act_kind);
        }

        // FC2: c_mid -> c with Sigmoid + channelwise scale
        let x_t = &inp[t * c..(t + 1) * c];
        let y_t = &mut out[t * c..(t + 1) * c];
        for ch in 0..c {
            let w_row = &w2_i8[ch * c_mid..(ch + 1) * c_mid];
            let mut acc = 0.0f64;
            for m in 0..c_mid {
                acc += (mid[m] as f64) * (w_row[m] as f64);
            }
            let gate = sigmoid_f32((acc * (sc2[ch] as f64) + (bi2[ch] as f64)) as f32);
            y_t[ch] = x_t[ch] * gate;
        }
    }
}

/// Bidirectional GRU with per-channel INT8 weights and f64 dot-product/gate accumulation.
/// Matches PyTorch `nn.GRU` gate ordering `[r, z, n]` with separate `b_ih` and `b_hh`.
#[allow(clippy::too_many_arguments)]
fn run_bigru_1d(
    inp: &[f32],
    out: &mut [f32],
    t_len: usize,
    c_in: usize,
    h_dim: usize,
    w_ih_f: &[i8],
    sc_ih_f: &[f32],
    bi_ih_f: &[f32],
    w_hh_f: &[i8],
    sc_hh_f: &[f32],
    bi_hh_f: &[f32],
    w_ih_b: &[i8],
    sc_ih_b: &[f32],
    bi_ih_b: &[f32],
    w_hh_b: &[i8],
    sc_hh_b: &[f32],
    bi_hh_b: &[f32],
) {
    let g3 = 3 * h_dim;
    let out_stride = 2 * h_dim;
    let mut h_state = vec![0.0f32; h_dim];
    let mut gi = vec![0.0f64; g3];
    let mut gh = vec![0.0f64; g3];

    // Forward pass (t = 0 .. t_len)
    for t in 0..t_len {
        let x = &inp[t * c_in..(t + 1) * c_in];
        for o in 0..g3 {
            let w_row = &w_ih_f[o * c_in..(o + 1) * c_in];
            let mut acc = 0.0f64;
            for i in 0..c_in {
                acc += (x[i] as f64) * (w_row[i] as f64);
            }
            gi[o] = acc * (sc_ih_f[o] as f64) + (bi_ih_f[o] as f64);
        }
        for o in 0..g3 {
            let w_row = &w_hh_f[o * h_dim..(o + 1) * h_dim];
            let mut acc = 0.0f64;
            for j in 0..h_dim {
                acc += (h_state[j] as f64) * (w_row[j] as f64);
            }
            gh[o] = acc * (sc_hh_f[o] as f64) + (bi_hh_f[o] as f64);
        }
        let y_f = &mut out[t * out_stride..t * out_stride + h_dim];
        for j in 0..h_dim {
            let r = sigmoid_f64(gi[j] + gh[j]);
            let z = sigmoid_f64(gi[h_dim + j] + gh[h_dim + j]);
            let n = (gi[2 * h_dim + j] + r * gh[2 * h_dim + j]).tanh();
            let h_new = ((1.0 - z) * n + z * (h_state[j] as f64)) as f32;
            h_state[j] = h_new;
            y_f[j] = h_new;
        }
    }

    // Backward pass (t = t_len-1 ..= 0)
    h_state.fill(0.0);
    for t in (0..t_len).rev() {
        let x = &inp[t * c_in..(t + 1) * c_in];
        for o in 0..g3 {
            let w_row = &w_ih_b[o * c_in..(o + 1) * c_in];
            let mut acc = 0.0f64;
            for i in 0..c_in {
                acc += (x[i] as f64) * (w_row[i] as f64);
            }
            gi[o] = acc * (sc_ih_b[o] as f64) + (bi_ih_b[o] as f64);
        }
        for o in 0..g3 {
            let w_row = &w_hh_b[o * h_dim..(o + 1) * h_dim];
            let mut acc = 0.0f64;
            for j in 0..h_dim {
                acc += (h_state[j] as f64) * (w_row[j] as f64);
            }
            gh[o] = acc * (sc_hh_b[o] as f64) + (bi_hh_b[o] as f64);
        }
        let y_b = &mut out[t * out_stride + h_dim..(t + 1) * out_stride];
        for j in 0..h_dim {
            let r = sigmoid_f64(gi[j] + gh[j]);
            let z = sigmoid_f64(gi[h_dim + j] + gh[h_dim + j]);
            let n = (gi[2 * h_dim + j] + r * gh[2 * h_dim + j]).tanh();
            let h_new = ((1.0 - z) * n + z * (h_state[j] as f64)) as f32;
            h_state[j] = h_new;
            y_b[j] = h_new;
        }
    }
}

/// Decoded 100 Hz / 200 Hz posteriors produced by `TGrid-Seg 2.0`.
#[derive(Debug, Clone)]
pub struct SegV2Posteriors {
    pub num_frames: usize,
    /// Raw 100 Hz logits `[T * 16]`:
    ///   `[0..2]` phone_5ms, `[2]` syl_10ms, `[3..11]` manner_8, `[11..16]` articulatory_5
    pub logits: Vec<f32>,
    /// 200 Hz (5 ms sub-frame) phone boundary probabilities `[T * 2]`
    pub phone_bnd_5ms: Vec<f32>,
    /// 100 Hz (10 ms) syllable boundary probabilities `[T]`
    pub syl_bnd_10ms: Vec<f32>,
    /// 100 Hz 8-class acoustic manner softmax probabilities `[T * 8]`
    pub manner_probs: Vec<f32>,
    /// 100 Hz 5-dim continuous cross-lingual articulatory attributes `[T * 5]`:
    ///   `[voicing, frication, occlusion, nasality, sonority]`
    pub articulatory_attrs: Vec<f32>,
}

/// Parsed zero-dependency `.tgnn v2` multi-head acoustic segmentation network (`TGrid-Seg 2.0`, `arch_id = 3`).
#[derive(Debug, Clone)]
pub struct SegNetV2 {
    pub header: TgnnHeader,
    pub layers: Vec<LayerDescV2>,
    pub scales: Vec<f32>,
    pub biases: Vec<f32>,
    pub weights: Vec<i8>,
    weights_f32: Vec<f32>,
    max_channels: usize,
}

impl SegNetV2 {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, TgnnError> {
        if bytes.len() < TGNN_HEADER_BYTES {
            return Err(TgnnError::InvalidLength {
                expected: TGNN_HEADER_BYTES,
                actual: bytes.len(),
            });
        }
        if &bytes[0..4] != TGNN_MAGIC {
            return Err(TgnnError::InvalidMagic);
        }

        let version = read_u16_le(bytes, 4);
        if version != TGNN_VERSION_V2 {
            return Err(TgnnError::UnsupportedVersion(version));
        }
        let arch_id = read_u16_le(bytes, 6);
        if arch_id != TGNN_ARCH_SEG_V2 {
            return Err(TgnnError::UnsupportedArch(arch_id));
        }

        let sample_rate = read_u32_le(bytes, 8);
        let hop_samples = read_u16_le(bytes, 12);
        let in_dim = read_u16_le(bytes, 14);
        let out_dim = read_u16_le(bytes, 16);
        let hidden_dim = read_u16_le(bytes, 18);
        let num_layers = read_u16_le(bytes, 20);
        let weight_bytes = read_u32_le(bytes, 24);
        let channel_count = read_u32_le(bytes, 28);
        let crc32_expected = read_u32_le(bytes, 32);

        if sample_rate != 16_000
            || hop_samples != 160
            || in_dim as usize != FEATURE_DIM_V2
            || out_dim as usize != SEG_V2_OUT_DIM
            || hidden_dim == 0
            || num_layers == 0
            || weight_bytes == 0
            || channel_count == 0
        {
            return Err(TgnnError::InvalidDimensions);
        }

        let n_layers = num_layers as usize;
        let n_channels = channel_count as usize;
        let n_weights = weight_bytes as usize;
        let scales_off = TGNN_HEADER_BYTES + n_layers * TGNN_LAYER_DESC_V2_BYTES;
        let biases_off = scales_off + n_channels * 4;
        let weights_off = biases_off + n_channels * 4;
        let expected_total = weights_off + n_weights;

        if bytes.len() != expected_total {
            return Err(TgnnError::InvalidLength {
                expected: expected_total,
                actual: bytes.len(),
            });
        }

        let crc32_actual = crc32_ieee(&bytes[TGNN_HEADER_BYTES..]);
        if crc32_actual != crc32_expected {
            return Err(TgnnError::ChecksumMismatch {
                expected: crc32_expected,
                actual: crc32_actual,
            });
        }

        let tag_raw = &bytes[36..64];
        let tag_end = tag_raw.iter().position(|&b| b == 0).unwrap_or(tag_raw.len());
        let model_tag = String::from_utf8_lossy(&tag_raw[..tag_end]).into_owned();

        let header = TgnnHeader {
            version,
            arch_id,
            sample_rate,
            hop_samples,
            in_dim,
            out_dim,
            hidden_dim,
            num_layers,
            weight_bytes,
            channel_count,
            crc32_ieee: crc32_expected,
            model_tag,
        };

        let mut layers = Vec::with_capacity(n_layers);
        let mut max_channels = FEATURE_DIM_V2.max(hidden_dim as usize);
        let mut emitted_dim = 0usize;

        for i in 0..n_layers {
            let off = TGNN_HEADER_BYTES + i * TGNN_LAYER_DESC_V2_BYTES;
            let desc = LayerDescV2 {
                op_kind: bytes[off],
                act_kind: bytes[off + 1],
                res_mode: bytes[off + 2],
                kernel: bytes[off + 3],
                stride: read_u16_le(bytes, off + 4),
                dilation: read_u16_le(bytes, off + 6),
                c_in: read_u16_le(bytes, off + 8),
                c_out: read_u16_le(bytes, off + 10),
                param_idx: read_u32_le(bytes, off + 12),
                weight_off: read_u32_le(bytes, off + 16),
            };
            let ci = desc.c_in as usize;
            let co = desc.c_out as usize;
            let (p_needed, w_needed) = match desc.op_kind {
                OP_POINTWISE_1D | OP_CONCAT_SKIP_PW => {
                    if ci == 0 || co == 0 {
                        return Err(TgnnError::InvalidLayerDesc(i));
                    }
                    (co, ci * co)
                }
                OP_DEPTHWISE_1D => {
                    if ci == 0
                        || ci != co
                        || desc.kernel == 0
                        || desc.kernel % 2 == 0
                        || desc.stride != 1
                    {
                        return Err(TgnnError::InvalidLayerDesc(i));
                    }
                    (co, (desc.kernel as usize) * co)
                }
                OP_CONV_1D => {
                    if ci == 0
                        || co == 0
                        || desc.kernel == 0
                        || desc.kernel % 2 == 0
                        || desc.stride != 1
                    {
                        return Err(TgnnError::InvalidLayerDesc(i));
                    }
                    (co, co * (desc.kernel as usize) * ci)
                }
                OP_LOCAL_SE => {
                    if ci == 0 || co == 0 || desc.kernel == 0 || desc.kernel % 2 == 0 {
                        return Err(TgnnError::InvalidLayerDesc(i));
                    }
                    (co + ci, 2 * ci * co)
                }
                _ => return Err(TgnnError::InvalidLayerDesc(i)),
            };
            if (desc.param_idx as usize) + p_needed > n_channels
                || (desc.weight_off as usize) + w_needed > n_weights
            {
                return Err(TgnnError::InvalidLayerDesc(i));
            }
            if desc.res_mode == RES_HEAD_EMIT {
                emitted_dim += desc.out_channels();
            }
            max_channels = max_channels.max(ci).max(desc.out_channels());
            layers.push(desc);
        }

        if layers.first().map(|l| l.c_in as usize) != Some(FEATURE_DIM_V2)
            || emitted_dim != SEG_V2_OUT_DIM
        {
            return Err(TgnnError::InvalidDimensions);
        }

        let mut scales = Vec::with_capacity(n_channels);
        let mut biases = Vec::with_capacity(n_channels);
        for i in 0..n_channels {
            scales.push(read_f32_le(bytes, scales_off + i * 4));
            biases.push(read_f32_le(bytes, biases_off + i * 4));
        }
        let weights: Vec<i8> = bytes[weights_off..weights_off + n_weights]
            .iter()
            .map(|&b| b as i8)
            .collect();
        let weights_f32: Vec<f32> = weights.iter().map(|&w| w as f32).collect();

        Ok(Self {
            header,
            layers,
            scales,
            biases,
            weights,
            weights_f32,
            max_channels,
        })
    }

    /// Locate the 6 decoupled head layer indices after `RES_SAVE_TRUNK`:
    /// `[head_phone.0, head_phone.1, head_syl.0, head_syl.1, head_manner.0, head_manner.1]`.
    pub fn head_layer_indices(&self) -> Result<[usize; 6], TgnnError> {
        let trunk_idx = self
            .layers
            .iter()
            .position(|l| l.res_mode == RES_SAVE_TRUNK)
            .ok_or(TgnnError::InvalidDimensions)?;
        if trunk_idx + 7 != self.layers.len() {
            return Err(TgnnError::InvalidDimensions);
        }
        let idxs = [
            trunk_idx + 1,
            trunk_idx + 2,
            trunk_idx + 3,
            trunk_idx + 4,
            trunk_idx + 5,
            trunk_idx + 6,
        ];
        let l = &self.layers;
        if l[idxs[0]].op_kind != OP_CONV_1D
            || l[idxs[0]].res_mode != RES_HEAD_START
            || l[idxs[1]].op_kind != OP_POINTWISE_1D
            || l[idxs[1]].res_mode != RES_HEAD_EMIT
            || l[idxs[2]].op_kind != OP_CONV_1D
            || l[idxs[2]].res_mode != RES_HEAD_START
            || l[idxs[3]].op_kind != OP_POINTWISE_1D
            || l[idxs[3]].res_mode != RES_HEAD_EMIT
            || l[idxs[4]].op_kind != OP_POINTWISE_1D
            || l[idxs[4]].res_mode != RES_HEAD_START
            || l[idxs[5]].op_kind != OP_POINTWISE_1D
            || l[idxs[5]].res_mode != RES_HEAD_EMIT
        {
            return Err(TgnnError::InvalidLayerDesc(idxs[0]));
        }
        Ok(idxs)
    }

    /// Dequantize all 6 head layers into FP32 weights (`w_f32 = q_i8 * scale[oc]`) and biases.
    pub fn extract_head_weights_f32(&self) -> Result<SegHeadWeightsF32, TgnnError> {
        let [p0, p1, s0, s1, m0, m1] = self.head_layer_indices()?;
        Ok(SegHeadWeightsF32 {
            head_phone_0: dequantize_layer_f32(&self.weights, &self.scales, &self.biases, &self.layers[p0]),
            head_phone_1: dequantize_layer_f32(&self.weights, &self.scales, &self.biases, &self.layers[p1]),
            head_syl_0: dequantize_layer_f32(&self.weights, &self.scales, &self.biases, &self.layers[s0]),
            head_syl_1: dequantize_layer_f32(&self.weights, &self.scales, &self.biases, &self.layers[s1]),
            head_manner_0: dequantize_layer_f32(&self.weights, &self.scales, &self.biases, &self.layers[m0]),
            head_manner_1: dequantize_layer_f32(&self.weights, &self.scales, &self.biases, &self.layers[m1]),
        })
    }

    /// Keep all frozen trunk INT8 bytes/scales/biases untouched, symmetrically per-channel INT8
    /// re-quantize ONLY the 6 head layers, and emit a valid `.tgnn v2` binary with recomputed IEEE CRC32.
    pub fn clone_with_updated_heads_to_bytes(
        &self,
        updated_heads: &SegHeadWeightsF32,
        model_tag: &str,
    ) -> Vec<u8> {
        let [p0, p1, s0, s1, m0, m1] = self
            .head_layer_indices()
            .expect("SegNetV2 must have valid 6-layer multi-head layout");
        let mut scales = self.scales.clone();
        let mut biases = self.biases.clone();
        let mut weights = self.weights.clone();

        overwrite_quantized_layer(&mut scales, &mut biases, &mut weights, &self.layers[p0], &updated_heads.head_phone_0);
        overwrite_quantized_layer(&mut scales, &mut biases, &mut weights, &self.layers[p1], &updated_heads.head_phone_1);
        overwrite_quantized_layer(&mut scales, &mut biases, &mut weights, &self.layers[s0], &updated_heads.head_syl_0);
        overwrite_quantized_layer(&mut scales, &mut biases, &mut weights, &self.layers[s1], &updated_heads.head_syl_1);
        overwrite_quantized_layer(&mut scales, &mut biases, &mut weights, &self.layers[m0], &updated_heads.head_manner_0);
        overwrite_quantized_layer(&mut scales, &mut biases, &mut weights, &self.layers[m1], &updated_heads.head_manner_1);

        pack_tgnn_v2_bytes(
            &self.header,
            &self.layers,
            &scales,
            &biases,
            &weights,
            model_tag,
        )
    }

    /// Run stem + 6 ConvNeXt-SE + `skip_fuse` (returning `trunk [n_frames * 144]`) AND the 3
    /// decoupled heads (returning `logits [n_frames * 16]`).
    pub fn forward_trunk_and_logits(
        &self,
        features: &[f32],
        n_frames: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let t_len = n_frames;
        if t_len == 0 {
            return (Vec::new(), Vec::new());
        }
        debug_assert_eq!(features.len(), t_len * FEATURE_DIM_V2);

        let h_dim = self.header.hidden_dim as usize;
        let arena_len = t_len * self.max_channels;
        let mut buf_a = vec![0.0f32; arena_len];
        let mut buf_b = vec![0.0f32; arena_len];
        let mut res_buf = vec![0.0f32; t_len * h_dim];
        let mut skip_buf = vec![0.0f32; t_len * h_dim];
        let mut trunk_buf = vec![0.0f32; t_len * h_dim];
        let mut out_logits = vec![0.0f32; t_len * SEG_V2_OUT_DIM];

        buf_a[..features.len()].copy_from_slice(features);
        let mut a_is_input = true;
        let mut cur_c = FEATURE_DIM_V2;
        let mut skip_c = 0usize;
        let mut res_len = 0usize;
        let mut emit_col = 0usize;

        for desc in &self.layers {
            let c_in = desc.c_in as usize;
            let c_out_eff = desc.out_channels();
            let p_idx = desc.param_idx as usize;
            let w_off = desc.weight_off as usize;

            let (inp_slice, out): (&[f32], &mut [f32]) = if desc.res_mode == RES_HEAD_START {
                let dst = if a_is_input {
                    &mut buf_b[..t_len * c_out_eff]
                } else {
                    &mut buf_a[..t_len * c_out_eff]
                };
                (&trunk_buf[..t_len * c_in], dst)
            } else if desc.op_kind == OP_CONCAT_SKIP_PW {
                if a_is_input {
                    (&buf_a[..t_len * cur_c], &mut buf_b[..t_len * c_out_eff])
                } else {
                    (&buf_b[..t_len * cur_c], &mut buf_a[..t_len * c_out_eff])
                }
            } else if a_is_input {
                (&buf_a[..t_len * c_in], &mut buf_b[..t_len * c_out_eff])
            } else {
                (&buf_b[..t_len * c_in], &mut buf_a[..t_len * c_out_eff])
            };

            if desc.res_mode == RES_PUSH_AND_KEEP {
                res_len = t_len * c_in;
                res_buf[..res_len].copy_from_slice(inp_slice);
            }

            match desc.op_kind {
                OP_POINTWISE_1D => {
                    let co = desc.c_out as usize;
                    let w_slice = &self.weights_f32[w_off..w_off + c_in * co];
                    let sc = &self.scales[p_idx..p_idx + co];
                    let bi = &self.biases[p_idx..p_idx + co];
                    run_pointwise_1d_f32(
                        inp_slice,
                        out,
                        t_len,
                        c_in,
                        co,
                        w_slice,
                        sc,
                        bi,
                        desc.act_kind,
                    );
                }
                OP_CONCAT_SKIP_PW => {
                    let co = desc.c_out as usize;
                    debug_assert_eq!(cur_c + skip_c, c_in);
                    let w_slice = &self.weights_f32[w_off..w_off + c_in * co];
                    let sc = &self.scales[p_idx..p_idx + co];
                    let bi = &self.biases[p_idx..p_idx + co];
                    run_concat_skip_pointwise_1d_f32(
                        inp_slice,
                        &skip_buf[..t_len * skip_c],
                        out,
                        t_len,
                        cur_c,
                        skip_c,
                        co,
                        w_slice,
                        sc,
                        bi,
                        desc.act_kind,
                    );
                }
                OP_DEPTHWISE_1D => {
                    let k = desc.kernel as usize;
                    let d = (desc.dilation as usize).max(1);
                    let w_slice = &self.weights[w_off..w_off + k * c_in];
                    let sc = &self.scales[p_idx..p_idx + c_in];
                    let bi = &self.biases[p_idx..p_idx + c_in];
                    run_depthwise_1d_v2(
                        inp_slice,
                        out,
                        t_len,
                        t_len,
                        c_in,
                        k,
                        1,
                        d,
                        w_slice,
                        sc,
                        bi,
                        desc.act_kind,
                    );
                }
                OP_CONV_1D => {
                    let co = desc.c_out as usize;
                    let k = desc.kernel as usize;
                    let d = (desc.dilation as usize).max(1);
                    let w_slice = &self.weights_f32[w_off..w_off + co * k * c_in];
                    let sc = &self.scales[p_idx..p_idx + co];
                    let bi = &self.biases[p_idx..p_idx + co];
                    run_conv_1d_f32(
                        inp_slice,
                        out,
                        t_len,
                        t_len,
                        c_in,
                        co,
                        k,
                        1,
                        d,
                        w_slice,
                        sc,
                        bi,
                        desc.act_kind,
                    );
                }
                OP_LOCAL_SE => {
                    let c_mid = desc.c_out as usize;
                    let pool_k = desc.kernel as usize;
                    let w1_len = c_mid * c_in;
                    let w2_len = c_in * c_mid;
                    let w1 = &self.weights[w_off..w_off + w1_len];
                    let w2 = &self.weights[w_off + w1_len..w_off + w1_len + w2_len];
                    let sc1 = &self.scales[p_idx..p_idx + c_mid];
                    let bi1 = &self.biases[p_idx..p_idx + c_mid];
                    let sc2 = &self.scales[p_idx + c_mid..p_idx + c_mid + c_in];
                    let bi2 = &self.biases[p_idx + c_mid..p_idx + c_mid + c_in];
                    run_local_se_1d(
                        inp_slice,
                        out,
                        t_len,
                        c_in,
                        c_mid,
                        pool_k,
                        w1,
                        sc1,
                        bi1,
                        w2,
                        sc2,
                        bi2,
                        desc.act_kind,
                    );
                }
                _ => unreachable!(),
            }

            match desc.res_mode {
                RES_POP_AND_ADD => {
                    debug_assert_eq!(res_len, t_len * c_out_eff);
                    for i in 0..res_len {
                        out[i] += res_buf[i];
                    }
                }
                RES_POP_ADD_AND_SAVE_SKIP => {
                    debug_assert_eq!(res_len, t_len * c_out_eff);
                    for i in 0..res_len {
                        out[i] += res_buf[i];
                    }
                    skip_c = c_out_eff;
                    skip_buf[..res_len].copy_from_slice(&out[..res_len]);
                }
                RES_WRAP_RESIDUAL => {
                    let n_el = t_len * c_out_eff;
                    for i in 0..n_el {
                        out[i] += inp_slice[i];
                    }
                }
                RES_SAVE_TRUNK => {
                    trunk_buf[..t_len * c_out_eff].copy_from_slice(&out[..t_len * c_out_eff]);
                }
                RES_HEAD_EMIT => {
                    for t in 0..t_len {
                        let src = &out[t * c_out_eff..(t + 1) * c_out_eff];
                        let dst = &mut out_logits
                            [t * SEG_V2_OUT_DIM + emit_col..t * SEG_V2_OUT_DIM + emit_col + c_out_eff];
                        dst.copy_from_slice(src);
                    }
                    emit_col += c_out_eff;
                }
                _ => {}
            }

            cur_c = c_out_eff;
            a_is_input = !a_is_input;
        }

        debug_assert_eq!(emit_col, SEG_V2_OUT_DIM);
        (trunk_buf, out_logits)
    }

    /// Run forward pass on pre-extracted `[t_len, 48]` 100 Hz features and return `[t_len, 16]`
    /// concatenated multi-head logits.
    pub fn forward_features(&self, feat: &[f32], t_len: usize) -> Vec<f32> {
        self.forward_trunk_and_logits(feat, t_len).1
    }

    /// Extract 48-dim dual-anchor features and run `TGrid-Seg 2.0` inference.
    pub fn forward_pcm(
        &self,
        samples: &[f32],
        sample_rate: u32,
        global_profile: Option<GlobalEnergyProfile>,
    ) -> (AcousticFeaturesV2, SegV2Posteriors) {
        let feats = extract_features_v2(samples, sample_rate, global_profile);
        let logits = self.forward_features(&feats.data, feats.num_frames);
        let post = decode_seg_v2_logits(logits, feats.num_frames);
        (feats, post)
    }
}

pub fn decode_seg_v2_logits(logits: Vec<f32>, num_frames: usize) -> SegV2Posteriors {
    let mut phone_bnd_5ms = vec![0.0f32; num_frames * 2];
    let mut syl_bnd_10ms = vec![0.0f32; num_frames];
    let mut manner_probs = vec![0.0f32; num_frames * 8];
    let mut articulatory_attrs = vec![0.0f32; num_frames * SEG_V2_ATTR_DIM];

    for t in 0..num_frames {
        let row = &logits[t * SEG_V2_OUT_DIM..(t + 1) * SEG_V2_OUT_DIM];
        phone_bnd_5ms[t * 2] = sigmoid_f32(row[0]);
        phone_bnd_5ms[t * 2 + 1] = sigmoid_f32(row[1]);
        syl_bnd_10ms[t] = sigmoid_f32(row[2]);

        let m_row = &row[3..11];
        let mut max_v = f32::NEG_INFINITY;
        for &v in m_row {
            if v > max_v {
                max_v = v;
            }
        }
        let mut sum = 0.0f32;
        let mp = &mut manner_probs[t * 8..(t + 1) * 8];
        for i in 0..8 {
            let e = (m_row[i] - max_v).exp();
            mp[i] = e;
            sum += e;
        }
        let inv = if sum > 0.0 { 1.0 / sum } else { 0.125 };
        for v in mp.iter_mut() {
            *v *= inv;
        }

        let ap = &mut articulatory_attrs[t * SEG_V2_ATTR_DIM..(t + 1) * SEG_V2_ATTR_DIM];
        for a in 0..SEG_V2_ATTR_DIM {
            ap[a] = sigmoid_f32(row[11 + a]);
        }
    }

    SegV2Posteriors {
        num_frames,
        logits,
        phone_bnd_5ms,
        syl_bnd_10ms,
        manner_probs,
        articulatory_attrs,
    }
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

#[allow(clippy::too_many_arguments)]
fn run_pointwise_1d_f32(
    inp: &[f32],
    out: &mut [f32],
    t_len: usize,
    c_in: usize,
    c_out: usize,
    w_f32: &[f32],
    scales: &[f32],
    biases: &[f32],
    act_kind: u8,
) {
    for t in 0..t_len {
        let x = &inp[t * c_in..(t + 1) * c_in];
        let y = &mut out[t * c_out..(t + 1) * c_out];
        for o in 0..c_out {
            let w_row = &w_f32[o * c_in..(o + 1) * c_in];
            let acc = dot_f32_unrolled(x, w_row);
            y[o] = apply_act(acc * scales[o] + biases[o], act_kind);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_conv_1d_f32(
    inp: &[f32],
    out: &mut [f32],
    t_in: usize,
    t_out: usize,
    c_in: usize,
    c_out: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    w_f32: &[f32],
    scales: &[f32],
    biases: &[f32],
    act_kind: u8,
) {
    let half = (kernel / 2) * dilation;
    let last_t = (t_in - 1) as isize;
    let kc = kernel * c_in;
    let mut patch = vec![0.0f32; kc];
    for m in 0..t_out {
        let center = (m * stride) as isize;
        for k in 0..kernel {
            let src_t = (center + ((k * dilation) as isize) - (half as isize))
                .clamp(0, last_t) as usize;
            patch[k * c_in..(k + 1) * c_in].copy_from_slice(&inp[src_t * c_in..(src_t + 1) * c_in]);
        }
        let y = &mut out[m * c_out..(m + 1) * c_out];
        for o in 0..c_out {
            let w_row = &w_f32[o * kc..(o + 1) * kc];
            let acc = dot_f32_unrolled(&patch, w_row);
            y[o] = apply_act(acc * scales[o] + biases[o], act_kind);
        }
    }
}

/// Pointwise Conv1d reading `[inp_a (c_a), inp_b (c_b)]` without intermediate concat copy.
#[allow(clippy::too_many_arguments)]
fn run_concat_skip_pointwise_1d_f32(
    inp_a: &[f32],
    inp_b: &[f32],
    out: &mut [f32],
    t_len: usize,
    c_a: usize,
    c_b: usize,
    c_out: usize,
    w_f32: &[f32],
    scales: &[f32],
    biases: &[f32],
    act_kind: u8,
) {
    let c_in = c_a + c_b;
    for t in 0..t_len {
        let xa = &inp_a[t * c_a..(t + 1) * c_a];
        let xb = &inp_b[t * c_b..(t + 1) * c_b];
        let y = &mut out[t * c_out..(t + 1) * c_out];
        for o in 0..c_out {
            let w_row = &w_f32[o * c_in..(o + 1) * c_in];
            let acc = dot_f32_unrolled(xa, &w_row[..c_a]) + dot_f32_unrolled(xb, &w_row[c_a..]);
            y[o] = apply_act(acc * scales[o] + biases[o], act_kind);
        }
    }
}
