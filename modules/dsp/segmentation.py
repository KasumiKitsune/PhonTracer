# -*- coding: utf-8 -*-
"""
PhonTracer 语音端点检测 (VAD)、元音起始点 (VOP)、微观韵母核提取与字间边界切分模块 (modules.dsp.segmentation)
"""
import itertools
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

try:
    import parselmouth
except ImportError:
    from modules import _parselmouth_fallback as parselmouth
    import sys as _sys
    _sys.modules.setdefault("parselmouth", parselmouth)
    _sys.modules.setdefault("parselmouth.praat", parselmouth.praat)

from ..core.text_io import split_into_syllables
from .sound_loader import (
    SILENCE_AMPLITUDE_THRESHOLD,
    _get_mono_values,
    load_compatible_sound,
    trim_bounds_by_amplitude,
)

VOP_BUFFER_SEC = 0.02
VOP_WIN_LEN_SEC = 0.010
VOP_HOP_LEN_SEC = 0.002
VAD_TIME_STEP = 0.01
VAD_MIN_DURATION = 0.1
VAD_CLEAR_GAP_THRESHOLD = 0.18

VAD_ENGINE_AUTO = "auto"
VAD_ENGINE_TGRID = "tgrid_vad"
VAD_ENGINE_CLASSIC = "classic"

SPLIT_ENGINE_AUTO = "auto"
SPLIT_ENGINE_TGRID = "tgrid_seg"
SPLIT_ENGINE_CLASSIC = "classic"

SEG_CONTEXT_PAD_SEC = 0.70
SEG_MAX_DURATION_SEC = 25.0


def normalize_vad_engine(value: Optional[str]) -> str:
    """将 VAD 引擎配置值归一化为 'auto' | 'tgrid_vad' | 'classic'。"""
    if value is None:
        return VAD_ENGINE_AUTO
    token = str(value).strip().lower()
    if token in ("", "auto", "smart", "neural", "default"):
        return VAD_ENGINE_AUTO
    if token in ("tgrid_vad", "tgrid", "vad_v2", "tgrid-vad"):
        return VAD_ENGINE_TGRID
    if token in ("classic", "praat", "dsp", "energy"):
        return VAD_ENGINE_CLASSIC
    return VAD_ENGINE_AUTO


def normalize_split_engine(value: Optional[str]) -> str:
    """将字界切分引擎配置值归一化为 'auto' | 'tgrid_seg' | 'classic'。"""
    if value is None:
        return SPLIT_ENGINE_AUTO
    token = str(value).strip().lower()
    if token in ("", "auto", "smart", "neural", "default"):
        return SPLIT_ENGINE_AUTO
    if token in ("tgrid_seg", "tgrid", "acouseg", "seg_v2", "tgrid-seg", "tgrid-acouseg"):
        return SPLIT_ENGINE_TGRID
    if token in ("classic", "praat", "dsp", "energy"):
        return SPLIT_ENGINE_CLASSIC
    return SPLIT_ENGINE_AUTO


def _get_tg_bridge():
    """延迟导入 tg_bridge，避免循环依赖并在缺失时安全返回 None。"""
    try:
        from ..core import tg_bridge
        return tg_bridge
    except Exception:
        return None


def _get_smart_split_priors():
    """延迟导入 smart_split_priors，缺失时安全返回 None。"""
    try:
        from ..core import smart_split_priors
        return smart_split_priors
    except Exception:
        return None


def is_neural_segmentation_available() -> bool:
    """检查当前运行环境是否已就绪原生神经 VAD/切分/吸附能力。"""
    bridge = _get_tg_bridge()
    if bridge is None:
        return False
    checker = getattr(bridge, "has_neural_capabilities", None)
    if not callable(checker):
        return False
    try:
        return bool(checker())
    except Exception:
        return False


def _sound_time_bounds(snd: parselmouth.Sound) -> Tuple[float, float]:
    """返回 Sound 对象的 (xmin, xmax) 时间范围。"""
    xmin = float(getattr(snd, "xmin", 0.0))
    dur = float(snd.get_total_duration())
    xmax = float(getattr(snd, "xmax", xmin + dur))
    if xmax < xmin:
        xmax = xmin + max(0.0, dur)
    return xmin, xmax


def _sound_to_pcm_f32(snd: parselmouth.Sound) -> Tuple[np.ndarray, int]:
    """将 Sound 单声道采样零落盘转换为连续 float32 数组及整数采样率。"""
    vals = _get_mono_values(snd)
    pcm = np.ascontiguousarray(vals, dtype=np.float32)
    sr = int(round(float(snd.sampling_frequency)))
    return pcm, sr


def _extract_padded_window_f32(
    snd: parselmouth.Sound,
    start_time: float,
    end_time: float,
    pad_sec: float = SEG_CONTEXT_PAD_SEC,
) -> Tuple[np.ndarray, int, float, float]:
    """
    提取带上下文感受野缓冲的连续 float32 PCM 窗口：
    [max(xmin, start_time - pad_sec), min(xmax, end_time + pad_sec)]。
    返回 (pcm_f32, sample_rate, pad_start, pad_end)。
    """
    snd_xmin, snd_xmax = _sound_time_bounds(snd)
    pad = max(0.0, float(pad_sec))
    pad_start = max(snd_xmin, float(start_time) - pad)
    pad_end = min(snd_xmax, float(end_time) + pad)
    if pad_end <= pad_start:
        return np.empty(0, dtype=np.float32), int(round(float(snd.sampling_frequency))), pad_start, pad_end

    if abs(pad_start - snd_xmin) < 1e-6 and abs(pad_end - snd_xmax) < 1e-6:
        part = snd
    else:
        part = snd.extract_part(from_time=pad_start, to_time=pad_end)
    pcm, sr = _sound_to_pcm_f32(part)
    return pcm, sr, pad_start, pad_end


def _normalize_pitch_arrays(xs: Any, freqs: Any) -> Tuple[np.ndarray, np.ndarray]:
    """将输入 pitch 时间戳与频率安全规范为等长一维 float64 数组。"""
    if xs is None or freqs is None:
        empty = np.empty(0, dtype=float)
        return empty, empty
    xs_arr = np.asarray(xs, dtype=float)
    freqs_arr = np.asarray(freqs, dtype=float)
    if xs_arr.ndim != 1:
        xs_arr = xs_arr.ravel()
    if freqs_arr.ndim != 1:
        freqs_arr = freqs_arr.ravel()
    n = min(len(xs_arr), len(freqs_arr))
    if n == 0:
        empty = np.empty(0, dtype=float)
        return empty, empty
    return xs_arr[:n], freqs_arr[:n]


def _slice_voiced_pitch_xs(xs: Any, freqs: Any, start: float, end: float) -> np.ndarray:
    """使用二分查找切片 [start, end] 区间内的有效有声基频时间戳（O(log M)）。"""
    xs_arr, freqs_arr = _normalize_pitch_arrays(xs, freqs)
    if len(xs_arr) == 0 or start > end:
        return np.empty(0, dtype=float)
    lo = int(np.searchsorted(xs_arr, start, side="left"))
    hi = int(np.searchsorted(xs_arr, end, side="right"))
    if lo >= hi:
        return np.empty(0, dtype=float)
    local_xs = xs_arr[lo:hi]
    local_freqs = freqs_arr[lo:hi]
    return local_xs[local_freqs > 0]


def _nearest_index_sorted(arr: np.ndarray, value: float) -> int:
    """在升序数组中查找距 value 最近的下标，等距时优先取左侧邻居以匹配 np.argmin。"""
    pos = int(np.searchsorted(arr, value, side="left"))
    if pos <= 0:
        return 0
    if pos >= len(arr):
        return len(arr) - 1
    if abs(arr[pos - 1] - value) <= abs(arr[pos] - value):
        return pos - 1
    return pos


def detect_vowel_onset(snd: parselmouth.Sound, rough_start: float, rough_end: float) -> float:
    """
    智能元音起始点 (VOP) 检测：
    基于 短时能量(STE)突变 + 过零率(ZCR) 惩罚
    取代机械的固定时长裁切。
    """
    buffer = VOP_BUFFER_SEC
    part_s = max(0, rough_start - buffer)
    part_e = min(snd.get_total_duration(), rough_end + buffer)

    if part_e <= part_s:
        return rough_start

    part = snd.extract_part(from_time=part_s, to_time=part_e)
    vals = _get_mono_values(part)
    sr = part.sampling_frequency

    win_len = int(VOP_WIN_LEN_SEC * sr)
    hop_len = int(VOP_HOP_LEN_SEC * sr)

    if len(vals) < win_len:
        return rough_start

    num_frames = (len(vals) - win_len) // hop_len + 1
    if num_frames <= 0:
        return rough_start

    zcr = np.zeros(num_frames)
    ste = np.zeros(num_frames)
    times = np.zeros(num_frames)

    for i in range(num_frames):
        frame = vals[i * hop_len : i * hop_len + win_len]
        frame_centered = frame - np.mean(frame)
        crossings = np.sum(np.abs(np.diff(frame_centered > 0)))
        zcr[i] = crossings / max(1, (win_len - 1))

        ste[i] = np.sqrt(np.mean(frame ** 2))
        times[i] = part_s + (i * hop_len + win_len / 2) / sr

    max_ste = np.max(ste)
    if max_ste < 1e-5:
        return rough_start

    ste_norm = ste / max_ste

    window = np.ones(3) / 3.0
    if len(ste_norm) > 3:
        ste_norm_smooth = np.convolve(ste_norm, window, mode="same")
    else:
        ste_norm_smooth = ste_norm

    ste_diff = np.diff(ste_norm_smooth, prepend=ste_norm_smooth[0])
    ste_diff[ste_diff < 0] = 0

    zcr_penalty = np.clip(1.0 - (zcr / 0.25), 0.0, 1.0)
    vop_scores = ste_diff * zcr_penalty

    valid_mask = (times >= rough_start) & (times <= rough_end)
    if not np.any(valid_mask):
        return rough_start

    valid_times = times[valid_mask]
    valid_scores = vop_scores[valid_mask]

    best_idx = np.argmax(valid_scores)
    if valid_scores[best_idx] < 0.01:
        return rough_start

    return valid_times[best_idx]


def _merge_vad_segments(segs: List[List[float]], merge_threshold: float) -> List[List[float]]:
    merged = []
    for start, end in segs:
        if not merged or start - merged[-1][1] >= merge_threshold:
            merged.append([start, end])
        else:
            merged[-1][1] = end
    return merged


def _estimate_adaptive_intra_word_gap(segs: List[List[float]], base_thresh: float = VAD_CLEAR_GAP_THRESHOLD) -> float:
    """
    结合双峰停顿分布自适应估计词内闭塞停顿上限：
    当长录音包含多组明显词间静音（如 >=0.30s 的词间停顿中位数 >=0.45s）时，
    允许合并略长于 base_thresh 的词内清塞/擦音短暂闭塞（最高不超过 min(0.24s, 0.42 * 词间停顿中位数)）。
    """
    if len(segs) < 6:
        return float(base_thresh)
    gaps = [float(segs[i + 1][0] - segs[i][1]) for i in range(len(segs) - 1)]
    inter_candidates = [g for g in gaps if g >= 0.30]
    if len(inter_candidates) < 4:
        return float(base_thresh)
    med_inter = float(np.median(inter_candidates))
    if med_inter >= 0.45:
        return max(float(base_thresh), min(0.24, 0.42 * med_inter))
    return float(base_thresh)


def _fit_vad_segments_to_expected_count(
    segs: List[List[float]],
    expected_count: int,
    max_merge_gap: Optional[float] = None,
) -> List[List[float]]:
    """
    按停顿长度择优合并词内短暂间隙，使宏观段落尽量贴合字表数量。
    若指定了 max_merge_gap（如 tool_split 防静默吞词保护），则仅合并 <= max_merge_gap 的词内停顿，
    绝不强行把间隔远大于词内闭塞的独立真实词条粘连成一段。
    """
    expected_count = max(1, int(expected_count))
    fitted = [list(seg) for seg in segs]
    while len(fitted) > expected_count:
        merge_idx = min(
            range(len(fitted) - 1),
            key=lambda idx: fitted[idx + 1][0] - fitted[idx][1],
        )
        smallest_gap = fitted[merge_idx + 1][0] - fitted[merge_idx][1]
        if max_merge_gap is not None and smallest_gap > float(max_merge_gap):
            break
        fitted[merge_idx][1] = fitted[merge_idx + 1][1]
        fitted.pop(merge_idx + 1)
    return fitted


def _postprocess_vad_segments(
    segs: List[List[float]],
    expected_count: Optional[int] = None,
    min_dur: float = VAD_MIN_DURATION,
    merge_thresh: float = VAD_CLEAR_GAP_THRESHOLD,
    max_merge_gap: Optional[float] = None,
) -> List[List[float]]:
    usable_segs = [s for s in segs if s[1] - s[0] > VAD_TIME_STEP * 2]
    if expected_count:
        # 先吸收极短毛刺间隙并剔除孤立极短噪声脉冲，再按 expected_count 精确拟合边界
        pre_merged = _merge_vad_segments(usable_segs, min(0.08, float(merge_thresh)))
        pre_valid = [s for s in pre_merged if s[1] - s[0] > min_dur]
        base_for_fit = pre_valid if len(pre_valid) >= expected_count else usable_segs
        merged = _fit_vad_segments_to_expected_count(
            base_for_fit,
            expected_count,
            max_merge_gap=max_merge_gap,
        )
    else:
        eff_thresh = (
            _estimate_adaptive_intra_word_gap(usable_segs, base_thresh=merge_thresh)
            if abs(float(merge_thresh) - VAD_CLEAR_GAP_THRESHOLD) < 1e-6
            else float(merge_thresh)
        )
        merged = _merge_vad_segments(usable_segs, eff_thresh)
    return [s for s in merged if s[1] - s[0] > min_dur]


def _macroscopic_vad_classic(
    snd: parselmouth.Sound,
    expected_count: Optional[int] = None,
    min_dur: float = VAD_MIN_DURATION,
    merge_thresh: float = VAD_CLEAR_GAP_THRESHOLD,
    max_merge_gap: Optional[float] = None,
    drop_db: Optional[float] = None,
) -> List[List[float]]:
    """经典 Praat 强度双分位自适应 VAD（无神经网络依赖兜底）。"""
    intensity = snd.to_intensity(time_step=VAD_TIME_STEP)
    vals = intensity.values[0]
    xs = intensity.xs()
    sorted_vals = np.sort(vals[~np.isnan(vals)])

    if len(sorted_vals) > 20:
        max_int = np.mean(sorted_vals[-int(len(sorted_vals) * 0.05) :])
        noise_floor = np.mean(sorted_vals[: int(len(sorted_vals) * 0.1)])
        if drop_db is not None and float(drop_db) > 0:
            thresh = max(noise_floor + 6.0, max_int - float(drop_db))
        else:
            thresh = max(noise_floor + 15, max_int - 25)
    else:
        thresh = 50.0

    is_sp = vals > thresh

    starts_idx = np.where(np.diff(is_sp.astype(int), prepend=0) == 1)[0]
    ends_idx = np.where(np.diff(is_sp.astype(int), append=0) == -1)[0]

    segs = []
    for s_idx, e_idx in zip(starts_idx, ends_idx):
        if s_idx < len(xs) and e_idx < len(xs):
            segs.append([float(xs[s_idx]), float(xs[e_idx])])

    return _postprocess_vad_segments(
        segs,
        expected_count=expected_count,
        min_dur=min_dur,
        merge_thresh=merge_thresh,
        max_merge_gap=max_merge_gap,
    )


def macroscopic_vad(
    snd: parselmouth.Sound,
    expected_count: int = None,
    min_dur: float = VAD_MIN_DURATION,
    merge_thresh: float = VAD_CLEAR_GAP_THRESHOLD,
    max_merge_gap: Optional[float] = None,
    drop_db: Optional[float] = None,
    engine: str = VAD_ENGINE_AUTO,
) -> List[List[float]]:
    """
    长音频宏观静音检测分割，自适应吸收词内短暂停顿并可按字表数量择优对齐。
    支持 `engine='auto' | 'tgrid_vad' | 'classic'`：
    - `'auto'` / `'tgrid_vad'` 在原生神经推理能力就绪时优先运行内存中零落盘神经 VAD，
      失败、返回空或动态库不可用时自动无感回退至经典 Praat 强度双分位 VAD；
    - `'classic'` 强制走经典 Praat 强度双分位 VAD。
    """
    eff_engine = normalize_vad_engine(engine)
    if eff_engine in (VAD_ENGINE_AUTO, VAD_ENGINE_TGRID) and is_neural_segmentation_available():
        bridge = _get_tg_bridge()
        detect_fn = getattr(bridge, "detect_speech_segments_vad_v2", None) if bridge is not None else None
        if callable(detect_fn):
            try:
                pcm, sr = _sound_to_pcm_f32(snd)
                if len(pcm) > 0 and sr >= 4000:
                    snd_xmin, snd_xmax = _sound_time_bounds(snd)
                    min_speech_arg = max(0.04, min(float(min_dur), 0.10))
                    is_default_merge = abs(float(merge_thresh) - VAD_CLEAR_GAP_THRESHOLD) < 1e-6
                    if expected_count:
                        min_silence_arg = min(0.08, float(merge_thresh))
                    elif is_default_merge:
                        # VadNetV2 已内置词内清塞音闭塞桥接(p_stop_cl)与起止边界保护，
                        # 默认合并阈值收紧至 0.10s 以防吞并较紧凑的真实词间停顿。
                        min_silence_arg = 0.10
                    else:
                        min_silence_arg = max(0.04, float(merge_thresh))
                    res = detect_fn(
                        pcm,
                        sr,
                        min_speech_sec=min_speech_arg,
                        min_silence_sec=min_silence_arg,
                        options={"padMs": 10.0},
                    )
                    if isinstance(res, dict) and res.get("ok"):
                        raw_segs: List[List[float]] = []
                        for item in res.get("segments") or []:
                            if not isinstance(item, (list, tuple)) or len(item) < 2:
                                continue
                            s_val = max(snd_xmin, min(snd_xmax, float(item[0]) + snd_xmin))
                            e_val = max(snd_xmin, min(snd_xmax, float(item[1]) + snd_xmin))
                            if e_val > s_val:
                                raw_segs.append([s_val, e_val])
                        raw_segs.sort(key=lambda seg: (seg[0], seg[1]))
                        usable_segs = [s for s in raw_segs if s[1] - s[0] > VAD_TIME_STEP * 2]
                        if expected_count:
                            pre_merged = _merge_vad_segments(usable_segs, min(0.08, float(merge_thresh)))
                            pre_valid = [s for s in pre_merged if s[1] - s[0] > min_dur]
                            base_for_fit = pre_valid if len(pre_valid) >= expected_count else usable_segs
                            # 当上层开启防吞词保护 (max_merge_gap != None) 时，因神经 VAD 已保留清辅音与词内闭塞，
                            # 词间真实停顿显著短于经典能量 VAD，故将防吞词上限收紧至 <= 0.12s。
                            neural_max_merge_gap = (
                                min(float(max_merge_gap), 0.12)
                                if max_merge_gap is not None
                                else None
                            )
                            merged = _fit_vad_segments_to_expected_count(
                                base_for_fit,
                                expected_count,
                                max_merge_gap=neural_max_merge_gap,
                            )
                        else:
                            # 神经 VAD 已做闭塞桥接，不重复叠加经典能量 VAD 的 0.24s 自适应二次合并
                            merged = _merge_vad_segments(usable_segs, min_silence_arg)
                        fitted = [s for s in merged if s[1] - s[0] > min_dur]
                        if fitted:
                            return fitted
            except Exception:
                pass

    return _macroscopic_vad_classic(
        snd,
        expected_count=expected_count,
        min_dur=min_dur,
        merge_thresh=merge_thresh,
        max_merge_gap=max_merge_gap,
        drop_db=drop_db,
    )


def core_microscopic_vowel_nucleus(
    snd: parselmouth.Sound,
    global_pitch_or_arrays: Union[parselmouth.Pitch, Tuple[np.ndarray, np.ndarray], Dict[str, Any]],
    t_min: float,
    t_max: float,
    drop_db: float,
    skip_front: float,
    trim_silence: bool,
) -> Tuple[float, float, float, float]:
    """微观韵母提取核心算法"""
    try:
        if isinstance(global_pitch_or_arrays, dict):
            xs = global_pitch_or_arrays["xs"]
            freqs = global_pitch_or_arrays["freqs"]
        elif isinstance(global_pitch_or_arrays, tuple):
            xs, freqs = global_pitch_or_arrays
        else:
            xs = global_pitch_or_arrays.xs()
            freqs = global_pitch_or_arrays.selected_array["frequency"]

        xs_arr, freqs_arr = _normalize_pitch_arrays(xs, freqs)

        part = (
            snd.extract_part(from_time=t_min, to_time=t_max)
            if t_min != 0 or t_max != snd.get_total_duration()
            else snd
        )
        intensity = part.to_intensity()

        try:
            max_int = np.nanmax(intensity.values)
        except Exception:
            return t_min, t_max, t_min, t_max

        best_s, best_e = 0.0, part.get_total_duration()
        thresh = max_int - drop_db
        int_xs = intensity.xs()
        int_vals = intensity.values[0]

        abs_int_xs = t_min + int_xs
        if len(xs_arr) >= 2:
            valid_freqs_interp = np.interp(abs_int_xs, xs_arr, freqs_arr, left=0, right=0)
        else:
            valid_freqs_interp = np.zeros_like(abs_int_xs)

        valid_mask = (int_vals > thresh) & (valid_freqs_interp > 0)
        valid_times = int_xs[valid_mask]

        if len(valid_times) > 2:
            best_s = valid_times[0]
            best_e = valid_times[-1]

            if skip_front > 0.0:
                rough_s_abs = t_min + best_s
                search_end_abs = min(t_min + best_e, rough_s_abs + skip_front)
                search_start_abs = max(t_min, rough_s_abs - 0.02)
                refined_s_abs = detect_vowel_onset(snd, search_start_abs, search_end_abs)
                best_s = min(refined_s_abs - t_min, best_e - 0.01)

        temp_s, temp_e = t_min + best_s, t_min + best_e
        final_s, final_e = temp_s, temp_e

        if trim_silence:
            trim_part = snd.extract_part(from_time=temp_s, to_time=temp_e)
            vals = _get_mono_values(trim_part)
            trim_xs = trim_part.xs()
            final_s, final_e = trim_bounds_by_amplitude(temp_s, temp_e, trim_xs, vals)

        valid_pitch_xs = _slice_voiced_pitch_xs(xs_arr, freqs_arr, final_s, final_e)
        if len(valid_pitch_xs) >= 2:
            final_s = float(valid_pitch_xs[0])
            final_e = float(valid_pitch_xs[-1])

        return final_s, final_e, temp_s, temp_e
    except Exception:
        return t_min, t_max, t_min, t_max


def recalculate_bounds_fast(
    snd: parselmouth.Sound,
    global_pitch_or_arrays: Union[parselmouth.Pitch, Tuple[np.ndarray, np.ndarray], Dict[str, Any]],
    temp_s: float,
    temp_e: float,
    trim_silence: bool,
) -> Tuple[float, float]:
    """仅重新计算静音裁切和基频收缩，不重新跑振幅分析"""
    try:
        if isinstance(global_pitch_or_arrays, dict):
            xs = global_pitch_or_arrays["xs"]
            freqs = global_pitch_or_arrays["freqs"]
        elif isinstance(global_pitch_or_arrays, tuple):
            xs, freqs = global_pitch_or_arrays
        else:
            xs = global_pitch_or_arrays.xs()
            freqs = global_pitch_or_arrays.selected_array["frequency"]

        final_s, final_e = temp_s, temp_e

        if trim_silence:
            trim_part = (
                snd.extract_part(from_time=temp_s, to_time=temp_e)
                if temp_s != 0 or temp_e != snd.get_total_duration()
                else snd
            )
            vals = _get_mono_values(trim_part)
            trim_xs = trim_part.xs()
            final_s, final_e = trim_bounds_by_amplitude(temp_s, temp_e, trim_xs, vals)

        valid_pitch_xs = _slice_voiced_pitch_xs(xs, freqs, final_s, final_e)
        if len(valid_pitch_xs) >= 2:
            final_s = float(valid_pitch_xs[0])
            final_e = float(valid_pitch_xs[-1])

        return final_s, final_e
    except Exception:
        return temp_s, temp_e


def check_audio_segments(path: str, engine: str = VAD_ENGINE_AUTO) -> int:
    """在子进程中检查音频区段数量，避免主线程 GIL 冲突"""
    snd = load_compatible_sound(path)
    return len(macroscopic_vad(snd, engine=engine))


def _try_neural_split_boundaries(
    snd: parselmouth.Sound,
    t_min: float,
    t_max: float,
    word_len: int,
    text: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    尝试使用 TGrid-AcouSeg 2.0 神经边界对齐（带 ±0.70s 上下文感受野窗口）。
    时长超 25s、动态库不可用或输出不合法时返回 None，由上层无缝回退至经典 DSP。
    """
    if word_len < 2 or not is_neural_segmentation_available():
        return None
    dur = float(t_max) - float(t_min)
    if dur < 0.04 or dur > SEG_MAX_DURATION_SEC:
        return None

    bridge = _get_tg_bridge()
    align_fn = getattr(bridge, "align_split_boundaries_seg_v2", None) if bridge is not None else None
    if not callable(align_fn):
        return None

    duration_weights: Optional[List[float]] = None
    acoustic_classes: Optional[List[str]] = None
    granularity: str = "syllable"
    if text:
        priors_mod = _get_smart_split_priors()
        analyze_fn = getattr(priors_mod, "analyze_text_split_priors", None) if priors_mod is not None else None
        if callable(analyze_fn):
            try:
                priors = analyze_fn(text, expected_count=int(word_len))
                if isinstance(priors, dict):
                    dw = priors.get("duration_weights")
                    ac = priors.get("acoustic_classes")
                    gr = priors.get("granularity")
                    if isinstance(dw, (list, tuple)) and len(dw) == word_len:
                        duration_weights = [float(x) for x in dw]
                    if isinstance(ac, (list, tuple)) and len(ac) == word_len:
                        acoustic_classes = [str(x) for x in ac]
                    if gr in ("syllable", "phone"):
                        granularity = str(gr)
            except Exception:
                pass

    try:
        pcm, sr, pad_start, _pad_end = _extract_padded_window_f32(
            snd, t_min, t_max, pad_sec=SEG_CONTEXT_PAD_SEC
        )
        if len(pcm) == 0 or sr < 4000:
            return None
        window_dur = len(pcm) / float(sr)
        local_start = max(0.0, float(t_min) - pad_start)
        local_end = min(window_dur, float(t_max) - pad_start)
        if local_end - local_start < 0.04:
            return None

        res = align_fn(
            pcm,
            sr,
            unit_count=int(word_len),
            start_sec=local_start,
            end_sec=local_end,
            duration_weights=duration_weights,
            acoustic_classes=acoustic_classes,
            granularity=granularity,
        )
        if not isinstance(res, dict) or not res.get("ok"):
            return None

        raw_boundaries = res.get("boundaries")
        raw_chars_bounds = res.get("charsBounds")
        n_splits = word_len - 1
        inner_splits: Optional[List[float]] = None

        if isinstance(raw_boundaries, (list, tuple)):
            if len(raw_boundaries) == n_splits:
                inner_splits = [float(b) + pad_start for b in raw_boundaries]
            elif len(raw_boundaries) == word_len + 1:
                inner_splits = [float(b) + pad_start for b in raw_boundaries[1:-1]]

        if inner_splits is None and isinstance(raw_chars_bounds, (list, tuple)) and len(raw_chars_bounds) == word_len:
            inner_splits = [float(pair[1]) + pad_start for pair in raw_chars_bounds[:-1]]

        if inner_splits is None or len(inner_splits) != n_splits:
            return None

        # 严格校验单调递增且位于 (t_min, t_max) 内部
        prev = float(t_min)
        for s_val in inner_splits:
            if not np.isfinite(s_val) or s_val <= prev + 1e-4 or s_val >= float(t_max) - 1e-4:
                return None
            prev = s_val

        bounds_all = [float(t_min)] + inner_splits + [float(t_max)]
        chars_bounds = [[bounds_all[i], bounds_all[i + 1]] for i in range(word_len)]
        raw_conf = res.get("confidence", 0.85)
        try:
            confidence = float(np.clip(float(raw_conf), 0.0, 1.0))
        except (TypeError, ValueError):
            confidence = 0.85

        return {
            "inner_splits": inner_splits,
            "chars_bounds": chars_bounds,
            "confidence": confidence,
            "used_neural": bool(res.get("usedNeural", True)),
        }
    except Exception:
        return None


def auto_split_inner_word(
    snd: parselmouth.Sound,
    t_min: float,
    t_max: float,
    word_len: int,
    pitch_data: Dict[str, Any] = None,
    output_meta: Dict[str, Any] = None,
    text: Optional[str] = None,
    engine: str = SPLIT_ENGINE_AUTO,
) -> List[float]:
    """
    词语模式内部子音节切分算法 (自动识别蓝线)：
    - `engine` 为 `'auto'` 或 `'tgrid_seg'` 且原生神经切分可用时，结合文本先验与 ±0.70s 上下文感受野
      调用 TGrid-AcouSeg 2.0 神经边界对齐；
    - 时长 > 25s、动态库缺失、输出异常或 `engine == 'classic'` 时，自动回退经典能量谷底组合最优 DP。
    """
    n_splits = word_len - 1
    if n_splits <= 0:
        if output_meta is not None:
            output_meta["split_warnings"] = []
            output_meta["split_confidence"] = 1.0
            output_meta["used_neural"] = False
            output_meta["split_engine_used"] = SPLIT_ENGINE_CLASSIC
        return []

    fallback_splits = [t_min + (t_max - t_min) * (i / word_len) for i in range(1, word_len)]

    if t_max - t_min < 0.04:
        if output_meta is not None:
            output_meta["split_warnings"] = ["tiny_segment"]
            output_meta["split_confidence"] = 0.3
            output_meta["used_neural"] = False
            output_meta["split_engine_used"] = SPLIT_ENGINE_CLASSIC
        return fallback_splits

    eff_engine = normalize_split_engine(engine)
    if eff_engine in (SPLIT_ENGINE_AUTO, SPLIT_ENGINE_TGRID):
        neural_res = _try_neural_split_boundaries(snd, t_min, t_max, word_len, text=text)
        if neural_res is not None:
            splits = neural_res["inner_splits"]
            confidence = float(neural_res["confidence"])
            warnings: List[str] = []
            splits_with_bounds = [t_min] + splits + [t_max]
            for k in range(len(splits_with_bounds) - 1):
                d = splits_with_bounds[k + 1] - splits_with_bounds[k]
                ratio = d / (t_max - t_min)
                if d < 0.04:
                    warnings.append("tiny_segment")
                    confidence = min(confidence, 0.4)
                if word_len == 2 and ratio < 0.15:
                    warnings.append("imbalanced_duration")
                    confidence = min(confidence, 0.5)
                elif word_len > 2 and ratio < (0.3 / word_len):
                    warnings.append("imbalanced_duration")
                    confidence = min(confidence, 0.5)

            if pitch_data is not None:
                p_xs_raw = pitch_data.get("xs")
                p_freqs_raw = pitch_data.get("freqs")
                if p_xs_raw is not None and p_freqs_raw is not None:
                    p_xs = np.asarray(p_xs_raw, dtype=float)
                    p_freqs = np.asarray(p_freqs_raw, dtype=float)
                    n_p = min(len(p_xs), len(p_freqs))
                    if n_p > 0:
                        p_xs = p_xs[:n_p]
                        p_freqs = p_freqs[:n_p]
                        for k in range(len(splits_with_bounds) - 1):
                            c_s, c_e = splits_with_bounds[k], splits_with_bounds[k + 1]
                            lo = int(np.searchsorted(p_xs, c_s, side="left"))
                            hi = int(np.searchsorted(p_xs, c_e, side="right"))
                            seg_freqs = p_freqs[lo:hi]
                            if len(seg_freqs) > 0:
                                active_ratio = float(np.sum(np.isfinite(seg_freqs) & (seg_freqs > 0)) / len(seg_freqs))
                            else:
                                active_ratio = 0.0
                            if active_ratio < 0.30:
                                warnings.append("low_f0_coverage")
                                confidence = min(confidence, 0.5)

            if output_meta is not None:
                output_meta["split_warnings"] = list(set(warnings))
                output_meta["split_confidence"] = confidence
                output_meta["used_neural"] = bool(neural_res["used_neural"])
                output_meta["split_engine_used"] = (
                    SPLIT_ENGINE_TGRID if neural_res["used_neural"] else SPLIT_ENGINE_CLASSIC
                )
            return splits

    if t_max - t_min < 0.1:
        if output_meta is not None:
            output_meta["split_warnings"] = ["tiny_segment"]
            output_meta["split_confidence"] = 0.3
            output_meta["used_neural"] = False
            output_meta["split_engine_used"] = SPLIT_ENGINE_CLASSIC
        return fallback_splits

    try:
        part = snd.extract_part(from_time=t_min, to_time=t_max)
        intensity = part.to_intensity(time_step=0.01)
        vals = intensity.values[0]
        xs = intensity.xs() + t_min

        window = np.ones(5) / 5.0
        if len(vals) < 5:
            if output_meta is not None:
                output_meta["split_warnings"] = ["fallback_equal_split", "no_clear_valley"]
                output_meta["split_confidence"] = 0.3
                output_meta["used_neural"] = False
                output_meta["split_engine_used"] = SPLIT_ENGINE_CLASSIC
            return fallback_splits
        smoothed = np.convolve(vals, window, mode="same")

        import scipy.signal
        valleys, _ = scipy.signal.find_peaks(-smoothed, distance=8)

        if len(smoothed) > 0:
            max_val = np.max(smoothed)
            valleys = [v for v in valleys if max_val - smoothed[v] >= 2.0]

        candidates = [float(xs[v]) for v in valleys]

        best_combination = None
        best_cost = float("inf")

        if len(candidates) > 15:
            def local_candidate_score(c):
                dists = [abs(c - (t_min + (t_max - t_min) * (i / word_len))) for i in range(1, word_len)]
                min_dist = min(dists)
                idx = _nearest_index_sorted(xs, c)
                energy = smoothed[idx]
                return energy + 50.0 * (min_dist / (t_max - t_min))

            candidates = sorted(candidates, key=local_candidate_score)[:15]
            candidates.sort()

        p_xs_arr = None
        p_freqs_arr = None
        if pitch_data is not None:
            tmp_xs, tmp_freqs = _normalize_pitch_arrays(
                pitch_data.get("xs"),
                pitch_data.get("freqs"),
            )
            if len(tmp_xs) > 0:
                p_xs_arr = tmp_xs
                p_freqs_arr = tmp_freqs

        candidate_energy_costs = []
        candidate_pitch_penalties = []
        for c in candidates:
            idx = _nearest_index_sorted(xs, c)
            candidate_energy_costs.append(float(smoothed[idx]))
            pitch_penalty = 0.0
            if p_xs_arr is not None:
                p_idx = _nearest_index_sorted(p_xs_arr, c)
                if abs(p_xs_arr[p_idx] - c) < 0.015 and p_freqs_arr[p_idx] > 0:
                    pitch_penalty = 15.0
            candidate_pitch_penalties.append(pitch_penalty)

        duration = t_max - t_min
        t_refs = [t_min + duration * ((i + 1) / word_len) for i in range(n_splits)]

        for combo_indices in itertools.combinations(range(len(candidates)), n_splits):
            combo = [candidates[c_idx] for c_idx in combo_indices]
            cost = 0.0

            splits_with_bounds = [t_min] + combo + [t_max]
            segment_dur_penalty = 0.0
            for k in range(len(splits_with_bounds) - 1):
                d = splits_with_bounds[k + 1] - splits_with_bounds[k]
                ratio = d / duration
                if d < 0.08:
                    segment_dur_penalty += 10000.0
                elif ratio < (0.4 / word_len):
                    segment_dur_penalty += 500.0
                elif ratio < (0.5 / word_len):
                    segment_dur_penalty += 100.0

            cost += segment_dur_penalty

            for i, c_idx in enumerate(combo_indices):
                s = candidates[c_idx]
                dist_cost = 100.0 * ((s - t_refs[i]) / duration) ** 2
                cost += dist_cost
                cost += candidate_energy_costs[c_idx]
                if candidate_pitch_penalties[c_idx]:
                    cost += candidate_pitch_penalties[c_idx]

            if cost < best_cost:
                best_cost = cost
                best_combination = combo

        warnings = []
        confidence = 1.0

        if best_combination is None or best_cost >= 5000.0:
            splits = fallback_splits
            warnings.append("fallback_equal_split")
            warnings.append("no_clear_valley")
            confidence = 0.3
        else:
            splits = best_combination
            splits_with_bounds = [t_min] + splits + [t_max]
            for k in range(len(splits_with_bounds) - 1):
                d = splits_with_bounds[k + 1] - splits_with_bounds[k]
                ratio = d / duration
                if d < 0.08:
                    warnings.append("tiny_segment")
                    confidence = min(confidence, 0.4)
                if word_len == 2 and ratio < 0.20:
                    warnings.append("imbalanced_duration")
                    confidence = min(confidence, 0.5)
                elif word_len > 2 and ratio < (0.4 / word_len):
                    warnings.append("imbalanced_duration")
                    confidence = min(confidence, 0.5)

            if p_xs_arr is not None:
                for k in range(len(splits_with_bounds) - 1):
                    c_s, c_e = splits_with_bounds[k], splits_with_bounds[k + 1]
                    lo = int(np.searchsorted(p_xs_arr, c_s, side="left"))
                    hi = int(np.searchsorted(p_xs_arr, c_e, side="right"))
                    seg_freqs = p_freqs_arr[lo:hi]
                    if len(seg_freqs) > 0:
                        active_ratio = np.sum(seg_freqs > 0) / len(seg_freqs)
                    else:
                        active_ratio = 0.0
                    if active_ratio < 0.30:
                        warnings.append("low_f0_coverage")
                        confidence = min(confidence, 0.5)

        if output_meta is not None:
            output_meta["split_warnings"] = list(set(warnings))
            output_meta["split_confidence"] = confidence
            output_meta["used_neural"] = False
            output_meta["split_engine_used"] = SPLIT_ENGINE_CLASSIC

        return splits
    except Exception:
        if output_meta is not None:
            output_meta["split_warnings"] = ["fallback_equal_split"]
            output_meta["split_confidence"] = 0.1
            output_meta["used_neural"] = False
            output_meta["split_engine_used"] = SPLIT_ENGINE_CLASSIC
        return fallback_splits


def auto_split_to_chars_bounds(
    snd: parselmouth.Sound,
    mic_s: float,
    mic_e: float,
    inner_splits: Optional[List[float]],
    label_len: int,
    params: Optional[Dict[str, float]] = None,
    pitch_data: Union[Dict[str, Any], Tuple[np.ndarray, np.ndarray], parselmouth.Pitch] = None,
    text: Optional[str] = None,
    engine: str = SPLIT_ENGINE_AUTO,
) -> List[List[float]]:
    from .pitch_formant_unified import extract_f0

    params = params or {}
    valid_inner = [s for s in (inner_splits or []) if mic_s < s < mic_e]
    splits = [mic_s] + valid_inner + [mic_e]
    if len(splits) != label_len + 1:
        if label_len > 1 and (inner_splits is None or len(valid_inner) == 0):
            computed = auto_split_inner_word(
                snd,
                mic_s,
                mic_e,
                label_len,
                pitch_data=pitch_data if isinstance(pitch_data, dict) else None,
                text=text,
                engine=engine,
            )
            splits = [mic_s] + [s for s in computed if mic_s < s < mic_e] + [mic_e]
        if len(splits) != label_len + 1:
            splits = np.linspace(mic_s, mic_e, label_len + 1).tolist()

    cached_xs = None
    cached_freqs = None
    if pitch_data is not None:
        try:
            if isinstance(pitch_data, dict):
                cached_xs = np.asarray(pitch_data["xs"], dtype=float)
                cached_freqs = np.asarray(pitch_data["freqs"], dtype=float)
            elif isinstance(pitch_data, tuple) and len(pitch_data) == 2:
                cached_xs = np.asarray(pitch_data[0], dtype=float)
                cached_freqs = np.asarray(pitch_data[1], dtype=float)
            elif hasattr(pitch_data, "xs"):
                cached_xs = np.asarray(pitch_data.xs(), dtype=float)
                cached_freqs = np.asarray(pitch_data.selected_array["frequency"], dtype=float)
                cached_freqs = np.where(np.isnan(cached_freqs) | (cached_freqs <= 0), 0.0, cached_freqs)
        except Exception:
            cached_xs = None
            cached_freqs = None

    chars_bounds = []
    for i in range(len(splits) - 1):
        c_s, c_e = splits[i], splits[i + 1]
        try:
            if c_e - c_s > 0.01:
                if cached_xs is not None and cached_freqs is not None and len(cached_xs) > 0:
                    valid_xs = _slice_voiced_pitch_xs(cached_xs, cached_freqs, c_s, c_e)
                    if len(valid_xs) >= 2:
                        v_start, v_end = float(valid_xs[0]), float(valid_xs[-1])
                        chars_bounds.append([v_start, v_end])
                    else:
                        chars_bounds.append([c_s, c_e])
                else:
                    c_snd = snd.extract_part(from_time=c_s, to_time=c_e)
                    c_pitch_data = extract_f0(c_snd, params)
                    p_xs = c_pitch_data["xs"] + c_s
                    p_freqs = c_pitch_data["freqs"]
                    valid_idx = np.where(p_freqs > 0)[0]
                    if len(valid_idx) >= 2:
                        v_start, v_end = float(p_xs[valid_idx[0]]), float(p_xs[valid_idx[-1]])
                        chars_bounds.append([v_start, v_end])
                    else:
                        chars_bounds.append([c_s, c_e])
            else:
                chars_bounds.append([c_s, c_e])
        except Exception:
            chars_bounds.append([c_s, c_e])
    return chars_bounds


def find_minimum_intensity_valley(
    snd: parselmouth.Sound,
    t_ref: float,
    search_window: float = 0.08,
) -> float:
    """
    Search in a local window [t_ref - search_window, t_ref + search_window]
    for the exact point of minimum intensity (lowest volume).
    """
    dur = snd.get_total_duration()
    t_min = max(0.0, t_ref - search_window)
    t_max = min(dur, t_ref + search_window)
    if t_max <= t_min:
        return t_ref
    try:
        part = snd.extract_part(from_time=t_min, to_time=t_max)
        intensity = part.to_intensity(time_step=0.005)
        vals = intensity.values[0]
        xs = intensity.xs() + t_min
        if len(vals) > 0:
            min_idx = np.argmin(vals)
            return float(xs[min_idx])
    except Exception:
        pass
    return t_ref


def snap_boundary_acoustic(
    snd: parselmouth.Sound,
    target_time: float,
    min_time: float,
    max_time: float,
    *,
    max_snap_sec: float = 0.08,
    engine: str = SPLIT_ENGINE_AUTO,
) -> float:
    """
    交互式声学边界吸附接口：
    - 优先通过 TGrid-AcouSeg 2.0 在 ±max_snap_sec 内吸附至最近真实声学边界（带 ±0.70s 上下文窗口）；
    - 动态库不可用、异常或 `engine == 'classic'` 时无缝回退 `find_minimum_intensity_valley`。
    """
    snd_xmin, snd_xmax = _sound_time_bounds(snd)
    lo = max(snd_xmin, float(min_time))
    hi = min(snd_xmax, float(max_time))
    t_target = float(target_time)
    if hi <= lo:
        return t_target
    t_target = min(max(t_target, lo), hi)
    eff_max_snap = max(0.005, float(max_snap_sec))

    eff_engine = normalize_split_engine(engine)
    if eff_engine in (SPLIT_ENGINE_AUTO, SPLIT_ENGINE_TGRID) and is_neural_segmentation_available():
        bridge = _get_tg_bridge()
        snap_fn = getattr(bridge, "snap_boundary_to_acoustic_edge_seg_v2", None) if bridge is not None else None
        if callable(snap_fn):
            try:
                win_lo = max(lo, t_target - eff_max_snap)
                win_hi = min(hi, t_target + eff_max_snap)
                pcm, sr, pad_start, _pad_end = _extract_padded_window_f32(
                    snd, win_lo, win_hi, pad_sec=SEG_CONTEXT_PAD_SEC
                )
                if len(pcm) > 0 and sr >= 4000:
                    window_dur = len(pcm) / float(sr)
                    local_target = min(max(0.0, t_target - pad_start), window_dur)
                    local_lo = min(max(0.0, lo - pad_start), window_dur)
                    local_hi = min(max(local_lo, hi - pad_start), window_dur)
                    res = snap_fn(
                        pcm,
                        sr,
                        target_time=local_target,
                        min_time=local_lo,
                        max_time=local_hi,
                        max_snap_sec=eff_max_snap,
                    )
                    if isinstance(res, dict) and res.get("ok"):
                        snapped_local = res.get("snappedTime")
                        if snapped_local is not None:
                            snapped = float(snapped_local) + pad_start
                            if np.isfinite(snapped) and abs(snapped - t_target) <= eff_max_snap + 1e-4:
                                return float(min(max(snapped, lo), hi))
            except Exception:
                pass

    snapped_classic = find_minimum_intensity_valley(snd, t_target, search_window=eff_max_snap)
    return float(min(max(snapped_classic, lo), hi))


def refine_segment_inner_splits(
    snd: parselmouth.Sound,
    start_time: float,
    end_time: float,
    label: str,
    *,
    engine: str = SPLIT_ENGINE_AUTO,
    pitch_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    面向段落编辑器的整段字界精修便捷接口。
    返回 `{"chars_bounds": List[List[float]], "inner_splits": List[float], "confidence": float, "used_neural": bool}`。
    """
    snd_xmin, snd_xmax = _sound_time_bounds(snd)
    s = max(snd_xmin, min(snd_xmax, float(start_time)))
    e = max(snd_xmin, min(snd_xmax, float(end_time)))
    if e <= s:
        return {
            "chars_bounds": [],
            "inner_splits": [],
            "confidence": 0.0,
            "used_neural": False,
        }

    syls = split_into_syllables(label or "")
    n_chars = len(syls)
    if n_chars <= 1:
        return {
            "chars_bounds": [[s, e]],
            "inner_splits": [],
            "confidence": 1.0,
            "used_neural": False,
        }

    meta: Dict[str, Any] = {}
    inner_splits = auto_split_inner_word(
        snd,
        s,
        e,
        n_chars,
        pitch_data=pitch_data,
        output_meta=meta,
        text=label,
        engine=engine,
    )
    clean_inner = sorted(float(t) for t in inner_splits if s < float(t) < e)
    bounds = [s] + clean_inner + [e]
    if len(bounds) != n_chars + 1:
        bounds = [float(x) for x in np.linspace(s, e, n_chars + 1).tolist()]
        clean_inner = bounds[1:-1]
    chars_bounds = [[float(bounds[i]), float(bounds[i + 1])] for i in range(len(bounds) - 1)]

    return {
        "chars_bounds": chars_bounds,
        "inner_splits": clean_inner,
        "confidence": float(meta.get("split_confidence", 1.0)),
        "used_neural": bool(meta.get("used_neural", False)),
    }


def _normalize_locked_chars_bounds(
    ref_chars_bounds: List[List[float]],
    ms: float,
    duration: float,
) -> List[List[float]]:
    locked_bounds = []
    for bound in ref_chars_bounds or []:
        if not bound or len(bound) < 2:
            continue
        try:
            start = max(0.0, min(duration, float(bound[0]) - ms))
            end = max(0.0, min(duration, float(bound[1]) - ms))
        except (TypeError, ValueError):
            continue
        if end > start:
            locked_bounds.append([start, end])
    locked_bounds.sort(key=lambda value: (value[0], value[1]))
    return locked_bounds


__all__ = [
    "VOP_BUFFER_SEC",
    "VOP_WIN_LEN_SEC",
    "VOP_HOP_LEN_SEC",
    "VAD_TIME_STEP",
    "VAD_MIN_DURATION",
    "VAD_CLEAR_GAP_THRESHOLD",
    "VAD_ENGINE_AUTO",
    "VAD_ENGINE_TGRID",
    "VAD_ENGINE_CLASSIC",
    "SPLIT_ENGINE_AUTO",
    "SPLIT_ENGINE_TGRID",
    "SPLIT_ENGINE_CLASSIC",
    "SEG_CONTEXT_PAD_SEC",
    "SEG_MAX_DURATION_SEC",
    "normalize_vad_engine",
    "normalize_split_engine",
    "is_neural_segmentation_available",
    "detect_vowel_onset",
    "_merge_vad_segments",
    "_estimate_adaptive_intra_word_gap",
    "_fit_vad_segments_to_expected_count",
    "macroscopic_vad",
    "core_microscopic_vowel_nucleus",
    "recalculate_bounds_fast",
    "check_audio_segments",
    "auto_split_inner_word",
    "auto_split_to_chars_bounds",
    "find_minimum_intensity_valley",
    "snap_boundary_acoustic",
    "refine_segment_inner_splits",
    "_normalize_locked_chars_bounds",
]
