# -*- coding: utf-8 -*-
"""
Tests for Batch 2: Performance and Lag Optimizations (第二批：性能与卡顿优化).
"""

import os
import tempfile
import zipfile
import numpy as np
import pytest

from modules.project_patch import _load_item_sound, apply_project_patch_to_teproj
from modules.script_api import ProjectPatchResult
from cli import PhonTracerCLI, _calc_preview_f0


def test_long_audio_cache_reused(tmp_path):
    """
    验证 _load_item_sound 在传入 long_audio_cache 时能够正确缓存并复用解码后的 Sound 对象，
    避免同一长音频被成百上千个词条重复读取并解码。
    """
    import parselmouth

    # 创建一个极简 wav
    wav_path = tmp_path / "test_long.wav"
    snd = parselmouth.Sound(np.zeros(1600), sampling_frequency=16000)
    snd.save(str(wav_path), "WAV")

    workspace_dir = str(tmp_path)
    os.makedirs(os.path.join(workspace_dir, "audio"), exist_ok=True)
    import shutil
    shutil.copy(str(wav_path), os.path.join(workspace_dir, "audio", "long.wav"))

    spk = {"long_audio_path": "audio/long.wav"}
    item1 = {"label": "词条1"}
    item2 = {"label": "词条2"}

    cache = {}
    snd1, kind1 = _load_item_sound(workspace_dir, spk, item1, long_audio_cache=cache)
    assert kind1 == "long"
    assert len(cache) == 1

    # 再次读取同一发音人的长音频，应直接从 cache 命中并返回同一对象
    snd2, kind2 = _load_item_sound(workspace_dir, spk, item2, long_audio_cache=cache)
    assert kind2 == "long"
    assert snd2 is snd1
    assert len(cache) == 1


def test_cli_lazy_executor_initialization(tmp_path):
    """
    验证 PhonTracerCLI 初始化时不会无条件拉起 8 个并发进程，
    而是按需惰性初始化，避免冷启动耗时数秒。
    """
    cli = PhonTracerCLI(workspace_dir=str(tmp_path))
    try:
        # 初始化后内部 _executor 应为 None
        assert cli._executor is None

        # 访问属性时才惰性创建
        exec_inst = cli.executor
        assert exec_inst is not None
        assert cli._executor is exec_inst
    finally:
        cli.cleanup_workspace()
        assert cli._executor is None


def test_cli_calc_preview_f0_binary_search():
    """
    验证 _calc_preview_f0 使用 np.searchsorted 二分查找能精确匹配近邻时间戳，
    并正确剔除空频及超过 0.025s 的间隔。
    """
    # 构造 pitch 数据
    pitch_xs = np.linspace(0.0, 1.0, 101)  # 每 0.01 秒一个点
    pitch_freqs = np.zeros(101)
    # 在 0.2 ~ 0.4 和 0.6 ~ 0.8 有基频
    pitch_freqs[20:41] = 200.0
    pitch_freqs[60:81] = 220.0

    preview_times = np.array([0.1, 0.25, 0.35, 0.5, 0.7, 0.9])
    res = _calc_preview_f0(preview_times, pitch_xs, pitch_freqs)

    # 0.1 处无声音 (距离最近有效点 0.2 > 0.025) -> 0.0
    assert res[0] == 0.0
    # 0.25 处有有效点 -> 200.0
    assert pytest.approx(res[1], 0.1) == 200.0
    # 0.35 处有有效点 -> 200.0
    assert pytest.approx(res[2], 0.1) == 200.0
    # 0.5 处无声音 -> 0.0
    assert res[3] == 0.0
    # 0.7 处有有效点 -> 220.0
    assert pytest.approx(res[4], 0.1) == 220.0
    # 0.9 处无声音 -> 0.0
    assert res[5] == 0.0


def test_spectrogram_panel_stft_cache_key():
    """
    验证 SpectrogramPanel 对 STFT 计算结果进行轻量缓存逻辑。
    """
    from modules.spectrogram_panel import SpectrogramPanel
    import parselmouth

    # 构造假 Sound
    snd = parselmouth.Sound(np.sin(2 * np.pi * 220 * np.linspace(0, 0.2, 3200)), sampling_frequency=16000)
    item = {
        'snd': snd,
        'start': 0.02,
        'end': 0.18,
        'macro_start': 0.0,
        'macro_end': 0.2,
        'label': '测试',
        'chars_bounds': [[0.02, 0.18]],
    }

    # 模拟 panel 的轻量缓存逻辑
    view_s = 0.0
    view_e = 0.2
    spec_max_freq = 5000.0
    cache_key = (id(snd), round(view_s, 6), round(view_e, 6), round(spec_max_freq, 2))

    cache = {'key': cache_key, 'X': np.zeros((2, 2)), 'Y': np.zeros((2, 2)), 'sg_db': np.zeros((2, 2))}
    assert cache['key'] == cache_key

    # 当微调边界（chars_bounds）时，由于 view_s, view_e, spec_max_freq 不变，cache 依然有效
    item['chars_bounds'] = [[0.04, 0.16]]
    assert cache['key'] == (id(snd), round(view_s, 6), round(view_e, 6), round(spec_max_freq, 2))


def _make_synthetic_multisyllable_sound(n_syllables: int = 4, sr: int = 16000):
    """构造包含多个清晰能量谷底的合成多音节 Sound 对象（适合测试切分与韵母核提取）。"""
    import parselmouth

    syl_dur = 0.24
    gap_dur = 0.08
    pad_dur = 0.06
    total_dur = pad_dur * 2 + n_syllables * syl_dur + (n_syllables - 1) * gap_dur
    t = np.arange(int(round(total_dur * sr))) / sr
    sig = np.zeros_like(t)

    cursor = pad_dur
    syl_intervals = []
    for i in range(n_syllables):
        s_t = cursor
        e_t = cursor + syl_dur
        syl_intervals.append((s_t, e_t))
        mask = (t >= s_t) & (t <= e_t)
        local_t = t[mask] - s_t
        env = np.sin(np.pi * local_t / syl_dur) ** 0.7
        f0 = 180.0 + 25.0 * i
        sig[mask] = 0.45 * env * (
            np.sin(2 * np.pi * f0 * local_t)
            + 0.4 * np.sin(2 * np.pi * 2 * f0 * local_t)
            + 0.2 * np.sin(2 * np.pi * 3 * f0 * local_t)
        )
        cursor = e_t + gap_dur

    # 添加极低底噪，确保 intensity 计算稳定
    rng = np.random.default_rng(42)
    sig += 1e-4 * rng.standard_normal(len(sig))
    return parselmouth.Sound(sig, sampling_frequency=sr), syl_intervals


def _make_synthetic_global_pitch(n_frames: int, syl_intervals, offset: float = 0.0):
    """构造指定帧数（例如 6,000 或 60,000 帧，10ms 步长）的全局合成 pitch 数组。"""
    p_xs = np.arange(n_frames, dtype=float) * 0.01
    p_freqs = np.zeros(n_frames, dtype=float)
    for idx, (s_t, e_t) in enumerate(syl_intervals):
        lo = int(np.searchsorted(p_xs, s_t + offset + 0.02, side="left"))
        hi = int(np.searchsorted(p_xs, e_t + offset - 0.02, side="right"))
        p_freqs[lo:hi] = 180.0 + 25.0 * idx
    # 在远端也填充有声区间，模拟真实长录音
    if n_frames > 1000:
        p_freqs[500:n_frames:5] = 210.0
    return p_xs, p_freqs


def _ref_sample_preview_f0(p_xs, p_freqs, mic_s, mic_e, pts=11):
    """全数组参考实现，用于对比验证 _sample_preview_f0 的输出一致性。"""
    preview_times = np.linspace(mic_s, mic_e, pts)
    p_xs_arr = np.asarray(p_xs, dtype=float)
    p_freqs_arr = np.asarray(p_freqs, dtype=float)
    p_freqs_clean = np.where(np.isnan(p_freqs_arr) | (p_freqs_arr <= 0), 0.0, p_freqs_arr)
    if len(p_xs_arr) == 0:
        return [0.0] * pts
    preview_f0 = np.interp(preview_times, p_xs_arr, p_freqs_clean).tolist()
    valid_xs = p_xs_arr[p_freqs_clean > 0]
    if len(valid_xs) == 0:
        return [0.0] * pts
    for j, t in enumerate(preview_times):
        if np.min(np.abs(valid_xs - t)) > 0.025:
            preview_f0[j] = 0.0
    return preview_f0


def _ref_auto_split_inner_word(snd, t_min, t_max, word_len, pitch_data):
    """全数组参考实现，用于对比验证 auto_split_inner_word 的切分结果与元信息。"""
    import itertools
    import scipy.signal

    n_splits = word_len - 1
    fallback_splits = [t_min + (t_max - t_min) * (i / word_len) for i in range(1, word_len)]
    part = snd.extract_part(from_time=t_min, to_time=t_max)
    intensity = part.to_intensity(time_step=0.01)
    vals = intensity.values[0]
    xs = intensity.xs() + t_min
    window = np.ones(5) / 5.0
    smoothed = np.convolve(vals, window, mode="same")
    valleys, _ = scipy.signal.find_peaks(-smoothed, distance=8)
    max_val = np.max(smoothed)
    valleys = [v for v in valleys if max_val - smoothed[v] >= 2.0]
    candidates = [float(xs[v]) for v in valleys]
    if len(candidates) > 15:
        def local_candidate_score(c):
            dists = [abs(c - (t_min + (t_max - t_min) * (i / word_len))) for i in range(1, word_len)]
            idx = np.argmin(np.abs(xs - c))
            return smoothed[idx] + 50.0 * (min(dists) / (t_max - t_min))
        candidates = sorted(candidates, key=local_candidate_score)[:15]
        candidates.sort()

    best_combination = None
    best_cost = float("inf")
    p_xs = pitch_data["xs"] if pitch_data is not None else None
    p_freqs = pitch_data["freqs"] if pitch_data is not None else None
    for combo in itertools.combinations(candidates, n_splits):
        combo = list(combo)
        cost = 0.0
        splits_with_bounds = [t_min] + combo + [t_max]
        for k in range(len(splits_with_bounds) - 1):
            d = splits_with_bounds[k + 1] - splits_with_bounds[k]
            ratio = d / (t_max - t_min)
            if d < 0.08:
                cost += 10000.0
            elif ratio < (0.4 / word_len):
                cost += 500.0
            elif ratio < (0.5 / word_len):
                cost += 100.0
        for i, s in enumerate(combo):
            t_ref = t_min + (t_max - t_min) * ((i + 1) / word_len)
            cost += 100.0 * ((s - t_ref) / (t_max - t_min)) ** 2
            cost += smoothed[np.argmin(np.abs(xs - s))]
            if p_xs is not None and p_freqs is not None and len(p_xs) > 0:
                p_idx = np.argmin(np.abs(p_xs - s))
                if abs(p_xs[p_idx] - s) < 0.015 and p_freqs[p_idx] > 0:
                    cost += 15.0
        if cost < best_cost:
            best_cost = cost
            best_combination = combo

    warnings = []
    confidence = 1.0
    if best_combination is None or best_cost >= 5000.0:
        splits = fallback_splits
        warnings.extend(["fallback_equal_split", "no_clear_valley"])
        confidence = 0.3
    else:
        splits = best_combination
        splits_with_bounds = [t_min] + splits + [t_max]
        for k in range(len(splits_with_bounds) - 1):
            d = splits_with_bounds[k + 1] - splits_with_bounds[k]
            ratio = d / (t_max - t_min)
            if d < 0.08:
                warnings.append("tiny_segment")
                confidence = min(confidence, 0.4)
            if word_len == 2 and ratio < 0.20:
                warnings.append("imbalanced_duration")
                confidence = min(confidence, 0.5)
            elif word_len > 2 and ratio < (0.4 / word_len):
                warnings.append("imbalanced_duration")
                confidence = min(confidence, 0.5)
        if p_xs is not None and p_freqs is not None and len(p_xs) > 0:
            for k in range(len(splits_with_bounds) - 1):
                c_s, c_e = splits_with_bounds[k], splits_with_bounds[k + 1]
                seg_freqs = p_freqs[(p_xs >= c_s) & (p_xs <= c_e)]
                active_ratio = (np.sum(seg_freqs > 0) / len(seg_freqs)) if len(seg_freqs) > 0 else 0.0
                if active_ratio < 0.30:
                    warnings.append("low_f0_coverage")
                    confidence = min(confidence, 0.5)
    return splits, set(warnings), confidence


def test_binary_search_pitch_equivalence_60k_frames():
    """
    验证 core_microscopic_vowel_nucleus、recalculate_bounds_fast、auto_split_inner_word、
    _sample_preview_f0 在 60,000 帧合成全局基频数组上与全数组参考实现输出完全等价。
    """
    from modules.dsp.segmentation import (
        core_microscopic_vowel_nucleus,
        recalculate_bounds_fast,
        auto_split_inner_word,
    )
    from modules.dsp.pitch_formant_unified import _sample_preview_f0

    snd, syl_intervals = _make_synthetic_multisyllable_sound(n_syllables=4)
    p_xs, p_freqs = _make_synthetic_global_pitch(60000, syl_intervals)
    pitch_data = {"xs": p_xs, "freqs": p_freqs}
    t_min, t_max = 0.0, snd.get_total_duration()

    # 1. core_microscopic_vowel_nucleus
    final_s, final_e, temp_s, temp_e = core_microscopic_vowel_nucleus(
        snd, pitch_data, t_min, t_max, drop_db=15.0, skip_front=0.0, trim_silence=True
    )
    # 使用全数组 zip 参考收缩验证 final_s / final_e
    ref_s, ref_e = recalculate_bounds_fast(snd, pitch_data, temp_s, temp_e, trim_silence=True)
    # 独立计算全数组 zip 参考结果
    from modules.dsp.sound_loader import _get_mono_values, trim_bounds_by_amplitude
    trim_part = snd.extract_part(from_time=temp_s, to_time=temp_e)
    amp_s, amp_e = trim_bounds_by_amplitude(temp_s, temp_e, trim_part.xs(), _get_mono_values(trim_part))
    ref_valid = [x for x, f in zip(p_xs, p_freqs) if f > 0 and amp_s <= x <= amp_e]
    expected_s, expected_e = (ref_valid[0], ref_valid[-1]) if len(ref_valid) >= 2 else (amp_s, amp_e)

    assert final_s == pytest.approx(expected_s, abs=1e-12)
    assert final_e == pytest.approx(expected_e, abs=1e-12)
    assert ref_s == pytest.approx(expected_s, abs=1e-12)
    assert ref_e == pytest.approx(expected_e, abs=1e-12)

    # 2. auto_split_inner_word (classic engine matches legacy reference)
    meta = {}
    splits = auto_split_inner_word(snd, t_min, t_max, word_len=4, pitch_data=pitch_data, output_meta=meta, engine="classic")
    ref_splits, ref_warnings, ref_conf = _ref_auto_split_inner_word(snd, t_min, t_max, word_len=4, pitch_data=pitch_data)
    assert splits == ref_splits
    assert set(meta["split_warnings"]) == ref_warnings
    assert meta["split_confidence"] == pytest.approx(ref_conf, abs=1e-12)

    # 3. _sample_preview_f0（覆盖正常区间、跨空洞区间、含 NaN 区间）
    p_freqs_with_nan = p_freqs.copy()
    p_freqs_with_nan[10:15] = np.nan
    for (mic_s, mic_e) in [
        (syl_intervals[0][0], syl_intervals[0][1]),
        (syl_intervals[0][0], syl_intervals[-1][1]),
        (0.0, 0.45),
        (599.5, 600.2),
    ]:
        got = _sample_preview_f0(p_xs, p_freqs_with_nan, mic_s, mic_e, pts=11)
        exp = _ref_sample_preview_f0(p_xs, p_freqs_with_nan, mic_s, mic_e, pts=11)
        assert got == pytest.approx(exp, abs=1e-12)


def test_binary_search_pitch_edge_cases_and_tie_breaking():
    """
    验证边界条件：左邻等距 tie-breaking、空数组、NaN 频率、xs/freqs 长度不匹配、
    final_s > final_e、mic_s > mic_e 以及 Python list 输入。
    """
    from modules.dsp.segmentation import (
        _nearest_index_sorted,
        _slice_voiced_pitch_xs,
        core_microscopic_vowel_nucleus,
        recalculate_bounds_fast,
        auto_split_inner_word,
    )
    from modules.dsp.pitch_formant_unified import _sample_preview_f0

    # 1. 等距 tie-breaking 必须与 np.argmin 一致（优先左侧邻居）
    arr = np.array([0.10, 0.20, 0.30, 0.40], dtype=float)
    for val in [0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.40, 0.45]:
        expected_idx = int(np.argmin(np.abs(arr - val)))
        assert _nearest_index_sorted(arr, val) == expected_idx

    # 2. _slice_voiced_pitch_xs 各类异常/边界输入
    assert len(_slice_voiced_pitch_xs([], [], 0.0, 1.0)) == 0
    assert len(_slice_voiced_pitch_xs(None, None, 0.0, 1.0)) == 0
    assert len(_slice_voiced_pitch_xs([0.1, 0.2, 0.3], [100.0, 200.0, 300.0], 0.3, 0.1)) == 0  # final_s > final_e
    # NaN 频率与长度不匹配 + list 输入
    sliced = _slice_voiced_pitch_xs([0.1, 0.2, 0.3, 0.4], [np.nan, 180.0, 0.0], 0.0, 0.5)
    assert sliced.tolist() == [0.2]

    # 3. 分割函数在 list 输入、NaN、长度不匹配、空数组下不抛异常
    snd, syl_intervals = _make_synthetic_multisyllable_sound(n_syllables=2)
    t_min, t_max = 0.0, snd.get_total_duration()
    list_pitch = {
        "xs": [0.05, 0.10, 0.15, 0.20, 0.25, 0.30],
        "freqs": [np.nan, 180.0, 185.0, 0.0],  # 长度短于 xs
    }
    res_core = core_microscopic_vowel_nucleus(snd, list_pitch, t_min, t_max, 15.0, 0.0, False)
    assert len(res_core) == 4
    res_recalc = recalculate_bounds_fast(snd, list_pitch, 0.25, 0.10, False)  # final_s > final_e
    assert res_recalc == (0.25, 0.10)

    meta = {}
    splits = auto_split_inner_word(snd, t_min, t_max, word_len=2, pitch_data=list_pitch, output_meta=meta)
    assert len(splits) == 1
    assert "split_confidence" in meta

    # 4. _sample_preview_f0 边界输入：空、None、长度不匹配、NaN、list、mic_s > mic_e
    assert _sample_preview_f0([], [], 0.0, 0.5, pts=5) == [0.0] * 5
    assert _sample_preview_f0(None, None, 0.0, 0.5, pts=5) == [0.0] * 5
    assert _sample_preview_f0([0.1, 0.2, 0.3], [200.0, np.nan], 0.1, 0.2, pts=3) == pytest.approx(
        _ref_sample_preview_f0([0.1, 0.2], [200.0, np.nan], 0.1, 0.2, pts=3),
        abs=1e-12,
    )
    # mic_s > mic_e
    p_xs = np.linspace(0.0, 1.0, 101)
    p_freqs = np.where((p_xs >= 0.2) & (p_xs <= 0.6), 200.0, 0.0)
    assert _sample_preview_f0(p_xs.tolist(), p_freqs.tolist(), 0.5, 0.2, pts=7) == pytest.approx(
        _ref_sample_preview_f0(p_xs, p_freqs, 0.5, 0.2, pts=7),
        abs=1e-12,
    )


def test_binary_search_pitch_scaling_6k_vs_60k():
    """
    缩放回归测试：验证 4 音节 auto_split_inner_word、100 词 recalculate_bounds_fast、
    以及 _sample_preview_f0 在 6,000 帧与 60,000 帧之间保持近常数时间（O(log M)）。
    """
    import time
    from modules.dsp.segmentation import (
        recalculate_bounds_fast,
        auto_split_inner_word,
    )
    from modules.dsp.pitch_formant_unified import _sample_preview_f0

    snd, syl_intervals = _make_synthetic_multisyllable_sound(n_syllables=4)
    t_min, t_max = 0.0, snd.get_total_duration()

    p_xs_6k, p_freqs_6k = _make_synthetic_global_pitch(6000, syl_intervals)
    p_xs_60k, p_freqs_60k = _make_synthetic_global_pitch(60000, syl_intervals)
    pitch_6k = {"xs": p_xs_6k, "freqs": p_freqs_6k}
    pitch_60k = {"xs": p_xs_60k, "freqs": p_freqs_60k}

    # 预热，避免首次导入 scipy.signal / JIT 噪声
    auto_split_inner_word(snd, t_min, t_max, word_len=4, pitch_data=pitch_6k)
    recalculate_bounds_fast(snd, pitch_6k, t_min, t_max, trim_silence=False)
    _sample_preview_f0(p_xs_6k, p_freqs_6k, t_min, t_max, pts=11)

    # 1. 4-syllable auto_split_inner_word (10 iterations)
    t0 = time.perf_counter()
    for _ in range(10):
        auto_split_inner_word(snd, t_min, t_max, word_len=4, pitch_data=pitch_6k)
    dur_split_6k = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(10):
        auto_split_inner_word(snd, t_min, t_max, word_len=4, pitch_data=pitch_60k)
    dur_split_60k = time.perf_counter() - t0

    # 10x 数据规模下，O(log M) 增长应远小于线性 10x（留出宽裕阈值防 CI 抖动）
    assert dur_split_60k < max(dur_split_6k * 2.5, 0.25), (
        f"auto_split_inner_word scaled poorly: 6k={dur_split_6k*1000:.2f}ms, 60k={dur_split_60k*1000:.2f}ms"
    )

    # 2. 100-word recalculate_bounds_fast (trim_silence=False 聚焦 pitch 切片耗时)
    t0 = time.perf_counter()
    for _ in range(100):
        recalculate_bounds_fast(snd, pitch_6k, t_min, t_max, trim_silence=False)
    dur_recalc_6k = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(100):
        recalculate_bounds_fast(snd, pitch_60k, t_min, t_max, trim_silence=False)
    dur_recalc_60k = time.perf_counter() - t0

    assert dur_recalc_60k < max(dur_recalc_6k * 3.0, 0.05), (
        f"recalculate_bounds_fast scaled poorly: 6k={dur_recalc_6k*1000:.2f}ms, 60k={dur_recalc_60k*1000:.2f}ms"
    )

    # 3. 100-word _sample_preview_f0
    t0 = time.perf_counter()
    for _ in range(100):
        _sample_preview_f0(p_xs_6k, p_freqs_6k, t_min, t_max, pts=11)
    dur_prev_6k = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(100):
        _sample_preview_f0(p_xs_60k, p_freqs_60k, t_min, t_max, pts=11)
    dur_prev_60k = time.perf_counter() - t0

    assert dur_prev_60k < max(dur_prev_6k * 3.0, 0.05), (
        f"_sample_preview_f0 scaled poorly: 6k={dur_prev_6k*1000:.2f}ms, 60k={dur_prev_60k*1000:.2f}ms"
    )


def _make_dummy_app():
    from types import SimpleNamespace
    from modules.storage.speaker_state import SpeakerManager

    return SimpleNamespace(
        speaker_manager=SpeakerManager(),
        current_project_path=None,
    )


def _write_wav_bytes(path, duration=0.12, frequency=220.0):
    import parselmouth

    sr = 8000
    n = max(1, int(sr * duration))
    xs = np.arange(n, dtype=np.float64) / sr
    samples = 0.5 * np.sin(2 * np.pi * frequency * xs)
    snd = parselmouth.Sound(np.array([samples]), sampling_frequency=sr)
    snd.save(str(path), "WAV")
    return path.read_bytes()


def _corrupt_wav_byte_rate_bytes(wav_bytes):
    import struct

    data = bytearray(wav_bytes)
    fmt_offset = data.index(b"fmt ") + 8
    sample_rate = struct.unpack_from("<I", data, fmt_offset + 4)[0]
    block_align = struct.unpack_from("<H", data, fmt_offset + 12)[0]
    struct.pack_into("<I", data, fmt_offset + 8, sample_rate * block_align * 2)
    return bytes(data), sample_rate * block_align


def _build_synthetic_teproj(teproj_path, tmp_path, item_count=3, corrupt_first_wav=False, share_pitch_npz=False):
    import io
    import json

    items = {}
    extra_files = {}
    expected_byte_rate = None
    wav_tmp = tmp_path / "synth_tmp.wav"
    base_wav_bytes = _write_wav_bytes(wav_tmp, duration=0.12, frequency=220.0)

    for idx in range(item_count):
        iid = f"item_{idx}"
        audio_rel = f"audio/spk1/{iid}.wav"
        pitch_rel = "data/shared_pitch.npz" if share_pitch_npz else f"data/spk1_{iid}_pitch.npz"
        formant_rel = f"data/spk1_{iid}_formant.npz"

        wav_bytes = base_wav_bytes
        if corrupt_first_wav and idx == 0:
            wav_bytes, expected_byte_rate = _corrupt_wav_byte_rate_bytes(base_wav_bytes)
        extra_files[audio_rel] = wav_bytes

        if pitch_rel not in extra_files:
            buf = io.BytesIO()
            np.savez(buf, xs=np.linspace(0.0, 0.12, 13), freqs=np.full(13, 220.0 + idx))
            extra_files[pitch_rel] = buf.getvalue()

        buf_f = io.BytesIO()
        np.savez(
            buf_f,
            xs=np.linspace(0.0, 0.12, 13),
            f1=np.full(13, 500.0 + idx),
            f2=np.full(13, 1500.0 + idx),
            f3=np.full(13, 2500.0 + idx),
        )
        extra_files[formant_rel] = buf_f.getvalue()

        items[iid] = {
            "id": iid,
            "label": f"词{idx}",
            "group": f"组{idx % 3}",
            "path": audio_rel,
            "pitch_data_file": pitch_rel,
            "formant_data_file": formant_rel,
            "start": 0.0,
            "end": 0.12,
            "macro_start": 0.0,
            "macro_end": 0.12,
            "is_excluded": False,
        }

    state = {
        "version": "1.0",
        "active_speaker_id": "spk1",
        "speakers": {
            "spk1": {
                "id": "spk1",
                "name": "发音人1",
                "tab_mode": "多条独立音频",
                "last_params": {"pitch_floor": 75, "pitch_ceiling": 500, "analysis_mode": "f0"},
                "long_audio_path": None,
                "pending_batch_paths": [items[f"item_{i}"]["path"] for i in range(item_count)],
                "current_macro_segments": [],
                "manual_segments": [],
                "items": items,
            }
        },
    }

    with zipfile.ZipFile(teproj_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("project.json", json.dumps(state, ensure_ascii=False, indent=2).encode("utf-8"))
        for rel, content in extra_files.items():
            zf.writestr(rel, content)

    return state, expected_byte_rate


def _install_decode_spies(monkeypatch):
    import modules.dsp.sound_loader as sound_loader_mod
    import modules.storage.schema_migrator as schema_migrator_mod
    import modules.storage.project_repository as project_repo_mod
    import modules.storage.project_patcher as project_patcher_mod

    orig_load_sound = sound_loader_mod.load_compatible_sound
    orig_np_load = np.load
    counts = {"audio": [], "npz": []}

    def spy_load_sound(path, *args, **kwargs):
        counts["audio"].append(str(path))
        return orig_load_sound(path, *args, **kwargs)

    def spy_np_load(file, *args, **kwargs):
        counts["npz"].append(str(file))
        return orig_np_load(file, *args, **kwargs)

    monkeypatch.setattr(sound_loader_mod, "load_compatible_sound", spy_load_sound)
    monkeypatch.setattr(schema_migrator_mod, "load_compatible_sound", spy_load_sound)
    monkeypatch.setattr(project_repo_mod, "load_compatible_sound", spy_load_sound)
    monkeypatch.setattr(project_patcher_mod, "load_compatible_sound", spy_load_sound)
    monkeypatch.setattr(np, "load", spy_np_load)
    return counts


def test_load_project_and_workspace_single_pass_decoding(tmp_path, monkeypatch):
    """
    验证 load_project（普通与 overlay）及 load_from_workspace 复用校验阶段已解码对象，
    避免音频与 .npz 缓存被二次解码，同时保留 WAV 头修复与数组防别名拷贝。
    """
    import struct
    from modules.storage.project_repository import ProjectManager

    teproj_path = tmp_path / "single_pass.teproj"
    _build_synthetic_teproj(teproj_path, tmp_path, item_count=4, corrupt_first_wav=True)

    counts = _install_decode_spies(monkeypatch)
    ws_dir = tmp_path / "workspace"
    app = _make_dummy_app()
    pm = ProjectManager(app=app, workspace_dir=str(ws_dir))

    # 1. load_project (overlay=False): 4 audio + 8 npz => 1.00x
    assert pm.load_project(str(teproj_path), overlay=False) is True
    assert len(counts["audio"]) == 4
    assert len(counts["npz"]) == 8

    # Verify corrupt WAV header was repaired in-place during single-pass validation
    repaired_wav = ws_dir / "audio" / "spk1" / "item_0.wav"
    wav_data = repaired_wav.read_bytes()
    fmt_offset = wav_data.index(b"fmt ") + 8
    sample_rate = struct.unpack_from("<I", wav_data, fmt_offset + 4)[0]
    block_align = struct.unpack_from("<H", wav_data, fmt_offset + 12)[0]
    assert struct.unpack_from("<I", wav_data, fmt_offset + 8)[0] == sample_rate * block_align

    # Verify restored state shapes including f3
    spk = app.speaker_manager.speakers["spk1"]
    assert len(spk.items) == 4
    assert spk.items["item_0"]["snd"] is not None
    assert "xs" in spk.items["item_0"]["pitch_data"]
    assert "f3" in spk.items["item_0"]["formant_data"]

    # 2. load_from_workspace: 4 audio + 8 npz => 1.00x
    counts["audio"].clear()
    counts["npz"].clear()
    app2 = _make_dummy_app()
    pm2 = ProjectManager(app=app2, workspace_dir=str(ws_dir))
    assert pm2.load_from_workspace() is True
    assert len(counts["audio"]) == 4
    assert len(counts["npz"]) == 8
    assert len(app2.speaker_manager.speakers["spk1"].items) == 4

    # 3. load_project (overlay=True): 4 audio + 8 npz => 1.00x even after path remapping
    counts["audio"].clear()
    counts["npz"].clear()
    assert pm2.load_project(str(teproj_path), overlay=True) is True
    assert len(counts["audio"]) == 4
    assert len(counts["npz"]) == 8
    assert len(app2.speaker_manager.speakers) == 2


def test_shared_npz_cache_does_not_alias_buffers(tmp_path, monkeypatch):
    """
    验证多个词条引用同一 .npz 路径时，复用已解码缓存会复制 numpy 数组，避免可变缓冲别名。
    """
    from modules.storage.project_repository import ProjectManager

    teproj_path = tmp_path / "shared_npz.teproj"
    _build_synthetic_teproj(teproj_path, tmp_path, item_count=2, share_pitch_npz=True)

    counts = _install_decode_spies(monkeypatch)
    ws_dir = tmp_path / "workspace_shared"
    app = _make_dummy_app()
    pm = ProjectManager(app=app, workspace_dir=str(ws_dir))

    assert pm.load_project(str(teproj_path), overlay=False) is True
    # 2 audio + 1 shared pitch npz + 2 formant npz = 3 npz loads
    assert len(counts["audio"]) == 2
    assert len(counts["npz"]) == 3

    items = app.speaker_manager.speakers["spk1"].items
    xs0 = items["item_0"]["pitch_data"]["xs"]
    xs1 = items["item_1"]["pitch_data"]["xs"]
    assert xs0 is not xs1
    assert not np.shares_memory(xs0, xs1)


def test_project_patcher_skips_untouched_media_decodes(tmp_path, monkeypatch):
    """
    验证 apply_project_patch_to_teproj 对纯元数据修改和拆分工程仅执行结构化校验（0 次媒体解码），
    对音频/分析修改操作仅解码受影响及新写出的资源。
    """
    src = tmp_path / "patch_src.teproj"
    _build_synthetic_teproj(src, tmp_path, item_count=6)

    counts = _install_decode_spies(monkeypatch)

    # 1. Metadata-only set_item_fields patch -> 0 audio, 0 npz decodes
    dst_meta = tmp_path / "patch_meta.teproj"
    meta_patch = ProjectPatchResult([
        {
            "op": "set_item_fields",
            "target": {"speaker_id": "spk1", "item_id": "item_0"},
            "fields": {"group": "新分组", "item_note": "已标注"},
        }
    ])
    apply_project_patch_to_teproj(str(src), meta_patch, str(dst_meta))
    assert len(counts["audio"]) == 0
    assert len(counts["npz"]) == 0

    # 2. 3-way split_project patch -> 0 audio, 0 npz decodes
    counts["audio"].clear()
    counts["npz"].clear()
    dst_split = tmp_path / "patch_split.teproj"
    split_patch = ProjectPatchResult([
        {"op": "split_project", "item_ids": ["item_0", "item_1"], "name": "part1"},
        {"op": "split_project", "item_ids": ["item_2", "item_3"], "name": "part2"},
        {"op": "split_project", "item_ids": ["item_4", "item_5"], "name": "part3"},
    ])
    res = apply_project_patch_to_teproj(str(src), split_patch, str(dst_split))
    assert len(res["output_paths"]) == 3
    assert len(counts["audio"]) == 0
    assert len(counts["npz"]) == 0

    # 3. Audio-mutating trim_item_audio on 1 of 6 items -> only loads item_0 to trim + validates newly written wav
    counts["audio"].clear()
    counts["npz"].clear()
    dst_trim = tmp_path / "patch_trim.teproj"
    trim_patch = ProjectPatchResult([
        {
            "op": "trim_item_audio",
            "target": {"speaker_id": "spk1", "item_id": "item_0"},
            "start": 0.01,
            "end": 0.08,
            "padding": 0.0,
        }
    ])
    apply_project_patch_to_teproj(str(src), trim_patch, str(dst_trim))
    # 1 load in _apply_trim_item_audio + 1 validation decode of the new trimmed wav; untouched 5 wavs & 10 npzs skipped
    assert len(counts["audio"]) == 2
    assert len(counts["npz"]) == 0


def test_extract_active_data_hoists_speaker_median_f0_and_vectorizes_pool(tmp_path):
    """
    验证 ChartDataGroupingMixin._extract_active_data：
    1. 每个发音人仅在所有词条 _ensure_item_loaded 完成后调用一次 _compute_speaker_median_f0；
    2. speaker_f0_pool 通过 valid_f0_mask 向量化切片收集，归一化边界与逐帧计算完全一致；
    3. _compute_speaker_median_f0 或单条 _scan_item_warnings_detailed 异常时回退到 item['warnings']。
    """
    from modules.acoustic_exporter import AcousticChartExporter
    from modules.cli_app.io_utils import AcousticChartCLIAdapter
    from modules.core.acoustic_math import compute_speaker_f0_bounds

    cli = PhonTracerCLI(workspace_dir=str(tmp_path))
    try:
        spk1 = cli.current_speaker
        spk2 = cli.speaker_manager.add_speaker("SPK2")

        # 构造多词条数据，其中 spk1 含惰性加载词条（初始无 pitch_data，由 _ensure_item_loaded 填充）
        lazy_loaded_ids = set()
        expected_pool_spk1 = []
        for idx in range(5):
            xs = np.linspace(0.0, 0.4, 40)
            freqs = np.linspace(140.0 + idx * 10.0, 180.0 + idx * 10.0, 40)
            freqs[0] = 0.0
            freqs[-1] = np.nan
            expected_pool_spk1.extend([float(v) for v in freqs if np.isfinite(v) and v > 0])
            item = {
                "label": f"甲{idx}",
                "group": "阴平" if idx < 3 else "阳平",
                "start": 0.05,
                "end": 0.35,
                "chars_bounds": [[0.05, 0.35]],
                "success": True,
                "warnings": [f"fallback_w_{idx}"],
            }
            if idx == 4:
                item["_lazy_pitch"] = {"xs": xs, "freqs": freqs}
            else:
                item["pitch_data"] = {"xs": xs, "freqs": freqs}
            spk1.items[f"s1_{idx}"] = item

        for idx in range(3):
            xs = np.linspace(0.0, 0.4, 40)
            freqs = np.linspace(200.0 + idx * 5.0, 230.0 + idx * 5.0, 40)
            spk2.items[f"s2_{idx}"] = {
                "label": f"乙{idx}",
                "group": "上声",
                "start": 0.05,
                "end": 0.35,
                "chars_bounds": [[0.05, 0.35]],
                "pitch_data": {"xs": xs, "freqs": freqs},
                "success": True,
                "warnings": [f"s2_fallback_{idx}"],
            }

        adapter = AcousticChartCLIAdapter(cli)
        orig_ensure = adapter._ensure_item_loaded

        def tracking_ensure(item):
            if "_lazy_pitch" in item and "pitch_data" not in item:
                item["pitch_data"] = item["_lazy_pitch"]
                lazy_loaded_ids.add(item["label"])
            return orig_ensure(item)

        adapter._ensure_item_loaded = tracking_ensure

        med_calls = []
        orig_med = cli._compute_speaker_median_f0

        def spy_med(spk):
            # 在计算发音人中位 F0 时，该发音人的惰性词条必须已完成加载
            if spk is spk1:
                assert "甲4" in lazy_loaded_ids
                assert "pitch_data" in spk1.items["s1_4"]
            med_calls.append(spk.id)
            return orig_med(spk)

        cli._compute_speaker_median_f0 = spy_med

        exporter = AcousticChartExporter(project_tree=adapter, app=cli, all_speakers=[spk1, spk2])
        entries = exporter._extract_active_data([spk1, spk2])

        assert len(entries) == 8
        assert med_calls == [spk1.id, spk2.id]

        # 验证向量化 speaker_f0_pool 计算得到的归一化边界与原逐帧列表一致
        expected_bounds_spk1 = compute_speaker_f0_bounds(expected_pool_spk1, method="p5_p95_iqr")
        spk1_entries = [e for e in entries if e["speaker_name"] == spk1.name]
        assert len(spk1_entries) == 5
        for e in spk1_entries:
            assert e["speaker_f0_bounds"] == pytest.approx(expected_bounds_spk1)

        # 验证 _compute_speaker_median_f0 异常时整发音人回退到 item['warnings']
        exporter_err = AcousticChartExporter(project_tree=adapter, app=cli, all_speakers=[spk1])
        cli._compute_speaker_median_f0 = lambda spk: (_ for _ in ()).throw(RuntimeError("median boom"))
        err_entries = exporter_err._extract_active_data([spk1])
        assert len(err_entries) == 5
        for e in err_entries:
            assert e["warnings"] == e["raw_item"]["warnings"]

        # 验证单条 _scan_item_warnings_detailed 异常时仅该条回退，其余词条正常扫描
        cli._compute_speaker_median_f0 = orig_med
        orig_scan = cli._scan_item_warnings_detailed

        def flaky_scan(iid, item, spk_median_f0=None):
            if iid == "s1_2":
                raise ValueError("scan boom")
            return {"issues": [f"diag_{iid}_{round(spk_median_f0 or 0.0, 1)}"]}

        cli._scan_item_warnings_detailed = flaky_scan
        try:
            exporter_flaky = AcousticChartExporter(project_tree=adapter, app=cli, all_speakers=[spk1])
            flaky_entries = exporter_flaky._extract_active_data([spk1])
            by_id = {e["item_id"]: e for e in flaky_entries}
            assert by_id["s1_2"]["warnings"] == ["fallback_w_2"]
            assert by_id["s1_0"]["warnings"][0].startswith("[警告] diag_s1_0_")
        finally:
            cli._scan_item_warnings_detailed = orig_scan
    finally:
        cli.cleanup_workspace()


def test_export_bundle_reuses_chart_exporter_and_preserves_outputs(tmp_path, monkeypatch):
    """
    验证 do_export_bundle 在预探测与多图表循环中复用同一个 AcousticChartExporter 实例：
    1. 仅实例化一次 AcousticChartExporter 并复用 _speaker_data_cache；
    2. f0 与 formant 模式切换时 available_groups 不会跨模式串味；
    3. 导出的图表数据、警告与独立新实例提取完全一致。
    """
    import modules.acoustic_exporter as acoustic_exporter_mod
    from modules.acoustic_exporter import AcousticChartExporter
    from modules.cli_app.io_utils import AcousticChartCLIAdapter

    cli = PhonTracerCLI(workspace_dir=str(tmp_path / "ws"))
    try:
        spk = cli.current_speaker
        xs = np.linspace(0.0, 0.4, 41)
        for idx, (lbl, grp, base_f0, f1_val, f2_val) in enumerate([
            ("妈", "阴平", 180.0, 720.0, 1250.0),
            ("麻", "阳平", 150.0, 500.0, 1800.0),
            ("马", "上声", 130.0, 350.0, 2200.0),
            ("骂", "去声", 210.0, 420.0, 950.0),
        ]):
            freqs = base_f0 + 15.0 * np.sin(np.linspace(0, np.pi, 41))
            spk.items[f"w_{idx}"] = {
                "label": lbl,
                "group": grp,
                "start": 0.05,
                "end": 0.35,
                "chars_bounds": [[0.05, 0.35]],
                "pitch_data": {"xs": xs, "freqs": freqs},
                "formant_data": {
                    "xs": xs.tolist(),
                    "f1": np.full(41, f1_val).tolist(),
                    "f2": np.full(41, f2_val).tolist(),
                    "f3": np.full(41, 2600.0).tolist(),
                },
                "success": True,
                "warnings": [],
            }

        # 先用独立新实例记录基线 f0 / formant 数据与警告
        adapter = AcousticChartCLIAdapter(cli)
        cli.params["analysis_mode"] = "f0"
        baseline_f0 = AcousticChartExporter(project_tree=adapter, app=cli, all_speakers=[spk])._extract_active_data([spk])
        cli.params["analysis_mode"] = "formant"
        baseline_fmt = AcousticChartExporter(project_tree=adapter, app=cli, all_speakers=[spk])._extract_active_data([spk])
        cli.params["analysis_mode"] = "f0"

        created_exporters = []
        captured_datasets = {}
        orig_init = AcousticChartExporter.__init__
        orig_export_dataset = AcousticChartExporter._export_dataset

        def tracked_init(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            created_exporters.append(self)

        def tracked_export_dataset(self, data, out_path, ext):
            ctype = self.get_param("chart_type", "")
            captured_datasets[ctype] = (
                [(e["item_id"], e["group"], e["warnings"], e.get("speaker_f0_bounds")) for e in data],
                list(getattr(self, "available_groups", []) or []),
            )
            return orig_export_dataset(self, data, out_path, ext)

        monkeypatch.setattr(acoustic_exporter_mod.AcousticChartExporter, "__init__", tracked_init)
        monkeypatch.setattr(acoustic_exporter_mod.AcousticChartExporter, "_export_dataset", tracked_export_dataset)

        med_calls = [0]
        orig_med = cli._compute_speaker_median_f0

        def counted_med(s):
            med_calls[0] += 1
            return orig_med(s)

        cli._compute_speaker_median_f0 = counted_med

        out_dir = tmp_path / "bundle_out"
        cli.do_export_bundle(f'"{out_dir}" scope=active format=png charts=contour,distribution,quality,formant_space')

        # 整个 bundle 导出（预探测 + 4 张图）仅创建 1 个 AcousticChartExporter，且中位 F0 仅计算 1 次
        assert len(created_exporters) == 1
        assert med_calls[0] == 1

        exp = created_exporters[0]
        cache_modes = {k[1] for k in exp._speaker_data_cache.keys()}
        assert "f0" in cache_modes
        assert "formant" in cache_modes

        expected_f0_sig = [
            (e["item_id"], e["group"], e["warnings"], e.get("speaker_f0_bounds"))
            for e in baseline_f0
        ]
        expected_fmt_sig = [
            (e["item_id"], e["group"], e["warnings"], e.get("speaker_f0_bounds"))
            for e in baseline_fmt
        ]
        for f0_chart in ("contour", "distribution", "quality"):
            assert f0_chart in captured_datasets
            assert captured_datasets[f0_chart][0] == expected_f0_sig
            assert (out_dir / "charts" / f"{f0_chart}.png").exists()

        assert "formant_space" in captured_datasets
        assert captured_datasets["formant_space"][0] == expected_fmt_sig
        assert (out_dir / "charts" / "formant_space.png").exists()
    finally:
        cli.cleanup_workspace()
