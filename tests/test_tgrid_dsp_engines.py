# -*- coding: utf-8 -*-
"""
第三步 TGrid-VAD 1.0 / TGrid-AcouSeg 2.0 / 声学边界吸附 DSP 管线集成与兜底回归测试。
"""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

try:
    import parselmouth
except ImportError:
    from modules import _parselmouth_fallback as parselmouth

import modules.audio_core as audio_core
import modules.dsp.segmentation as seg_mod
from modules.dsp.pitch_formant_unified import (
    batch_process_worker,
    batch_process_worker_with_textgrid,
    extract_f0,
    long_process_worker,
    process_single_long_word,
)
from modules.storage.project_repository import ACOUSTIC_PARAM_KEYS, ProjectManager


ROOT_DIR = Path(__file__).resolve().parents[1]
EXAMPLE_WAV_F1 = ROOT_DIR / "Example" / "wordlist_tone16" / "女1.wav"


def _make_speech_like_sound(
    duration: float = 3.0,
    sr: int = 16000,
    voiced_spans=None,
    f0: float = 200.0,
) -> parselmouth.Sound:
    """生成带若干清晰语音脉冲段的合成单声道 Sound。"""
    n = int(round(duration * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    rng = np.random.default_rng(42)
    sig = 0.001 * rng.standard_normal(n)
    if voiced_spans is None:
        voiced_spans = [(0.30, 0.80), (1.30, 1.85), (2.30, 2.75)]
    for s, e in voiced_spans:
        i0 = max(0, int(round(s * sr)))
        i1 = min(n, int(round(e * sr)))
        if i1 <= i0:
            continue
        seg_t = t[i0:i1] - s
        env = np.sin(np.pi * np.clip(seg_t / max(1e-6, e - s), 0.0, 1.0)) ** 0.35
        tone = (
            0.55 * np.sin(2.0 * np.pi * f0 * seg_t)
            + 0.25 * np.sin(2.0 * np.pi * 2.0 * f0 * seg_t)
            + 0.12 * np.sin(2.0 * np.pi * 3.0 * f0 * seg_t)
        )
        sig[i0:i1] += 0.6 * env * tone
    return parselmouth.Sound(sig, sampling_frequency=float(sr))


def _make_two_syllable_word_sound(
    total_dur: float = 3.0,
    word_start: float = 1.0,
    split_time: float = 1.38,
    word_end: float = 1.80,
    sr: int = 16000,
) -> parselmouth.Sound:
    """构造带前后上下文缓冲的双音节词合成音频（两音节之间有明显能量低谷）。"""
    spans = [
        (word_start + 0.01, split_time - 0.02),
        (split_time + 0.02, word_end - 0.01),
    ]
    return _make_speech_like_sound(duration=total_dur, sr=sr, voiced_spans=spans, f0=190.0)


def test_engine_constants_normalization_and_audio_core_exports():
    assert audio_core.VAD_ENGINE_AUTO == "auto"
    assert audio_core.VAD_ENGINE_TGRID == "tgrid_vad"
    assert audio_core.VAD_ENGINE_CLASSIC == "classic"
    assert audio_core.SPLIT_ENGINE_AUTO == "auto"
    assert audio_core.SPLIT_ENGINE_TGRID == "tgrid_seg"
    assert audio_core.SPLIT_ENGINE_CLASSIC == "classic"

    assert audio_core.normalize_vad_engine(None) == "auto"
    assert audio_core.normalize_vad_engine("") == "auto"
    assert audio_core.normalize_vad_engine("TGRID_VAD") == "tgrid_vad"
    assert audio_core.normalize_vad_engine("classic") == "classic"
    assert audio_core.normalize_vad_engine("unknown_value") == "auto"

    assert audio_core.normalize_split_engine(None) == "auto"
    assert audio_core.normalize_split_engine("tgrid_seg") == "tgrid_seg"
    assert audio_core.normalize_split_engine("CLASSIC") == "classic"
    assert audio_core.normalize_split_engine("something_else") == "auto"

    assert callable(audio_core.is_neural_segmentation_available)
    assert callable(audio_core.snap_boundary_acoustic)
    assert callable(audio_core.refine_segment_inner_splits)


def test_macroscopic_vad_dual_engine_and_expected_count_fitting():
    snd = _make_speech_like_sound(
        duration=3.2,
        voiced_spans=[(0.25, 0.70), (0.82, 1.15), (1.70, 2.10), (2.60, 2.95)],
    )

    captured = {}

    def fake_detect(samples, sample_rate, *, min_speech_sec=None, min_silence_sec=None, threshold=None, options=None):
        captured["dtype"] = samples.dtype
        captured["c_contiguous"] = samples.flags["C_CONTIGUOUS"]
        captured["sr"] = sample_rate
        captured["len"] = len(samples)
        return {
            "ok": True,
            "segments": [[0.24, 0.71], [0.80, 1.16], [1.69, 2.11], [2.59, 2.96]],
            "durationSec": 3.2,
            "usedNeural": True,
            "modelTag": "VadNetV2",
        }

    fake_bridge = SimpleNamespace(
        has_neural_capabilities=lambda: True,
        detect_speech_segments_vad_v2=fake_detect,
    )

    with patch.object(seg_mod, "_get_tg_bridge", return_value=fake_bridge):
        segs_auto = seg_mod.macroscopic_vad(snd, engine="auto")
        assert captured["dtype"] == np.float32
        assert captured["c_contiguous"] is True
        assert captured["sr"] == 16000
        assert len(segs_auto) == 3  # 0.71..0.80 (0.09s) merged by default merge_thresh=0.18

        segs_expected = seg_mod.macroscopic_vad(snd, expected_count=3, engine="tgrid_vad")
        assert len(segs_expected) == 3

        segs_expected_2 = seg_mod.macroscopic_vad(snd, expected_count=2, engine="tgrid_vad")
        assert len(segs_expected_2) == 2

    # classic engine must bypass bridge completely
    def boom_detect(*args, **kwargs):
        raise AssertionError("classic mode must not invoke neural VAD")

    boom_bridge = SimpleNamespace(
        has_neural_capabilities=lambda: True,
        detect_speech_segments_vad_v2=boom_detect,
    )
    with patch.object(seg_mod, "_get_tg_bridge", return_value=boom_bridge):
        segs_classic = seg_mod.macroscopic_vad(snd, expected_count=3, engine="classic")
        assert len(segs_classic) == 3


def test_macroscopic_vad_graceful_fallback_when_dll_missing_or_failing():
    snd = _make_speech_like_sound(duration=2.5, voiced_spans=[(0.30, 0.80), (1.40, 1.95)])
    expected_classic = seg_mod.macroscopic_vad(snd, engine="classic")
    assert len(expected_classic) == 2

    # 1. DLL missing / no neural capabilities
    unavailable_bridge = SimpleNamespace(has_neural_capabilities=lambda: False)
    with patch.object(seg_mod, "_get_tg_bridge", return_value=unavailable_bridge):
        assert seg_mod.is_neural_segmentation_available() is False
        assert seg_mod.macroscopic_vad(snd, engine="auto") == expected_classic

    # 2. Bridge returns empty segments
    empty_bridge = SimpleNamespace(
        has_neural_capabilities=lambda: True,
        detect_speech_segments_vad_v2=lambda *a, **kw: {"ok": True, "segments": []},
    )
    with patch.object(seg_mod, "_get_tg_bridge", return_value=empty_bridge):
        assert seg_mod.macroscopic_vad(snd, engine="tgrid_vad") == expected_classic

    # 3. Bridge raises runtime error
    def err_detect(*a, **kw):
        raise RuntimeError("simulated FFI failure")

    err_bridge = SimpleNamespace(
        has_neural_capabilities=lambda: True,
        detect_speech_segments_vad_v2=err_detect,
    )
    with patch.object(seg_mod, "_get_tg_bridge", return_value=err_bridge):
        assert seg_mod.macroscopic_vad(snd, engine="auto") == expected_classic


def test_auto_split_context_window_padding_priors_and_coordinate_shift():
    snd = _make_two_syllable_word_sound(
        total_dur=3.5, word_start=1.20, split_time=1.55, word_end=1.95
    )

    calls = []

    def fake_align(
        samples,
        sample_rate,
        *,
        unit_count,
        start_sec=0.0,
        end_sec=None,
        duration_weights=None,
        acoustic_classes=None,
        granularity="syllable",
    ):
        calls.append(
            {
                "len": len(samples),
                "dtype": samples.dtype,
                "sr": sample_rate,
                "unit_count": unit_count,
                "start_sec": start_sec,
                "end_sec": end_sec,
                "duration_weights": duration_weights,
                "acoustic_classes": acoustic_classes,
                "granularity": granularity,
            }
        )
        # Return boundary in padded-window local coordinates: corresponds to 1.55s in snd
        # pad_start = 1.20 - 0.70 = 0.50 -> local split = 1.05
        mid = start_sec + (end_sec - start_sec) * (0.35 / 0.75)
        return {
            "ok": True,
            "boundaries": [mid],
            "charsBounds": [[start_sec, mid], [mid, end_sec]],
            "confidence": 0.92,
            "usedNeural": True,
            "fallbackReason": None,
        }

    fake_bridge = SimpleNamespace(
        has_neural_capabilities=lambda: True,
        align_split_boundaries_seg_v2=fake_align,
    )
    fake_priors = SimpleNamespace(
        analyze_text_split_priors=lambda text, expected_count=None: {
            "units": ["p", "a"] if "/" in text else list(text),
            "duration_weights": [0.8, 1.2],
            "acoustic_classes": ["stop", "vowel"] if "/" in text else ["other", "other"],
            "granularity": "phone" if "/" in text else "syllable",
        }
    )

    with patch.object(seg_mod, "_get_tg_bridge", return_value=fake_bridge), patch.object(
        seg_mod, "_get_smart_split_priors", return_value=fake_priors
    ):
        meta = {}
        splits = seg_mod.auto_split_inner_word(
            snd, 1.20, 1.95, 2, output_meta=meta, text="播音", engine="auto"
        )
        assert len(splits) == 1
        assert splits[0] == pytest.approx(1.55, abs=1e-3)
        assert meta["used_neural"] is True
        assert meta["split_confidence"] == pytest.approx(0.92)

        assert len(calls) == 1
        c0 = calls[0]
        assert c0["dtype"] == np.float32
        assert c0["granularity"] == "syllable"
        assert c0["duration_weights"] == [0.8, 1.2]
        # Window covers [0.50, 2.65] -> 2.15s around [1.20, 1.95] with ±0.70s padding
        assert c0["start_sec"] == pytest.approx(0.70, abs=1e-3)
        assert c0["end_sec"] == pytest.approx(1.45, abs=1e-3)
        assert c0["len"] / c0["sr"] == pytest.approx(2.15, abs=0.01)

        # Explicit '/' phone notation -> granularity="phone"
        seg_mod.auto_split_inner_word(snd, 1.20, 1.95, 2, text="p/a", engine="tgrid_seg")
        assert calls[1]["granularity"] == "phone"

        # auto_split_to_chars_bounds with inner_splits=None triggers neural split automatically
        cb = seg_mod.auto_split_to_chars_bounds(
            snd, 1.20, 1.95, None, 2, {"pitch_floor": 75, "pitch_ceiling": 600}, text="播音", engine="auto"
        )
        assert len(cb) == 2
        assert cb[0][0] < cb[0][1] <= cb[1][0] + 0.05


def test_auto_split_fallback_on_long_duration_or_invalid_neural_output():
    # > 25s must bypass neural aligner and fall back to classic DP
    long_snd = _make_speech_like_sound(duration=27.0, sr=8000, voiced_spans=[(1.0, 12.0), (14.0, 25.5)])
    called = {"count": 0}

    def should_not_be_called(*args, **kwargs):
        called["count"] += 1
        return {"ok": True, "boundaries": [13.0]}

    fake_bridge = SimpleNamespace(
        has_neural_capabilities=lambda: True,
        align_split_boundaries_seg_v2=should_not_be_called,
    )
    with patch.object(seg_mod, "_get_tg_bridge", return_value=fake_bridge):
        meta = {}
        splits = seg_mod.auto_split_inner_word(long_snd, 0.5, 26.5, 2, output_meta=meta, engine="auto")
        assert len(splits) == 1
        assert 0.5 < splits[0] < 26.5
        assert called["count"] == 0
        assert meta["used_neural"] is False

    # Invalid out-of-order boundaries -> fallback to classic
    short_snd = _make_two_syllable_word_sound()
    bad_bridge = SimpleNamespace(
        has_neural_capabilities=lambda: True,
        align_split_boundaries_seg_v2=lambda *a, **kw: {
            "ok": True,
            "boundaries": [99.0],  # out of range
            "confidence": 0.9,
            "usedNeural": True,
        },
    )
    with patch.object(seg_mod, "_get_tg_bridge", return_value=bad_bridge):
        meta2 = {}
        splits2 = seg_mod.auto_split_inner_word(short_snd, 1.0, 1.8, 2, output_meta=meta2, engine="auto")
        assert len(splits2) == 1
        assert 1.0 < splits2[0] < 1.8
        assert meta2["used_neural"] is False


def test_snap_boundary_acoustic_neural_and_classic_fallback():
    snd = _make_two_syllable_word_sound(
        total_dur=3.0, word_start=1.00, split_time=1.40, word_end=1.80
    )

    snap_calls = []

    def fake_snap(samples, sample_rate, *, target_time, min_time, max_time, max_snap_sec=0.08):
        snap_calls.append(
            {
                "target_time": target_time,
                "min_time": min_time,
                "max_time": max_time,
                "max_snap_sec": max_snap_sec,
                "win_dur": len(samples) / float(sample_rate),
            }
        )
        return {
            "ok": True,
            "snappedTime": target_time + 0.015,
            "originalTime": target_time,
            "deltaMs": 15.0,
            "confidence": 0.88,
            "snapped": True,
        }

    fake_bridge = SimpleNamespace(
        has_neural_capabilities=lambda: True,
        snap_boundary_to_acoustic_edge_seg_v2=fake_snap,
    )
    with patch.object(seg_mod, "_get_tg_bridge", return_value=fake_bridge):
        snapped = seg_mod.snap_boundary_acoustic(snd, 1.38, 1.05, 1.75, max_snap_sec=0.08, engine="auto")
        assert snapped == pytest.approx(1.395, abs=1e-3)
        assert len(snap_calls) == 1
        assert snap_calls[0]["win_dur"] > 1.4  # padded ±0.70s around search window

    # Classic fallback returns valid valley inside [min_time, max_time]
    snapped_classic = seg_mod.snap_boundary_acoustic(snd, 1.38, 1.05, 1.75, max_snap_sec=0.08, engine="classic")
    assert 1.05 <= snapped_classic <= 1.75
    assert abs(snapped_classic - 1.38) <= 0.08 + 1e-4


def test_refine_segment_inner_splits_contract():
    snd = _make_two_syllable_word_sound(
        total_dur=2.5, word_start=0.80, split_time=1.20, word_end=1.60
    )

    # Single-char segment
    single_res = seg_mod.refine_segment_inner_splits(snd, 0.80, 1.60, "天", engine="classic")
    assert single_res["inner_splits"] == []
    assert single_res["chars_bounds"] == [[0.80, 1.60]]
    assert single_res["used_neural"] is False

    # Multi-char segment (classic)
    classic_res = seg_mod.refine_segment_inner_splits(snd, 0.80, 1.60, "播音", engine="classic")
    assert len(classic_res["inner_splits"]) == 1
    assert 0.80 < classic_res["inner_splits"][0] < 1.60
    assert len(classic_res["chars_bounds"]) == 2
    assert classic_res["chars_bounds"][0][0] == pytest.approx(0.80)
    assert classic_res["chars_bounds"][0][1] == pytest.approx(classic_res["inner_splits"][0])
    assert classic_res["chars_bounds"][1][0] == pytest.approx(classic_res["inner_splits"][0])
    assert classic_res["chars_bounds"][1][1] == pytest.approx(1.60)
    assert classic_res["used_neural"] is False


def test_workers_forward_split_engine_preserve_locked_bounds_and_never_run_vad(tmp_path):
    snd = _make_two_syllable_word_sound(
        total_dur=2.2, word_start=0.50, split_time=0.90, word_end=1.35
    )
    wav_path = tmp_path / "播音.wav"
    snd.save(str(wav_path), "WAV")
    params = {
        "db": 60.0,
        "skip_front": 0.0,
        "pitch_floor": 75,
        "pitch_ceiling": 600,
        "voicing_threshold": 0.25,
        "split_engine": "tgrid_seg",
    }

    seen_calls = []
    real_auto_split = seg_mod.auto_split_inner_word

    def spy_auto_split(*args, **kwargs):
        seen_calls.append({"text": kwargs.get("text"), "engine": kwargs.get("engine")})
        return real_auto_split(*args, **kwargs)

    # 1. batch_process_worker forwards text + split_engine
    with patch("modules.dsp.pitch_formant_unified.auto_split_inner_word", side_effect=spy_auto_split):
        res_batch = batch_process_worker(str(wav_path), params, True, word_label="播音")
        assert res_batch["success"] is True
        assert len(res_batch["chars_bounds"]) == 2
        assert seen_calls and seen_calls[-1] == {"text": "播音", "engine": "tgrid_seg"}

    # 2. long_process_worker / process_single_long_word:
    #    - NEVER calls macroscopic_vad
    #    - forwards text + split_engine when unlocked
    #    - strictly preserves locked ref_chars_bounds without calling auto_split_inner_word
    part = snd.extract_part(from_time=0.45, to_time=1.40)
    p_data = extract_f0(snd, params)

    def forbid_vad(*a, **kw):
        raise AssertionError("long_process_worker must never call macroscopic_vad")

    with patch.object(seg_mod, "macroscopic_vad", side_effect=forbid_vad), patch(
        "modules.dsp.pitch_formant_unified.auto_split_inner_word", side_effect=spy_auto_split
    ):
        seen_calls.clear()
        res_unlocked = process_single_long_word(
            part.values,
            part.sampling_frequency,
            "播音",
            0.45,
            1.40,
            params,
            True,
            p_data["xs"],
            p_data["freqs"],
        )
        assert res_unlocked["success"] is True
        assert len(res_unlocked["chars_bounds"]) == 2
        assert seen_calls == [{"text": "播音", "engine": "tgrid_seg"}]

        # Locked TextGrid bounds must NOT be overwritten
        seen_calls.clear()
        locked = [[0.52, 0.87], [0.87, 1.31]]
        res_locked = long_process_worker(
            part.values,
            part.sampling_frequency,
            p_data["xs"],
            p_data["freqs"],
            0.45,
            1.40,
            params,
            True,
            word_label="播音",
            ref_chars_bounds=locked,
        )
        assert res_locked["success"] is True
        assert seen_calls == []
        assert res_locked["chars_bounds"] == [pytest.approx([0.52, 0.87]), pytest.approx([0.87, 1.31])]
        assert res_locked["inner_splits"] == [pytest.approx(0.87)]

    # 3. batch_process_worker_with_textgrid preserves locked char tier
    tg_path = tmp_path / "locked.TextGrid"
    tg_path.write_text(
        'File type = "ooTextFile"\n'
        'Object class = "TextGrid"\n'
        'xmin = 0\n'
        'xmax = 2.2\n'
        'tiers? <exists>\n'
        'size = 2\n'
        'item []:\n'
        '    item [1]:\n'
        '        class = "IntervalTier"\n'
        '        name = "words"\n'
        '        xmin = 0\n'
        '        xmax = 2.2\n'
        '        intervals: size = 1\n'
        '        intervals [1]:\n'
        '            xmin = 0.50\n'
        '            xmax = 1.35\n'
        '            text = "播音"\n'
        '    item [2]:\n'
        '        class = "IntervalTier"\n'
        '        name = "chars"\n'
        '        xmin = 0\n'
        '        xmax = 2.2\n'
        '        intervals: size = 2\n'
        '        intervals [1]:\n'
        '            xmin = 0.50\n'
        '            xmax = 0.88\n'
        '            text = "播"\n'
        '        intervals [2]:\n'
        '            xmin = 0.88\n'
        '            xmax = 1.35\n'
        '            text = "音"\n',
        encoding="utf-8",
    )
    res_tg = batch_process_worker_with_textgrid(str(wav_path), str(tg_path), params, True)
    assert res_tg["success"] is True
    assert res_tg["chars_bounds"] == [pytest.approx([0.50, 0.88]), pytest.approx([0.88, 1.35])]
    assert res_tg["inner_splits"] == [pytest.approx(0.88)]


def test_project_repository_persists_and_defaults_engine_params(tmp_path):
    assert "vad_engine" in ACOUSTIC_PARAM_KEYS
    assert "split_engine" in ACOUSTIC_PARAM_KEYS

    from modules.storage.speaker_state import SpeakerManager

    fake_app = SimpleNamespace(speaker_manager=SpeakerManager())
    pm = ProjectManager(fake_app, workspace_dir=str(tmp_path / "ws"))

    legacy_state = {
        "version": "1.0",
        "active_speaker_id": "spk_legacy",
        "speakers": {
            "spk_legacy": {
                "id": "spk_legacy",
                "name": "旧工程发音人",
                "last_params": {"pitch_floor": 75, "pitch_ceiling": 500, "analysis_mode": "f0"},
                "items": {},
            }
        },
    }
    restored, active_id = pm._build_restored_state(legacy_state, overlay=False, workspace_dir=str(tmp_path / "ws"))
    assert active_id == "spk_legacy"
    assert restored["spk_legacy"].last_params["vad_engine"] == "auto"
    assert restored["spk_legacy"].last_params["split_engine"] == "auto"


@pytest.mark.skipif(
    not seg_mod.is_neural_segmentation_available(),
    reason="tg_bridge.dll neural capabilities not yet built/loaded",
)
def test_real_tgrid_neural_pipeline_integration():
    """真实 tg_bridge.dll 就绪后的端到端集成测试（VAD + AcouSeg + Snap + Refine）。"""
    if EXAMPLE_WAV_F1.is_file():
        snd = audio_core.load_compatible_sound(str(EXAMPLE_WAV_F1))
        segs_neural = audio_core.macroscopic_vad(snd, expected_count=32, engine="tgrid_vad")
        assert len(segs_neural) == 32
        assert all(s[1] > s[0] for s in segs_neural)

        w0_s, w0_e = segs_neural[0]
        ref = audio_core.refine_segment_inner_splits(snd, w0_s, w0_e, "播音", engine="tgrid_seg")
        assert len(ref["inner_splits"]) == 1
        assert w0_s < ref["inner_splits"][0] < w0_e
        assert len(ref["chars_bounds"]) == 2
        assert ref["used_neural"] is True

        snapped = audio_core.snap_boundary_acoustic(
            snd, ref["inner_splits"][0], w0_s + 0.02, w0_e - 0.02, max_snap_sec=0.06, engine="tgrid_seg"
        )
        assert w0_s + 0.02 <= snapped <= w0_e - 0.02
    else:
        snd = _make_two_syllable_word_sound()
        ref = audio_core.refine_segment_inner_splits(snd, 1.0, 1.8, "播音", engine="tgrid_seg")
        assert len(ref["inner_splits"]) == 1
        assert 1.0 < ref["inner_splits"][0] < 1.8
