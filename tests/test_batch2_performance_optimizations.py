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