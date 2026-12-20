# -*- coding: utf-8 -*-
"""
回归测试：ScriptContext ZIP 句柄复用、内存 WAV 解码、声学缓存上限与沙箱安全边界。
"""

import io
import json
import os
import tempfile
import time
import wave
import zipfile
from unittest import mock

import numpy as np
import parselmouth
import pytest
import scipy.io.wavfile as wavfile

import modules.scripting.context as ctx_mod
from modules.script_api import (
    ScriptContext,
    _GLOBAL_PROJECT_JSON_CACHE,
    _GLOBAL_SOUND_LRU_CACHE,
    _MAX_GLOBAL_SOUND_CACHE,
    _SOUND_LRU_MAX_ENTRIES,
)
from modules.scripting.sandbox_runner import (
    _AST_FORBIDDEN_PRIVATE_ATTRS,
    check_script_safety,
    run_custom_script,
)


def _make_wav_bytes(freq=440.0, sr=16000, duration=0.05, fmt="i16", channels=1):
    n_samples = int(round(sr * duration))
    t = np.linspace(0.0, duration, n_samples, endpoint=False)
    ch0 = 0.5 * np.sin(2.0 * np.pi * freq * t)
    if channels == 1:
        sig = ch0
    else:
        ch1 = 0.3 * np.cos(2.0 * np.pi * (freq * 1.5) * t)
        sig = np.stack([ch0, ch1], axis=1)

    buf = io.BytesIO()
    if fmt == "u8":
        data = np.clip(np.round(sig * 128.0 + 128.0), 0, 255).astype(np.uint8)
        wavfile.write(buf, sr, data)
    elif fmt == "i16":
        data = np.round(sig * 32767.0).astype(np.int16)
        wavfile.write(buf, sr, data)
    elif fmt == "i32":
        data = np.round(sig * 2147483647.0).astype(np.int32)
        wavfile.write(buf, sr, data)
    elif fmt == "f32":
        data = sig.astype(np.float32)
        wavfile.write(buf, sr, data)
    elif fmt == "i24":
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(3)
            wf.setframerate(sr)
            ints = np.round(sig.reshape(-1) * 8388607.0).astype(np.int32)
            raw = bytearray()
            for v in ints:
                raw.extend(int(v).to_bytes(3, "little", signed=True))
            wf.writeframes(bytes(raw))
    else:
        raise ValueError(f"Unsupported fmt: {fmt}")
    return buf.getvalue()


def _create_synthetic_teproj(
    teproj_path,
    n_items=10,
    sr=16000,
    duration=0.05,
    freq_base=220.0,
    compression=zipfile.ZIP_STORED,
):
    items_project = {}
    snapshot_items = []
    with zipfile.ZipFile(teproj_path, "w", compression=compression) as zf:
        for i in range(n_items):
            item_id = f"item_{i:04d}"
            rel_audio = f"audio/{item_id}.wav"
            wav_bytes = _make_wav_bytes(freq=freq_base + i * 5.0, sr=sr, duration=duration)
            zf.writestr(rel_audio, wav_bytes)
            # 模拟工程内伴随的 pitch/formant 成员，使 ZIP 成员数为 3*N + 1
            zf.writestr(f"cache/{item_id}_pitch.npz", b"p")
            zf.writestr(f"cache/{item_id}_formant.npz", b"f")
            items_project[item_id] = {
                "label": f"词{i}",
                "path": rel_audio,
                "start": 0.0,
                "end": duration,
            }
            snapshot_items.append(
                {
                    "speaker_id": "spk_1",
                    "speaker_name": "发音人1",
                    "item_id": item_id,
                    "label": f"词{i}",
                    "start": 0.0,
                    "end": duration,
                }
            )
        project_json = {
            "speakers": {
                "spk_1": {
                    "name": "发音人1",
                    "items": items_project,
                }
            }
        }
        zf.writestr("project.json", json.dumps(project_json, ensure_ascii=False).encode("utf-8"))
    return snapshot_items


@pytest.fixture(autouse=True)
def _clear_global_caches():
    _GLOBAL_PROJECT_JSON_CACHE.clear()
    _GLOBAL_SOUND_LRU_CACHE.clear()
    yield
    _GLOBAL_PROJECT_JSON_CACHE.clear()
    _GLOBAL_SOUND_LRU_CACHE.clear()


def test_sound_cache_constants_raised_to_128():
    assert _MAX_GLOBAL_SOUND_CACHE == 128
    assert _SOUND_LRU_MAX_ENTRIES == 128


def test_single_pass_50_items_reuses_zip_and_zero_mkstemp(tmp_path):
    teproj = tmp_path / "proj50.teproj"
    items = _create_synthetic_teproj(teproj, n_items=50)

    real_zipfile = zipfile.ZipFile
    real_build_lookup = ctx_mod._build_zip_member_lookup
    zip_open_count = 0
    lookup_count = 0

    def counting_zipfile(*args, **kwargs):
        nonlocal zip_open_count
        zip_open_count += 1
        return real_zipfile(*args, **kwargs)

    def counting_lookup(zf):
        nonlocal lookup_count
        lookup_count += 1
        return real_build_lookup(zf)

    with (
        mock.patch.object(ctx_mod.zipfile, "ZipFile", side_effect=counting_zipfile),
        mock.patch.object(ctx_mod, "_build_zip_member_lookup", side_effect=counting_lookup),
        mock.patch.object(ctx_mod.tempfile, "mkstemp", wraps=tempfile.mkstemp) as mkstemp_spy,
    ):
        with ScriptContext(items, teproj_path=str(teproj)) as ctx:
            for it in items:
                snd = ctx.load_item_sound(it)
                assert snd.get_total_duration() == pytest.approx(0.05, abs=1e-4)

    assert zip_open_count == 1
    assert lookup_count == 1
    assert mkstemp_spy.call_count == 0


def test_two_pass_100_items_hits_zero_zip_reads_on_pass2(tmp_path):
    teproj = tmp_path / "proj100.teproj"
    items = _create_synthetic_teproj(teproj, n_items=100)

    with ScriptContext(items, teproj_path=str(teproj)) as ctx:
        for it in items:
            snd = ctx.load_item_sound(it)
            assert snd.get_total_duration() > 0.04

        with mock.patch.object(ctx, "_read_audio_resource", wraps=ctx._read_audio_resource) as read_spy:
            for it in items:
                snd2 = ctx.load_item_sound(it)
                assert snd2.get_total_duration() > 0.04
            assert read_spy.call_count == 0


@pytest.mark.parametrize("fmt", ["u8", "i16", "i24", "i32", "f32"])
@pytest.mark.parametrize("channels", [1, 2])
def test_in_memory_wav_decode_matches_file_based_parselmouth_sound(fmt, channels, tmp_path):
    wav_bytes = _make_wav_bytes(freq=330.0, sr=16000, duration=0.04, fmt=fmt, channels=channels)
    wav_file = tmp_path / f"sample_{fmt}_{channels}ch.wav"
    wav_file.write_bytes(wav_bytes)

    expected = parselmouth.Sound(str(wav_file))
    ctx = ScriptContext([])
    actual = ctx._decode_wav_bytes_in_memory(wav_bytes)
    assert actual is not None
    assert actual.sampling_frequency == pytest.approx(expected.sampling_frequency)
    assert actual.get_total_duration() == pytest.approx(expected.get_total_duration())
    assert actual.values.shape == expected.values.shape
    assert np.allclose(actual.values, expected.values, atol=1e-7, rtol=1e-7)


@pytest.mark.parametrize("fmt", ["u8", "i16", "i24", "i32"])
@pytest.mark.parametrize("channels", [1, 2])
def test_in_memory_wav_wave_fallback_matches_file_based_parselmouth_sound(fmt, channels, tmp_path):
    wav_bytes = _make_wav_bytes(freq=330.0, sr=16000, duration=0.04, fmt=fmt, channels=channels)
    wav_file = tmp_path / f"sample_wave_{fmt}_{channels}ch.wav"
    wav_file.write_bytes(wav_bytes)

    expected = parselmouth.Sound(str(wav_file))
    ctx = ScriptContext([])
    with mock.patch("scipy.io.wavfile.read", side_effect=ValueError("forced scipy failure")):
        actual = ctx._decode_wav_bytes_in_memory(wav_bytes)

    assert actual is not None
    assert actual.sampling_frequency == pytest.approx(expected.sampling_frequency)
    assert actual.get_total_duration() == pytest.approx(expected.get_total_duration())
    assert actual.values.shape == expected.values.shape
    assert np.allclose(actual.values, expected.values, atol=1e-7, rtol=1e-7)


def test_non_wav_and_malformed_wav_fallback_cleans_up_temp_file(tmp_path):
    teproj = tmp_path / "fallback.teproj"
    wav_bytes = _make_wav_bytes(freq=440.0, sr=16000, duration=0.04)
    project_json = {
        "speakers": {
            "spk_1": {
                "name": "发音人1",
                "items": {
                    "it_flac": {"label": "非wav", "path": "audio/test.flac", "start": 0.0, "end": 0.04},
                    "it_bad": {"label": "损坏wav", "path": "audio/broken.wav", "start": 0.0, "end": 0.04},
                },
            }
        }
    }
    with zipfile.ZipFile(teproj, "w") as zf:
        zf.writestr("project.json", json.dumps(project_json).encode("utf-8"))
        # 故意放入有效的 WAV 字节但扩展名为 .flac，以验证非 .wav 路径走 mkstemp 回退并清理临时文件
        zf.writestr("audio/test.flac", wav_bytes)
        zf.writestr("audio/broken.wav", b"NOT_A_VALID_WAV_HEADER")

    created_paths = []
    real_mkstemp = tempfile.mkstemp

    def tracking_mkstemp(*args, **kwargs):
        fd, path = real_mkstemp(*args, **kwargs)
        created_paths.append(path)
        return fd, path

    items = [
        {"speaker_id": "spk_1", "item_id": "it_flac", "label": "非wav"},
        {"speaker_id": "spk_1", "item_id": "it_bad", "label": "损坏wav"},
    ]
    with mock.patch.object(ctx_mod.tempfile, "mkstemp", side_effect=tracking_mkstemp):
        with ScriptContext(items, teproj_path=str(teproj)) as ctx:
            # 1. 非 .wav 扩展名：走 mkstemp 回退，完成后临时文件已删除
            with mock.patch.object(ctx.parselmouth, "Sound", return_value=parselmouth.Sound(np.zeros((1, 640)), sampling_frequency=16000.0)):
                snd = ctx.load_item_sound(items[0])
                assert snd.get_total_duration() == pytest.approx(0.04)
            assert len(created_paths) == 1
            assert not os.path.exists(created_paths[0])

            # 2. 损坏的 .wav：内存解码返回 None，回退至 mkstemp，即使 Sound 抛错仍清理临时文件
            with pytest.raises(Exception):
                ctx.load_item_sound(items[1])
            assert len(created_paths) == 2
            assert not os.path.exists(created_paths[1])


def test_context_manager_and_run_custom_script_close_zip_handle(tmp_path):
    teproj = tmp_path / "close_test.teproj"
    items = _create_synthetic_teproj(teproj, n_items=3)

    # 1. Context manager closes open ZipFile
    with ScriptContext(items, teproj_path=str(teproj)) as ctx:
        ctx.load_item_sound(items[0])
        zf_ref = ctx._zip_file
        assert zf_ref is not None
        assert zf_ref.fp is not None
    assert ctx._zip_file is None
    assert ctx._zip_member_lookup is None
    assert ctx._zip_cache_token is None
    assert zf_ref.fp is None

    # 2. run_custom_script closes ZipFile in finally (both success and exception)
    _GLOBAL_SOUND_LRU_CACHE.clear()
    _GLOBAL_PROJECT_JSON_CACHE.clear()
    opened_handles = []
    real_zipfile = zipfile.ZipFile

    def capture_zipfile(*args, **kwargs):
        zf = real_zipfile(*args, **kwargs)
        opened_handles.append(zf)
        return zf

    script_ok = """
def run(ctx):
    snd = ctx.load_item_sound(ctx.dataset.items[0])
    return ctx.table([[snd.get_total_duration()]], ["dur"], title="ok")
"""
    script_err = """
def run(ctx):
    ctx.load_item_sound(ctx.dataset.items[0])
    raise RuntimeError("boom")
"""
    with mock.patch.object(ctx_mod.zipfile, "ZipFile", side_effect=capture_zipfile):
        res, logs, err = run_custom_script(script_ok, items, timeout=15, teproj_path=str(teproj))
        assert err is None and res is not None
        assert len(opened_handles) == 1
        assert opened_handles[0].fp is None

        _GLOBAL_SOUND_LRU_CACHE.clear()
        _GLOBAL_PROJECT_JSON_CACHE.clear()
        res2, logs2, err2 = run_custom_script(script_err, items, timeout=15, teproj_path=str(teproj))
        assert err2 is not None
        assert len(opened_handles) == 2
        assert opened_handles[1].fp is None


def test_cache_invalidation_when_teproj_mtime_or_size_changes(tmp_path):
    teproj = tmp_path / "changing.teproj"
    items_v1 = _create_synthetic_teproj(teproj, n_items=2, duration=0.05, freq_base=220.0)

    with ScriptContext(items_v1, teproj_path=str(teproj)) as ctx:
        snd1 = ctx.load_item_sound(items_v1[0])
        assert snd1.get_total_duration() == pytest.approx(0.05, abs=1e-4)
        first_zf = ctx._zip_file
        assert first_zf is not None and first_zf.fp is not None

        # 改写 .teproj 为不同时长与文件大小，并显式推进 mtime
        items_v2 = _create_synthetic_teproj(teproj, n_items=2, duration=0.10, freq_base=440.0)
        st = os.stat(teproj)
        os.utime(teproj, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))

        snd2 = ctx.load_item_sound(items_v2[0])
        assert snd2.get_total_duration() == pytest.approx(0.10, abs=1e-4)
        assert first_zf.fp is None
        assert ctx._zip_file is not None and ctx._zip_file is not first_zf


def test_parameterized_max_sound_cache_enforced_on_miss_and_promotion(tmp_path):
    teproj = tmp_path / "cache_cap.teproj"
    items = _create_synthetic_teproj(teproj, n_items=6)

    # 1. 在 cache miss 时强制执行 max_sound_cache=3
    with ScriptContext(items, teproj_path=str(teproj), max_sound_cache=3) as ctx1:
        for it in items:
            ctx1.load_item_sound(it)
            assert len(ctx1._long_sound_cache) <= 3
        assert len(ctx1._long_sound_cache) == 3
        # 全局缓存仍保留全部 6 个条目（上限 128）
        assert len(_GLOBAL_SOUND_LRU_CACHE) == 6

    # 2. 在全局缓存命中提升到上下文缓存时也强制执行 max_sound_cache=2
    with ScriptContext(items, teproj_path=str(teproj), max_sound_cache=2) as ctx2:
        for it in items:
            ctx2.load_item_sound(it)
            assert len(ctx2._long_sound_cache) <= 2
        assert len(ctx2._long_sound_cache) == 2


def test_sandbox_blocks_new_private_attributes():
    new_privs = [
        "_zip_file",
        "_zip_member_lookup",
        "_zip_cache_token",
        "_get_open_zip_and_lookup",
        "_decode_wav_bytes_in_memory",
        "_max_sound_cache",
    ]
    for attr in new_privs:
        assert attr in _AST_FORBIDDEN_PRIVATE_ATTRS
        code = f"""
def run(ctx):
    alias = ctx
    return alias.{attr}
"""
        with pytest.raises(ValueError, match="安全限制"):
            check_script_safety(code)


def test_synthetic_lru_cache_speedup(tmp_path):
    teproj = tmp_path / "speedup.teproj"
    items = _create_synthetic_teproj(
        teproj,
        n_items=16,
        duration=1.0,
        compression=zipfile.ZIP_DEFLATED,
    )

    with ScriptContext(items, teproj_path=str(teproj)) as ctx1:
        t0 = time.perf_counter()
        for it in items:
            snd = ctx1.load_item_sound(it)
            assert snd.get_total_duration() > 0.5
        first_time = time.perf_counter() - t0

    with ScriptContext(items, teproj_path=str(teproj)) as ctx2:
        with (
            mock.patch.object(ctx2, "_read_audio_resource", wraps=ctx2._read_audio_resource) as read_spy,
            mock.patch.object(ctx2, "_get_open_zip_and_lookup", wraps=ctx2._get_open_zip_and_lookup) as zip_spy,
        ):
            t1 = time.perf_counter()
            for it in items:
                snd = ctx2.load_item_sound(it)
                assert snd.get_total_duration() > 0.5
            second_time = time.perf_counter() - t1

        assert read_spy.call_count == 0
        assert zip_spy.call_count == 0

    assert second_time < first_time * 0.5, f"Expected >50% speedup, got {first_time:.4f}s -> {second_time:.4f}s"
