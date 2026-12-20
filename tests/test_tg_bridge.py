# -*- coding: utf-8 -*-
"""端到端测试：Rust `tg-core` C-ABI 动态库 (`tg_bridge`) 与 Python `ctypes` 封装。"""
from __future__ import annotations

import array
import math
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from modules.core import smart_split_priors, tg_bridge


LONG_TEXTGRID_UTF8 = '''File type = "ooTextFile"
Object class = "TextGrid"

xmin = 0
xmax = 1.5
tiers? <exists>
size = 2
item []:
    item [1]:
        class = "IntervalTier"
        name = "words"
        xmin = 0
        xmax = 1.5
        intervals: size = 3
        intervals [1]:
            xmin = 0
            xmax = 0.5
            text = "你好 ""世界"""
        intervals [2]:
            xmin = 0.5
            xmax = 1.0
            text = "tɕʰi⁵⁵"
        intervals [3]:
            xmin = 1.0
            xmax = 1.5
            text = ""
    item [2]:
        class = "TextTier"
        name = "tones"
        xmin = 0
        xmax = 1.5
        points: size = 1
        points [1]:
            number = 0.75
            mark = "H*"
'''

SHORT_TEXTGRID_UTF8 = """File type = "ooTextFile"
Object class = "TextGrid"

0
1.0
<exists>
1
"IntervalTier"
"chars"
0
1.0
2
0
0.4
"声调"
0.4
1.0
"aɪ"
"""

DIAGNOSTICS_TEXTGRID_UTF8 = """File type = "ooTextFile"
Object class = "TextGrid"

xmin = 0
xmax = 1.0
tiers? <exists>
size = 1
item []:
    item [1]:
        class = "IntervalTier"
        name = "qa_tier"
        xmin = 0
        xmax = 1.0
        intervals: size = 3
        intervals [1]:
            xmin = 0.05
            xmax = 0.30
            text = "a"
        intervals [2]:
            xmin = 0.30
            xmax = 0.302
            text = "micro"
        intervals [3]:
            xmin = 0.301
            xmax = 0.90
            text = "overlap"
"""


class TestTgBridge(unittest.TestCase):
    def setUp(self) -> None:
        tg_bridge._reset_bridge_cache()

    def tearDown(self) -> None:
        tg_bridge._reset_bridge_cache()

    def test_library_located_and_available(self) -> None:
        lib_path = tg_bridge.get_bridge_library_path()
        self.assertIsNotNone(lib_path, "Expected compiled tg_bridge native library in modules/core/_native/")
        assert lib_path is not None
        self.assertTrue(lib_path.is_file())
        self.assertTrue(tg_bridge.is_tg_bridge_available())

    def test_bridge_version_and_capabilities(self) -> None:
        info = tg_bridge.get_bridge_info()
        self.assertTrue(info.get("ok"))
        self.assertEqual(info.get("bridgeVersion"), "0.1.0")
        core = info.get("core", {})
        self.assertEqual(core.get("version"), "0.2.1")
        self.assertEqual(core.get("backend"), "c-abi")
        caps = set(info.get("capabilities", []))
        self.assertTrue(
            {
                "textgrid_parse_long",
                "textgrid_parse_short",
                "textgrid_diagnostics",
                "tgnn_v2_seg",
                "tgnn_v2_vad",
                "vad_v2",
                "seg_v2",
                "snap_v2",
            }.issubset(caps)
        )
        self.assertTrue(tg_bridge.has_neural_capabilities())

    def test_embedded_tgnn_v2_models_metadata(self) -> None:
        models = tg_bridge.get_models_info()
        self.assertTrue(models.get("ok"))

        active = models.get("active", {})
        self.assertEqual(active.get("segId"), "builtin")
        self.assertEqual(active.get("vadId"), "builtin")

        seg = models.get("seg", {})
        self.assertEqual(seg.get("kind"), "seg")
        self.assertEqual(seg.get("version"), 2)
        self.assertEqual(seg.get("archId"), 3)
        self.assertEqual(seg.get("sampleRate"), 16000)
        self.assertGreater(seg.get("layerCount", 0), 0)
        self.assertEqual(seg.get("byteLen"), 731008)
        self.assertTrue(seg.get("initialized"))
        self.assertTrue(seg.get("modelTag"))
        self.assertNotEqual(seg.get("crc32Ieee"), 0)

        vad = models.get("vad", {})
        self.assertEqual(vad.get("kind"), "vad")
        self.assertEqual(vad.get("version"), 2)
        self.assertEqual(vad.get("archId"), 2)
        self.assertEqual(vad.get("sampleRate"), 16000)
        self.assertGreater(vad.get("layerCount", 0), 0)
        self.assertEqual(vad.get("byteLen"), 194676)
        self.assertTrue(vad.get("initialized"))
        self.assertTrue(vad.get("modelTag"))
        self.assertNotEqual(vad.get("crc32Ieee"), 0)

    def test_parse_long_textgrid_utf8(self) -> None:
        res = tg_bridge.parse_textgrid_bytes_via_bridge(LONG_TEXTGRID_UTF8.encode("utf-8"))
        self.assertTrue(res.get("ok"), msg=f"Unexpected error: {res}")
        tg = res["textgrid"]
        self.assertAlmostEqual(tg["xmin"], 0.0)
        self.assertAlmostEqual(tg["xmax"], 1.5)
        self.assertEqual(len(tg["tiers"]), 2)

        tier0 = tg["tiers"][0]
        self.assertEqual(tier0["kind"], "intervalTier")
        self.assertEqual(tier0["name"], "words")
        self.assertEqual(len(tier0["intervals"]), 3)
        self.assertEqual(tier0["intervals"][0]["text"], '你好 "世界"')
        self.assertEqual(tier0["intervals"][1]["text"], "tɕʰi⁵⁵")

        tier1 = tg["tiers"][1]
        self.assertEqual(tier1["kind"], "textTier")
        self.assertEqual(tier1["name"], "tones")
        self.assertEqual(len(tier1["points"]), 1)
        self.assertAlmostEqual(tier1["points"][0]["number"], 0.75)
        self.assertEqual(tier1["points"][0]["mark"], "H*")

        diags = res["diagnostics"]
        self.assertEqual(len(diags), 2)
        self.assertEqual(diags[0]["gapCount"], 0)
        self.assertEqual(diags[0]["overlapCount"], 0)
        self.assertEqual(diags[0]["microSegmentCount"], 0)
        self.assertFalse(diags[0]["outOfDomain"])

    def test_parse_short_textgrid_utf8(self) -> None:
        res = tg_bridge.parse_textgrid_bytes_via_bridge(SHORT_TEXTGRID_UTF8.encode("utf-8"))
        self.assertTrue(res.get("ok"), msg=f"Unexpected error: {res}")
        tg = res["textgrid"]
        self.assertAlmostEqual(tg["xmax"], 1.0)
        self.assertEqual(len(tg["tiers"]), 1)
        tier = tg["tiers"][0]
        self.assertEqual(tier["name"], "chars")
        self.assertEqual([iv["text"] for iv in tier["intervals"]], ["声调", "aɪ"])

    def test_parse_utf16be_with_bom_textgrid(self) -> None:
        # Praat 默认在包含中文/IPA 时常导出 UTF-16BE + BOM (0xFE 0xFF)
        utf16be_bytes = b"\xfe\xff" + LONG_TEXTGRID_UTF8.encode("utf-16-be")
        res = tg_bridge.parse_textgrid_bytes_via_bridge(utf16be_bytes)
        self.assertTrue(res.get("ok"), msg=f"Unexpected error: {res}")
        tg = res["textgrid"]
        self.assertEqual(tg["tiers"][0]["intervals"][0]["text"], '你好 "世界"')
        self.assertEqual(tg["tiers"][0]["intervals"][1]["text"], "tɕʰi⁵⁵")
        self.assertEqual(tg["tiers"][1]["points"][0]["mark"], "H*")

    def test_diagnostics_detects_gap_overlap_and_micro_segment(self) -> None:
        res = tg_bridge.parse_textgrid_bytes_via_bridge(DIAGNOSTICS_TEXTGRID_UTF8.encode("utf-8"))
        self.assertTrue(res.get("ok"), msg=f"Unexpected error: {res}")
        diag = res["diagnostics"][0]
        # 首部 0.00->0.05 与尾部 0.90->1.00 共 2 处 gap
        self.assertEqual(diag["gapCount"], 2)
        # intervals[2] 0.30->0.302 为 2ms (<5ms) 微小区间
        self.assertEqual(diag["microSegmentCount"], 1)
        # intervals[3].xmin=0.301 < intervals[2].xmax=0.302 -> 1 处重叠
        self.assertEqual(diag["overlapCount"], 1)

    def test_invalid_and_empty_inputs_return_structured_error(self) -> None:
        res_empty = tg_bridge.parse_textgrid_bytes_via_bridge(b"")
        self.assertFalse(res_empty.get("ok"))
        self.assertTrue(res_empty.get("error"))

        res_garbage = tg_bridge.parse_textgrid_bytes_via_bridge(b"\x00\xffNOT_A_TEXTGRID")
        self.assertFalse(res_garbage.get("ok"))
        self.assertTrue(res_garbage.get("error"))

    def test_graceful_fallback_when_library_missing(self) -> None:
        tg_bridge._reset_bridge_cache()
        with mock.patch.object(tg_bridge, "get_bridge_library_path", return_value=None):
            self.assertFalse(tg_bridge.is_tg_bridge_available())
            with self.assertRaises(tg_bridge.TgBridgeUnavailableError):
                tg_bridge.get_bridge_info()

    def test_graceful_fallback_when_library_corrupted(self) -> None:
        tg_bridge._reset_bridge_cache()
        fake_path = Path(__file__).resolve()  # 非动态库文件
        with mock.patch.object(tg_bridge, "get_bridge_library_path", return_value=fake_path):
            self.assertFalse(tg_bridge.is_tg_bridge_available())
            self.assertFalse(tg_bridge.has_neural_capabilities())

    def test_has_neural_capabilities_graceful_on_legacy_dll(self) -> None:
        class _LegacyDummyLib:
            tg_bridge_version = object()
            tg_bridge_models_info_json = object()
            tg_bridge_parse_textgrid_json = object()
            tg_bridge_free_string = object()

        with mock.patch.object(tg_bridge, "_load_bridge_library", return_value=_LegacyDummyLib()):
            self.assertFalse(tg_bridge.has_neural_capabilities())
            with self.assertRaises(tg_bridge.TgBridgeUnavailableError):
                tg_bridge.detect_speech_segments_vad_v2(np.zeros(1600, dtype=np.float32), 16000)


def _synth_speech_syllables(
    sample_rate: int = 16000,
    total_sec: float = 3.0,
    syllable_spans: tuple[tuple[float, float, float], ...] = (
        (0.75, 1.05, 180.0),
        (1.08, 1.42, 220.0),
        (1.45, 1.85, 165.0),
    ),
) -> np.ndarray:
    """合成带辅音爆破/擦音过渡与共振峰动态调制的拟语音波形，用于测试 VAD / SegNetV2 / Snap。"""
    n = int(round(sample_rate * total_sec))
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    rng = np.random.default_rng(42)
    # 极低底噪
    sig = rng.normal(0.0, 0.0015, size=n)

    for idx, (s, e, f0_base) in enumerate(syllable_spans):
        dur = e - s
        mask = (t >= s) & (t <= e)
        tt = t[mask] - s
        if tt.size == 0:
            continue

        # 前 35ms 清擦/爆破高频噪声模拟声母，随后平滑过渡到元音
        onset_dur = min(0.045, dur * 0.25)
        vowel_env = np.clip((tt - onset_dur * 0.5) / 0.02, 0.0, 1.0) * np.clip(
            (dur - tt) / 0.03, 0.0, 1.0
        )
        cons_env = np.clip(tt / 0.008, 0.0, 1.0) * np.clip((onset_dur - tt) / 0.015, 0.0, 1.0)

        # 动态基频曲线 + 多阶共振峰模拟
        f0 = f0_base * (1.0 + 0.14 * np.sin(2.0 * math.pi * (tt / max(dur, 0.1)) + idx))
        phase = 2.0 * math.pi * np.cumsum(f0) / float(sample_rate)
        f1 = 550.0 + 250.0 * (idx % 3) + 120.0 * np.sin(2.0 * math.pi * tt / max(dur, 0.1))
        f2 = 1350.0 + 420.0 * ((idx + 1) % 3) - 180.0 * (tt / max(dur, 0.1))
        voiced = (
            0.35 * np.sin(phase)
            + 0.30 * np.sin(2.0 * math.pi * f1 * tt) * (0.6 + 0.4 * np.sin(phase))
            + 0.20 * np.sin(2.0 * math.pi * f2 * tt) * (0.6 + 0.4 * np.sin(2.0 * phase))
            + 0.10 * np.sin(3.0 * phase)
        )
        # 简单一阶差分高通模拟清擦音高频能量
        white = rng.normal(0.0, 0.18, size=tt.size)
        fric = np.diff(white, prepend=0.0)
        sig[mask] += vowel_env * voiced * 0.65 + cons_env * fric * 0.45

    return np.clip(sig, -0.95, 0.95).astype(np.float32)


class TestTgBridgeNeuralInference(unittest.TestCase):
    def setUp(self) -> None:
        tg_bridge._reset_bridge_cache()

    def tearDown(self) -> None:
        tg_bridge._reset_bridge_cache()

    def test_zero_copy_float32_buffer_conversion(self) -> None:
        arr_f32 = np.array([0.1, -0.2, 0.3, -0.4], dtype=np.float32)
        ptr, length, owner = tg_bridge._as_float32_pointer(arr_f32)
        self.assertEqual(length, 4)
        self.assertEqual(ptr.value, arr_f32.ctypes.data)
        self.assertIs(owner, arr_f32)

        arr_f64 = np.array([0.1, -0.2, 0.3], dtype=np.float64)
        ptr64, len64, owner64 = tg_bridge._as_float32_pointer(arr_f64)
        self.assertEqual(len64, 3)
        self.assertTrue(ptr64.value)
        self.assertEqual(str(owner64.dtype), "float32")

        py_arr = array.array("f", [0.25, -0.25, 0.5])
        ptr_a, len_a, owner_a = tg_bridge._as_float32_pointer(py_arr)
        self.assertEqual(len_a, 3)
        self.assertEqual(ptr_a.value, py_arr.buffer_info()[0])
        self.assertIs(owner_a, py_arr)

        ptr_l, len_l, _ = tg_bridge._as_float32_pointer([0.1, 0.2])
        self.assertEqual(len_l, 2)
        self.assertTrue(ptr_l.value)

    def test_vad_v2_speech_detection_and_options(self) -> None:
        sr = 16000
        pcm = _synth_speech_syllables(
            sample_rate=sr,
            total_sec=2.6,
            syllable_spans=((0.50, 0.85, 175.0), (0.88, 1.25, 210.0), (1.75, 2.10, 160.0)),
        )
        t0 = time.perf_counter()
        res = tg_bridge.detect_speech_segments_vad_v2(
            pcm,
            sr,
            min_speech_sec=0.06,
            min_silence_sec=0.18,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertTrue(res.get("ok"), msg=f"VAD failed: {res}")
        self.assertTrue(res.get("usedNeural"))
        self.assertAlmostEqual(res.get("durationSec", 0.0), 2.6, places=2)
        self.assertTrue(res.get("modelTag"))
        self.assertIsInstance(res.get("segments"), list)
        for seg in res["segments"]:
            self.assertEqual(len(seg), 2)
            self.assertGreaterEqual(seg[0], 0.0)
            self.assertLessEqual(seg[1], 2.601)
            self.assertGreater(seg[1], seg[0])
        self.assertLess(elapsed_ms, 5000.0)

        # 支持 threshold 参数与 array('f') 输入
        res_th = tg_bridge.detect_speech_segments_vad_v2(
            array.array("f", pcm.tolist()),
            sr,
            threshold=0.35,
        )
        self.assertTrue(res_th.get("ok"), msg=f"VAD threshold failed: {res_th}")
        self.assertTrue(res_th.get("usedNeural"))

        # 空音频安全返回空段
        res_empty = tg_bridge.detect_speech_segments_vad_v2(np.zeros(0, dtype=np.float32), sr)
        self.assertTrue(res_empty.get("ok"))
        self.assertEqual(res_empty.get("segments"), [])

        # 非法采样率返回结构化错误
        res_bad = tg_bridge.detect_speech_segments_vad_v2(pcm, 0)
        self.assertFalse(res_bad.get("ok"))
        self.assertTrue(res_bad.get("error"))

    def test_align_split_seg_v2_with_context_and_priors(self) -> None:
        sr = 16000
        # 在 [0.75, 1.85] 内放 3 个音节，两侧各留 >=0.75s 上下文满足 SegNetV2 ±0.65s 感受野
        pcm = _synth_speech_syllables(
            sample_rate=sr,
            total_sec=2.7,
            syllable_spans=((0.75, 1.08, 170.0), (1.10, 1.44, 215.0), (1.46, 1.85, 160.0)),
        )
        priors = smart_split_priors.analyze_text_split_priors("普通话", expected_count=3)
        self.assertEqual(priors["granularity"], "syllable")
        self.assertEqual(len(priors["duration_weights"]), 3)

        res = tg_bridge.align_split_boundaries_seg_v2(
            pcm,
            sr,
            unit_count=3,
            start_sec=0.75,
            end_sec=1.85,
            duration_weights=priors["duration_weights"],
            acoustic_classes=priors["acoustic_classes"],
            granularity=priors["granularity"],
        )
        self.assertTrue(res.get("ok"), msg=f"SegV2 failed: {res}")
        self.assertTrue(res.get("usedNeural"), msg=f"Expected neural split: {res}")
        self.assertIsNone(res.get("fallbackReason"))

        boundaries = res["boundaries"]
        chars_bounds = res["charsBounds"]
        self.assertEqual(len(boundaries), 2)
        self.assertEqual(len(chars_bounds), 3)
        self.assertAlmostEqual(chars_bounds[0][0], 0.75, places=6)
        self.assertAlmostEqual(chars_bounds[-1][1], 1.85, places=6)
        self.assertLess(0.75, boundaries[0])
        self.assertLess(boundaries[0], boundaries[1])
        self.assertLess(boundaries[1], 1.85)
        for i in range(len(chars_bounds) - 1):
            self.assertAlmostEqual(chars_bounds[i][1], chars_bounds[i + 1][0], places=9)
        self.assertGreaterEqual(res["confidence"], 0.0)
        self.assertLessEqual(res["confidence"], 1.0)

        # phone 粒度 + 单单元 + allowFallback=False 检查
        phone_priors = smart_split_priors.analyze_text_split_priors("p/a/t")
        res_phone = tg_bridge.align_split_boundaries_seg_v2(
            pcm,
            sr,
            unit_count=len(phone_priors["units"]),
            start_sec=0.75,
            end_sec=1.10,
            duration_weights=phone_priors["duration_weights"],
            acoustic_classes=phone_priors["acoustic_classes"],
            granularity=phone_priors["granularity"],
        )
        self.assertTrue(res_phone.get("ok"), msg=f"Phone SegV2 failed: {res_phone}")
        self.assertEqual(len(res_phone["charsBounds"]), 3)

        res_single = tg_bridge.align_split_boundaries_seg_v2(
            pcm, sr, unit_count=1, start_sec=0.75, end_sec=1.10
        )
        self.assertTrue(res_single.get("ok"))
        self.assertEqual(res_single["boundaries"], [])
        self.assertEqual(len(res_single["charsBounds"]), 1)

        # 时长过短时，allow_fallback=False 返回 ok=False
        res_no_fb = tg_bridge.align_split_boundaries_seg_v2(
            pcm, sr, unit_count=3, start_sec=0.75, end_sec=0.77, allow_fallback=False
        )
        self.assertFalse(res_no_fb.get("ok"))
        self.assertTrue(res_no_fb.get("error"))

    def test_snap_boundary_seg_v2_respects_bounds(self) -> None:
        sr = 16000
        pcm = _synth_speech_syllables(
            sample_rate=sr,
            total_sec=2.6,
            syllable_spans=((0.80, 1.18, 175.0), (1.20, 1.65, 225.0)),
        )
        res = tg_bridge.snap_boundary_to_acoustic_edge_seg_v2(
            pcm,
            sr,
            target_time=1.17,
            min_time=1.05,
            max_time=1.35,
            max_snap_sec=0.08,
        )
        self.assertTrue(res.get("ok"), msg=f"Snap failed: {res}")
        self.assertAlmostEqual(res["originalTime"], 1.17, places=6)
        self.assertGreaterEqual(res["snappedTime"], 1.05)
        self.assertLessEqual(res["snappedTime"], 1.35)
        self.assertAlmostEqual(
            res["deltaMs"], (res["snappedTime"] - 1.17) * 1000.0, places=4
        )
        self.assertIsInstance(res["snapped"], bool)
        self.assertGreaterEqual(res["confidence"], 0.0)

        # 非法区间返回结构化错误
        res_bad = tg_bridge.snap_boundary_to_acoustic_edge_seg_v2(
            pcm, sr, target_time=1.0, min_time=1.5, max_time=1.2
        )
        self.assertFalse(res_bad.get("ok"))
        self.assertTrue(res_bad.get("error"))


class TestSmartSplitPriors(unittest.TestCase):
    def test_hanzi_multichar_defaults_to_syllable(self) -> None:
        res = smart_split_priors.analyze_text_split_priors("我的普通话")
        self.assertEqual(res["granularity"], "syllable")
        self.assertEqual(res["units"], ["我", "的", "普", "通", "话"])
        self.assertEqual(len(res["duration_weights"]), 5)
        self.assertEqual(res["acoustic_classes"], ["syllable"] * 5)
        # 轻声虚词 "的" 时长先验小于实词
        self.assertLess(res["duration_weights"][1], res["duration_weights"][0])
        # 末音节拉长先验 (1.04 * 1.16)
        self.assertGreater(res["duration_weights"][-1], res["duration_weights"][0])

    def test_explicit_slash_phonemes_detect_phone_granularity(self) -> None:
        res = smart_split_priors.analyze_text_split_priors("tɕʰ/y/ə/n")
        self.assertEqual(res["granularity"], "phone")
        self.assertEqual(res["units"], ["tɕʰ", "y", "ə", "n"])
        self.assertEqual(
            res["acoustic_classes"],
            ["voiceless-obs", "vowel", "vowel", "nasal-liquid"],
        )
        self.assertEqual(len(res["duration_weights"]), 4)

    def test_pure_ipa_string_detects_phone_granularity(self) -> None:
        res = smart_split_priors.analyze_text_split_priors("/tɕʰiŋ/")
        self.assertEqual(res["granularity"], "phone")
        self.assertEqual(res["units"], ["tɕʰ", "i", "ŋ"])
        self.assertEqual(
            res["acoustic_classes"], ["voiceless-obs", "vowel", "nasal-liquid"]
        )

        res_tie = smart_split_priors.analyze_text_split_priors("[t͡sʰaː]")
        self.assertEqual(res_tie["granularity"], "phone")
        self.assertEqual(res_tie["units"], ["t͡sʰ", "aː"])
        self.assertEqual(res_tie["acoustic_classes"], ["voiceless-obs", "vowel"])
        # 长元音权重高于塞擦音
        self.assertGreater(res_tie["duration_weights"][1], res_tie["duration_weights"][0])

    def test_pinyin_and_tone_anchored_syllables(self) -> None:
        py = smart_split_priors.analyze_text_split_priors("zhōngguó")
        self.assertEqual(py["granularity"], "syllable")
        self.assertEqual(py["units"], ["zhōng", "guó"])

        toned = smart_split_priors.analyze_text_split_priors("tɕʰyən˥miɛn˧˥")
        self.assertEqual(toned["granularity"], "syllable")
        self.assertEqual(toned["units"], ["tɕʰyən˥", "miɛn˧˥"])

        # expected_count 匹配音素候选时自动切换
        toned_phones = smart_split_priors.analyze_text_split_priors(
            "tɕʰyən˥miɛn˧˥", expected_count=8
        )
        self.assertEqual(toned_phones["granularity"], "phone")
        self.assertEqual(len(toned_phones["units"]), 8)

    def test_expected_count_exact_and_smooth_alignment(self) -> None:
        # 含空格汉字串在 expected_count=4 时自动匹配按单字候选
        res_match = smart_split_priors.analyze_text_split_priors("你好 世界", expected_count=4)
        self.assertEqual(res_match["units"], ["你", "好", "世", "界"])
        self.assertEqual(res_match["granularity"], "syllable")

        # 单元数不匹配时（缩减 & 扩展 & 空文本）严格保证与 expected_count 等长
        for text, count in [("你好世界", 2), ("你好", 5), ("", 3), ("p/a/t", 5)]:
            aligned = smart_split_priors.analyze_text_split_priors(text, expected_count=count)
            self.assertEqual(len(aligned["units"]), count)
            self.assertEqual(len(aligned["duration_weights"]), count)
            self.assertEqual(len(aligned["acoustic_classes"]), count)
            self.assertIn(aligned["granularity"], ("syllable", "phone"))
            self.assertTrue(all(w > 0 for w in aligned["duration_weights"]))


if __name__ == "__main__":
    unittest.main()
