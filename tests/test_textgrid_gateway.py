# -*- coding: utf-8 -*-
"""
PhonTracer TextGrid 导入统一总闸门与全格式宽容解析引擎全矩阵回归测试。

覆盖范围：
1. 全格式矩阵（Rust tg_bridge 与纯 Python AbcioTextScanner 双引擎验证）：
   - Praat Long / Short（含 TextTier/PointTier）/ Chronological / Binary (ooBinaryFile) /
     单层 IntervalTier & TextTier / 文本与二进制 .Collection。
2. 编码与行尾全矩阵：
   - UTF-8(有无 BOM) / UTF-16(BE/LE 有无 BOM) / GB18030 / CRLF / LF / 老 Mac CR。
3. 复杂语法边界：
   - `""` 双引号转义（含层名与正文）/ 多行标注（含空行、伪 `item [1]:`、`!`）/
     `!` 注释 / 科学计数法 / `--undefined--` / 无 5 位小数截断。
4. 文档诊断、`is_standard_clean`、扩展层名推荐与零黑话中文提示 (`format_friendly_notices`)。
5. 宽容段落提取 (`extract_segments_from_document`)：
   - IntervalTier & PointTier 作词层与字层、微小重叠平滑、非零起点归零平移、音频时长裁剪。
6. 导出安全转义 (`write_textgrid_safe`) 与转换器层推荐/PointTier 识别回归。
7. 仓库级防回退：确认 `modules/` 业务代码无残留未收口 `TextGrid.fromFile`。
"""
from __future__ import annotations

import json
import re
import shlex
import struct
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import textgrid

from cli import PhonTracerCLI
from modules.core import tg_bridge
from modules.core.textgrid_codec import (
    TextGridDiagnostics,
    TextGridDocument,
    TextGridParseError,
    TextGridTierInfo,
    extract_segments_from_document,
    find_interval_tier,
    format_friendly_notices,
    get_registered_engines,
    is_interval_tier,
    is_point_tier,
    load_textgrid,
    load_textgrid_document,
    register_textgrid_engine,
    resolve_standard_tiers,
    unregister_textgrid_engine,
)
from modules.export_service.textgrid_io import (
    extract_wordlist_from_textgrid,
    write_textgrid_safe,
)
from modules.wordlist.textgrid_converter_core import (
    inspect_textgrid,
    recommend_tier_names,
)

FORBIDDEN_UI_JARGON = (
    "xmin",
    "xmax",
    "IntervalTier",
    "PointTier",
    "QA",
    "strict",
    "tg-core",
    "inner_splits",
    "out_of_domain",
)


def _sample_long_textgrid_text(
    *,
    words_name: str = "words",
    chars_name: str = "chars",
    groups_name: str = "groups",
    word_mark: str = "卡达",
    group_mark: str = "阴平+去声",
) -> str:
    return (
        'File type = "ooTextFile"\n'
        'Object class = "TextGrid"\n'
        "\n"
        "xmin = 0\n"
        "xmax = 1.0\n"
        "tiers? <exists>\n"
        "size = 3\n"
        "item []:\n"
        "    item [1]:\n"
        '        class = "IntervalTier"\n'
        f'        name = "{groups_name}"\n'
        "        xmin = 0\n"
        "        xmax = 1.0\n"
        "        intervals: size = 1\n"
        "        intervals [1]:\n"
        "            xmin = 0\n"
        "            xmax = 1.0\n"
        f'            text = "{group_mark}"\n'
        "    item [2]:\n"
        '        class = "IntervalTier"\n'
        f'        name = "{words_name}"\n'
        "        xmin = 0\n"
        "        xmax = 1.0\n"
        "        intervals: size = 1\n"
        "        intervals [1]:\n"
        "            xmin = 0.1\n"
        "            xmax = 0.9\n"
        f'            text = "{word_mark}"\n'
        "    item [3]:\n"
        '        class = "IntervalTier"\n'
        f'        name = "{chars_name}"\n'
        "        xmin = 0\n"
        "        xmax = 1.0\n"
        "        intervals: size = 2\n"
        "        intervals [1]:\n"
        "            xmin = 0.1\n"
        "            xmax = 0.45\n"
        '            text = "卡"\n'
        "        intervals [2]:\n"
        "            xmin = 0.55\n"
        "            xmax = 0.9\n"
        '            text = "达"\n'
    )


def _build_praat_binary_textgrid_bytes() -> bytes:
    """构造合法的 Praat `ooBinaryFile` TextGrid 二进制字节流（含中文标注）。"""

    def w8(s: str) -> bytes:
        b = s.encode("ascii")
        return struct.pack(">B", len(b)) + b

    def w16_text(s: str) -> bytes:
        # Praat binary UTF-16BE 标记：0xFFFF + u16 char count + utf-16-be payload
        if all(ord(c) < 128 for c in s):
            b = s.encode("ascii")
            return struct.pack(">H", len(b)) + b
        encoded = s.encode("utf-16-be")
        return struct.pack(">HH", 0xFFFF, len(encoded) // 2) + encoded

    parts = [
        b"ooBinaryFile",
        w8("TextGrid"),
        struct.pack(">dd", 0.0, 1.0),
        struct.pack(">B", 1),  # tiers? <exists>
        struct.pack(">i", 1),  # 1 tier
        w8("IntervalTier"),
        w16_text("words"),
        struct.pack(">dd", 0.0, 1.0),
        struct.pack(">i", 1),  # 1 interval
        struct.pack(">dd", 0.125, 0.875),
        w16_text("二进制词条"),
    ]
    return b"".join(parts)


def _assert_zero_jargon(notices):
    assert notices
    for item in notices:
        assert item["level"] in {"ok", "info", "warn"}
        text = item["text"]
        assert isinstance(text, str) and text.strip()
        for bad in FORBIDDEN_UI_JARGON:
            assert bad.lower() not in text.lower(), f"发现技术黑话 {bad!r}：{text}"


# ---------------------------------------------------------------------------
# 1. 编码与行尾全矩阵
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("encoding", "bom", "newline"),
    [
        ("utf-8", b"", "\n"),
        ("utf-8", b"\xef\xbb\xbf", "\r\n"),
        ("utf-16-be", b"\xfe\xff", "\n"),
        ("utf-16-le", b"\xff\xfe", "\r\n"),
        ("utf-16-be", b"", "\n"),
        ("utf-16-le", b"", "\n"),
        ("gb18030", b"", "\r\n"),
        ("utf-8", b"", "\r"),  # 老 Mac CR-only 换行
    ],
)
@pytest.mark.parametrize("prefer_bridge", [True, False])
def test_load_textgrid_encoding_and_newline_matrix(tmp_path, encoding, bom, newline, prefer_bridge):
    tg_path = tmp_path / f"matrix_{encoding}_{len(bom)}_{ord(newline[0])}.TextGrid"
    text = _sample_long_textgrid_text().replace("\n", newline)
    tg_path.write_bytes(bom + text.encode(encoding))

    for arg in (tg_path, str(tg_path)):
        doc = load_textgrid_document(arg, prefer_bridge=prefer_bridge)
        assert isinstance(doc, TextGridDocument)
        assert isinstance(doc.tg, textgrid.TextGrid)
        assert doc.xmin == pytest.approx(0.0)
        assert doc.xmax == pytest.approx(1.0)
        assert len(doc.tiers) == 3
        assert doc.is_standard_clean is True
        if prefer_bridge and tg_bridge.is_tg_bridge_available():
            assert doc.used_bridge is True
        else:
            assert doc.used_bridge is False

        words, chars, groups = resolve_standard_tiers(doc.tg)
        assert is_interval_tier(words)
        assert is_interval_tier(chars)
        assert is_interval_tier(groups)
        assert [iv.mark for iv in words if iv.mark.strip()] == ["卡达"]
        assert [iv.mark for iv in groups if iv.mark.strip()] == ["阴平+去声"]
        assert [iv.mark for iv in chars if iv.mark.strip()] == ["卡", "达"]


# ---------------------------------------------------------------------------
# 2. 全格式矩阵：Short(含 PointTier) / Chronological / Binary / 单层 / Collection
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("prefer_bridge", [True, False])
def test_parse_short_textgrid_with_point_tier(tmp_path, prefer_bridge):
    short_tg = (
        'File type = "ooTextFile"\n'
        'Object class = "TextGrid"\n'
        "\n"
        "0\n"
        "1.2\n"
        "<exists>\n"
        "2\n"
        '"IntervalTier"\n'
        '"words"\n'
        "0\n"
        "1.2\n"
        "2\n"
        "0\n"
        "0.6\n"
        '"你好"\n'
        "0.6\n"
        "1.2\n"
        '"世界"\n'
        '"TextTier"\n'
        '"tones"\n'
        "0\n"
        "1.2\n"
        "2\n"
        "0.3\n"
        '"H*"\n'
        "0.9\n"
        '"L%"\n'
    )
    path = tmp_path / "short_with_points.TextGrid"
    path.write_text(short_tg, encoding="utf-8")

    doc = load_textgrid_document(path, prefer_bridge=prefer_bridge)
    assert len(doc.tiers) == 2
    assert doc.tiers[0] == TextGridTierInfo("words", "interval", 2, 2, 0.0, 1.2)
    assert doc.tiers[1] == TextGridTierInfo("tones", "point", 2, 2, 0.0, 1.2)
    assert is_point_tier(doc.tg.tiers[1])
    pts = [(pt.time, pt.mark) for pt in doc.tg.tiers[1]]
    assert pts == [(0.3, "H*"), (0.9, "L%")]


@pytest.mark.parametrize("prefer_bridge", [True, False])
def test_parse_chronological_textgrid(tmp_path, prefer_bridge):
    chrono = (
        '"Praat chronological TextGrid text file"\n'
        "0 1.5   ! Time domain.\n"
        "2   ! Number of tiers.\n"
        '"IntervalTier" "words" 0 1.5\n'
        '"TextTier" "events" 0 1.5\n'
        "1 0 0.7\n"
        '"甲乙"\n'
        "2 0.35\n"
        '"split"\n'
        "1 0.7 1.5\n"
        '"丙丁"\n'
    )
    path = tmp_path / "chrono.TextGrid"
    path.write_text(chrono, encoding="utf-8")

    doc = load_textgrid_document(path, prefer_bridge=prefer_bridge)
    assert doc.used_bridge is (prefer_bridge and tg_bridge.is_tg_bridge_available())
    assert len(doc.tiers) == 2
    assert [iv.mark for iv in doc.tg.tiers[0]] == ["甲乙", "丙丁"]
    assert [(pt.time, pt.mark) for pt in doc.tg.tiers[1]] == [(0.35, "split")]


def test_parse_praat_binary_textgrid_via_rust_bridge(tmp_path):
    assert tg_bridge.is_tg_bridge_available(), "本环境应存在编译好的 tg_bridge 动态库"
    bin_path = tmp_path / "binary_valid.TextGrid"
    bin_path.write_bytes(_build_praat_binary_textgrid_bytes())

    doc = load_textgrid_document(bin_path, prefer_bridge=True)
    assert doc.used_bridge is True
    assert doc.source_encoding == "binary"
    assert len(doc.tiers) == 1
    assert doc.tiers[0].name == "words"
    segs = extract_segments_from_document(doc)
    assert len(segs) == 1
    assert segs[0]["label"] == "二进制词条"
    assert segs[0]["start"] == pytest.approx(0.125)
    assert segs[0]["end"] == pytest.approx(0.875)


@pytest.mark.parametrize("prefer_bridge", [True, False])
def test_parse_standalone_tier_and_text_collection(tmp_path, prefer_bridge):
    standalone_iv = (
        'File type = "ooTextFile"\n'
        'Object class = "IntervalTier"\n'
        "\n"
        "0\n"
        "1.0\n"
        "1\n"
        "0.2\n"
        "0.8\n"
        '"单层词"\n'
    )
    p1 = tmp_path / "single.IntervalTier"
    p1.write_text(standalone_iv, encoding="utf-8")
    doc1 = load_textgrid_document(p1, prefer_bridge=prefer_bridge)
    assert len(doc1.tiers) == 1
    assert [iv.mark for iv in doc1.tg.tiers[0]] == ["单层词"]

    collection_txt = (
        'File type = "ooTextFile"\n'
        'Object class = "Collection"\n'
        "\n"
        "size = 1\n"
        "item []:\n"
        "    item [1]:\n"
        '        class = "TextGrid"\n'
        '        name = "col_tg"\n'
        "        xmin = 0\n"
        "        xmax = 1.0\n"
        "        tiers? <exists>\n"
        "        size = 1\n"
        "        item []:\n"
        "            item [1]:\n"
        '                class = "IntervalTier"\n'
        '                name = "words"\n'
        "                xmin = 0\n"
        "                xmax = 1.0\n"
        "                intervals: size = 1\n"
        "                intervals [1]:\n"
        "                    xmin = 0.1\n"
        "                    xmax = 0.9\n"
        '                    text = "集合内词条"\n'
    )
    p2 = tmp_path / "sample.Collection"
    p2.write_text(collection_txt, encoding="utf-8")
    doc2 = load_textgrid_document(p2, prefer_bridge=prefer_bridge)
    assert len(doc2.tiers) == 1
    assert [iv.mark for iv in doc2.tg.tiers[0]] == ["集合内词条"]


# ---------------------------------------------------------------------------
# 3. 复杂语法："" 转义 / 多行文本 / ! 注释 / 科学计数法 / --undefined-- / 完整浮点精度
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("prefer_bridge", [True, False])
def test_syntax_torture_quotes_multiline_comments_sci_and_precision(tmp_path, prefer_bridge):
    content = (
        'File type = "ooTextFile"\n'
        'Object class = "TextGrid"\n'
        "! 顶层注释行\n"
        "xmin = 0 ! 行内注释\n"
        "xmax = 1.5e0\n"
        "tiers? <exists>\n"
        "size = 1\n"
        "item []:\n"
        "    item [1]: ! 层头注释\n"
        '        class = "IntervalTier"\n'
        '        name = "words ""quoted"""\n'
        "        xmin = 0\n"
        "        xmax = 1.5\n"
        "        intervals: size = 2\n"
        "        intervals [1]:\n"
        "            xmin = 1.23456789e-1\n"
        "            xmax = 0.654321987\n"
        '            text = "第一行 ""引号""\n'
        "\n"
        'item [99]: ! 假注释\n'
        '第二行"\n'
        "        intervals [2]:\n"
        "            xmin = 0.654321987\n"
        "            xmax = 1.5\n"
        '            text = "尾段"\n'
    )
    path = tmp_path / "torture.TextGrid"
    path.write_text(content, encoding="utf-8")

    tg = load_textgrid(path, prefer_bridge=prefer_bridge)
    assert len(tg.tiers) == 1
    assert tg.tiers[0].name == 'words "quoted"'
    iv0 = tg.tiers[0][0]
    assert iv0.minTime == pytest.approx(0.123456789, rel=1e-9, abs=1e-12)
    assert iv0.maxTime == pytest.approx(0.654321987, rel=1e-9, abs=1e-12)
    assert iv0.mark == '第一行 "引号"\n\nitem [99]: ! 假注释\n第二行'


def test_python_fallback_handles_undefined_and_no_space_assignments(tmp_path):
    content = (
        'File type = "ooTextFile"\n'
        'Object class = "TextGrid"\n'
        "xmin=0\n"
        "xmax=1.0\n"
        "tiers? <exists>\n"
        "size=1\n"
        "item []:\n"
        "    item [1]:\n"
        '        class="IntervalTier"\n'
        '        name="words"\n'
        "        xmin=--undefined--\n"
        "        xmax=1.0\n"
        "        intervals: size=1\n"
        "        intervals[1]:\n"
        "            xmin=0.1\n"
        "            xmax=0.9\n"
        '            text="紧贴等号"\n'
    )
    path = tmp_path / "nospace.TextGrid"
    path.write_text(content, encoding="utf-8")

    tg = load_textgrid(path, prefer_bridge=False)
    assert tg.tiers[0][0].mark == "紧贴等号"
    assert tg.tiers[0][0].minTime == pytest.approx(0.1)


# ---------------------------------------------------------------------------
# 4. 诊断、层名自动推荐、is_standard_clean 与零黑话中文提示
# ---------------------------------------------------------------------------

def test_diagnostics_tier_recommendation_and_zero_jargon_notices(tmp_path):
    messy_tg = (
        'File type = "ooTextFile"\n'
        'Object class = "TextGrid"\n'
        "\n"
        "xmin = 10.0\n"
        "xmax = 12.0\n"
        "tiers? <exists>\n"
        "size = 3\n"
        "item []:\n"
        "    item [1]:\n"
        '        class = "IntervalTier"\n'
        '        name = "tone"\n'
        "        xmin = 10.0\n"
        "        xmax = 12.0\n"
        "        intervals: size = 1\n"
        "        intervals [1]:\n"
        "            xmin = 10.0\n"
        "            xmax = 12.0\n"
        '            text = "去声"\n'
        "    item [2]:\n"
        '        class = "IntervalTier"\n'
        '        name = "ort"\n'
        "        xmin = 10.0\n"
        "        xmax = 12.0\n"
        "        intervals: size = 4\n"
        "        intervals [1]:\n"
        "            xmin = 10.1\n"
        "            xmax = 10.6\n"
        '            text = "卡达"\n'
        "        intervals [2]:\n"
        "            xmin = 10.59\n"
        "            xmax = 11.2\n"
        '            text = "巴飞"\n'
        "        intervals [3]:\n"
        "            xmin = 11.2\n"
        "            xmax = 11.2\n"
        '            text = "零长"\n'
        "        intervals [4]:\n"
        "            xmin = 11.3\n"
        "            xmax = 11.302\n"
        '            text = "微段"\n'
        "    item [3]:\n"
        '        class = "IntervalTier"\n'
        '        name = "phones"\n'
        "        xmin = 10.0\n"
        "        xmax = 12.0\n"
        "        intervals: size = 2\n"
        "        intervals [1]:\n"
        "            xmin = 10.1\n"
        "            xmax = 10.35\n"
        '            text = "k"\n'
        "        intervals [2]:\n"
        "            xmin = 10.35\n"
        "            xmax = 10.6\n"
        '            text = "a"\n'
    )
    path = tmp_path / "mfa_messy.TextGrid"
    path.write_text(messy_tg, encoding="utf-8")

    doc = load_textgrid_document(path, audio_duration=1.1)
    assert doc.recommended_word_tier == "ort"
    assert doc.recommended_char_tier == "phones"
    assert doc.recommended_group_tier == "tone"
    assert doc.is_standard_clean is False

    diag = doc.diagnostics
    assert isinstance(diag, TextGridDiagnostics)
    assert diag.has_nonzero_xmin is True
    assert diag.overlap_count >= 1
    assert diag.tiny_overlap_count >= 1
    assert diag.zero_duration_count >= 1
    assert diag.micro_segment_count >= 1
    assert diag.gap_count >= 1
    assert diag.exceeds_audio_count >= 1

    notices_warn = format_friendly_notices(
        doc,
        audio_duration=1.1,
        fix_overlaps=False,
        shift_nonzero_xmin=False,
        clamp_to_audio=False,
    )
    _assert_zero_jargon(notices_warn)
    assert any(n["level"] == "warn" for n in notices_warn)

    notices_fixed = format_friendly_notices(
        doc,
        audio_duration=1.1,
        fix_overlaps=True,
        shift_nonzero_xmin=True,
        clamp_to_audio=True,
    )
    _assert_zero_jargon(notices_fixed)
    assert all(n["level"] != "warn" for n in notices_fixed)

    # 启用归零平移 + 平滑重叠 + 裁剪到 1.1s 音频
    segs = extract_segments_from_document(
        doc,
        audio_duration=1.1,
        fix_overlaps=True,
        shift_nonzero_xmin=True,
        clamp_to_audio=True,
    )
    # 第 3 段零长被过滤，第 4 段 1.3~1.302 超出 1.1s 被过滤，剩下前两段且无重叠
    assert [s["label"] for s in segs] == ["卡达", "巴飞"]
    assert segs[0]["group"] == "去声"
    assert segs[0]["from_textgrid"] is True
    assert segs[0]["start"] == pytest.approx(0.1)
    assert segs[0]["end"] == pytest.approx(0.595)
    assert segs[1]["start"] == pytest.approx(0.595)
    assert segs[1]["end"] == pytest.approx(1.1)
    assert segs[0]["chars_bounds"] == [pytest.approx([0.1, 0.35]), pytest.approx([0.35, 0.595])]
    assert segs[0]["inner_splits"] == [pytest.approx(0.35)]

    # 显式禁用 char / group 层时应退回音节均分与默认分组
    segs_plain = extract_segments_from_document(
        doc,
        char_tier_name="自动切分",
        group_tier_name="默认分组",
        audio_duration=1.1,
        shift_nonzero_xmin=True,
    )
    assert segs_plain[0]["group"] == "导入内容"
    assert len(segs_plain[0]["chars_bounds"]) == 2
    assert segs_plain[0]["inner_splits"] == [pytest.approx((0.1 + 0.595) / 2.0)]


# ---------------------------------------------------------------------------
# 5. PointTier 作词层与字层提取
# ---------------------------------------------------------------------------

def test_extract_segments_supports_point_tier_as_word_and_char_tier(tmp_path):
    pt_tg = (
        'File type = "ooTextFile"\n'
        'Object class = "TextGrid"\n'
        "\n"
        "xmin = 0\n"
        "xmax = 1.0\n"
        "tiers? <exists>\n"
        "size = 2\n"
        "item []:\n"
        "    item [1]:\n"
        '        class = "TextTier"\n'
        '        name = "word_pts"\n'
        "        xmin = 0\n"
        "        xmax = 1.0\n"
        "        points: size = 3\n"
        "        points [1]:\n"
        "            number = 0.1\n"
        '            mark = "卡达"\n'
        "        points [2]:\n"
        "            number = 0.6\n"
        '            mark = "巴"\n'
        "        points [3]:\n"
        "            number = 0.9\n"
        '            mark = ""\n'
        "    item [2]:\n"
        '        class = "TextTier"\n'
        '        name = "char_splits"\n'
        "        xmin = 0\n"
        "        xmax = 1.0\n"
        "        points: size = 1\n"
        "        points [1]:\n"
        "            number = 0.32\n"
        '            mark = "|"\n'
    )
    path = tmp_path / "points_only.TextGrid"
    path.write_text(pt_tg, encoding="utf-8")

    doc = load_textgrid_document(path)
    assert doc.is_standard_clean is False
    assert doc.recommended_word_tier == "word_pts"
    notices = format_friendly_notices(doc)
    _assert_zero_jargon(notices)
    assert any("标记点" in n["text"] for n in notices)

    segs = extract_segments_from_document(
        doc,
        word_tier_name="word_pts",
        char_tier_name="char_splits",
    )
    assert len(segs) == 2
    assert segs[0]["label"] == "卡达"
    assert segs[0]["start"] == pytest.approx(0.1)
    assert segs[0]["end"] == pytest.approx(0.6)
    assert segs[0]["inner_splits"] == [pytest.approx(0.32)]
    assert segs[0]["chars_bounds"] == [pytest.approx([0.1, 0.32]), pytest.approx([0.32, 0.6])]
    assert segs[1]["label"] == "巴"
    assert segs[1]["start"] == pytest.approx(0.6)
    assert segs[1]["end"] == pytest.approx(0.9)


# ---------------------------------------------------------------------------
# 6. 非法/二进制头友好报错、降级回退与可插拔引擎挂钩
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("filename", "payload", "expected_keyword"),
    [
        ("corrupt_binary_praat.TextGrid", b"ooBinaryFile\x00\x08TextGrid\x00\x00\x00", "ooBinaryFile"),
        ("fake_wav.TextGrid", b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00", "WAV"),
        ("fake_png.TextGrid", b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR", "PNG"),
        ("fake_zip.TextGrid", b"PK\x03\x04\x14\x00\x00\x00\x08\x00", "ZIP"),
        ("nul_garbage.TextGrid", b"not_a_tg\x00\x01\x02\x03\xff\xfe", "二进制"),
        ("empty.TextGrid", b"   \r\n\t  ", "为空"),
    ],
)
def test_load_textgrid_rejects_binary_and_empty_files_with_clear_chinese_error(
    tmp_path, filename, payload, expected_keyword
):
    bad_file = tmp_path / filename
    bad_file.write_bytes(payload)

    with pytest.raises(TextGridParseError) as exc_info:
        load_textgrid(bad_file)

    msg = str(exc_info.value)
    assert expected_keyword in msg
    assert isinstance(exc_info.value, ValueError)


def test_load_textgrid_missing_and_directory_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_textgrid(tmp_path / "does_not_exist.TextGrid")

    with pytest.raises(TextGridParseError, match="目录"):
        load_textgrid(tmp_path)


def test_bridge_failure_gracefully_falls_back_to_python_parser(tmp_path):
    tg_path = tmp_path / "fallback.TextGrid"
    tg_path.write_text(_sample_long_textgrid_text(), encoding="utf-8")

    with mock.patch.object(
        tg_bridge,
        "parse_textgrid_bytes_via_bridge",
        side_effect=RuntimeError("simulated dll failure"),
    ):
        doc = load_textgrid_document(tg_path, prefer_bridge=True)
        assert doc.used_bridge is False
        assert len(doc.tiers) == 3
        segs = extract_segments_from_document(doc)
        assert [s["label"] for s in segs] == ["卡达"]


def test_pluggable_bridge_engine_hook_and_fallback(tmp_path):
    tg_path = tmp_path / "hook.TextGrid"
    tg_path.write_text(_sample_long_textgrid_text(), encoding="utf-8")

    # prefer_bridge=False 跳过自定义 bridge，走内置 Python 引擎
    tg_py = load_textgrid(tg_path, prefer_bridge=False)
    assert isinstance(tg_py, textgrid.TextGrid)

    calls = []
    sentinel = object()

    def fake_bridge(path: str, *, strict: bool = False):
        calls.append((path, strict))
        return sentinel

    register_textgrid_engine("bridge", fake_bridge)
    try:
        assert "bridge" in get_registered_engines()
        assert isinstance(load_textgrid(tg_path, prefer_bridge=False), textgrid.TextGrid)
        assert calls == []

        bin_path = tmp_path / "bin_for_bridge.TextGrid"
        bin_path.write_bytes(b"ooBinaryFile\x00TextGrid")
        res = load_textgrid(bin_path, strict=True, prefer_bridge=True)
        assert res is sentinel
        assert calls == [(str(bin_path), True)]
    finally:
        unregister_textgrid_engine("bridge")


# ---------------------------------------------------------------------------
# 7. 标准层名、CLI 兼容性、安全导出与转换器升级回归
# ---------------------------------------------------------------------------

def test_resolve_standard_tiers_case_insensitive_singular_plural_and_point_tier_filtering():
    tg = textgrid.TextGrid(maxTime=1.0)
    pt = textgrid.PointTier(name="words", minTime=0.0, maxTime=1.0)
    pt.add(0.5, "marker")
    tg.append(pt)

    g_tier = textgrid.IntervalTier(name="  GROUP ", minTime=0.0, maxTime=1.0)
    g_tier.add(0.0, 1.0, "组A")
    w_tier = textgrid.IntervalTier(name="Word", minTime=0.0, maxTime=1.0)
    w_tier.add(0.1, 0.9, "测试")
    c_tier = textgrid.IntervalTier(name="CHAR", minTime=0.0, maxTime=1.0)
    c_tier.add(0.1, 0.5, "测")
    c_tier.add(0.5, 0.9, "试")
    tg.append(g_tier)
    tg.append(w_tier)
    tg.append(c_tier)

    resolved = resolve_standard_tiers(tg)
    assert resolved.words is w_tier
    assert resolved.chars is c_tier
    assert resolved.groups is g_tier
    assert find_interval_tier(tg, ("words", "word")) is w_tier


def test_resolve_standard_tiers_fallback_to_first_interval_tier():
    tg = textgrid.TextGrid(maxTime=1.0)
    pt = textgrid.PointTier(name="events", minTime=0.0, maxTime=1.0)
    pt.add(0.2, "click")
    custom = textgrid.IntervalTier(name="utterances", minTime=0.0, maxTime=1.0)
    custom.add(0.1, 0.8, "你好")
    tg.append(pt)
    tg.append(custom)

    resolved = resolve_standard_tiers(tg)
    assert resolved.words is custom
    assert resolved.chars is None
    assert resolved.groups is None

    no_fallback = resolve_standard_tiers(tg, fallback_first_interval=False)
    assert no_fallback.words is None


def test_extract_wordlist_and_cli_apply_textgrid_accept_uppercase_singular_tiers(tmp_path, capsys):
    tg_path = tmp_path / "singular_upper.TextGrid"
    tg_path.write_text(
        _sample_long_textgrid_text(
            words_name="WORD",
            chars_name="CHAR",
            groups_name="GROUP",
            word_mark="卡达",
            group_mark="阴平+去声",
        ),
        encoding="utf-8",
    )

    wordlist_text = extract_wordlist_from_textgrid(str(tg_path))
    assert "【阴平+去声】" in wordlist_text
    assert "卡达" in wordlist_text

    import parselmouth

    sr = 16000
    t = np.arange(sr) / sr
    samples = 0.5 * np.sin(2.0 * np.pi * 220.0 * t)
    snd = parselmouth.Sound(samples, sampling_frequency=sr)

    cli = PhonTracerCLI(quiet=True, json_mode=True)
    cli.mode = "long"
    cli.long_snd = snd
    cli._after_state_change = lambda _action: None

    quoted = shlex.quote(str(tg_path).replace("\\", "/"))
    cli.do_apply_textgrid(quoted)

    output = capsys.readouterr().out.strip().splitlines()[-1]
    payload = json.loads(output)
    assert payload["success"] is True
    assert payload["processed"] == 1
    assert payload["total"] == 1
    assert len(cli.items) == 1
    assert cli.groups == ["阴平+去声"]
    only_item = next(iter(cli.items.values()))
    assert only_item["label"] == "卡达"
    assert only_item["group"] == "阴平+去声"
    assert len(only_item["chars_bounds"]) == 2
    assert only_item["chars_bounds"][0] == pytest.approx([0.1, 0.45])
    assert only_item["chars_bounds"][1] == pytest.approx([0.55, 0.9])


def test_write_textgrid_safe_escapes_tier_name_and_preserves_precision(tmp_path):
    tg = textgrid.TextGrid(minTime=0.0, maxTime=1.0)
    tier = textgrid.IntervalTier(name='词层 "A"', minTime=0.0, maxTime=1.0)
    tier.add(0.12345678, 0.87654321, '标注 "引号"')
    tg.append(tier)

    out_path = tmp_path / "safe_export.TextGrid"
    write_textgrid_safe(tg, out_path)

    reloaded = load_textgrid(out_path)
    assert reloaded.tiers[0].name == '词层 "A"'
    iv = reloaded.tiers[0][0]
    assert iv.mark == '标注 "引号"'
    assert iv.minTime == pytest.approx(0.12345678, rel=1e-9, abs=1e-12)
    assert iv.maxTime == pytest.approx(0.87654321, rel=1e-9, abs=1e-12)


def test_converter_inspect_and_recommend_support_mfa_aliases_and_point_tiers(tmp_path):
    tg_path = tmp_path / "mfa_point.TextGrid"
    tg_path.write_text(
        'File type = "ooTextFile"\n'
        'Object class = "TextGrid"\n'
        "\n"
        "xmin = 0\n"
        "xmax = 1.0\n"
        "tiers? <exists>\n"
        "size = 4\n"
        "item []:\n"
        "    item [1]:\n"
        '        class = "IntervalTier"\n'
        '        name = "tone"\n'
        "        xmin = 0\n"
        "        xmax = 1.0\n"
        "        intervals: size = 1\n"
        "        intervals [1]:\n"
        "            xmin = 0\n"
        "            xmax = 1.0\n"
        '            text = "阴平"\n'
        "    item [2]:\n"
        '        class = "IntervalTier"\n'
        '        name = "ort"\n'
        "        xmin = 0\n"
        "        xmax = 1.0\n"
        "        intervals: size = 1\n"
        "        intervals [1]:\n"
        "            xmin = 0.1\n"
        "            xmax = 0.9\n"
        '            text = "卡"\n'
        "    item [3]:\n"
        '        class = "IntervalTier"\n'
        '        name = "phones"\n'
        "        xmin = 0\n"
        "        xmax = 1.0\n"
        "        intervals: size = 1\n"
        "        intervals [1]:\n"
        "            xmin = 0.2\n"
        "            xmax = 0.8\n"
        '            text = "a"\n'
        "    item [4]:\n"
        '        class = "TextTier"\n'
        '        name = "events"\n'
        "        xmin = 0\n"
        "        xmax = 1.0\n"
        "        points: size = 1\n"
        "        points [1]:\n"
        "            number = 0.5\n"
        '            mark = "H*"\n',
        encoding="utf-8",
    )

    summary = inspect_textgrid(str(tg_path))
    recs = recommend_tier_names(summary)
    assert recs == {"group_tier": "tone", "item_tier": "ort", "core_tier": "phones"}

    pt_info = next(t for t in summary["tiers"] if t["name"] == "events")
    assert pt_info["kind"] == "point"
    assert pt_info["type_label"] == "标记点层"
    assert pt_info["non_empty_count"] == 1
    assert pt_info["sample_labels"] == ["H*"]


# ---------------------------------------------------------------------------
# 8. 仓库级架构防回退
# ---------------------------------------------------------------------------

def test_no_unconsolidated_textgrid_fromfile_in_business_modules():
    repo_root = Path(__file__).resolve().parents[1]
    modules_dir = repo_root / "modules"
    allowed = {
        (modules_dir / "core" / "textgrid_codec.py").resolve(),
        (modules_dir / "_fallbacks" / "textgrid_fallback.py").resolve(),
    }
    pattern = re.compile(r"\bTextGrid\.fromFile\s*\(")

    offenders = []
    for py_file in modules_dir.rglob("*.py"):
        resolved = py_file.resolve()
        if resolved in allowed:
            continue
        content = py_file.read_text(encoding="utf-8", errors="ignore")
        if pattern.search(content):
            offenders.append(str(py_file.relative_to(repo_root)))

    assert offenders == [], f"发现未收口到 textgrid_codec.load_textgrid 的业务调用：{offenders}"
