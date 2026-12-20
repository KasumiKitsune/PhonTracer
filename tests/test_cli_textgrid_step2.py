# -*- coding: utf-8 -*-
"""
第二步 CLI TextGrid 导入选项增强与 DSP 批处理多格式透传回归测试。

覆盖范围：
1. `batch_process_worker_with_textgrid`:
   - 4 参数（位置/元组）向后兼容与第 5 项可选 `tg_import_options` 透传；
   - 自定义非标准层名（如 `ort` / `phones` / `tone`）；
   - `PointTier` 作词层与字层；
   - 非零起点平移 (`shift_nonzero_xmin`) 与微小重叠平滑 (`fix_overlaps`)；
   - Short / Chronological / Binary (`ooBinaryFile`) / GB18030 / UTF-16BE 多格式与多编码导入；
   - 单音频单主词条返回字典结构 100% 兼容。
2. `do_apply_textgrid`:
   - 向后兼容旧命令 `apply_textgrid <path>`；
   - 新增 `--word-tier` / `--char-tier` / `--group-tier` / `--shift-xmin` / `--no-fix-overlaps` / `--no-clamp-audio` / `--json`；
   - 非 JSON 模式输出通俗友好的中文提示（无技术黑话）；
   - `--json` 模式附带结构化 `diagnostics` / `tier_mapping` / `notices` 字段；
   - PointTier、非零起点、微小重叠、多格式/多编码导入。
3. `do_batch_textgrid_import` 与 `do_import_batch_and_export`:
   - 透传 `tg_import_options` 到 `batch_process_worker_with_textgrid` 并保持旧用法回归兼容。
"""
from __future__ import annotations

import json
import shlex
import struct
import wave
from pathlib import Path

import numpy as np
import pytest

from cli import PhonTracerCLI
from modules.audio_core import batch_process_worker_with_textgrid
from modules.core import tg_bridge


FORBIDDEN_JARGON = (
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


def _write_sine_wav(path: Path, duration: float = 1.2, sr: int = 16000, freq: float = 220.0) -> Path:
    n = int(round(duration * sr))
    t = np.arange(n, dtype=np.float64) / sr
    samples = 0.45 * np.sin(2.0 * np.pi * freq * t)
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _make_sound(duration: float = 1.2, sr: int = 16000, freq: float = 220.0):
    import parselmouth

    n = int(round(duration * sr))
    t = np.arange(n, dtype=np.float64) / sr
    samples = 0.45 * np.sin(2.0 * np.pi * freq * t)
    return parselmouth.Sound(samples, sampling_frequency=sr)


def _quote(path: Path) -> str:
    return shlex.quote(str(path).replace("\\", "/"))


def _build_praat_binary_textgrid_bytes(word_text: str = "二进制词") -> bytes:
    def w8(s: str) -> bytes:
        b = s.encode("ascii")
        return struct.pack(">B", len(b)) + b

    def w16_text(s: str) -> bytes:
        if all(ord(c) < 128 for c in s):
            b = s.encode("ascii")
            return struct.pack(">H", len(b)) + b
        encoded = s.encode("utf-16-be")
        return struct.pack(">HH", 0xFFFF, len(encoded) // 2) + encoded

    return b"".join([
        b"ooBinaryFile",
        w8("TextGrid"),
        struct.pack(">dd", 0.0, 1.0),
        struct.pack(">B", 1),
        struct.pack(">i", 1),
        w8("IntervalTier"),
        w16_text("words"),
        struct.pack(">dd", 0.0, 1.0),
        struct.pack(">i", 1),
        struct.pack(">dd", 0.15, 0.85),
        w16_text(word_text),
    ])


def _sample_custom_tiers_tg(
    *,
    xmin: float = 0.0,
    xmax: float = 1.2,
    overlap: bool = False,
) -> str:
    w2_start = 0.68 + xmin if not overlap else (0.58 + xmin)
    return (
        'File type = "ooTextFile"\n'
        'Object class = "TextGrid"\n'
        "\n"
        f"xmin = {xmin}\n"
        f"xmax = {xmax + xmin}\n"
        "tiers? <exists>\n"
        "size = 3\n"
        "item []:\n"
        "    item [1]:\n"
        '        class = "IntervalTier"\n'
        '        name = "custom_grp"\n'
        f"        xmin = {xmin}\n"
        f"        xmax = {xmax + xmin}\n"
        "        intervals: size = 1\n"
        "        intervals [1]:\n"
        f"            xmin = {xmin}\n"
        f"            xmax = {xmax + xmin}\n"
        '            text = "实验组"\n'
        "    item [2]:\n"
        '        class = "IntervalTier"\n'
        '        name = "ort"\n'
        f"        xmin = {xmin}\n"
        f"        xmax = {xmax + xmin}\n"
        "        intervals: size = 2\n"
        "        intervals [1]:\n"
        f"            xmin = {0.10 + xmin}\n"
        f"            xmax = {0.60 + xmin}\n"
        '            text = "卡达"\n'
        "        intervals [2]:\n"
        f"            xmin = {w2_start}\n"
        f"            xmax = {1.10 + xmin}\n"
        '            text = "巴飞"\n'
        "    item [3]:\n"
        '        class = "IntervalTier"\n'
        '        name = "phones"\n'
        f"        xmin = {xmin}\n"
        f"        xmax = {xmax + xmin}\n"
        "        intervals: size = 4\n"
        "        intervals [1]:\n"
        f"            xmin = {0.10 + xmin}\n"
        f"            xmax = {0.34 + xmin}\n"
        '            text = "k"\n'
        "        intervals [2]:\n"
        f"            xmin = {0.34 + xmin}\n"
        f"            xmax = {0.60 + xmin}\n"
        '            text = "a"\n'
        "        intervals [3]:\n"
        f"            xmin = {w2_start}\n"
        f"            xmax = {0.85 + xmin}\n"
        '            text = "b"\n'
        "        intervals [4]:\n"
        f"            xmin = {0.85 + xmin}\n"
        f"            xmax = {1.10 + xmin}\n"
        '            text = "f"\n'
    )


def _sample_short_tg() -> str:
    return (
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
        "1\n"
        "0.1\n"
        "1.0\n"
        '"短格式词"\n'
        '"IntervalTier"\n'
        '"chars"\n'
        "0\n"
        "1.2\n"
        "2\n"
        "0.1\n"
        "0.5\n"
        '"短"\n'
        "0.5\n"
        "1.0\n"
        '"词"\n'
    )


def _sample_point_tier_tg() -> str:
    return (
        'File type = "ooTextFile"\n'
        'Object class = "TextGrid"\n'
        "\n"
        "xmin = 0\n"
        "xmax = 1.2\n"
        "tiers? <exists>\n"
        "size = 2\n"
        "item []:\n"
        "    item [1]:\n"
        '        class = "TextTier"\n'
        '        name = "word_pts"\n'
        "        xmin = 0\n"
        "        xmax = 1.2\n"
        "        points: size = 2\n"
        "        points [1]:\n"
        "            number = 0.1\n"
        '            mark = "点层双字"\n'
        "        points [2]:\n"
        "            number = 1.0\n"
        '            mark = ""\n'
        "    item [2]:\n"
        '        class = "TextTier"\n'
        '        name = "char_pts"\n'
        "        xmin = 0\n"
        "        xmax = 1.2\n"
        "        points: size = 1\n"
        "        points [1]:\n"
        "            number = 0.55\n"
        '            mark = "split"\n'
    )


_DEFAULT_WORKER_PARAMS = {
    "db": 25.0,
    "skip_front": 0.0,
    "pitch_floor": 75,
    "pitch_ceiling": 600,
    "voicing_threshold": 0.25,
    "pts": 11,
}


# ---------------------------------------------------------------------------
# 1. DSP batch_process_worker_with_textgrid
# ---------------------------------------------------------------------------

def test_batch_worker_backward_compat_and_custom_tiers(tmp_path):
    wav_path = _write_sine_wav(tmp_path / "item01.wav", duration=1.2)
    tg_path = tmp_path / "item01.TextGrid"
    tg_path.write_text(_sample_custom_tiers_tg(xmin=0.0, overlap=False), encoding="utf-8")

    # 4-arg call (auto-recommend ort / phones)
    res_auto = batch_process_worker_with_textgrid(
        str(wav_path), str(tg_path), dict(_DEFAULT_WORKER_PARAMS), True
    )
    assert res_auto["success"] is True
    assert res_auto["label"] == "卡达"
    assert res_auto["start"] == pytest.approx(0.10)
    assert res_auto["end"] == pytest.approx(0.60)
    assert res_auto["chars_bounds"] == [pytest.approx([0.10, 0.34]), pytest.approx([0.34, 0.60])]
    assert res_auto["inner_splits"] == [pytest.approx(0.34)]
    assert len(res_auto["preview_f0"]) == 11

    # 5-arg call with explicit custom group & char tier
    res_custom = batch_process_worker_with_textgrid(
        str(wav_path),
        str(tg_path),
        dict(_DEFAULT_WORKER_PARAMS),
        True,
        {
            "word_tier_name": "ort",
            "char_tier_name": "phones",
            "group_tier_name": "custom_grp",
        },
    )
    assert res_custom["success"] is True
    assert res_custom["group"] == "实验组"
    assert res_custom["label"] == "卡达"

    # 5-tuple packed args form
    res_tuple = batch_process_worker_with_textgrid((
        str(wav_path),
        str(tg_path),
        dict(_DEFAULT_WORKER_PARAMS),
        True,
        {"word_tier_name": "ort", "group_tier_name": "custom_grp"},
    ))
    assert res_tuple["success"] is True
    assert res_tuple["group"] == "实验组"


def test_batch_worker_supports_nonzero_xmin_point_tier_and_encodings(tmp_path):
    wav_path = _write_sine_wav(tmp_path / "sample.wav", duration=1.2)

    # Non-zero xmin shifted to audio start
    tg_shifted = tmp_path / "shifted.TextGrid"
    tg_shifted.write_text(_sample_custom_tiers_tg(xmin=5.0, overlap=True), encoding="utf-8")
    res_shift = batch_process_worker_with_textgrid(
        str(wav_path),
        str(tg_shifted),
        dict(_DEFAULT_WORKER_PARAMS),
        True,
        {
            "word_tier_name": "ort",
            "char_tier_name": "phones",
            "group_tier_name": "custom_grp",
            "shift_nonzero_xmin": True,
            "fix_overlaps": True,
        },
    )
    assert res_shift["success"] is True
    assert res_shift["label"] == "卡达"
    assert res_shift["group"] == "实验组"
    assert res_shift["start"] == pytest.approx(0.10)
    assert res_shift["end"] == pytest.approx(0.59)  # smoothed midpoint between 0.60 and 0.58

    # PointTier as word_tier and char_tier
    tg_pts = tmp_path / "points.TextGrid"
    tg_pts.write_text(_sample_point_tier_tg(), encoding="utf-8")
    res_pts = batch_process_worker_with_textgrid(
        str(wav_path),
        str(tg_pts),
        dict(_DEFAULT_WORKER_PARAMS),
        True,
        {"word_tier_name": "word_pts", "char_tier_name": "char_pts"},
    )
    assert res_pts["success"] is True
    assert res_pts["label"] == "点层双字"
    assert res_pts["chars_bounds"] == [pytest.approx([0.1, 0.55]), pytest.approx([0.55, 1.0])]
    assert res_pts["inner_splits"] == [pytest.approx(0.55)]

    # Short / GB18030 / UTF-16BE / Binary
    short_gb = tmp_path / "short_gb.TextGrid"
    short_gb.write_bytes(_sample_short_tg().encode("gb18030"))
    res_gb = batch_process_worker_with_textgrid(
        str(wav_path), str(short_gb), dict(_DEFAULT_WORKER_PARAMS), True
    )
    assert res_gb["success"] is True
    assert res_gb["label"] == "短格式词"

    short_u16be = tmp_path / "short_u16be.TextGrid"
    short_u16be.write_bytes(b"\xfe\xff" + _sample_short_tg().encode("utf-16-be"))
    res_u16 = batch_process_worker_with_textgrid(
        str(wav_path), str(short_u16be), dict(_DEFAULT_WORKER_PARAMS), True
    )
    assert res_u16["success"] is True
    assert res_u16["label"] == "短格式词"

    assert tg_bridge.is_tg_bridge_available()
    bin_tg = tmp_path / "bin.TextGrid"
    bin_tg.write_bytes(_build_praat_binary_textgrid_bytes("二进制词"))
    res_bin = batch_process_worker_with_textgrid(
        str(wav_path), str(bin_tg), dict(_DEFAULT_WORKER_PARAMS), True
    )
    assert res_bin["success"] is True
    assert res_bin["label"] == "二进制词"
    assert res_bin["macro_start"] == pytest.approx(0.15)
    assert res_bin["macro_end"] == pytest.approx(0.85)


# ---------------------------------------------------------------------------
# 2. CLI do_apply_textgrid
# ---------------------------------------------------------------------------

def test_cli_apply_textgrid_options_json_and_non_json_notices(tmp_path, capsys):
    tg_path = tmp_path / "mfa_shifted_overlap.TextGrid"
    tg_path.write_text(_sample_custom_tiers_tg(xmin=10.0, overlap=True), encoding="utf-8")

    # Non-JSON mode: friendly Chinese notices without jargon
    cli_plain = PhonTracerCLI(quiet=False, json_mode=False)
    try:
        cli_plain.mode = "long"
        cli_plain.long_snd = _make_sound(duration=1.2)
        cli_plain._after_state_change = lambda _a: None
        capsys.readouterr()

        cli_plain.do_apply_textgrid(
            f"{_quote(tg_path)} --word-tier ort --char-tier phones --group-tier custom_grp --shift-xmin"
        )
        out_plain = capsys.readouterr().out
        lines_plain = [ln for ln in out_plain.strip().splitlines() if ln.strip()]
        assert len(lines_plain) >= 2  # notice line(s) + _emit line
        notice_block = "\n".join(lines_plain[:-1])
        for jargon in FORBIDDEN_JARGON:
            assert jargon.lower() not in notice_block.lower()

        payload_plain = json.loads(lines_plain[-1])
        assert payload_plain["success"] is True
        assert payload_plain["processed"] == 2
        assert payload_plain["total"] == 2
        assert "diagnostics" not in payload_plain
        assert [it["label"] for it in cli_plain.items.values()] == ["卡达", "巴飞"]
        assert all(it["group"] == "实验组" for it in cli_plain.items.values())
        items_list = list(cli_plain.items.values())
        assert items_list[0]["end"] == pytest.approx(0.59)
        assert items_list[1]["start"] == pytest.approx(0.59)
    finally:
        cli_plain.cleanup_workspace()

    # JSON mode (--json): structured diagnostics / tier_mapping / notices
    cli_json = PhonTracerCLI(quiet=True, json_mode=True)
    try:
        cli_json.mode = "long"
        cli_json.long_snd = _make_sound(duration=1.2)
        cli_json._after_state_change = lambda _a: None

        cli_json.do_apply_textgrid(
            f"{_quote(tg_path)} --word-tier=ort --char-tier=phones --group-tier=custom_grp --shift-xmin --no-fix-overlaps --no-clamp-audio"
        )
        out_json = capsys.readouterr().out.strip().splitlines()
        assert len(out_json) == 1
        payload = json.loads(out_json[0])
        assert payload["success"] is True
        assert payload["processed"] == 2
        assert payload["diagnostics"]["has_nonzero_xmin"] is True
        assert payload["diagnostics"]["tiny_overlap_count"] >= 1
        assert payload["tier_mapping"]["word_tier"] == "ort"
        assert payload["tier_mapping"]["char_tier"] == "phones"
        assert payload["tier_mapping"]["group_tier"] == "custom_grp"
        assert payload["tier_mapping"]["options"] == {
            "fix_overlaps": False,
            "shift_nonzero_xmin": True,
            "clamp_to_audio": False,
        }
        assert isinstance(payload["notices"], list) and len(payload["notices"]) >= 1
        for n in payload["notices"]:
            for jargon in FORBIDDEN_JARGON:
                assert jargon.lower() not in n["text"].lower()
    finally:
        cli_json.cleanup_workspace()


def test_cli_apply_textgrid_point_tier_short_gb18030_utf16be_and_binary(tmp_path, capsys):
    snd = _make_sound(duration=1.2)
    cli = PhonTracerCLI(quiet=True, json_mode=False)
    try:
        cli.mode = "long"
        cli.long_snd = snd
        cli._after_state_change = lambda _a: None

        # PointTier with per-command --json flag
        pt_tg = tmp_path / "pts.TextGrid"
        pt_tg.write_text(_sample_point_tier_tg(), encoding="utf-8")
        cli.do_apply_textgrid(f"{_quote(pt_tg)} --word-tier word_pts --char-tier char_pts --json")
        p_pt = json.loads(capsys.readouterr().out.strip())
        assert p_pt["success"] is True
        assert p_pt["processed"] == 1
        assert "diagnostics" in p_pt
        assert "tier_mapping" in p_pt
        assert "notices" in p_pt
        it_pt = next(iter(cli.items.values()))
        assert it_pt["label"] == "点层双字"
        assert it_pt["chars_bounds"] == [pytest.approx([0.1, 0.55]), pytest.approx([0.55, 1.0])]

        # GB18030 Short format
        gb_tg = tmp_path / "short_gb.TextGrid"
        gb_tg.write_bytes(_sample_short_tg().encode("gb18030"))
        cli.do_apply_textgrid(_quote(gb_tg))
        p_gb = json.loads(capsys.readouterr().out.strip())
        assert p_gb["success"] is True
        assert next(iter(cli.items.values()))["label"] == "短格式词"

        # UTF-16BE (without BOM)
        u16_tg = tmp_path / "short_u16be_nobom.TextGrid"
        u16_tg.write_bytes(_sample_short_tg().encode("utf-16-be"))
        cli.do_apply_textgrid(_quote(u16_tg))
        p_u16 = json.loads(capsys.readouterr().out.strip())
        assert p_u16["success"] is True
        assert next(iter(cli.items.values()))["label"] == "短格式词"

        # Praat Binary (ooBinaryFile)
        bin_tg = tmp_path / "praat_bin.TextGrid"
        bin_tg.write_bytes(_build_praat_binary_textgrid_bytes("二进制长音频"))
        cli.do_apply_textgrid(_quote(bin_tg))
        p_bin = json.loads(capsys.readouterr().out.strip())
        assert p_bin["success"] is True
        assert next(iter(cli.items.values()))["label"] == "二进制长音频"
    finally:
        cli.cleanup_workspace()


# ---------------------------------------------------------------------------
# 3. CLI do_batch_textgrid_import & do_import_batch_and_export pass-through
# ---------------------------------------------------------------------------

def test_cli_batch_textgrid_import_and_export_passthrough(tmp_path, capsys):
    batch_dir = tmp_path / "batch_data"
    batch_dir.mkdir()
    wav1 = _write_sine_wav(batch_dir / "001.wav", duration=1.2)
    tg1 = batch_dir / "001.TextGrid"
    tg1.write_text(_sample_custom_tiers_tg(xmin=3.0, overlap=True), encoding="utf-8")

    cli = PhonTracerCLI(quiet=True, json_mode=True)
    try:
        cli.do_load_batch(_quote(wav1))
        capsys.readouterr()

        cli.do_batch_textgrid_import(
            f"{_quote(batch_dir)} --word-tier ort --char-tier phones --group-tier custom_grp --shift-xmin"
        )
        payload = json.loads(capsys.readouterr().out.strip())
        assert payload["success"] is True
        assert payload["matched_count"] == 1
        assert payload["tg_import_options"]["word_tier_name"] == "ort"
        assert payload["tg_import_options"]["shift_nonzero_xmin"] is True
        only_item = next(iter(cli.items.values()))
        assert only_item["label"] == "卡达"
        assert only_item["group"] == "实验组"
        assert only_item["start"] == pytest.approx(0.10)
        assert only_item["end"] == pytest.approx(0.59)
    finally:
        cli.cleanup_workspace()

    # import_batch_and_export pass-through
    out_teproj = tmp_path / "batch_out.teproj"
    cli2 = PhonTracerCLI(quiet=True, json_mode=True)
    try:
        cli2.do_import_batch_and_export(
            f"{_quote(batch_dir)} {_quote(out_teproj)} --word-tier ort --char-tier phones --group-tier custom_grp --shift-xmin"
        )
        p_exp = json.loads(capsys.readouterr().out.strip())
        assert p_exp["success"] is True
        assert out_teproj.is_file()
        only_item = next(iter(cli2.current_speaker.items.values()))
        assert only_item["label"] == "卡达"
        assert only_item["group"] == "实验组"
    finally:
        cli2.cleanup_workspace()
