# -*- coding: utf-8 -*-
"""
Regression and output-equivalence tests for single-pass ArchiveExportContext
and per-export NPZ caching across reporting and bundle export flows.
"""
import io
import json
import os
import re
import struct
import zipfile
from pathlib import Path

import numpy as np
import openpyxl
import pytest

from modules.report_generator import (
    build_markdown_acoustic_summary_section,
    calculate_sha256,
    compute_acoustic_statistics,
    export_reports_from_teproj,
    generate_markdown_report,
    load_item_cache_if_any,
    write_excel_archive,
)
from modules.reporting import (
    excel_archive_writer,
    item_inspector,
    markdown_builder,
    stats_aggregator,
)
from modules.reporting.export_context import ArchiveExportContext
from modules.storage.archive_security import ArchiveSecurityError


def _make_wav_bytes(sr: int = 16000, bits: int = 16, channels: int = 1, duration_s: float = 0.05) -> bytes:
    n_samples = int(sr * duration_s)
    byte_rate = sr * channels * bits // 8
    block_align = channels * bits // 8
    data_size = n_samples * block_align
    buf = io.BytesIO()
    buf.write(b"RIFF")
    buf.write(struct.pack("<I", 36 + data_size))
    buf.write(b"WAVE")
    buf.write(b"fmt ")
    buf.write(struct.pack("<IHHIIHH", 16, 1, channels, sr, byte_rate, block_align, bits))
    buf.write(b"data")
    buf.write(struct.pack("<I", data_size))
    buf.write(b"\x00" * data_size)
    return buf.getvalue()


def _build_long_audio_teproj(
    teproj_path: Path,
    n_items: int = 80,
    n_speakers: int = 2,
    n_frames: int = 5000,
    include_formants: bool = False,
) -> dict:
    rng = np.random.default_rng(12345)
    speakers = {}
    items_per_spk = n_items // n_speakers
    groups = ["阴平", "阳平", "上声", "去声"]
    wav_bytes = _make_wav_bytes(16000, 16, 1)

    with zipfile.ZipFile(teproj_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for s_idx in range(n_speakers):
            spk_id = f"spk_{s_idx + 1}"
            spk_name = f"发音人{s_idx + 1}"
            long_audio = f"audio/{spk_id}_long.wav"
            long_pitch = f"data/{spk_id}_long_pitch.npz"
            zf.writestr(long_audio, wav_bytes)

            xs = np.linspace(0.0, max(20.0, items_per_spk * 2.5), n_frames, dtype=np.float64)
            base_f0 = 145.0 + 35.0 * s_idx
            freqs = np.clip(base_f0 + 25.0 * np.sin(xs * 1.7) + rng.normal(0.0, 1.2, size=n_frames), 80.0, 420.0)
            pbuf = io.BytesIO()
            np.savez_compressed(pbuf, xs=xs, freqs=freqs)
            zf.writestr(long_pitch, pbuf.getvalue())

            items = {}
            for i in range(items_per_spk):
                item_id = f"{spk_id}_item_{i:03d}"
                t_s = 0.5 + i * 2.0
                t_e = t_s + 0.45
                grp = groups[i % len(groups)]
                item_dict = {
                    "id": item_id,
                    "label": f"词{i % 8}",
                    "group": grp,
                    "start": t_s,
                    "end": t_e,
                    "raw_start": t_s,
                    "raw_end": t_e,
                    "macro_start": t_s - 0.1,
                    "macro_end": t_e + 0.1,
                    "is_excluded": (i == items_per_spk - 1 and items_per_spk >= 4),
                    "exclusion_reason": "测试排除" if (i == items_per_spk - 1 and items_per_spk >= 4) else "",
                    "is_manual_edited": (i % 4 == 0),
                    "success": True,
                }
                if include_formants and i < 2:
                    f_file = f"data/{item_id}_formant.npz"
                    f_xs = np.linspace(t_s, t_e, 15, dtype=np.float64)
                    f1 = np.full(15, 500.0 + i * 20.0, dtype=np.float64)
                    f2 = np.full(15, 1500.0 + i * 30.0, dtype=np.float64)
                    f3 = np.full(15, 2500.0 + i * 40.0, dtype=np.float64)
                    fbuf = io.BytesIO()
                    np.savez_compressed(fbuf, xs=f_xs, f1=f1, f2=f2, f3=f3)
                    zf.writestr(f_file, fbuf.getvalue())
                    item_dict["formant_data_file"] = f_file
                items[item_id] = item_dict

            speakers[spk_id] = {
                "id": spk_id,
                "name": spk_name,
                "tab_mode": "单条长音频",
                "long_audio_path": long_audio,
                "long_pitch_data_file": long_pitch,
                "last_params": {
                    "analysis_mode": "f0",
                    "pts": 11,
                    "pitch_floor": 75.0,
                    "pitch_ceiling": 500.0,
                },
                "items": items,
            }

        state = {
            "version": "1.0",
            "software_version": "1.2.5",
            "save_time": "2026-01-01 12:00:00",
            "trim_silence": True,
            "export_numbering_rule": "per_group",
            "active_speaker_id": "spk_1",
            "speakers": speakers,
        }
        zf.writestr("project.json", json.dumps(state, ensure_ascii=False))
    return state


def _extract_xlsx_rows(xlsx_path: Path) -> dict:
    wb = openpyxl.load_workbook(xlsx_path, data_only=False)
    try:
        return {
            name: [[cell.value for cell in row] for row in wb[name].iter_rows()]
            for name in wb.sheetnames
        }
    finally:
        wb.close()


def _normalize_md(md_text: str) -> str:
    return re.sub(r"(\| \*\*本报告导出时间\*\* \| `)[^`]+(` \|)", r"\1<TS>\2", md_text)


def test_single_pass_instrumentation_on_80_item_2_speaker_fixture(tmp_path: Path, monkeypatch):
    """Regression guard: 80-item 2-speaker long-audio export opens ZIP once,
    hashes once, scans archive namelist at most once, and decompresses each
    unique speaker NPZ at most once.
    """
    teproj_path = tmp_path / "corpus_80.teproj"
    _build_long_audio_teproj(teproj_path, n_items=80, n_speakers=2, n_frames=5000)
    out_dir = tmp_path / "reports"

    counts = {
        "teproj_zip_open": 0,
        "teproj_namelist": 0,
        "teproj_read": 0,
        "np_load": 0,
        "sha256": 0,
    }
    teproj_zip_instances = set()

    orig_zip_init = zipfile.ZipFile.__init__
    orig_namelist = zipfile.ZipFile.namelist
    orig_zip_read = zipfile.ZipFile.read
    orig_np_load = np.load
    orig_sha256 = item_inspector.calculate_sha256

    def wrapped_zip_init(self, file, mode="r", *args, **kwargs):
        result = orig_zip_init(self, file, mode, *args, **kwargs)
        if mode == "r" and isinstance(file, (str, os.PathLike)) and os.path.abspath(str(file)) == os.path.abspath(str(teproj_path)):
            counts["teproj_zip_open"] += 1
            teproj_zip_instances.add(id(self))
        return result

    def wrapped_namelist(self):
        if id(self) in teproj_zip_instances:
            counts["teproj_namelist"] += 1
        return orig_namelist(self)

    orig_zip_read = zipfile.ZipFile.read
    orig_safe_read = item_inspector.safe_read_zip_member

    def wrapped_zip_read(self, name, *args, **kwargs):
        if id(self) in teproj_zip_instances:
            counts["teproj_read"] += 1
        return orig_zip_read(self, name, *args, **kwargs)

    def wrapped_safe_read(zf, name, *args, **kwargs):
        if id(zf) in teproj_zip_instances:
            counts["teproj_read"] += 1
        return orig_safe_read(zf, name, *args, **kwargs)

    def wrapped_np_load(*args, **kwargs):
        counts["np_load"] += 1
        return orig_np_load(*args, **kwargs)

    def wrapped_sha256(*args, **kwargs):
        counts["sha256"] += 1
        return orig_sha256(*args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "__init__", wrapped_zip_init)
    monkeypatch.setattr(zipfile.ZipFile, "namelist", wrapped_namelist)
    monkeypatch.setattr(zipfile.ZipFile, "read", wrapped_zip_read)
    monkeypatch.setattr(item_inspector, "safe_read_zip_member", wrapped_safe_read)
    monkeypatch.setattr(np, "load", wrapped_np_load)
    monkeypatch.setattr(item_inspector, "calculate_sha256", wrapped_sha256)
    monkeypatch.setattr(markdown_builder, "calculate_sha256", wrapped_sha256)
    monkeypatch.setattr(excel_archive_writer, "calculate_sha256", wrapped_sha256)

    exported_files, base_name = export_reports_from_teproj(
        str(teproj_path),
        str(out_dir),
        export_markdown=True,
        export_excel=True,
        include_cache_details=False,
    )

    assert base_name == "corpus_80"
    assert len(exported_files) == 2
    assert counts["teproj_zip_open"] == 1
    assert counts["sha256"] == 1
    assert counts["teproj_namelist"] <= 1
    assert counts["np_load"] == 2
    assert counts["teproj_read"] == 2


@pytest.mark.parametrize("n_speakers", [1, 2])
@pytest.mark.parametrize("include_cache_details", [False, True])
def test_output_equivalence_shared_context_vs_standalone(
    tmp_path: Path, n_speakers: int, include_cache_details: bool
):
    """Markdown text, Excel sheet rows, and acoustic_stats must match between
    shared-context single-pass export and standalone uncached calls.
    """
    teproj_path = tmp_path / f"equiv_{n_speakers}spk_{include_cache_details}.teproj"
    state = _build_long_audio_teproj(
        teproj_path,
        n_items=8 * n_speakers,
        n_speakers=n_speakers,
        n_frames=600,
        include_formants=True,
    )

    out_shared = tmp_path / "shared"
    exported_files, _ = export_reports_from_teproj(
        str(teproj_path),
        str(out_shared),
        export_markdown=True,
        export_excel=True,
        include_cache_details=include_cache_details,
    )
    shared_md = _normalize_md(
        [Path(f) for f in exported_files if f.endswith(".md")][0].read_text(encoding="utf-8")
    )
    shared_xlsx_rows = _extract_xlsx_rows(
        [Path(f) for f in exported_files if f.endswith(".xlsx")][0]
    )

    # Standalone calls without passing an explicit export_context
    standalone_xlsx = tmp_path / "standalone.xlsx"
    with zipfile.ZipFile(teproj_path, "r") as zf:
        standalone_md = _normalize_md(generate_markdown_report(str(teproj_path), state, zf))
        standalone_stats_group = compute_acoustic_statistics(state, zip_ref=zf, by="group", scope="integrated")
        standalone_stats_item = compute_acoustic_statistics(state, zip_ref=zf, by="item", scope="integrated")
        standalone_stats_spk = compute_acoustic_statistics(state, zip_ref=zf, by="speaker", scope="integrated")

    write_excel_archive(str(teproj_path), state, str(standalone_xlsx), include_cache_details=include_cache_details)
    standalone_xlsx_rows = _extract_xlsx_rows(standalone_xlsx)

    assert shared_md == standalone_md
    assert shared_xlsx_rows == standalone_xlsx_rows

    # Verify stats with shared context match standalone stats
    with ArchiveExportContext.open(str(teproj_path)) as ctx:
        shared_stats_group = compute_acoustic_statistics(state, by="group", scope="integrated", export_context=ctx)
        shared_stats_item = compute_acoustic_statistics(state, by="item", scope="integrated", export_context=ctx)
        shared_stats_spk = compute_acoustic_statistics(state, by="speaker", scope="integrated", export_context=ctx)

    assert shared_stats_group == standalone_stats_group
    assert shared_stats_item == standalone_stats_item
    assert shared_stats_spk == standalone_stats_spk


def test_npz_cache_readonly_and_context_cleared_on_exit(tmp_path: Path):
    """Cached NumPy arrays must be read-only and released once context exits."""
    teproj_path = tmp_path / "readonly.teproj"
    state = _build_long_audio_teproj(teproj_path, n_items=4, n_speakers=1, n_frames=200, include_formants=True)
    spk = state["speakers"]["spk_1"]
    item = spk["items"]["spk_1_item_000"]

    with ArchiveExportContext.open(str(teproj_path)) as ctx:
        ctx.ensure_validated()
        pitch_data, formant_data, p_status, f_status = load_item_cache_if_any(
            item,
            ctx.zip_ref,
            spk=spk,
            member_names=ctx.get_member_names(),
            npz_cache=ctx.npz_cache,
            member_map=ctx.get_member_map(),
        )
        assert p_status == "正常"
        assert f_status == "正常"
        assert not pitch_data["xs"].flags.writeable
        assert not pitch_data["freqs"].flags.writeable
        assert not formant_data["f1"].flags.writeable
        with pytest.raises(ValueError):
            pitch_data["freqs"][0] = 999.0
        assert len(ctx.npz_cache) == 2

    # After context exit, caches must be cleared and ZipFile closed
    assert len(ctx.npz_cache) == 0
    assert len(ctx.item_inspection_cache) == 0
    assert len(ctx.speaker_stats_cache) == 0
    assert ctx.zip_ref is None


def test_compute_acoustic_statistics_reuses_extraction_across_views(tmp_path: Path, monkeypatch):
    """Sharing ArchiveExportContext across group/item/speaker and active views
    invokes _extract_item_acoustic_record only once per included item.
    """
    teproj_path = tmp_path / "stats_reuse.teproj"
    state = _build_long_audio_teproj(teproj_path, n_items=12, n_speakers=2, n_frames=400)

    extract_calls = 0
    orig_extract = stats_aggregator._extract_item_acoustic_record

    def wrapped_extract(*args, **kwargs):
        nonlocal extract_calls
        extract_calls += 1
        return orig_extract(*args, **kwargs)

    monkeypatch.setattr(stats_aggregator, "_extract_item_acoustic_record", wrapped_extract)

    with ArchiveExportContext.open(str(teproj_path)) as ctx:
        s_grp = compute_acoustic_statistics(state, by="group", scope="integrated", export_context=ctx)
        s_itm = compute_acoustic_statistics(state, by="item", scope="integrated", export_context=ctx)
        s_spk = compute_acoustic_statistics(state, by="speaker", scope="integrated", export_context=ctx)
        s_act = compute_acoustic_statistics(
            state, by="group", scope="active", active_speaker_id="spk_1", export_context=ctx
        )

    # 12 total items, 1 excluded per speaker -> 10 included items extracted once total
    assert extract_calls == 10
    assert s_grp["count"] == 10
    assert s_itm["count"] == 10
    assert s_spk["count"] == 10
    assert s_act["count"] == 5


def test_archive_security_validation_preserved(tmp_path: Path):
    """Path traversal members in .teproj must still raise ArchiveSecurityError."""
    bad_teproj = tmp_path / "bad.teproj"
    with zipfile.ZipFile(bad_teproj, "w") as zf:
        zf.writestr("project.json", json.dumps({"version": "1.0", "speakers": {}}))
        zf.writestr("../escape.txt", "evil")

    with pytest.raises(ArchiveSecurityError):
        export_reports_from_teproj(str(bad_teproj), str(tmp_path / "out"))


def test_export_bundle_shares_stats_and_hashes_once(tmp_path: Path, monkeypatch):
    """do_export_bundle shares extracted acoustic records across group/item/speaker
    compute_acoustic_statistics calls and reuses the .teproj SHA-256 in provenance_meta.json.
    """
    from cli import PhonTracerCLI

    teproj_path = tmp_path / "bundle_src.teproj"
    _build_long_audio_teproj(teproj_path, n_items=8, n_speakers=2, n_frames=400)
    bundle_dir = tmp_path / "bundle_out"

    cli_app = PhonTracerCLI(json_mode=True)
    cli_app.do_project_load(f'"{teproj_path}"')

    sha_calls = 0
    orig_sha256 = item_inspector.calculate_sha256

    def wrapped_sha256(*args, **kwargs):
        nonlocal sha_calls
        sha_calls += 1
        return orig_sha256(*args, **kwargs)

    extract_calls = 0
    orig_extract = stats_aggregator._extract_item_acoustic_record

    def wrapped_extract(*args, **kwargs):
        nonlocal extract_calls
        extract_calls += 1
        return orig_extract(*args, **kwargs)

    monkeypatch.setattr(item_inspector, "calculate_sha256", wrapped_sha256)
    monkeypatch.setattr(markdown_builder, "calculate_sha256", wrapped_sha256)
    monkeypatch.setattr(excel_archive_writer, "calculate_sha256", wrapped_sha256)
    monkeypatch.setattr(stats_aggregator, "_extract_item_acoustic_record", wrapped_extract)

    cli_app.do_export_bundle(f'"{bundle_dir}" scope=integrated charts=none collection=false')

    stats_path = bundle_dir / "acoustic_stats.json"
    prov_path = bundle_dir / "report" / "provenance_meta.json"
    assert stats_path.exists()
    assert prov_path.exists()

    stats_data = json.loads(stats_path.read_text(encoding="utf-8"))
    assert stats_data["by_group"]
    assert stats_data["by_item"]
    assert stats_data["by_speaker"]

    prov_data = json.loads(prov_path.read_text(encoding="utf-8"))
    exported_teproj = bundle_dir / prov_data["teproj_file"]
    assert exported_teproj.exists()
    assert prov_data["teproj_sha256"] == orig_sha256(str(exported_teproj))

    # SHA-256 computed once (shared between Markdown, Excel, and provenance_meta.json)
    assert sha_calls == 1
    # 6 included items (8 total - 2 excluded): 6 in step 4 (shared across group/item/speaker)
    # + 6 in step 6 (shared across integrated + per-speaker markdown summary) = 12 total
    # (without sharing this would be 6*3 + 6*2 = 30 calls)
    assert extract_calls == 12
