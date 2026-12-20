"""Defensive unit tests for Excel and CSV formula injection hardening (CWE-1236)."""

from __future__ import annotations

import csv
import io
import os
import re
import sys
import types
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pytest

try:
    import sounddevice  # noqa: F401
except OSError:
    sys.modules.setdefault("sounddevice", types.ModuleType("sounddevice"))

from modules.export_service.excel_sheet_builders import (
    ExcelStyleManager,
    build_five_point_chart,
    write_analysis_sheet_with_formulas,
    write_formant_analysis_sheet_with_formulas,
    write_raw_pitch_sheet,
)
from modules.export_service.spreadsheet_security import (
    create_safe_workbook,
    sanitize_csv_cell,
    sanitize_csv_dict,
    sanitize_csv_row,
)
from modules.wordlist.parsers_and_exporters import (
    build_document_from_csv_text,
    document_to_csv_text,
)

_NS = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_FORMULA_PAYLOADS = [
    "=CMD|' /C calc'!A0",
    "+SUM(1,2)",
    "-1+1",
    "@SUM(A1:A2)",
    "\t=1+1",
    "\r=HYPERLINK(\"http://example.com\")",
]


def _read_xlsx_sheets_xml(xlsx_path: Path):
    """Return mapping of worksheet xml path -> (formulas: list[str], cell_types: dict[ref, type])."""
    sheets = {}
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        for name in sorted(zf.namelist()):
            if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", name):
                root = ET.fromstring(zf.read(name))
                formulas = [
                    (f_el.text or "")
                    for f_el in root.findall(".//main:f", _NS)
                ]
                cell_types = {}
                for c_el in root.findall(".//main:c", _NS):
                    ref = c_el.attrib.get("r", "")
                    cell_types[ref] = c_el.attrib.get("t", "")
                sheets[name] = (formulas, cell_types)
    return sheets


def _read_xlsx_shared_strings(xlsx_path: Path):
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        if "xl/sharedStrings.xml" not in zf.namelist():
            return []
        root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
        return [
            "".join(t_el.text or "" for t_el in si.findall(".//main:t", _NS))
            for si in root.findall(".//main:si", _NS)
        ]


# ---------------------------------------------------------------------------
# 1. Shared helper unit tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("payload", _FORMULA_PAYLOADS)
def test_sanitize_csv_cell_neutralizes_formula_prefixes(payload):
    result = sanitize_csv_cell(payload)
    assert result == f"'{payload}"


def test_sanitize_csv_cell_handles_leading_spaces_before_formula_char():
    assert sanitize_csv_cell("  =1+1") == "'  =1+1"
    assert sanitize_csv_cell(" +CMD|' /C calc'!A0") == "' +CMD|' /C calc'!A0"
    assert sanitize_csv_cell("  -SUM(A1:A2)") == "'  -SUM(A1:A2)"
    assert sanitize_csv_cell(" @SUM(1,2)") == "' @SUM(1,2)"


def test_sanitize_csv_cell_preserves_numbers_and_normal_text():
    assert sanitize_csv_cell(None) is None
    assert sanitize_csv_cell(0) == 0
    assert sanitize_csv_cell(-42) == -42
    assert sanitize_csv_cell(-12.5) == -12.5
    assert sanitize_csv_cell(np.float64(-3.75)) == np.float64(-3.75)
    assert sanitize_csv_cell("-12.5") == "-12.5"
    assert sanitize_csv_cell("+3.14") == "+3.14"
    assert sanitize_csv_cell("-0.001") == "-0.001"
    assert sanitize_csv_cell("-1e-5") == "-1e-5"
    assert sanitize_csv_cell(" -12.5 ") == " -12.5 "
    assert sanitize_csv_cell("") == ""
    assert sanitize_csv_cell("妈妈") == "妈妈"
    assert sanitize_csv_cell("audio/sample_01.wav") == "audio/sample_01.wav"


def test_sanitize_csv_cell_neutralizes_non_finite_and_tab_prefixed_numbers():
    assert sanitize_csv_cell("-inf") == "'-inf"
    assert sanitize_csv_cell("+nan") == "'+nan"
    assert sanitize_csv_cell("-1_000") == "'-1_000"
    assert sanitize_csv_cell("\t-12.5") == "'\t-12.5"
    assert sanitize_csv_cell("\r-12.5") == "'\r-12.5"


def test_sanitize_csv_row_and_dict():
    row = ["=1+1", -12.5, "-12.5", "@SUM(1)", "正常词"]
    assert sanitize_csv_row(row) == ["'=1+1", -12.5, "-12.5", "'@SUM(1)", "正常词"]

    d = {"词项": "+1+1", "时长": -0.5, "备注": "普通"}
    assert sanitize_csv_dict(d) == {"词项": "'+1+1", "时长": -0.5, "备注": "普通"}


# ---------------------------------------------------------------------------
# 2. Excel (.xlsx) XML verification tests
# ---------------------------------------------------------------------------


def test_create_safe_workbook_serializes_formula_payloads_as_strings(tmp_path):
    xlsx_path = tmp_path / "safe_strings.xlsx"
    wb = create_safe_workbook(str(xlsx_path))
    ws = wb.add_worksheet("Data")
    for idx, payload in enumerate(_FORMULA_PAYLOADS):
        ws.write(idx, 0, payload)
        ws.write_string(idx, 1, payload)
    ws.write(len(_FORMULA_PAYLOADS), 0, -12.5)
    wb.close()

    sheets = _read_xlsx_sheets_xml(xlsx_path)
    assert len(sheets) == 1
    formulas, cell_types = next(iter(sheets.values()))
    assert formulas == []
    for idx in range(len(_FORMULA_PAYLOADS)):
        assert cell_types[f"A{idx + 1}"] in ("s", "inlineStr")
        assert cell_types[f"B{idx + 1}"] in ("s", "inlineStr")

    shared_strings = _read_xlsx_shared_strings(xlsx_path)
    for payload in _FORMULA_PAYLOADS:
        # XML normalizes \r in text nodes to \n or preserves raw value; check non-CR payloads directly
        if "\r" not in payload:
            assert payload in shared_strings


def test_excel_sheet_builders_keep_analysis_formulas_and_neutralize_text(tmp_path):
    xlsx_path = tmp_path / "analysis_safe.xlsx"
    wb = create_safe_workbook(str(xlsx_path))
    style = ExcelStyleManager(wb)

    ws_data = wb.add_worksheet("数据")
    ws_data.write(0, 0, "组别", style.header_fmt)
    ws_data.write(0, 1, "编号", style.header_fmt)
    ws_data.write(0, 2, "词语", style.header_fmt)
    ws_data.write(0, 3, "总时长(s)", style.header_fmt)
    ws_data.write(0, 4, "字1_时长(s)", style.header_fmt)
    ws_data.write(0, 5, "字1_P1(Hz)", style.header_fmt)

    ws_data.write_string(1, 0, "=1+1", style.text_center)
    ws_data.write(1, 1, 1, style.int_fmt)
    ws_data.write_string(1, 2, "+CMD|' /C calc'!A0", style.text_left)
    ws_data.write(1, 3, 0.25, style.duration_fmt)
    ws_data.write(1, 4, 0.25, style.duration_fmt)
    ws_data.write(1, 5, 220.0, style.hz_fmt)

    ws_res = wb.add_worksheet("分析结果")
    write_analysis_sheet_with_formulas(
        wb, ws_res, group_list=["=1+1", "@SUM(1,2)"],
        num_points=1, max_syls=1, last_data_row=1, data_sheet_name="数据",
    )

    ws_formant = wb.add_worksheet("共振峰分析")
    write_formant_analysis_sheet_with_formulas(
        wb, ws_formant, group_char_pairs=[("=1+1", "-SUM(A1)")],
        last_data_row=1, data_sheet_name="数据",
    )

    write_raw_pitch_sheet(
        wb,
        [
            {
                "speaker": "@SPK",
                "group": "=1+1",
                "index": 1,
                "item": {
                    "label": "+WORD",
                    "start": 0.0,
                    "end": 0.2,
                    "pitch_data": {
                        "xs": np.array([0.05, 0.15]),
                        "freqs": np.array([200.0, 210.0]),
                    },
                },
            }
        ],
        include_speaker=True,
    )

    build_five_point_chart(
        wb,
        ws_res,
        dict_data={"=1+1": {"syl_dur_sums": [0.25], "syl_counts": [1]}},
        avg_points_map={"=1+1": [[220.0, 230.0]]},
        num_points=2,
        max_syls=1,
        min_hz=150.0,
        max_hz=300.0,
        insert_cell="A15",
    )
    wb.close()

    sheets = _read_xlsx_sheets_xml(xlsx_path)
    # sheet1 = 数据, sheet2 = 分析结果, sheet3 = 共振峰分析, sheet4 = 原始数据, sheet5 = 五度图数据
    data_formulas, data_types = sheets["xl/worksheets/sheet1.xml"]
    assert data_formulas == []
    assert data_types["A2"] in ("s", "inlineStr")
    assert data_types["C2"] in ("s", "inlineStr")

    analysis_formulas, analysis_types = sheets["xl/worksheets/sheet2.xml"]
    assert any("AVERAGEIFS" in f for f in analysis_formulas)
    assert any("MIN(" in f for f in analysis_formulas)
    assert any("MAX(" in f for f in analysis_formulas)
    assert any("LOG(" in f for f in analysis_formulas)
    assert analysis_types["A3"] in ("s", "inlineStr")
    assert analysis_types["A4"] in ("s", "inlineStr")

    formant_formulas, formant_types = sheets["xl/worksheets/sheet3.xml"]
    assert any("AVERAGEIFS" in f for f in formant_formulas)
    assert any("MEDIAN" in f for f in formant_formulas)
    assert any("COUNTIFS" in f for f in formant_formulas)
    assert formant_types["A3"] in ("s", "inlineStr")
    assert formant_types["B3"] in ("s", "inlineStr")

    raw_formulas, _ = sheets["xl/worksheets/sheet4.xml"]
    assert raw_formulas == []

    chart_data_formulas, chart_data_types = sheets["xl/worksheets/sheet5.xml"]
    assert chart_data_formulas == []
    assert chart_data_types["A1"] in ("s", "inlineStr")
    assert chart_data_types["A2"] in ("s", "inlineStr")


def test_cli_excel_exporters_neutralize_untrusted_text(tmp_path):
    from modules.cli_app.export_mixin import CLIExportMixin

    class _DummySpeaker:
        def __init__(self, spk_id, name, items, groups):
            self.id = spk_id
            self.name = name
            self.items = items
            self.cli_groups = groups
            self.last_params = {"pts": 3}

    class _DummyCLI(CLIExportMixin):
        def __init__(self, speaker):
            self.current_speaker = speaker
            self.params = {"pts": 3, "num_rule": "continuous", "formant_sample_strategy": "整段11点", "show_f3": False}

        def _ensure_item_loaded(self, item):
            return

        def _extract_syl_data(self, item, num_points):
            return 0.3, [(0.3, [200.0, 210.0, 220.0])]

    item_obj = {
        "label": "=1+1",
        "group": "+GRP",
        "start": 0.0,
        "end": 0.3,
        "pitch_data": {"xs": np.array([0.05, 0.15, 0.25]), "freqs": np.array([200.0, 210.0, 220.0])},
        "formant_data": {
            "xs": np.array([0.05, 0.15, 0.25]),
            "f1": np.array([500.0, 520.0, 510.0]),
            "f2": np.array([1500.0, 1520.0, 1510.0]),
        },
    }
    spk = _DummySpeaker("s1", "@SPK", {"i1": item_obj}, ["+GRP"])
    cli = _DummyCLI(spk)

    out_f0 = tmp_path / "cli_f0.xlsx"
    cli._export_xlsx(str(out_f0), [("+GRP", ["i1"])], "continuous", speaker=spk)
    sheets_f0 = _read_xlsx_sheets_xml(out_f0)
    assert sheets_f0["xl/worksheets/sheet1.xml"][0] == []
    assert any("AVERAGEIFS" in f for f in sheets_f0["xl/worksheets/sheet2.xml"][0])

    out_int = tmp_path / "cli_integrated.xlsx"
    cli._export_xlsx_integrated(str(out_int), [spk], "continuous")
    sheets_int = _read_xlsx_sheets_xml(out_int)
    assert sheets_int["xl/worksheets/sheet1.xml"][0] == []

    out_fmt = tmp_path / "cli_formant.xlsx"
    cli._export_formant_table(str(out_fmt), [spk])
    sheets_fmt = _read_xlsx_sheets_xml(out_fmt)
    assert sheets_fmt["xl/worksheets/sheet1.xml"][0] == []
    assert any("MEDIAN" in f for f in sheets_fmt["xl/worksheets/sheet2.xml"][0])
    assert sheets_fmt["xl/worksheets/sheet3.xml"][0] == []


# ---------------------------------------------------------------------------
# 3. Pandas Excel + all six CSV export paths
# ---------------------------------------------------------------------------


def test_tab_script_viewers_save_current_table_as_xlsx_and_csv(tmp_path):
    from modules.toolkit_ui.tab_script_viewers_mixin import ScriptResultViewersMixin

    class _DummyViewer(ScriptResultViewersMixin):
        def __init__(self):
            self.logs = []
            self.script_table_results = [
                {
                    "title": "demo",
                    "columns": ["=HDR", "val", "text"],
                    "rows": [
                        ["=CMD|' /C calc'!A0", -12.5, "正常"],
                        ["+SUM(1,2)", "-12.5", "@HYPERLINK"],
                        ["\t=1+1", 3.5, "-SUM(A1)"],
                    ],
                }
            ]
            self.current_script_table_index = 0

        def append_script_log(self, msg):
            self.logs.append(msg)

        def _safe_script_output_name(self, name, fallback):
            return fallback

    viewer = _DummyViewer()

    xlsx_out = tmp_path / "script_table.xlsx"
    viewer.save_current_table_as(dest_path=str(xlsx_out))
    sheets = _read_xlsx_sheets_xml(xlsx_out)
    assert len(sheets) == 1
    formulas, _ = next(iter(sheets.values()))
    assert formulas == []

    csv_out = tmp_path / "script_table.csv"
    viewer.save_current_table_as(dest_path=str(csv_out))
    with open(csv_out, "r", encoding="utf-8-sig", newline="") as f:
        parsed_rows = list(csv.reader(f))
    assert parsed_rows[0] == ["'=HDR", "val", "text"]
    assert parsed_rows[1] == ["'=CMD|' /C calc'!A0", "-12.5", "正常"]
    assert parsed_rows[2] == ["'+SUM(1,2)", "-12.5", "'@HYPERLINK"]
    assert parsed_rows[3] == ["'\t=1+1", "3.5", "'-SUM(A1)"]


def test_tab_script_viewers_display_script_result_csv(tmp_path):
    from modules.script_api import TableResult
    from modules.toolkit_ui.tab_script_viewers_mixin import ScriptResultViewersMixin

    class _DummyViewer(ScriptResultViewersMixin):
        def __init__(self):
            self.logs = []
            self.script_figure_results = []
            self.script_table_results = []
            self.script_last_output_dir = None

        def append_script_log(self, msg):
            self.logs.append(msg)

        def get_script_output_dir(self, script_name):
            return str(tmp_path)

        def _safe_script_output_name(self, name, fallback):
            return fallback

        def _unique_path(self, folder, filename):
            return os.path.join(folder, filename)

        def show_script_figure_at(self, idx):
            return

        def show_script_table_at(self, idx):
            return

        def _refresh_script_output_buttons(self):
            return

        def _update_chart_preview(self, msg, path):
            return

    tbl = TableResult(
        title="t1",
        columns=["=COL", "num"],
        rows=[["=1+1", -7.25], ["-SUM(A1)", "-0.5"]],
    )
    viewer = _DummyViewer()
    viewer.display_script_result(tbl)

    out_csv = tmp_path / "custom_table_1.csv"
    with open(out_csv, "r", encoding="utf-8-sig", newline="") as f:
        parsed = list(csv.reader(f))
    assert parsed[0] == ["'=COL", "num"]
    assert parsed[1] == ["'=1+1", "-7.25"]
    assert parsed[2] == ["'-SUM(A1)", "-0.5"]


def test_wordlist_document_to_csv_text_neutralizes_and_preserves_normal_roundtrip():
    doc = {
        "title": "安全测试字表",
        "groups": [
            {
                "name": "=GRP",
                "note": "+NOTE",
                "tags": ["@TAG"],
                "meta": {"=METAKEY": "-SUM(A1)", "偏移": "-12.5"},
                "items": [
                    {
                        "label": "\t=WORD",
                        "note": "-1+1",
                        "tags": ["正常标签"],
                        "aliases": ["=ALIAS"],
                        "metadata_source": "人工",
                        "meta": {},
                    }
                ],
            }
        ],
    }
    csv_text = document_to_csv_text(doc)
    rows = list(csv.reader(io.StringIO(csv_text)))
    assert "'=METAKEY" in rows[0]
    data_row = rows[1]
    assert data_row[0] == "'=GRP"
    assert data_row[1] == "'+NOTE"
    assert data_row[2] == "'@TAG"
    # normalize_wordlist_document strips leading whitespace from label before export
    assert data_row[3] == "'=WORD"
    assert data_row[4] == "'-1+1"
    assert data_row[5] == "正常标签"
    assert data_row[6] == "'=ALIAS"
    assert "'-SUM(A1)" in data_row
    assert "-12.5" in data_row

    # Normal wordlist still round-trips identically
    normal_doc = {
        "title": "常规字表",
        "groups": [
            {
                "name": "阴平",
                "note": "第一组",
                "tags": ["目标"],
                "meta": {"偏移": "-2.5"},
                "items": [{"label": "妈妈", "note": "常规", "tags": ["常用"], "aliases": ["mama"]}],
            }
        ],
    }
    reimported = build_document_from_csv_text(document_to_csv_text(normal_doc), title="常规字表")
    assert reimported["groups"][0]["name"] == "阴平"
    assert reimported["groups"][0]["items"][0]["label"] == "妈妈"
    assert reimported["groups"][0]["items"][0]["meta"]["偏移"] == "-2.5"


def test_project_tools_export_named_project_files_sanitizes_csv(tmp_path):
    from modules.toolkit_ui.tab_project_tools_mixin import ProjectToolsTabMixin

    raw_root = tmp_path / "raw"
    named_root = tmp_path / "named"
    index_path = tmp_path / "index.csv"
    (raw_root / "audio").mkdir(parents=True)
    (raw_root / "audio" / "sample.wav").write_bytes(b"RIFF")

    project_data = {
        "version": "1.0",
        "speakers": {
            "s1": {
                "id": "s1",
                "name": "=SPK",
                "long_audio_path": None,
                "pending_batch_paths": [],
                "items": {
                    "i1": {
                        "label": "+WORD",
                        "group": "@GRP",
                        "path": "audio/sample.wav",
                        "start": -0.5,
                        "end": 1.25,
                    }
                },
            }
        },
    }
    ProjectToolsTabMixin._export_named_project_files(
        project_data, str(raw_root), str(named_root), str(index_path)
    )
    with open(index_path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["发音人"] == "'=SPK"
    assert rows[0]["组别"] == "'@GRP"
    assert rows[0]["条目"] == "'+WORD"
    assert rows[0]["开始秒"] == "-0.5"


def test_export_dialog_chart_table_data_sanitizes_csv(tmp_path, monkeypatch):
    import modules.gui.chart_dialogs.export_dialog as ed

    out_csv = tmp_path / "chart.csv"
    monkeypatch.setattr(ed, "filedialog", types.SimpleNamespace(asksaveasfilename=lambda **kw: str(out_csv)))
    monkeypatch.setattr(ed, "messagebox", None)

    dummy = types.SimpleNamespace(
        _get_current_data_entries=lambda: [
            {
                "speaker_name": "=SPK",
                "group": "+GRP",
                "label": "-SUM(A1)",
                "total_dur": -1.25,
                "active_ratio": 0.95,
            }
        ]
    )
    ed.AcousticChartExportDialog.export_chart_table_data(dummy)
    with open(out_csv, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[1] == ["'=SPK", "'+GRP", "'-SUM(A1)", "-1.2500", "0.9500"]


def test_cli_do_run_script_sanitizes_csv(tmp_path):
    from modules.cli_app.toolkit_script_mixin import CLIToolkitScriptMixin

    emitted = []

    class _DummyCLIScript(CLIToolkitScriptMixin):
        def __init__(self):
            self.speakers = {}
            self.current_speaker = None
            self.project_path = None
            self.speaker_manager = types.SimpleNamespace(get_all_speakers=lambda: [])

        def _emit(self, ok, *args, **kwargs):
            emitted.append((ok, args, kwargs))

    cli = _DummyCLIScript()
    script_file = tmp_path / "dummy_script.py"
    script_file.write_text(
        'def run(ctx):\n'
        '    return ctx.table([["@CMD", -9.5], ["\\r=1+1", "-3.25"]], columns=["=COL", "neg"], title="out")\n',
        encoding="utf-8",
    )
    out_dir = tmp_path / "script_out"
    cli.do_run_script(f"{script_file} output_dir={out_dir} archive=false")
    assert emitted and emitted[-1][0] is True
    csv_files = list(out_dir.rglob("*.csv"))
    assert len(csv_files) == 1
    with open(csv_files[0], "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["'=COL", "neg"]
    assert rows[1] == ["'@CMD", "-9.5"]
    assert rows[2] == ["'\r=1+1", "-3.25"]


# ---------------------------------------------------------------------------
# 4. Static guardrail: zero raw xlsxwriter.Workbook(...) calls outside helper
# ---------------------------------------------------------------------------


def test_no_raw_xlsxwriter_workbook_calls_in_modules():
    modules_dir = Path(__file__).resolve().parent.parent / "modules"
    offenders = []
    for py_file in sorted(modules_dir.rglob("*.py")):
        rel = py_file.relative_to(modules_dir).as_posix()
        if rel == "export_service/spreadsheet_security.py":
            continue
        content = py_file.read_text(encoding="utf-8")
        for lineno, line in enumerate(content.splitlines(), start=1):
            if "xlsxwriter.Workbook(" in line:
                offenders.append(f"modules/{rel}:{lineno}: {line.strip()}")
    assert offenders == [], f"Found raw xlsxwriter.Workbook calls: {offenders}"
