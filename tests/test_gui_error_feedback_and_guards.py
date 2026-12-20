"""Tests for unified Chinese error feedback, sidebar numeric validation, CSV export guard, and unsaved-change confirmations."""
import ast
import errno
import importlib
import json
import logging
import pathlib
import re
import sys
import types
import zipfile
from unittest.mock import MagicMock

import pytest

from modules.gui.widgets import (
    PHONTRACER_THEME,
    ask_yes_no_dialog,
    format_user_error,
    format_user_error_summary,
    show_error_dialog,
    show_warning_dialog,
)


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


class _FakeStringVar:
    def __init__(self, value=""):
        self._value = str(value)

    def get(self):
        return self._value

    def set(self, value):
        self._value = str(value)


class _FakeEntry:
    def __init__(self, value="", string_var=None):
        self._value = str(value)
        self._string_var = string_var
        self.border_color = PHONTRACER_THEME["border_strong"]
        self.border_width = 1
        self._validation_invalid = False
        self._last_val = self._value

    def get(self):
        if self._string_var is not None:
            return self._string_var.get()
        return self._value

    def delete(self, _start, _end=None):
        self._value = ""
        if self._string_var is not None:
            self._string_var.set("")

    def insert(self, _index, text):
        self._value = str(text)
        if self._string_var is not None:
            self._string_var.set(str(text))

    def configure(self, **kwargs):
        if "border_color" in kwargs:
            self.border_color = kwargs["border_color"]
        if "border_width" in kwargs:
            self.border_width = kwargs["border_width"]


class _FakeLabel:
    def __init__(self):
        self.text = ""
        self._packed = False

    def winfo_exists(self):
        return True

    def winfo_manager(self):
        return "pack" if self._packed else ""

    def configure(self, **kwargs):
        if "text" in kwargs:
            self.text = kwargs["text"]

    def pack(self, **_kwargs):
        self._packed = True

    def pack_forget(self):
        self._packed = False


class _FakeRoot:
    def __init__(self):
        self._next_id = 1
        self.scheduled = {}

    def after(self, _ms, callback):
        job_id = f"job-{self._next_id}"
        self._next_id += 1
        self.scheduled[job_id] = callback
        return job_id

    def after_cancel(self, job_id):
        self.scheduled.pop(job_id, None)

    def flush_scheduled(self):
        callbacks = list(self.scheduled.values())
        self.scheduled.clear()
        for cb in callbacks:
            cb()


def test_format_user_error_maps_common_exceptions_without_raw_leakage():
    cases = [
        (PermissionError("SECRET_LOCKED_FILE"), "占用"),
        (FileNotFoundError("SECRET_MISSING_PATH"), "找不到"),
        (UnicodeDecodeError("utf-8", b"\xff", 0, 1, "SECRET_BAD_BYTE"), "编码"),
        (json.JSONDecodeError("SECRET_JSON_MSG", "{}", 0), "JSON"),
        (zipfile.BadZipFile("SECRET_ZIP_ERR"), "压缩包"),
        (ValueError("SECRET_VAL_ERR"), "格式或参数"),
        (KeyError("SECRET_KEY_ERR"), "缺少必要字段"),
        (OSError(errno.ENOSPC, "SECRET_DISK_FULL"), "磁盘空间"),
        (RuntimeError("SECRET_INTERNAL_CRASH"), "内部异常"),
    ]
    for exc, expected_keyword in cases:
        msg = format_user_error("导出 CSV", exc)
        assert "导出 CSV失败" in msg
        assert expected_keyword in msg
        assert "SECRET_" not in msg
        summary = format_user_error_summary("图表渲染", exc)
        assert "图表渲染失败" in summary
        assert "SECRET_" not in summary


def test_show_error_dialog_logs_traceback_and_passes_parent(monkeypatch, caplog):
    from modules.gui.widgets import ctk_patches

    captured = {}

    def fake_showerror(title, message, **kwargs):
        captured["title"] = title
        captured["message"] = message
        captured["kwargs"] = kwargs

    monkeypatch.setattr(ctk_patches.messagebox, "showerror", fake_showerror)
    fake_parent = object()

    with caplog.at_level(logging.ERROR, logger="test.gui.errors"):
        try:
            raise PermissionError("RAW_SECRET_DETAIL")
        except PermissionError as exc:
            show_error_dialog("导出图表数据表", exc, parent=fake_parent, logger_name="test.gui.errors")

    assert captured["title"] == "错误"
    assert "导出图表数据表失败" in captured["message"]
    assert "RAW_SECRET_DETAIL" not in captured["message"]
    assert captured["kwargs"].get("parent") is fake_parent
    assert any("RAW_SECRET_DETAIL" in rec.getMessage() and rec.exc_info for rec in caplog.records)


def test_static_audit_zero_raw_exception_messageboxes_and_parent_params():
    gui_files = [REPO_ROOT / "main.py", REPO_ROOT / "toolkit.py"]
    for sub in (REPO_ROOT / "modules" / "gui", REPO_ROOT / "modules" / "toolkit_ui"):
        gui_files.extend(sorted(sub.rglob("*.py")))

    raw_hits = []
    missing_parent_targets = []
    target_names = ("legacy_text_dialog.py", "dialog_ai_prompt.py", "dialog_script_editor.py")

    for path in gui_files:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "messagebox":
                seg = ast.get_source_segment(src, node) or ""
                has_parent = any(kw.arg == "parent" for kw in node.keywords)
                if re.search(r"str\(\s*\w+\s*\)|\{e\}|\{exc\}|\{err\}|\{error\}|\{payload\}|\{ex\}", seg) or any(
                    isinstance(a, ast.Name) and a.id in ("e", "exc", "err", "error", "payload", "ex")
                    for a in node.args[1:]
                ):
                    raw_hits.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
                if not has_parent and path.name in target_names:
                    missing_parent_targets.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")

    assert raw_hits == [], f"Found raw exception messageboxes: {raw_hits}"
    assert missing_parent_targets == [], f"Found missing parent= in target dialogs: {missing_parent_targets}"

    export_src = (REPO_ROOT / "modules" / "gui" / "chart_dialogs" / "export_dialog.py").read_text(encoding="utf-8")
    assert "[:35]" not in export_src


def _ensure_sounddevice(monkeypatch):
    if "sounddevice" not in sys.modules:
        try:
            import sounddevice  # noqa: F401
        except OSError:
            monkeypatch.setitem(
                sys.modules,
                "sounddevice",
                types.SimpleNamespace(stop=lambda: None, play=lambda *a, **k: None),
            )


def _build_speaker_param_harness(monkeypatch):
    _ensure_sounddevice(monkeypatch)
    from modules.gui.app_core.speaker_param_mixin import AppSpeakerParamMixin

    class _Harness(AppSpeakerParamMixin):
        def __init__(self):
            self.root = _FakeRoot()
            self.last_params = {
                "pts": 10,
                "db": 20.0,
                "skip_front": 0.02,
                "pitch_floor": 75,
                "pitch_ceiling": 600,
                "voicing_threshold": 0.25,
                "formant_max_hz": 5500.0,
                "formant_count": 5,
                "formant_window_length": 0.025,
                "formant_pre_emphasis": 50.0,
            }
            self.lbl_param_validation_hint = _FakeLabel()
            self.var_drop_db = _FakeStringVar("20.0")
            self.var_min_dur = _FakeStringVar("0.02")
            self.entry_points = _FakeEntry("10")
            self.entry_drop_db = _FakeEntry("20.0", string_var=self.var_drop_db)
            self.entry_min_dur = _FakeEntry("0.02", string_var=self.var_min_dur)
            self.entry_pitch_floor = _FakeEntry("75")
            self.entry_pitch_ceiling = _FakeEntry("600")
            self.entry_voicing_threshold = _FakeEntry("0.25")
            self.entry_formant_max_hz = _FakeEntry("5500.0")
            self.entry_formant_count = _FakeEntry("5")
            self.entry_formant_window_length = _FakeEntry("0.025")
            self.entry_formant_pre_emphasis = _FakeEntry("50.0")

    return _Harness()


@pytest.mark.parametrize(
    "attr_name,param_key,invalid_val,expected_restored",
    [
        ("entry_points", "pts", "abc", "10"),
        ("entry_drop_db", "db", "", "20.0"),
        ("entry_min_dur", "skip_front", "-1", "0.02"),
        ("entry_pitch_floor", "pitch_floor", "not-an-int", "75"),
        ("entry_pitch_ceiling", "pitch_ceiling", "", "600"),
        ("entry_voicing_threshold", "voicing_threshold", "1.5", "0.25"),
        ("entry_formant_max_hz", "formant_max_hz", "0", "5500.0"),
        ("entry_formant_count", "formant_count", "xyz", "5"),
        ("entry_formant_window_length", "formant_window_length", "", "0.025"),
        ("entry_formant_pre_emphasis", "formant_pre_emphasis", "-10", "50.0"),
    ],
)
def test_all_10_sidebar_numeric_entries_highlight_and_rollback(monkeypatch, attr_name, param_key, invalid_val, expected_restored):
    h = _build_speaker_param_harness(monkeypatch)
    entry = getattr(h, attr_name)
    old_param = h.last_params[param_key]
    entry.delete(0, "end")
    entry.insert(0, invalid_val)

    h._check_general_params()
    h._check_f0_params(None)
    h._check_formant_params(None)

    assert entry._validation_invalid is True
    assert entry.border_color == PHONTRACER_THEME["danger"]
    assert h.lbl_param_validation_hint.text != ""
    assert h.last_params[param_key] == old_param

    h.root.flush_scheduled()
    assert entry.get() == expected_restored
    assert entry._validation_invalid is False
    assert entry.border_color == PHONTRACER_THEME["border_strong"]
    assert h.lbl_param_validation_hint.text == ""


def test_sidebar_pitch_floor_ceiling_cross_validation_and_valid_updates(monkeypatch):
    h = _build_speaker_param_harness(monkeypatch)
    h.entry_pitch_floor.delete(0, "end")
    h.entry_pitch_floor.insert(0, "700")
    recompute = h._check_f0_params(None)
    assert recompute is False
    assert h.entry_pitch_floor.border_color == PHONTRACER_THEME["danger"]
    assert "小于基频上限" in h.lbl_param_validation_hint.text
    h.root.flush_scheduled()
    assert h.entry_pitch_floor.get() == "75"

    # Valid update still triggers recompute
    h.entry_pitch_floor.delete(0, "end")
    h.entry_pitch_floor.insert(0, "90")
    assert h._check_f0_params(None) is True
    assert h.last_params["pitch_floor"] == 90


def test_export_chart_table_data_catches_permission_error(monkeypatch, tmp_path):
    from modules.gui.chart_dialogs import export_dialog as ed_mod
    from modules.gui.widgets import ctk_patches

    out_file = tmp_path / "locked.csv"
    monkeypatch.setattr(ed_mod, "filedialog", types.SimpleNamespace(asksaveasfilename=lambda **_kw: str(out_file)))
    shown = {}

    def fake_showerror(title, message, **kwargs):
        shown["title"] = title
        shown["message"] = message
        shown["parent"] = kwargs.get("parent")

    monkeypatch.setattr(ctk_patches.messagebox, "showerror", fake_showerror)
    monkeypatch.setattr("builtins.open", lambda *_a, **_kw: (_ for _ in ()).throw(PermissionError("locked.csv")))

    dlg = object.__new__(ed_mod.AcousticChartExportDialog)
    dlg.winfo_exists = lambda: True
    dlg.winfo_toplevel = lambda: dlg
    dlg._get_current_data_entries = lambda: [
        {"speaker_name": "S1", "group": "G1", "label": "词1", "total_dur": 0.5, "active_ratio": 0.9}
    ]
    dlg.export_chart_table_data()

    assert shown["title"] == "错误"
    assert "导出图表数据表失败" in shown["message"]
    assert "占用" in shown["message"]
    assert "locked.csv" not in shown["message"]
    assert shown["parent"] is dlg


def test_visual_splitter_on_close_confirmation_guard(monkeypatch):
    if "sounddevice" not in sys.modules:
        try:
            import sounddevice  # noqa: F401
        except OSError:
            monkeypatch.setitem(sys.modules, "sounddevice", types.SimpleNamespace(stop=lambda: None, play=lambda *a, **k: None))

    splitter_mod = importlib.import_module("modules.gui.splitter.splitter_window")
    VisualSplitter = splitter_mod.VisualSplitter

    def _make_splitter(undo_stack=None, segments=None, applied=False):
        s = object.__new__(VisualSplitter)
        s.undo_stack = list(undo_stack or [])
        s.segments = list(segments or [])
        s.deleted_indices = set()
        s._applied = applied
        s.stopped = False
        s.destroyed = False
        s.stop_playback = lambda: setattr(s, "stopped", True)
        s.destroy = lambda: setattr(s, "destroyed", True)
        return s

    # Clean splitter closes directly without prompting
    asked = []
    monkeypatch.setattr(splitter_mod, "ask_yes_no_dialog", lambda *a, **k: asked.append((a, k)) or False)
    clean = _make_splitter()
    clean.on_close()
    assert asked == []
    assert clean.destroyed is True

    # Dirty splitter with undo_stack: cancel aborts close
    dirty = _make_splitter(undo_stack=[{"snap": 1}])
    dirty.on_close()
    assert len(asked) == 1
    assert asked[0][1].get("parent") is dirty
    assert dirty.destroyed is False

    # Dirty splitter with _user_modified: confirm closes
    monkeypatch.setattr(splitter_mod, "ask_yes_no_dialog", lambda *a, **k: True)
    dirty_mod = _make_splitter(segments=[{"_user_modified": True}])
    dirty_mod.on_close()
    assert dirty_mod.stopped is True
    assert dirty_mod.destroyed is True

    # Already applied splitter closes without prompting
    asked.clear()
    monkeypatch.setattr(splitter_mod, "ask_yes_no_dialog", lambda *a, **k: asked.append(1) or False)
    applied = _make_splitter(undo_stack=[{"snap": 1}], applied=True)
    applied.on_close()
    assert asked == []
    assert applied.destroyed is True


def test_wordlist_editor_new_document_confirmation_guard(monkeypatch):
    from modules.gui.wordlist_editor import editor_table_mixin as etm

    class _EditorHarness(etm.EditorTableMixin):
        def __init__(self, doc):
            self.document = doc
            self.set_calls = []

        def get_document(self):
            return self.document

        def set_document(self, doc, path=None):
            self.set_calls.append(doc)
            self.document = doc

    # Non-empty doc + user cancels -> preserved
    ed = _EditorHarness({"title": "实验字表", "groups": [{"name": "G1", "items": [{"label": "八"}]}]})
    monkeypatch.setattr(etm, "ask_yes_no_dialog", lambda *a, **k: False)
    assert ed.new_document_with_confirm() is False
    assert ed.set_calls == []

    # Non-empty doc + user confirms -> cleared
    monkeypatch.setattr(etm, "ask_yes_no_dialog", lambda *a, **k: True)
    assert ed.new_document_with_confirm() is True
    assert ed.set_calls == [{}]

    # Empty doc -> clears without prompt
    called = []
    ed_empty = _EditorHarness({"title": "未命名字表", "groups": [{"name": "未分组", "items": []}]})
    monkeypatch.setattr(etm, "ask_yes_no_dialog", lambda *a, **k: called.append(1) or False)
    assert ed_empty.new_document_with_confirm() is True
    assert called == []
    assert ed_empty.set_calls == [{}]


def test_toolkit_clear_merge_list_and_aux_wordlist_guards(monkeypatch):
    if "sounddevice" not in sys.modules:
        try:
            import sounddevice  # noqa: F401
        except OSError:
            monkeypatch.setitem(sys.modules, "sounddevice", types.SimpleNamespace(stop=lambda: None, play=lambda *a, **k: None))

    abm = importlib.import_module("modules.toolkit_ui.tab_audio_batch_mixin")
    tgm = importlib.import_module("modules.toolkit_ui.tab_textgrid_wordlist_mixin")

    # 1) clear_merge_list
    class _MergeHarness(abm.AudioBatchTabMixin):
        def __init__(self):
            self.merge_files = ["a.wav", "b.wav"]
            self.tree_merge = MagicMock()
            self.tree_merge.get_children.return_value = ("i1", "i2")
            self.refreshed = 0

        def _refresh_merge_ui(self):
            self.refreshed += 1

    mh = _MergeHarness()
    monkeypatch.setattr(abm, "ask_yes_no_dialog", lambda *a, **k: False)
    assert mh.clear_merge_list() is False
    assert mh.merge_files == ["a.wav", "b.wav"]
    assert mh.refreshed == 0

    monkeypatch.setattr(abm, "ask_yes_no_dialog", lambda *a, **k: True)
    assert mh.clear_merge_list() is True
    assert mh.merge_files == []
    mh.tree_merge.delete.assert_called_once_with("i1", "i2")
    assert mh.refreshed == 1

    # 2) clear_textgrid_aux_wordlist
    class _AuxHarness(tgm.TextGridWordlistTabMixin):
        def __init__(self):
            self.textgrid_wordlist_records = [{"label": "八"}]
            self.textgrid_wordlist_path = "/tmp/aux.txt"
            self.colors = {"muted": "#64748B"}
            self.lbl_textgrid_wordlist = MagicMock()
            self.preview_refreshed = 0

        def refresh_textgrid_preview(self):
            self.preview_refreshed += 1

    ah = _AuxHarness()
    monkeypatch.setattr(tgm, "ask_yes_no_dialog", lambda *a, **k: False)
    assert ah.clear_textgrid_aux_wordlist() is False
    assert len(ah.textgrid_wordlist_records) == 1
    assert ah.textgrid_wordlist_path == "/tmp/aux.txt"

    monkeypatch.setattr(tgm, "ask_yes_no_dialog", lambda *a, **k: True)
    assert ah.clear_textgrid_aux_wordlist() is True
    assert ah.textgrid_wordlist_records == []
    assert ah.textgrid_wordlist_path is None
    assert ah.preview_refreshed == 1
