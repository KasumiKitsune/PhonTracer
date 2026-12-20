"""Static and behavioral regression tests for unified Chinese UI glossary and copy."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from modules.core import ui_copy

REPO_ROOT = Path(__file__).resolve().parents[1]
UI_SCAN_DIRS = (
    REPO_ROOT / "modules" / "gui",
    REPO_ROOT / "modules" / "toolkit_ui",
)

FORBIDDEN_LEGACY_COPY = (
    "组 tag",
    "词项 tag",
    "发音阈值",
    "条目自定",
    "使用手册正在编写中",
    "点击下方按钮导入文件",
    "归档本次运行到工程",
    "自动归档到当前工程",
    "复制Agent提示词",
    "AI提示词",
    "导入词表文件",
    "0 个项",
    "字词条目",
    "分析项",
    "选择TextGrid导出文件夹",
    "导出Excel",
)

FORBIDDEN_ENGLISH_FILETYPES = (
    "Supported Files",
    "Text/CSV Files",
    "Text Files",
    "CSV Files",
    "All Files",
    "Audio Files",
    "JSON Files",
    "TextGrid Files",
    "Excel Spreadsheet",
    "PhonTracer Project",
    "WAV Audio",
)


def _iter_ui_python_files():
    for base_dir in UI_SCAN_DIRS:
        for path in sorted(base_dir.rglob("*.py")):
            if "__pycache__" not in path.parts:
                yield path


def test_ui_copy_module_is_zero_dependency_and_complete():
    src_path = REPO_ROOT / "modules" / "core" / "ui_copy.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    imports = [
        node for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    assert imports == [], "modules/core/ui_copy.py must remain zero-dependency"

    # Core glossary constants
    assert ui_copy.TERM_ITEM == "词条"
    assert ui_copy.TERM_WORDLIST == "字表"
    assert ui_copy.TERM_VOICING_THRESHOLD == "浊音阈值"
    assert ui_copy.TERM_TAG == "标签"
    assert ui_copy.TERM_GROUP_TAG == "组标签"
    assert ui_copy.TERM_ITEM_TAG == "词条标签"
    assert ui_copy.TERM_ITEM_NOTE == "词条备注"
    assert ui_copy.TERM_ITEM_CUSTOM_SOURCE == "词条自定"
    assert ui_copy.TERM_AI_PROMPT == "AI 提示词"
    assert ui_copy.TERM_COPY_AI_PROMPT == "复制 AI 提示词"
    assert ui_copy.TERM_IMPORT_WORDLIST_FILE == "导入字表文件"

    # Archive control copy consistency
    assert ui_copy.LABEL_AUTO_ARCHIVE == "自动归档"
    assert ui_copy.LABEL_WRITE_TO_PROJECT == "写入工程"
    assert f"[{ui_copy.LABEL_WRITE_TO_PROJECT}]" in ui_copy.LOG_SCRIPT_ARCHIVE_HINT
    assert f"[{ui_copy.LABEL_AUTO_ARCHIVE}]" in ui_copy.LOG_SCRIPT_ARCHIVE_HINT

    # All FILETYPES_* presets must be non-empty tuples of (chinese_label, wildcard) pairs
    preset_names = [name for name in dir(ui_copy) if name.startswith("FILETYPES_")]
    assert len(preset_names) >= 10
    for name in preset_names:
        preset = getattr(ui_copy, name)
        assert isinstance(preset, tuple) and len(preset) > 0, f"{name} must be a non-empty tuple"
        for entry in preset:
            assert isinstance(entry, tuple) and len(entry) == 2, f"{name} entry {entry!r} invalid"
            label, pattern = entry
            assert isinstance(label, str) and label.strip()
            assert isinstance(pattern, str) and "*" in pattern
            for forbidden in FORBIDDEN_ENGLISH_FILETYPES:
                assert forbidden not in label, f"{name} contains forbidden English label {forbidden!r}"


def test_no_forbidden_legacy_copy_in_ui_modules():
    violations = []
    for path in _iter_ui_python_files():
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(REPO_ROOT).as_posix()
        for line_no, line in enumerate(text.splitlines(), 1):
            for term in FORBIDDEN_LEGACY_COPY:
                if term in line:
                    violations.append(f"{rel}:{line_no}: found deprecated term {term!r}")
    assert not violations, "\n".join(violations)


def test_no_english_filetypes_in_ui_modules():
    violations = []
    for path in _iter_ui_python_files():
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(REPO_ROOT).as_posix()
        for line_no, line in enumerate(text.splitlines(), 1):
            for label in FORBIDDEN_ENGLISH_FILETYPES:
                if label in line:
                    violations.append(f"{rel}:{line_no}: found English filetype label {label!r}")
    assert not violations, "\n".join(violations)


def test_about_dialog_missing_manual_shows_missing_file_warning():
    from modules.gui.dialogs import about_dialog

    fake_self = SimpleNamespace()
    missing_path = "/nonexistent/assets/manual/manual.html"
    with (
        patch.object(about_dialog, "get_asset_path", return_value=missing_path),
        patch.object(about_dialog.os.path, "exists", return_value=False),
        patch.object(about_dialog.tk.messagebox, "showwarning") as mock_warn,
    ):
        about_dialog.AboutDialog.open_manual(fake_self)

    mock_warn.assert_called_once()
    args, kwargs = mock_warn.call_args
    assert args[0] == "提示"
    assert "未找到本地使用手册文件" in args[1]
    assert missing_path in args[1]
    assert "使用手册正在编写中" not in args[1]
    assert kwargs.get("parent") is fake_self


def test_tree_item_details_dialog_uses_unified_glossary_labels():
    from modules.gui.tree.tree_dialogs import ItemPropertiesDialog

    dummy = ItemPropertiesDialog.__new__(ItemPropertiesDialog)
    dummy.item = {
        "wordlist_version": "v2",
        "wordlist_title": "测试字表",
        "group_note": "组注",
        "group_tags": ["主测试"],
        "item_note": "词条注",
        "item_tags": ["目标词"],
        "item_aliases": [],
        "metadata_source": "manual",
        "item_meta": {},
        "voicing_threshold": 0.3,
        "show_f3": True,
    }
    dummy.app_state_params = {
        "pitch_floor": 75.0,
        "pitch_ceiling": 600.0,
        "voicing_threshold": 0.25,
        "formant_max_hz": 5500.0,
        "formant_count": 5,
        "formant_window_length": 0.025,
        "formant_pre_emphasis": 50.0,
        "show_f3": False,
    }

    wl_rows = dict(dummy._wordlist_rows())
    assert "组标签" in wl_rows
    assert "词条备注" in wl_rows
    assert "词条标签" in wl_rows
    assert "组 tag" not in wl_rows
    assert "词项 tag" not in wl_rows

    ac_rows = dict(dummy._acoustic_rows())
    assert "浊音阈值" in ac_rows
    assert "发音阈值" not in ac_rows
    assert "(词条自定)" in ac_rows["浊音阈值"]
    assert "(发音人默认)" in ac_rows["基频下限"]
    assert "(词条自定)" in ac_rows["显示/导出 F3"]
