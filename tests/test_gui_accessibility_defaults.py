import ast
import pathlib
import sys
import types
import tkinter as tk
from unittest.mock import patch

import customtkinter as ctk
import pytest

try:
    import sounddevice  # noqa: F401
except (ImportError, OSError):
    sys.modules.setdefault("sounddevice", types.ModuleType("sounddevice"))

from modules.ui_widgets import (
    CTkReleaseButton,
    MIN_TARGET_SIZE,
    ToolTip,
    configure_accessible_dialog,
    create_icon_button,
    is_icon_or_symbol_text,
)
from modules.gui.tree.tree_dialogs import CanvasButton
from modules.gui.app_core.legacy_text_dialog import RenameSpeakerDialog
from modules.gui.dialogs.formant_detection_dialog import FormantDetectionDialog


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _const_value(node):
    if isinstance(node, ast.Constant):
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
    ):
        return -node.operand.value
    return None


def _call_name(func):
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def test_static_gui_a11y_audit_passes():
    """Static AST audit across modules/gui and modules/toolkit_ui."""
    dirs = [REPO_ROOT / "modules" / "gui", REPO_ROOT / "modules" / "toolkit_ui"]

    resizable_false = []
    propagate_false = []
    small_targets = []
    unlabeled_icons = []

    for base in dirs:
        for path in sorted(base.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            rel = path.relative_to(REPO_ROOT).as_posix()
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                name = _call_name(node.func)
                if name == "resizable":
                    args = [_const_value(a) for a in node.args]
                    if len(args) >= 2 and args[0] is False and args[1] is False:
                        resizable_false.append((rel, node.lineno))
                elif name in ("pack_propagate", "grid_propagate"):
                    args = [_const_value(a) for a in node.args]
                    if args and args[0] is False:
                        propagate_false.append((rel, node.lineno, name))

                if name in (
                    "CTkButton",
                    "CTkReleaseButton",
                    "CTkSwitch",
                    "CTkCheckBox",
                    "CanvasButton",
                    "Button",
                    "Checkbutton",
                    "create_icon_button",
                ):
                    kws = {kw.arg: _const_value(kw.value) for kw in node.keywords if kw.arg}
                    for dim_key in (
                        "width",
                        "height",
                        "switch_width",
                        "switch_height",
                        "checkbox_width",
                        "checkbox_height",
                    ):
                        val = kws.get(dim_key)
                        if isinstance(val, (int, float)) and 0 < val < MIN_TARGET_SIZE:
                            small_targets.append((rel, node.lineno, name, dim_key, val))

                    if name in ("CTkButton", "CTkReleaseButton", "CanvasButton", "Button", "create_icon_button"):
                        txt = kws.get("text")
                        tip = kws.get("tooltip")
                        has_tip = isinstance(tip, str) and bool(tip.strip())
                        if name == "CanvasButton":
                            if not has_tip and is_icon_or_symbol_text(txt):
                                unlabeled_icons.append((rel, node.lineno, name, txt))
                        elif isinstance(txt, str) and is_icon_or_symbol_text(txt) and not has_tip:
                            unlabeled_icons.append((rel, node.lineno, name, txt))

    assert resizable_false == [], f"Found resizable(False, False): {resizable_false}"
    assert propagate_false == [], f"Found propagate(False): {propagate_false}"
    assert small_targets == [], f"Found targets smaller than {MIN_TARGET_SIZE}px: {small_targets}"
    assert unlabeled_icons == [], f"Found unlabeled icon/symbol buttons: {unlabeled_icons}"


@pytest.fixture
def tk_root():
    try:
        root = ctk.CTk()
    except tk.TclError as exc:
        pytest.skip(f"No display available for Tk GUI test: {exc}")
    root.withdraw()
    yield root
    try:
        ToolTip.hide_current_tip()
        root.destroy()
    except Exception:
        pass


def test_create_icon_button_requires_tooltip_for_blank_or_symbol_text(tk_root):
    with pytest.raises(ValueError):
        create_icon_button(tk_root, text="", tooltip="")
    with pytest.raises(ValueError):
        create_icon_button(tk_root, text="✕", tooltip="   ")
    with pytest.raises(ValueError):
        create_icon_button(tk_root, text="✓")


def test_canvas_button_requires_tooltip_for_icon_only(tk_root):
    with pytest.raises(ValueError):
        CanvasButton(tk_root, size=36)
    with pytest.raises(ValueError):
        CanvasButton(tk_root, size=36, tooltip="   ")


def test_icon_button_and_canvas_button_tooltip_focus_and_min_size(tk_root):
    btn = create_icon_button(tk_root, text="", tooltip="添加发音人", width=16, height=18)
    btn.pack()
    tk_root.update_idletasks()
    assert btn.accessible_name == "添加发音人"
    assert btn._tooltip is not None
    assert btn._tooltip.text == "添加发音人"
    assert btn.cget("width") >= MIN_TARGET_SIZE
    assert btn.cget("height") >= MIN_TARGET_SIZE

    # FocusIn shows tooltip and FocusOut hides it
    btn._tooltip.focus_in()
    assert btn._tooltip.tipwindow is not None
    btn._tooltip.focus_out()
    assert btn._tooltip.tipwindow is None

    cbtn = CanvasButton(tk_root, size=18, tooltip="筛选：需检查条目")
    cbtn.pack()
    tk_root.update_idletasks()
    assert cbtn.accessible_name == "筛选：需检查条目"
    assert cbtn.size >= MIN_TARGET_SIZE
    assert cbtn._tooltip is not None
    cbtn._tooltip.focus_in()
    assert cbtn._tooltip.tipwindow is not None
    cbtn._tooltip.focus_out()
    assert cbtn._tooltip.tipwindow is None


def test_ctk_release_button_enforces_min_target_floor(tk_root):
    btn = CTkReleaseButton(tk_root, text="检测", width=16, height=18)
    assert btn.cget("width") >= MIN_TARGET_SIZE
    assert btn.cget("height") >= MIN_TARGET_SIZE


def test_configure_accessible_dialog_handles_uninitialized_toplevel():
    """configure_accessible_dialog should not fail if CTkToplevel.__init__ was mocked out."""
    dlg = ctk.CTkToplevel.__new__(ctk.CTkToplevel)
    with (
        patch.object(ctk.CTkToplevel, "resizable") as mock_resizable,
        patch.object(ctk.CTkToplevel, "winfo_screenwidth", return_value=1920),
        patch.object(ctk.CTkToplevel, "winfo_screenheight", return_value=1080),
        patch.object(ctk.CTkToplevel, "geometry") as mock_geometry,
    ):
        result = configure_accessible_dialog(dlg, 480, 440)
    assert result is None
    mock_resizable.assert_called_once_with(True, True)
    mock_geometry.assert_called_once()


def test_configure_accessible_dialog_resizable_and_scrollable(tk_root):
    dlg = ctk.CTkToplevel(tk_root)
    scroll = configure_accessible_dialog(dlg, 400, 300, scrollable=True, center_on=tk_root)
    dlg.update_idletasks()
    try:
        assert dlg.resizable() == (True, True)
        assert isinstance(scroll, ctk.CTkScrollableFrame)
        min_w, min_h = tk.Wm.wm_minsize(dlg)
        assert min_w > 0 and min_h > 0
    finally:
        dlg.destroy()


@pytest.mark.parametrize("scaling", [1.0, 1.5, 2.0])
def test_dialogs_render_at_100_150_200_scaling(tk_root, scaling):
    ctk.set_widget_scaling(scaling)
    ctk.set_window_scaling(scaling)
    try:
        with patch.object(tk_root, "wait_window", return_value=None):
            rename_dlg = RenameSpeakerDialog(tk_root, current_name="发音人A")
            rename_dlg.update_idletasks()
            assert rename_dlg.resizable() == (True, True)
            assert rename_dlg.btn_cancel.accessible_name == "取消"
            assert rename_dlg.btn_ok.accessible_name == "确认重命名"
            assert rename_dlg.btn_cancel._tooltip is not None
            assert rename_dlg.btn_ok._tooltip is not None
            rename_dlg.destroy()

        class _DummyApp:
            root = tk_root

        formant_dlg = FormantDetectionDialog(
            tk_root,
            _DummyApp(),
            voiced_duration=1.85,
            insufficient_data=False,
            reco_params=(5500.0, 5, 0.025, 50.0, 0.92),
            anti_params=(5000.0, 5, 0.030, 50.0, 0.88),
            fine_params=(5800.0, 5, 0.020, 50.0, 0.90),
        )
        formant_dlg.update_idletasks()
        assert formant_dlg.resizable() == (True, True)
        assert isinstance(formant_dlg._scroll_container, ctk.CTkScrollableFrame)
        formant_dlg.destroy()
    finally:
        ctk.set_widget_scaling(1.0)
        ctk.set_window_scaling(1.0)
