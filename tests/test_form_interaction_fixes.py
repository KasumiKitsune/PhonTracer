# -*- coding: utf-8 -*-
"""
主程序、语谱图面板、高级字表编辑器与脚本工作台表单及快捷键交互缺陷回归测试。
"""
import types
import tkinter as tk
import customtkinter as ctk
import pytest

from modules.gui.app_core.layout_mixin import AppLayoutMixin
from modules.gui.wordlist_editor import VisualWordlistEditor
from modules.spectrogram_panel import SpectrogramPanel
from modules.wordlist_v2 import CORE_META_FIELDS
import toolkit


_SHARED_ROOT = None


def _get_shared_root():
    global _SHARED_ROOT
    if _SHARED_ROOT is None:
        _SHARED_ROOT = ctk.CTk()
        _SHARED_ROOT.withdraw()
    tk._default_root = _SHARED_ROOT
    return _SHARED_ROOT


def teardown_module(module):
    import matplotlib.pyplot as plt
    plt.close("all")
    tk._default_root = None


# ---------------------------------------------------------------------------
# 1. layout_mixin.setup_entry_behavior 聚焦边框保留测试
# ---------------------------------------------------------------------------

def test_setup_entry_behavior_keeps_focus_border_for_inner_entry():
    root = _get_shared_root()
    host = ctk.CTkFrame(root)
    entry = ctk.CTkEntry(host, width=80)
    other = ctk.CTkEntry(host, width=80)
    entry.pack()
    other.pack()

    class _DummyRoot:
        def __init__(self):
            self.focused = None
            self.raise_on_focus = False

        def focus_get(self):
            if self.raise_on_focus:
                raise KeyError("popdown")
            return self.focused

        def focus_set(self):
            self.focused = self

    class _LayoutHarness(AppLayoutMixin):
        def __init__(self, dummy_root):
            self.root = dummy_root
            self.param_changes = 0

        def on_param_change(self):
            self.param_changes += 1

    dummy_root = _DummyRoot()
    harness = _LayoutHarness(dummy_root)

    bound = {}
    orig_bind = entry.bind

    def _capture_bind(sequence=None, command=None, add=True):
        if sequence and command:
            bound[sequence] = command
        return orig_bind(sequence, command, add)

    entry.bind = _capture_bind
    harness.setup_entry_behavior(entry, "pts")

    def _light(color):
        return color[0] if isinstance(color, (list, tuple)) else color

    # 1) 内部 _entry 持焦点时，鼠标移出仍保留蓝色高亮边框
    dummy_root.focused = entry._entry
    bound["<Enter>"](None)
    bound["<Leave>"](None)
    assert _light(entry.cget("border_color")) == "#2563EB"
    assert entry.cget("border_width") == 2

    # 2) 外层 entry 持焦点时，鼠标移出同样保留蓝色高亮边框
    dummy_root.focused = entry
    bound["<Enter>"](None)
    bound["<Leave>"](None)
    assert _light(entry.cget("border_color")) == "#2563EB"
    assert entry.cget("border_width") == 2

    # 3) 焦点在其他控件时，鼠标移出恢复默认灰色边框
    dummy_root.focused = other._entry
    bound["<Leave>"](None)
    assert list(entry.cget("border_color")) == ["#CBD5E1", "#475569"]
    assert entry.cget("border_width") == 1

    # 4) focus_get() 抛异常或返回 None 时安全恢复默认边框
    bound["<Enter>"](None)
    dummy_root.raise_on_focus = True
    bound["<Leave>"](None)
    assert list(entry.cget("border_color")) == ["#CBD5E1", "#475569"]
    assert entry.cget("border_width") == 1

    bound["<Enter>"](None)
    dummy_root.raise_on_focus = False
    dummy_root.focused = None
    bound["<Leave>"](None)
    assert list(entry.cget("border_color")) == ["#CBD5E1", "#475569"]
    assert entry.cget("border_width") == 1

    host.destroy()


# ---------------------------------------------------------------------------
# 2. toolbar_nav_mixin 避免重复绑定 Ctrl+Z/Y 及独立运行输入框保护
# ---------------------------------------------------------------------------

def test_spectrogram_panel_no_duplicate_undo_redo_when_app_binds_shortcuts():
    root = _get_shared_root()
    top = ctk.CTkToplevel(root)
    top.geometry("700x500+0+0")

    class _AppStub(AppLayoutMixin):
        def __init__(self, win):
            self.root = win
            self.spectrogram_panel = None

    app = _AppStub(top)

    panel_binds = []
    orig_top_bind = top.bind

    def _record_panel_bind(sequence=None, func=None, add=None):
        if sequence in ("<Control-z>", "<Control-Z>", "<Control-y>", "<Control-Y>"):
            panel_binds.append(sequence)
        return orig_top_bind(sequence, func, add)

    top.bind = _record_panel_bind
    panel = SpectrogramPanel(
        parent=top,
        icons={},
        on_time_changed_callback=lambda item: None,
        on_auto_detect_callback=lambda item: None,
        on_export_callback=lambda: None,
        app=app,
    )
    top.bind = orig_top_bind
    assert panel_binds == [], f"ToolbarNavMixin should not bind undo/redo when app manages global shortcuts, got {panel_binds}"

    app.spectrogram_panel = panel
    app._bind_global_shortcuts()

    counts = {"undo": 0, "redo": 0}
    panel.undo_last_action = lambda: counts.__setitem__("undo", counts["undo"] + 1)
    panel.redo_last_action = lambda: counts.__setitem__("redo", counts["redo"] + 1)
    if getattr(panel, "btn_undo", None) is not None:
        panel.btn_undo.configure(state="normal")

    # 非输入框控件触发 Ctrl+Z / Ctrl+Y：仅触发一次（无双倍撤销/重做）
    canvas_widget = panel.canvas.get_tk_widget()
    top.update()
    canvas_widget.focus_force()
    top.update()
    canvas_widget.event_generate("<Control-z>")
    canvas_widget.event_generate("<Control-y>")
    top.update()
    assert counts["undo"] == 1
    assert counts["redo"] == 1

    # 输入框持焦点时触发 Ctrl+Z / Ctrl+Y：不误触发频谱图撤销/重做
    entry = ctk.CTkEntry(top, width=100)
    entry.pack()
    top.update()
    entry._entry.focus_force()
    top.update()
    entry._entry.event_generate("<Control-z>")
    entry._entry.event_generate("<Control-y>")
    top.update()
    assert counts["undo"] == 1
    assert counts["redo"] == 1

    top.destroy()


def test_spectrogram_panel_standalone_fallback_protects_text_inputs():
    root = _get_shared_root()
    top = ctk.CTkToplevel(root)
    top.geometry("700x500+0+0")

    panel = SpectrogramPanel(
        parent=top,
        icons={},
        on_time_changed_callback=lambda item: None,
        on_auto_detect_callback=lambda item: None,
        on_export_callback=lambda: None,
        app=None,
    )

    counts = {"undo": 0, "redo": 0}
    panel.undo_last_action = lambda: counts.__setitem__("undo", counts["undo"] + 1)
    panel.redo_last_action = lambda: counts.__setitem__("redo", counts["redo"] + 1)
    if getattr(panel, "btn_undo", None) is not None:
        panel.btn_undo.configure(state="normal")

    # 输入框内按 Ctrl+Z / Ctrl+Y 不应误触发
    entry = ctk.CTkEntry(top, width=100)
    entry.place(x=10, y=10)
    top.update()
    entry._entry.focus_force()
    top.update()
    entry._entry.event_generate("<Control-z>")
    entry._entry.event_generate("<Control-y>")
    top.update()
    assert counts["undo"] == 0
    assert counts["redo"] == 0

    # 非输入框区域触发兜底撤销/重做
    canvas_widget = panel.canvas.get_tk_widget()
    canvas_widget.focus_force()
    top.update()
    canvas_widget.event_generate("<Control-z>")
    canvas_widget.event_generate("<Control-y>")
    top.update()
    assert counts["undo"] == 1
    assert counts["redo"] == 1

    top.destroy()


# ---------------------------------------------------------------------------
# 3. VisualWordlistEditor 空选态禁用、CTkEntry 行内编辑、单窗 CTkToplevel 自定义字段
# ---------------------------------------------------------------------------

def _make_sample_wordlist_doc():
    return {
        "title": "交互测试字表",
        "groups": [
            {
                "id": "g1",
                "name": "第一组",
                "note": "组备注",
                "tags": ["主测试"],
                "meta": {},
                "items": [
                    {
                        "id": "i1",
                        "label": "妈",
                        "note": "阴平",
                        "tags": ["目标词"],
                        "aliases": ["ma1"],
                        "meta": {"方言点": "北京"},
                        "metadata_source": "manual",
                    },
                    {
                        "id": "i2",
                        "label": "麻",
                        "note": "阳平",
                        "tags": ["目标词"],
                        "aliases": [],
                        "meta": {},
                        "metadata_source": "manual",
                    },
                ],
            }
        ],
    }


def test_wordlist_editor_empty_selection_disables_item_controls():
    root = _get_shared_root()
    top = ctk.CTkToplevel(root)
    top.geometry("960x640")
    top.withdraw()

    editor = VisualWordlistEditor(top)
    editor.pack(fill=tk.BOTH, expand=True)
    editor.set_document(_make_sample_wordlist_doc())
    top.update_idletasks()

    def _widget_state(w):
        if isinstance(w, ctk.CTkTextbox):
            return w._textbox.cget("state")
        return w.cget("state")

    # 初始未选中词项：全部词项级控件应处于 disabled 状态
    assert editor._current_item() is None
    assert len(editor._item_field_widgets) >= 8
    for widget in editor._item_field_widgets:
        assert widget is not None
        assert _widget_state(widget) == "disabled"
    assert editor.custom_text.get("1.0", tk.END).strip() == ""

    # 选中第 0 项后：全部词项级控件恢复 normal，且正确加载自定义字段
    editor.item_tree.selection_set("0")
    editor._on_item_select()
    top.update_idletasks()
    assert editor._current_item()["label"] == "妈"
    for widget in editor._item_field_widgets:
        assert _widget_state(widget) == "normal"
    assert "方言点 = 北京" in editor.custom_text.get("1.0", tk.END)

    # 清空选态后：custom_text 清空且所有控件重新变为 disabled，且不破坏原词项数据
    editor.current_item_index = None
    editor._load_item_fields()
    top.update_idletasks()
    assert editor.custom_text.get("1.0", tk.END).strip() == ""
    for widget in editor._item_field_widgets:
        assert _widget_state(widget) == "disabled"
    assert editor.document["groups"][0]["items"][0]["meta"]["方言点"] == "北京"

    top.destroy()


def test_wordlist_editor_inline_cell_edit_uses_ctk_entry_and_commits_or_cancels():
    root = _get_shared_root()
    top = ctk.CTkToplevel(root)
    top.geometry("960x640")
    top.update_idletasks()

    editor = VisualWordlistEditor(top)
    editor.pack(fill=tk.BOTH, expand=True)
    editor.set_document(_make_sample_wordlist_doc())
    top.update()

    bbox = editor.item_tree.bbox("0", "#1")
    assert bbox, "Expected visible bbox for first table cell"
    ev = types.SimpleNamespace(x=bbox[0] + 4, y=bbox[1] + 4)

    # 双击启动行内编辑：应创建 ctk.CTkEntry
    editor._start_cell_edit(ev)
    top.update()
    cell_entry = getattr(editor, "_active_cell_editor", None)
    assert isinstance(cell_entry, ctk.CTkEntry)

    # 修改并按 Return 提交
    cell_entry.delete(0, tk.END)
    cell_entry.insert(0, "妈_已改")
    cell_entry._entry.focus_force()
    top.update()
    cell_entry._entry.event_generate("<Return>")
    top.update()
    assert editor.document["groups"][0]["items"][0]["label"] == "妈_已改"
    assert getattr(editor, "_active_cell_editor", None) is None

    # 再次启动行内编辑并按 Escape 取消：应保留原值并销毁浮层
    bbox2 = editor.item_tree.bbox("0", "#1")
    ev2 = types.SimpleNamespace(x=bbox2[0] + 4, y=bbox2[1] + 4)
    editor._start_cell_edit(ev2)
    top.update()
    cell_entry2 = getattr(editor, "_active_cell_editor", None)
    assert isinstance(cell_entry2, ctk.CTkEntry)
    cell_entry2.delete(0, tk.END)
    cell_entry2.insert(0, "不应保存")
    cell_entry2._entry.focus_force()
    top.update()
    cell_entry2._entry.event_generate("<Escape>")
    top.update()
    assert editor.document["groups"][0]["items"][0]["label"] == "妈_已改"
    assert getattr(editor, "_active_cell_editor", None) is None

    top.destroy()


def test_wordlist_editor_custom_field_single_ctk_dialog_and_validation():
    root = _get_shared_root()
    top = ctk.CTkToplevel(root)
    top.geometry("960x640")
    top.withdraw()

    editor = VisualWordlistEditor(top)
    editor.pack(fill=tk.BOTH, expand=True)
    editor.set_document(_make_sample_wordlist_doc())
    editor.item_tree.selection_set("0")
    editor._on_item_select()
    top.update_idletasks()

    dlg = editor._open_custom_field_dialog(modal=False)
    assert isinstance(dlg, ctk.CTkToplevel)
    assert isinstance(dlg.name_entry, ctk.CTkEntry)
    assert isinstance(dlg.value_entry, ctk.CTkEntry)

    # 1) 空字段名校验：不关闭弹窗、提示错误
    dlg.name_var.set("   ")
    dlg.value_var.set("值")
    dlg._on_confirm()
    assert dlg.winfo_exists()
    assert "不能为空" in dlg.error_label.cget("text")

    # 2) CORE_META_FIELDS 冲突校验：不关闭弹窗、提示错误
    core_key = next(iter(CORE_META_FIELDS))
    dlg.name_var.set(core_key)
    dlg.value_var.set("测试")
    dlg._on_confirm()
    assert dlg.winfo_exists()
    assert core_key in dlg.error_label.cget("text")

    # 3) 合法字段写入当前词项并更新自定义字段文本框
    dlg.name_var.set("调类")
    dlg.value_var.set("阴平55")
    dlg._on_confirm()
    top.update_idletasks()
    assert not dlg.winfo_exists()
    assert editor.document["groups"][0]["items"][0]["meta"]["调类"] == "阴平55"
    assert "调类 = 阴平55" in editor.custom_text.get("1.0", tk.END)

    top.destroy()


# ---------------------------------------------------------------------------
# 4. 脚本工作台参数栏自动折行与报错跳转按钮宽度测试
# ---------------------------------------------------------------------------

def test_script_workbench_params_wrap_without_losing_input_and_error_button_fits():
    global _SHARED_ROOT
    if _SHARED_ROOT is not None:
        try:
            _SHARED_ROOT.destroy()
        except Exception:
            pass
        _SHARED_ROOT = None
        tk._default_root = None

    app = toolkit.ToolkitApp()
    try:
        app.withdraw()
        code = '''
PARAMS = [
    {"key": "mode", "label": "显示模式", "type": "choice", "choices": ["Hz", "半音ST", "五度T值"], "default": "Hz"},
    {"key": "pts", "label": "采样点数", "type": "int", "default": 11},
    {"key": "alpha", "label": "平滑系数", "type": "float", "default": 0.25},
    {"key": "title", "label": "图表标题", "type": "str", "default": "声调曲线"},
    {"key": "speaker", "label": "发音人过滤", "type": "str", "default": "all"},
    {"key": "smooth", "label": "启用曲线平滑", "type": "bool", "default": True},
]
def run(ctx):
    return None
'''
        schema = app.rebuild_script_params_ui(code)
        assert len(schema) == 6
        app.update_idletasks()

        # 修改用户输入并保存控件对象引用
        title_widget_before = app.script_param_widgets["title"]["widget"]
        app.set_script_param_ui_value("title", "用户自定义标题")

        # 窄容器宽度触发自动折行且保持紧凑高度
        app._relayout_script_params(types.SimpleNamespace(width=320), force=True)
        app.update_idletasks()
        narrow_ys = {int(cell.place_info()["y"]) for cell in app._script_params_cells}
        assert len(narrow_ys) >= 2, f"Expected multi-row wrapping at 320px, got y={narrow_ys}"
        assert int(app._script_params_flow_container.cget("height")) <= 200

        # 宽容器宽度重新排布（不销毁重建控件，不丢失用户输入）
        app._relayout_script_params(types.SimpleNamespace(width=980), force=True)
        app.update_idletasks()
        wide_ys = {int(cell.place_info()["y"]) for cell in app._script_params_cells}
        assert len(wide_ys) < len(narrow_ys)
        assert int(app._script_params_flow_container.cget("height")) <= 80
        assert app.script_param_widgets["title"]["widget"] is title_widget_before
        assert app.collect_script_params_from_ui()["title"] == "用户自定义标题"

        # 报错跳转按钮宽度不小于 150px，更新为含行号的长文案后完整容纳
        assert int(app.btn_goto_error_line.cget("width")) >= 150
        app.append_script_log('Traceback (most recent call last):\n  File "<script>", line 128, in run\nValueError: demo\n')
        app.update_idletasks()
        assert app.btn_goto_error_line.cget("text") == "跳转到报错行 (Line 128)"
        assert int(app.btn_goto_error_line.cget("width")) >= 156
        assert bool(app.btn_goto_error_line.winfo_manager())
    finally:
        try:
            app.destroy()
        except Exception:
            pass
