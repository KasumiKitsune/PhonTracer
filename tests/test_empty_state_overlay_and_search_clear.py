"""
Regression tests for reusable EmptyStateOverlay, search clear interaction,
spectrogram empty-axis hiding, and toolkit audio merge drop-copy alignment.
"""
import tkinter as tk
from types import SimpleNamespace
import numpy as np
import customtkinter as ctk
import pytest

try:
    import parselmouth
except ImportError:
    from modules import _parselmouth_fallback as parselmouth

from modules.gui.widgets import EmptyStateOverlay as WidgetsEmptyStateOverlay
from modules.ui_widgets import EmptyStateOverlay
from modules.spectrogram_panel import SpectrogramPanel
from modules.gui.tree import ProjectTreePanel
from modules.gui.chart_dialogs.group_rule_dialog import ChartGroupRuleDialogMixin
from modules.gui.wordlist_editor import VisualWordlistEditor
import toolkit


def _make_dummy_sound(duration=0.4, sr=16000):
    t = np.linspace(0.0, duration, int(duration * sr), endpoint=False)
    samples = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
    return parselmouth.Sound(samples, sampling_frequency=sr)


def test_empty_state_overlay_exports_and_lifecycle():
    assert EmptyStateOverlay is WidgetsEmptyStateOverlay
    root = ctk.CTk()
    try:
        host = ctk.CTkFrame(root, width=320, height=200)
        host.pack(fill=tk.BOTH, expand=True)

        triggered = []
        overlay = EmptyStateOverlay(
            host,
            title="空状态标题",
            subtitle="空状态说明",
            action_text="主操作",
            action_command=lambda: triggered.append("primary"),
            secondary_action_text="次操作",
            secondary_action_command=lambda: triggered.append("secondary"),
        )
        assert overlay.is_visible is False
        assert overlay.winfo_manager() == ""

        overlay.show()
        assert overlay.is_visible is True
        assert overlay.winfo_manager() == "place"
        assert overlay.title_label.cget("text") == "空状态标题"
        assert overlay.subtitle_label.cget("text") == "空状态说明"
        assert overlay.action_button.cget("text") == "主操作"
        assert overlay.secondary_button.cget("text") == "次操作"

        overlay.action_button.cget("command")()
        overlay.secondary_button.cget("command")()
        assert triggered == ["primary", "secondary"]

        overlay.set_content(title="新标题", action_text=None, secondary_action_text=None)
        assert overlay.title_label.cget("text") == "新标题"

        overlay.hide()
        assert overlay.is_visible is False
        assert overlay.winfo_manager() == ""
    finally:
        root.destroy()


def test_spectrogram_panel_empty_state_and_axis_visibility():
    root = ctk.CTk()
    try:
        called = []
        dummy_app = SimpleNamespace(
            load_long_audio=lambda: called.append("load_long_audio"),
            on_import_project=lambda: called.append("on_import_project"),
            last_params={"analysis_mode": "f0"},
            items={},
        )
        panel = SpectrogramPanel(
            parent=root,
            icons={},
            on_time_changed_callback=lambda *a, **k: None,
            on_auto_detect_callback=lambda *a, **k: None,
            on_export_callback=lambda *a, **k: None,
            app=dummy_app,
        )

        # 启动空态：隐藏坐标轴并显示空态覆盖层
        assert panel.ax.axison is False
        assert panel.ax2.axison is False
        assert panel.ax_nav.axison is False
        assert panel.empty_state_overlay.is_visible is True

        panel.empty_state_overlay.action_button.cget("command")()
        panel.empty_state_overlay.secondary_button.cget("command")()
        assert called == ["load_long_audio", "on_import_project"]

        # 加载有效词条：恢复坐标轴并隐藏覆盖层
        snd = _make_dummy_sound()
        item = {
            "label": "妈",
            "snd": snd,
            "start": 0.05,
            "end": 0.30,
            "macro_start": 0.0,
            "macro_end": 0.40,
            "chars_bounds": [[0.05, 0.30]],
            "pitch_data": {
                "xs": np.linspace(0.05, 0.30, 10),
                "freqs": np.full(10, 220.0),
            },
        }
        panel.load_item(item)
        assert panel.ax.axison is True
        assert panel.ax2.axison is True
        assert panel.ax_nav.axison is True
        assert panel.empty_state_overlay.is_visible is False

        # 清空画布：再次隐藏坐标轴并展示覆盖层
        panel.clear_canvas()
        assert panel.ax.axison is False
        assert panel.ax2.axison is False
        assert panel.ax_nav.axison is False
        assert panel.empty_state_overlay.is_visible is True
    finally:
        root.destroy()


def test_project_tree_search_placeholder_clear_and_empty_states():
    root = ctk.CTk()
    try:
        items = {}
        panel = ProjectTreePanel(
            parent=root,
            icons={},
            items_dict=items,
            app_state_params={"analysis_mode": "f0", "pts": 10},
            on_item_selected_callback=lambda *a, **k: None,
            on_clear_canvas_callback=lambda *a, **k: None,
        )

        # 搜索框不绑定 textvariable，从而保留 placeholder_text="搜索..."
        assert panel.entry_search.cget("placeholder_text") == "搜索..."
        assert panel.entry_search.cget("textvariable") is None
        assert panel.btn_clear_search.winfo_manager() == ""

        # 初始空态：目录树与数据预览框均显示空状态覆盖层
        assert panel.tree_empty_state.is_visible is True
        assert panel.tree_empty_state.title_label.cget("text") == "尚未导入音频项目"
        assert panel.preview_empty_state.is_visible is True
        assert "在项目目录中选择一条记录以预览声学数据" in panel.preview_empty_state.subtitle_label.cget("text")

        # 加入有效词条并重建目录树
        snd = _make_dummy_sound()
        items["item_1"] = {
            "label": "测试词",
            "group": "阴平",
            "snd": snd,
            "start": 0.05,
            "end": 0.30,
            "macro_start": 0.0,
            "macro_end": 0.40,
            "chars_bounds": [[0.05, 0.30]],
            "pitch_data": {
                "xs": np.linspace(0.05, 0.30, 10),
                "freqs": np.full(10, 220.0),
            },
            "warnings": [],
        }
        panel.project_groups.append("阴平")
        panel.rebuild_tree(reanalyze=False)
        assert panel.tree_empty_state.is_visible is False
        assert panel.tree.exists("item_1")

        # 选中词条后预览区隐藏空态
        panel.current_iid = "item_1"
        panel.update_preview()
        assert panel.preview_empty_state.is_visible is False

        # 输入不匹配的搜索词：显示清空按钮与零匹配覆盖层
        panel.entry_search.insert(0, "不存在的关键词")
        panel._on_search_entry_changed()
        assert panel.btn_clear_search.winfo_manager() == "place"
        panel.rebuild_tree(reanalyze=False)
        assert panel.tree_empty_state.is_visible is True
        assert panel.tree_empty_state.title_label.cget("text") == "未找到匹配条目"
        assert panel.tree_empty_state.action_button.cget("text") == "清空筛选"

        # 点击“清空筛选”：恢复全部条目、重置状态并隐藏清空按钮与覆盖层
        panel.filter_var.set("已修改")
        panel.tree_empty_state.action_button.cget("command")()
        assert panel.entry_search.get() == ""
        assert panel.filter_var.get() == "全部"
        assert panel.btn_clear_search.winfo_manager() == ""
        assert panel.tree_empty_state.is_visible is False
        assert panel.tree.exists("item_1")

        # 清空全部后，目录树与预览区重新显示空态
        panel.clear_all()
        assert panel.tree_empty_state.is_visible is True
        assert panel.tree_empty_state.title_label.cget("text") == "尚未导入音频项目"
        assert panel.preview_empty_state.is_visible is True
    finally:
        root.destroy()


def test_chart_group_filter_empty_state_and_reset():
    class _DummyGroupDialog(ChartGroupRuleDialogMixin):
        def __init__(self, root):
            self.available_groups = ["阴平", "阳平"]
            self.group_counts = {"阴平": 5, "阳平": 3}
            self.group_checkbox_vars = {g: tk.BooleanVar(value=True) for g in self.available_groups}
            self.search_group_var = ctk.StringVar(value="")
            self.entry_min_count = ctk.CTkEntry(root)
            self.entry_min_count.insert(0, "0")
            self.filter_scroll = ctk.CTkScrollableFrame(root, height=90, fg_color="transparent")
            self.filter_scroll.pack(fill=tk.X)
            self.ui_row_even = "#FFFFFF"
            self.ui_row_odd = "#F8FAFC"

        def _make_checkbox(self, parent, text, variable, command):
            return ctk.CTkCheckBox(parent, text=text, variable=variable, command=command)

        def _on_group_filter_changed(self):
            pass

        def _bind_filter_scroll_wheel_recursive(self, widget):
            pass

    root = ctk.CTk()
    try:
        dlg = _DummyGroupDialog(root)
        dlg._populate_groups_list()
        assert dlg.visible_group_names == ["阴平", "阳平"]
        assert dlg._groups_empty_overlay.is_visible is False

        # 搜索零匹配时展示覆盖层和“重置筛选”按钮
        dlg.search_group_var.set("不存在的组")
        dlg._populate_groups_list()
        assert dlg.visible_group_names == []
        assert dlg._groups_empty_overlay.is_visible is True
        assert dlg._groups_empty_overlay.action_button.cget("text") == "重置筛选"

        # 触发重置筛选后恢复全部组并隐藏覆盖层
        dlg._groups_empty_overlay.action_button.cget("command")()
        assert dlg.search_group_var.get() == ""
        assert dlg.entry_min_count.get() == "0"
        assert dlg.visible_group_names == ["阴平", "阳平"]
        assert dlg._groups_empty_overlay.is_visible is False
    finally:
        root.destroy()


def test_toolkit_audio_merge_and_script_workbench_empty_states():
    app = toolkit.ToolkitApp()
    try:
        # 1) 音频合并页：window_drop_enabled == False 时文案与能力一致
        assert app.window_drop_enabled is False
        subtitle = app.lbl_merge_subtitle.cget("text")
        assert "点击右上角「添加音频」导入 wav/mp3" in subtitle
        assert "拖入 wav/mp3" not in subtitle
        assert app.merge_empty_state.is_visible is True
        assert app.merge_empty_state.title_label.cget("text") == "尚未添加待合并音频"
        assert "拖到这里" not in app.merge_empty_state.title_label.cget("text")
        assert app.merge_empty_state.action_button.cget("text") == "添加音频"
        assert app.merge_empty_state.action_button.cget("command") == app.add_merge_files

        # 2) 脚本工作台：搜索零匹配展示空态并支持一键重置筛选
        app.entry_script_search.delete(0, tk.END)
        app.entry_script_search.insert(0, "__definitely_no_such_script__")
        app.load_scripts_to_tree()
        assert app.script_empty_state.is_visible is True
        assert app.script_empty_state.title_label.cget("text") == "未找到匹配脚本"
        assert app.script_empty_state.action_button.cget("text") == "重置筛选"

        app.script_empty_state.action_button.cget("command")()
        assert app.entry_script_search.get() == ""
        assert app.combo_script_type.get() == "全部类型"
        if app.local_scripts:
            assert app.script_empty_state.is_visible is False
    finally:
        app.destroy()


def test_wordlist_editor_empty_state_and_add_item():
    root = ctk.CTk()
    try:
        editor = VisualWordlistEditor(root)
        editor.pack(fill=tk.BOTH, expand=True)
        editor.set_document({
            "version": 2,
            "title": "空分组测试",
            "groups": [{"name": "空组", "note": "", "tags": [], "items": []}],
        })
        assert editor.item_empty_state.is_visible is True
        assert editor.item_empty_state.title_label.cget("text") == "当前分组暂无词项"
        assert editor.item_empty_state.action_button.cget("text") == "添加词项"

        editor.item_empty_state.action_button.cget("command")()
        assert len(editor.document["groups"][0]["items"]) == 1
        assert editor.item_empty_state.is_visible is False
    finally:
        root.destroy()
