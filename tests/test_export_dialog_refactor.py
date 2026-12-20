"""
Regression tests for AcousticChartExportDialog preview state machine cleanup,
clipboard failure feedback, mounted DPI controls, single-source scale/facet
controls, advanced drawer copy, and dark mode color tuples.
"""
from __future__ import annotations

import queue
from types import SimpleNamespace

import customtkinter as ctk
import matplotlib.pyplot as plt
import numpy as np
import pytest

from modules.gui.chart_dialogs.export_dialog import AcousticChartExportDialog

_SHARED_ROOT = None


def _get_shared_root():
    global _SHARED_ROOT
    if _SHARED_ROOT is None:
        _SHARED_ROOT = ctk.CTk()
        _SHARED_ROOT.withdraw()
    return _SHARED_ROOT


def teardown_module(_module):
    global _SHARED_ROOT
    if _SHARED_ROOT is not None:
        try:
            _SHARED_ROOT.destroy()
        except Exception:
            pass
        _SHARED_ROOT = None


def _make_mock_speaker_and_tree(analysis_mode="f0", empty=False):
    items = {}
    if not empty:
        items = {
            "i1": {
                "label": "天",
                "group": "11_阴平",
                "start": 0.0,
                "end": 0.25,
                "pitch_data": {"xs": [0.0, 0.1, 0.2], "freqs": [210.0, 215.0, 220.0]},
                "formant_data": {
                    "xs": [0.0, 0.1, 0.2],
                    "f1": [500.0, 520.0, 510.0],
                    "f2": [1500.0, 1520.0, 1510.0],
                    "f3": [2500.0, 2520.0, 2510.0],
                },
            }
        }
    spk = SimpleNamespace(id="s1", name="女1", items=items)
    tree = SimpleNamespace(
        app_state_params={"analysis_mode": analysis_mode, "pts": 11},
        items=items,
        _get_items_by_group_for_dict=lambda d: [("11_阴平", list(d.keys()))] if d else [],
        _ensure_item_loaded=lambda item: None,
        _extract_syl_data=lambda item, n: (0.25, [(0.25, [210.0] * n)]),
        _get_pitch_arrays_for_item=lambda item: (np.linspace(0.0, 0.25, 11), np.full(11, 210.0)),
    )
    return spk, tree


def _create_dialog(root, analysis_mode="f0", empty=False, suppress_initial_preview=True):
    spk, tree = _make_mock_speaker_and_tree(analysis_mode=analysis_mode, empty=empty)
    orig = AcousticChartExportDialog.update_preview
    if suppress_initial_preview:
        AcousticChartExportDialog.update_preview = lambda self: None
    try:
        dlg = AcousticChartExportDialog(root, project_tree=tree, all_speakers=[spk])
    finally:
        if suppress_initial_preview:
            AcousticChartExportDialog.update_preview = orig
    return dlg


def _has_progress_or_cancel_children(dlg):
    for child in dlg.preview_container.winfo_children():
        if isinstance(child, (ctk.CTkProgressBar, ctk.CTkButton)):
            if child != getattr(dlg, "btn_toggle_minimize", None):
                return True
        for sub in child.winfo_children():
            if isinstance(sub, (ctk.CTkProgressBar, ctk.CTkButton)):
                return True
    return False


def test_preview_loading_controls_cleared_on_empty_cancel_and_error():
    root = _get_shared_root()
    try:
        # 1) Empty data early return
        dlg = _create_dialog(root, analysis_mode="f0", empty=True, suppress_initial_preview=True)
        try:
            dlg._get_current_data_entries = lambda: []
            dlg.update_preview()
            assert dlg.preview_progress is None
            assert dlg.btn_cancel_preview is None
            assert not _has_progress_or_cancel_children(dlg)
            assert "没有检索到有效" in dlg.preview_lbl.cget("text")

            # 2) Synchronous exception inside update_preview
            def _boom():
                raise RuntimeError("sync boom")

            dlg._get_current_data_entries = _boom
            dlg.update_preview()
            assert dlg.preview_progress is None
            assert dlg.btn_cancel_preview is None
            assert not _has_progress_or_cancel_children(dlg)
            assert "图表渲染失败" in dlg.preview_lbl.cget("text")
            assert "sync boom" not in dlg.preview_lbl.cget("text")

            # 3) Async cancelled branch in _poll_preview_render
            dlg._get_current_data_entries = lambda: []
            status_holder = dlg.preview_lbl.master
            dlg.preview_progress = ctk.CTkProgressBar(status_holder)
            dlg.preview_progress.pack()
            dlg.btn_cancel_preview = ctk.CTkButton(status_holder, text="取消预览")
            dlg.btn_cancel_preview.pack()
            dlg._preview_generation = 7
            dlg._preview_queue = queue.Queue()
            dlg._preview_queue.put(("done", {"status": "cancelled"}))
            dlg._poll_preview_render(7)
            assert dlg.preview_progress is None
            assert dlg.btn_cancel_preview is None
            assert not _has_progress_or_cancel_children(dlg)
            assert "已取消" in dlg.preview_lbl.cget("text")

            # 4) Async error branch in _poll_preview_render
            dlg.preview_progress = ctk.CTkProgressBar(status_holder)
            dlg.preview_progress.pack()
            dlg.btn_cancel_preview = ctk.CTkButton(status_holder, text="取消预览")
            dlg.btn_cancel_preview.pack()
            dlg._preview_generation = 8
            dlg._preview_queue = queue.Queue()
            dlg._preview_queue.put(("done", {"status": "error", "message": "async failure"}))
            dlg._poll_preview_render(8)
            assert dlg.preview_progress is None
            assert dlg.btn_cancel_preview is None
            assert not _has_progress_or_cancel_children(dlg)
            assert "async failure" in dlg.preview_lbl.cget("text")
        finally:
            dlg.destroy()
    finally:
        pass


def test_copy_figure_to_clipboard_handles_failure_and_success():
    root = _get_shared_root()
    try:
        dlg = _create_dialog(root, analysis_mode="f0", empty=False, suppress_initial_preview=True)
        fig = plt.figure(figsize=(2, 2))
        try:
            dlg.active_figure = fig

            # Failure path
            dlg._copy_png_bytes_to_system_clipboard = lambda _b: False
            res_fail = dlg.copy_figure_to_clipboard()
            assert res_fail is False
            assert "已复制" not in dlg.btn_copy_image.cget("text")
            assert "失败" in dlg.btn_copy_image.cget("text")
            assert dlg.btn_copy_image.cget("fg_color") == "#EF4444"
            assert "失败" in dlg.lbl_qc_hover_status.cget("text")
            assert "已复制" not in dlg.lbl_qc_hover_status.cget("text")
            from modules.gui.theme_tokens import PHONTRACER_THEME
            assert dlg.lbl_qc_hover_status.cget("text_color") == PHONTRACER_THEME["danger_text"]

            # Success path
            dlg._copy_png_bytes_to_system_clipboard = lambda _b: True
            res_ok = dlg.copy_figure_to_clipboard()
            assert res_ok is True
            assert dlg.btn_copy_image.cget("text") == "✅ 已复制!"
            assert dlg.btn_copy_image.cget("fg_color") == "#10B981"
            assert "✅ 已复制" in dlg.lbl_qc_hover_status.cget("text")
            assert dlg.lbl_qc_hover_status.cget("text_color") == PHONTRACER_THEME["success_text"]
        finally:
            plt.close(fig)
            dlg.destroy()
    finally:
        pass


def test_mounted_dpi_and_no_zombie_controls_and_drawer_copy_and_dark_tuples():
    root = _get_shared_root()
    try:
        dlg = _create_dialog(root, analysis_mode="f0", empty=False, suppress_initial_preview=True)
        try:
            # Mounted DPI selector in bottom bar
            assert dlg.combo_dpi.winfo_manager() == "pack"
            assert dlg.combo_dpi.cget("state") == "disabled"  # PDF default

            dlg.combo_format.set("PNG 图片 (.png)")
            dlg._on_format_changed("PNG 图片 (.png)")
            assert dlg.combo_dpi.cget("state") == "normal"

            dlg.combo_format.set("SVG 矢量图 (.svg)")
            dlg._on_format_changed("SVG 矢量图 (.svg)")
            assert dlg.combo_dpi.cget("state") == "disabled"

            # Zombie widgets removed
            for removed_attr in (
                "combo_pixel_mode",
                "entry_pixel_custom",
                "lbl_ratio_val",
                "combo_contour_facet",
                "combo_density_facet",
                "combo_formant_normalization",
                "combo_formant_density_facet",
            ):
                assert not hasattr(dlg, removed_attr), f"Zombie widget {removed_attr} should not exist"

            # Advanced drawer copy (collapsed & expanded)
            assert dlg.btn_adv_drawer.cget("text") == "▸ 高级图形参数 (图例/导出预设/精细度/分组规则)"
            dlg._toggle_adv_drawer()
            assert dlg.btn_adv_drawer.cget("text") == "▾ 高级图形参数 (图例/导出预设/精细度/分组规则)"
            dlg._toggle_adv_drawer()
            assert dlg.btn_adv_drawer.cget("text") == "▸ 高级图形参数 (图例/导出预设/精细度/分组规则)"

            # Dark mode color tuples
            assert isinstance(dlg.preview_container.cget("fg_color"), (list, tuple))
            assert isinstance(dlg.preview_container.cget("border_color"), (list, tuple))
            assert isinstance(dlg.btn_manual_refresh.cget("fg_color"), (list, tuple))
            assert isinstance(dlg.btn_manual_refresh.cget("text_color"), (list, tuple))
            assert isinstance(dlg.btn_manual_refresh.cget("hover_color"), (list, tuple))
            assert isinstance(dlg.entry_search_group.cget("fg_color"), (list, tuple))
            assert isinstance(dlg.entry_search_group.cget("text_color"), (list, tuple))
            assert isinstance(dlg.entry_search_group.cget("border_color"), (list, tuple))
        finally:
            dlg.destroy()
    finally:
        pass


def test_unified_scale_and_facet_controls_across_f0_and_formant():
    root = _get_shared_root()
    try:
        # 1) F0 mode: switching to density dynamically exposes "按词语分面" in Step 2 combo_facet_by
        dlg_f0 = _create_dialog(root, analysis_mode="f0", empty=False, suppress_initial_preview=True)
        try:
            dlg_f0.update_preview = lambda: None
            dlg_f0._on_type_changed("时序密度图")
            assert not hasattr(dlg_f0, "combo_density_facet")
            facet_values = list(dlg_f0.combo_facet_by.cget("values"))
            assert "按词语分面" in facet_values

            dlg_f0.combo_facet_by.set("按词语分面")
            dlg_f0._on_facet_by_changed("按词语分面")
            assert dlg_f0.var_facet_by.get() == "按词语分面"
            assert dlg_f0.var_density_facet.get() == "按词语分面"
            snap = dlg_f0._snapshot_render_params()
            assert snap["facet_by"] == "按词语分面"
            assert snap["density_facet"] == "按词语分面"
            assert dlg_f0._resolve_facet_by("density") == "label"

            # Switching back to contour restores syllable position faceting
            dlg_f0._on_type_changed("1. 声调格局与时序轮廓图")
            assert not hasattr(dlg_f0, "combo_contour_facet")
            assert "按音节位置分面" in list(dlg_f0.combo_facet_by.cget("values"))
        finally:
            dlg_f0.destroy()

        # 2) Formant mode: Step 1 combo_scale & Step 2 combo_facet_by are single sources
        dlg_fmt = _create_dialog(root, analysis_mode="formant", empty=False, suppress_initial_preview=True)
        try:
            dlg_fmt.update_preview = lambda: None
            for chart_label in (
                "1. 元音声学空间图",
                "2. 共振峰时序轨迹图",
                "3. 元音对立与分布图 (Pillai)",
                "4. 共振峰时空密度图",
            ):
                dlg_fmt._on_type_changed(chart_label)
                assert not hasattr(dlg_fmt, "combo_formant_normalization")
                assert not hasattr(dlg_fmt, "combo_formant_density_facet")

            dlg_fmt.combo_scale.set("Bark (听觉巴克)")
            dlg_fmt._on_scale_changed("Bark (听觉巴克)")
            assert dlg_fmt.var_formant_normalization.get() == "Bark (听觉巴克)"
            snap_fmt = dlg_fmt._snapshot_render_params()
            assert snap_fmt["formant_normalization"] == "Bark (听觉巴克)"
            assert snap_fmt["scale"] == "Bark (听觉巴克)"

            dlg_fmt.combo_facet_by.set("按发音人分面")
            dlg_fmt._on_facet_by_changed("按发音人分面")
            assert dlg_fmt.var_facet_by.get() == "按发音人分面"
            assert dlg_fmt.var_formant_density_facet.get() == "按发音人分面"
            snap_fmt2 = dlg_fmt._snapshot_render_params()
            assert snap_fmt2["facet_by"] == "按发音人分面"
            assert snap_fmt2["formant_density_facet"] == "按发音人分面"
        finally:
            dlg_fmt.destroy()
    finally:
        pass
