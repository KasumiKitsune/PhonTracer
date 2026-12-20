"""
Tests for shared dialog shell helpers, dynamic window titles, footer button order,
unified F0/Formant export menus, and high-DPI adaptive sizing (100% / 125% / 150%).
"""
import os
import re
import sys
from pathlib import Path

import pytest

from modules.version import APP_NAME, __version__


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_format_window_title_main_and_toolkit():
    from modules.ui_widgets import format_window_title

    main_title = format_window_title()
    assert f"V{__version__}" in main_title
    assert APP_NAME in main_title
    assert "工具箱" not in main_title

    main_sub = format_window_title("估计 F0 分布与建议范围")
    assert main_sub == f"{APP_NAME}语音学标注与声学分析系统 V{__version__} - 估计 F0 分布与建议范围"

    toolkit_title = format_window_title(app_role="toolkit")
    assert "工具箱" in toolkit_title
    assert f"V{__version__}" in toolkit_title
    assert toolkit_title != main_title

    toolkit_sub = format_window_title("导出研究方法报告与数据档案", app_role="toolkit")
    assert toolkit_sub == f"{APP_NAME} 工具箱 V{__version__} - 导出研究方法报告与数据档案"


def test_dialog_compatibility_facades_export_version_constants():
    import modules.project_import_dialog as pid
    import modules.update_dialog as ud

    assert ud.APP_NAME == APP_NAME
    assert ud.__version__ == __version__
    assert pid.APP_NAME == APP_NAME
    assert pid.__version__ == __version__


def test_static_audit_zero_hardcoded_v10_titles_and_no_missing_icon_keys():
    title_pattern = re.compile(r"\.title\([^\n]*V1\.0(?!\.\d)")
    missing_icon_pattern = re.compile(r'icons\.get\(["\'](?:excel|chart)["\']\)')

    v10_hits = []
    icon_hits = []
    for py_file in (REPO_ROOT / "modules").rglob("*.py"):
        text = py_file.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), 1):
            if title_pattern.search(line):
                v10_hits.append(f"{py_file.relative_to(REPO_ROOT)}:{lineno}: {line.strip()}")
            if missing_icon_pattern.search(line):
                icon_hits.append(f"{py_file.relative_to(REPO_ROOT)}:{lineno}: {line.strip()}")

    assert v10_hits == [], f"Found hardcoded V1.0 window titles:\n" + "\n".join(v10_hits)
    assert icon_hits == [], f"Found missing icon key lookups:\n" + "\n".join(icon_hits)

    # Also ensure _show_formant_export_menu no longer hardcodes fg_color="#FFFFFF"
    tree_export_src = (REPO_ROOT / "modules/gui/tree/tree_export_mixin.py").read_text(encoding="utf-8")
    idx = tree_export_src.index("def _show_formant_export_menu")
    snippet = tree_export_src[idx : idx + 1200]
    assert 'fg_color="#FFFFFF"' not in snippet
    assert "fg_color='#FFFFFF'" not in snippet


def _has_display():
    if sys.platform.startswith("win") or sys.platform == "darwin":
        return True
    return bool(os.environ.get("DISPLAY"))


@pytest.mark.skipif(not _has_display(), reason="GUI display (X11/Xvfb) not available")
@pytest.mark.parametrize("dpi_scale", [1.0, 1.25, 1.5])
def test_dialogs_hidpi_layout_button_order_and_callbacks(dpi_scale):
    import types
    import tkinter as tk
    import customtkinter as ctk

    try:
        import sounddevice  # noqa: F401
    except Exception:
        sys.modules.setdefault("sounddevice", types.ModuleType("sounddevice"))

    from modules.gui.dialogs.about_dialog import AboutDialog
    from modules.gui.dialogs.f0_detection_dialog import F0DetectionDialog
    from modules.gui.dialogs.formant_detection_dialog import FormantDetectionDialog
    from modules.gui.dialogs.project_import_dialog import ProjectImportPreviewDialog
    from modules.gui.dialogs.update_dialog import UpdateDialog
    from modules.gui.tree.tree_dialogs import AnomalyWarningDialog, ExclusionReasonDialog
    from modules.gui.tree.tree_export_mixin import TreeExportMixin
    from modules.toolkit_ui.dialogs_report import ExportReportDialog

    ctk.set_appearance_mode("Light")
    ctk.set_window_scaling(dpi_scale)
    ctk.set_widget_scaling(dpi_scale)

    root = ctk.CTk()
    root.geometry("900x700+80+40")
    root.update_idletasks()
    root.update()

    try:
        def _assert_footer_and_bounds(dlg, left_btn, right_btn, expect_title_substr=f"V{__version__}"):
            try:
                dlg.deiconify()
                dlg.lift()
            except Exception:
                pass
            dlg.update_idletasks()
            dlg.update()
            assert expect_title_substr in dlg.title()
            assert dlg.resizable() == (True, True)
            mw, mh = tk.Toplevel.minsize(dlg)
            assert mw > 0 and mh > 0

            # Force geometry propagation if buttons aren't yet mapped on headless X11/Xvfb
            if not left_btn.winfo_ismapped() or not right_btn.winfo_ismapped():
                try:
                    dlg.wait_visibility()
                except Exception:
                    pass
                dlg.update_idletasks()
                dlg.update()

            # Left/right button ordering (use winfo_x() relative to container if rootx is 0)
            lx, rx = left_btn.winfo_rootx(), right_btn.winfo_rootx()
            if lx == 0 and rx == 0:
                lx, rx = left_btn.winfo_x(), right_btn.winfo_x()
            assert lx < rx, f"Expected left button ({lx}) < right button ({rx})" 

            # Bottom buttons must not be clipped below window bottom edge
            win_bottom = dlg.winfo_rooty() + dlg.winfo_height()
            left_bottom = left_btn.winfo_rooty() + left_btn.winfo_height()
            right_bottom = right_btn.winfo_rooty() + right_btn.winfo_height()
            assert left_bottom <= win_bottom + 2, f"Left button clipped: {left_bottom} > {win_bottom}"
            assert right_bottom <= win_bottom + 2, f"Right button clipped: {right_bottom} > {win_bottom}"

            # Clamped within screen bounds
            assert dlg.winfo_rootx() >= 0
            assert dlg.winfo_rooty() >= 0

        # 1. F0DetectionDialog
        applied_f0 = []

        class _DummyApp:
            def __init__(self, tk_root):
                self.root = tk_root

            def apply_f0_bounds(self, floor, ceiling, scope="global"):
                applied_f0.append((floor, ceiling, scope))

            def apply_formant_params(self, max_hz, count, win, pre, scope="global"):
                applied_f0.append((max_hz, count, win, pre, scope))

            def is_project_empty(self):
                return False

            def execute_project_import(self, path, overlay):
                applied_f0.append(("import", path, overlay))

        dummy_app = _DummyApp(root)
        f0_dlg = F0DetectionDialog(
            root,
            dummy_app,
            p5=187.3,
            p10=195.0,
            p50=249.0,
            p90=318.0,
            p95=331.4,
            stable_count=284,
            stable_duration=2.84,
            cons_range=(110, 530),
            reco_range=(140, 480),
            fine_range=(165, 450),
        )
        _assert_footer_and_bounds(f0_dlg, f0_dlg.btn_cancel, f0_dlg.btn_apply_recommended)
        f0_dlg.apply_and_close(140, 480)
        root.update()

        # 2. FormantDetectionDialog
        fmt_dlg = FormantDetectionDialog(
            root,
            dummy_app,
            voiced_duration=2.15,
            insufficient_data=False,
            reco_params=(5500, 5, 0.025, 50, 0.92),
            anti_params=(5000, 5, 0.030, 50, 0.88),
            fine_params=(5800, 5, 0.020, 50, 0.89),
        )
        _assert_footer_and_bounds(fmt_dlg, fmt_dlg.btn_cancel, fmt_dlg.btn_apply_recommended)
        fmt_dlg.destroy()

        # 3. AnomalyWarningDialog
        anom_dlg = AnomalyWarningDialog(root, ["[组1] 播音 (短时音段)", "[组1] 高峰 (含无基频帧)"])
        _assert_footer_and_bounds(anom_dlg, anom_dlg.btn_cancel, anom_dlg.btn_continue)
        anom_dlg.btn_continue.invoke()
        assert anom_dlg.result is True

        # 4. ExclusionReasonDialog
        excl_dlg = ExclusionReasonDialog(root, "")
        _assert_footer_and_bounds(excl_dlg, excl_dlg.btn_cancel, excl_dlg.btn_confirm)
        excl_dlg.reason_var.set("录音质量问题")
        excl_dlg.btn_confirm.invoke()
        assert excl_dlg.result == "录音质量问题"

        # 5. UpdateDialog
        upd_dlg = UpdateDialog(
            root,
            {
                "latest_version": "V1.1.0",
                "download_url": "",
                "changelog": "- 修复高 DPI 裁切问题\n- 统一弹窗外壳",
                "publish_date": "2026-12-19",
            },
        )
        _assert_footer_and_bounds(upd_dlg, upd_dlg.btn_later, upd_dlg.btn_update)
        assert upd_dlg.btn_ignore.winfo_rootx() < upd_dlg.btn_later.winfo_rootx()
        upd_dlg.destroy()

        # 6. AboutDialog
        about_dlg = AboutDialog(root, lambda is_manual=True: None)
        about_dlg.update_idletasks()
        about_dlg.update()
        assert f"V{__version__}" in about_dlg.title()
        assert about_dlg.resizable() == (True, True)
        about_dlg.destroy()

        # 7. ExportReportDialog (toolkit role)
        report_res = []
        rep_dlg = ExportReportDialog(root, lambda fmt, inc: report_res.append((fmt, inc)))
        _assert_footer_and_bounds(rep_dlg, rep_dlg.btn_cancel, rep_dlg.btn_ok, expect_title_substr="工具箱")
        rep_dlg.btn_ok.invoke()
        assert report_res == [("both", False)]

        # 8. ProjectImportPreviewDialog (bypass async thread by calling setup_ui directly)
        imp_dlg = ProjectImportPreviewDialog.__new__(ProjectImportPreviewDialog)
        ctk.CTkToplevel.__init__(imp_dlg, root)
        imp_dlg.parent = root
        imp_dlg.app = dummy_app
        imp_dlg.zip_path = "/tmp/sample.teproj"
        from modules.ui_widgets import configure_dialog_shell

        configure_dialog_shell(imp_dlg, root, subtitle="导入工程", resizable=(True, True))
        imp_dlg.font_title = ctk.CTkFont(family="Microsoft YaHei", size=18, weight="bold")
        imp_dlg.font_subtitle = ctk.CTkFont(family="Microsoft YaHei", size=14, weight="bold")
        imp_dlg.font_main = ctk.CTkFont(family="Microsoft YaHei", size=13)
        imp_dlg.font_small = ctk.CTkFont(family="Microsoft YaHei", size=12)
        imp_dlg.font_mono = ctk.CTkFont(family="Consolas", size=12)
        imp_dlg.font_detail = ctk.CTkFont(family="Microsoft YaHei", size=12, weight="bold")
        imp_dlg.metadata = {
            "version": "1.0.0",
            "speakers": {"S1": {"name": "发音人1", "tab_mode": "单条长音频", "items": {"I1": {}}}},
        }
        imp_dlg.is_empty = False
        imp_dlg.setup_ui()
        _assert_footer_and_bounds(imp_dlg, imp_dlg.btn_cancel, imp_dlg.btn_confirm)
        imp_dlg.destroy()

        # 9. Unified F0 & Formant export menus in Light and Dark modes
        class _DummyTree(TreeExportMixin):
            def __init__(self, parent_widget):
                self.parent = parent_widget
                self.app = dummy_app
                self.icons = {}
                self.font_title = ctk.CTkFont(family="Microsoft YaHei", size=14, weight="bold")
                self.font_main = ctk.CTkFont(family="Microsoft YaHei", size=12)

        dummy_tree = _DummyTree(root)
        for mode_name in ("Light", "Dark"):
            ctk.set_appearance_mode(mode_name)
            f0_menu = dummy_tree._show_export_menu(mode="single", all_speakers=[])
            fmt_menu = dummy_tree._show_formant_export_menu(mode="single", all_speakers=[])
            for menu in (f0_menu, fmt_menu):
                menu.update_idletasks()
                menu.update()
                assert f"V{__version__}" in menu.title()
                assert menu.resizable() == (True, True)
                assert hasattr(menu, "_accent_strip")
                for btn in menu._menu_buttons:
                    fg = btn.cget("fg_color")
                    assert isinstance(fg, (tuple, list)) and len(fg) == 2
                    assert fg[0] != fg[1]
                    assert btn.cget("image") is None
                # Cancel button unclipped
                assert menu._btn_cancel.winfo_rooty() + menu._btn_cancel.winfo_height() <= menu.winfo_rooty() + menu.winfo_height() + 2
                menu.destroy()
    finally:
        ctk.set_appearance_mode("Light")
        ctk.set_window_scaling(1.0)
        ctk.set_widget_scaling(1.0)
        root.destroy()
