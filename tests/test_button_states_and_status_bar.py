"""Tests for unified CTkReleaseButton disabled visuals, centralized action state sync,
keyboard shortcut guards, toolkit stop icon, and toolkit bottom status bar.
"""
import copy
import sys
import types
from unittest.mock import MagicMock, patch

from PIL import Image
import customtkinter as ctk
import numpy as np
import pytest

from modules.app import PhoneticsApp
from modules.gui.widgets.ctk_patches import CTkReleaseButton
import toolkit


def test_ctk_release_button_disabled_visual_and_restore():
    """Requirement 1: CTkReleaseButton switches to muted disabled visuals and restores enabled visuals."""
    root = ctk.CTk()
    try:
        pil_white = Image.new("RGBA", (16, 16), (255, 255, 255, 255))
        pil_dark = Image.new("RGBA", (16, 16), (51, 65, 85, 255))
        img_normal = ctk.CTkImage(light_image=pil_white, dark_image=pil_white, size=(16, 16))
        img_disabled = ctk.CTkImage(light_image=pil_dark, dark_image=pil_dark, size=(16, 16))

        btn = CTkReleaseButton(
            root,
            text="停止",
            fg_color="#EF4444",
            hover_color="#DC2626",
            text_color="#FFFFFF",
            image=img_normal,
            disabled_image=img_disabled,
        )
        assert btn.cget("state") == "normal"
        assert btn.cget("fg_color") == "#EF4444"
        assert btn.cget("text_color") == "#FFFFFF"

        # Switching to disabled saves enabled colors and applies theme-aware muted gray defaults
        btn.configure(state="disabled")
        assert btn.cget("state") == "disabled"
        assert btn.cget("fg_color") == CTkReleaseButton.DEFAULT_DISABLED_FG_COLOR
        assert btn.cget("text_color") == CTkReleaseButton.DEFAULT_DISABLED_TEXT_COLOR
        assert btn.cget("border_color") == CTkReleaseButton.DEFAULT_DISABLED_BORDER_COLOR
        assert btn.cget("border_width") >= 1
        assert btn.cget("image") is img_disabled

        # Updating enabled color while disabled must preserve disabled visual until re-enabled
        btn.configure(fg_color="#059669", text_color="#F8FAFC")
        assert btn.cget("fg_color") == CTkReleaseButton.DEFAULT_DISABLED_FG_COLOR
        assert btn.cget("text_color") == CTkReleaseButton.DEFAULT_DISABLED_TEXT_COLOR

        # Switching back to normal restores the latest enabled styling
        btn.configure(state="normal")
        assert btn.cget("state") == "normal"
        assert btn.cget("fg_color") == "#059669"
        assert btn.cget("text_color") == "#F8FAFC"

        # Explicit custom disabled colors + initial state="disabled"
        btn2 = CTkReleaseButton(
            root,
            text="自定义禁用",
            fg_color="#2563EB",
            text_color="#FFFFFF",
            disabled_fg_color=("#E5E7EB", "#1F2937"),
            disabled_text_color=("#6B7280", "#9CA3AF"),
            disabled_border_color=("#D1D5DB", "#374151"),
            state="disabled",
        )
        assert btn2.cget("state") == "disabled"
        assert btn2.cget("fg_color") == ("#E5E7EB", "#1F2937")
        assert btn2.cget("text_color") == ("#6B7280", "#9CA3AF")
        assert btn2.cget("border_color") == ("#D1D5DB", "#374151")
        btn2.configure(state="normal")
        assert btn2.cget("fg_color") == "#2563EB"
        assert btn2.cget("text_color") == "#FFFFFF"
    finally:
        root.destroy()


def test_main_gui_empty_speaker_undo_loading_and_shortcuts():
    """Requirements 5 & 6 + Acceptance Criteria 1-4: centralized sync_action_states & shortcut guards."""
    root = ctk.CTk()
    app = PhoneticsApp(root, defer_startup_check=True)
    try:
        panel = app.spectrogram_panel

        # AC 1: Initial empty workspace -> all 7 affected buttons disabled with muted visuals
        for btn in (
            app.btn_apply_all,
            app.btn_delete_speaker,
            panel.btn_apply_manual,
            panel.btn_undo,
            panel.btn_auto_detect,
            panel.btn_eraser,
            panel.btn_export,
            panel.btn_play,
        ):
            assert btn.cget("state") == "disabled"
            assert btn.cget("fg_color") == CTkReleaseButton.DEFAULT_DISABLED_FG_COLOR

        # Rename speaker remains enabled when >= 1 speaker and not loading
        assert app.btn_rename_speaker.cget("state") == "normal"

        # Shortcut guard when empty: eraser & undo & play do not trigger
        panel.toggle_eraser_mode()
        assert panel.eraser_mode is False

        # AC 2: Speaker add/delete toggles btn_delete_speaker
        app.on_add_speaker()
        assert len(app.speaker_manager.get_all_speakers()) == 2
        assert app.btn_delete_speaker.cget("state") == "normal"
        from modules.gui.theme_tokens import PHONTRACER_THEME
        assert app.btn_delete_speaker.cget("fg_color") == PHONTRACER_THEME["danger_soft"]

        with patch("modules.gui.app_core.speaker_param_mixin.messagebox.askyesno", return_value=True):
            app.on_delete_speaker()
        assert len(app.speaker_manager.get_all_speakers()) == 1
        assert app.btn_delete_speaker.cget("state") == "disabled"
        assert app.btn_delete_speaker.cget("fg_color") == CTkReleaseButton.DEFAULT_DISABLED_FG_COLOR

        # Populate an item and simulate selection on spectrogram panel
        dummy_item = {
            "label": "妈",
            "start": 0.1,
            "end": 0.4,
            "inner_splits": [],
            "chars_bounds": [[0.1, 0.4]],
            "pitch_data": {"xs": np.array([0.1, 0.2, 0.3, 0.4]), "freqs": np.array([200.0, 210.0, 205.0, 195.0])},
        }
        app.items["item_1"] = dummy_item
        panel.current_item = dummy_item
        panel.current_item_iid = "item_1"
        panel.undo_stack.clear()
        app.sync_action_states()

        assert app.btn_apply_all.cget("state") == "normal"
        assert panel.btn_apply_manual.cget("state") == "normal"
        assert panel.btn_auto_detect.cget("state") == "normal"
        assert panel.btn_eraser.cget("state") == "normal"
        assert panel.btn_export.cget("state") == "normal"
        assert panel.btn_play.cget("state") == "normal"
        # Undo stack still empty -> btn_undo stays disabled
        assert panel.btn_undo.cget("state") == "disabled"

        # AC 3: Pushing to undo stack immediately enables btn_undo; undoing back to empty disables it
        panel._push_undo_state()
        assert len(panel.undo_stack) == 1
        assert panel.btn_undo.cget("state") == "normal"

        with patch.object(panel, "plot_item_spectrogram"), patch.object(panel, "update_ui_times"):
            panel.undo_last_action()
        assert len(panel.undo_stack) == 0
        assert panel.btn_undo.cget("state") == "disabled"

        # AC 4: start_loading disables action buttons; stop_loading restores them according to current data
        panel._push_undo_state()
        assert panel.btn_undo.cget("state") == "normal"

        app.start_loading("正在重新计算...")
        assert app._is_loading is True
        for btn in (
            app.btn_apply_all,
            app.btn_rename_speaker,
            app.btn_delete_speaker,
            panel.btn_apply_manual,
            panel.btn_undo,
            panel.btn_auto_detect,
            panel.btn_eraser,
            panel.btn_export,
            panel.btn_play,
        ):
            assert btn.cget("state") == "disabled"

        # Undo shortcut/method must not run while loading
        stack_len_before = len(panel.undo_stack)
        panel.undo_last_action()
        assert len(panel.undo_stack) == stack_len_before

        app.stop_loading("完成")
        assert app._is_loading is False
        assert app.btn_apply_all.cget("state") == "normal"
        assert app.btn_rename_speaker.cget("state") == "normal"
        assert app.btn_delete_speaker.cget("state") == "disabled"  # still single speaker
        assert panel.btn_apply_manual.cget("state") == "normal"
        assert panel.btn_undo.cget("state") == "normal"
        assert panel.btn_auto_detect.cget("state") == "normal"
        assert panel.btn_eraser.cget("state") == "normal"
        assert panel.btn_export.cget("state") == "normal"
        assert panel.btn_play.cget("state") == "normal"
    finally:
        try:
            app.executor.shutdown(wait=False)
        except Exception:
            pass
        root.destroy()


def test_toolkit_stop_icon_disabled_buttons_and_status_bar():
    """Requirements 2, 3, 4 + Acceptance Criteria 5 & 6: Toolkit stop icon, muted disabled buttons, and bottom status bar."""
    app = toolkit.ToolkitApp()
    try:
        # Requirement 3: Square stop icon resources exist and btn_stop_script uses stop_white (not pause_white)
        assert app.icons.get("stop_white") is not None
        assert app.icons.get("stop_dark") is not None
        assert app.icons.get("stop_white") is not app.icons.get("pause_white")

        # AC 5: Idle state -> btn_stop_script is disabled with muted gray fill & dark stop icon; btn_run_script is normal
        assert app.btn_stop_script.cget("state") == "disabled"
        assert app.btn_stop_script.cget("fg_color") == ("#F1F5F9", "#1E293B")
        assert app.btn_stop_script.cget("image") is app.icons.get("stop_dark")
        assert app.btn_run_script.cget("state") == "normal"

        # btn_apply_project_patch uses CTkReleaseButton with unified muted disabled visuals
        assert isinstance(app.btn_apply_project_patch, CTkReleaseButton)
        assert app.btn_apply_project_patch.cget("state") == "disabled"
        assert app.btn_apply_project_patch.cget("fg_color") == ("#F1F5F9", "#1E293B")

        # Simulated running state -> btn_stop_script becomes solid red with white square stop icon; btn_run_script disabled
        app.is_script_running = True
        app.set_loading(True, "正在运行自定义脚本...", indeterminate=True)
        assert app.btn_run_script.cget("state") == "disabled"
        assert app.btn_run_script.cget("fg_color") == ("#F1F5F9", "#1E293B")
        assert app.btn_stop_script.cget("state") == "normal"
        assert app.btn_stop_script.cget("fg_color") == app.colors["danger"]
        assert app.btn_stop_script.cget("image") is app.icons.get("stop_white")

        # AC 6: Bottom status bar exists, compact height, and updates live across set_loading / update_progress / update_report_progress
        assert hasattr(app, "status_bar")
        assert hasattr(app, "lbl_status")
        assert app.lbl_status.cget("text") == "正在运行自定义脚本..."

        app.update_progress(0.5, "正在处理进度 50%...")
        app.update()
        assert app.lbl_status.cget("text") == "正在处理进度 50%..."

        app.update_report_progress(0.8, "正在生成研究报告...")
        app.update()
        assert app.lbl_status.cget("text") == "正在生成研究报告..."

        app.is_script_running = False
        app.set_loading(False, "脚本运行完成")
        app.update()
        assert app.lbl_status.cget("text") == "脚本运行完成"
        assert app.btn_stop_script.cget("state") == "disabled"
        assert app.btn_stop_script.cget("fg_color") == ("#F1F5F9", "#1E293B")
        assert app.btn_run_script.cget("state") == "normal"

        app.set_loading(False)
        app.update()
        assert app.lbl_status.cget("text") == "就绪"
        # Compact status bar height constraint: <= 28px text row + 5px progress bar (+ 1px divider + small padding)
        assert app.status_bar.winfo_reqheight() <= 40
    finally:
        app.destroy()
