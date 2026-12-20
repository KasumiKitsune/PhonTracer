"""
Toolbar controls, playback modes, capsule styling, manual boundary input, and undo/redo mixin.
"""
import copy
import time
import tkinter as tk
from tkinter import messagebox
import customtkinter as ctk
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from modules.gui.theme_tokens import PHONTRACER_THEME, PHONTRACER_FONTS, PHONTRACER_RADII
from modules.ui_widgets import (
    ToolTip,
    bind_text_context_menu,
    CTkReleaseButton,
    EmptyStateOverlay,
    create_icon_button,
    make_context_menu,
    post_context_menu,
)
from modules.gui.canvas_controls import create_zoom_pan_strip, create_stepper_pair
from modules.data_utils import split_into_syllables


class ToolbarNavMixin:

    def setup_ui(self):
        center_frame = ctk.CTkFrame(self.parent, fg_color=PHONTRACER_THEME["surface_card"], corner_radius=PHONTRACER_RADII["card"], border_width=1, border_color=PHONTRACER_THEME["border_subtle"])
        center_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, pady=10)

        top_bar = ctk.CTkFrame(center_frame, fg_color="transparent")
        top_bar.pack(side=tk.TOP, fill=tk.X, padx=10, pady=(10, 4))

        # --- 顶部第 1 排 (frame_tune) ---
        frame_tune = ctk.CTkFrame(top_bar, fg_color=PHONTRACER_THEME["surface_subtle"], corner_radius=PHONTRACER_RADII["control"], border_width=1, border_color=PHONTRACER_THEME["border_subtle"])
        frame_tune.pack(side=tk.TOP, fill=tk.X, pady=(0, 6))

        # 右侧按钮先 pack(side=tk.RIGHT)，确保小窗口下绝不被左侧挤出
        self.btn_apply_manual = CTkReleaseButton(
            frame_tune,
            text="应用",
            image=self.icons.get("check"),
            compound="left",
            command=self.apply_manual_time,
            corner_radius=PHONTRACER_RADII["control"],
            height=28,
            width=56,
            fg_color=PHONTRACER_THEME["surface_muted"],
            text_color=PHONTRACER_THEME["text_secondary"],
            hover_color=PHONTRACER_THEME["surface_hover"],
            border_width=1,
            border_color=PHONTRACER_THEME["border_subtle"],
        )
        self.btn_apply_manual.pack(side=tk.RIGHT, padx=(2, 6), pady=6)
        ToolTip(self.btn_apply_manual, "应用手动输入的起止时间区间")

        self.btn_undo = CTkReleaseButton(
            frame_tune,
            text="撤销",
            command=self.undo_last_action,
            corner_radius=PHONTRACER_RADII["control"],
            height=28,
            width=52,
            fg_color=PHONTRACER_THEME["surface_muted"],
            text_color=PHONTRACER_THEME["text_secondary"],
            hover_color=PHONTRACER_THEME["surface_hover"],
            border_width=1,
            border_color=PHONTRACER_THEME["border_subtle"],
        )
        self.btn_undo.pack(side=tk.RIGHT, padx=2, pady=6)
        ToolTip(self.btn_undo, "撤销上一次边界或擦除修改 (Ctrl+Z)")

        self.btn_slow_rate = CTkReleaseButton(
            frame_tune,
            text="1.0x",
            command=self.toggle_slow_rate,
            corner_radius=PHONTRACER_RADII["control"],
            height=28,
            width=48,
            fg_color=PHONTRACER_THEME["surface_muted"],
            text_color=PHONTRACER_THEME["text_secondary"],
            hover_color=PHONTRACER_THEME["surface_hover"],
            border_width=1,
            border_color=PHONTRACER_THEME["border_subtle"],
        )
        self.btn_slow_rate.pack(side=tk.RIGHT, padx=2, pady=6)
        ToolTip(self.btn_slow_rate, "切换音频播放倍速 (1.0x / 0.7x / 0.5x)")

        # 左侧区间起止输入框
        ctk.CTkLabel(
            frame_tune, text="区间(s):", font=self.font_title, text_color=PHONTRACER_THEME["text_primary"]
        ).pack(side=tk.LEFT, padx=(8, 4), pady=6)
        ctk.CTkLabel(frame_tune, text="起:", text_color=PHONTRACER_THEME["text_secondary"]).pack(side=tk.LEFT, padx=(2, 2))
        self.var_t_start = ctk.StringVar(value="0.000")
        self.entry_t_start = ctk.CTkEntry(
            frame_tune, textvariable=self.var_t_start, width=62, corner_radius=PHONTRACER_RADII["control"], height=28
        )
        self.entry_t_start.pack(side=tk.LEFT, padx=(2, 6), pady=6)
        self.setup_entry_behavior(self.entry_t_start, 'start_manual')
        bind_text_context_menu(self.entry_t_start)

        ctk.CTkLabel(frame_tune, text="止:", text_color=PHONTRACER_THEME["text_secondary"]).pack(side=tk.LEFT, padx=(2, 2))
        self.var_t_end = ctk.StringVar(value="0.000")
        self.entry_t_end = ctk.CTkEntry(
            frame_tune, textvariable=self.var_t_end, width=62, corner_radius=PHONTRACER_RADII["control"], height=28
        )
        self.entry_t_end.pack(side=tk.LEFT, padx=(2, 6), pady=6)
        self.setup_entry_behavior(self.entry_t_end, 'end_manual')
        bind_text_context_menu(self.entry_t_end)

        # --- 顶部第 2 排 (frame_actions) ---
        frame_actions = ctk.CTkFrame(top_bar, fg_color="transparent")
        frame_actions.pack(side=tk.TOP, fill=tk.X, pady=(2, 0))

        self.btn_auto_detect = CTkReleaseButton(
            frame_actions,
            text="自动识别",
            image=self.icons.get("bulb"),
            compound="left",
            command=self.apply_auto_detect,
            corner_radius=PHONTRACER_RADII["control"],
            height=32,
            width=88,
            fg_color=PHONTRACER_THEME["accent_soft"],
            text_color=PHONTRACER_THEME["accent_text"],
            hover_color=PHONTRACER_THEME["accent_hover"],
            border_width=1,
            border_color=PHONTRACER_THEME["accent_border"],
        )
        self.btn_auto_detect.pack(side=tk.LEFT, padx=(0, 6))
        ToolTip(self.btn_auto_detect, "自动识别当前条目的有效发声区间")

        self.btn_eraser = CTkReleaseButton(
            frame_actions,
            text="橡皮擦",
            image=self.icons.get("eraser"),
            compound="left",
            command=self.toggle_eraser_mode,
            corner_radius=PHONTRACER_RADII["control"],
            height=32,
            width=82,
            fg_color=PHONTRACER_THEME["surface_muted"],
            text_color=PHONTRACER_THEME["text_secondary"],
            hover_color=PHONTRACER_THEME["surface_hover"],
            border_width=1,
            border_color=PHONTRACER_THEME["border_subtle"],
            font=ctk.CTkFont(family=PHONTRACER_FONTS["ui"], size=PHONTRACER_FONTS["sizes"]["small"], weight="bold"),
        )
        self.btn_eraser.pack(side=tk.LEFT, padx=(0, 6))
        ToolTip(self.btn_eraser, "开启或关闭橡皮擦模式，拖拽擦除 F0 异常点")

        self.playback_status_var = ctk.StringVar(value="0.000 / 0.000 s")

        # 右侧导出按钮先于 status_frame 执行 pack(side=tk.RIGHT)
        self.btn_export = CTkReleaseButton(
            frame_actions,
            text=" 导出",
            image=self.icons.get("save"),
            disabled_image=self.icons.get("save_black"),
            compound="left",
            command=self.on_export_callback,
            font=ctk.CTkFont(family=PHONTRACER_FONTS["ui"], size=PHONTRACER_FONTS["sizes"]["small"], weight="bold"),
            corner_radius=PHONTRACER_RADII["control"],
            height=32,
            width=68,
            fg_color=PHONTRACER_THEME["success"],
            text_color=PHONTRACER_THEME["text_on_primary"],
            hover_color=PHONTRACER_THEME["success_hover"],
        )
        self.btn_export.pack(side=tk.RIGHT, padx=(6, 0))
        ToolTip(self.btn_export, "导出当前项目或发音人的声学数据与图表")

        status_frame = ctk.CTkFrame(
            frame_actions, fg_color=PHONTRACER_THEME["bg_app"], corner_radius=PHONTRACER_RADII["control"], height=30
        )
        status_frame.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4, pady=2)
        ctk.CTkLabel(
            status_frame,
            textvariable=self.playback_status_var,
            font=ctk.CTkFont(family=PHONTRACER_FONTS["mono"], size=PHONTRACER_FONTS["sizes"]["caption"]),
            text_color=PHONTRACER_THEME["text_secondary"],
            fg_color="transparent",
            corner_radius=0,
        ).pack(padx=6, pady=3)

        # --- 顶部第 3 排 (frame_a11y_controls: 边界选择/微调/数值/缩放平移) ---
        self.frame_a11y_controls = ctk.CTkFrame(top_bar, fg_color="#F8FAFB", corner_radius=8)
        self.frame_a11y_controls.pack(side=tk.TOP, fill=tk.X, pady=(6, 0))

        self.var_selected_boundary = ctk.StringVar(value="起点 (起)")
        self.boundary_selector = ctk.CTkOptionMenu(
            self.frame_a11y_controls,
            variable=self.var_selected_boundary,
            values=["起点 (起)", "终点 (止)"],
            command=self.on_boundary_selected,
            width=102,
            height=28,
            corner_radius=12,
            fg_color="#E5E7EB",
            button_color="#CBD5E1",
            button_hover_color="#94A3B8",
            text_color="#1F2937",
        )
        self.boundary_selector.pack(side=tk.LEFT, padx=(6, 3), pady=4)

        self.btn_nudge_left, self.btn_nudge_right = create_stepper_pair(
            self.frame_a11y_controls,
            on_dec=lambda: self.nudge_selected_boundary(-1),
            on_inc=lambda: self.nudge_selected_boundary(1),
            dec_text="◀",
            inc_text="▶",
            button_height=28,
            button_width=30,
            padx=2,
            pady=4,
        )

        self.btn_nudge_step = CTkReleaseButton(
            self.frame_a11y_controls,
            text="5ms",
            command=self.toggle_nudge_step_mode,
            corner_radius=12,
            height=28,
            width=46,
            fg_color="#E5E7EB",
            text_color="#1F2937",
            hover_color="#D1D5DB",
        )
        self.btn_nudge_step.pack(side=tk.LEFT, padx=2, pady=4)

        self.var_boundary_time = tk.StringVar(value="0.000")
        spin_wrap = ctk.CTkFrame(self.frame_a11y_controls, fg_color="transparent", height=28)
        spin_wrap.pack(side=tk.LEFT, padx=(3, 3), pady=4)
        self.spin_boundary_time = tk.Spinbox(
            spin_wrap,
            from_=0.0,
            to=9999.0,
            increment=0.005,
            format="%.3f",
            textvariable=self.var_boundary_time,
            width=7,
            command=self._on_boundary_spinbox_step,
            font=("Consolas", 10),
        )
        self.spin_boundary_time.pack(side=tk.LEFT, ipady=3)
        self.spin_boundary_time._last_applied_val = "0.000"
        self.spin_boundary_time.bind("<Return>", self._on_boundary_spinbox_commit, add="+")
        self.spin_boundary_time.bind("<FocusOut>", self._on_boundary_spinbox_commit, add="+")

        self.btn_snap_zero = CTkReleaseButton(
            self.frame_a11y_controls,
            text="过零",
            command=self.snap_selected_boundary_to_zero_crossing,
            corner_radius=12,
            height=28,
            width=46,
            fg_color="#E5E7EB",
            text_color="#1F2937",
            hover_color="#D1D5DB",
        )
        self.btn_snap_zero.pack(side=tk.LEFT, padx=2, pady=4)

        zoom_widgets = create_zoom_pan_strip(
            self.frame_a11y_controls,
            on_pan_left=lambda: self.pan_time_axis(-1),
            on_zoom_out=lambda: self.zoom_time_axis(-1),
            on_zoom_reset=self.reset_time_zoom,
            on_zoom_in=lambda: self.zoom_time_axis(1),
            on_pan_right=lambda: self.pan_time_axis(1),
            button_height=28,
            reset_text="1:1",
            pack_side=tk.RIGHT,
            pack_padx=(4, 6),
            pack_pady=2,
        )
        self.btn_pan_left = zoom_widgets["btn_pan_left"]
        self.btn_zoom_out = zoom_widgets["btn_zoom_out"]
        self.btn_zoom_reset = zoom_widgets["btn_zoom_reset"]
        self.btn_zoom_in = zoom_widgets["btn_zoom_in"]
        self.btn_pan_right = zoom_widgets["btn_pan_right"]

        # --- 顶部第 4 排 (frame_point_controls: F0/共振峰点步进、八度修复、橡皮擦单点与半径) ---
        self.frame_point_controls = ctk.CTkFrame(top_bar, fg_color="#F8FAFB", corner_radius=8)
        self.frame_point_controls.pack(side=tk.TOP, fill=tk.X, pady=(4, 0))

        self.btn_prev_pt, self.btn_next_pt = create_stepper_pair(
            self.frame_point_controls,
            on_dec=lambda: self.step_selected_point(-1),
            on_inc=lambda: self.step_selected_point(1),
            dec_text="上点",
            inc_text="下点",
            button_height=28,
            button_width=44,
            padx=2,
            pady=4,
        )

        self.btn_toggle_pt = CTkReleaseButton(
            self.frame_point_controls,
            text="擦/复点",
            command=lambda: self.toggle_selected_point("toggle"),
            corner_radius=12,
            height=28,
            width=58,
            fg_color="#E5E7EB",
            text_color="#1F2937",
            hover_color="#D1D5DB",
        )
        self.btn_toggle_pt.pack(side=tk.LEFT, padx=2, pady=4)

        self.btn_fix_octave = CTkReleaseButton(
            self.frame_point_controls,
            text="修八度",
            command=self.fix_octave_jump_at_selected_point,
            corner_radius=12,
            height=28,
            width=56,
            fg_color="#E5E7EB",
            text_color="#1F2937",
            hover_color="#D1D5DB",
        )
        self.btn_fix_octave.pack(side=tk.LEFT, padx=2, pady=4)

        self.btn_eraser_click_mode = CTkReleaseButton(
            self.frame_point_controls,
            text="单点:关",
            command=self.toggle_eraser_single_click_mode,
            corner_radius=12,
            height=28,
            width=64,
            fg_color="#E5E7EB",
            text_color="#1F2937",
            hover_color="#D1D5DB",
        )
        self.btn_eraser_click_mode.pack(side=tk.LEFT, padx=(6, 2), pady=4)

        radius_frame = ctk.CTkFrame(self.frame_point_controls, fg_color="transparent")
        radius_frame.pack(side=tk.RIGHT, padx=(4, 6), pady=2)
        self.btn_radius_dec = create_icon_button(
            radius_frame,
            text="−",
            tooltip="减小擦除半径",
            command=lambda: self.adjust_erase_radius(-2.0),
            corner_radius=12,
            height=28,
            width=28,
            fg_color="#E5E7EB",
            text_color="#1F2937",
            hover_color="#D1D5DB",
        )
        self.btn_radius_dec.pack(side=tk.LEFT, padx=2, pady=2)
        self.lbl_erase_radius = ctk.CTkLabel(
            radius_frame,
            text=f"半径:{int(round(self.erase_radius))}",
            font=ctk.CTkFont(family="Consolas", size=11),
            text_color="#334155",
            width=52,
        )
        self.lbl_erase_radius.pack(side=tk.LEFT, padx=2)
        self.btn_radius_inc = create_icon_button(
            radius_frame,
            text="+",
            tooltip="增大擦除半径",
            command=lambda: self.adjust_erase_radius(2.0),
            corner_radius=12,
            height=28,
            width=28,
            fg_color="#E5E7EB",
            text_color="#1F2937",
            hover_color="#D1D5DB",
        )
        self.btn_radius_inc.pack(side=tk.LEFT, padx=2, pady=2)

        # --- 双层语谱图画布 (顶部全局波形导航条 ax_nav + 主语谱图 ax / ax2) ---
        self.canvas_container = ctk.CTkFrame(center_frame, fg_color="white", corner_radius=0)
        self.canvas_container.pack(fill=tk.BOTH, expand=True, padx=8, pady=6)

        self.fig = plt.Figure(figsize=(7, 5), facecolor='white')
        gs = self.fig.add_gridspec(
            2, 1, height_ratios=[1, 11], hspace=0.05, left=0.11, right=0.89, top=0.92, bottom=0.10
        )
        self.ax_nav = self.fig.add_subplot(gs[0])
        self.ax_nav.set_xticks([])
        self.ax_nav.set_yticks([])
        self.ax = self.fig.add_subplot(gs[1])
        self.ax2 = self.ax.twinx()
        self.ax2.yaxis.set_label_position("right")
        self.ax2.yaxis.tick_right()

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.canvas_container)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.canvas.get_tk_widget().bind("<Button-2>", self._show_context_menu, add="+")
        self.canvas.get_tk_widget().bind("<Button-3>", self._show_context_menu, add="+")
        self.canvas.mpl_connect('button_press_event', self.on_press)
        self.canvas.mpl_connect('motion_notify_event', self.on_motion)
        self.canvas.mpl_connect('button_release_event', self.on_release)
        self.canvas.mpl_connect('scroll_event', self.on_scroll)
        self.canvas.mpl_connect('figure_leave_event', self.on_leave_fig)
        self.canvas.mpl_connect('draw_event', self.on_draw)

        self.empty_state_overlay = EmptyStateOverlay(
            self.canvas_container,
            title="未加载声学条目",
            subtitle="导入音频文件或打开已有工程，即可查看语谱图并编辑声学边界",
            action_text="导入音频",
            action_command=self.on_empty_import_audio_clicked,
            secondary_action_text="打开工程",
            secondary_action_command=self.on_import_project_clicked,
            wraplength=340,
            fg_color="white",
        )
        self._set_empty_axes_state(True)
        self.canvas.draw()

        if not (self.app and hasattr(self.app, "_bind_global_shortcuts")):
            def _on_standalone_undo(event=None):
                if self._is_text_input_focused(event):
                    return
                self.undo_last_action()
                return "break"

            def _on_standalone_redo(event=None):
                if self._is_text_input_focused(event):
                    return
                self.redo_last_action()
                return "break"

            try:
                top_win = self.parent.winfo_toplevel()
                top_win.bind("<Control-z>", _on_standalone_undo, add="+")
                top_win.bind("<Control-Z>", _on_standalone_undo, add="+")
                top_win.bind("<Control-y>", _on_standalone_redo, add="+")
                top_win.bind("<Control-Y>", _on_standalone_redo, add="+")
            except Exception:
                pass

        # --- 底部第 2 排 (bottom_bar: 工程管理 + 自动保存) ---
        bottom_bar = ctk.CTkFrame(center_frame, fg_color="#F9FAFB", corner_radius=10, height=36)
        bottom_bar.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=(2, 6))

        self.switch_auto_save = ctk.CTkSwitch(
            bottom_bar,
            text="自动保存",
            width=90,
            switch_width=40,
            switch_height=24,
            font=ctk.CTkFont(family="Microsoft YaHei", size=12),
            progress_color="#2563EB",
            command=self.on_auto_save_toggled,
        )
        if self.app and getattr(self.app, 'project_manager', None) and self.app.project_manager.auto_save_enabled:
            self.switch_auto_save.select()
        else:
            self.switch_auto_save.deselect()
        self.switch_auto_save.pack(side=tk.RIGHT, padx=(4, 10), pady=2)

        CTkReleaseButton(
            bottom_bar,
            text="导入工程",
            image=self.icons.get("import"),
            compound="left",
            command=self.on_import_project_clicked,
            corner_radius=14,
            width=80,
            height=28,
            fg_color="#E5E7EB",
            text_color="#1F2937",
            hover_color="#D1D5DB",
        ).pack(side=tk.LEFT, padx=(8, 4), pady=4)

        CTkReleaseButton(
            bottom_bar,
            text="导出工程",
            image=self.icons.get("save_black"),
            compound="left",
            command=self.on_export_project_clicked,
            corner_radius=14,
            width=80,
            height=28,
            fg_color="#E5E7EB",
            text_color="#1F2937",
            hover_color="#D1D5DB",
        ).pack(side=tk.LEFT, padx=4, pady=4)

        # --- 底部第 1 排 (playback_bar: 播放 + 模式 + 循环) ---
        self.setup_playback_controls(center_frame)
        self.sync_toolbar_states()

    def _is_app_loading(self):
        return bool(getattr(self.app, "_is_loading", False)) if self.app is not None else False

    def sync_toolbar_states(self, is_loading=None, has_items=None):
        """同步语谱图工具栏中所有操作按钮的可用状态。"""
        if is_loading is None:
            is_loading = self._is_app_loading()
        if has_items is None:
            if self.app is not None and hasattr(self.app, "items"):
                has_items = bool(self.app.items)
            else:
                has_items = self.current_item is not None

        has_current = self.current_item is not None
        has_undo = bool(getattr(self, "undo_stack", None))

        btn_states = {
            "btn_apply_manual": "normal" if (has_current and not is_loading) else "disabled",
            "btn_undo": "normal" if (has_current and has_undo and not is_loading) else "disabled",
            "btn_auto_detect": "normal" if (has_current and not is_loading) else "disabled",
            "btn_eraser": "normal" if (has_current and not is_loading) else "disabled",
            "btn_export": "normal" if (has_items and not is_loading) else "disabled",
            "btn_play": "normal" if (has_current and not is_loading) else "disabled",
        }
        for attr, state in btn_states.items():
            btn = getattr(self, attr, None)
            if btn is not None:
                btn.configure(state=state)

    def _is_text_input_focused(self, event=None):
        candidates = []
        ev_widget = getattr(event, "widget", None)
        if ev_widget is not None:
            candidates.append(ev_widget)
        try:
            focused = self.parent.winfo_toplevel().focus_get()
            if focused is not None and focused not in candidates:
                candidates.append(focused)
        except Exception:
            pass
        for widget in candidates:
            cur = widget
            while cur is not None:
                if isinstance(cur, (tk.Entry, tk.Text, ctk.CTkEntry, ctk.CTkTextbox)):
                    return True
                try:
                    wclass = str(cur.winfo_class())
                    if wclass in ("Entry", "TEntry", "Text", "Spinbox"):
                        return True
                except Exception:
                    pass
                cur = getattr(cur, "master", None)
        return False

    def setup_playback_controls(self, center_frame):
        playback_bar = ctk.CTkFrame(center_frame, fg_color="#F8FAFC", corner_radius=10)
        playback_bar.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=(2, 4))

        self.playback_range_var = ctk.StringVar(value=self.playback_range_mode)
        self.playback_loop_var = ctk.BooleanVar(value=False)
        self.playback_mode_buttons = {}

        self.btn_play = CTkReleaseButton(
            playback_bar,
            text=" 播放",
            image=self.icons.get("play"),
            compound="left",
            command=self.play_selected,
            font=ctk.CTkFont(family="Microsoft YaHei", size=12, weight="bold"),
            corner_radius=15,
            height=30,
            width=68,
            fg_color="#E5E7EB",
            text_color="#1F2937",
            hover_color="#D1D5DB",
        )
        self.btn_play.pack(side=tk.LEFT, padx=(8, 4), pady=4)

        # 右侧循环开关先于 mode_frame 执行 pack(side=tk.RIGHT)，确保绝不被挤压截断
        self.switch_loop = ctk.CTkSwitch(
            playback_bar,
            text="循环",
            width=72,
            switch_width=40,
            switch_height=24,
            variable=self.playback_loop_var,
            command=self.on_loop_toggled,
            progress_color="#2563EB",
            font=ctk.CTkFont(family="Microsoft YaHei", size=12),
        )
        self.switch_loop.pack(side=tk.RIGHT, padx=(4, 8), pady=4)

        mode_frame = ctk.CTkFrame(playback_bar, fg_color="transparent")
        mode_frame.pack(side=tk.LEFT, padx=2, pady=4)
        for mode in ["自动", "选区", "当前字", "整段"]:
            btn = ctk.CTkButton(
                mode_frame,
                text=mode,
                command=lambda value=mode: self.on_playback_range_changed(value),
                corner_radius=14,
                height=28,
                width=52,
                fg_color="#E5E7EB",
                text_color="#1F2937",
                hover_color="#D1D5DB",
                font=ctk.CTkFont(family="Microsoft YaHei", size=12, weight="bold"),
            )
            btn.pack(side=tk.LEFT, padx=2)
            self.playback_mode_buttons[mode] = btn
        self._update_playback_mode_buttons()

    def setup_entry_behavior(self, entry, param_key):
        entry._last_val = entry.get()
        entry._last_applied_val = entry.get()

        def on_enter(e):
            entry.configure(border_color="#3B82F6", border_width=2)

        def on_leave(e):
            try:
                focused = entry.winfo_toplevel().focus_get()
            except Exception:
                focused = None
            inner = getattr(entry, '_entry', None)
            if focused not in (entry, inner):
                entry.configure(border_color=["#979DA2", "#565B5E"], border_width=1)

        def on_focus_in(e):
            entry.configure(border_color="#2563EB", border_width=2)
            entry._last_val = entry.get()

        def _cancel_wheel_debounce():
            pending = getattr(self, '_manual_time_wheel_job', None)
            if pending is not None:
                widget = getattr(self, '_manual_time_wheel_widget', None) or entry
                try:
                    widget.after_cancel(pending)
                except Exception:
                    pass
                self._manual_time_wheel_job = None
                self._manual_time_wheel_widget = None

        def _commit_wheel_time():
            self._manual_time_wheel_job = None
            self._manual_time_wheel_widget = None
            self.apply_manual_time()

        def on_focus_out(e):
            entry.configure(border_color=["#979DA2", "#565B5E"], border_width=1)
            current_val = entry.get()
            if current_val == getattr(entry, '_last_val', None):
                return
            if current_val == getattr(entry, '_last_applied_val', None):
                return
            entry._last_val = current_val
            entry._last_applied_val = current_val
            if param_key in ['start_manual', 'end_manual']:
                _cancel_wheel_debounce()
                self.apply_manual_time()

        def on_return(e):
            current_val = entry.get()
            entry._last_val = current_val
            entry._last_applied_val = current_val
            if param_key in ['start_manual', 'end_manual']:
                _cancel_wheel_debounce()
                self.apply_manual_time()
            try:
                entry.winfo_toplevel().focus_set()
            except Exception:
                pass

        def on_wheel(e):
            if not self.current_item:
                return
            direction = 0
            if getattr(e, 'num', None) == 4 or getattr(e, 'delta', 0) > 0:
                direction = 1
            elif getattr(e, 'num', None) == 5 or getattr(e, 'delta', 0) < 0:
                direction = -1
            if direction == 0:
                return
            try:
                cur = float(entry.get())
            except Exception:
                return
            new_val = max(0.0, cur + direction * 0.005)
            if param_key == 'start_manual':
                self.var_t_start.set(f"{new_val:.3f}")
            elif param_key == 'end_manual':
                self.var_t_end.set(f"{new_val:.3f}")
            entry._last_val = entry.get()
            entry._last_applied_val = entry.get()
            _cancel_wheel_debounce()
            if hasattr(entry, 'after'):
                self._manual_time_wheel_widget = entry
                self._manual_time_wheel_job = entry.after(60, _commit_wheel_time)
            else:
                self.apply_manual_time()
            return "break"

        entry._on_wheel_handler = on_wheel

        targets = [entry]
        inner_entry = getattr(entry, '_entry', None)
        if inner_entry is not None and inner_entry is not entry:
            targets.append(inner_entry)

        for target in targets:
            try:
                target.bind("<Enter>", on_enter, add="+")
                target.bind("<Leave>", on_leave, add="+")
                target.bind("<FocusIn>", on_focus_in, add="+")
                target.bind("<FocusOut>", on_focus_out, add="+")
                target.bind("<Return>", on_return, add="+")
                target.bind("<MouseWheel>", on_wheel, add="+")
                target.bind("<Button-4>", on_wheel, add="+")
                target.bind("<Button-5>", on_wheel, add="+")
            except Exception:
                pass

    def toggle_slow_rate(self):
        self.play_rate = 0.5 if getattr(self, 'play_rate', 1.0) == 1.0 else 1.0
        if hasattr(self, 'btn_slow_rate') and self.btn_slow_rate:
            if self.play_rate == 0.5:
                self.btn_slow_rate.configure(
                    text="0.5x",
                    fg_color="#DBEAFE",
                    text_color="#1D4ED8",
                    hover_color="#BFDBFE",
                )
            else:
                self.btn_slow_rate.configure(
                    text="1.0x",
                    fg_color="#E5E7EB",
                    text_color="#1F2937",
                    hover_color="#D1D5DB",
                )
        if self.is_playing:
            s = getattr(self, 'play_start_audio_time', None)
            e = getattr(self, 'play_end_audio_time', None)
            cur = self.cursor_x if self.cursor_x is not None else s
            self._stop_playback(reset_cursor=False)
            if cur is not None and e is not None and e > cur + 0.005:
                self._start_playback_range(cur, e)

    def _capture_item_snapshot(self, item=None):
        item = item or self.current_item
        if not item:
            return None
        snap = {
            'start': item.get('start'),
            'end': item.get('end'),
            'inner_splits': copy.deepcopy(item.get('inner_splits', [])),
            'chars_bounds': copy.deepcopy(item.get('chars_bounds', [])),
            'is_manual_edited': item.get('is_manual_edited', False),
            'session_erased_pitch_indices': set(getattr(self, 'session_erased_pitch_indices', set())),
            'session_erased_pitch_points': copy.deepcopy(getattr(self, 'session_erased_pitch_points', {})),
            'session_erased_formant_indices': copy.deepcopy(
                getattr(self, 'session_erased_formant_indices', {"f1": set(), "f2": set(), "f3": set()})
            ),
            'session_erased_formant_points': copy.deepcopy(
                getattr(self, 'session_erased_formant_points', {"f1": {}, "f2": {}, "f3": {}})
            ),
        }
        if item.get('pitch_data') and 'freqs' in item['pitch_data']:
            snap['pitch_freqs'] = np.array(item['pitch_data']['freqs'], copy=True)
        if item.get('formant_data'):
            snap['formant_data'] = {}
            for k in ('f1', 'f2', 'f3'):
                if item['formant_data'].get(k) is not None:
                    snap['formant_data'][k] = np.array(item['formant_data'][k], copy=True)
        return snap

    def _push_undo_state(self, snap=None):
        if not self.current_item:
            return
        snap = snap if snap is not None else self._capture_item_snapshot(self.current_item)
        if snap is None:
            return
        self.undo_stack.append(snap)
        if len(self.undo_stack) > 50:
            self.undo_stack.pop(0)
        self.redo_stack.clear()
        self.sync_toolbar_states()

    def _restore_item_snapshot(self, snap):
        item = self.current_item
        if not item or not snap:
            return
        item['start'] = snap['start']
        item['end'] = snap['end']
        item['inner_splits'] = copy.deepcopy(snap['inner_splits'])
        item['chars_bounds'] = copy.deepcopy(snap['chars_bounds'])
        item['is_manual_edited'] = snap.get('is_manual_edited', True)

        if 'pitch_freqs' in snap and item.get('pitch_data'):
            item['pitch_data']['freqs'] = np.array(snap['pitch_freqs'], copy=True)
            item.pop('preview_f0', None)
        if 'formant_data' in snap and item.get('formant_data'):
            for k, arr in snap['formant_data'].items():
                item['formant_data'][k] = np.array(arr, copy=True)
            item.pop('preview_formants', None)

        self.session_erased_pitch_indices = set(snap.get('session_erased_pitch_indices', set()))
        self.session_erased_pitch_points = copy.deepcopy(snap.get('session_erased_pitch_points', {}))
        self.session_erased_formant_indices = copy.deepcopy(
            snap.get('session_erased_formant_indices', {"f1": set(), "f2": set(), "f3": set()})
        )
        self.session_erased_formant_points = copy.deepcopy(
            snap.get('session_erased_formant_points', {"f1": {}, "f2": {}, "f3": {}})
        )

        self.plot_item_spectrogram()
        self.update_ui_times()
        if self.app:
            self.app.mark_modified()
            panel = getattr(self.app, 'tree_panel', None) or getattr(self.app, 'project_panel', None)
            if panel:
                panel.update_item_icon(self.current_item_iid)
                if hasattr(panel, 'update_preview'):
                    panel.update_preview()

    def undo_last_action(self):
        if self._is_app_loading() or not self.current_item or not self.undo_stack:
            return
        cur_snap = self._capture_item_snapshot(self.current_item)
        prev_snap = self.undo_stack.pop()
        if cur_snap is not None:
            self.redo_stack.append(cur_snap)
        self._restore_item_snapshot(prev_snap)
        self.sync_toolbar_states()

    def redo_last_action(self):
        if self._is_app_loading() or not self.current_item or not self.redo_stack:
            return
        cur_snap = self._capture_item_snapshot(self.current_item)
        next_snap = self.redo_stack.pop()
        if cur_snap is not None:
            self.undo_stack.append(cur_snap)
        self._restore_item_snapshot(next_snap)
        self.sync_toolbar_states()

    def on_empty_import_audio_clicked(self):
        if self.app and hasattr(self.app, 'load_long_audio'):
            self.app.load_long_audio()
        elif self.app and hasattr(self.app, 'load_batch_audio'):
            self.app.load_batch_audio()

    def on_import_project_clicked(self):
        if self.app and hasattr(self.app, 'on_import_project'):
            self.app.on_import_project()

    def on_export_project_clicked(self):
        if self.app and hasattr(self.app, 'on_export_project'):
            self.app.on_export_project()

    def on_auto_save_toggled(self):
        if self.app and hasattr(self.app, 'on_auto_save_toggled'):
            self.app.on_auto_save_toggled(self.switch_auto_save.get())

    def _format_capsule_label(self, syl, c_s, c_e):
        dur_ms = int(round(max(0.0, c_e - c_s) * 1000))
        return f"{syl} · {dur_ms}ms"

    def _update_char_capsules_style(self, update_text=True):
        if not self.current_item or not self.char_texts:
            return
        syls = None
        chars_bounds = None
        if update_text:
            from modules.data_utils import split_into_syllables
            syls = split_into_syllables(self.current_item.get('label', ''))
            chars_bounds = self.current_item.get('chars_bounds', [])
        for i, txt in enumerate(self.char_texts):
            if update_text and i < len(chars_bounds) and i < len(syls):
                c_s, c_e = chars_bounds[i]
                new_label = self._format_capsule_label(syls[i], c_s, c_e)
                if txt.get_text() != new_label:
                    txt.set_text(new_label)
            is_active = (i == self.cursor_char_index)
            txt.set_color('#1D4ED8' if is_active else '#111827')
            bbox = txt.get_bbox_patch()
            if bbox is not None:
                bbox.set_facecolor('#EFF6FF' if is_active else '#FFFFFF')
                bbox.set_edgecolor('#2563EB' if is_active else '#CBD5E1')
                bbox.set_linewidth(1.4 if is_active else 0.9)

    def _update_nav_lens(self, xlim=None):
        if not self.ax_nav or not self.nav_lens_patch or not self.ax:
            return
        if xlim is None:
            xlim = self.ax.get_xlim()
        s, e = min(xlim), max(xlim)
        if isinstance(self.nav_lens_patch, mpatches.Rectangle):
            self.nav_lens_patch.set_x(s)
            self.nav_lens_patch.set_width(e - s)
        else:
            try:
                xy = self.nav_lens_patch.get_xy()
                xy[0, 0] = s
                xy[1, 0] = s
                xy[2, 0] = e
                xy[3, 0] = e
                xy[4, 0] = s
                self.nav_lens_patch.set_xy(xy)
            except Exception:
                pass

    def _get_boundary_options(self, item=None):
        item = item or self.current_item
        if not item:
            return []
        chars_bounds = item.get('chars_bounds', [])
        if not chars_bounds:
            return [("起点 (起)", ('start', 0)), ("终点 (止)", ('end', 0))]
        options = [("起点 (起)", ('start', 0))]
        for i in range(len(chars_bounds) - 1):
            options.append((f"内界 {i + 1}", ('inner', i)))
        options.append(("终点 (止)", ('end', len(chars_bounds) - 1)))
        return options

    def _get_boundary_label(self, boundary):
        for label, b in getattr(self, '_boundary_options', []):
            if b == boundary:
                return label
        if not boundary:
            return "无"
        b_type, idx = boundary
        if b_type == 'start':
            return "起点 (起)"
        if b_type == 'end':
            return "终点 (止)"
        return f"内界 {idx + 1}"

    def _get_boundary_time(self, boundary=None):
        item = self.current_item
        if not item:
            return None
        boundary = boundary or self.selected_boundary
        chars_bounds = item.get('chars_bounds', [])
        if not boundary:
            return item.get('start')
        b_type, idx = boundary
        if not chars_bounds:
            return item.get('start') if b_type == 'start' else item.get('end')
        if b_type == 'start' and 0 <= idx < len(chars_bounds):
            return float(chars_bounds[idx][0])
        if b_type == 'end' and 0 <= idx < len(chars_bounds):
            return float(chars_bounds[idx][1])
        if b_type in ('inner', 'shared') and 0 <= idx < len(chars_bounds) - 1:
            return float((chars_bounds[idx][1] + chars_bounds[idx + 1][0]) / 2.0)
        return float(item.get('start', 0.0))

    def _refresh_boundary_selector(self):
        options = self._get_boundary_options()
        self._boundary_options = options
        if not options:
            self.selected_boundary = None
            if hasattr(self, 'boundary_selector') and self.boundary_selector:
                self.boundary_selector.configure(values=["无边界"])
                self.var_selected_boundary.set("无边界")
            if hasattr(self, 'var_boundary_time'):
                self.var_boundary_time.set("0.000")
            return
        valid_bounds = [b for _, b in options]
        if self.selected_boundary not in valid_bounds:
            self.selected_boundary = valid_bounds[0]
        labels = [lbl for lbl, _ in options]
        if hasattr(self, 'boundary_selector') and self.boundary_selector:
            self.boundary_selector.configure(values=labels)
            self.var_selected_boundary.set(self._get_boundary_label(self.selected_boundary))
        self._sync_selected_boundary_spinbox()

    def _sync_selected_boundary_spinbox(self):
        t_val = self._get_boundary_time(self.selected_boundary)
        if t_val is not None and hasattr(self, 'var_boundary_time'):
            s_val = f"{t_val:.3f}"
            self.var_boundary_time.set(s_val)
            if hasattr(self, 'spin_boundary_time'):
                self.spin_boundary_time._last_applied_val = s_val

    def on_boundary_selected(self, choice):
        for label, boundary in getattr(self, '_boundary_options', []):
            if label == choice:
                self.select_boundary(boundary)
                return

    def toggle_nudge_step_mode(self):
        self.fine_nudge_mode = not getattr(self, 'fine_nudge_mode', False)
        step_sec = 0.001 if self.fine_nudge_mode else 0.005
        if hasattr(self, 'btn_nudge_step') and self.btn_nudge_step:
            if self.fine_nudge_mode:
                self.btn_nudge_step.configure(
                    text="1ms",
                    fg_color="#DBEAFE",
                    text_color="#1D4ED8",
                    hover_color="#BFDBFE",
                )
            else:
                self.btn_nudge_step.configure(
                    text="5ms",
                    fg_color="#E5E7EB",
                    text_color="#1F2937",
                    hover_color="#D1D5DB",
                )
        if hasattr(self, 'spin_boundary_time') and self.spin_boundary_time:
            try:
                self.spin_boundary_time.configure(increment=step_sec)
            except Exception:
                pass
        self._set_a11y_status(f"微调步长: {'1ms (精细)' if self.fine_nudge_mode else '5ms (标准)'}")

    def _on_boundary_spinbox_step(self):
        self._on_boundary_spinbox_commit()

    def _on_boundary_spinbox_commit(self, event=None):
        if not self.current_item or not hasattr(self, 'var_boundary_time'):
            return
        cur_str = self.var_boundary_time.get().strip()
        if cur_str == getattr(self.spin_boundary_time, '_last_applied_val', None):
            return
        try:
            new_t = float(cur_str)
        except ValueError:
            self._sync_selected_boundary_spinbox()
            return
        if not np.isfinite(new_t):
            self._sync_selected_boundary_spinbox()
            return
        self.apply_selected_boundary_time(new_t)
        if event is not None and getattr(event, 'keysym', '') == 'Return':
            try:
                self.spin_boundary_time.winfo_toplevel().focus_set()
            except Exception:
                pass

    def apply_selected_boundary_time(self, new_t, boundary=None):
        item = self.current_item
        if not item:
            return False
        boundary = boundary or self.selected_boundary
        if boundary is None:
            self._refresh_boundary_selector()
            boundary = self.selected_boundary
        if boundary is None:
            return False

        chars_bounds = item.get('chars_bounds', [])
        b_type, idx = boundary
        domain = self._get_playback_domain()
        dom_s = domain[0] if domain else 0.0
        dom_e = domain[1] if domain else max(item.get('end', 0.0) + 1.0, new_t + 1.0)

        self._push_undo_state()
        if not chars_bounds:
            if b_type == 'start':
                item['start'] = float(np.clip(new_t, dom_s, item['end'] - 0.01))
            else:
                item['end'] = float(np.clip(new_t, item['start'] + 0.01, dom_e))
            item['inner_splits'] = []
            applied_t = item['start'] if b_type == 'start' else item['end']
        elif b_type in ('inner', 'shared') and 0 <= idx < len(chars_bounds) - 1:
            min_val = chars_bounds[idx][0] + 0.01
            max_val = chars_bounds[idx + 1][1] - 0.01
            if min_val > max_val:
                min_val = max_val = (min_val + max_val) / 2.0
            applied_t = float(np.clip(new_t, min_val, max_val))
            chars_bounds[idx][1] = applied_t
            chars_bounds[idx + 1][0] = applied_t
            self.cursor_char_index = idx
        elif b_type == 'start' and 0 <= idx < len(chars_bounds):
            min_val = chars_bounds[idx - 1][1] if idx > 0 else dom_s
            max_val = chars_bounds[idx][1] - 0.01
            if min_val > max_val:
                min_val = max_val
            applied_t = float(np.clip(new_t, min_val, max_val))
            chars_bounds[idx][0] = applied_t
            self.cursor_char_index = idx
        elif b_type == 'end' and 0 <= idx < len(chars_bounds):
            min_val = chars_bounds[idx][0] + 0.01
            max_val = chars_bounds[idx + 1][0] if idx + 1 < len(chars_bounds) else dom_e
            if min_val > max_val:
                max_val = min_val
            applied_t = float(np.clip(new_t, min_val, max_val))
            chars_bounds[idx][1] = applied_t
            self.cursor_char_index = idx
        else:
            return False

        if chars_bounds:
            item['start'] = chars_bounds[0][0]
            item['end'] = chars_bounds[-1][1]
            self._sync_inner_splits_from_chars_bounds(item)

        item['is_manual_edited'] = True
        self.cursor_x = applied_t
        self._finalize_boundary_edit(f"{self._get_boundary_label(boundary)}: {applied_t:.3f}s")
        return True

    def _finalize_boundary_edit(self, status_msg=""):
        self._refresh_anomaly_layer()
        self.update_lines()
        if hasattr(self, '_highlight_selected_boundary'):
            self._highlight_selected_boundary()
        self.update_cursor_graphics()
        self.update_ui_times()
        if status_msg:
            self._set_a11y_status(status_msg)
        if self.app:
            self.app.mark_modified()
            panel = getattr(self.app, 'tree_panel', None) or getattr(self.app, 'project_panel', None)
            if panel:
                panel.update_item_icon(self.current_item_iid)
                if hasattr(panel, 'update_preview'):
                    panel.update_preview()

    def _set_a11y_status(self, message: str):
        self.a11y_status_text = message or ""
        if hasattr(self, '_update_playback_status'):
            self._update_playback_status()
        if self.app and hasattr(self.app, 'set_status') and message:
            try:
                self.app.set_status(message, color="#2563EB", icon_key="status_success")
            except Exception:
                pass

    def update_ui_times(self):
        item = self.current_item
        if not item:
            return
        if getattr(self, 'var_t_start', None) is not None:
            s_str = f"{item['start']:.3f}"
            self.var_t_start.set(s_str)
            if hasattr(self, 'entry_t_start'):
                self.entry_t_start._last_val = s_str
                self.entry_t_start._last_applied_val = s_str
        if getattr(self, 'var_t_end', None) is not None:
            e_str = f"{item['end']:.3f}"
            self.var_t_end.set(e_str)
            if hasattr(self, 'entry_t_end'):
                self.entry_t_end._last_val = e_str
                self.entry_t_end._last_applied_val = e_str
        self._refresh_boundary_selector()
        if self.on_time_changed:
            self.on_time_changed(item)

    def apply_manual_time(self):
        if self._is_app_loading() or not self.current_item:
            return
        try:
            item = self.current_item
            t1, t2 = float(self.var_t_start.get()), float(self.var_t_end.get())
            if not (np.isfinite(t1) and np.isfinite(t2)):
                raise ValueError("非有限数值")
            old_s, old_e = item['start'], item['end']

            # 若起止输入框未变化，但用户通过内部边界数值框修改了内界，则应用选中的内部边界
            if (
                abs(t1 - old_s) < 1e-4
                and abs(t2 - old_e) < 1e-4
                and self.selected_boundary is not None
                and self.selected_boundary[0] in ('inner', 'shared')
                and hasattr(self, 'var_boundary_time')
            ):
                b_val = float(self.var_boundary_time.get())
                if not np.isfinite(b_val):
                    raise ValueError("非有限数值")
                cur_b = self._get_boundary_time(self.selected_boundary)
                if cur_b is None or abs(b_val - cur_b) >= 1e-4:
                    self.apply_selected_boundary_time(b_val, self.selected_boundary)
                    return

            new_s, new_e = min(t1, t2), max(t1, t2)
            if new_e - new_s < 0.01:
                new_e = new_s + 0.01

            self._push_undo_state()
            chars_bounds = item.get('chars_bounds', [])
            if chars_bounds:
                # 单侧修改不按比例缩放内部其他音节边界
                only_start_changed = (
                    len(chars_bounds) > 1
                    and abs(new_e - old_e) < 1e-4
                    and abs(new_s - old_s) >= 1e-4
                    and new_s < chars_bounds[0][1] - 0.01
                )
                only_end_changed = (
                    len(chars_bounds) > 1
                    and abs(new_s - old_s) < 1e-4
                    and abs(new_e - old_e) >= 1e-4
                    and new_e > chars_bounds[-1][0] + 0.01
                )
                if only_start_changed:
                    chars_bounds[0][0] = new_s
                elif only_end_changed:
                    chars_bounds[-1][1] = new_e
                else:
                    ratio = (new_e - new_s) / (old_e - old_s) if old_e > old_s else 1.0
                    for i in range(len(chars_bounds)):
                        c_s, c_e = chars_bounds[i]
                        chars_bounds[i] = [
                            new_s + (c_s - old_s) * ratio,
                            new_s + (c_e - old_s) * ratio,
                        ]
                item['start'] = chars_bounds[0][0]
                item['end'] = chars_bounds[-1][1]
                self._sync_inner_splits_from_chars_bounds(item)
            else:
                item['start'] = new_s
                item['end'] = new_e
                item['inner_splits'] = []

            item['is_manual_edited'] = True
            panel = None
            if self.app:
                self.app.mark_modified()
                if hasattr(self.app, 'tree_panel') and self.app.tree_panel:
                    panel = self.app.tree_panel
                elif hasattr(self.app, 'project_panel') and self.app.project_panel:
                    panel = self.app.project_panel
            if panel:
                panel.update_item_icon(self.current_item_iid)

            self.plot_item_spectrogram()
            self.update_ui_times()
        except ValueError:
            messagebox.showerror("错误", "请输入有效的数字")

    def _show_context_menu(self, event):
        if getattr(self, '_suppress_next_context_menu', False):
            self._suppress_next_context_menu = False
            return
        if self.dragging is not None or getattr(self, 'erasing', False) or getattr(self, 'restoring_points', False):
            return

        from modules.ui_widgets import make_context_menu, post_context_menu

        menu = make_context_menu(self.canvas.get_tk_widget(), font_size=15)

        if not self.current_item:
            menu.add_command(label="暂无可操作条目", state="disabled")
        else:
            play_label = "停止播放" if self.is_playing else "播放 / 停止播放"
            menu.add_command(label=play_label, command=self.play_selected)
            menu.add_command(label="播放当前字", command=self.play_current_char)
            menu.add_command(label="播放整段", command=self.play_current_item)

            clear_state = "normal" if self.playback_selection is not None else "disabled"
            menu.add_command(label="清除播放选区", command=self._clear_playback_selection, state=clear_state)

            menu.add_separator()

            undo_state = "normal" if self.undo_stack else "disabled"
            menu.add_command(label="撤销上一步 (Ctrl+Z)", command=self.undo_last_action, state=undo_state)

            eraser_label = "退出橡皮擦并应用" if self.eraser_mode else "开启橡皮擦"
            menu.add_command(label=eraser_label, command=self.toggle_eraser_mode)
            menu.add_command(label="应用当前时间", command=self.apply_manual_time)
            menu.add_command(label="自动识别", command=self.apply_auto_detect)

            menu.add_separator()

            menu.add_command(label="导出当前数据...", command=self.on_export_callback)
            menu.add_command(label="导入工程...", command=self.on_import_project_clicked)
            menu.add_command(label="导出工程...", command=self.on_export_project_clicked)

        post_context_menu(menu, event)

