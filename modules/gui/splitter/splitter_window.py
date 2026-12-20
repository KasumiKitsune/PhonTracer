"""
VisualSplitter window class, user events, zoom, audio playback, and cut operations.
"""
import tkinter as tk
from tkinter import messagebox, ttk
import customtkinter as ctk
import numpy as np
try:
    import parselmouth
except ImportError:
    from modules import _parselmouth_fallback as parselmouth
    import sys as _sys
    _sys.modules.setdefault("parselmouth", parselmouth)
    _sys.modules.setdefault("parselmouth.praat", parselmouth.praat)
import sounddevice as sd
import platform
import time
from modules.ui_widgets import CTkReleaseButton, make_context_menu, post_context_menu
from modules.gui.canvas_controls import (
    is_text_input_focused,
    is_button_or_menu_focused,
    select_step_size,
    bind_shortcut_map,
    create_stepper_pair,
    create_zoom_pan_strip,
)
from modules.data_utils import split_into_syllables
from .canvas_minimap_mixin import CanvasMinimapMixin


class VisualSplitter(CanvasMinimapMixin, ctk.CTkToplevel):
    def __init__(self, master, snd, icons=None, callback=None, existing_items=None, vad_segments=None, word_items=None, **kwargs):
        super().__init__(master)
        self.title("PhonTracer语音学标注与声学分析系统 V1.0 - 段落编辑器")

        w, h = 950, 550
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        x = (sw - w) // 2
        y = (sh - h) // 2
        self.geometry(f"{w}x{h}+{x}+{y}")

        # VS-BUG-06: 移除 -topmost，使用 transient
        self.transient(master)

        self.snd = snd
        self.icons = icons or {}
        self.callback = callback
        self.wordlist = kwargs.get('wordlist', []) or []

        # 三种模式：
        # 'edit'   - 已有字表匹配结果，微调边界
        # 'review' - VAD 自动检测结果预览，可删除/试听/微调边界
        # 'cut'    - 手动添加切分线（无 VAD 预检测时的兜底）
        if existing_items:
            self.mode = 'edit'
            self.segments = []
            for source_seg in existing_items:
                seg = dict(source_seg)
                seg['inner_splits'] = list(source_seg.get('inner_splits', []))
                seg['_user_modified'] = False
                self.segments.append(seg)
            for i, seg in enumerate(self.segments):
                seg['orig_start'] = seg['start']
                seg['orig_end'] = seg['end']
                seg['orig_inner_splits'] = list(seg.get('inner_splits', []))
                self._cache_seg_splits_by_count(seg)
            source_words = word_items if word_items is not None else existing_items
            self.original_words = [
                {'id': s['id'], 'label': s['label']}
                for s in source_words
                if s.get('id') is not None
            ]
        elif vad_segments:
            self.mode = 'review'
            self.segments = [{'start': s, 'end': e, 'label': f'#{i+1}'} for i, (s, e) in enumerate(vad_segments)]
        else:
            self.mode = 'cut'
            self.segments = []

        self.cuts = []
        self.deleted_indices = set()
        self.selected_seg_idx = 0 if self.segments else None
        self.selected_bound = ('start', None)  # ('start', None) | ('end', None) | ('inner', idx)
        self._bound_options = []
        self.fine_nudge_mode = False
        self.keyboard_cursor_t = 0.0

        self.px_per_sec = 100
        self.duration = self.snd.get_total_duration()
        if self.duration > 0:
            self.keyboard_cursor_t = min(self.duration / 2.0, self.duration)
        self.dragging = None  # {'seg_idx': int, 'bound': 'start'|'end'|'inner', 'inner_idx': int}
        self.creating_seg = None
        self.play_rects = []
        self.delete_rects = []

        # 撤销/重做栈 (VS-UX-02)
        self.undo_stack = []
        self.redo_stack = []

        # 播放状态追踪 (VS-UX-05, VS-BUG-06)
        self.is_playing = False
        self._play_cursor_timer = None
        self._zoom_timer = None
        self._configure_timer = None
        self._last_canvas_size = None
        self._hovered_line_tag = None

        self.setup_ui()
        self.init_data()
        self.update_dynamic_labels()
        self._refresh_boundary_selector()
        self._update_a11y_status()

        # 延迟一下等待窗口布局完成后计算自适应缩放与全局缩略图
        self.after(100, self.auto_fit_scale)

        # VS-BUG-06: 绑定关闭协议并激活窗口
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.lift()
        self.focus_force()


    def auto_fit_scale(self):
        cw = self.canvas.winfo_width()
        if cw > 100:
            fit_scale = cw / self.duration
            min_px_per_sec = 20
            if self.segments:
                total_seg_time = sum([s['end'] - s['start'] for s in self.segments])
                avg_seg_dur = total_seg_time / len(self.segments) if len(self.segments) > 0 else 0.5
                if avg_seg_dur < 0.1:
                    avg_seg_dur = 0.1
                min_px_per_sec = 100 / avg_seg_dur

            self.px_per_sec = max(min_px_per_sec, fit_scale)
            self.px_per_sec = round(self.px_per_sec / 25) * 25
            self.px_per_sec = max(25, min(2000, self.px_per_sec))

            self.zoom_slider.set(self.px_per_sec)
            self.update_zoom_label()

        self.render_canvas()
        self.render_minimap()

    def update_zoom_label(self):
        if hasattr(self, 'lbl_zoom'):
            self.lbl_zoom.configure(text=f"缩放: {int(self.px_per_sec)}")

    def setup_ui(self):
        self.configure(fg_color=("#FFFFFF", "#1A1D24"))

        # 1. 窗口最顶部品牌蓝装饰条 (VS-UX-08)
        top_accent = ctk.CTkFrame(self, height=4, fg_color="#2563EB", corner_radius=0)
        top_accent.pack(side=tk.TOP, fill=tk.X)

        # 2. 顶部说明与撤销重做栏
        info_frame = ctk.CTkFrame(self, height=45, fg_color=("#F9FAFB", "#161A22"), corner_radius=0)
        info_frame.pack(side=tk.TOP, fill=tk.X)

        if self.mode == 'cut':
            msg = "操作说明：【左键】添加切分线，【右键】删除最近线，【滚轮】滚动，【Ctrl+滚轮】缩放波形。"
        elif self.mode == 'review':
            msg = "VAD 自动检测完成。【右键】菜单操作，左键空白【拖拽拉框建段】，点击胶囊【试听】，拖拽红线【微调边界】。"
        else:
            msg = "【右键】菜单操作。可拖动【蓝线】微调单字边界，左键空白【拖拽拉框建段】。空格试听，方向键选段。"

        ctk.CTkLabel(info_frame, text=msg, font=("Microsoft YaHei", 12), text_color=("#1F2937", "#E5E7EB")).pack(side=tk.LEFT, padx=20, pady=10)

        # VS-UX-02: 撤销 / 重做工具栏按钮
        self.btn_redo = CTkReleaseButton(info_frame, text="重做",
                                         corner_radius=14, height=28, width=64,
                                         fg_color=("#EEF2FF", "#312E81"),
                                         hover_color=("#E0E7FF", "#3730A3"),
                                         text_color=("#4338CA", "#C7D2FE"),
                                         text_color_disabled=("#94A3B8", "#64748B"),
                                         font=("Microsoft YaHei", 12, "bold"),
                                         command=self.redo)
        self.btn_redo.pack(side=tk.RIGHT, padx=(4, 20), pady=8)

        self.btn_undo = CTkReleaseButton(info_frame, text="撤销",
                                         corner_radius=14, height=28, width=64,
                                         fg_color=("#EEF2FF", "#312E81"),
                                         hover_color=("#E0E7FF", "#3730A3"),
                                         text_color=("#4338CA", "#C7D2FE"),
                                         text_color_disabled=("#94A3B8", "#64748B"),
                                         font=("Microsoft YaHei", 12, "bold"),
                                         command=self.undo)
        self.btn_undo.pack(side=tk.RIGHT, padx=4, pady=8)
        self._update_undo_redo_buttons()

        # 2b. 键盘与单点辅助编辑工具条 (按钮高度 >= 28px)
        self.edit_bar = ctk.CTkFrame(self, height=40, fg_color=("#F1F5F9", "#1E293B"), corner_radius=0)
        self.edit_bar.pack(side=tk.TOP, fill=tk.X)

        if self.mode in ('edit', 'review'):
            self.var_selected_bound = ctk.StringVar(value="起点")
            self.bound_selector = ctk.CTkOptionMenu(
                self.edit_bar,
                variable=self.var_selected_bound,
                values=["起点", "终点"],
                command=self._on_bound_selector_change,
                width=92,
                height=28,
                corner_radius=12,
                fg_color=("#E5E7EB", "#334155"),
                button_color=("#CBD5E1", "#475569"),
                button_hover_color=("#94A3B8", "#64748B"),
                text_color=("#1F2937", "#F1F5F9"),
            )
            self.bound_selector.pack(side=tk.LEFT, padx=(16, 4), pady=5)

            self.btn_nudge_left, self.btn_nudge_right = create_stepper_pair(
                self.edit_bar,
                on_dec=lambda: self.nudge_selected_boundary(-1),
                on_inc=lambda: self.nudge_selected_boundary(1),
                dec_text="◀",
                inc_text="▶",
                button_height=28,
                button_width=32,
                padx=2,
                pady=5,
            )

            self.btn_nudge_step = CTkReleaseButton(
                self.edit_bar,
                text="10ms",
                command=self.toggle_nudge_step_mode,
                corner_radius=12,
                height=28,
                width=52,
                fg_color=("#E5E7EB", "#334155"),
                hover_color=("#D1D5DB", "#475569"),
                text_color=("#1F2937", "#F1F5F9"),
            )
            self.btn_nudge_step.pack(side=tk.LEFT, padx=3, pady=5)

            self.btn_insert_seg = CTkReleaseButton(
                self.edit_bar,
                text="＋插段",
                command=self.insert_segment_at_cursor,
                corner_radius=12,
                height=28,
                width=68,
                fg_color=("#DCFCE7", "#14532D"),
                hover_color=("#BBF7D0", "#166534"),
                text_color=("#166534", "#BBF7D0"),
            )
            self.btn_insert_seg.pack(side=tk.LEFT, padx=(8, 3), pady=5)

            self.btn_toggle_delete_seg = CTkReleaseButton(
                self.edit_bar,
                text="删/复段",
                command=self.toggle_delete_selected_segment,
                corner_radius=12,
                height=28,
                width=72,
                fg_color=("#FEE2E2", "#7F1D1D"),
                hover_color=("#FECACA", "#991B1B"),
                text_color=("#DC2626", "#FCA5A5"),
            )
            self.btn_toggle_delete_seg.pack(side=tk.LEFT, padx=3, pady=5)
        else:
            self.btn_cut_left, self.btn_cut_right = create_stepper_pair(
                self.edit_bar,
                on_dec=lambda: self.step_cut_cursor(-1),
                on_inc=lambda: self.step_cut_cursor(1),
                dec_text="◀",
                inc_text="▶",
                button_height=28,
                button_width=32,
                padx=2,
                pady=5,
            )
            self.btn_nudge_step = CTkReleaseButton(
                self.edit_bar,
                text="50ms",
                command=self.toggle_nudge_step_mode,
                corner_radius=12,
                height=28,
                width=52,
                fg_color=("#E5E7EB", "#334155"),
                hover_color=("#D1D5DB", "#475569"),
                text_color=("#1F2937", "#F1F5F9"),
            )
            self.btn_nudge_step.pack(side=tk.LEFT, padx=3, pady=5)

            self.btn_add_cut = CTkReleaseButton(
                self.edit_bar,
                text="＋切分点",
                command=self.add_cut_at_cursor,
                corner_radius=12,
                height=28,
                width=78,
                fg_color=("#DCFCE7", "#14532D"),
                hover_color=("#BBF7D0", "#166534"),
                text_color=("#166534", "#BBF7D0"),
            )
            self.btn_add_cut.pack(side=tk.LEFT, padx=(8, 3), pady=5)

            self.btn_remove_cut = CTkReleaseButton(
                self.edit_bar,
                text="－删切分",
                command=self.remove_nearest_cut_at_cursor,
                corner_radius=12,
                height=28,
                width=78,
                fg_color=("#FEE2E2", "#7F1D1D"),
                hover_color=("#FECACA", "#991B1B"),
                text_color=("#DC2626", "#FCA5A5"),
            )
            self.btn_remove_cut.pack(side=tk.LEFT, padx=3, pady=5)

        self.lbl_a11y_status = ctk.CTkLabel(
            self.edit_bar,
            text="",
            font=("Consolas", 11),
            text_color=("#334155", "#CBD5E1"),
        )
        self.lbl_a11y_status.pack(side=tk.RIGHT, padx=(8, 16), pady=5)

        # 3. 底部控制栏
        bottom_frame = ctk.CTkFrame(self, height=70, fg_color=("#FFFFFF", "#1A1D24"), corner_radius=0)
        bottom_frame.pack(side=tk.BOTTOM, fill=tk.X)

        if self.mode == 'cut':
            CTkReleaseButton(bottom_frame, text="清空所有点", image=self.icons.get("cut"), compound="left",
                             fg_color=("#FEE2E2", "#7F1D1D"), hover_color=("#FECACA", "#991B1B"), text_color=("#DC2626", "#FCA5A5"),
                             corner_radius=8, height=36,
                             command=self.clear_cuts).pack(side=tk.LEFT, padx=20, pady=15)

        # 缩放与平移控制放在底部左侧 (单点按钮 + 滑块)
        zoom_frame = ctk.CTkFrame(bottom_frame, fg_color="transparent")
        zoom_frame.pack(side=tk.LEFT, padx=16, pady=15)
        self.lbl_zoom = ctk.CTkLabel(zoom_frame, text=f"缩放: {int(self.px_per_sec)}", font=("Microsoft YaHei", 13), text_color=("#4B5563", "#9CA3AF"))
        self.lbl_zoom.pack(side=tk.LEFT, padx=(0, 6))

        zoom_strip = create_zoom_pan_strip(
            zoom_frame,
            on_pan_left=lambda: self.pan_viewport(-1),
            on_zoom_out=lambda: self.zoom_by_step(-1),
            on_zoom_reset=self.auto_fit_scale,
            on_zoom_in=lambda: self.zoom_by_step(1),
            on_pan_right=lambda: self.pan_viewport(1),
            button_height=28,
            reset_text="适应",
            pack_side=tk.LEFT,
            pack_padx=(0, 6),
            pack_pady=0,
        )
        self.btn_pan_left = zoom_strip["btn_pan_left"]
        self.btn_zoom_out = zoom_strip["btn_zoom_out"]
        self.btn_zoom_reset = zoom_strip["btn_zoom_reset"]
        self.btn_zoom_in = zoom_strip["btn_zoom_in"]
        self.btn_pan_right = zoom_strip["btn_pan_right"]

        self.zoom_slider = ctk.CTkSlider(zoom_frame, from_=25, to=2000, number_of_steps=79, width=140, command=self.on_zoom_change, button_color=("#3B82F6", "#2563EB"), progress_color=("#93C5FD", "#1D4ED8"))
        self.zoom_slider.set(self.px_per_sec)
        self.zoom_slider.pack(side=tk.LEFT, padx=4)

        # VS-UX-08: 先将“确认并应用”按钮 pack(side=tk.RIGHT, padx=20, pady=15)
        btn_confirm = CTkReleaseButton(bottom_frame, text="确认并应用",
                                       fg_color=("#10B981", "#059669"),
                                       hover_color=("#059669", "#047857"),
                                       text_color="#FFFFFF",
                                       corner_radius=18, height=36, width=116,
                                       font=("Microsoft YaHei", 13, "bold"),
                                       command=self.confirm)
        btn_confirm.pack(side=tk.RIGHT, padx=20, pady=15)

        # 然后再把 self.lbl_count pack(side=tk.RIGHT, padx=(0, 12)) 放在其左侧
        if self.mode == 'cut':
            self.lbl_count = ctk.CTkLabel(bottom_frame, text="当前切分点：0", font=("Microsoft YaHei", 13, "bold"), text_color=("#4B5563", "#9CA3AF"))
            self.lbl_count.pack(side=tk.RIGHT, padx=(0, 12))
        elif self.mode in ('review', 'edit'):
            self.lbl_count = ctk.CTkLabel(bottom_frame, text="", font=("Microsoft YaHei", 13, "bold"), text_color=("#4B5563", "#9CA3AF"))
            self.lbl_count.pack(side=tk.RIGHT, padx=(0, 12))
            self.update_review_count()

        # 4. 中间主绘图容器 (内含 Minimap + 分割线 + 主 Canvas + 滚动条)
        self.main_frame = ctk.CTkFrame(self, fg_color=("#FFFFFF", "#1A1D24"), corner_radius=12, border_width=1, border_color=("#E5E7EB", "#374151"))
        self.main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=(15, 10))

        is_dark = (ctk.get_appearance_mode() == "Dark")

        # VS-UX-05: 顶部 36px 全局缩略图 Minimap Canvas
        self.minimap_canvas = tk.Canvas(self.main_frame, height=36, bg="#1E293B" if is_dark else "#F8FAFC", highlightthickness=0)
        self.minimap_canvas.pack(side=tk.TOP, fill=tk.X, padx=2, pady=(2, 0))
        self.minimap_sep = ctk.CTkFrame(self.main_frame, height=1, fg_color=("#E2E8F0", "#334155"))
        self.minimap_sep.pack(side=tk.TOP, fill=tk.X, padx=2)

        self.minimap_canvas.bind("<Button-1>", self.on_minimap_click)
        self.minimap_canvas.bind("<B1-Motion>", self.on_minimap_click)

        # 主波形画布与滚动条
        self.scrollbar = ctk.CTkScrollbar(self.main_frame, orientation="horizontal", command=self._on_scroll)
        self.canvas = tk.Canvas(self.main_frame, bg="#1A1D24" if is_dark else "#FFFFFF", highlightthickness=0)
        self.canvas.configure(xscrollcommand=self._on_canvas_xscroll)
        # VS-BUG-05: 高精度平滑滚动步长
        self.canvas.configure(xscrollincrement=20)

        self.scrollbar.pack(side=tk.BOTTOM, fill=tk.X, padx=2, pady=2)
        self.canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=2, pady=2)

        # 鼠标与按键事件绑定
        self.canvas.bind("<Button-1>", self.on_click)
        self.canvas.bind("<B1-Motion>", self.on_motion)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.canvas.bind("<Motion>", self.on_hover)
        self.canvas.bind("<Leave>", self.on_leave)

        if self.mode in ('cut', 'review', 'edit'):
            self.canvas.bind("<Button-3>", self.on_right_click)
            self.canvas.bind("<Button-2>", self.on_right_click)

        # VS-BUG-05: 跨平台与触摸板滚轮绑定
        self.canvas.bind("<MouseWheel>", self.on_mousewheel)
        self.canvas.bind("<Shift-MouseWheel>", self.on_mousewheel)
        self.canvas.bind("<Button-4>", self.on_mousewheel)
        self.canvas.bind("<Button-5>", self.on_mousewheel)
        self.canvas.bind("<Control-MouseWheel>", self.on_ctrl_mousewheel)
        if platform.system() == 'Darwin':
            self.canvas.bind("<Command-MouseWheel>", self.on_ctrl_mousewheel)

        # VS-BUG-07: Configure 防抖绑定
        self.canvas.bind("<Configure>", self.on_canvas_configure)

        # VS-UX-02 & VS-UX-05 + 键盘无障碍快捷键绑定
        self._bind_keyboard_shortcuts()

    def _is_text_input_focused(self, event=None):
        return is_text_input_focused(self, event)

    def _bind_keyboard_shortcuts(self):
        def _on_insert(event=None):
            if self.mode == 'cut':
                self.add_cut_at_cursor()
            else:
                self.insert_segment_at_cursor()
            return "break"

        def _on_delete(event=None):
            if self.mode == 'cut':
                self.remove_nearest_cut_at_cursor()
            else:
                self.toggle_delete_selected_segment()
            return "break"

        def _on_return(event=None):
            if is_button_or_menu_focused(self, event):
                return None
            if self.mode == 'cut':
                self.add_cut_at_cursor()
                return "break"
            return None

        bindings = [
            ("<Control-z>", self.undo),
            ("<Control-Z>", self.undo),
            ("<Control-y>", self.redo),
            ("<Control-Y>", self.redo),
            ("<space>", self.on_key_space),
            ("<Left>", self.on_key_prev),
            ("<Right>", self.on_key_next),
            ("<Control-plus>", lambda e: self.zoom_by_step(1)),
            ("<Control-equal>", lambda e: self.zoom_by_step(1)),
            ("<Control-KP_Add>", lambda e: self.zoom_by_step(1)),
            ("<Control-minus>", lambda e: self.zoom_by_step(-1)),
            ("<Control-KP_Subtract>", lambda e: self.zoom_by_step(-1)),
            ("<Control-0>", lambda e: self.auto_fit_scale()),
            ("<Control-KP_0>", lambda e: self.auto_fit_scale()),
            ("<Control-Left>", lambda e: self.pan_viewport(-1)),
            ("<Control-Right>", lambda e: self.pan_viewport(1)),
            ("<bracketleft>", lambda e: self.cycle_selected_boundary(-1)),
            ("<bracketright>", lambda e: self.cycle_selected_boundary(1)),
            ("<Alt-Left>", lambda e: self.nudge_selected_boundary(-1, event=e)),
            ("<Alt-Right>", lambda e: self.nudge_selected_boundary(1, event=e)),
            ("<Shift-Alt-Left>", lambda e: self.nudge_selected_boundary(-1, fine=True)),
            ("<Shift-Alt-Right>", lambda e: self.nudge_selected_boundary(1, fine=True)),
            ("<Insert>", _on_insert),
            ("<Control-i>", _on_insert),
            ("<Control-I>", _on_insert),
            ("<Delete>", _on_delete),
            ("<BackSpace>", _on_delete),
            ("<Return>", _on_return),
        ]
        bind_shortcut_map(self, bindings, focus_guard=self._is_text_input_focused)

    def zoom_by_step(self, direction):
        old_zoom = self.px_per_sec
        factor = 1.25 if direction > 0 else 0.8
        new_zoom = round((old_zoom * factor) / 25) * 25
        if new_zoom == old_zoom:
            new_zoom = old_zoom + (25 if direction > 0 else -25)
        new_zoom = max(25, min(2000, new_zoom))
        if new_zoom == old_zoom:
            return False

        viewport_w = max(1, self.canvas.winfo_width())
        center_canvas_x = self.canvas.canvasx(0) + viewport_w / 2.0
        time_at_center = center_canvas_x / old_zoom
        self.zoom_target = {'time': time_at_center, 'widget_x': viewport_w / 2.0}
        self.px_per_sec = new_zoom
        if hasattr(self, 'zoom_slider'):
            self.zoom_slider.set(new_zoom)
        self.update_zoom_label()
        self.render_canvas()
        self._update_a11y_status(f"缩放: {int(self.px_per_sec)} px/s")
        return True

    def pan_viewport(self, direction, units=5):
        steps = abs(int(units)) * (1 if direction >= 0 else -1)
        self.canvas.xview_scroll(steps, "units")
        self.update_minimap_viewport()
        self._update_a11y_status()
        return True

    def toggle_nudge_step_mode(self):
        self.fine_nudge_mode = not getattr(self, 'fine_nudge_mode', False)
        if hasattr(self, 'btn_nudge_step') and self.btn_nudge_step:
            if self.mode == 'cut':
                lbl = "10ms" if self.fine_nudge_mode else "50ms"
            else:
                lbl = "2ms" if self.fine_nudge_mode else "10ms"
            if self.fine_nudge_mode:
                self.btn_nudge_step.configure(
                    text=lbl,
                    fg_color=("#DBEAFE", "#1E3A8A"),
                    hover_color=("#BFDBFE", "#1D4ED8"),
                    text_color=("#1D4ED8", "#DBEAFE"),
                )
            else:
                self.btn_nudge_step.configure(
                    text=lbl,
                    fg_color=("#E5E7EB", "#334155"),
                    hover_color=("#D1D5DB", "#475569"),
                    text_color=("#1F2937", "#F1F5F9"),
                )
        self._update_a11y_status()

    def _get_bound_options_for_selected_seg(self):
        idx = self.selected_seg_idx
        if idx is None or not (0 <= idx < len(self.segments)) or idx in self.deleted_indices:
            return []
        seg = self.segments[idx]
        opts = [("起点", ('start', None))]
        for s_idx in range(len(seg.get('inner_splits', []))):
            opts.append((f"内界 {s_idx + 1}", ('inner', s_idx)))
        opts.append(("终点", ('end', None)))
        return opts

    def _refresh_boundary_selector(self):
        if self.mode not in ('edit', 'review') or not hasattr(self, 'bound_selector'):
            return
        opts = self._get_bound_options_for_selected_seg()
        self._bound_options = opts
        if not opts:
            self.bound_selector.configure(values=["无区段"])
            self.var_selected_bound.set("无区段")
            return
        valid = [b for _, b in opts]
        if self.selected_bound not in valid:
            self.selected_bound = valid[0]
        labels = [lbl for lbl, _ in opts]
        self.bound_selector.configure(values=labels)
        for lbl, b in opts:
            if b == self.selected_bound:
                self.var_selected_bound.set(lbl)
                break

    def _on_bound_selector_change(self, choice):
        for lbl, b in getattr(self, '_bound_options', []):
            if lbl == choice:
                self.selected_bound = b
                self.render_canvas()
                self._update_a11y_status()
                return

    def _ensure_selected_segment(self):
        valid = [i for i in range(len(self.segments)) if i not in self.deleted_indices]
        if not valid:
            return None
        if self.selected_seg_idx not in valid:
            self.selected_seg_idx = valid[0]
        return self.selected_seg_idx

    def cycle_selected_boundary(self, direction=1):
        if self.mode == 'cut':
            return self.step_cut_cursor(direction)
        if self._ensure_selected_segment() is None:
            return None
        opts = self._get_bound_options_for_selected_seg()
        self._bound_options = opts
        valid = [b for _, b in opts]
        if not valid:
            return None
        if self.selected_bound in valid:
            cur_i = valid.index(self.selected_bound)
            next_i = (cur_i + (1 if direction >= 0 else -1)) % len(valid)
        else:
            next_i = 0
        self.selected_bound = valid[next_i]
        self._refresh_boundary_selector()
        self.render_canvas()
        self._update_a11y_status()
        return self.selected_bound

    def nudge_selected_boundary(self, direction, event=None, fine=False):
        if self.mode == 'cut':
            return self.step_cut_cursor(direction, event=event, fine=fine)
        idx = self._ensure_selected_segment()
        if idx is None:
            return False
        seg = self.segments[idx]
        self._refresh_boundary_selector()
        bound_type, inner_idx = self.selected_bound

        step = select_step_size(
            event, coarse=0.010, fine=0.002, fine_mode=(fine or getattr(self, 'fine_nudge_mode', False))
        )
        delta = step if direction >= 0 else -step

        self._cache_seg_splits_by_count(seg)
        self._push_undo_snapshot()
        prev_end, next_start = self._get_adjacent_valid_bounds(idx)
        splits = seg.get('inner_splits', [])
        n_splits = len(splits)
        seg['_user_modified'] = True

        if bound_type == 'start':
            lower_limit = (prev_end + 0.01) if prev_end > 0 else 0.0
            upper_limit = seg['end'] - (0.02 * (n_splits + 1))
            seg['start'] = max(lower_limit, min(upper_limit, seg['start'] + delta))
            if n_splits > 0:
                dur = seg['end'] - seg['start']
                ratios = seg.get('_splits_by_count', {}).get(n_splits + 1)
                if ratios and len(ratios) == n_splits:
                    seg['inner_splits'] = [seg['start'] + dur * r for r in ratios]
                else:
                    seg['inner_splits'] = [seg['start'] + dur * (j + 1) / (n_splits + 1) for j in range(n_splits)]
        elif bound_type == 'end':
            lower_limit = max((prev_end + 0.01) if prev_end > 0 else 0.0, seg['start'] + (0.02 * (n_splits + 1)))
            upper_limit = (next_start - 0.01) if next_start < self.duration else self.duration
            seg['end'] = max(lower_limit, min(upper_limit, seg['end'] + delta))
            if n_splits > 0:
                dur = seg['end'] - seg['start']
                ratios = seg.get('_splits_by_count', {}).get(n_splits + 1)
                if ratios and len(ratios) == n_splits:
                    seg['inner_splits'] = [seg['start'] + dur * r for r in ratios]
                else:
                    seg['inner_splits'] = [seg['start'] + dur * (j + 1) / (n_splits + 1) for j in range(n_splits)]
        elif bound_type == 'inner' and inner_idx is not None and 0 <= inner_idx < len(splits):
            min_limit = seg['start'] if inner_idx == 0 else splits[inner_idx - 1]
            max_limit = seg['end'] if inner_idx == len(splits) - 1 else splits[inner_idx + 1]
            splits[inner_idx] = max(min_limit + 0.01, min(max_limit - 0.01, splits[inner_idx] + delta))
            self._cache_seg_splits_by_count(seg)

        self.update_dynamic_labels()
        self._refresh_boundary_selector()
        self.render_canvas()
        self.render_minimap()
        self._update_a11y_status()
        return True

    def _get_cursor_or_playhead_time(self):
        if self.is_playing and hasattr(self, 'play_start_t') and hasattr(self, 'play_start_wall'):
            return max(0.0, min(self.duration, self.play_start_t + (time.perf_counter() - self.play_start_wall)))
        if self.mode == 'cut':
            return max(0.0, min(self.duration, float(getattr(self, 'keyboard_cursor_t', 0.0))))
        viewport_w = max(1, self.canvas.winfo_width())
        center_t = (self.canvas.canvasx(0) + viewport_w / 2.0) / max(1.0, self.px_per_sec)
        return max(0.0, min(self.duration, center_t))

    def insert_segment_at_cursor(self, target_time=None):
        """Insert a new segment at the playhead/cursor or nearest available blank gap."""
        if self.mode not in ('edit', 'review'):
            return False
        t_ref = self._get_cursor_or_playhead_time() if target_time is None else float(target_time)
        gap = self._find_blank_gap_bounds(t_ref)
        if gap is None or (gap[1] - gap[0]) < 0.05:
            # Find nearest valid blank gap >= 0.05s
            active = sorted(
                [(s['start'], s['end']) for i, s in enumerate(self.segments) if i not in self.deleted_indices],
                key=lambda x: x[0],
            )
            gaps = []
            prev = 0.0
            for s_t, e_t in active:
                if s_t - prev >= 0.05:
                    gaps.append((prev, s_t))
                prev = max(prev, e_t)
            if self.duration - prev >= 0.05:
                gaps.append((prev, self.duration))
            if not gaps:
                self._update_a11y_status("无可用空白间隙可插段")
                return False
            gap = min(gaps, key=lambda g: abs(((g[0] + g[1]) / 2.0) - t_ref))
            t_ref = (gap[0] + gap[1]) / 2.0

        gap_s, gap_e = gap
        s = max(gap_s + 0.01, t_ref - 0.25)
        e = min(gap_e - 0.01, t_ref + 0.25)
        if e - s < 0.04:
            s = gap_s + 0.005
            e = gap_e - 0.005
        self._push_undo_snapshot()
        self.add_segment_at(s, e)
        self._refresh_boundary_selector()
        self._update_a11y_status(f"已插入区段: {s:.3f}s - {e:.3f}s")
        return True

    def toggle_delete_selected_segment(self):
        if self.mode not in ('edit', 'review'):
            return False
        if self.selected_seg_idx is None or not (0 <= self.selected_seg_idx < len(self.segments)):
            if not self.segments:
                return False
            self.selected_seg_idx = 0
        idx = self.selected_seg_idx
        self.toggle_delete_segment(idx)
        self._refresh_boundary_selector()
        state_str = "已删除" if idx in self.deleted_indices else "已恢复"
        self._update_a11y_status(f"区段 #{idx + 1} {state_str}")
        return True

    def step_cut_cursor(self, direction, event=None, fine=False):
        step = select_step_size(
            event, coarse=0.050, fine=0.010, fine_mode=(fine or getattr(self, 'fine_nudge_mode', False))
        )
        cur = float(getattr(self, 'keyboard_cursor_t', 0.0))
        self.keyboard_cursor_t = max(0.0, min(self.duration, cur + (step if direction >= 0 else -step)))
        self.render_canvas()
        self._update_a11y_status()
        return self.keyboard_cursor_t

    def add_cut_at_cursor(self, time_sec=None):
        if self.mode != 'cut':
            return False
        t = self._get_cursor_or_playhead_time() if time_sec is None else float(time_sec)
        t = max(0.0, min(self.duration, t))
        if any(abs(c - t) < 0.005 for c in self.cuts):
            return False
        self._push_undo_snapshot()
        self.cuts.append(t)
        self.cuts.sort()
        self.keyboard_cursor_t = t
        self.render_canvas()
        if hasattr(self, 'lbl_count'):
            self.lbl_count.configure(text=f"当前切分点：{len(self.cuts)}")
        self._update_a11y_status(f"已添加切分点: {t:.3f}s")
        return True

    def remove_nearest_cut_at_cursor(self, time_sec=None):
        if self.mode != 'cut' or not self.cuts:
            return False
        t = self._get_cursor_or_playhead_time() if time_sec is None else float(time_sec)
        closest_idx = int(np.argmin([abs(c - t) for c in self.cuts]))
        removed_t = self.cuts[closest_idx]
        self._push_undo_snapshot()
        self.cuts.pop(closest_idx)
        self.render_canvas()
        if hasattr(self, 'lbl_count'):
            self.lbl_count.configure(text=f"当前切分点：{len(self.cuts)}")
        self._update_a11y_status(f"已删除切分点: {removed_t:.3f}s")
        return True

    def _update_a11y_status(self, override_text=None):
        if not hasattr(self, 'lbl_a11y_status'):
            return
        if override_text:
            self.lbl_a11y_status.configure(text=override_text)
            return
        if self.mode == 'cut':
            self.lbl_a11y_status.configure(
                text=f"游标: {getattr(self, 'keyboard_cursor_t', 0.0):.3f}s | 切分点: {len(self.cuts)}"
            )
            return
        idx = self.selected_seg_idx
        if idx is None or not (0 <= idx < len(self.segments)):
            self.lbl_a11y_status.configure(text="未选中区段")
            return
        seg = self.segments[idx]
        lbl = seg.get('dyn_label', seg.get('label', f'#{idx + 1}'))
        b_type, inner_idx = getattr(self, 'selected_bound', ('start', None))
        if b_type == 'start':
            b_txt = f"起点 {seg['start']:.3f}s"
        elif b_type == 'end':
            b_txt = f"终点 {seg['end']:.3f}s"
        elif b_type == 'inner' and inner_idx is not None and inner_idx < len(seg.get('inner_splits', [])):
            b_txt = f"内界{inner_idx + 1} {seg['inner_splits'][inner_idx]:.3f}s"
        else:
            b_txt = f"{seg['start']:.3f}s - {seg['end']:.3f}s"
        self.lbl_a11y_status.configure(text=f"区段[{lbl}] | {b_txt}")

    def _on_scroll(self, *args):
        self.canvas.xview(*args)
        self.update_minimap_viewport()

    def _on_canvas_xscroll(self, low, high):
        self.scrollbar.set(low, high)
        self.update_minimap_viewport()

    def init_data(self):
        # VS-BUG-07: 保留全分辨率原始波形与采样率，用于极值包络分箱
        self.full_values = self.snd.values[0]
        self.sr = self.snd.sampling_frequency
        # 兼容保留 envelope_data 属性以防外部读取
        target_sr = 2000
        step = max(1, int(self.sr / target_sr))
        self.envelope_data = self.full_values[::step]

    def on_canvas_configure(self, event):
        # VS-BUG-07: 仅在尺寸真正改变时防抖 30ms 触发重绘
        cur_size = (event.width, event.height)
        if cur_size != self._last_canvas_size:
            self._last_canvas_size = cur_size
            if self._configure_timer is not None:
                self.after_cancel(self._configure_timer)
            self._configure_timer = self.after(30, self._on_configure_timer_fire)

    def _on_configure_timer_fire(self):
        self._configure_timer = None
        self.render_canvas()
        self.render_minimap()

    def on_zoom_change(self, val):
        old_zoom = self.px_per_sec
        new_zoom = round(float(val) / 25) * 25
        if new_zoom == old_zoom:
            return

        # VS-BUG-01: 50ms 节流期视口防跳动：如果上一次缩放尚未完成渲染，直接保留已有 zoom_target！
        if getattr(self, '_zoom_timer', None) is not None and getattr(self, 'zoom_target', None) is not None:
            pass
        else:
            viewport_width = self.canvas.winfo_width()
            center_canvas_x = self.canvas.canvasx(0) + viewport_width / 2
            time_at_center = center_canvas_x / old_zoom
            self.zoom_target = {
                'time': time_at_center,
                'widget_x': viewport_width / 2
            }

        self.px_per_sec = new_zoom
        self.update_zoom_label()
        if self._zoom_timer is not None:
            self.after_cancel(self._zoom_timer)
        self._zoom_timer = self.after(50, self._on_zoom_timer_fire)

    def _on_zoom_timer_fire(self):
        self._zoom_timer = None
        self.render_canvas()

    def on_mousewheel(self, event):
        # VS-BUG-05: 兼容 Button-4 / Button-5 与各种鼠标/触摸板 delta
        if hasattr(event, 'num') and event.num in (4, 5):
            steps = -3 if event.num == 4 else 3
        else:
            delta = event.delta
            if platform.system() == 'Darwin':
                steps = int(-delta)
            elif abs(delta) >= 120:
                steps = int(-delta / 120) * 3
            elif 0 < abs(delta) < 120:
                steps = -1 if delta > 0 else 1
            else:
                steps = 0
        self.canvas.xview_scroll(steps, "units")
        self.update_minimap_viewport()

    def on_ctrl_mousewheel(self, event):
        delta = event.delta if platform.system() == 'Darwin' else event.delta / 120
        old_zoom = self.px_per_sec
        new_zoom = old_zoom * (1.2 if delta > 0 else 0.8)
        new_zoom = max(25, min(2000, round(new_zoom / 25) * 25))
        if new_zoom == old_zoom:
            return

        canvas_x = self.canvas.canvasx(event.x)
        time_at_mouse = canvas_x / old_zoom

        self.zoom_target = {
            'time': time_at_mouse,
            'widget_x': event.x
        }

        self.px_per_sec = new_zoom
        self.zoom_slider.set(new_zoom)
        self.update_zoom_label()
        self.render_canvas()

    # --- Phase 1 缓存与内部分割比例算法 (完整保留) ---
    def _cache_seg_splits_by_count(self, seg):
        splits = seg.get('inner_splits', [])
        if not splits:
            return
        start = seg.get('start', 0.0)
        end = seg.get('end', 0.0)
        dur = end - start
        if dur <= 0:
            return
        ratios = [(s - start) / dur for s in splits if start < s < end]
        if len(ratios) == len(splits):
            n_syls = len(splits) + 1
            seg.setdefault('_splits_by_count', {})[n_syls] = ratios

    def _apply_syl_splits_with_cache(self, seg, n_syls):
        self._cache_seg_splits_by_count(seg)
        if n_syls > 1:
            target_splits = n_syls - 1
            splits = seg.get('inner_splits', [])
            if len(splits) != target_splits:
                dur = seg['end'] - seg['start']
                cached_ratios = seg.get('_splits_by_count', {}).get(n_syls)
                if cached_ratios and len(cached_ratios) == target_splits and dur > 0:
                    seg['inner_splits'] = [seg['start'] + dur * r for r in cached_ratios]
                else:
                    seg['inner_splits'] = [seg['start'] + dur * j / n_syls for j in range(1, n_syls)]
                    self._cache_seg_splits_by_count(seg)
        else:
            seg['inner_splits'] = []

    def update_dynamic_labels(self):
        word_idx = 0
        for i, seg in enumerate(self.segments):
            if i in self.deleted_indices:
                self._cache_seg_splits_by_count(seg)
                seg['dyn_label'] = "已剔除"
                seg['dyn_id'] = None
            else:
                if self.wordlist and word_idx < len(self.wordlist):
                    dyn_lbl = self.wordlist[word_idx]
                    seg['dyn_label'] = dyn_lbl
                    seg['dyn_id'] = word_idx
                    syls = split_into_syllables(dyn_lbl)
                    self._apply_syl_splits_with_cache(seg, len(syls))
                    word_idx += 1
                elif hasattr(self, 'original_words') and word_idx < len(self.original_words):
                    dyn_lbl = self.original_words[word_idx]['label']
                    seg['dyn_label'] = dyn_lbl
                    seg['dyn_id'] = self.original_words[word_idx]['id']
                    syls = split_into_syllables(dyn_lbl)
                    self._apply_syl_splits_with_cache(seg, len(syls))
                    word_idx += 1
                else:
                    self._cache_seg_splits_by_count(seg)
                    seg['dyn_label'] = f"#{word_idx + 1}" if self.mode == 'review' else "【未分配段】"
                    seg['dyn_id'] = None
                    seg['inner_splits'] = []
                    word_idx += 1

    # --- 撤销 / 重做系统 (VS-UX-02) ---
    def _push_undo_snapshot(self):
        state = {
            'segments': [
                {
                    'start': s['start'],
                    'end': s['end'],
                    'label': s.get('label', ''),
                    'dyn_label': s.get('dyn_label', ''),
                    'dyn_id': s.get('dyn_id'),
                    'id': s.get('id'),
                    'orig_start': s.get('orig_start', s['start']),
                    'orig_end': s.get('orig_end', s['end']),
                    'orig_inner_splits': list(s.get('orig_inner_splits', [])),
                    'inner_splits': list(s.get('inner_splits', [])),
                    '_user_modified': s.get('_user_modified', False),
                    '_splits_by_count': {k: list(v) for k, v in s.get('_splits_by_count', {}).items()}
                }
                for s in self.segments
            ],
            'deleted_indices': set(self.deleted_indices),
            'cuts': list(self.cuts),
            'selected_seg_idx': self.selected_seg_idx
        }
        self.undo_stack.append(state)
        if len(self.undo_stack) > 50:
            self.undo_stack.pop(0)
        self.redo_stack.clear()
        self._update_undo_redo_buttons()

    def undo(self, event=None):
        if not self.undo_stack:
            return "break"
        curr_state = {
            'segments': [
                {
                    'start': s['start'],
                    'end': s['end'],
                    'label': s.get('label', ''),
                    'dyn_label': s.get('dyn_label', ''),
                    'dyn_id': s.get('dyn_id'),
                    'id': s.get('id'),
                    'orig_start': s.get('orig_start', s['start']),
                    'orig_end': s.get('orig_end', s['end']),
                    'orig_inner_splits': list(s.get('orig_inner_splits', [])),
                    'inner_splits': list(s.get('inner_splits', [])),
                    '_user_modified': s.get('_user_modified', False),
                    '_splits_by_count': {k: list(v) for k, v in s.get('_splits_by_count', {}).items()}
                }
                for s in self.segments
            ],
            'deleted_indices': set(self.deleted_indices),
            'cuts': list(self.cuts),
            'selected_seg_idx': self.selected_seg_idx
        }
        self.redo_stack.append(curr_state)
        if len(self.redo_stack) > 50:
            self.redo_stack.pop(0)

        state = self.undo_stack.pop()
        self._apply_history_state(state)
        return "break"

    def redo(self, event=None):
        if not self.redo_stack:
            return "break"
        curr_state = {
            'segments': [
                {
                    'start': s['start'],
                    'end': s['end'],
                    'label': s.get('label', ''),
                    'dyn_label': s.get('dyn_label', ''),
                    'dyn_id': s.get('dyn_id'),
                    'id': s.get('id'),
                    'orig_start': s.get('orig_start', s['start']),
                    'orig_end': s.get('orig_end', s['end']),
                    'orig_inner_splits': list(s.get('orig_inner_splits', [])),
                    'inner_splits': list(s.get('inner_splits', [])),
                    '_user_modified': s.get('_user_modified', False),
                    '_splits_by_count': {k: list(v) for k, v in s.get('_splits_by_count', {}).items()}
                }
                for s in self.segments
            ],
            'deleted_indices': set(self.deleted_indices),
            'cuts': list(self.cuts),
            'selected_seg_idx': self.selected_seg_idx
        }
        self.undo_stack.append(curr_state)
        if len(self.undo_stack) > 50:
            self.undo_stack.pop(0)

        state = self.redo_stack.pop()
        self._apply_history_state(state)
        return "break"

    def _apply_history_state(self, state):
        self.segments = [
            {
                'start': s['start'],
                'end': s['end'],
                'label': s.get('label', ''),
                'dyn_label': s.get('dyn_label', ''),
                'dyn_id': s.get('dyn_id'),
                'id': s.get('id'),
                'orig_start': s.get('orig_start', s['start']),
                'orig_end': s.get('orig_end', s['end']),
                'orig_inner_splits': list(s.get('orig_inner_splits', [])),
                'inner_splits': list(s.get('inner_splits', [])),
                '_user_modified': s.get('_user_modified', False),
                '_splits_by_count': {k: list(v) for k, v in s.get('_splits_by_count', {}).items()}
            }
            for s in state['segments']
        ]
        self.deleted_indices = set(state['deleted_indices'])
        self.cuts = list(state['cuts'])
        self.selected_seg_idx = state.get('selected_seg_idx')
        self.update_dynamic_labels()
        if self.mode in ('review', 'edit'):
            self.update_review_count()
        elif self.mode == 'cut' and hasattr(self, 'lbl_count'):
            self.lbl_count.configure(text=f"当前切分点：{len(self.cuts)}")
        self.render_canvas()
        self.render_minimap()
        self._update_undo_redo_buttons()
        self._refresh_boundary_selector()
        self._update_a11y_status()

    def _update_undo_redo_buttons(self):
        if hasattr(self, 'btn_undo'):
            if len(self.undo_stack) > 0:
                self.btn_undo.configure(
                    state="normal",
                    fg_color=("#EEF2FF", "#312E81"),
                    hover_color=("#DCE4FF", "#3730A3"),
                    text_color=("#4338CA", "#C7D2FE"),
                )
            else:
                self.btn_undo.configure(
                    state="disabled",
                    fg_color=("#F1F5F9", "#1E293B"),
                    hover_color=("#F1F5F9", "#1E293B"),
                    text_color_disabled=("#94A3B8", "#64748B"),
                )
        if hasattr(self, 'btn_redo'):
            if len(self.redo_stack) > 0:
                self.btn_redo.configure(
                    state="normal",
                    fg_color=("#EEF2FF", "#312E81"),
                    hover_color=("#DCE4FF", "#3730A3"),
                    text_color=("#4338CA", "#C7D2FE"),
                )
            else:
                self.btn_redo.configure(
                    state="disabled",
                    fg_color=("#F1F5F9", "#1E293B"),
                    hover_color=("#F1F5F9", "#1E293B"),
                    text_color_disabled=("#94A3B8", "#64748B"),
                )

    # --- 辅助几何方法 (VS-BUG-02, VS-BUG-03, VS-UX-06) ---
    def _get_adjacent_valid_bounds(self, seg_idx):
        """VS-BUG-02: 查找 seg_idx 左右最近未删除有效区段的硬边界"""
        prev_end = 0.0
        for j in range(seg_idx - 1, -1, -1):
            if j not in self.deleted_indices:
                prev_end = self.segments[j]['end']
                break
        next_start = self.duration
        for j in range(seg_idx + 1, len(self.segments)):
            if j not in self.deleted_indices:
                next_start = self.segments[j]['start']
                break
        return prev_end, next_start

    def _find_blank_gap_bounds(self, time_sec):
        """VS-BUG-03: 判断 time_sec 是否在空白间隙，返回间隙 (gap_s, gap_e) 或 None"""
        for i, seg in enumerate(self.segments):
            if i not in self.deleted_indices:
                if seg['start'] <= time_sec <= seg['end']:
                    return None
        left_ends = [seg['end'] for i, seg in enumerate(self.segments) if i not in self.deleted_indices and seg['end'] <= time_sec]
        gap_s = max(left_ends) if left_ends else 0.0
        right_starts = [seg['start'] for i, seg in enumerate(self.segments) if i not in self.deleted_indices and seg['start'] >= time_sec]
        gap_e = min(right_starts) if right_starts else self.duration
        return gap_s, gap_e

    # --- 交互操作 ---
    def clear_cuts(self):
        if self.cuts:
            self._push_undo_snapshot()
            self.cuts = []
            self.render_canvas()
            if hasattr(self, 'lbl_count'):
                self.lbl_count.configure(text=f"当前切分点：0")

    def update_review_count(self):
        if hasattr(self, 'lbl_count'):
            total = len(self.segments)
            deleted = len(self.deleted_indices)
            kept = total - deleted
            if deleted > 0:
                self.lbl_count.configure(text=f"共 {total} 段 | 保留 {kept} 段 | 已移除 {deleted} 段", text_color=("#DC2626", "#F87171"))
            else:
                self.lbl_count.configure(text=f"共 {total} 个检测区段", text_color=("#4B5563", "#9CA3AF"))

    def toggle_delete_segment(self, idx):
        self._push_undo_snapshot()
        if idx in self.deleted_indices:
            self.deleted_indices.discard(idx)
        else:
            self.deleted_indices.add(idx)
        self.update_dynamic_labels()
        self.render_canvas()
        self.render_minimap()
        if self.mode in ('review', 'edit'):
            self.update_review_count()

    def reset_inner_splits_with_undo(self, seg_idx):
        """重置多音节词内部分割蓝线为均分"""
        if not (0 <= seg_idx < len(self.segments)):
            return
        seg = self.segments[seg_idx]
        lbl = seg.get('dyn_label', seg.get('label', ''))
        syls = split_into_syllables(lbl)
        n_syls = len(syls)
        if n_syls > 1:
            self._push_undo_snapshot()
            dur = seg['end'] - seg['start']
            seg['inner_splits'] = [seg['start'] + dur * j / n_syls for j in range(1, n_syls)]
            seg['_user_modified'] = True
            self._cache_seg_splits_by_count(seg)
            self.render_canvas()

    def add_segment_at(self, start, end):
        new_seg = {
            'start': start,
            'end': end,
            'label': f'#{len(self.segments)+1}',
            '_user_modified': True
        }
        if self.mode == 'edit':
            new_seg['orig_start'] = start
            new_seg['orig_end'] = end
            new_seg['orig_inner_splits'] = []
            new_seg['inner_splits'] = []

        insert_idx = 0
        while insert_idx < len(self.segments) and self.segments[insert_idx]['start'] < start:
            insert_idx += 1

        self.segments.insert(insert_idx, new_seg)

        new_deleted_indices = set()
        for idx in self.deleted_indices:
            if idx >= insert_idx:
                new_deleted_indices.add(idx + 1)
            else:
                new_deleted_indices.add(idx)
        self.deleted_indices = new_deleted_indices
        self.selected_seg_idx = insert_idx

        self.update_dynamic_labels()
        if self.mode in ('review', 'edit'):
            self.update_review_count()
        self.render_canvas()
        self.render_minimap()

    def _clear_hover_line(self):
        if getattr(self, '_hovered_line_tag', None):
            if self.canvas.find_withtag(self._hovered_line_tag):
                self.canvas.itemconfigure(self._hovered_line_tag, width=2)
            self._hovered_line_tag = None
        self.canvas.delete("hover_time_tip")

    def on_leave(self, event):
        self._clear_hover_line()

    def on_hover(self, event):
        canvas_x = self.canvas.canvasx(event.x)
        canvas_y = self.canvas.canvasy(event.y)
        waveform_h = max(80, self.canvas_height - 24)

        if self.mode in ('edit', 'review') and not self.dragging:
            # VS-UX-04: 优先判断是否命中红线/蓝线 (tolerance 8px)，优先级高于胶囊！
            idx, bound, inner_idx = self._get_element_at_x(canvas_x, tolerance=8)
            if idx is not None:
                tag = f"seg_start_line_{idx}" if bound == 'start' else (f"seg_end_line_{idx}" if bound == 'end' else f"seg_inner_line_{idx}_{inner_idx}")
                if getattr(self, '_hovered_line_tag', None) != tag:
                    self._clear_hover_line()
                    self._hovered_line_tag = tag
                    if self.canvas.find_withtag(tag):
                        self.canvas.itemconfigure(tag, width=3.5)

                # VS-UX-06: 悬停高亮时间气泡
                seg = self.segments[idx]
                t_val = seg['start'] if bound == 'start' else (seg['end'] if bound == 'end' else seg['inner_splits'][inner_idx])
                tip_y = max(16, min(canvas_y - 12, waveform_h - 20))
                self.canvas.delete("hover_time_tip")
                is_dark = (ctk.get_appearance_mode() == "Dark")
                tip_col = "#E2E8F0" if is_dark else "#1E293B"
                self.canvas.create_text(canvas_x + 8, tip_y, text=f"{t_val:.3f}s", anchor=tk.W, fill=tip_col, font=("Arial", 9, "bold"), tags="hover_time_tip")
                return self.canvas.config(cursor="sb_h_double_arrow")
            else:
                self._clear_hover_line()

            for pr in reversed(self.play_rects):
                x1, y1, x2, y2 = pr['bbox']
                if x1 <= canvas_x <= x2 and y1 <= canvas_y <= y2:
                    return self.canvas.config(cursor="hand2")
            for dr in reversed(self.delete_rects):
                x1, y1, x2, y2 = dr['bbox']
                if x1 <= canvas_x <= x2 and y1 <= canvas_y <= y2:
                    return self.canvas.config(cursor="hand2")

        elif not self.dragging:
            self._clear_hover_line()

        self.canvas.config(cursor="arrow")

    def on_click(self, event):
        canvas_x = self.canvas.canvasx(event.x)
        canvas_y = self.canvas.canvasy(event.y)
        time_sec = canvas_x / self.px_per_sec

        if self.mode in ('edit', 'review'):
            # VS-UX-04: 优先判断线条拖拽 (tolerance 8px)，不被外溢胶囊拦截！
            idx, bound, inner_idx = self._get_element_at_x(canvas_x, tolerance=8)
            if idx is not None:
                self._clear_hover_line()
                self.canvas.delete("hover_time_tip")
                self._cache_seg_splits_by_count(self.segments[idx])
                self._push_undo_snapshot()
                self.selected_seg_idx = idx
                self.dragging = {'seg_idx': idx, 'bound': bound, 'inner_idx': inner_idx}
                return

            for pr in reversed(self.play_rects):
                x1, y1, x2, y2 = pr['bbox']
                if x1 <= canvas_x <= x2 and y1 <= canvas_y <= y2:
                    self.selected_seg_idx = pr['idx']
                    self.render_canvas()
                    return self.play_segment(pr['start'], pr['end'])

            for dr in reversed(self.delete_rects):
                x1, y1, x2, y2 = dr['bbox']
                if x1 <= canvas_x <= x2 and y1 <= canvas_y <= y2:
                    return self.toggle_delete_segment(dr['idx'])

            seg_idx = self._get_segment_at_x(canvas_x, include_deleted=False)
            if seg_idx is not None:
                self.selected_seg_idx = seg_idx
                self.render_canvas()
                return

            # VS-UX-01: 左键空白区拖拽拉框建段 (Rubber-band Selection)
            gap = self._find_blank_gap_bounds(time_sec)
            if gap is not None and (gap[1] - gap[0]) >= 0.05:
                gap_s, gap_e = gap
                self.creating_seg = {
                    'anchor_t': time_sec,
                    'cur_t': time_sec,
                    'gap_s': gap_s,
                    'gap_e': gap_e
                }
                self.selected_seg_idx = None
                self.render_canvas()

        elif self.mode == 'cut' and 0 <= time_sec <= self.duration:
            self._push_undo_snapshot()
            self.cuts.append(time_sec)
            self.cuts.sort()
            self.render_canvas()
            if hasattr(self, 'lbl_count'):
                self.lbl_count.configure(text=f"当前切分点：{len(self.cuts)}")

    def on_motion(self, event):
        canvas_x = self.canvas.canvasx(event.x)
        waveform_h = max(80, self.canvas_height - 24)

        if self.dragging:
            time_sec = max(0.0, min(self.duration, canvas_x / self.px_per_sec))
            idx = self.dragging['seg_idx']
            bound = self.dragging['bound']
            seg = self.segments[idx]
            splits = seg.get('inner_splits', [])

            # VS-BUG-02: 红线拖拽邻段硬约束 + 背景块实时跟随伸缩
            prev_end, next_start = self._get_adjacent_valid_bounds(idx)

            n_splits = len(splits)
            seg['_user_modified'] = True
            if bound == 'start':
                lower_limit = (prev_end + 0.01) if prev_end > 0 else 0.0
                upper_limit = seg['end'] - (0.02 * (n_splits + 1))
                seg['start'] = max(lower_limit, min(upper_limit, time_sec))
                cur_t = seg['start']
                tag = f"seg_start_line_{idx}"
                self.canvas.coords(f"seg_bg_{idx}", seg['start'] * self.px_per_sec, 0, seg['end'] * self.px_per_sec, waveform_h)
                if self.canvas.find_withtag(f"seg_sel_{idx}"):
                    self.canvas.coords(f"seg_sel_{idx}", seg['start'] * self.px_per_sec, 1, seg['end'] * self.px_per_sec, waveform_h - 1)
                # VS-NEW-03: 同步按比例缩放内部蓝线
                if n_splits > 0:
                    dur = seg['end'] - seg['start']
                    ratios = seg.get('_splits_by_count', {}).get(n_splits + 1)
                    if ratios and len(ratios) == n_splits:
                        seg['inner_splits'] = [seg['start'] + dur * r for r in ratios]
                    else:
                        seg['inner_splits'] = [seg['start'] + dur * (j + 1) / (n_splits + 1) for j in range(n_splits)]
                    for s_idx, s_t in enumerate(seg['inner_splits']):
                        sx = s_t * self.px_per_sec
                        self.canvas.coords(f"seg_inner_line_{idx}_{s_idx}", sx, 0, sx, waveform_h)
            elif bound == 'end':
                lower_limit = max((prev_end + 0.01) if prev_end > 0 else 0.0, seg['start'] + (0.02 * (n_splits + 1)))
                upper_limit = (next_start - 0.01) if next_start < self.duration else self.duration
                seg['end'] = max(lower_limit, min(upper_limit, time_sec))
                cur_t = seg['end']
                tag = f"seg_end_line_{idx}"
                self.canvas.coords(f"seg_bg_{idx}", seg['start'] * self.px_per_sec, 0, seg['end'] * self.px_per_sec, waveform_h)
                if self.canvas.find_withtag(f"seg_sel_{idx}"):
                    self.canvas.coords(f"seg_sel_{idx}", seg['start'] * self.px_per_sec, 1, seg['end'] * self.px_per_sec, waveform_h - 1)
                # VS-NEW-03: 同步按比例缩放内部蓝线
                if n_splits > 0:
                    dur = seg['end'] - seg['start']
                    ratios = seg.get('_splits_by_count', {}).get(n_splits + 1)
                    if ratios and len(ratios) == n_splits:
                        seg['inner_splits'] = [seg['start'] + dur * r for r in ratios]
                    else:
                        seg['inner_splits'] = [seg['start'] + dur * (j + 1) / (n_splits + 1) for j in range(n_splits)]
                    for s_idx, s_t in enumerate(seg['inner_splits']):
                        sx = s_t * self.px_per_sec
                        self.canvas.coords(f"seg_inner_line_{idx}_{s_idx}", sx, 0, sx, waveform_h)
            elif bound == 'inner':
                inner_idx = self.dragging['inner_idx']
                min_limit = seg['start'] if inner_idx == 0 else splits[inner_idx - 1]
                max_limit = seg['end'] if inner_idx == len(splits) - 1 else splits[inner_idx + 1]
                splits[inner_idx] = max(min_limit + 0.01, min(max_limit - 0.01, time_sec))
                self._cache_seg_splits_by_count(seg)
                cur_t = splits[inner_idx]
                tag = f"seg_inner_line_{idx}_{inner_idx}"
            else:
                cur_t = time_sec
                tag = None

            cur_x = cur_t * self.px_per_sec
            if tag and self.canvas.find_withtag(tag):
                self.canvas.coords(tag, cur_x, 0, cur_x, waveform_h)

            if not self.canvas.find_withtag("drag_indicator"):
                color = "#EF4444" if bound in ('start', 'end') else "#3B82F6"
                self.canvas.create_line(cur_x, 0, cur_x, waveform_h, fill=color, width=2, dash=(2, 2), tags="drag_indicator")
                self.canvas.create_text(cur_x + 5, 20, text=f"{cur_t:.3f}s", anchor=tk.W, fill=color, font=("Arial", 10, "bold"), tags="drag_indicator_text")
            else:
                self.canvas.coords("drag_indicator", cur_x, 0, cur_x, waveform_h)
                self.canvas.coords("drag_indicator_text", cur_x + 5, 20)
                self.canvas.itemconfigure("drag_indicator_text", text=f"{cur_t:.3f}s")
                self.canvas.tag_raise("drag_indicator")
                self.canvas.tag_raise("drag_indicator_text")

        elif getattr(self, 'creating_seg', None):
            # VS-UX-01: 拖拽拉框建段半透明预览框
            gap_s = self.creating_seg['gap_s']
            gap_e = self.creating_seg['gap_e']
            raw_t = canvas_x / self.px_per_sec
            cur_t = max(gap_s + 0.01, min(gap_e - 0.01, raw_t))
            self.creating_seg['cur_t'] = cur_t

            s_t = min(self.creating_seg['anchor_t'], cur_t)
            e_t = max(self.creating_seg['anchor_t'], cur_t)
            dur = e_t - s_t
            x1 = s_t * self.px_per_sec
            x2 = e_t * self.px_per_sec

            self.canvas.delete("rubber_band")
            self.canvas.create_rectangle(x1, 0, x2, waveform_h, fill="#DCFCE7", stipple="gray25", outline="#10B981", width=2, dash=(4, 4), tags="rubber_band")
            self.canvas.create_text((x1 + x2) / 2, 24, text=f"+ {dur:.2f}s", font=("Microsoft YaHei", 10, "bold"), fill="#065F46", tags="rubber_band")

    def on_release(self, event):
        if self.dragging:
            seg_idx = self.dragging.get('seg_idx')
            if seg_idx is not None and 0 <= seg_idx < len(self.segments):
                self._cache_seg_splits_by_count(self.segments[seg_idx])
            self.canvas.delete("drag_indicator")
            self.canvas.delete("drag_indicator_text")
            self.dragging = None
            self.update_dynamic_labels()
            self.render_canvas()
            self.render_minimap()

        elif getattr(self, 'creating_seg', None):
            anchor_t = self.creating_seg['anchor_t']
            cur_t = self.creating_seg['cur_t']
            self.canvas.delete("rubber_band")
            self.creating_seg = None
            if abs(cur_t - anchor_t) >= 0.04:
                s_t = min(anchor_t, cur_t)
                e_t = max(anchor_t, cur_t)
                self._push_undo_snapshot()
                self.add_segment_at(s_t, e_t)

    def on_right_click(self, event):
        canvas_x = self.canvas.canvasx(event.x)
        if self.mode == 'cut' and self.cuts:
            time_sec = canvas_x / self.px_per_sec
            closest_idx = np.argmin([abs(c - time_sec) for c in self.cuts])
            if abs(self.cuts[closest_idx] - time_sec) < (20 / self.px_per_sec):
                self._push_undo_snapshot()
                self.cuts.pop(closest_idx)
                self.render_canvas()
                if hasattr(self, 'lbl_count'):
                    self.lbl_count.configure(text=f"当前切分点：{len(self.cuts)}")
        elif self.mode in ('review', 'edit'):
            seg_idx = self._get_segment_at_x(canvas_x)
            time_sec = canvas_x / self.px_per_sec

            if seg_idx is not None:
                self.selected_seg_idx = seg_idx
                self.render_canvas()
                seg = self.segments[seg_idx]
                is_deleted = (seg_idx in self.deleted_indices)
                menu = make_context_menu(self)
                if not is_deleted:
                    menu.add_command(label="试听此区段", command=lambda s=seg: self.play_segment(s['start'], s['end']))
                    menu.add_separator()
                    menu.add_command(label="删除此区段", command=lambda idx=seg_idx: self.toggle_delete_segment(idx))
                    if self.mode == 'edit':
                        lbl = seg.get('dyn_label', seg.get('label', ''))
                        syls = split_into_syllables(lbl)
                        if len(syls) > 1:
                            menu.add_command(label="重置此段内部蓝线", command=lambda idx=seg_idx: self.reset_inner_splits_with_undo(idx))
                else:
                    menu.add_command(label="恢复此区段", command=lambda idx=seg_idx: self.toggle_delete_segment(idx))
                post_context_menu(menu, event)
            else:
                # VS-BUG-03: 空白间隙右键插入区段并校验间隙大小
                gap = self._find_blank_gap_bounds(time_sec)
                if gap is not None:
                    gap_s, gap_e = gap
                    menu = make_context_menu(self)

                    def do_insert():
                        if gap_e - gap_s < 0.05:
                            messagebox.showinfo("提示", "当前位置空白间隙过小，无法插入新区间。", parent=self)
                            return
                        s = max(gap_s + 0.01, time_sec - 0.25)
                        e = min(gap_e - 0.01, time_sec + 0.25)
                        if e <= s:
                            s = gap_s + 0.005
                            e = gap_e - 0.005
                        self._push_undo_snapshot()
                        self.add_segment_at(s, e)

                    menu.add_command(label="在此处插入新区间", command=do_insert)
                    post_context_menu(menu, event)

    # --- 试听与播放进度游标 (VS-UX-05, VS-BUG-06) ---
    def stop_playback(self):
        """VS-BUG-06: 彻底停止播放并清理游标定时器"""
        self.is_playing = False
        if self._play_cursor_timer is not None:
            try:
                self.after_cancel(self._play_cursor_timer)
            except Exception:
                pass
            self._play_cursor_timer = None
        try:
            sd.stop()
        except Exception:
            pass
        if hasattr(self, 'canvas'):
            self.canvas.delete("play_cursor")

    def on_close(self):
        """VS-BUG-06: 窗口销毁时清理幽灵播放"""
        self.stop_playback()
        self.destroy()

    def play_segment(self, start_t, end_t):
        """VS-UX-05: 试听区段并启动实时绿色播放游标"""
        try:
            self.stop_playback()
            dur = end_t - start_t
            if dur <= 0.005:
                return
            part = self.snd.extract_part(from_time=start_t, to_time=end_t)
            audio_data = np.ascontiguousarray(part.values.T, dtype=np.float32)
            sd.play(audio_data, samplerate=int(part.sampling_frequency))

            self.is_playing = True
            self.play_start_wall = time.perf_counter()
            self.play_start_t = start_t
            self.play_end_t = end_t
            self._tick_play_cursor()
        except Exception as e:
            messagebox.showerror("错误", f"播放失败: {str(e)}", parent=self)

    def _tick_play_cursor(self):
        if not self.is_playing:
            if hasattr(self, 'canvas'):
                self.canvas.delete("play_cursor")
            return

        cur_t = self.play_start_t + (time.perf_counter() - self.play_start_wall)
        if cur_t >= self.play_end_t:
            self.stop_playback()
            return

        waveform_h = max(80, self.canvas_height - 24)
        cur_x = cur_t * self.px_per_sec
        if self.canvas.find_withtag("play_cursor"):
            self.canvas.coords("play_cursor", cur_x, 0, cur_x, waveform_h)
            self.canvas.tag_raise("play_cursor")
        else:
            self.canvas.create_line(cur_x, 0, cur_x, waveform_h, fill="#10B981", width=2, tags="play_cursor")

        self._play_cursor_timer = self.after(25, self._tick_play_cursor)

    # --- 快捷键导航与播放 (VS-UX-05) ---
    def on_key_space(self, event=None):
        if self.is_playing:
            self.stop_playback()
            return "break"

        target_idx = self.selected_seg_idx
        if target_idx is not None and 0 <= target_idx < len(self.segments) and target_idx not in self.deleted_indices:
            seg = self.segments[target_idx]
            self.play_segment(seg['start'], seg['end'])
            return "break"

        viewport_w = self.canvas.winfo_width()
        center_t = (self.canvas.canvasx(0) + viewport_w / 2) / self.px_per_sec
        best_idx = None
        min_dist = float('inf')
        for i, seg in enumerate(self.segments):
            if i in self.deleted_indices:
                continue
            seg_mid = (seg['start'] + seg['end']) / 2
            dist = abs(seg_mid - center_t)
            if dist < min_dist:
                min_dist = dist
                best_idx = i

        if best_idx is not None:
            self.selected_seg_idx = best_idx
            self.render_canvas()
            seg = self.segments[best_idx]
            self.play_segment(seg['start'], seg['end'])
        return "break"

    def on_key_prev(self, event=None):
        if self.mode == 'cut':
            self.step_cut_cursor(-1, event=event)
            return "break"
        valid_indices = [i for i in range(len(self.segments)) if i not in self.deleted_indices]
        if not valid_indices:
            return "break"
        curr = self.selected_seg_idx
        if curr in valid_indices:
            idx_in_valid = valid_indices.index(curr)
            new_idx = valid_indices[max(0, idx_in_valid - 1)]
        else:
            new_idx = valid_indices[0]
        self.selected_seg_idx = new_idx
        self._refresh_boundary_selector()
        self._scroll_seg_into_view(new_idx)
        self.render_canvas()
        self._update_a11y_status()
        return "break"

    def on_key_next(self, event=None):
        if self.mode == 'cut':
            self.step_cut_cursor(1, event=event)
            return "break"
        valid_indices = [i for i in range(len(self.segments)) if i not in self.deleted_indices]
        if not valid_indices:
            return "break"
        curr = self.selected_seg_idx
        if curr in valid_indices:
            idx_in_valid = valid_indices.index(curr)
            new_idx = valid_indices[min(len(valid_indices) - 1, idx_in_valid + 1)]
        else:
            new_idx = valid_indices[0]
        self.selected_seg_idx = new_idx
        self._refresh_boundary_selector()
        self._scroll_seg_into_view(new_idx)
        self.render_canvas()
        self._update_a11y_status()
        return "break"

    # --- 确认应用 ---
    def confirm(self):
        self.stop_playback()
        if self.mode == 'cut':
            if not self.cuts:
                return messagebox.showwarning("提示", "请至少添加一个切分点。", parent=self)
            sorted_cuts = sorted(self.cuts)
            segments = []
            last_t = 0
            for c in sorted_cuts:
                if c > last_t:
                    segments.append((last_t, c))
                last_t = c
            if last_t < self.duration:
                segments.append((last_t, self.duration))
            self.destroy()
            self.callback(segments, False)
        elif self.mode == 'review':
            kept_segments = [(seg['start'], seg['end']) for i, seg in enumerate(self.segments) if i not in self.deleted_indices]
            if not kept_segments:
                return messagebox.showwarning("提示", "至少需要保留一个区段。", parent=self)
            self.destroy()
            self.callback(kept_segments, False)
        else:
            kept_segments = []
            for idx, seg in enumerate(self.segments):
                if idx in self.deleted_indices:
                    continue
                is_mod = bool(seg.get('_user_modified')) or \
                         (abs(seg['start'] - seg.get('orig_start', seg['start'])) > 1e-4) or \
                         (abs(seg['end'] - seg.get('orig_end', seg['end'])) > 1e-4) or \
                         (seg.get('orig_inner_splits') is not None and len(seg.get('inner_splits', [])) == len(seg['orig_inner_splits']) and any(abs(a - b) > 1e-4 for a, b in zip(seg.get('inner_splits', []), seg['orig_inner_splits'])))

                kept_segments.append({
                    'id': seg.get('dyn_id'),
                    'old_id': seg.get('id'),
                    'start': seg['start'],
                    'end': seg['end'],
                    'inner_splits': list(seg.get('inner_splits', [])),
                    'is_modified': is_mod
                })
            self.destroy()
            self.callback(kept_segments, True, len(self.deleted_indices))

