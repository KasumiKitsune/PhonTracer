"""Layout Mixin: UI 布局构建、图标配置、全局快捷键与交互辅助."""
import os
import sys
import numpy as np
from PIL import Image
import tkinter as tk
import customtkinter as ctk

from modules.gui.theme_tokens import PHONTRACER_THEME, PHONTRACER_FONTS, PHONTRACER_RADII
from modules.ui_widgets import (
    CTkReleaseButton,
    ToolTip,
    apply_custom_arrow,
    bind_text_context_menu,
    create_icon_button,
)
from modules.gui.canvas_controls import (
    is_text_input_focused,
    is_button_or_menu_focused,
    bind_shortcut_map,
)
from modules.project_tree import ProjectTreePanel
from modules.spectrogram_panel import SpectrogramPanel
from modules.core.paths import get_asset_path

# Monkey patch CTkScrollableFrame._mouse_wheel_all to increase scroll speed on Windows by a factor of 3.0
orig_mouse_wheel_all = ctk.CTkScrollableFrame._mouse_wheel_all
def patched_mouse_wheel_all(self, event):
    if self.check_if_master_is_canvas(event.widget):
        if sys.platform.startswith("win"):
            if self._shift_pressed:
                if self._parent_canvas.xview() != (0.0, 1.0):
                    self._parent_canvas.xview("scroll", -int(event.delta / 2), "units")
            else:
                if self._parent_canvas.yview() != (0.0, 1.0):
                    self._parent_canvas.yview("scroll", -int(event.delta / 2), "units")
        else:
            orig_mouse_wheel_all(self, event)
    else:
        orig_mouse_wheel_all(self, event)
ctk.CTkScrollableFrame._mouse_wheel_all = patched_mouse_wheel_all


class AppLayoutMixin:
    """提供主界面组件布局构建、图标加载、状态栏与快捷键绑定."""

    def setup_icons(self):
        # 预加载所有图标
        icon_path = get_asset_path("icons")

        self.icons = {}
        icon_files = {
            "audio": "audio_file.png", "cut": "cut.png", "batch": "batch.png",
            "eye": "eye.png", "list": "list.png", "plus": "plus.png",
            "play": "play.png", "save": "save.png", "save_black": "save.png", "check": "check.png",
            "bulb": "bulb.png", "points": "points.png", "energy": "energy.png",
            "duration": "duration.png", "trim": "trim.png", "tag": "tag.png",
            "tab_single": "tab_single.png", "tab_batch": "tab_batch.png",
            "status_success": "status_success.png",
            "status_loading": "status_loading.png",
            "status_error": "status_error.png",
            "warning": "warning.png",
            "import": "import_file.png", "ai_prompt": "ai_prompt.png", "copy": "copy_icon.png",
            "import_white": "import_white.png", "copy_white": "copy_white.png", "check_white": "check_white.png",
            "pause": "pause.png", "eraser": "eraser.png",
            "blue_dot": "blue_dot.png",
            "gray_dot": "blue_dot.png",
            "folder_close": "folder_close.png",
            "folder_open": "folder_open.png",
            "audio_wave": "audio_wave.png",
            "filter_all_black": "filter_all_black.png",
            "filter_all_white": "filter_all_white.png",
            "filter_warning_black": "filter_warning_black.png",
            "filter_warning_white": "filter_warning_white.png",
            "filter_check_black": "filter_check_black.png",
            "filter_check_white": "filter_check_white.png"
        }
        from PIL import ImageTk
        self.tk_icons = {}
        for key, filename in icon_files.items():
            path = os.path.join(icon_path, filename)
            if os.path.exists(path):
                img = Image.open(path)

                # 将 自动识别 (bulb) 的黑色图标染色为智能辅助靛紫（浅色 #4338CA，深色 #A5B4FC），与按钮文字和主题统一
                if key == "bulb":
                    try:
                        img_rgba = img.convert("RGBA")
                        data_arr = np.array(img_rgba)
                        mask = data_arr[:, :, 3] > 0
                        # 浅色模式: #4338CA (67, 56, 202)
                        data_light = data_arr.copy()
                        data_light[mask, 0] = 67
                        data_light[mask, 1] = 56
                        data_light[mask, 2] = 202
                        img_light = Image.fromarray(data_light)
                        # 深色模式: #A5B4FC (165, 180, 252)
                        data_dark = data_arr.copy()
                        data_dark[mask, 0] = 165
                        data_dark[mask, 1] = 180
                        data_dark[mask, 2] = 252
                        img_dark = Image.fromarray(data_dark)

                        img = img_light
                        self.icons[key] = ctk.CTkImage(light_image=img_light, dark_image=img_dark, size=(20, 20))
                        self.tk_icons[key] = ImageTk.PhotoImage(img_light.resize((16, 16), Image.Resampling.LANCZOS))
                        continue
                    except Exception:
                        pass
                elif key in ["save_black", "gray_dot"]:
                    try:
                        img_rgba = img.convert("RGBA")
                        data = np.array(img_rgba)
                        if key == "save_black":
                            mask = data[:,:,3] > 0
                            data[mask, 0] = 31
                            data[mask, 1] = 41
                            data[mask, 2] = 55
                        elif key == "gray_dot":
                            mask = data[:,:,3] > 0
                            data[mask, 0] = 156
                            data[mask, 1] = 163
                            data[mask, 2] = 175
                        img = Image.fromarray(data)
                    except Exception:
                        pass

                if key in ["tab_single", "tab_batch"]:
                    try:
                        img_rgba = img.convert("RGBA")
                        data_dark = np.array(img_rgba)
                        mask = data_dark[:, :, 3] > 0
                        data_dark[mask, 0] = 51   # #334155
                        data_dark[mask, 1] = 65
                        data_dark[mask, 2] = 85
                        img_dark = Image.fromarray(data_dark)
                        img_tk_dark = img_dark.resize((16, 16), Image.Resampling.LANCZOS)
                        self.icons[f"{key}_dark"] = ctk.CTkImage(light_image=img_dark, dark_image=img, size=(20, 20))
                        self.icons[f"{key}_white"] = ctk.CTkImage(light_image=img, dark_image=img, size=(20, 20))
                        self.tk_icons[f"{key}_dark"] = ImageTk.PhotoImage(img_tk_dark)
                        self.tk_icons[f"{key}_white"] = ImageTk.PhotoImage(img.resize((16, 16), Image.Resampling.LANCZOS))
                    except Exception:
                        pass

                if "filter_" in key:
                    img_tk = img.resize((18, 18), Image.Resampling.LANCZOS)
                elif key in ["blue_dot", "gray_dot"]:
                    try:
                        # Resize the dot to 8x8
                        img_small = img.resize((8, 8), Image.Resampling.LANCZOS)
                        # Create a 16x16 transparent image
                        new_img = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
                        # Paste the small blue dot in the center (4, 4)
                        new_img.paste(img_small, (4, 4))
                        img_tk = new_img
                    except Exception:
                        img_tk = img.resize((16, 16), Image.Resampling.LANCZOS)
                else:
                    img_tk = img.resize((16, 16), Image.Resampling.LANCZOS)

                if "filter_" in key:
                    self.icons[key] = ctk.CTkImage(light_image=img, dark_image=img, size=(18, 18))
                else:
                    self.icons[key] = ctk.CTkImage(light_image=img, dark_image=img, size=(20, 20))
                self.tk_icons[key] = ImageTk.PhotoImage(img_tk)
            else:
                self.icons[key] = None
                self.tk_icons[key] = None

        # 注册无障碍非纯色图标：已忽略(斜线圆)、已修改(方形编辑徽标)及筛选子模式专用图标
        try:
            from modules.gui.tree.tree_dialogs import build_a11y_tree_icons
            a11y_icons = build_a11y_tree_icons()
            self.tk_icons.update(a11y_icons)
            self.tk_icons["gray_dot"] = a11y_icons["excluded_icon"]
            self.tk_icons["blue_dot"] = a11y_icons["edited_icon"]
        except Exception:
            pass

        logo_path = get_asset_path("icon.png")
        if os.path.exists(logo_path):
            img = Image.open(logo_path)
            self.icons["logo"] = ctk.CTkImage(light_image=img, dark_image=img, size=(45, 45))

        brand_logo_path = get_asset_path("logo.png")
        if os.path.exists(brand_logo_path):
            img = Image.open(brand_logo_path)
            orig_w, orig_h = img.size
            target_h = 60
            target_w = int(orig_w * (target_h / orig_h))
            self.icons["brand_logo"] = ctk.CTkImage(light_image=img, dark_image=img, size=(target_w, target_h))


    def setup_ui(self):
        # --- Sidebar Container ---
        sidebar_frame = ctk.CTkFrame(self.root, width=336, fg_color="transparent")
        self.left_panel = sidebar_frame
        sidebar_frame.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=(10, 5))

        # --- Header (Fixed at top) ---
        header_frame = ctk.CTkFrame(sidebar_frame, fg_color="transparent")
        header_frame.pack(side=tk.TOP, fill=tk.X, pady=(5, 10))

        left_scrollable = ctk.CTkScrollableFrame(sidebar_frame, width=336, fg_color="transparent")
        left_scrollable.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self._make_scrollable_auto(left_scrollable)

        btn_kwargs_primary = {"corner_radius": PHONTRACER_RADII["control"], "height": 38, "font": self.font_main,
                              "fg_color": PHONTRACER_THEME["primary"], "hover_color": PHONTRACER_THEME["primary_hover"], "text_color": PHONTRACER_THEME["text_on_primary"]}
        btn_kwargs_secondary = {"corner_radius": PHONTRACER_RADII["control"], "height": 38, "font": self.font_main,
                                "fg_color": PHONTRACER_THEME["surface_muted"], "text_color": PHONTRACER_THEME["text_secondary"], "hover_color": PHONTRACER_THEME["surface_hover"],
                                "border_width": 1, "border_color": PHONTRACER_THEME["border_subtle"]}

        if self.icons.get("brand_logo"):
            self.logo_lbl = ctk.CTkLabel(header_frame, text="", image=self.icons.get("brand_logo"), cursor="hand2")
            self.logo_lbl.pack(side=tk.LEFT, padx=(10, 15))
        else:
            self.logo_lbl = ctk.CTkLabel(header_frame, text="PhonTracer", font=ctk.CTkFont(family=PHONTRACER_FONTS["ui"], size=26, weight="bold"), text_color=PHONTRACER_THEME["text_primary"], cursor="hand2")
            self.logo_lbl.pack(side=tk.LEFT, padx=(10, 15))

        # 绑定点击事件与悬停提示
        self.logo_lbl.bind("<Button-1>", lambda e: self.open_about_dialog())
        ToolTip(self.logo_lbl, "关于 PhonTracer")

        status_container = ctk.CTkFrame(header_frame, fg_color="transparent")
        status_container.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.lbl_status = ctk.CTkLabel(status_container, text=" 就绪", image=self.icons.get("status_success"), compound="left", text_color=PHONTRACER_THEME["success_text"], font=ctk.CTkFont(family=PHONTRACER_FONTS["ui"], size=PHONTRACER_FONTS["sizes"]["small"]), wraplength=120)
        self.lbl_status.pack(pady=(5, 5), expand=True)

        self.progress_bar = ctk.CTkProgressBar(status_container, height=6, corner_radius=PHONTRACER_RADII["badge"],
                                               progress_color=PHONTRACER_THEME["primary"], fg_color=PHONTRACER_THEME["border_subtle"])
        self.progress_bar.set(0)


        self.speaker_frame = ctk.CTkFrame(left_scrollable, fg_color=PHONTRACER_THEME["surface_card"], corner_radius=PHONTRACER_RADII["card"], border_width=1, border_color=PHONTRACER_THEME["border_subtle"])
        self.speaker_frame.pack(fill=tk.X, pady=(0, 10))
        speaker_header = ctk.CTkFrame(self.speaker_frame, fg_color="transparent")
        speaker_header.pack(fill=tk.X, padx=15, pady=(10, 5))
        ctk.CTkLabel(speaker_header, text="发音人列表", font=self.font_title, text_color=PHONTRACER_THEME["text_primary"]).pack(side=tk.LEFT)
        self.btn_add_speaker = create_icon_button(
            speaker_header,
            text="",
            image=self.icons.get("plus"),
            tooltip="新增发音人",
            width=24,
            height=24,
            corner_radius=PHONTRACER_RADII["badge"],
            command=self.on_add_speaker,
            fg_color="transparent",
            hover_color=PHONTRACER_THEME["surface_hover"],
        )
        self.btn_add_speaker.pack(side=tk.RIGHT)
        self.speaker_option_var = ctk.StringVar(value=self.active_speaker.name)
        self.speaker_dropdown = ctk.CTkOptionMenu(
            self.speaker_frame,
            variable=self.speaker_option_var,
            values=[s.name for s in self.speaker_manager.get_all_speakers()],
            command=self.on_speaker_changed,
            font=self.font_main,
            fg_color=PHONTRACER_THEME["surface_muted"],
            text_color=PHONTRACER_THEME["text_primary"],
            button_color=PHONTRACER_THEME["surface_muted"],
            button_hover_color=PHONTRACER_THEME["surface_hover"],
            height=32,
            corner_radius=PHONTRACER_RADII["control"],
        )
        self.speaker_dropdown.pack(fill=tk.X, padx=15, pady=(0, 10))
        apply_custom_arrow(self.speaker_dropdown)
        speaker_actions = ctk.CTkFrame(self.speaker_frame, fg_color="transparent")
        speaker_actions.pack(fill=tk.X, padx=15, pady=(0, 10))
        self.btn_rename_speaker = CTkReleaseButton(
            speaker_actions,
            text="重命名",
            command=self.on_rename_speaker,
            height=32,
            corner_radius=PHONTRACER_RADII["control"],
            font=self.font_main,
            fg_color=PHONTRACER_THEME["surface_muted"],
            text_color=PHONTRACER_THEME["text_secondary"],
            hover_color=PHONTRACER_THEME["surface_hover"],
            border_width=1,
            border_color=PHONTRACER_THEME["border_subtle"],
        )
        self.btn_rename_speaker.pack(side=tk.LEFT, expand=True, padx=(0, 5), fill=tk.X)
        self.btn_delete_speaker = CTkReleaseButton(
            speaker_actions,
            text="删除",
            command=self.on_delete_speaker,
            height=32,
            corner_radius=PHONTRACER_RADII["control"],
            font=self.font_main,
            fg_color=PHONTRACER_THEME["danger_soft"],
            text_color=PHONTRACER_THEME["danger_text"],
            hover_color=PHONTRACER_THEME["danger_soft_hover"],
            border_width=1,
            border_color=PHONTRACER_THEME["danger_border"],
        )
        self.btn_delete_speaker.pack(side=tk.LEFT, expand=True, padx=(5, 0), fill=tk.X)

        switch_row = ctk.CTkFrame(self.speaker_frame, fg_color="transparent")
        switch_row.pack(fill=tk.X, padx=15, pady=(0, 10))
        self.switch_unified_wordlist = ctk.CTkSwitch(
            switch_row, text="统一字表", font=self.font_main, width=60,
            progress_color=PHONTRACER_THEME["primary"], button_hover_color=PHONTRACER_THEME["primary_hover"]
        )
        self.switch_unified_wordlist.pack(side=tk.LEFT)
        self.switch_unified_wordlist.select()
        ToolTip(self.switch_unified_wordlist, "开启后多发音人共享同一份字表结构")


        self.tabview = ctk.CTkTabview(
            left_scrollable, height=170, corner_radius=PHONTRACER_RADII["container"], fg_color=PHONTRACER_THEME["surface_card"],
            border_width=1, border_color=PHONTRACER_THEME["border_subtle"],
            segmented_button_selected_color=PHONTRACER_THEME["primary"],
            segmented_button_selected_hover_color=PHONTRACER_THEME["primary_hover"],
            segmented_button_fg_color=PHONTRACER_THEME["surface_muted"],
            command=self._update_tabview_colors_and_icons
        )
        self.tabview.pack(fill=tk.X, pady=(0, 10))
        self.tabview._segmented_button.configure(
            corner_radius=PHONTRACER_RADII["control"],
            unselected_color=PHONTRACER_THEME["surface_muted"],
            unselected_hover_color=PHONTRACER_THEME["surface_hover"]
        )

        # 分析模式
        self.mode_frame = ctk.CTkFrame(left_scrollable, fg_color=PHONTRACER_THEME["surface_card"], corner_radius=PHONTRACER_RADII["card"], border_width=1, border_color=PHONTRACER_THEME["border_subtle"])
        self.mode_frame.pack(fill=tk.X, pady=(0, 10))

        lbl_mode_title = ctk.CTkLabel(self.mode_frame, text="分析模式", font=self.font_title, text_color=PHONTRACER_THEME["text_primary"])
        lbl_mode_title.pack(side=tk.LEFT, padx=(12, 4), pady=10)

        self.mode_button = ctk.CTkSegmentedButton(
            self.mode_frame,
            values=["声调/F0", "共振峰/F1-F2"],
            command=self.on_analysis_mode_change,
            selected_color=PHONTRACER_THEME["primary"],
            selected_hover_color=PHONTRACER_THEME["primary_hover"],
            fg_color=PHONTRACER_THEME["surface_muted"],
            unselected_color=PHONTRACER_THEME["surface_muted"],
            unselected_hover_color=PHONTRACER_THEME["surface_hover"],
            text_color=PHONTRACER_THEME["text_primary"],
            corner_radius=PHONTRACER_RADII["control"],
            height=32,
            font=ctk.CTkFont(family=PHONTRACER_FONTS["ui"], size=PHONTRACER_FONTS["sizes"]["caption"], weight="bold")
        )
        self.mode_button.pack(side=tk.RIGHT, padx=(4, 12), pady=10)
        initial_mode = "声调/F0" if self.last_params.get('analysis_mode', 'f0') == 'f0' else "共振峰/F1-F2"
        self.mode_button.set(initial_mode)
        self._update_mode_button_text_colors()
        tab_long = self.tabview.add("单条长音频")
        tab_batch = self.tabview.add("多条独立音频")

        orig_tabview_set = self.tabview.set
        def safe_tabview_set(name):
            orig_tabview_set(name)
            self._update_tabview_colors_and_icons()
        self.tabview.set = safe_tabview_set
        self._update_tabview_colors_and_icons()

        CTkReleaseButton(tab_long, text=" 导入长音频", image=self.icons.get("audio"), compound="left", command=self.load_long_audio, **btn_kwargs_primary).pack(fill=tk.X, padx=10, pady=(15, 2))
        self.lbl_long_file = ctk.CTkLabel(tab_long, text="未选择", font=self.font_main, text_color="#6B7280")
        self.lbl_long_file.pack(pady=(0, 10))
        row_mode1_btns = ctk.CTkFrame(tab_long, fg_color="transparent")
        row_mode1_btns.pack(fill=tk.X, padx=6, pady=(0, 15))
        CTkReleaseButton(row_mode1_btns, text=" 导入字表", image=self.icons.get("cut"), compound="left", command=lambda: self.open_text_dialog('long'), **btn_kwargs_secondary, width=110).pack(side=tk.LEFT, expand=True, padx=(0, 4))
        CTkReleaseButton(row_mode1_btns, text=" 段落编辑器", image=self.icons.get("eye"), compound="left", command=self.open_visual_splitter, **btn_kwargs_secondary, width=110).pack(side=tk.RIGHT, expand=True, padx=(4, 0))

        CTkReleaseButton(tab_batch, text=" 选择多个音频文件", image=self.icons.get("batch"), compound="left", command=self.load_batch_audio, **btn_kwargs_primary).pack(fill=tk.X, padx=10, pady=(15, 2))
        self.lbl_batch_files = ctk.CTkLabel(tab_batch, text="未选择", font=self.font_main, text_color="#6B7280")
        self.lbl_batch_files.pack(pady=(0, 10))
        row_mode2_btns = ctk.CTkFrame(tab_batch, fg_color="transparent")
        row_mode2_btns.pack(fill=tk.X, padx=6, pady=(0, 15))
        CTkReleaseButton(row_mode2_btns, text=" 文件名提取", image=self.icons.get("tag"), compound="left", command=self.process_batch_direct, **btn_kwargs_secondary, width=110).pack(side=tk.LEFT, expand=True, padx=(0, 4))
        CTkReleaseButton(row_mode2_btns, text=" 导入字表", image=self.icons.get("list"), compound="left", command=lambda: self.open_text_dialog('batch'), **btn_kwargs_secondary, width=110).pack(side=tk.RIGHT, expand=True, padx=(4, 0))

        card_params = ctk.CTkFrame(left_scrollable, fg_color="white", corner_radius=10)
        card_params.pack(fill=tk.X, pady=(0, 10))

        # 头部折叠栏（支持手势点击与手型悬停）
        header_frame = ctk.CTkFrame(card_params, fg_color="transparent", cursor="hand2")
        header_frame.pack(fill=tk.X, padx=15, pady=(12, 12))

        self.lbl_card_title = ctk.CTkLabel(header_frame, text="全局算法与导出参数", font=self.font_title, text_color="#111827", cursor="hand2")
        self.lbl_card_title.pack(side=tk.LEFT)

        self.lbl_card_toggle = ctk.CTkLabel(header_frame, text="▶", font=self.font_title, text_color="#6B7280", cursor="hand2")
        self.lbl_card_toggle.pack(side=tk.RIGHT)

        # 折叠容器
        self.params_content_frame = ctk.CTkFrame(card_params, fg_color="transparent")
        # 默认折叠，不进行pack

        self.params_expanded = False
        def toggle_params(event=None):
            if self.params_expanded:
                self.params_content_frame.pack_forget()
                self.lbl_card_toggle.configure(text="▶")
                header_frame.pack(fill=tk.X, padx=15, pady=(12, 12))
                self.params_expanded = False
            else:
                self.params_content_frame.pack(fill=tk.X)
                self.lbl_card_toggle.configure(text="▼")
                header_frame.pack(fill=tk.X, padx=15, pady=(12, 10))
                self.params_expanded = True

        header_frame.bind("<Button-1>", toggle_params)
        self.lbl_card_title.bind("<Button-1>", toggle_params)
        self.lbl_card_toggle.bind("<Button-1>", toggle_params)

        row_pts = ctk.CTkFrame(self.params_content_frame, fg_color="transparent")
        row_pts.pack(fill=tk.X, padx=15, pady=5)
        lbl_pts = ctk.CTkLabel(row_pts, text=" 等分点 (N):", image=self.icons.get("points"), compound="left", text_color="#374151", font=self.font_main)
        lbl_pts.pack(side=tk.LEFT)
        self.slider_pts = ctk.CTkSlider(row_pts, from_=5, to=20, number_of_steps=15, width=100, height=16,
                                        button_color="#2563EB", button_hover_color="#1D4ED8", progress_color="#2563EB",
                                        command=lambda v: self._on_slider_change(v, self.entry_points, 'pts'))
        self.slider_pts.set(self.last_params['pts'])
        self.slider_pts.pack(side=tk.LEFT, padx=10)
        self.entry_points = ctk.CTkEntry(row_pts, width=60, justify="center", corner_radius=20, height=26)
        self.entry_points.insert(0, str(self.last_params['pts']))
        self.entry_points.pack(side=tk.RIGHT)
        self.setup_entry_behavior(self.entry_points, 'pts')

        row_db = ctk.CTkFrame(self.params_content_frame, fg_color="transparent")
        row_db.pack(fill=tk.X, padx=15, pady=5)
        lbl_db = ctk.CTkLabel(row_db, text=" 能量落差:", image=self.icons.get("energy"), compound="left", text_color="#374151", font=self.font_main)
        lbl_db.pack(side=tk.LEFT)
        self.slider_db = ctk.CTkSlider(row_db, from_=10, to=100, number_of_steps=90, width=100, height=16,
                                       button_color="#2563EB", button_hover_color="#1D4ED8", progress_color="#2563EB",
                                       command=lambda v: self._on_slider_change(v, self.entry_drop_db, 'db'))
        self.slider_db.set(self.last_params['db'])
        self.slider_db.pack(side=tk.LEFT, padx=10)
        self.var_drop_db = ctk.StringVar(value=str(self.last_params['db']))
        self.entry_drop_db = ctk.CTkEntry(row_db, textvariable=self.var_drop_db, width=60, justify="center", corner_radius=20, height=26)
        self.entry_drop_db.pack(side=tk.RIGHT)
        self.setup_entry_behavior(self.entry_drop_db, 'db')

        row_dur = ctk.CTkFrame(self.params_content_frame, fg_color="transparent")
        row_dur.pack(fill=tk.X, padx=15, pady=5)
        lbl_dur = ctk.CTkLabel(row_dur, text=" 排除声母:", image=self.icons.get("duration"), compound="left", text_color="#374151", font=self.font_main)
        lbl_dur.pack(side=tk.LEFT)
        self.slider_dur = ctk.CTkSlider(row_dur, from_=0.00, to=0.15, number_of_steps=15, width=100, height=16,
                                        button_color="#2563EB", button_hover_color="#1D4ED8", progress_color="#2563EB",
                                        command=lambda v: self._on_slider_change(v, self.entry_min_dur, 'skip_front'))
        self.slider_dur.set(self.last_params['skip_front'])
        self.slider_dur.pack(side=tk.LEFT, padx=10)
        self.var_min_dur = ctk.StringVar(value=f"{self.last_params['skip_front']:.2f}")
        self.entry_min_dur = ctk.CTkEntry(row_dur, textvariable=self.var_min_dur, width=60, justify="center", corner_radius=20, height=26)
        self.entry_min_dur.pack(side=tk.RIGHT)
        self.setup_entry_behavior(self.entry_min_dur, 'skip_front')

        row_split_engine = ctk.CTkFrame(self.params_content_frame, fg_color="transparent")
        row_split_engine.pack(fill=tk.X, padx=15, pady=5)
        ctk.CTkLabel(
            row_split_engine,
            text=" 切分方式:",
            image=self.icons.get("cut"),
            compound="left",
            text_color="#374151",
            font=self.font_main,
        ).pack(side=tk.LEFT)
        self.option_split_engine = ctk.CTkOptionMenu(
            row_split_engine,
            values=["智能声学（推荐）", "经典能量"],
            command=self.on_split_engine_change,
            width=145,
            height=26,
            corner_radius=20,
            font=self.font_main,
            dropdown_font=self.font_main,
            fg_color="#F3F4F6",
            text_color="#1F2937",
            button_color="#E5E7EB",
            button_hover_color="#D1D5DB",
        )
        init_split_engine = self.last_params.get('split_engine', self.last_params.get('vad_engine', 'auto'))
        self.option_split_engine.set(self._split_engine_value_to_label(init_split_engine))
        self.option_split_engine.pack(side=tk.RIGHT)

        # F0 专属参数容器
        self.f0_params_container = ctk.CTkFrame(self.params_content_frame, fg_color="transparent")
        self.f0_params_container.pack(fill=tk.X)

        # Pitch 范围参数
        row_pitch = ctk.CTkFrame(self.f0_params_container, fg_color="transparent")
        row_pitch.pack(fill=tk.X, padx=15, pady=5)
        ctk.CTkLabel(row_pitch, text=" F0 范围 (Hz):", image=self.icons.get("points"), compound="left", text_color="#374151", font=self.font_main).pack(side=tk.LEFT)
        self.btn_detect_f0 = CTkReleaseButton(
            row_pitch,
            text="检测",
            command=self.on_detect_f0_clicked,
            width=50,
            height=24,
            font=self.font_main,
            corner_radius=PHONTRACER_RADII["badge"],
            fg_color=PHONTRACER_THEME["surface_muted"],
            text_color=PHONTRACER_THEME["primary"],
            hover_color=PHONTRACER_THEME["surface_hover"],
        )
        self.btn_detect_f0.pack(side=tk.LEFT, padx=(6, 8))
        ToolTip(self.btn_detect_f0, "根据当前发音人音频自动推荐 F0 检测范围")
        self.entry_pitch_ceiling = ctk.CTkEntry(row_pitch, width=50, justify="center", corner_radius=20, height=26)
        self.entry_pitch_ceiling.insert(0, str(self.last_params['pitch_ceiling']))
        self.entry_pitch_ceiling.pack(side=tk.RIGHT)
        self.setup_entry_behavior(self.entry_pitch_ceiling, 'pitch_ceiling')
        self.setup_numeric_wheel_stepper(self.entry_pitch_ceiling, 'pitch_ceiling', step=25, value_type=int)
        ctk.CTkLabel(row_pitch, text="~", text_color="#6B7280").pack(side=tk.RIGHT, padx=2)
        self.entry_pitch_floor = ctk.CTkEntry(row_pitch, width=50, justify="center", corner_radius=20, height=26)
        self.entry_pitch_floor.insert(0, str(self.last_params['pitch_floor']))
        self.entry_pitch_floor.pack(side=tk.RIGHT)
        self.setup_entry_behavior(self.entry_pitch_floor, 'pitch_floor')
        self.setup_numeric_wheel_stepper(self.entry_pitch_floor, 'pitch_floor', step=25, value_type=int)

        # 浊音阈值参数
        row_voicing = ctk.CTkFrame(self.f0_params_container, fg_color="transparent")
        row_voicing.pack(fill=tk.X, padx=15, pady=5)
        ctk.CTkLabel(row_voicing, text=" 浊音阈值:", image=self.icons.get("points"), compound="left", text_color="#374151", font=self.font_main).pack(side=tk.LEFT)
        self.entry_voicing_threshold = ctk.CTkEntry(row_voicing, width=55, justify="center", corner_radius=20, height=26)
        self.entry_voicing_threshold.insert(0, f"{self.last_params['voicing_threshold']:.2f}")
        self.entry_voicing_threshold.pack(side=tk.RIGHT)
        self.setup_entry_behavior(self.entry_voicing_threshold, 'voicing_threshold')

        # 共振峰专属参数容器
        self.formant_params_container = ctk.CTkFrame(self.params_content_frame, fg_color="transparent")

        # 共振峰参数 row 1: Formant Count (5)
        row_formant_count = ctk.CTkFrame(self.formant_params_container, fg_color="transparent")
        row_formant_count.pack(fill=tk.X, padx=15, pady=4)
        ctk.CTkLabel(row_formant_count, text=" 数量 (N):", image=self.icons.get("points"), compound="left", text_color="#374151", font=self.font_main).pack(side=tk.LEFT)
        self.entry_formant_count = ctk.CTkEntry(row_formant_count, width=65, justify="center", corner_radius=20, height=26)
        self.entry_formant_count.insert(0, str(self.last_params.get('formant_count', 5)))
        self.entry_formant_count.pack(side=tk.RIGHT)
        self.setup_entry_behavior(self.entry_formant_count, 'formant_count')

        # 共振峰参数 row 2: Praat Burg 分析上限 (5500)
        row_formant_max = ctk.CTkFrame(self.formant_params_container, fg_color="transparent")
        row_formant_max.pack(fill=tk.X, padx=15, pady=4)
        ctk.CTkLabel(row_formant_max, text=" 分析上限 (Hz):", image=self.icons.get("points"), compound="left", text_color="#374151", font=self.font_main).pack(side=tk.LEFT)
        self.btn_detect_formant = CTkReleaseButton(
            row_formant_max,
            text="检测",
            command=self.on_detect_formant_clicked,
            width=50,
            height=24,
            font=self.font_main,
            corner_radius=PHONTRACER_RADII["badge"],
            fg_color=PHONTRACER_THEME["surface_muted"],
            text_color=PHONTRACER_THEME["primary"],
            hover_color=PHONTRACER_THEME["surface_hover"],
        )
        self.btn_detect_formant.pack(side=tk.LEFT, padx=(6, 8))
        ToolTip(self.btn_detect_formant, "根据当前发音人音频自动推荐共振峰分析上限")
        self.entry_formant_max_hz = ctk.CTkEntry(row_formant_max, width=65, justify="center", corner_radius=20, height=26)
        self.entry_formant_max_hz.insert(0, str(self.last_params.get('formant_max_hz', 5500.0)))
        self.entry_formant_max_hz.pack(side=tk.RIGHT)
        self.setup_entry_behavior(self.entry_formant_max_hz, 'formant_max_hz')
        self.setup_numeric_wheel_stepper(self.entry_formant_max_hz, 'formant_max_hz', step=250, value_type=float, formatter=lambda v: str(float(v)))

        # 共振峰参数 row 3: Window Length (0.025)
        row_formant_win = ctk.CTkFrame(self.formant_params_container, fg_color="transparent")
        row_formant_win.pack(fill=tk.X, padx=15, pady=4)
        ctk.CTkLabel(row_formant_win, text=" 窗长 (s):", image=self.icons.get("duration"), compound="left", text_color="#374151", font=self.font_main).pack(side=tk.LEFT)
        self.entry_formant_window_length = ctk.CTkEntry(row_formant_win, width=65, justify="center", corner_radius=20, height=26)
        self.entry_formant_window_length.insert(0, str(self.last_params.get('formant_window_length', 0.025)))
        self.entry_formant_window_length.pack(side=tk.RIGHT)
        self.setup_entry_behavior(self.entry_formant_window_length, 'formant_window_length')

        # 共振峰参数 row 4: Pre-emphasis (50)
        row_formant_pre = ctk.CTkFrame(self.formant_params_container, fg_color="transparent")
        row_formant_pre.pack(fill=tk.X, padx=15, pady=4)
        ctk.CTkLabel(row_formant_pre, text=" 预加重 (Hz):", image=self.icons.get("duration"), compound="left", text_color="#374151", font=self.font_main).pack(side=tk.LEFT)
        self.entry_formant_pre_emphasis = ctk.CTkEntry(row_formant_pre, width=65, justify="center", corner_radius=20, height=26)
        self.entry_formant_pre_emphasis.insert(0, str(self.last_params.get('formant_pre_emphasis', 50.0)))
        self.entry_formant_pre_emphasis.pack(side=tk.RIGHT)
        self.setup_entry_behavior(self.entry_formant_pre_emphasis, 'formant_pre_emphasis')

        # 共振峰参数 row 5: Sample Strategy ("整段11点" / "中段均值")
        row_formant_strategy = ctk.CTkFrame(self.formant_params_container, fg_color="transparent")
        row_formant_strategy.pack(fill=tk.X, padx=15, pady=4)
        ctk.CTkLabel(row_formant_strategy, text=" 采样策略:", image=self.icons.get("tag"), compound="left", text_color="#374151", font=self.font_main).pack(side=tk.LEFT)

        self.option_formant_sample_strategy = ctk.CTkOptionMenu(
            row_formant_strategy,
            values=["整段11点", "中段均值"],
            command=self.on_formant_strategy_change,
            width=100,
            height=28,
            corner_radius=PHONTRACER_RADII["control"],
            fg_color=PHONTRACER_THEME["surface_muted"],
            text_color=PHONTRACER_THEME["text_primary"],
            button_color=PHONTRACER_THEME["surface_muted"],
            button_hover_color=PHONTRACER_THEME["surface_hover"],
        )
        self.option_formant_sample_strategy.set(self.last_params.get('formant_sample_strategy', '整段11点'))
        self.option_formant_sample_strategy.pack(side=tk.RIGHT)
        apply_custom_arrow(self.option_formant_sample_strategy)

        # 共振峰参数 row 6: Show F3 Toggle ("显示/导出 F3")
        row_formant_f3 = ctk.CTkFrame(self.formant_params_container, fg_color="transparent")
        row_formant_f3.pack(fill=tk.X, padx=15, pady=4)
        ctk.CTkLabel(row_formant_f3, text=" F3:", image=self.icons.get("tag"), compound="left", text_color="#374151", font=self.font_main).pack(side=tk.LEFT)

        self.var_show_f3 = ctk.BooleanVar(value=bool(self.last_params.get("show_f3", False)))
        self.switch_show_f3 = ctk.CTkSwitch(
            row_formant_f3,
            text="显示/导出",
            variable=self.var_show_f3,
            command=self.on_show_f3_toggle,
            font=self.font_main,
            progress_color="#10B981",
            text_color="#374151"
        )
        self.switch_show_f3.pack(side=tk.RIGHT)

        self.lbl_param_validation_hint = ctk.CTkLabel(
            self.params_content_frame,
            text="",
            text_color=PHONTRACER_THEME["danger_text"],
            font=ctk.CTkFont(family=self.font_family, size=11),
            anchor="w",
            justify="left",
            wraplength=240,
        )

        self.row_trim = ctk.CTkFrame(self.params_content_frame, fg_color="transparent")
        self.row_trim.pack(fill=tk.X, padx=15, pady=(10, 15))
        self.lbl_trim_icon = ctk.CTkLabel(self.row_trim, text="", image=self.icons.get("trim"))
        self.lbl_trim_icon.pack(side=tk.LEFT, padx=(0, 5))
        self.switch_trim_silence = ctk.CTkSwitch(self.row_trim, text="开启边缘静音裁切", font=self.font_main,
                                                 progress_color="#10B981", text_color="#374151", command=self.on_trim_silence_toggle)
        self.switch_trim_silence.pack(side=tk.LEFT)
        self.switch_trim_silence.select()

        self.row_export_rule = ctk.CTkFrame(self.params_content_frame, fg_color="transparent")
        self.row_export_rule.pack(fill=tk.X, padx=15, pady=(0, 15))
        ctk.CTkLabel(self.row_export_rule, text=" 导出编号:", image=self.icons.get("tag"), compound="left", text_color="#374151", font=self.font_main).pack(side=tk.LEFT)
        export_rule_opts = ctk.CTkFrame(self.row_export_rule, fg_color="transparent")
        export_rule_opts.pack(side=tk.LEFT, padx=(10, 0))

        def on_export_rule_change():
            if hasattr(self, 'tree_panel') and self.tree_panel:
                self.tree_panel.on_export_numbering_rule_changed()

        ctk.CTkRadioButton(
            export_rule_opts, text="全部连续", variable=self.export_numbering_rule_var,
            value="continuous", command=on_export_rule_change, font=self.font_main,
            radiobutton_width=18, radiobutton_height=18, width=0
        ).pack(side=tk.LEFT, padx=(0, 12))
        ctk.CTkRadioButton(
            export_rule_opts, text="每组重新标号", variable=self.export_numbering_rule_var,
            value="per_group", command=on_export_rule_change, font=self.font_main,
            radiobutton_width=18, radiobutton_height=18, width=0
        ).pack(side=tk.LEFT)

        # 全局应用按钮 (固定在底部)
        self.btn_apply_all = CTkReleaseButton(sidebar_frame, text="  全局应用", image=self.icons.get("check_white"),
                                              disabled_image=self.icons.get("check"), compound="left",
                                              command=self.recalculate_all_audio, corner_radius=PHONTRACER_RADII["control"], height=44, font=self.font_title,
                                              fg_color=PHONTRACER_THEME["primary"], hover_color=PHONTRACER_THEME["primary_hover"], text_color=PHONTRACER_THEME["text_on_primary"])
        self.btn_apply_all.pack(fill=tk.X, pady=(10, 15))
        ToolTip(self.btn_apply_all, "将当前全局参数重新应用到全部音频条目")

        # 实例化右侧树状面板 (先于中间面板初始化以确保正确的 pack 顺序)
        self.tree_panel = ProjectTreePanel(
            parent=self.root,
            icons=self.icons,
            tk_icons=self.tk_icons,
            items_dict=self.items,
            app_state_params=self.last_params,
            on_item_selected_callback=self.on_tree_item_selected,
            on_clear_canvas_callback=self.on_clear_canvas_callback,
            app=self
        )

        # 实例化中间画布面板 (最后初始化并 expand=True 以占据剩余空间)
        self.spectrogram_panel = SpectrogramPanel(
            parent=self.root,
            icons=self.icons,
            on_time_changed_callback=self.on_spectrogram_time_changed,
            on_auto_detect_callback=self.on_spectrogram_auto_detect,
            on_export_callback=self.on_export_callback,
            app=self
        )
        self.spectrogram_panel.switch_trim_silence = self.switch_trim_silence
        self._bind_global_shortcuts()
        self.sync_action_states()


    def sync_action_states(self):
        """集中同步主界面与语谱图工具栏所有操作按钮的可用状态。"""
        is_loading = bool(getattr(self, "_is_loading", False))
        items = getattr(self, "items", None)
        has_items = bool(items)
        speaker_manager = getattr(self, "speaker_manager", None)
        if speaker_manager is not None:
            try:
                speaker_count = len(speaker_manager.get_all_speakers())
            except Exception:
                speaker_count = len(getattr(speaker_manager, "speakers", {}) or {})
        else:
            speaker_count = 1

        btn_delete = getattr(self, "btn_delete_speaker", None)
        if btn_delete is not None:
            btn_delete.configure(state="normal" if (speaker_count > 1 and not is_loading) else "disabled")

        btn_rename = getattr(self, "btn_rename_speaker", None)
        if btn_rename is not None:
            btn_rename.configure(state="normal" if (speaker_count >= 1 and not is_loading) else "disabled")

        btn_apply_all = getattr(self, "btn_apply_all", None)
        if btn_apply_all is not None:
            btn_apply_all.configure(state="normal" if (has_items and not is_loading) else "disabled")

        panel = getattr(self, "spectrogram_panel", None)
        if panel is not None and hasattr(panel, "sync_toolbar_states"):
            panel.sync_toolbar_states(is_loading=is_loading, has_items=has_items)


    def _is_text_input_focused(self, event=None):
        root = getattr(self, "root", None)
        return is_text_input_focused(root, event)


    def _bind_global_shortcuts(self):
        if not hasattr(self, "root") or not self.root:
            return

        def _panel():
            return getattr(self, "spectrogram_panel", None)

        def on_space(event=None):
            p = _panel()
            if p and hasattr(p, "play_selected"):
                btn_play = getattr(p, "btn_play", None)
                if btn_play is not None and btn_play.cget("state") == "disabled":
                    return "break"
                p.play_selected()
                return "break"

        def on_eraser(event=None):
            p = _panel()
            if p and hasattr(p, "toggle_eraser_mode"):
                btn_eraser = getattr(p, "btn_eraser", None)
                if btn_eraser is not None and btn_eraser.cget("state") == "disabled":
                    return "break"
                p.toggle_eraser_mode()
                return "break"

        def on_undo(event=None):
            p = _panel()
            if p and getattr(p, "undo_stack", None) and hasattr(p, "undo_last_action"):
                btn_undo = getattr(p, "btn_undo", None)
                if btn_undo is not None and btn_undo.cget("state") == "disabled":
                    return "break"
                p.undo_last_action()
                return "break"

        def on_redo(event=None):
            p = _panel()
            if p and getattr(p, "redo_stack", None) and hasattr(p, "redo_last_action"):
                p.redo_last_action()
                return "break"

        def on_prev_boundary(event=None):
            p = _panel()
            if p and hasattr(p, "cycle_selected_boundary"):
                p.cycle_selected_boundary(-1)
                return "break"

        def on_next_boundary(event=None):
            p = _panel()
            if p and hasattr(p, "cycle_selected_boundary"):
                p.cycle_selected_boundary(1)
                return "break"

        def on_nudge_left(event=None):
            p = _panel()
            if p and hasattr(p, "nudge_selected_boundary"):
                p.nudge_selected_boundary(-1, event=event)
                return "break"

        def on_nudge_right(event=None):
            p = _panel()
            if p and hasattr(p, "nudge_selected_boundary"):
                p.nudge_selected_boundary(1, event=event)
                return "break"

        def on_nudge_left_fine(event=None):
            p = _panel()
            if p and hasattr(p, "nudge_selected_boundary"):
                p.nudge_selected_boundary(-1, step_sec=0.001)
                return "break"

        def on_nudge_right_fine(event=None):
            p = _panel()
            if p and hasattr(p, "nudge_selected_boundary"):
                p.nudge_selected_boundary(1, step_sec=0.001)
                return "break"

        def on_snap_zero(event=None):
            p = _panel()
            if p and hasattr(p, "snap_selected_boundary_to_zero_crossing"):
                p.snap_selected_boundary_to_zero_crossing()
                return "break"

        def on_zoom_in(event=None):
            p = _panel()
            if p and hasattr(p, "zoom_time_axis"):
                p.zoom_time_axis(1)
                return "break"

        def on_zoom_out(event=None):
            p = _panel()
            if p and hasattr(p, "zoom_time_axis"):
                p.zoom_time_axis(-1)
                return "break"

        def on_zoom_reset(event=None):
            p = _panel()
            if p and hasattr(p, "reset_time_zoom"):
                p.reset_time_zoom()
                return "break"

        def on_pan_left(event=None):
            p = _panel()
            if p and hasattr(p, "pan_time_axis"):
                p.pan_time_axis(-1)
                return "break"

        def on_pan_right(event=None):
            p = _panel()
            if p and hasattr(p, "pan_time_axis"):
                p.pan_time_axis(1)
                return "break"

        def on_pan_left_fine(event=None):
            p = _panel()
            if p and hasattr(p, "pan_time_axis"):
                p.pan_time_axis(-1, fine=True)
                return "break"

        def on_pan_right_fine(event=None):
            p = _panel()
            if p and hasattr(p, "pan_time_axis"):
                p.pan_time_axis(1, fine=True)
                return "break"

        def on_select_left(event=None):
            p = _panel()
            if p and hasattr(p, "adjust_playback_selection_by_key"):
                p.adjust_playback_selection_by_key(-1, event=event)
                return "break"

        def on_select_right(event=None):
            p = _panel()
            if p and hasattr(p, "adjust_playback_selection_by_key"):
                p.adjust_playback_selection_by_key(1, event=event)
                return "break"

        def on_clear_selection(event=None):
            p = _panel()
            if p and hasattr(p, "_clear_playback_selection"):
                p._clear_playback_selection()
                return "break"

        def on_playback_mode(mode_name):
            def _handler(event=None):
                p = _panel()
                if p and hasattr(p, "on_playback_range_changed"):
                    p.on_playback_range_changed(mode_name)
                    return "break"
            return _handler

        def on_step_point_prev(event=None):
            p = _panel()
            if p and hasattr(p, "step_selected_point"):
                p.step_selected_point(-1)
                return "break"

        def on_step_point_next(event=None):
            p = _panel()
            if p and hasattr(p, "step_selected_point"):
                p.step_selected_point(1)
                return "break"

        def on_erase_point(event=None):
            p = _panel()
            if p and hasattr(p, "toggle_selected_point"):
                p.toggle_selected_point("erase")
                return "break"

        def on_restore_point(event=None):
            p = _panel()
            if p and hasattr(p, "toggle_selected_point"):
                p.toggle_selected_point("restore")
                return "break"

        def on_toggle_point_return(event=None):
            if is_button_or_menu_focused(self.root, event):
                return None
            p = _panel()
            if p and hasattr(p, "toggle_selected_point") and (
                getattr(p, "eraser_mode", False) or getattr(p, "selected_point_index", None) is not None
            ):
                p.toggle_selected_point("toggle")
                return "break"
            return None

        def on_radius_dec(event=None):
            p = _panel()
            if p and hasattr(p, "adjust_erase_radius"):
                p.adjust_erase_radius(-2.0)
                return "break"

        def on_radius_inc(event=None):
            p = _panel()
            if p and hasattr(p, "adjust_erase_radius"):
                p.adjust_erase_radius(2.0)
                return "break"

        def on_fix_octave(event=None):
            p = _panel()
            if p and hasattr(p, "fix_octave_jump_at_selected_point"):
                p.fix_octave_jump_at_selected_point()
                return "break"

        shortcuts = [
            ("<space>", on_space),
            ("<KeyPress-e>", on_eraser),
            ("<KeyPress-E>", on_eraser),
            ("<Control-z>", on_undo),
            ("<Control-Z>", on_undo),
            ("<Control-y>", on_redo),
            ("<Control-Y>", on_redo),
            ("<bracketleft>", on_prev_boundary),
            ("<bracketright>", on_next_boundary),
            ("<Left>", on_nudge_left),
            ("<Right>", on_nudge_right),
            ("<Shift-Left>", on_nudge_left_fine),
            ("<Shift-Right>", on_nudge_right_fine),
            ("<Alt-s>", on_snap_zero),
            ("<Alt-S>", on_snap_zero),
            ("<Control-plus>", on_zoom_in),
            ("<Control-equal>", on_zoom_in),
            ("<Control-KP_Add>", on_zoom_in),
            ("<Control-minus>", on_zoom_out),
            ("<Control-KP_Subtract>", on_zoom_out),
            ("<Control-0>", on_zoom_reset),
            ("<Control-KP_0>", on_zoom_reset),
            ("<Control-Left>", on_pan_left),
            ("<Control-Right>", on_pan_right),
            ("<Control-Shift-Left>", on_pan_left_fine),
            ("<Control-Shift-Right>", on_pan_right_fine),
            ("<Control-Alt-Left>", on_select_left),
            ("<Control-Alt-Right>", on_select_right),
            ("<Escape>", on_clear_selection),
            ("<Alt-1>", on_playback_mode("自动")),
            ("<Alt-2>", on_playback_mode("选区")),
            ("<Alt-3>", on_playback_mode("当前字")),
            ("<Alt-4>", on_playback_mode("整段")),
            ("<Alt-Left>", on_step_point_prev),
            ("<Alt-Right>", on_step_point_next),
            ("<comma>", on_step_point_prev),
            ("<period>", on_step_point_next),
            ("<Delete>", on_erase_point),
            ("<BackSpace>", on_erase_point),
            ("<Alt-r>", on_restore_point),
            ("<Alt-R>", on_restore_point),
            ("<Return>", on_toggle_point_return),
            ("<Control-bracketleft>", on_radius_dec),
            ("<Control-bracketright>", on_radius_inc),
            ("<Alt-f>", on_fix_octave),
            ("<Alt-F>", on_fix_octave),
        ]
        bind_shortcut_map(self.root, shortcuts, focus_guard=self._is_text_input_focused)


    def set_status(self, text, color=PHONTRACER_THEME["success_text"][0], icon_key="status_success"):
        self.lbl_status.configure(text=f" {text}", text_color=color, image=self.icons.get(icon_key))


    def set_progress(self, val):
        self.progress_bar.set(val)


    def start_loading(self, text="正在处理..."):
        self._is_loading = True
        if getattr(self, '_progress_hide_timer', None) is not None:
            try:
                self.root.after_cancel(self._progress_hide_timer)
            except Exception:
                pass
            self._progress_hide_timer = None
        self.set_status(text, "#2563EB", "status_loading")
        self.progress_bar.set(0)
        if self.progress_bar.winfo_manager() == "":
            self.progress_bar.pack(fill=tk.X, padx=(0, 15), pady=(0, 8))
        self.sync_action_states()


    def stop_loading(self, text="完成"):
        self._is_loading = False
        if getattr(self, '_progress_hide_timer', None) is not None:
            try:
                self.root.after_cancel(self._progress_hide_timer)
            except Exception:
                pass
            self._progress_hide_timer = None
        self.set_progress(1.0)
        self.set_status(text, PHONTRACER_THEME["success_text"][0], "status_success")
        self._progress_hide_timer = self.root.after(1500, lambda: self.progress_bar.pack_forget())
        self.sync_action_states()


    def _make_scrollable_auto(self, scrollable_frame):
        """
        使 CTkScrollableFrame 的滚动条仅在内容溢出时显示。
        """
        scrollbar = scrollable_frame._scrollbar
        orig_set = scrollbar.set

        def auto_set(low, high):
            if not scrollbar.winfo_exists():
                return
            if float(low) <= 0.0 and float(high) >= 1.0:
                if bool(scrollbar.winfo_manager()):
                    scrollbar.grid_remove()
            else:
                if not bool(scrollbar.winfo_manager()):
                    scrollbar.grid()
            orig_set(low, high)

        scrollbar.set = auto_set
        # 初始检查一次，增加 winfo_exists 保护
        def check_initial():
            if scrollbar.winfo_exists():
                try:
                    scrollbar.set(*scrollbar.get())
                except Exception:
                    pass
        self.root.after(100, check_initial)


    def setup_entry_behavior(self, entry, param_key):
        def on_enter(e):
            if getattr(entry, "_validation_invalid", False):
                entry.configure(border_color=PHONTRACER_THEME["danger"], border_width=2)
            else:
                entry.configure(border_color=PHONTRACER_THEME["primary"], border_width=2)
        def on_leave(e):
            try:
                focused = self.root.focus_get()
            except Exception:
                focused = None
            inner = getattr(entry, "_entry", None)
            if focused is None or focused not in (entry, inner):
                if getattr(entry, "_validation_invalid", False):
                    entry.configure(border_color=PHONTRACER_THEME["danger"], border_width=2)
                else:
                    entry.configure(border_color=PHONTRACER_THEME["border_strong"], border_width=1)
        def on_focus_in(e):
            if hasattr(self, "_cancel_param_rollback_timer"):
                self._cancel_param_rollback_timer(param_key)
            if getattr(entry, "_validation_invalid", False):
                entry.configure(border_color=PHONTRACER_THEME["danger"], border_width=2)
            else:
                entry.configure(border_color=PHONTRACER_THEME["primary"], border_width=2)
            entry._last_val = entry.get()
        def on_focus_out(e):
            current_val = entry.get()
            if hasattr(entry, '_last_val') and current_val == entry._last_val and not getattr(entry, "_validation_invalid", False):
                entry.configure(border_color=PHONTRACER_THEME["border_strong"], border_width=1)
                return
            if param_key in ['pts', 'db', 'skip_front', 'pitch_floor', 'pitch_ceiling', 'voicing_threshold', 'formant_max_hz', 'formant_count', 'formant_window_length', 'formant_pre_emphasis']:
                self.on_param_change()
            if getattr(entry, "_validation_invalid", False):
                entry.configure(border_color=PHONTRACER_THEME["danger"], border_width=2)
            else:
                entry.configure(border_color=PHONTRACER_THEME["border_strong"], border_width=1)

        entry.bind("<Enter>", on_enter)
        entry.bind("<Leave>", on_leave)
        entry.bind("<FocusIn>", on_focus_in)
        entry.bind("<FocusOut>", on_focus_out)
        entry.bind("<Return>", lambda e: self.root.focus_set())
        bind_text_context_menu(entry)


    def setup_numeric_wheel_stepper(self, entry, param_key, step, value_type=int, min_value=None, max_value=None, formatter=None):
        def on_wheel(event):
            if self.root.focus_get() not in (entry, getattr(entry, '_entry', None)):
                return
            event_num = getattr(event, "num", None)
            if event_num == 4:
                direction = 1
            elif event_num == 5:
                direction = -1
            else:
                direction = 1 if getattr(event, "delta", 0) > 0 else -1

            try:
                val = value_type(entry.get())
            except Exception:
                val = value_type(self.last_params[param_key])

            new_val = val + direction * step

            if param_key == 'pitch_floor':
                try:
                    ceiling = int(self.entry_pitch_ceiling.get())
                except Exception:
                    ceiling = int(self.last_params['pitch_ceiling'])
                effective_min = min_value if min_value is not None else 40
                effective_max = ceiling - 25
                if new_val < effective_min:
                    new_val = effective_min
                if new_val > effective_max:
                    new_val = effective_max
            elif param_key == 'pitch_ceiling':
                try:
                    floor = int(self.entry_pitch_floor.get())
                except Exception:
                    floor = int(self.last_params['pitch_floor'])
                effective_max = max_value if max_value is not None else 1000
                effective_min = floor + 25
                if new_val > effective_max:
                    new_val = effective_max
                if new_val < effective_min:
                    new_val = effective_min
            elif param_key == 'formant_max_hz':
                effective_min = min_value if min_value is not None else 3000
                effective_max = max_value if max_value is not None else 9000
                if new_val < effective_min:
                    new_val = effective_min
                if new_val > effective_max:
                    new_val = effective_max
            else:
                if min_value is not None and new_val < min_value:
                    new_val = min_value
                if max_value is not None and new_val > max_value:
                    new_val = max_value

            entry.delete(0, tk.END)
            formatted = formatter(new_val) if formatter else str(new_val)
            entry.insert(0, formatted)
            entry._last_val = formatted

            timer_attr = f"_wheel_timer_{param_key}"
            timer = getattr(self, timer_attr, None)
            if timer:
                self.root.after_cancel(timer)

            def do_apply():
                curr_item = getattr(self, 'spectrogram_panel', None) and self.spectrogram_panel.current_item
                if param_key in ['pitch_floor', 'pitch_ceiling']:
                    if curr_item:
                        try:
                            pitch_overrides = {
                                'pitch_floor': int(self.entry_pitch_floor.get()),
                                'pitch_ceiling': int(self.entry_pitch_ceiling.get()),
                                'voicing_threshold': float(self.entry_voicing_threshold.get())
                            }
                        except Exception:
                            pitch_overrides = None
                        self.recalculate_current_item(
                            recompute_pitch=True,
                            preserve_bounds=True,
                            completion_text="当前条目 F0 范围已应用",
                            param_overrides=pitch_overrides
                        )
                    else:
                        self.on_param_change(recalculate_current=False)
                        self.recalculate_all_audio(recompute_pitch=True, only_pitch_changed=True)
                elif param_key == 'formant_max_hz' and curr_item:
                    try:
                        formant_overrides = {
                            'formant_max_hz': float(self.entry_formant_max_hz.get()),
                            'formant_count': int(self.entry_formant_count.get()),
                            'formant_window_length': float(self.entry_formant_window_length.get()),
                            'formant_pre_emphasis': float(self.entry_formant_pre_emphasis.get()),
                            'formant_sample_strategy': curr_item.get('formant_sample_strategy', self.last_params.get('formant_sample_strategy', '整段11点')),
                            'analysis_mode': curr_item.get('analysis_mode', self.last_params.get('analysis_mode', 'f0'))
                        }
                    except Exception:
                        formant_overrides = None
                    self.recalculate_current_item(
                        recompute_formant_only=True,
                        completion_text="当前条目共振峰参数已应用",
                        param_overrides=formant_overrides
                    )
                else:
                    self.on_param_change()

            setattr(self, timer_attr, self.root.after(300, do_apply))
            return "break"

        entry.bind("<MouseWheel>", on_wheel)
        entry.bind("<Button-4>", on_wheel)
        entry.bind("<Button-5>", on_wheel)


