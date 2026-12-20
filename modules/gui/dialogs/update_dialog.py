import logging
import tkinter as tk
from tkinter import messagebox
import customtkinter as ctk
import webbrowser
from modules.updater import save_ignored_version, validate_release_url
from modules.version import APP_NAME, __version__
from modules.gui.theme_tokens import PHONTRACER_THEME
from modules.ui_widgets import (
    configure_accessible_dialog,
    configure_dialog_shell,
    build_dialog_footer,
    fit_and_center_dialog,
)

logger = logging.getLogger(__name__)

class UpdateDialog(ctk.CTkToplevel):
    def __init__(self, parent, info, is_manual=False):
        super().__init__(parent)
        self.parent = parent
        self.info = info if isinstance(info, dict) else {}
        self.latest_version = self.info.get("latest_version", "")
        raw_download_url = self.info.get("download_url", "")
        self.download_url = raw_download_url if validate_release_url(raw_download_url) else ""
        self._has_valid_download_url = bool(self.download_url)
        self.changelog = self.info.get("changelog", "")
        self.publish_date = self.info.get("publish_date", "")
        self.is_manual = is_manual

        configure_dialog_shell(
            self,
            parent,
            subtitle="检查更新",
            resizable=(True, True),
            fg_color=PHONTRACER_THEME["surface_card"],
            accent_color=PHONTRACER_THEME["primary"],
        )
        self.setup_ui()

    def setup_ui(self):
        # 3. 底部按钮区域（优先锚定在底部，左侧忽略/稍后、右侧立即下载）
        footer = build_dialog_footer(
            self,
            extra_left_buttons=[
                {
                    "text": "忽略此版本",
                    "width": 100,
                    "fg_color": "transparent",
                    "text_color": ("#64748B", "#94A3B8"),
                    "hover_color": ("#F1F5F9", "#1E293B"),
                    "border_width": 1,
                    "border_color": ("#CBD5E1", "#334155"),
                    "font": ctk.CTkFont(family="Microsoft YaHei", size=13),
                    "command": self.ignore_version,
                }
            ],
            secondary_text="稍后再说",
            secondary_command=self.destroy,
            primary_text=" 立即前往下载",
            primary_command=self.open_download_url,
            secondary_width=100,
            primary_width=150,
            height=36,
            corner_radius=18,
            font=ctk.CTkFont(family="Microsoft YaHei", size=13),
            primary_font=ctk.CTkFont(family="Microsoft YaHei", size=13, weight="bold"),
            padx=25,
            pady=(12, 18),
            show_divider=True,
        )
        self.btn_ignore = footer["extra_left_buttons"][0]
        self.btn_later = footer["secondary_button"]
        self.btn_update = footer["primary_button"]
        if not self._has_valid_download_url:
            self.btn_update.configure(state="disabled")

        # 1. 顶部标题区域
        title_frame = ctk.CTkFrame(self, fg_color="transparent")
        title_frame.pack(fill="x", padx=25, pady=(20, 10))
        
        lbl_title = ctk.CTkLabel(
            title_frame, 
            text="发现新版本！", 
            font=ctk.CTkFont(family="Microsoft YaHei", size=18, weight="bold"),
            text_color=("#111827", "#F9FAFB"),
            anchor="w"
        )
        lbl_title.pack(fill="x")
        
        # 版本比对信息
        version_text = f"当前版本：V{__version__}   ➔   最新版本：{self.latest_version}"
        if self.publish_date:
            version_text += f" ({self.publish_date})"
            
        lbl_version = ctk.CTkLabel(
            title_frame,
            text=version_text,
            font=ctk.CTkFont(family="Microsoft YaHei", size=12),
            text_color=("#4B5563", "#9CA3AF"),
            anchor="w"
        )
        lbl_version.pack(fill="x", pady=(5, 0))

        # 2. 更新日志显示区
        log_frame = ctk.CTkFrame(self, fg_color=("#FFFFFF", "#262930"), corner_radius=8, border_width=1, border_color=("#E5E7EB", "#374151"))
        log_frame.pack(fill="both", expand=True, padx=25, pady=10)
        
        lbl_log_title = ctk.CTkLabel(
            log_frame,
            text=" 更新日志：",
            font=ctk.CTkFont(family="Microsoft YaHei", size=12, weight="bold"),
            text_color=("#374151", "#E5E7EB"),
            anchor="w"
        )
        lbl_log_title.pack(fill="x", padx=15, pady=(10, 5))
        
        txt_changelog = ctk.CTkTextbox(
            log_frame,
            font=ctk.CTkFont(family="Microsoft YaHei", size=12),
            fg_color="transparent",
            text_color=("#4B5563", "#D1D5DB"),
            wrap="word",
            activate_scrollbars=True
        )
        txt_changelog.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        
        # 格式化并填入更新日志
        changelog_content = self.changelog.strip() if isinstance(self.changelog, str) and self.changelog.strip() else "无详细更新日志说明。"
        txt_changelog.insert("1.0", changelog_content)
        txt_changelog.configure(state="disabled") # 只读

        fit_and_center_dialog(
            self,
            self.parent,
            preferred_width=500,
            preferred_height=450,
            min_width=440,
            min_height=380,
            pad_y=12,
        )


    def open_download_url(self):
        """调用默认浏览器打开下载地址"""
        if not validate_release_url(self.download_url):
            logger.warning("阻止打开无效或不受信任的更新下载地址")
            try:
                messagebox.showwarning(
                    "安全提示",
                    "检测到无效或不受信任的更新下载地址，已阻止打开。",
                    parent=self,
                )
            except Exception:
                pass
            self.destroy()
            return
        webbrowser.open(self.download_url)
        self.destroy()

    def ignore_version(self):
        """保存被忽略的版本，关闭弹窗"""
        if self.latest_version:
            save_ignored_version(self.latest_version)
        self.destroy()
