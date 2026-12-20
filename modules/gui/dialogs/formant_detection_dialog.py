import tkinter as tk
import customtkinter as ctk
from modules.gui.theme_tokens import PHONTRACER_THEME
from modules.ui_widgets import (
    configure_accessible_dialog,
    configure_dialog_shell,
    build_dialog_footer,
    fit_and_center_dialog,
)

class FormantDetectionDialog(ctk.CTkToplevel):
    def __init__(self, parent, app, voiced_duration, insufficient_data, reco_params, anti_params, fine_params, apply_scope="global"):
        super().__init__(parent)
        self.parent = parent
        self.app = app
        self.voiced_duration = voiced_duration
        self.insufficient_data = insufficient_data
        self.reco_params = reco_params
        self.anti_params = anti_params
        self.fine_params = fine_params
        self.apply_scope = apply_scope

        configure_dialog_shell(
            self,
            parent,
            subtitle="估计共振峰最佳参数与建议范围",
            resizable=(True, True),
            fg_color=PHONTRACER_THEME["surface_card"],
            accent_color=PHONTRACER_THEME["primary"],
        )

        self._scroll_container = configure_accessible_dialog(self, 620, 610, scrollable=True, center_on=parent)

        self.font_title = ctk.CTkFont(family="Microsoft YaHei", size=15, weight="bold")
        self.font_subtitle = ctk.CTkFont(family="Microsoft YaHei", size=13, weight="bold")
        self.font_main = ctk.CTkFont(family="Microsoft YaHei", size=13)
        self.font_small = ctk.CTkFont(family="Microsoft YaHei", size=12)

        self.setup_ui()

    def setup_ui(self):
        # 底部操作栏优先锚定在底部，确保高 DPI 下不被裁切（左取消、右主操作）
        r_max_hz, r_count, r_win, r_pre, _ = self.reco_params
        footer = build_dialog_footer(
            self,
            secondary_text="取消",
            secondary_command=self.destroy,
            primary_text="应用推荐参数",
            primary_command=lambda h=r_max_hz, c=r_count, w=r_win, p=r_pre: self.apply_and_close(h, c, w, p),
            secondary_width=100,
            primary_width=140,
            height=36,
            corner_radius=18,
            font=self.font_main,
            primary_font=self.font_subtitle,
            padx=28,
            pady=(12, 14),
            show_divider=True,
            fg_color=("#F8FAFC", "#161A22"),
        )
        self.btn_cancel = footer["secondary_button"]
        self.btn_apply_recommended = footer["primary_button"]

        # 主卡片容器
        card = ctk.CTkFrame(self, fg_color="transparent")
        card.pack(fill="both", expand=True, padx=20, pady=(10, 8))

        # 头部标题
        lbl_title = ctk.CTkLabel(
            card,
            text="基于样本发音评估共振峰最佳参数",
            font=self.font_title,
            text_color=("#111827", "#F9FAFB")
        )
        lbl_title.pack(pady=(6, 10))

        # 基本统计数据
        features_frame = ctk.CTkFrame(card, fg_color=("#F9FAFB", "#262930"), corner_radius=8, border_width=1, border_color=("#E5E7EB", "#374151"))
        features_frame.pack(fill="x", padx=15, pady=(0, 10))

        lbl_dur_title = ctk.CTkLabel(features_frame, text="有效分析段时长: ", font=self.font_small, text_color=("#6B7280", "#9CA3AF"))
        lbl_dur_title.grid(row=0, column=0, padx=(15, 5), pady=8, sticky="w")
        lbl_dur_val = ctk.CTkLabel(features_frame, text=f"{self.voiced_duration:.2f} 秒", font=self.font_small, text_color=("#374151", "#E5E7EB"))
        lbl_dur_val.grid(row=0, column=1, padx=5, pady=8, sticky="w")

        # 建议与简短理由横条
        reason_frame = ctk.CTkFrame(card, fg_color=("#ECFDF5", "#064E3B"), corner_radius=8, border_width=1, border_color=("#A7F3D0", "#047857"))
        reason_frame.pack(fill="x", padx=15, pady=(0, 12))
        
        if self.insufficient_data:
            reason_text = "提示：当前条目有效时长短于 0.5s，建议结合同发音人更多样本综合确定参数。"
            reason_color = ("#D97706", "#F59E0B")
            reason_frame.configure(fg_color=("#FFFBEB", "#451A03"), border_color=("#FDE68A", "#D97706"))
        else:
            reason_text = "系统已对发音片段的不同参数网格进行提取质量评分，\n现生成以下三档优化共振峰追踪参数："
            reason_color = ("#047857", "#10B981")
            reason_frame.configure(fg_color=("#ECFDF5", "#064E3B"), border_color=("#A7F3D0", "#047857"))

        lbl_reason = ctk.CTkLabel(
            reason_frame,
            text=reason_text,
            font=self.font_main,
            text_color=reason_color,
            justify="left"
        )
        lbl_reason.pack(padx=15, pady=8, fill="x")

        # 三档推荐
        options = [
            {
                "id": "anti",
                "name": "低上限复核档 (保留低位 F1/F2)",
                "params": self.anti_params,
                "desc": "稍长窗长与偏低分析上限，适合复核低位 F1/F2 是否被漏掉。",
                "is_primary": False
            },
            {
                "id": "reco",
                "name": "系统推荐档 (综合评分最高)",
                "params": self.reco_params,
                "desc": "最均衡的质量评分与提取率，适合大部分元音绘图研究。",
                "is_primary": True
            },
            {
                "id": "fine",
                "name": "高分辨率档 (保留更多时间细节)",
                "params": self.fine_params,
                "desc": "较短窗长或略高频率，能在评分无显著退化下提供更多瞬态细节。",
                "is_primary": False
            }
        ]

        for opt in options:
            p_max_hz, p_count, p_win, p_pre, p_score = opt["params"]
            
            opt_frame = ctk.CTkFrame(card, fg_color=("#FFFFFF", "#262930"), corner_radius=10, border_width=1, border_color=("#E5E7EB", "#374151"))
            opt_frame.pack(fill="x", padx=15, pady=5)

            # 配置网格列权重，确保右侧应用按钮有固定宽度不被挤压，左侧信息区自适应
            opt_frame.grid_columnconfigure(0, weight=1)
            opt_frame.grid_columnconfigure(1, weight=0)
            opt_frame.grid_rowconfigure(0, weight=1)

            # 左侧信息区：在网格第0列，占用剩下的自适应空间
            info_frame = ctk.CTkFrame(opt_frame, fg_color="transparent")
            info_frame.grid(row=0, column=0, sticky="nsew", padx=12, pady=10)

            lbl_opt_title = ctk.CTkLabel(
                info_frame,
                text=opt["name"],
                font=self.font_subtitle,
                text_color=("#1F2937", "#E5E7EB") if not opt["is_primary"] else ("#2563EB", "#60A5FA")
            )
            lbl_opt_title.pack(anchor="w")

            param_text = f"分析上限: {int(p_max_hz)} Hz | 窗长: {p_win:.3f} s | 预加重: {int(p_pre)} Hz"
            lbl_opt_val = ctk.CTkLabel(
                info_frame,
                text=param_text,
                font=ctk.CTkFont(family="Consolas", size=12, weight="bold"),
                text_color=("#111827", "#F9FAFB")
            )
            lbl_opt_val.pack(anchor="w", pady=(2, 2))

            lbl_opt_desc = ctk.CTkLabel(
                info_frame,
                text=f"{opt['desc']} (质量得分: {p_score:.2f})",
                font=self.font_small,
                text_color=("#6B7280", "#9CA3AF"),
                wraplength=380,
                justify="left"
            )
            lbl_opt_desc.pack(anchor="w")

            # 右侧应用按钮：在网格第1列
            if opt["is_primary"]:
                btn_color = "#2563EB"
                hover_color = "#1D4ED8"
                text_color = "white"
                btn_text = "应用此参数"
            else:
                btn_color = ("#F3F4F6", "#374151")
                hover_color = ("#E5E7EB", "#4B5563")
                text_color = ("#1F2937", "#E5E7EB")
                btn_text = "应用"

            btn_apply = ctk.CTkButton(
                opt_frame,
                text=btn_text,
                font=self.font_subtitle,
                width=120,
                height=34,
                corner_radius=17,
                fg_color=btn_color,
                hover_color=hover_color,
                text_color=text_color,
                command=lambda h=p_max_hz, c=p_count, w=p_win, p=p_pre: self.apply_and_close(h, c, w, p)
            )
            btn_apply.grid(row=0, column=1, sticky="e", padx=15, pady=15)

        lbl_notice = ctk.CTkLabel(
            card,
            text="提示：分析上限是 Praat Burg 的 LPC 搜索上限，不是 F2 的显示上限。调高后轨迹可能换到高阶共振峰，应用后仍需对照声谱图复核。",
            font=self.font_small,
            text_color=("#6B7280", "#9CA3AF"),
            wraplength=540,
            justify="left"
        )
        lbl_notice.pack(fill="x", padx=20, pady=(8, 0))

        # 动态自适应高 DPI 尺寸并相对父窗口居中
        fit_and_center_dialog(
            self,
            self.parent,
            preferred_width=620,
            preferred_height=610,
            min_width=560,
            min_height=520,
            pad_y=12,
        )


    def apply_and_close(self, max_hz, count, window_length, pre_emphasis):
        self.destroy()
        # 异步应用参数，刷新界面
        self.app.root.after(50, lambda: self.app.apply_formant_params(max_hz, count, window_length, pre_emphasis, scope=self.apply_scope))
