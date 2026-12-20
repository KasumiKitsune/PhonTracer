"""
独立音频批处理按需 TextGrid 标注层映射对话框。
仅在批处理导入遇到非标准层名、仅含标记点层或存在起点/重叠/越界注意事项时弹出，
一次配置即可应用到整批文件，全程零技术黑话。
"""
import os
import tkinter as tk
from tkinter import messagebox
import customtkinter as ctk

from modules.ui_widgets import CTkReleaseButton

_AUTO_CHAR_OPTION = "自动切分"
_DEFAULT_GROUP_OPTION = "默认分组"


def build_tier_display_maps(doc):
    """将文档中的层列表转换为亲切的下拉展示名称，标记点层附带“（标记点）”。"""
    display_to_name = {}
    name_to_display = {}
    ordered_displays = []
    used = set()
    tiers = getattr(doc, "tiers", None) or []
    for idx, tier in enumerate(tiers):
        t_name = str(getattr(tier, "name", "") or f"层 {idx + 1}")
        t_kind = getattr(tier, "kind", "interval")
        base = f"{t_name}（标记点）" if t_kind == "point" else t_name
        disp = base
        if disp in used:
            disp = f"{base} ({idx + 1})"
        used.add(disp)
        display_to_name[disp] = t_name
        if t_name not in name_to_display:
            name_to_display[t_name] = disp
        ordered_displays.append(disp)
    return ordered_displays, display_to_name, name_to_display


class TextGridBatchMappingDialog(ctk.CTkToplevel):
    """独立音频批处理 TextGrid 层映射与示例预览弹窗。"""

    def __init__(
        self,
        parent,
        sample_doc,
        *,
        total_files: int = 1,
        non_clean_count: int = 1,
        aggregate_flags: dict | None = None,
    ):
        super().__init__(parent)
        self.parent = parent
        self.sample_doc = sample_doc
        self.total_files = max(1, int(total_files))
        self.non_clean_count = max(0, int(non_clean_count))
        self.aggregate_flags = dict(aggregate_flags or {})
        self.result = None

        self.title("PhonTracer - 批量标注层确认")
        self.resizable(False, False)
        self.configure(fg_color=("#FFFFFF", "#1A1D24"))

        self._ordered_displays, self._display_to_name, self._name_to_display = build_tier_display_maps(sample_doc)
        diag = getattr(sample_doc, "diagnostics", None)

        self._has_overlaps = bool(
            self.aggregate_flags.get("has_overlaps")
            or (
                diag is not None
                and (getattr(diag, "overlap_count", 0) > 0 or getattr(diag, "tiny_overlap_count", 0) > 0)
            )
        )
        self._has_nonzero_start = bool(
            self.aggregate_flags.get("has_nonzero_start")
            or (diag is not None and getattr(diag, "has_nonzero_xmin", False))
        )
        self._has_exceeds = bool(
            self.aggregate_flags.get("has_exceeds")
            or (diag is not None and getattr(diag, "exceeds_audio_count", 0) > 0)
        )

        self._has_any_check = self._has_overlaps or self._has_nonzero_start or self._has_exceeds

        w = 540
        h = 505 if self._has_any_check else 468
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        x = (sw - w) // 2
        y = (sh - h) // 2
        self.geometry(f"{w}x{h}+{x}+{y}")

        self.transient(parent)
        self.grab_set()
        self.focus_set()

        self._setup_ui()
        self._refresh_preview()

        self.bind("<Escape>", lambda _e: self._on_cancel())
        self.protocol("WM_DELETE_WINDOW", self._on_cancel)
        self.lift()
        self.focus_force()

    def _setup_ui(self):
        # 顶部 4px 品牌蓝装饰条
        ctk.CTkFrame(self, height=4, fg_color="#2563EB", corner_radius=0).pack(side=tk.TOP, fill=tk.X)

        # 底部操作栏（优先 pack side=BOTTOM，确保不被挤压）
        footer = ctk.CTkFrame(self, fg_color=("#FFFFFF", "#1A1D24"), corner_radius=0)
        footer.pack(side=tk.BOTTOM, fill=tk.X, padx=22, pady=(8, 16))

        btn_confirm = CTkReleaseButton(
            footer,
            text="应用到整批并导入",
            width=148,
            height=36,
            corner_radius=18,
            fg_color="#2563EB",
            hover_color="#1D4ED8",
            text_color="#FFFFFF",
            font=("Microsoft YaHei", 13, "bold"),
            command=self._on_confirm,
        )
        btn_confirm.pack(side=tk.RIGHT)

        btn_cancel = CTkReleaseButton(
            footer,
            text="取消",
            width=84,
            height=36,
            corner_radius=18,
            fg_color=("#F3F4F6", "#374151"),
            hover_color=("#E5E7EB", "#4B5563"),
            text_color=("#4B5563", "#D1D5DB"),
            font=("Microsoft YaHei", 13),
            command=self._on_cancel,
        )
        btn_cancel.pack(side=tk.RIGHT, padx=(0, 10))

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill=tk.BOTH, expand=True, padx=22, pady=(14, 4))

        # 标题与副标题
        ctk.CTkLabel(
            body,
            text="确认批量标注层设置",
            font=("Microsoft YaHei", 16, "bold"),
            text_color=("#111827", "#F9FAFB"),
            anchor="w",
        ).pack(fill=tk.X)

        sample_name = os.path.basename(getattr(self.sample_doc, "path", "") or "")
        subtitle = f"共 {self.total_files} 个标注文件，当前设置将一次性应用到整批文件"
        if sample_name:
            short_name = sample_name if len(sample_name) <= 26 else sample_name[:23] + "…"
            subtitle += f"（示例：{short_name}）"
        ctk.CTkLabel(
            body,
            text=subtitle,
            font=("Microsoft YaHei", 12),
            text_color=("#6B7280", "#9CA3AF"),
            anchor="w",
        ).pack(fill=tk.X, pady=(3, 10))

        # 柔和智能提示胶囊
        self.notice_pill = ctk.CTkFrame(
            body,
            corner_radius=10,
            border_width=1,
            fg_color=("#FFFBEB", "#451A03"),
            border_color=("#FDE68A", "#92400E"),
        )
        self.notice_pill.pack(fill=tk.X, pady=(0, 10))
        self.notice_label = ctk.CTkLabel(
            self.notice_pill,
            text="",
            font=("Microsoft YaHei", 12),
            text_color=("#B45309", "#FCD34D"),
            justify=tk.LEFT,
            anchor="w",
            wraplength=468,
        )
        self.notice_label.pack(fill=tk.X, padx=12, pady=7)

        # 卡片 1：标注层映射
        tier_card = ctk.CTkFrame(
            body,
            fg_color=("#F9FAFB", "#161A22"),
            corner_radius=10,
            border_width=1,
            border_color=("#E5E7EB", "#2D3548"),
        )
        tier_card.pack(fill=tk.X, pady=(0, 10))
        tier_card.grid_columnconfigure(0, weight=0)
        tier_card.grid_columnconfigure(1, weight=1)

        word_values = list(self._ordered_displays) if self._ordered_displays else ["（无可用层）"]
        char_values = [_AUTO_CHAR_OPTION] + list(self._ordered_displays)
        group_values = [_DEFAULT_GROUP_OPTION] + list(self._ordered_displays)

        rec_word = getattr(self.sample_doc, "recommended_word_tier", None)
        rec_char = getattr(self.sample_doc, "recommended_char_tier", None)
        rec_group = getattr(self.sample_doc, "recommended_group_tier", None)

        self.word_var = ctk.StringVar(value=self._name_to_display.get(rec_word, word_values[0]))
        self.char_var = ctk.StringVar(
            value=self._name_to_display.get(rec_char, _AUTO_CHAR_OPTION) if rec_char else _AUTO_CHAR_OPTION
        )
        self.group_var = ctk.StringVar(
            value=self._name_to_display.get(rec_group, _DEFAULT_GROUP_OPTION) if rec_group else _DEFAULT_GROUP_OPTION
        )

        opt_style = dict(
            height=30,
            corner_radius=8,
            font=("Microsoft YaHei", 12),
            dropdown_font=("Microsoft YaHei", 12),
            fg_color=("#FFFFFF", "#262930"),
            button_color=("#E5E7EB", "#374151"),
            button_hover_color=("#D1D5DB", "#4B5563"),
            text_color=("#111827", "#F3F4F6"),
            dropdown_fg_color=("#FFFFFF", "#1F2430"),
            dropdown_text_color=("#111827", "#F3F4F6"),
            dropdown_hover_color=("#EFF6FF", "#2B3448"),
        )

        rows = [
            ("词条层", self.word_var, word_values),
            ("单字切分层", self.char_var, char_values),
            ("分组层", self.group_var, group_values),
        ]
        for row_idx, (label_text, var, values) in enumerate(rows):
            pad_top = 10 if row_idx == 0 else 4
            pad_bot = 10 if row_idx == len(rows) - 1 else 4
            ctk.CTkLabel(
                tier_card,
                text=label_text,
                font=("Microsoft YaHei", 12, "bold"),
                text_color=("#374151", "#D1D5DB"),
                width=78,
                anchor="w",
            ).grid(row=row_idx, column=0, padx=(14, 10), pady=(pad_top, pad_bot), sticky="w")
            ctk.CTkOptionMenu(
                tier_card,
                values=values,
                variable=var,
                command=lambda _v: self._refresh_preview(),
                **opt_style,
            ).grid(row=row_idx, column=1, padx=(0, 14), pady=(pad_top, pad_bot), sticky="ew")

        # 按需修正复选框（平时无问题时不显示）
        self.fix_overlaps_var = ctk.BooleanVar(value=True)
        self.shift_start_var = ctk.BooleanVar(value=False)
        self.clamp_audio_var = ctk.BooleanVar(value=True)

        if self._has_any_check:
            chk_row = ctk.CTkFrame(body, fg_color="transparent")
            chk_row.pack(fill=tk.X, pady=(0, 10))
            chk_style = dict(
                checkbox_width=16,
                checkbox_height=16,
                corner_radius=4,
                border_width=2,
                fg_color="#2563EB",
                hover_color="#1D4ED8",
                text_color=("#374151", "#E5E7EB"),
                font=("Microsoft YaHei", 12),
            )
            if self._has_overlaps:
                ctk.CTkCheckBox(
                    chk_row,
                    text="平滑轻微重叠",
                    variable=self.fix_overlaps_var,
                    command=self._refresh_preview,
                    **chk_style,
                ).pack(side=tk.LEFT, padx=(2, 14))
            if self._has_nonzero_start:
                ctk.CTkCheckBox(
                    chk_row,
                    text="起点对齐音频开头",
                    variable=self.shift_start_var,
                    command=self._refresh_preview,
                    **chk_style,
                ).pack(side=tk.LEFT, padx=(2, 14))
            if self._has_exceeds:
                ctk.CTkCheckBox(
                    chk_row,
                    text="裁剪超出音频的部分",
                    variable=self.clamp_audio_var,
                    command=self._refresh_preview,
                    **chk_style,
                ).pack(side=tk.LEFT, padx=(2, 0))

        # 卡片 2：示例词条实时预览
        preview_card = ctk.CTkFrame(
            body,
            fg_color=("#F9FAFB", "#161A22"),
            corner_radius=10,
            border_width=1,
            border_color=("#E5E7EB", "#2D3548"),
        )
        preview_card.pack(fill=tk.BOTH, expand=True)

        preview_header = ctk.CTkFrame(preview_card, fg_color="transparent")
        preview_header.pack(fill=tk.X, padx=14, pady=(9, 4))
        ctk.CTkLabel(
            preview_header,
            text="示例词条预览",
            font=("Microsoft YaHei", 12, "bold"),
            text_color=("#374151", "#D1D5DB"),
        ).pack(side=tk.LEFT)
        self.preview_count_label = ctk.CTkLabel(
            preview_header,
            text="",
            font=("Microsoft YaHei", 11),
            text_color=("#6B7280", "#9CA3AF"),
        )
        self.preview_count_label.pack(side=tk.RIGHT)

        self.preview_body = ctk.CTkFrame(preview_card, fg_color="transparent")
        self.preview_body.pack(fill=tk.BOTH, expand=True, padx=14, pady=(0, 10))

    def get_options_dict(self) -> dict:
        word_disp = self.word_var.get()
        char_disp = self.char_var.get()
        group_disp = self.group_var.get()
        return {
            "word_tier_name": self._display_to_name.get(word_disp),
            "char_tier_name": "" if char_disp == _AUTO_CHAR_OPTION else self._display_to_name.get(char_disp, ""),
            "group_tier_name": "" if group_disp == _DEFAULT_GROUP_OPTION else self._display_to_name.get(group_disp, ""),
            "fix_overlaps": bool(self.fix_overlaps_var.get()),
            "shift_nonzero_xmin": bool(self.shift_start_var.get()),
            "clamp_to_audio": bool(self.clamp_audio_var.get()),
        }

    def _refresh_preview(self):
        from modules.core.textgrid_codec import extract_segments_from_document, format_friendly_notices

        opts = self.get_options_dict()
        try:
            segs = extract_segments_from_document(
                self.sample_doc,
                word_tier_name=opts["word_tier_name"],
                char_tier_name=opts["char_tier_name"],
                group_tier_name=opts["group_tier_name"],
                fix_overlaps=opts["fix_overlaps"],
                shift_nonzero_xmin=opts["shift_nonzero_xmin"],
                clamp_to_audio=opts["clamp_to_audio"],
            )
        except Exception:
            segs = []

        # 更新柔和提示胶囊
        try:
            notices = format_friendly_notices(
                self.sample_doc,
                fix_overlaps=opts["fix_overlaps"],
                shift_nonzero_xmin=opts["shift_nonzero_xmin"],
                clamp_to_audio=opts["clamp_to_audio"],
            ) or []
        except Exception:
            notices = []

        warn_texts = [str(n.get("text", "")).strip() for n in notices if n.get("level") == "warn" and n.get("text")]
        info_texts = [str(n.get("text", "")).strip() for n in notices if n.get("level") == "info" and n.get("text")]
        ok_texts = [str(n.get("text", "")).strip() for n in notices if n.get("level") == "ok" and n.get("text")]

        if not segs:
            self.notice_pill.configure(fg_color=("#FFFBEB", "#451A03"), border_color=("#FDE68A", "#92400E"))
            self.notice_label.configure(
                text="当前所选词条层在示例文件中未提取到内容，请尝试切换其他标注层。",
                text_color=("#B45309", "#FCD34D"),
            )
        elif warn_texts:
            self.notice_pill.configure(fg_color=("#FFFBEB", "#451A03"), border_color=("#FDE68A", "#92400E"))
            self.notice_label.configure(text=" · ".join(warn_texts[:2]), text_color=("#B45309", "#FCD34D"))
        elif info_texts:
            self.notice_pill.configure(fg_color=("#EFF6FF", "#172554"), border_color=("#BFDBFE", "#1E3A8A"))
            self.notice_label.configure(text=" · ".join(info_texts[:2]), text_color=("#1D4ED8", "#93C5FD"))
        else:
            self.notice_pill.configure(fg_color=("#ECFDF5", "#064E3B"), border_color=("#A7F3D0", "#065F46"))
            base = ok_texts[0] if ok_texts else "标注结构清晰"
            if not base.startswith("✓"):
                base = f"✓ {base}"
            self.notice_label.configure(text=base, text_color=("#047857", "#A7F3D0"))

        # 清空并重绘预览行
        for child in self.preview_body.winfo_children():
            child.destroy()

        total = len(segs)
        if total == 0:
            self.preview_count_label.configure(text="未检测到词条")
            ctk.CTkLabel(
                self.preview_body,
                text="暂无可预览的词条示例",
                font=("Microsoft YaHei", 12),
                text_color=("#9CA3AF", "#6B7280"),
            ).pack(pady=18)
            return

        shown = segs[:5]
        self.preview_count_label.configure(text=f"示例文件共 {total} 条 · 显示前 {len(shown)} 条")

        for idx, seg in enumerate(shown, start=1):
            row = ctk.CTkFrame(
                self.preview_body,
                fg_color=("#FFFFFF", "#1F2430"),
                corner_radius=7,
                height=26,
            )
            row.pack(fill=tk.X, pady=2)
            row.pack_propagate(False)

            lbl = str(seg.get("label", "")).strip()
            grp = str(seg.get("group", "导入内容") or "导入内容").strip()
            s_t = float(seg.get("start", 0.0))
            e_t = float(seg.get("end", 0.0))
            n_chars = len(seg.get("chars_bounds") or [])

            ctk.CTkLabel(
                row,
                text=f"{idx}. {lbl}",
                font=("Microsoft YaHei", 12, "bold"),
                text_color=("#111827", "#F3F4F6"),
                anchor="w",
            ).pack(side=tk.LEFT, padx=(10, 8))

            meta_parts = [f"{s_t:.2f}s – {e_t:.2f}s"]
            if n_chars > 1:
                meta_parts.append(f"{n_chars} 字")
            if grp and grp != "导入内容":
                meta_parts.append(grp)
            ctk.CTkLabel(
                row,
                text=" · ".join(meta_parts),
                font=("Microsoft YaHei", 11),
                text_color=("#6B7280", "#9CA3AF"),
                anchor="e",
            ).pack(side=tk.RIGHT, padx=(8, 10))

    def _on_confirm(self):
        opts = self.get_options_dict()
        if not opts.get("word_tier_name"):
            messagebox.showwarning("提示", "请先选择一个词条层。", parent=self)
            return
        self.result = opts
        self.destroy()

    def _on_cancel(self):
        self.result = None
        self.destroy()
