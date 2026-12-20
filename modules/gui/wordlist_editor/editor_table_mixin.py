"""
Table editing, group list management, tag entries, and cell edits mixin for VisualWordlistEditor.
"""
import os
import copy
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, Optional
import customtkinter as ctk
from modules.wordlist_v2 import (
    AI_REVIEW_STATUS,
    CORE_META_FIELDS,
    DEFAULT_REVIEW_STATUS,
    REVIEWED_STATUS,
    build_document_from_csv_text,
    build_document_from_structured_text,
    build_document_from_v1_text,
    document_to_csv_text,
    document_to_v1_text,
    flatten_wordlist_document,
    load_wordlist_document,
    mark_ai_fields_reviewed,
    normalize_wordlist_document,
    save_wordlist_document,
    summarize_wordlist_document,
    validate_wordlist_document,
    looks_like_csv_wordlist_text,
    looks_like_structured_wordlist_text,
)
from modules.ui_widgets import (
    PHONTRACER_THEME,
    PHONTRACER_RADII,
    EmptyStateOverlay,
    apply_custom_arrow as _apply_custom_arrow,
    ask_yes_no_dialog,
    bind_text_context_menu,
    configure_treeview_style,
    make_context_menu,
    post_context_menu,
)
from modules.core.ui_copy import (
    TERM_COPY_AI_PROMPT,
    TERM_GROUP_TAG,
    TERM_ITEM,
    TERM_ITEM_NOTE,
    TERM_ITEM_TAG,
)
from .rounded_group_list import RoundedGroupList, _split_tokens, _join_tokens


class EditorTableMixin:

    def _button(self, parent, text, command, tone="primary", width=None, height=34):
        palette = {
            "primary": (self.colors["primary"], self.colors.get("primary_hover", PHONTRACER_THEME["primary_hover"]), "#FFFFFF"),
            "success": (self.colors.get("success", PHONTRACER_THEME["success"]), self.colors.get("success_hover", PHONTRACER_THEME["success_hover"]), "#FFFFFF"),
            "warning": (self.colors.get("warning", PHONTRACER_THEME["warning"]), self.colors.get("warning_hover", PHONTRACER_THEME["warning_hover"]), "#FFFFFF"),
            "danger": (self.colors.get("danger", PHONTRACER_THEME["danger"]), self.colors.get("danger_hover", PHONTRACER_THEME["danger_hover"]), "#FFFFFF"),
            "purple": (self.colors.get("purple", PHONTRACER_THEME["purple"]), self.colors.get("purple_hover", PHONTRACER_THEME["purple_hover"]), "#FFFFFF"),
            "accent": (self.colors.get("accent_soft", PHONTRACER_THEME["accent_soft"]), self.colors.get("accent_hover", PHONTRACER_THEME["accent_hover"]), self.colors.get("accent_text", PHONTRACER_THEME["accent_text"])),
            "secondary": (self.colors.get("surface_muted", PHONTRACER_THEME["surface_muted"]), self.colors.get("surface_hover", PHONTRACER_THEME["surface_hover"]), self.colors["text_soft"]),
            "ghost": (self.colors.get("surface", PHONTRACER_THEME["surface_card"]), self.colors.get("surface_muted", PHONTRACER_THEME["surface_muted"]), self.colors["text_soft"]),
        }
        fg, hover, tc = palette.get(tone, palette["primary"])
        options = {
            "text": text,
            "command": command,
            "height": height,
            "corner_radius": PHONTRACER_RADII["control"],
            "fg_color": fg,
            "hover_color": hover,
            "text_color": tc,
            "font": ctk.CTkFont(family=self.font_family, size=12, weight="bold"),
        }
        if tone == "secondary":
            options["border_width"] = 1
            options["border_color"] = self.colors["border"]
        elif tone == "accent":
            options["border_width"] = 1
            options["border_color"] = self.colors.get("accent_border", PHONTRACER_THEME["accent_border"])
        if width is not None:
            options["width"] = width
        return ctk.CTkButton(parent, **options)

    def _entry(self, parent, variable, placeholder="", height=30):
        entry = ctk.CTkEntry(
            parent,
            textvariable=variable,
            placeholder_text=placeholder,
            height=max(height, 34),
            corner_radius=PHONTRACER_RADII["control"],
            border_color=self.colors["border"],
            fg_color=self.colors.get("surface_soft", PHONTRACER_THEME["surface_subtle"]),
            text_color=self.colors.get("text", PHONTRACER_THEME["text_primary"]),
            font=self.font_main,
        )
        bind_text_context_menu(entry)
        return entry

    def _bind_fast_tree_scroll(self, widget):
        def on_wheel(event):
            if widget is getattr(self, "item_tree", None):
                self._commit_active_cell_edit()
            step = -1 if getattr(event, "delta", 0) > 0 else 1
            widget.yview_scroll(step * 5, "units")
            return "break"
        widget.bind("<MouseWheel>", on_wheel, add="+")

    def _bind_fast_scroll_frame(self, frame):
        is_active = [True]

        def on_wheel(event):
            if not is_active[0]:
                return None
            step = -1 if getattr(event, "delta", 0) > 0 else 1
            try:
                frame._parent_canvas.yview_scroll(step * 56, "units")
                return "break"
            except Exception:
                return None

        def on_global_wheel(event):
            if not is_active[0]:
                return None
            try:
                if not frame.winfo_exists() or not frame.winfo_ismapped():
                    return None
                widget = getattr(event, "widget", None)
                if widget is not None:
                    try:
                        if widget.winfo_toplevel() != frame.winfo_toplevel():
                            return None
                    except Exception:
                        return None
                    if isinstance(widget, (ctk.CTkTextbox, tk.Text)):
                        return None
                    if isinstance(getattr(widget, "master", None), ctk.CTkTextbox):
                        return None
                x1 = frame.winfo_rootx()
                y1 = frame.winfo_rooty()
                x2 = x1 + frame.winfo_width()
                y2 = y1 + frame.winfo_height()
                if x1 <= event.x_root <= x2 and y1 <= event.y_root <= y2:
                    return on_wheel(event)
            except Exception:
                return None
            return None

        def on_destroy(event):
            if event.widget == frame:
                is_active[0] = False

        frame._wordlist_fast_wheel = on_wheel
        frame.bind("<MouseWheel>", on_wheel, add="+")
        frame.bind("<Destroy>", on_destroy, add="+")
        frame.bind_all("<MouseWheel>", on_global_wheel, add="+")
        if hasattr(frame, "_parent_canvas"):
            frame._parent_canvas.bind("<MouseWheel>", on_wheel, add="+")

    def _bind_child_to_scroll_frame(self, widget, frame):
        if isinstance(widget, (ctk.CTkTextbox, tk.Text)):
            return
        if isinstance(getattr(widget, "master", None), ctk.CTkTextbox):
            return
        on_wheel = getattr(frame, "_wordlist_fast_wheel", None)
        if not on_wheel:
            return
        try:
            widget.bind("<MouseWheel>", on_wheel, add="+")
        except Exception:
            pass
        for child_name in ("_entry", "_canvas"):
            child = getattr(widget, child_name, None)
            if child is not None:
                try:
                    child.bind("<MouseWheel>", on_wheel, add="+")
                except Exception:
                    pass

    def _bind_scroll_descendants(self, parent, frame):
        for child in parent.winfo_children():
            if isinstance(child, (ctk.CTkTextbox, tk.Text)):
                continue
            if isinstance(getattr(child, "master", None), ctk.CTkTextbox):
                continue
            self._bind_child_to_scroll_frame(child, frame)
            self._bind_scroll_descendants(child, frame)

    def _make_context_menu(self, parent):
        from modules.ui_widgets import make_context_menu
        return make_context_menu(parent, font_size=10)

    def _post_menu(self, menu, event):
        from modules.ui_widgets import post_context_menu
        post_context_menu(menu, event)

    def show_more_actions(self):
        parent = self.winfo_toplevel()
        popup = ctk.CTkToplevel(parent)
        popup.title("字表操作")
        popup.geometry("420x394")
        popup.resizable(False, False)
        popup.configure(fg_color=self.colors.get("surface", "#FFFFFF"))
        popup.transient(parent)
        popup.grab_set()

        # 顶部 4px 品牌蓝装饰条
        ctk.CTkFrame(popup, height=4, fg_color=self.colors.get("primary", "#2563EB"), corner_radius=0).pack(fill=tk.X, side=tk.TOP)

        popup.update_idletasks()
        pw = parent.winfo_width()
        ph = parent.winfo_height()
        px = parent.winfo_rootx()
        py = parent.winfo_rooty()
        w, h = 420, 394
        x = px + max(0, (pw - w) // 2)
        y = py + max(0, (ph - h) // 2)
        popup.geometry(f"{w}x{h}+{x}+{y}")

        ctk.CTkLabel(popup, text="更多操作", font=ctk.CTkFont(family=self.font_family, size=16, weight="bold"), text_color=self.colors["text"]).pack(anchor="w", padx=22, pady=(18, 4))
        ctk.CTkLabel(popup, text="低频的导入、导出和删除操作集中放在这里。", font=self.font_small, text_color=self.colors["muted"]).pack(anchor="w", padx=22, pady=(0, 14))

        grid = ctk.CTkFrame(popup, fg_color="transparent")
        grid.pack(fill=tk.BOTH, expand=True, padx=22, pady=(0, 14))
        grid.grid_columnconfigure((0, 1), weight=1)

        actions = [
            ("新建字表", self.new_document_with_confirm, "secondary"),
            ("另存为", lambda: self.save_ptwl_dialog(save_as=True), "success"),
            ("检查字表", self.check_document, "warning"),
            ("导出为普通字表", self.export_v1_dialog, "secondary"),
            ("导出 CSV", self.export_csv_dialog, "secondary"),
        ]
        actions.extend(self.extra_actions)

        for idx, (text, command, tone) in enumerate(actions):
            def run(cmd=command):
                popup.destroy()
                cmd()
            self._button(grid, text, run, tone=tone).grid(row=idx // 2, column=idx % 2, sticky="ew", padx=5, pady=5)

        danger_start_row = (len(actions) + 1) // 2
        danger_actions = [
            ("删除当前组", self.delete_group, "danger"),
            (f"删除当前{TERM_ITEM}", self.delete_item, "danger"),
        ]
        for idx, (text, command, tone) in enumerate(danger_actions):
            def run(cmd=command):
                popup.destroy()
                cmd()
            self._button(grid, text, run, tone=tone).grid(row=danger_start_row, column=idx, sticky="ew", padx=5, pady=5)

        self._button(popup, "关闭", popup.destroy, "secondary").pack(fill=tk.X, padx=22, pady=(0, 18))

    def _build_ui(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(self, fg_color=self.colors["surface"], corner_radius=12, border_width=1, border_color=self.colors["border"])
        header.grid(row=0, column=0, columnspan=3, sticky="ew", pady=(0, 10))
        header.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(header, text="字表名称", font=self.font_small, text_color=self.colors["muted"]).grid(row=0, column=0, padx=(12, 8), pady=10, sticky="w")
        title_entry = self._entry(header, self.title_var, "例如：普通话声调实验字表")
        title_entry.grid(row=0, column=1, sticky="ew", pady=10)
        title_entry.bind("<FocusOut>", lambda _e: self._sync_from_fields())
        self.lbl_summary = ctk.CTkLabel(header, text="", font=self.font_small, text_color=self.colors["muted"])
        self.lbl_summary.grid(row=0, column=2, padx=(12, 8), pady=10, sticky="e")
        self._button(header, "添加组", self.add_group, "secondary", width=78).grid(row=0, column=3, padx=(0, 6), pady=10)
        self._button(header, f"添加{TERM_ITEM}", self.add_item, "secondary", width=88).grid(row=0, column=4, padx=(0, 12), pady=10)

        left = ctk.CTkFrame(self, fg_color=self.colors["surface"], corner_radius=8, border_width=1, border_color=self.colors["border"], width=200)
        left.grid(row=1, column=0, sticky="ns", padx=(0, 10))
        left.grid_propagate(False)
        ctk.CTkLabel(left, text="组", font=self.font_title, text_color=self.colors["text"]).pack(anchor="w", padx=12, pady=(12, 6))
        self.group_list = RoundedGroupList(left, colors=self.colors, font_family=self.font_family)
        self.group_list.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 12))
        self.group_list.bind("<<ListboxSelect>>", self._on_group_select)
        self.group_list.bind("<Button-3>", self._show_group_context_menu)
        self.group_list.bind("<Button-2>", self._show_group_context_menu)

        center = ctk.CTkFrame(self, fg_color=self.colors["surface"], corner_radius=8, border_width=1, border_color=self.colors["border"])
        center.grid(row=1, column=1, sticky="nsew", padx=(0, 10))
        center.grid_columnconfigure(0, weight=1)
        center.grid_rowconfigure(1, weight=1)
        table_header = ctk.CTkFrame(center, fg_color="transparent")
        table_header.grid(row=0, column=0, sticky="ew", padx=12, pady=(12, 6))
        table_header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(table_header, text=f"{TERM_ITEM}表", font=self.font_title, text_color=self.colors["text"]).grid(row=0, column=0, sticky="w")

        table_wrap = ctk.CTkFrame(center, fg_color="transparent")
        table_wrap.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 12))
        table_wrap.grid_columnconfigure(0, weight=1)
        table_wrap.grid_rowconfigure(0, weight=1)
        self.item_columns = ("label", "note", "tags", "aliases", "source")
        self.item_column_headings = {
            "label": TERM_ITEM,
            "note": "备注",
            "tags": "标签",
            "aliases": "别名",
            "source": "补全状态",
        }
        self.item_column_widths = {"label": 115, "note": 180, "tags": 140, "aliases": 110, "source": 118}
        style = ttk.Style()
        configure_treeview_style(style, "Wordlist.Treeview", density="standard", font_family=self.font_family, bold_rows=True)
        self.item_tree = ttk.Treeview(table_wrap, columns=self.item_columns, show="headings", height=10, style="Wordlist.Treeview")
        for col in self.item_columns:
            self.item_tree.heading(col, text=self.item_column_headings[col])
            self.item_tree.column(col, width=self.item_column_widths[col], minwidth=55, stretch=col in ("note", "tags", "source"))
        self.item_tree.tag_configure("item_normal", background="#FFFFFF", foreground="#17202A")
        self.item_tree.tag_configure("item_hover", background="#EFF6FF", foreground="#17202A")
        self.item_tree.tag_configure("item_active", background="#DBEAFE", foreground="#1E3A8A")
        yscroll = ctk.CTkScrollbar(table_wrap, orientation="vertical", command=self.item_tree.yview, width=12)
        xscroll = ctk.CTkScrollbar(table_wrap, orientation="horizontal", command=self.item_tree.xview, height=12)
        self.item_tree.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        self.item_tree.grid(row=0, column=0, sticky="nsew")
        yscroll.grid(row=0, column=1, sticky="ns")
        xscroll.grid(row=1, column=0, sticky="ew")
        self.item_empty_state = EmptyStateOverlay(
            table_wrap,
            title="当前分组暂无词项",
            subtitle="点击下方按钮添加新词项，或从左侧切换其他分组",
            action_text="添加词项",
            action_command=self.add_item,
            compact=True,
            wraplength=260,
            fg_color=self.colors["surface"],
            font_family=self.font_family,
        )
        self.item_tree.bind("<<TreeviewSelect>>", self._on_item_select)
        self.item_tree.bind("<Double-1>", self._start_cell_edit)
        self.item_tree.bind("<Button-3>", self._show_item_context_menu)
        self.item_tree.bind("<Button-2>", self._show_item_context_menu)
        self.item_tree.bind("<Motion>", self._on_item_tree_motion)
        self.item_tree.bind("<Leave>", self._on_item_tree_leave)
        self._bind_fast_tree_scroll(self.item_tree)

        right = ctk.CTkScrollableFrame(self, fg_color=self.colors["surface"], corner_radius=8, border_width=1, border_color=self.colors["border"], width=250)
        right.grid(row=1, column=2, sticky="ns")
        self._bind_fast_scroll_frame(right)
        ctk.CTkLabel(right, text="属性", font=self.font_title, text_color=self.colors["text"]).pack(anchor="w", padx=12, pady=(12, 8))

        self._property_entry(right, "组名", self.group_name_var)
        self._property_entry(right, "组备注", self.group_note_var)
        self._tag_entry(right, TERM_GROUP_TAG, self.group_tags_var, ["主测试", "填充材料", "单字", "双字组", "三字组", "阴平", "阳平", "上声", "去声", "变调", "对照组"])

        ctk.CTkFrame(right, height=1, fg_color=self.colors["border"]).pack(fill=tk.X, padx=12, pady=10)
        self.item_label_entry = self._property_entry(right, TERM_ITEM, self.item_label_var)
        self.item_note_entry = self._property_entry(right, TERM_ITEM_NOTE, self.item_note_var)
        self.item_tags_entry = self._tag_entry(right, TERM_ITEM_TAG, self.item_tags_var, ["目标词", "填充词", "单字", "双字组", "三字组", "阴平", "阳平", "上声", "去声", "变调", "需复核"])
        self.item_tags_preset_btn = getattr(self.item_tags_entry, "_tag_preset_button", None)
        self.item_aliases_entry = self._property_entry(right, "别名", self.item_aliases_var)
        ctk.CTkLabel(right, text="自动补全状态", font=self.font_small, text_color=self.colors["muted"]).pack(anchor="w", padx=12)
        self.source_menu = ctk.CTkOptionMenu(
            right,
            values=[DEFAULT_REVIEW_STATUS, AI_REVIEW_STATUS, REVIEWED_STATUS],
            variable=self.item_source_var,
            command=lambda _v: self._sync_from_fields(),
            fg_color=("#F3F4F6", "#374151"),
            text_color=("#1F2937", "#E5E7EB"),
            button_color=("#F3F4F6", "#374151"),
            button_hover_color=("#E5E7EB", "#4B5563"),
            height=32,
            corner_radius=16,
            font=self.font_main,
        )
        self.source_menu.pack(fill=tk.X, padx=12, pady=(4, 8))
        _apply_custom_arrow(self.source_menu)
        self._bind_child_to_scroll_frame(self.source_menu, right)

        ctk.CTkLabel(right, text="自定义字段", font=self.font_small, text_color=self.colors["muted"]).pack(anchor="w", padx=12)
        self.custom_text = ctk.CTkTextbox(
            right,
            height=90,
            corner_radius=16,
            border_width=1,
            border_color=self.colors["border"],
            fg_color=self.colors.get("surface_soft", "#F8FAFC"),
            text_color=self.colors.get("text", "#17202A"),
            font=self.font_main,
        )
        self.custom_text.pack(fill=tk.X, padx=12, pady=(4, 8))
        self.custom_text.bind("<FocusOut>", lambda _e: self._sync_from_fields())
        self.btn_add_custom_field = self._button(right, "添加自定义字段", self.add_custom_field, "secondary")
        self.btn_add_custom_field.pack(fill=tk.X, padx=12, pady=(0, 12))
        self._item_field_widgets = [
            self.item_label_entry,
            self.item_note_entry,
            self.item_tags_entry,
            self.item_tags_preset_btn,
            self.item_aliases_entry,
            self.source_menu,
            self.custom_text,
            self.btn_add_custom_field,
        ]
        self._bind_scroll_descendants(right, right)

        footer = ctk.CTkFrame(self, fg_color=self.colors["surface"], corner_radius=12, border_width=1, border_color=self.colors["border"])
        footer.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(10, 0))

        doc_actions = [
            ("打开 .ptwl", self.load_ptwl_dialog, "primary", 84),
            ("保存", self.save_ptwl_dialog, "success", 68),
            ("全部标记为已复核", self.mark_ai_reviewed, "secondary", 118),
        ]
        extra_actions = []
        for text, command, tone in self.bottom_actions:
            disp_text = (
                "导入文本并转换"
                if "导入文本" in text
                else (TERM_COPY_AI_PROMPT if ("Agent" in text or ("AI" in text and "提示词" in text)) else text)
            )
            btn_w = 110 if "导入" in disp_text else (112 if "提示词" in disp_text else 96)
            extra_actions.append((disp_text, command, tone, btn_w))

        doc_btns = [self._button(footer, text, cmd, tone, width=w, height=30) for text, cmd, tone, w in doc_actions]
        extra_btns = [self._button(footer, text, cmd, tone, width=w, height=30) for text, cmd, tone, w in extra_actions]
        more_btn = self._button(footer, "更多", self.show_more_actions, "secondary", width=64, height=30)

        layout_mode = [None]

        def _relayout_footer(event=None):
            w = event.width if event else footer.winfo_width()
            if w <= 100:
                mode = "single"
            else:
                mode = "single" if w >= 720 else "two_row"
            if mode == layout_mode[0]:
                return
            layout_mode[0] = mode
            for b in doc_btns + extra_btns + [more_btn]:
                b.grid_forget()
            for col in range(12):
                footer.grid_columnconfigure(col, weight=0)

            if mode == "single":
                col = 0
                for b in doc_btns:
                    b.grid(row=0, column=col, padx=(10 if col == 0 else 0, 6), pady=8, sticky="w")
                    col += 1
                for b in extra_btns:
                    b.grid(row=0, column=col, padx=(0, 6), pady=8, sticky="w")
                    col += 1
                footer.grid_columnconfigure(col, weight=1)
                more_btn.grid(row=0, column=col + 1, padx=(0, 10), pady=8, sticky="e")
            else:
                col = 0
                for b in doc_btns:
                    b.grid(row=0, column=col, padx=(10 if col == 0 else 0, 6), pady=(8, 4), sticky="w")
                    col += 1
                footer.grid_columnconfigure(col, weight=1)
                more_btn.grid(row=0, column=col + 1, padx=(0, 10), pady=(8, 4), sticky="e")
                col = 0
                for b in extra_btns:
                    b.grid(row=1, column=col, padx=(10 if col == 0 else 0, 6), pady=(0, 8), sticky="w")
                    col += 1

        footer.bind("<Configure>", _relayout_footer)
        _relayout_footer()

    def _property_entry(self, parent, label, variable):
        label_widget = ctk.CTkLabel(parent, text=label, font=self.font_small, text_color=self.colors["muted"])
        label_widget.pack(anchor="w", padx=12)
        self._bind_child_to_scroll_frame(label_widget, parent)
        entry = self._entry(parent, variable)
        entry.pack(fill=tk.X, padx=12, pady=(4, 8))
        entry.bind("<FocusOut>", lambda _e: self._sync_from_fields())
        entry.bind("<Return>", lambda _e: self._sync_from_fields())
        self._bind_child_to_scroll_frame(entry, parent)
        return entry

    def _tag_entry(self, parent, label, variable, presets):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill=tk.X, padx=12)
        label_widget = ctk.CTkLabel(row, text=label, font=self.font_small, text_color=self.colors["muted"])
        label_widget.pack(side=tk.LEFT)
        preset_btn = self._button(row, "常用", lambda v=variable, p=presets: self._show_tag_menu(row, v, p), "secondary", width=58, height=26)
        preset_btn.pack(side=tk.RIGHT)
        self._bind_child_to_scroll_frame(row, parent)
        placeholder = "用分号分隔，例如 目标词；单字；阴平"
        entry = self._entry(parent, variable, placeholder=placeholder)
        entry.pack(fill=tk.X, padx=12, pady=(4, 8))
        entry.bind("<FocusOut>", lambda _e: self._sync_from_fields())
        entry.bind("<Return>", lambda _e: self._sync_from_fields())
        entry._tag_preset_button = preset_btn
        self._bind_child_to_scroll_frame(entry, parent)
        return entry

    def _show_tag_menu(self, anchor, variable, presets):
        menu = self._make_context_menu(anchor)
        for tag in presets:
            menu.add_command(label=tag, command=lambda t=tag: self._append_tag(variable, t))
        menu.add_separator()
        menu.add_command(label="声调类：阴平 / 阳平 / 上声 / 去声", command=lambda: self._append_tag(variable, "阴平"))
        menu.add_command(label="用途类：目标词 / 填充词 / 对照组", command=lambda: self._append_tag(variable, "目标词"))
        try:
            x = anchor.winfo_rootx()
            y = anchor.winfo_rooty() + anchor.winfo_height()
            menu.tk_popup(x, y)
        finally:
            menu.grab_release()

    def _append_tag(self, variable, tag):
        tags = _split_tokens(variable.get())
        if tag not in tags:
            tags.append(tag)
        variable.set(_join_tokens(tags))
        self._sync_from_fields()

    def _emit_change(self):
        if self.on_change and not self._refreshing:
            self.on_change(self.get_document())

    def _current_group(self):
        groups = self.document.setdefault("groups", [])
        if not groups:
            groups.append({"id": "", "name": "未分组", "note": "", "tags": [], "meta": {}, "items": []})
        self.current_group_index = max(0, min(self.current_group_index, len(groups) - 1))
        return groups[self.current_group_index]

    def _current_item(self):
        group = self._current_group()
        items = group.setdefault("items", [])
        if self.current_item_index is None or self.current_item_index < 0 or self.current_item_index >= len(items):
            return None
        return items[self.current_item_index]

    def _has_nonempty_document(self) -> bool:
        try:
            doc = self.get_document()
        except Exception:
            doc = getattr(self, "document", None) or {}
        groups = doc.get("groups", []) if isinstance(doc, dict) else []
        if any(bool(g.get("items")) for g in groups if isinstance(g, dict)):
            return True
        if len(groups) > 1:
            return True
        title = str(doc.get("title", "") or "").strip() if isinstance(doc, dict) else ""
        if title and title != "未命名字表":
            return True
        return False

    def new_document_with_confirm(self):
        if self._has_nonempty_document():
            if not ask_yes_no_dialog(
                "确认新建字表",
                "当前字表包含未清空的编辑内容，新建字表将覆盖并清空当前内容。\n\n确定要继续新建吗？",
                parent=self,
            ):
                return False
        self.set_document({})
        return True

    def set_document(self, doc: Dict[str, Any], path: Optional[str] = None):
        self._refreshing = True
        self.document = normalize_wordlist_document(doc)
        self.current_path = path
        self.current_group_index = 0
        self.current_item_index = None
        self.title_var.set(self.document.get("title", "未命名字表"))
        self._refresh_groups()
        self._load_group_fields()
        self._refresh_items()
        self._load_item_fields()
        self._refresh_summary()
        self._refreshing = False
        self._emit_change()

    def get_document(self) -> Dict[str, Any]:
        self._sync_from_fields(emit=False)
        return normalize_wordlist_document(self.document)

    def _sync_from_fields(self, emit=True, refresh_ui=True):
        if self._refreshing:
            return
        self.document["title"] = self.title_var.get().strip() or "未命名字表"
        group = self._current_group()
        group["name"] = self.group_name_var.get().strip() or "未分组"
        group["note"] = self.group_note_var.get().strip()
        group["tags"] = _split_tokens(self.group_tags_var.get())

        item = self._current_item()
        if item is not None:
            item["label"] = self.item_label_var.get().strip()
            item["note"] = self.item_note_var.get().strip()
            item["tags"] = _split_tokens(self.item_tags_var.get())
            item["aliases"] = _split_tokens(self.item_aliases_var.get())
            item["metadata_source"] = self.item_source_var.get().strip() or DEFAULT_REVIEW_STATUS
            meta = dict(item.get("meta", {}) or {})
            custom_meta = self._parse_custom_text()
            for key in list(meta.keys()):
                if key not in CORE_META_FIELDS and key not in custom_meta:
                    meta.pop(key, None)
            meta.update(custom_meta)
            item["meta"] = meta
        self.document = normalize_wordlist_document(self.document)
        if refresh_ui:
            self._refresh_groups(keep_selection=True)
            self._refresh_items(keep_selection=True)
            self._refresh_summary()
        if emit:
            self._emit_change()

    def _parse_custom_text(self):
        meta = {}
        raw = self.custom_text.get("1.0", tk.END) if hasattr(self, "custom_text") else ""
        for line in raw.splitlines():
            if not line.strip():
                continue
            if "=" in line:
                key, value = line.split("=", 1)
            elif "：" in line:
                key, value = line.split("：", 1)
            elif ":" in line:
                key, value = line.split(":", 1)
            else:
                continue
            key = key.strip()
            value = value.strip()
            if key and key not in CORE_META_FIELDS:
                meta[key] = value
        return meta

    def _load_group_fields(self):
        group = self._current_group()
        self.group_name_var.set(group.get("name", "未分组"))
        self.group_note_var.set(group.get("note", ""))
        self.group_tags_var.set(_join_tokens(group.get("tags", [])))

    def _set_item_fields_enabled(self, enabled: bool):
        state = "normal" if enabled else "disabled"
        for widget in getattr(self, "_item_field_widgets", ()):
            if widget is None:
                continue
            try:
                widget.configure(state=state)
            except Exception:
                pass

    def _load_item_fields(self):
        item = self._current_item()
        if item is None:
            for var in (self.item_label_var, self.item_note_var, self.item_tags_var, self.item_aliases_var):
                var.set("")
            self.item_source_var.set(DEFAULT_REVIEW_STATUS)
            if hasattr(self, "custom_text") and self.custom_text is not None:
                self.custom_text.configure(state="normal")
                self.custom_text.delete("1.0", tk.END)
            self._set_item_fields_enabled(False)
            return
        self._set_item_fields_enabled(True)
        meta = item.get("meta", {})
        self.item_label_var.set(item.get("label", ""))
        self.item_note_var.set(item.get("note", ""))
        self.item_tags_var.set(_join_tokens(item.get("tags", [])))
        self.item_aliases_var.set(_join_tokens(item.get("aliases", [])))
        self.item_source_var.set(item.get("metadata_source", DEFAULT_REVIEW_STATUS) or DEFAULT_REVIEW_STATUS)
        if hasattr(self, "custom_text") and self.custom_text is not None:
            self.custom_text.configure(state="normal")
            self.custom_text.delete("1.0", tk.END)
            custom_lines = [f"{key} = {value}" for key, value in meta.items() if key not in CORE_META_FIELDS]
            if custom_lines:
                self.custom_text.insert("1.0", "\n".join(custom_lines))

    def _refresh_groups(self, keep_selection=False):
        if not keep_selection:
            self.group_list.delete(0, tk.END)
            for group in self.document.get("groups", []):
                self.group_list.insert(tk.END, group.get("name", "未分组"))
            if self.document.get("groups"):
                self.group_list.selection_clear(0, tk.END)
                self.group_list.selection_set(self.current_group_index, notify=False)
                self.group_list.activate(self.current_group_index)
            return
        self.group_list.delete(0, tk.END)
        for group in self.document.get("groups", []):
            self.group_list.insert(tk.END, group.get("name", "未分组"))
        if self.document.get("groups"):
            self.group_list.selection_set(self.current_group_index, notify=False)

    def _refresh_items(self, keep_selection=False):
        selected = self.current_item_index
        self.item_tree.delete(*self.item_tree.get_children())
        group = self._current_group()
        items = group.get("items", [])
        self.item_tree.configure(displaycolumns=self._visible_item_columns(items))
        for idx, item in enumerate(items):
            self.item_tree.insert(
                "",
                tk.END,
                iid=str(idx),
                tags=("item_active" if idx == self.current_item_index else "item_normal",),
                values=(
                    item.get("label", ""),
                    item.get("note", ""),
                    _join_tokens(item.get("tags", [])),
                    _join_tokens(item.get("aliases", [])),
                    item.get("metadata_source", DEFAULT_REVIEW_STATUS),
                ),
            )
        if keep_selection and selected is not None and str(selected) in self.item_tree.get_children():
            self._select_item(selected, notify=False)
        self._refresh_item_row_styles()
        overlay = getattr(self, "item_empty_state", None)
        if overlay is not None:
            if not items:
                overlay.show()
            else:
                overlay.hide()

    def _visible_item_columns(self, items):
        visible = ["label", "note", "tags"]
        optional_checks = {
            "aliases": lambda item, meta: bool(item.get("aliases")),
            "source": lambda item, meta: (item.get("metadata_source", DEFAULT_REVIEW_STATUS) or DEFAULT_REVIEW_STATUS) != DEFAULT_REVIEW_STATUS,
        }
        for col, predicate in optional_checks.items():
            if any(predicate(item, item.get("meta", {})) for item in items):
                visible.append(col)
        return tuple(visible)

    def _refresh_item_row_styles(self):
        if not hasattr(self, "item_tree"):
            return
        selected = set(self.item_tree.selection())
        for iid in self.item_tree.get_children():
            if iid in selected:
                self.item_tree.item(iid, tags=("item_normal",))
            elif self._item_tree_hover == iid and int(iid) != self.current_item_index:
                self.item_tree.item(iid, tags=("item_hover",))
            elif int(iid) == self.current_item_index:
                self.item_tree.item(iid, tags=("item_active",))
            else:
                self.item_tree.item(iid, tags=("item_normal",))

    def _on_item_tree_motion(self, event):
        iid = self.item_tree.identify_row(event.y)
        if iid == self._item_tree_hover:
            return
        self._item_tree_hover = iid or None
        self._refresh_item_row_styles()

    def _on_item_tree_leave(self, _event=None):
        if self._item_tree_hover is None:
            return
        self._item_tree_hover = None
        self._refresh_item_row_styles()

    def _display_columns(self):
        display_columns = self.item_tree["displaycolumns"]
        if display_columns == "#all":
            return list(self.item_columns)
        if isinstance(display_columns, str):
            return list(self.item_tree.tk.splitlist(display_columns))
        return list(display_columns)

    def _commit_active_cell_edit(self):
        commit_fn = getattr(self, "_active_cell_commit", None)
        if callable(commit_fn):
            commit_fn()

    def _start_cell_edit(self, event):
        self._commit_active_cell_edit()
        iid = self.item_tree.identify_row(event.y)
        column_id = self.item_tree.identify_column(event.x)
        if not iid or not column_id:
            return "break"
        try:
            column_index = int(column_id.replace("#", "")) - 1
        except ValueError:
            return "break"
        visible_columns = self._display_columns()
        if column_index < 0 or column_index >= len(visible_columns):
            return "break"
        column_key = visible_columns[column_index]
        if column_key not in self.item_columns:
            return "break"

        self._sync_from_fields(emit=False)
        self.current_item_index = int(iid)
        self._load_item_fields()
        self._refresh_item_row_styles()

        bbox = self.item_tree.bbox(iid, column_id)
        if not bbox:
            return "break"
        value = self.item_tree.set(iid, column_key)
        editor_width = max(int(bbox[2]), 40)
        editor_height = max(int(bbox[3]), 24)
        editor = ctk.CTkEntry(
            self.item_tree,
            width=editor_width,
            height=editor_height,
            corner_radius=6,
            border_width=2,
            border_color=self.colors.get("primary", "#2563EB"),
            fg_color=self.colors.get("surface", "#FFFFFF"),
            text_color=self.colors.get("text", "#17202A"),
            font=ctk.CTkFont(family=self.font_family, size=11, weight="bold"),
        )
        editor.insert(0, value)
        editor.select_range(0, tk.END)
        editor.place(x=bbox[0], y=bbox[1])
        inner_entry = getattr(editor, "_entry", editor)
        try:
            inner_entry.focus_set()
        except Exception:
            editor.focus_set()

        committed = {"done": False}

        def commit(_event=None):
            if committed["done"]:
                return "break"
            committed["done"] = True
            self._active_cell_editor = None
            self._active_cell_commit = None
            try:
                new_value = editor.get()
            except Exception:
                new_value = value
            try:
                if editor.winfo_exists():
                    editor.destroy()
            except Exception:
                pass
            self._set_item_field(int(iid), column_key, new_value)
            return "break"

        def cancel(_event=None):
            if not committed["done"]:
                committed["done"] = True
                self._active_cell_editor = None
                self._active_cell_commit = None
                try:
                    if editor.winfo_exists():
                        editor.destroy()
                except Exception:
                    pass
            return "break"

        self._active_cell_editor = editor
        self._active_cell_commit = commit
        editor.bind("<Return>", commit)
        editor.bind("<FocusOut>", commit)
        editor.bind("<Escape>", cancel)
        return "break"

    def _set_item_field(self, index, column_key, value):
        group = self._current_group()
        items = group.setdefault("items", [])
        if index < 0 or index >= len(items):
            return
        item = items[index]
        value = value.strip()
        if column_key == "label":
            item["label"] = value
        elif column_key == "note":
            item["note"] = value
        elif column_key == "tags":
            item["tags"] = _split_tokens(value)
        elif column_key == "aliases":
            item["aliases"] = _split_tokens(value)
        elif column_key == "source":
            item["metadata_source"] = value or DEFAULT_REVIEW_STATUS
        self.current_item_index = index
        self._load_item_fields()
        self._refresh_items(keep_selection=True)
        self._refresh_summary()
        self._emit_change()

    def _refresh_summary(self):
        summary = summarize_wordlist_document(self.document)
        self.lbl_summary.configure(text=f"{summary['groups']} 组 | {summary['items']} 项 | {summary['tags']} 个标签 | {summary['ai_pending']} 项待复核")

    def _select_item(self, index, notify=False):
        if index is None:
            return
        iid = str(index)
        if iid not in self.item_tree.get_children():
            return
        if not notify:
            self.item_tree.focus(iid)
            self.item_tree.see(iid)
            self._refresh_item_row_styles()
            return
        previous_refreshing = self._refreshing
        try:
            self.item_tree.selection_set(iid)
            self.item_tree.focus(iid)
            self.item_tree.see(iid)
        finally:
            self._refreshing = previous_refreshing
        self._refresh_item_row_styles()

    def _show_group_context_menu(self, event):
        menu = self._make_context_menu(self.group_list)
        menu.add_command(label="添加组", command=self.add_group)
        menu.add_command(label=f"添加{TERM_ITEM}到当前组", command=self.add_item)
        menu.add_separator()
        menu.add_command(label="删除当前组...", command=self.delete_group)
        menu.add_separator()
        menu.add_command(label="检查字表", command=self.check_document)
        menu.add_command(label="更多操作...", command=self.show_more_actions)
        self._post_menu(menu, event)
        return "break"

    def _show_item_context_menu(self, event):
        iid = self.item_tree.identify_row(event.y)
        if iid:
            self._select_item(int(iid), notify=True)
        menu = self._make_context_menu(self.item_tree)
        menu.add_command(label=f"添加{TERM_ITEM}", command=self.add_item)
        if iid:
            menu.add_command(label=f"复制当前{TERM_ITEM}", command=self.duplicate_item)
            menu.add_command(label=f"删除当前{TERM_ITEM}...", command=self.delete_item)
            menu.add_separator()
            menu.add_command(label="添加自定义字段...", command=self.add_custom_field)
            menu.add_command(label=f"标记当前{TERM_ITEM}已复核", command=self.mark_current_item_reviewed)
            menu.add_separator()
        menu.add_command(label="检查字表", command=self.check_document)
        menu.add_command(label="更多操作...", command=self.show_more_actions)
        self._post_menu(menu, event)
        return "break"

    def _on_group_select(self, _event=None):
        if self._refreshing:
            return
        self._commit_active_cell_edit()
        selection = self.group_list.curselection()
        if not selection:
            return
        target_group_index = selection[0]
        self._sync_from_fields(emit=False, refresh_ui=False)
        self.current_group_index = target_group_index
        self.current_item_index = None
        self._refreshing = True
        self._refresh_groups(keep_selection=True)
        self._load_group_fields()
        self._refresh_items()
        self._load_item_fields()
        self._refreshing = False
        self._refresh_summary()
        self._emit_change()

    def _on_item_select(self, _event=None):
        if self._refreshing:
            return
        self._commit_active_cell_edit()
        selection = self.item_tree.selection()
        if not selection:
            return
        target_item_index = int(selection[0])
        self._sync_from_fields(emit=False, refresh_ui=False)
        self.current_item_index = target_item_index
        self._refreshing = True
        self._load_item_fields()
        self._refreshing = False
        self._refresh_item_row_styles()
        self._emit_change()

    def add_group(self):
        self._sync_from_fields()
        self.document.setdefault("groups", []).append({"id": "", "name": "新建组", "note": "", "tags": [], "meta": {}, "items": []})
        self.current_group_index = len(self.document["groups"]) - 1
        self.current_item_index = None
        self._refresh_groups()
        self._load_group_fields()
        self._refresh_items()
        self._load_item_fields()
        self._emit_change()

    def delete_group(self):
        if len(self.document.get("groups", [])) <= 1:
            messagebox.showwarning("提示", "至少需要保留一个组。")
            return
        group = self._current_group()
        if group.get("items") and not messagebox.askyesno("确认删除", f"组“{group.get('name', '未分组')}”中还有{TERM_ITEM}，确认删除吗？"):
            return
        del self.document["groups"][self.current_group_index]
        self.current_group_index = max(0, self.current_group_index - 1)
        self.current_item_index = None
        self._refresh_groups()
        self._load_group_fields()
        self._refresh_items()
        self._load_item_fields()
        self._emit_change()

    def add_item(self):
        self._sync_from_fields()
        group = self._current_group()
        group.setdefault("items", []).append({"id": "", "label": f"新{TERM_ITEM}", "note": "", "tags": [], "aliases": [], "meta": {}, "metadata_source": DEFAULT_REVIEW_STATUS})
        self.current_item_index = len(group["items"]) - 1
        self._refresh_items()
        self._select_item(self.current_item_index, notify=False)
        self._load_item_fields()
        self._emit_change()

    def delete_item(self):
        item = self._current_item()
        if item is None:
            return
        if not messagebox.askyesno("确认删除", f"确认删除{TERM_ITEM}“{item.get('label', '')}”吗？"):
            return
        group = self._current_group()
        del group["items"][self.current_item_index]
        self.current_item_index = None
        self._refresh_items()
        self._load_item_fields()
        self._refresh_summary()
        self._emit_change()

    def duplicate_item(self):
        item = self._current_item()
        if item is None:
            return
        self._sync_from_fields()
        group = self._current_group()
        copied = copy.deepcopy(item)
        copied["id"] = ""
        copied["label"] = f"{copied.get('label', TERM_ITEM)} 副本".strip()
        insert_at = self.current_item_index + 1
        group.setdefault("items", []).insert(insert_at, copied)
        self.current_item_index = insert_at
        self._refresh_items()
        self._select_item(self.current_item_index, notify=False)
        self._load_item_fields()
        self._refresh_summary()
        self._emit_change()

    def mark_current_item_reviewed(self):
        item = self._current_item()
        if item is None:
            return
        self._sync_from_fields()
        item = self._current_item()
        if item is None:
            return
        item["metadata_source"] = REVIEWED_STATUS
        self.item_source_var.set(REVIEWED_STATUS)
        self._refresh_items(keep_selection=True)
        self._refresh_summary()
        self._emit_change()

    def _apply_custom_field(self, name: str, value: str):
        clean_name = (name or "").strip()
        clean_value = (value or "").strip()
        if not clean_name or clean_name in CORE_META_FIELDS:
            return False
        self._sync_from_fields()
        item = self._current_item()
        if item is None:
            return False
        item.setdefault("meta", {})[clean_name] = clean_value
        self._load_item_fields()
        self._refresh_items(keep_selection=True)
        self._emit_change()
        return True

    def _open_custom_field_dialog(self, modal: bool = True):
        top = self.winfo_toplevel()
        dialog = ctk.CTkToplevel(top)
        dialog.title("添加自定义字段")
        dialog.resizable(False, False)
        dialog.configure(fg_color=self.colors.get("surface", "#FFFFFF"))
        try:
            dialog.transient(top)
        except Exception:
            pass

        result = {"accepted": False, "name": "", "value": ""}

        container = ctk.CTkFrame(dialog, fg_color="transparent")
        container.pack(fill=tk.BOTH, expand=True, padx=20, pady=16)

        ctk.CTkLabel(
            container,
            text="字段名称",
            font=self.font_small,
            text_color=self.colors.get("muted", "#64748B"),
        ).pack(anchor="w")
        name_var = tk.StringVar()
        name_entry = self._entry(container, name_var, placeholder="例如：发音人备注 / 调类")
        name_entry.pack(fill=tk.X, pady=(4, 10))

        ctk.CTkLabel(
            container,
            text="字段内容",
            font=self.font_small,
            text_color=self.colors.get("muted", "#64748B"),
        ).pack(anchor="w")
        value_var = tk.StringVar()
        value_entry = self._entry(container, value_var, placeholder="请输入字段内容")
        value_entry.pack(fill=tk.X, pady=(4, 8))

        error_label = ctk.CTkLabel(
            container,
            text="",
            font=self.font_small,
            text_color=self.colors.get("danger", "#EF4444"),
            anchor="w",
        )
        error_label.pack(fill=tk.X, pady=(0, 8))

        def on_cancel(_event=None):
            result["accepted"] = False
            try:
                if dialog.winfo_exists():
                    dialog.destroy()
            except Exception:
                pass
            return "break"

        def on_confirm(_event=None):
            clean_name = name_var.get().strip()
            clean_value = value_var.get().strip()
            if not clean_name:
                error_label.configure(text="字段名称不能为空。")
                try:
                    getattr(name_entry, "_entry", name_entry).focus_set()
                except Exception:
                    pass
                return "break"
            if clean_name in CORE_META_FIELDS:
                error_label.configure(text=f"“{clean_name}”为内置核心字段，请使用其他名称。")
                try:
                    getattr(name_entry, "_entry", name_entry).focus_set()
                except Exception:
                    pass
                return "break"
            result["accepted"] = True
            result["name"] = clean_name
            result["value"] = clean_value
            try:
                if dialog.winfo_exists():
                    dialog.destroy()
            except Exception:
                pass
            if not modal:
                self._apply_custom_field(clean_name, clean_value)
            return "break"

        btn_row = ctk.CTkFrame(container, fg_color="transparent")
        btn_row.pack(fill=tk.X, pady=(4, 0))
        cancel_btn = self._button(btn_row, "取消", on_cancel, "secondary", width=84, height=32)
        cancel_btn.pack(side=tk.RIGHT, padx=(8, 0))
        confirm_btn = self._button(btn_row, "确定", on_confirm, "primary", width=84, height=32)
        confirm_btn.pack(side=tk.RIGHT)

        name_entry.bind("<Return>", lambda _e: getattr(value_entry, "_entry", value_entry).focus_set())
        value_entry.bind("<Return>", on_confirm)
        dialog.bind("<Escape>", on_cancel)
        dialog.protocol("WM_DELETE_WINDOW", on_cancel)

        dialog.name_var = name_var
        dialog.value_var = value_var
        dialog.name_entry = name_entry
        dialog.value_entry = value_entry
        dialog.error_label = error_label
        dialog.confirm_btn = confirm_btn
        dialog.cancel_btn = cancel_btn
        dialog._on_confirm = on_confirm
        dialog._on_cancel = on_cancel
        dialog._result = result

        dialog.update_idletasks()
        dlg_w = 340
        dlg_h = max(dialog.winfo_reqheight(), 230)
        try:
            px = top.winfo_rootx() + max((top.winfo_width() - dlg_w) // 2, 0)
            py = top.winfo_rooty() + max((top.winfo_height() - dlg_h) // 2, 0)
            dialog.geometry(f"{dlg_w}x{dlg_h}+{px}+{py}")
        except Exception:
            dialog.geometry(f"{dlg_w}x{dlg_h}")

        try:
            getattr(name_entry, "_entry", name_entry).focus_set()
        except Exception:
            pass

        if modal:
            try:
                dialog.grab_set()
            except Exception:
                pass
            dialog.wait_window()
            if result["accepted"]:
                self._apply_custom_field(result["name"], result["value"])
            return result
        return dialog

    def add_custom_field(self):
        item = self._current_item()
        if item is None:
            messagebox.showwarning("提示", f"请先选择一个{TERM_ITEM}。")
            return
        return self._open_custom_field_dialog(modal=True)

    def mark_ai_reviewed(self):
        self.set_document(mark_ai_fields_reviewed(self.get_document()), path=self.current_path)
        messagebox.showinfo("完成", "已把 AI 推断字段标记为已人工复核。")

    def check_document(self, expected_count: Optional[int] = None):
        warnings = validate_wordlist_document(self.get_document(), expected_count=expected_count)
        if not warnings:
            messagebox.showinfo("检查结果", "高级字表检查通过。")
        else:
            messagebox.showwarning("检查结果", "\n".join(warnings[:20]) + ("\n..." if len(warnings) > 20 else ""))
        return warnings

    def get_flat_words(self):
        _groups, flat_words, _records = flatten_wordlist_document(self.get_document())
        return flat_words

    def get_flattened(self):
        return flatten_wordlist_document(self.get_document())

