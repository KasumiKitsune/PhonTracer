"""
Reusable centered empty-state overlay widget for PhonTracer GUI surfaces.
"""
import tkinter as tk
import customtkinter as ctk

from .ctk_patches import PHONTRACER_THEME, CTkReleaseButton

_UNSET = object()


class EmptyStateOverlay(ctk.CTkFrame):
    """轻量可复用空状态覆盖层，基于 CTkFrame 与居中 place 布局。

    隐藏时调用 place_forget() 完全移出布局，避免阻断底层控件的滚轮、右键菜单、拖拽排序与快捷键事件。
    """

    def __init__(
        self,
        master,
        title: str = "",
        subtitle: str = "",
        action_text: str | None = None,
        action_command=None,
        secondary_action_text: str | None = None,
        secondary_action_command=None,
        *,
        compact: bool = False,
        wraplength: int = 280,
        fg_color=None,
        border_width: int = 0,
        border_color=None,
        corner_radius: int = 12,
        font_family: str = "Microsoft YaHei",
        **kwargs,
    ):
        resolved_fg = PHONTRACER_THEME["surface_card"] if fg_color is None else fg_color
        resolved_border = PHONTRACER_THEME["border_subtle"] if border_color is None else border_color
        super().__init__(
            master,
            fg_color=resolved_fg,
            border_width=border_width,
            border_color=resolved_border,
            corner_radius=corner_radius,
            **kwargs,
        )

        self._compact = bool(compact)
        self._font_family = font_family
        self._wraplength = wraplength
        self._visible = False
        self._action_text = action_text
        self._action_command = action_command
        self._secondary_action_text = secondary_action_text
        self._secondary_action_command = secondary_action_command

        pad_x = 12 if self._compact else 24
        pad_y = 6 if self._compact else 18
        title_size = 13 if self._compact else 17
        subtitle_size = 11 if self._compact else 12
        btn_height = 26 if self._compact else 32
        btn_radius = 13 if self._compact else 16
        btn_font_size = 11 if self._compact else 12

        try:
            title_font = ctk.CTkFont(family=font_family, size=title_size, weight="bold")
            subtitle_font = ctk.CTkFont(family=font_family, size=subtitle_size)
            button_font = ctk.CTkFont(family=font_family, size=btn_font_size, weight="bold")
        except Exception:
            title_font = (font_family, title_size, "bold")
            subtitle_font = (font_family, subtitle_size)
            button_font = (font_family, btn_font_size, "bold")

        self._inner = ctk.CTkFrame(self, fg_color="transparent")
        self._inner.pack(padx=pad_x, pady=pad_y)

        self.title_label = ctk.CTkLabel(
            self._inner,
            text=title or "",
            font=title_font,
            text_color=PHONTRACER_THEME["text_primary"],
            justify="center",
            wraplength=wraplength,
        )

        self.subtitle_label = ctk.CTkLabel(
            self._inner,
            text=subtitle or "",
            font=subtitle_font,
            text_color=PHONTRACER_THEME["text_muted"],
            justify="center",
            wraplength=wraplength,
        )

        self._actions_frame = ctk.CTkFrame(self._inner, fg_color="transparent")

        self.action_button = CTkReleaseButton(
            self._actions_frame,
            text=action_text or "",
            command=action_command,
            height=btn_height,
            corner_radius=btn_radius,
            font=button_font,
            fg_color=PHONTRACER_THEME["primary"],
            hover_color=PHONTRACER_THEME["primary_hover"],
            text_color="#FFFFFF",
            width=96 if self._compact else 112,
        )

        self.secondary_button = CTkReleaseButton(
            self._actions_frame,
            text=secondary_action_text or "",
            command=secondary_action_command,
            height=btn_height,
            corner_radius=btn_radius,
            font=button_font,
            fg_color=PHONTRACER_THEME["accent_soft"],
            hover_color=PHONTRACER_THEME["accent_hover"],
            text_color=PHONTRACER_THEME["accent_text"],
            width=96 if self._compact else 112,
        )

        self._sync_layout()

    def _sync_layout(self):
        self.title_label.pack_forget()
        self.subtitle_label.pack_forget()
        self._actions_frame.pack_forget()
        self.action_button.pack_forget()
        self.secondary_button.pack_forget()

        title_text = str(self.title_label.cget("text") or "").strip()
        subtitle_text = str(self.subtitle_label.cget("text") or "").strip()
        has_primary = bool(self._action_text)
        has_secondary = bool(self._secondary_action_text)

        if title_text:
            self.title_label.pack(pady=(0, 2 if self._compact else 6))

        if subtitle_text:
            self.subtitle_label.pack(pady=(0, 6 if (has_primary or has_secondary) else 0) if self._compact else (0, 12 if (has_primary or has_secondary) else 0))

        if has_primary or has_secondary:
            if has_primary:
                self.action_button.pack(side=tk.LEFT, padx=(0, 8 if has_secondary else 0))
            if has_secondary:
                self.secondary_button.pack(side=tk.LEFT)
            self._actions_frame.pack(pady=(2 if self._compact else 4, 0))

    def set_content(
        self,
        *,
        title=_UNSET,
        subtitle=_UNSET,
        action_text=_UNSET,
        action_command=_UNSET,
        secondary_action_text=_UNSET,
        secondary_action_command=_UNSET,
    ):
        if title is not _UNSET:
            self.title_label.configure(text=title or "")
        if subtitle is not _UNSET:
            self.subtitle_label.configure(text=subtitle or "")
        if action_text is not _UNSET:
            self._action_text = action_text
            self.action_button.configure(text=action_text or "")
        if action_command is not _UNSET:
            self._action_command = action_command
            self.action_button.configure(command=action_command)
        if secondary_action_text is not _UNSET:
            self._secondary_action_text = secondary_action_text
            self.secondary_button.configure(text=secondary_action_text or "")
        if secondary_action_command is not _UNSET:
            self._secondary_action_command = secondary_action_command
            self.secondary_button.configure(command=secondary_action_command)
        self._sync_layout()

    def show(
        self,
        *,
        title=_UNSET,
        subtitle=_UNSET,
        action_text=_UNSET,
        action_command=_UNSET,
        secondary_action_text=_UNSET,
        secondary_action_command=_UNSET,
        relx: float = 0.5,
        rely: float = 0.5,
        anchor: str = "center",
    ):
        if any(
            v is not _UNSET
            for v in (
                title,
                subtitle,
                action_text,
                action_command,
                secondary_action_text,
                secondary_action_command,
            )
        ):
            self.set_content(
                title=title,
                subtitle=subtitle,
                action_text=action_text,
                action_command=action_command,
                secondary_action_text=secondary_action_text,
                secondary_action_command=secondary_action_command,
            )
        self.place(relx=relx, rely=rely, anchor=anchor)
        try:
            self.lift()
        except Exception:
            pass
        self._visible = True

    def hide(self):
        self.place_forget()
        self._visible = False

    def set_visible(self, visible: bool, **kwargs):
        if visible:
            self.show(**kwargs)
        else:
            self.hide()

    @property
    def is_visible(self) -> bool:
        try:
            return bool(self._visible and self.winfo_manager() == "place")
        except Exception:
            return bool(self._visible)
