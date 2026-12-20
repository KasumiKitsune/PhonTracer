"""
CustomTkinter widget patches and theme constants.
"""
import errno
import json
import logging
import sys
import weakref
import tkinter as tk
from tkinter import messagebox, ttk
import zipfile
import customtkinter as ctk

from modules.gui.theme_tokens import (
    PHONTRACER_THEME,
    PHONTRACER_FONTS,
    PHONTRACER_RADII,
    PHONTRACER_TABLE,
    theme_color,
    build_toolkit_colors,
)


def configure_treeview_style(
    style=None,
    style_name: str = "Treeview",
    density: str = "standard",
    font_family: str = None,
    bold_rows: bool = False,
    layout_borderless: bool = True,
    mode: str = "light",
):
    """Configure a unified ttk.Treeview style using PHONTRACER_THEME and PHONTRACER_TABLE."""
    if style is None:
        style = ttk.Style()
    try:
        if style.theme_use() != "default":
            style.theme_use("default")
    except Exception:
        pass

    spec = PHONTRACER_TABLE.get(density, PHONTRACER_TABLE["standard"])
    family = font_family or PHONTRACER_FONTS["ui"]
    row_font = (family, spec["font_size"], "bold") if bold_rows else (family, spec["font_size"])
    heading_font = (family, spec["font_size"], "bold")

    if layout_borderless and style_name == "Treeview":
        try:
            style.layout("Treeview", [("Treeview.treearea", {"sticky": "nswe"})])
        except Exception:
            pass

    style.configure(
        style_name,
        font=row_font,
        rowheight=spec["rowheight"],
        background=theme_color("surface_card", mode),
        fieldbackground=theme_color("surface_card", mode),
        foreground=theme_color("text_primary", mode),
        borderwidth=0,
        relief="flat",
    )
    style.configure(
        f"{style_name}.Heading",
        font=heading_font,
        background=theme_color("surface_subtle", mode),
        foreground=theme_color("text_secondary", mode),
        padding=spec["heading_padding"],
        borderwidth=0,
        relief="flat",
    )
    style.map(
        style_name,
        background=[("selected", theme_color("primary", mode))],
        foreground=[("selected", theme_color("text_on_primary", mode))],
    )
    return style


def _resolve_theme_color(color_spec):
    """Resolve a (light, dark) color tuple or hex string for the active appearance mode."""
    if isinstance(color_spec, (tuple, list)) and len(color_spec) >= 2:
        is_dark = str(ctk.get_appearance_mode()).lower() == "dark"
        return color_spec[1] if is_dark else color_spec[0]
    return color_spec


def _draw_canvas_focus_ring(canvas, width, height, corner_radius=6, color=None, tag="phontracer_focus_ring", line_width=2, inset=1):
    """Draw a rounded focus ring inside canvas bounds without shifting widget geometry."""
    if canvas is None:
        return
    try:
        canvas.delete(tag)
        w = int(width)
        h = int(height)
        if w <= 4 or h <= 4:
            return
        ring_color = color or _resolve_theme_color(PHONTRACER_THEME["primary"])
        x0 = float(inset)
        y0 = float(inset)
        x1 = float(w - inset - 1)
        y1 = float(h - inset - 1)
        r = max(0.0, min(float(corner_radius), (x1 - x0) / 2.0, (y1 - y0) / 2.0))
        if r <= 1.0:
            canvas.create_rectangle(x0, y0, x1, y1, outline=ring_color, width=line_width, tags=(tag,))
        else:
            pts = [
                x0 + r, y0,
                x1 - r, y0,
                x1, y0,
                x1, y0 + r,
                x1, y1 - r,
                x1, y1,
                x1 - r, y1,
                x0 + r, y1,
                x0, y1,
                x0, y1 - r,
                x0, y0 + r,
                x0, y0,
            ]
            canvas.create_polygon(pts, smooth=True, fill="", outline=ring_color, width=line_width, tags=(tag,))
    except Exception:
        pass


def bind_treeview_focus_indicator(tree, container, focus_border_width=2):
    """Highlight a ttk.Treeview's CTkFrame container border on keyboard focus."""
    if tree is None or container is None or getattr(tree, "_phontracer_focus_ring_bound", False):
        return
    tree._phontracer_focus_ring_bound = True

    try:
        base_border_width = container.cget("border_width")
    except Exception:
        base_border_width = 1
    try:
        base_border_color = container.cget("border_color")
    except Exception:
        base_border_color = PHONTRACER_THEME["border_subtle"]

    def _on_focus_in(_event=None):
        try:
            container.configure(
                border_width=max(focus_border_width, int(base_border_width or 0)),
                border_color=PHONTRACER_THEME["primary"],
            )
        except Exception:
            pass
        try:
            children = tree.get_children()
            if children and not tree.focus():
                first = children[0]
                tree.focus(first)
                if not tree.selection():
                    tree.selection_set(first)
        except Exception:
            pass

    def _on_focus_out(_event=None):
        try:
            container.configure(
                border_width=base_border_width,
                border_color=base_border_color,
            )
        except Exception:
            pass

    try:
        tree.bind("<FocusIn>", _on_focus_in, add="+")
        tree.bind("<FocusOut>", _on_focus_out, add="+")
    except Exception:
        pass



def install_dynamic_checkbox_patch():
    """全局补丁：使所有 CTkCheckBox 在未勾选时为圆角矩形(6)，勾选后为圆形(1000)。"""
    if getattr(ctk.CTkCheckBox, "_phontracer_dynamic_radius_patched", False):
        return
    orig_draw = getattr(ctk.CTkCheckBox, "_orig_unpatched_draw", ctk.CTkCheckBox._draw)
    ctk.CTkCheckBox._orig_unpatched_draw = orig_draw

    def _patched_checkbox_draw(self, no_color_updates=False):
        if getattr(self, "_check_state", False):
            self._corner_radius = 1000
        else:
            self._corner_radius = 6
        return orig_draw(self, no_color_updates)

    ctk.CTkCheckBox._draw = _patched_checkbox_draw
    ctk.CTkCheckBox._phontracer_dynamic_radius_patched = True


install_dynamic_checkbox_patch()


MIN_TARGET_SIZE = 24


def is_icon_or_symbol_text(text) -> bool:
    """Return True if text is empty/None or a single non-alphanumeric symbol."""
    if text is None:
        return True
    stripped = str(text).strip()
    if not stripped:
        return True
    return len(stripped) == 1 and not stripped.isalnum()


class CTkReleaseButton(ctk.CTkButton):
    """
    自定义按钮类，将 command 触发时机从“按下”改为“松开且在按钮范围内”，
    在 state="disabled" 时自动降饱和切换为低饱和中性禁用视觉，恢复 "normal" 时还原，
    并支持完整的键盘焦点、焦点环以及 Return / Space 激活。
    """

    DEFAULT_DISABLED_FG_COLOR = ("#F1F5F9", "#1E293B")
    DEFAULT_DISABLED_TEXT_COLOR = ("#94A3B8", "#64748B")
    DEFAULT_DISABLED_BORDER_COLOR = ("#E2E8F0", "#334155")

    def __init__(self, master=None, **kwargs):
        # 1. 拦截 command 与禁用态自定义视觉参数
        self._release_command = kwargs.pop("command", None)
        self._disabled_fg_color = kwargs.pop("disabled_fg_color", self.DEFAULT_DISABLED_FG_COLOR)
        self._disabled_text_color = kwargs.pop("disabled_text_color", self.DEFAULT_DISABLED_TEXT_COLOR)
        self._disabled_border_color = kwargs.pop("disabled_border_color", self.DEFAULT_DISABLED_BORDER_COLOR)
        self._disabled_image = kwargs.pop("disabled_image", None)
        initial_state = kwargs.pop("state", "normal")

        # 强制最小点击目标尺寸 (WCAG 2.2 SC 2.5.8: >= 24x24)
        for dim_key in ("width", "height"):
            if dim_key in kwargs and isinstance(kwargs[dim_key], (int, float)) and 0 < kwargs[dim_key] < MIN_TARGET_SIZE:
                kwargs[dim_key] = MIN_TARGET_SIZE

        # 2. 以 normal 状态初始化父类，确保完整捕获启用态默认配色
        super().__init__(master, state="normal", **kwargs)
        # 3. 保存初始边框与禁用视觉状态，避免焦点环污染 _enabled_style 或覆盖禁用边框
        self._is_pressed = False
        self._is_focused = False
        self._is_disabled_visual = False
        self._base_border_width = getattr(self, "_border_width", 0)
        self._base_border_color = getattr(self, "_border_color", PHONTRACER_THEME["border_subtle"])
        self._enabled_style = self._snapshot_enabled_style()
        self._sync_takefocus()
        self._bind_keyboard_events()

        if self._release_command:
            self._bind_release_events()

        if initial_state == "disabled":
            self.configure(state="disabled")

    def _snapshot_enabled_style(self):
        bw = self._base_border_width if getattr(self, "_is_focused", False) else super().cget("border_width")
        bc = self._base_border_color if getattr(self, "_is_focused", False) else super().cget("border_color")
        return {
            "fg_color": super().cget("fg_color"),
            "text_color": super().cget("text_color"),
            "text_color_disabled": super().cget("text_color_disabled"),
            "border_color": bc,
            "border_width": bw,
            "image": super().cget("image"),
        }

    def _apply_disabled_visual(self, extra_kwargs=None):
        if not self._is_disabled_visual:
            self._enabled_style = self._snapshot_enabled_style()
            self._is_disabled_visual = True

        enabled_fg = self._enabled_style.get("fg_color")
        enabled_bw = self._enabled_style.get("border_width", 0) or 0
        is_transparent = enabled_fg == "transparent"

        apply_kwargs = dict(extra_kwargs or {})
        apply_kwargs["state"] = "disabled"
        apply_kwargs["fg_color"] = "transparent" if is_transparent else self._disabled_fg_color
        apply_kwargs["text_color"] = self._disabled_text_color
        apply_kwargs["text_color_disabled"] = self._disabled_text_color
        if not is_transparent:
            apply_kwargs["border_color"] = self._disabled_border_color
            apply_kwargs["border_width"] = max(1, enabled_bw)
        if self._disabled_image is not None:
            apply_kwargs["image"] = self._disabled_image
        return apply_kwargs

    def _apply_enabled_visual(self, extra_kwargs=None):
        apply_kwargs = dict(extra_kwargs or {})
        apply_kwargs["state"] = "normal"
        if self._is_disabled_visual:
            self._is_disabled_visual = False
            for key in ("fg_color", "text_color", "text_color_disabled", "border_color", "border_width", "image"):
                if key not in apply_kwargs and key in self._enabled_style:
                    apply_kwargs[key] = self._enabled_style[key]
        return apply_kwargs

    def focus_set(self):
        return tk.Frame.focus_set(self)

    def focus_force(self):
        return tk.Frame.focus_force(self)

    def _sync_takefocus(self):
        disabled = str(self.cget("state")).lower() == "disabled"
        try:
            tk.Frame.configure(self, takefocus=0 if disabled else 1)
        except Exception:
            pass
        for attr in ("_canvas", "_text_label", "_image_label"):
            sub = getattr(self, attr, None)
            if sub is not None:
                try:
                    sub.configure(takefocus=0)
                except Exception:
                    pass

    def _bind_keyboard_events(self):
        if getattr(self, "_keyboard_events_bound", False):
            return
        try:
            tk.Frame.bind(self, "<FocusIn>", self._on_focus_in, add="+")
            tk.Frame.bind(self, "<FocusOut>", self._on_focus_out, add="+")
            tk.Frame.bind(self, "<Return>", self._on_key_activate, add="+")
            tk.Frame.bind(self, "<space>", self._on_key_activate, add="+")
            self._keyboard_events_bound = True
        except Exception:
            pass

    def _apply_focus_ring(self, focused: bool):
        self._is_focused = bool(focused)
        try:
            if self._is_focused and not self._is_disabled_visual and str(self.cget("state")).lower() != "disabled":
                focus_bw = max(2, int(self._base_border_width or 0))
                super().configure(border_width=focus_bw, border_color=PHONTRACER_THEME["primary"])
                self._draw_inner_contrast_ring()
            else:
                self._clear_inner_contrast_ring()
                # Do NOT overwrite #72's muted disabled border when disabled!
                if self._is_disabled_visual or str(self.cget("state")).lower() == "disabled":
                    return
                super().configure(
                    border_width=self._base_border_width,
                    border_color=self._base_border_color,
                )
        except Exception:
            pass

    def _draw_inner_contrast_ring(self):
        canvas = getattr(self, "_canvas", None)
        if canvas is None:
            return
        try:
            canvas.delete("phontracer_focus_inner")
            fg = self._apply_appearance_mode(self._fg_color) if hasattr(self, "_apply_appearance_mode") else None
            primary = _resolve_theme_color(PHONTRACER_THEME["primary"])
            primary_hover = _resolve_theme_color(PHONTRACER_THEME["primary_hover"])
            if fg and str(fg).lower() in (str(primary).lower(), str(primary_hover).lower()):
                w = max(int(canvas.winfo_width()), int(self._apply_widget_scaling(self._current_width)))
                h = max(int(canvas.winfo_height()), int(self._apply_widget_scaling(self._current_height)))
                cr = max(0, int(self._apply_widget_scaling(self._corner_radius)) - 2)
                inner_color = "#0F172A" if str(ctk.get_appearance_mode()).lower() == "dark" else "#FFFFFF"
                _draw_canvas_focus_ring(
                    canvas, w, h, corner_radius=cr, color=inner_color,
                    tag="phontracer_focus_inner", line_width=1, inset=3,
                )
        except Exception:
            pass

    def _clear_inner_contrast_ring(self):
        canvas = getattr(self, "_canvas", None)
        if canvas is not None:
            try:
                canvas.delete("phontracer_focus_inner")
            except Exception:
                pass

    def _draw(self, no_color_updates=False):
        res = super()._draw(no_color_updates=no_color_updates)
        if getattr(self, "_is_focused", False) and not self._is_disabled_visual:
            self._draw_inner_contrast_ring()
        return res

    def _on_focus_in(self, event=None):
        if self._is_disabled_visual or str(self.cget("state")).lower() == "disabled":
            return
        self._apply_focus_ring(True)

    def _on_focus_out(self, event=None):
        self._apply_focus_ring(False)

    def _on_key_activate(self, event=None):
        if self._is_disabled_visual or str(self.cget("state")).lower() == "disabled":
            return "break"
        if callable(self._release_command):
            self._release_command()
        return "break"

    def _bind_release_events(self):
        widgets = [self]
        for attr in ("_canvas", "_text_label", "_image_label"):
            if hasattr(self, attr):
                w = getattr(self, attr)
                if w:
                    widgets.append(w)
        for w in widgets:
            if not getattr(w, "_release_events_bound", False):
                try:
                    w.bind("<ButtonPress-1>", self._on_press, add="+")
                    w.bind("<ButtonRelease-1>", self._on_release, add="+")
                    w._release_events_bound = True
                except Exception:
                    pass

    def configure(self, require_redraw=False, **kwargs):
        if "command" in kwargs:
            self._release_command = kwargs.pop("command")
        if "disabled_fg_color" in kwargs:
            self._disabled_fg_color = kwargs.pop("disabled_fg_color")
        if "disabled_text_color" in kwargs:
            self._disabled_text_color = kwargs.pop("disabled_text_color")
        if "disabled_border_color" in kwargs:
            self._disabled_border_color = kwargs.pop("disabled_border_color")
        if "disabled_image" in kwargs:
            self._disabled_image = kwargs.pop("disabled_image")

        # Track caller-supplied base border before disabled/focus transforms
        if "border_width" in kwargs:
            self._base_border_width = kwargs["border_width"]
        if "border_color" in kwargs:
            self._base_border_color = kwargs["border_color"]

        target_state = kwargs.pop("state", None)
        currently_disabled = self._is_disabled_visual

        if target_state == "disabled":
            for key in ("fg_color", "text_color", "text_color_disabled", "border_color", "border_width", "image"):
                if key in kwargs:
                    self._enabled_style[key] = kwargs.pop(key)
            kwargs = self._apply_disabled_visual(kwargs)
        elif target_state == "normal":
            kwargs = self._apply_enabled_visual(kwargs)
            for key in ("fg_color", "text_color", "text_color_disabled", "border_color", "border_width", "image"):
                if key in kwargs:
                    self._enabled_style[key] = kwargs[key]
        elif currently_disabled:
            for key in ("fg_color", "text_color", "text_color_disabled", "border_color", "border_width", "image"):
                if key in kwargs:
                    self._enabled_style[key] = kwargs.pop(key)
            kwargs = self._apply_disabled_visual(kwargs)
        else:
            for key in ("fg_color", "text_color", "text_color_disabled", "border_color", "border_width", "image"):
                if key in kwargs:
                    self._enabled_style[key] = kwargs[key]
        res = super().configure(require_redraw=require_redraw, **kwargs)
        self._sync_takefocus()
        if str(self.cget("state")).lower() == "disabled" and self._is_focused:
            self._apply_focus_ring(False)
        elif self._is_focused and ("border_width" in kwargs or "border_color" in kwargs or "fg_color" in kwargs):
            self._apply_focus_ring(True)
        if self._release_command:
            self._bind_release_events()
        return res

    config = configure

    def cget(self, attribute_name: str):
        if attribute_name == "command":
            return self._release_command
        if attribute_name == "disabled_fg_color":
            return self._disabled_fg_color
        if attribute_name == "disabled_text_color":
            return self._disabled_text_color
        if attribute_name == "disabled_border_color":
            return self._disabled_border_color
        if attribute_name == "disabled_image":
            return self._disabled_image
        return super().cget(attribute_name)

    def _on_press(self, event):
        if self.cget("state") == "disabled":
            return
        self._is_pressed = True

    def _on_release(self, event):
        if not getattr(self, "_is_pressed", False):
            return
        self._is_pressed = False

        # 如果按钮被禁用，则不响应
        if self.cget("state") == "disabled":
            return

        # 4. 核心：判断松开时，鼠标是否还在按钮的区域内
        x, y = self.winfo_pointerxy()
        btn_x = self.winfo_rootx()
        btn_y = self.winfo_rooty()
        btn_w = self.winfo_width()
        btn_h = self.winfo_height()

        if btn_x <= x <= btn_x + btn_w and btn_y <= y <= btn_y + btn_h:
            if self._release_command:
                self._release_command()



def _get_physical_screen_bounds(*args, **kwargs):
    from .dropdown_popover import _get_physical_screen_bounds as _impl
    return _impl(*args, **kwargs)


class ToolTip:
    active_tip = None       # 类变量：追踪当前正在显示的 ToolTip 实例，确保全局同时仅有一个 ToolTip 处于显示状态
    _global_bound = False   # 类变量：兼容标记，指示已绑定全局事件
    _global_bound_roots = weakref.WeakSet()

    def __init__(self, widget, text):
        self.widget = widget
        self.text = text
        self.tipwindow = None
        self.id = None
        self._hide_job = None
        self._trigger_source = None  # "pointer" | "focus"
        self._has_focus = False

        # 递归绑定事件到所有内部子控件上，确保 100% 灵敏触发
        self._bind_widget(self.widget)

        # 每个 Tk 根窗口仅全局绑定一次，滚动/点击/Escape 均立即隐藏当前 ToolTip（不移动焦点或指针）
        try:
            try:
                toplevel = self.widget.nametowidget(".")
            except Exception:
                toplevel = self.widget.winfo_toplevel()
            if toplevel is not None and toplevel not in ToolTip._global_bound_roots:
                toplevel.bind_all("<MouseWheel>", ToolTip.hide_current_tip, add="+")
                toplevel.bind_all("<ButtonPress>", ToolTip.hide_current_tip, add="+")
                toplevel.bind_all("<Button-4>", ToolTip.hide_current_tip, add="+")
                toplevel.bind_all("<Button-5>", ToolTip.hide_current_tip, add="+")
                toplevel.bind_all("<Escape>", ToolTip.hide_current_tip, add="+")
                ToolTip._global_bound_roots.add(toplevel)
                ToolTip._global_bound = True
        except Exception:
            pass

    @classmethod
    def hide_current_tip(cls, event=None):
        if cls.active_tip:
            cls.active_tip._cancel_hide()
            cls.active_tip.unschedule()
            cls.active_tip.hidetip()
            cls.active_tip = None

    def _bind_widget(self, w):
        try:
            w.bind("<Enter>", self.enter, add="+")
            w.bind("<Leave>", self.leave, add="+")
            w.bind("<FocusIn>", self.focus_in, add="+")
            w.bind("<FocusOut>", self.focus_out, add="+")
        except Exception:
            pass
        if isinstance(w, tk.Misc):
            try:
                tk.Misc.bind(w, "<FocusIn>", self.focus_in, add="+")
                tk.Misc.bind(w, "<FocusOut>", self.focus_out, add="+")
            except Exception:
                pass

        # CustomTkinter 控件可能包含的内部原生子控件
        for attr in ("_canvas", "_text_label", "_image_label", "_entry", "_check_box"):
            if hasattr(w, attr):
                sub = getattr(w, attr)
                if sub:
                    try:
                        sub.bind("<Enter>", self.enter, add="+")
                        sub.bind("<Leave>", self.leave, add="+")
                        sub.bind("<FocusIn>", self.focus_in, add="+")
                        sub.bind("<FocusOut>", self.focus_out, add="+")
                    except Exception:
                        pass

        # 递归遍历子控件并绑定，使得容器类控件（如 CTkFrame）子项也能触发 Tooltip
        try:
            for child in w.winfo_children():
                self._bind_widget(child)
        except Exception:
            pass

    def set_text(self, text):
        self.text = text
        if self.tipwindow is not None:
            try:
                for child in self.tipwindow.winfo_children():
                    if isinstance(child, tk.Label):
                        child.configure(text=text)
            except Exception:
                pass

    def _is_descendant(self, candidate):
        w = candidate
        while w is not None:
            if w == self.widget:
                return True
            w = getattr(w, "master", None)
        return False

    def _pointer_in_rect(self, target_widget):
        if target_widget is None:
            return False
        try:
            if not target_widget.winfo_exists():
                return False
            x, y = target_widget.winfo_pointerxy()
            rx = target_widget.winfo_rootx()
            ry = target_widget.winfo_rooty()
            rw = target_widget.winfo_width()
            rh = target_widget.winfo_height()
            return rx <= x <= rx + rw and ry <= y <= ry + rh
        except Exception:
            return False

    def _pointer_in_widget_or_tip(self):
        return self._pointer_in_rect(self.widget) or self._pointer_in_rect(self.tipwindow)

    def _cancel_hide(self):
        job = self._hide_job
        self._hide_job = None
        if job:
            try:
                self.widget.after_cancel(job)
            except Exception:
                pass

    def _schedule_hide(self, delay_ms=150):
        self._cancel_hide()
        try:
            if self.widget.winfo_exists():
                self._hide_job = self.widget.after(delay_ms, self._hide_if_pointer_outside)
                return
        except Exception:
            pass
        self.hidetip()

    def _hide_if_pointer_outside(self):
        self._hide_job = None
        if self._has_focus and self._trigger_source == "focus":
            return
        if self._pointer_in_widget_or_tip():
            return
        self.unschedule()
        self.hidetip()

    def enter(self, event=None):
        self._cancel_hide()
        # 进入新控件时，立即关掉并取消排队中的其他 ToolTip
        if ToolTip.active_tip and ToolTip.active_tip != self:
            ToolTip.active_tip._cancel_hide()
            ToolTip.active_tip.unschedule()
            ToolTip.active_tip.hidetip()
            ToolTip.active_tip = None
        self._trigger_source = "pointer"
        if self.tipwindow is None:
            self.schedule()

    def leave(self, event=None):
        if self._has_focus and self._trigger_source == "focus":
            return
        if self._pointer_in_widget_or_tip():
            return
        self.unschedule()
        if self.tipwindow is not None:
            # 留出短暂缓冲期，允许用户将鼠标平稳移动到 tipwindow 上悬停阅读（WCAG 2.2 SC 1.4.13）
            self._schedule_hide(150)
        else:
            self.hidetip()

    def focus_in(self, event=None):
        self._cancel_hide()
        if ToolTip.active_tip and ToolTip.active_tip != self:
            ToolTip.active_tip._cancel_hide()
            ToolTip.active_tip.unschedule()
            ToolTip.active_tip.hidetip()
            ToolTip.active_tip = None
        self._has_focus = True
        self._trigger_source = "focus"
        self.unschedule()
        if self.tipwindow is None:
            self.showtip()

    def focus_out(self, event=None):
        try:
            focused = self.widget.focus_get()
            if focused is not None and self._is_descendant(focused):
                return
        except Exception:
            pass
        self._has_focus = False
        self._cancel_hide()
        self.unschedule()
        self.hidetip()

    def _on_tip_enter(self, event=None):
        self._cancel_hide()

    def _on_tip_leave(self, event=None):
        if self._has_focus and self._trigger_source == "focus":
            return
        if not self._pointer_in_widget_or_tip():
            self._schedule_hide(150)

    def schedule(self):
        self.unschedule()
        try:
            if self.widget.winfo_exists():
                self.id = self.widget.after(500, self.showtip)
        except Exception:
            pass

    def unschedule(self):
        id_ = self.id
        self.id = None
        if id_:
            try:
                self.widget.after_cancel(id_)
            except Exception:
                pass

    def showtip(self, event=None):
        self.id = None
        try:
            if not self.widget.winfo_exists():
                return
        except Exception:
            return

        # 双重保险：显示前确认没有其他 ToolTip
        if ToolTip.active_tip and ToolTip.active_tip != self:
            ToolTip.active_tip._cancel_hide()
            ToolTip.active_tip.unschedule()
            ToolTip.active_tip.hidetip()
        if self.tipwindow is not None:
            self.hidetip()

        if self.tipwindow is not None:
            try:
                if self.tipwindow.winfo_exists():
                    ToolTip.active_tip = self
                    return
            except Exception:
                self.tipwindow = None

        ToolTip.active_tip = self
        px, py = 0, 0
        is_focus_trigger = (self._trigger_source == "focus")
        if is_focus_trigger:
            try:
                rx = int(self.widget.winfo_rootx())
                ry = int(self.widget.winfo_rooty())
                rh = max(1, int(self.widget.winfo_height()))
                x = rx
                y = ry + rh + 6
            except Exception:
                x, y = 25, 25
                ry = 25
        else:
            try:
                px, py = self.widget.winfo_pointerxy()
                x = px + 12
                y = py + 16
            except Exception:
                x = self.widget.winfo_rootx() + 25
                y = self.widget.winfo_rooty() + 25
            ry = y

        self.tipwindow = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        try:
            tw.attributes("-topmost", True)
        except Exception:
            pass
        label = tk.Label(tw, text=self.text, justify=tk.LEFT,
                         background=theme_color("tooltip_bg"), foreground=theme_color("tooltip_fg"), relief=tk.FLAT,
                         borderwidth=0, font=(PHONTRACER_FONTS["ui"], 10), padx=8, pady=5)
        label.pack(ipadx=1)
        try:
            tw.bind("<Enter>", self._on_tip_enter, add="+")
            tw.bind("<Leave>", self._on_tip_leave, add="+")
            label.bind("<Enter>", self._on_tip_enter, add="+")
            label.bind("<Leave>", self._on_tip_leave, add="+")
        except Exception:
            pass
        try:
            tw.update_idletasks()
            tip_w = tw.winfo_reqwidth()
            tip_h = tw.winfo_reqheight()
            try:
                scale = float(self.widget._apply_widget_scaling(1.0)) if hasattr(self.widget, "_apply_widget_scaling") else 1.0
            except Exception:
                scale = 1.0
            mon_left, mon_top, mon_right, mon_bottom = _get_physical_screen_bounds(
                self.widget, scale=scale, ref_x=x, ref_y=y
            )
            if x + tip_w + 8 > mon_right:
                x = max(mon_left + 8, mon_right - tip_w - 8)
            if x < mon_left + 8:
                x = mon_left + 8
            if y + tip_h + 8 > mon_bottom:
                if is_focus_trigger:
                    y = max(mon_top + 8, ry - tip_h - 6)
                else:
                    y = max(mon_top + 8, (py - tip_h - 8) if py else (mon_bottom - tip_h - 8))
            if y < mon_top + 8:
                y = mon_top + 8
        except Exception:
            pass
        tw.wm_geometry(f"+{int(x)}+{int(y)}")

    def hidetip(self):
        self._cancel_hide()
        tw = self.tipwindow
        self.tipwindow = None
        if tw:
            try:
                if tw.winfo_exists():
                    tw.destroy()
            except Exception:
                pass
        if ToolTip.active_tip == self:
            ToolTip.active_tip = None


def create_icon_button(
    master,
    *,
    tooltip=None,
    text="",
    button_cls=CTkReleaseButton,
    accessible_name=None,
    min_size=MIN_TARGET_SIZE,
    **kwargs,
):
    """
    创建带无障碍提示与最小点击热区约束的图标/符号按钮。
    当 text 为空或单字符符号时，必须提供非空 tooltip，否则抛出 ValueError。
    """
    clean_tooltip = tooltip.strip() if isinstance(tooltip, str) else ""
    if is_icon_or_symbol_text(text) and not clean_tooltip:
        raise ValueError("Icon-only or symbol-only buttons require a non-empty tooltip.")

    floor = max(MIN_TARGET_SIZE, int(min_size))
    for dim_key in ("width", "height"):
        val = kwargs.get(dim_key)
        if val is None or (isinstance(val, (int, float)) and 0 < val < floor):
            kwargs[dim_key] = floor

    btn = button_cls(master, text=text, **kwargs)
    try:
        tk.Frame.configure(btn, takefocus=1)
    except Exception:
        pass

    btn.accessible_name = (
        accessible_name.strip()
        if isinstance(accessible_name, str) and accessible_name.strip()
        else (clean_tooltip or str(text).strip())
    )
    if clean_tooltip:
        btn._tooltip = ToolTip(btn, clean_tooltip)
    else:
        btn._tooltip = None
    return btn


def configure_accessible_dialog(
    window,
    min_w,
    min_h,
    scrollable=False,
    *,
    initial_w=None,
    initial_h=None,
    center_on=None,
    fg_color="transparent",
):
    """
    以支持缩放与无裁切的方式配置对话框窗口：
    - 启用 window.resizable(True, True)
    - 依据 _get_window_scaling() 与 _get_physical_screen_bounds() 计算不超出屏幕的 minsize() 和初始几何尺寸
    - 可选创建并返回 CTkScrollableFrame 容器，保证 150%-200% 缩放下可垂直滚动查看全部内容
    """
    window.resizable(True, True)

    try:
        scaling = float(window._get_window_scaling()) if hasattr(window, "_get_window_scaling") else 1.0
    except Exception:
        scaling = 1.0
    scaling = max(0.5, scaling)

    mon_left, mon_top, mon_right, mon_bottom = _get_physical_screen_bounds(window, scale=1.0)
    mon_w_phys = max(320, mon_right - mon_left)
    mon_h_phys = max(240, mon_bottom - mon_top)
    avail_w = max(280, int(mon_w_phys / max(1.0, scaling)) - 40)
    avail_h = max(180, int(mon_h_phys / max(1.0, scaling)) - 80)

    eff_min_w = max(200, min(int(min_w), avail_w))
    eff_min_h = max(100, min(int(min_h), avail_h))
    try:
        window.minsize(eff_min_w, eff_min_h)
    except (AttributeError, tk.TclError):
        pass

    target_w = max(eff_min_w, min(int(initial_w if initial_w is not None else min_w), avail_w))
    target_h = max(eff_min_h, min(int(initial_h if initial_h is not None else min_h), avail_h))

    phys_w = int(round(target_w * scaling))
    phys_h = int(round(target_h * scaling))
    cx = cy = None
    if center_on is not None:
        try:
            ref = center_on.winfo_toplevel()
            ref_w = ref.winfo_width()
            ref_h = ref.winfo_height()
            if ref_w > 1 and ref_h > 1:
                cx = ref.winfo_rootx() + (ref_w - phys_w) // 2
                cy = ref.winfo_rooty() + (ref_h - phys_h) // 2
        except Exception:
            cx = cy = None

    if cx is None or cy is None:
        cx = mon_left + max(0, (mon_w_phys - phys_w) // 2)
        cy = mon_top + max(0, (mon_h_phys - phys_h) // 2)

    cx = max(mon_left, min(cx, max(mon_left, mon_right - phys_w)))
    cy = max(mon_top, min(cy, max(mon_top, mon_bottom - phys_h)))
    window.geometry(f"{target_w}x{target_h}+{cx}+{cy}")

    if scrollable:
        scroll_frame = ctk.CTkScrollableFrame(window, fg_color=fg_color)
        scroll_frame.pack(fill="both", expand=True)
        return scroll_frame
    return None



class AutoScrollbar(ctk.CTkScrollbar):
    """
    仅在内容溢出（需要滚动）时才显示的滚动条，同时兼容 grid 与 pack 布局管理器。
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._layout_manager = None
        self._pack_kwargs = {}

    def grid(self, *args, **kwargs):
        self._layout_manager = "grid"
        return super().grid(*args, **kwargs)

    def pack(self, *args, **kwargs):
        self._layout_manager = "pack"
        if kwargs:
            self._pack_kwargs = dict(kwargs)
        return super().pack(*args, **kwargs)

    def set(self, low, high):
        if not self.winfo_exists():
            return
        manager = self._layout_manager or self.winfo_manager()
        is_managed = bool(self.winfo_manager())
        if float(low) <= 0.0 and float(high) >= 1.0:
            if is_managed:
                if manager == "pack":
                    self._layout_manager = "pack"
                    if not self._pack_kwargs:
                        try:
                            info = self.pack_info()
                            self._pack_kwargs = {
                                k: info[k]
                                for k in ("side", "fill", "expand", "padx", "pady", "ipadx", "ipady", "anchor")
                                if k in info
                            }
                        except Exception:
                            pass
                    self.pack_forget()
                else:
                    self._layout_manager = "grid"
                    self.grid_remove()
        else:
            if not is_managed:
                if (self._layout_manager or manager) == "pack":
                    super().pack(**self._pack_kwargs)
                else:
                    super().grid()
        super().set(low, high)


def _classify_user_error_reason(exc=None):
    """将常见 Python 异常映射为简明中文原因与修复建议，不暴露原始异常文本。"""
    if isinstance(exc, PermissionError):
        return (
            "目标文件正被其他程序占用或没有写入权限",
            "请先关闭占用该文件的程序（如 Excel、Praat 等），或换一个保存路径后重试。",
        )
    if isinstance(exc, FileNotFoundError):
        return (
            "找不到指定的文件或目录",
            "请检查文件是否存在、路径是否正确或已被移动后重试。",
        )
    if isinstance(exc, IsADirectoryError):
        return (
            "所选路径是文件夹而非文件",
            "请重新选择有效的文件路径后重试。",
        )
    if isinstance(exc, (UnicodeDecodeError, UnicodeEncodeError)):
        return (
            "文件文本编码无法识别或包含不支持的字符",
            "请确认文件为 UTF-8 或 GBK 编码后重试。",
        )
    if isinstance(exc, json.JSONDecodeError):
        return (
            "文件内容格式损坏或不符合 JSON 规范",
            "请检查文件内容是否完整、语法是否正确后重试。",
        )
    if isinstance(exc, zipfile.BadZipFile):
        return (
            "工程压缩包损坏或格式不受支持",
            "请确认所选文件为有效的 PhonTracer 工程文件后重试。",
        )
    if isinstance(exc, (ModuleNotFoundError, ImportError)):
        mod_name = getattr(exc, "name", None)
        if isinstance(mod_name, str) and mod_name.replace("_", "").replace(".", "").isalnum():
            return (
                f"缺少可选依赖组件「{mod_name}」",
                f"请安装依赖组件「{mod_name}」或使用完整发行版后重试。",
            )
        return (
            "缺少必要的运行依赖组件",
            "请检查安装环境或使用完整发行版后重试。",
        )
    if isinstance(exc, ValueError):
        raw_lower = str(exc).lower()
        if "tier" in raw_lower or "层级" in raw_lower or "层名" in raw_lower:
            return (
                "数据格式或参数不符合要求（TextGrid 层级无效或不存在）",
                "请检查 TextGrid 文件中的层级名称与标注类型后重试。",
            )
        if "xlsxwriter" in raw_lower or "openpyxl" in raw_lower:
            return (
                "数据格式或参数不符合要求（缺少 Excel 导出依赖组件）",
                "请安装 xlsxwriter/openpyxl 或使用完整发行版后重试。",
            )
        if "textgrid" in raw_lower:
            return (
                "数据格式或参数不符合要求（TextGrid 内容无法解析）",
                "请确认所选文件为有效的 TextGrid 标注文件后重试。",
            )
        if "empty" in raw_lower or "为空" in raw_lower or "无有效" in raw_lower:
            return (
                "数据格式或参数不符合要求（未包含有效数据）",
                "请确认输入内容或文件不为空且包含有效条目后重试。",
            )
        return (
            "数据格式或参数不符合要求",
            "请检查输入内容或文件内容格式后重试。",
        )
    if isinstance(exc, KeyError):
        return (
            "数据缺少必要字段，可能文件损坏或版本不兼容",
            "请检查文件完整性后重试。",
        )
    if isinstance(exc, MemoryError):
        return (
            "系统可用内存不足",
            "请关闭部分占用内存的程序，或减少单次处理的数据量后重试。",
        )
    if isinstance(exc, OSError):
        err_no = getattr(exc, "errno", None)
        if err_no == errno.ENOSPC:
            return (
                "目标磁盘空间不足",
                "请清理磁盘空间或更换其他磁盘路径后重试。",
            )
        if err_no in (errno.EACCES, errno.EPERM):
            return (
                "没有访问权限或目标文件被占用",
                "请检查文件权限或关闭占用程序后重试。",
            )
        if err_no == errno.ENOENT:
            return (
                "找不到指定的文件或目录",
                "请检查路径是否有效后重试。",
            )
        return (
            "系统文件读写或设备调用发生异常",
            "请检查文件路径、权限、磁盘空间或音频设备状态后重试。",
        )
    return (
        "处理过程中发生内部异常",
        "请稍后重试；如问题持续，请查看运行日志以获取详细排查信息。",
    )


def format_user_error(action: str, exc=None) -> str:
    """生成带操作上下文与可执行建议的中文错误提示正文。"""
    action_text = (action or "执行操作").strip()
    reason, suggestion = _classify_user_error_reason(exc)
    return f"{action_text}失败：{reason}。\n{suggestion}"


def format_user_error_summary(action: str, exc=None) -> str:
    """生成适合单行状态栏或预览标签展示的完整可读中文错误摘要。"""
    action_text = (action or "执行操作").strip()
    reason, _suggestion = _classify_user_error_reason(exc)
    return f"{action_text}失败：{reason}，请检查后重试。"


def _resolve_safe_parent(parent=None):
    """解析当前有效父窗口，避免 Windows 模态子窗遮挡消息框。"""
    if parent is not None:
        if not hasattr(parent, "winfo_exists"):
            return parent
        try:
            if parent.winfo_exists():
                if hasattr(parent, "winfo_toplevel"):
                    top = parent.winfo_toplevel()
                    if top is not None and (not hasattr(top, "winfo_exists") or top.winfo_exists()):
                        return top
                return parent
        except Exception:
            pass

    default_root = getattr(tk, "_default_root", None)
    if default_root is None:
        return None
    try:
        if not default_root.winfo_exists():
            return None
        focused = default_root.focus_get()
        if focused is not None and hasattr(focused, "winfo_toplevel"):
            top = focused.winfo_toplevel()
            if top is not None and top.winfo_exists():
                return top
        return default_root
    except Exception:
        return None


def show_error_dialog(
    action: str,
    exc=None,
    *,
    title: str = "错误",
    parent=None,
    logger_name: str = None,
    extra_message: str = None,
):
    """记录完整异常堆栈到日志，并在有效父窗口前方弹出统一的中文错误提示。"""
    log = logging.getLogger(logger_name or __name__)
    if isinstance(exc, BaseException):
        exc_info = (type(exc), exc, exc.__traceback__)
        log.error("%s失败: %s", action, exc, exc_info=exc_info)
    elif sys.exc_info()[0] is not None:
        log.error("%s失败: %s", action, exc, exc_info=True)
    else:
        log.error("%s失败: %s", action, exc)

    message = format_user_error(action, exc if isinstance(exc, BaseException) else None)
    if extra_message:
        message = f"{message}\n{extra_message}"

    resolved_parent = _resolve_safe_parent(parent)
    if resolved_parent is not None:
        return messagebox.showerror(title, message, parent=resolved_parent)
    return messagebox.showerror(title, message)


def show_warning_dialog(message: str, *, title: str = "提示", parent=None):
    """在有效父窗口前方弹出警告提示框。"""
    resolved_parent = _resolve_safe_parent(parent)
    if resolved_parent is not None:
        return messagebox.showwarning(title, message, parent=resolved_parent)
    return messagebox.showwarning(title, message)


def show_info_dialog(message: str, *, title: str = "提示", parent=None):
    """在有效父窗口前方弹出信息提示框。"""
    resolved_parent = _resolve_safe_parent(parent)
    if resolved_parent is not None:
        return messagebox.showinfo(title, message, parent=resolved_parent)
    return messagebox.showinfo(title, message)


def ask_yes_no_dialog(title: str, message: str, *, parent=None) -> bool:
    """在有效父窗口前方弹出二次确认框。"""
    resolved_parent = _resolve_safe_parent(parent)
    if resolved_parent is not None:
        return bool(messagebox.askyesno(title, message, parent=resolved_parent))
    return bool(messagebox.askyesno(title, message))