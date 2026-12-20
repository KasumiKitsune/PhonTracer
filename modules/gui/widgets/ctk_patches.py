"""
CustomTkinter widget patches and theme constants.
"""
import weakref
import tkinter as tk
import customtkinter as ctk

PHONTRACER_THEME = {
    "bg_app": ("#F1F5F9", "#0F172A"),
    "surface_card": ("#FFFFFF", "#1E293B"),
    "surface_subtle": ("#F8FAFC", "#263244"),
    "border_subtle": ("#E2E8F0", "#334155"),
    "border_strong": ("#CBD5E1", "#475569"),
    "text_primary": ("#0F172A", "#F8FAFC"),
    "text_secondary": ("#334155", "#E2E8F0"),
    "text_muted": ("#64748B", "#94A3B8"),
    "primary": ("#2563EB", "#3B82F6"),
    "primary_hover": ("#1D4ED8", "#2563EB"),
    "success": ("#10B981", "#059669"),
    "success_hover": ("#059669", "#047857"),
    "accent_soft": ("#EEF2FF", "#312E81"),
    "accent_text": ("#4338CA", "#A5B4FC"),
    "accent_hover": ("#E0E7FF", "#3730A3"),
    "warning": ("#F59E0B", "#D97706"),
    "warning_soft": ("#FFFBEB", "#451A03"),
    "danger_soft": ("#FEE2E2", "#450A0A"),
    "danger_text": ("#DC2626", "#FCA5A5"),
    "danger": ("#EF4444", "#DC2626"),
    "danger_hover": ("#DC2626", "#B91C1C"),
}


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


class CTkReleaseButton(ctk.CTkButton):
    """
    自定义按钮类，将 command 触发时机从“按下”改为“松开且在按钮范围内”，
    并支持完整的键盘焦点、焦点环以及 Return / Space 激活。
    """
    def __init__(self, master=None, **kwargs):
        # 1. 拦截 command 参数，防止父类在按下时触发
        self._release_command = kwargs.pop("command", None)
        # 2. 调用父类初始化
        super().__init__(master, **kwargs)
        # 3. 保存初始边框样式，用于焦点环绘制与恢复
        self._is_pressed = False
        self._is_focused = False
        self._base_border_width = getattr(self, "_border_width", 0)
        self._base_border_color = getattr(self, "_border_color", PHONTRACER_THEME["border_subtle"])
        self._sync_takefocus()
        self._bind_keyboard_events()
        # 4. 绑定左键按下与松开事件至控件及其子控件，以防止下拉菜单等浮层关闭时产生的释放穿透问题
        if self._release_command:
            self._bind_release_events()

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
            if self._is_focused and str(self.cget("state")).lower() != "disabled":
                focus_bw = max(2, int(self._base_border_width or 0))
                super().configure(border_width=focus_bw, border_color=PHONTRACER_THEME["primary"])
                self._draw_inner_contrast_ring()
            else:
                self._clear_inner_contrast_ring()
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
        if getattr(self, "_is_focused", False):
            self._draw_inner_contrast_ring()
        return res

    def _on_focus_in(self, event=None):
        if str(self.cget("state")).lower() == "disabled":
            return
        self._apply_focus_ring(True)

    def _on_focus_out(self, event=None):
        self._apply_focus_ring(False)

    def _on_key_activate(self, event=None):
        if str(self.cget("state")).lower() == "disabled":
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
        if "border_width" in kwargs:
            self._base_border_width = kwargs["border_width"]
        if "border_color" in kwargs:
            self._base_border_color = kwargs["border_color"]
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
        if self.tipwindow is None:
            self.schedule()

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
                         background="#374151", foreground="white", relief=tk.FLAT,
                         borderwidth=0, font=("Microsoft YaHei", 10), padx=8, pady=5)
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

