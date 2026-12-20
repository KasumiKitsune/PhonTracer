"""
Shared keyboard shortcut, step-size, focus-guard, and single-pointer toolbar helpers
reused by SpectrogramPanel, VisualSplitter, and LayoutMixin.
"""
import tkinter as tk
from tkinter import ttk
import customtkinter as ctk
from modules.ui_widgets import CTkReleaseButton


TEXT_INPUT_WIDGET_CLASSES = ("Entry", "TEntry", "Text", "Spinbox", "TSpinbox")
INTERACTIVE_ACTION_CLASSES = ("Button", "TButton", "Menubutton", "TMenubutton", "OptionMenu")


def is_text_input_focused(root_or_widget=None, event=None) -> bool:
    """Return True if the active focus or event widget is a text/numeric input."""
    widget = getattr(event, "widget", None)
    if widget is None and root_or_widget is not None:
        try:
            widget = root_or_widget.focus_get()
        except Exception:
            widget = None
    while widget is not None:
        if isinstance(widget, (tk.Entry, tk.Text, tk.Spinbox, ttk.Entry, ttk.Spinbox, ctk.CTkEntry, ctk.CTkTextbox)):
            return True
        try:
            if str(widget.winfo_class()) in TEXT_INPUT_WIDGET_CLASSES:
                return True
        except Exception:
            pass
        widget = getattr(widget, "master", None)
    return False


def is_button_or_menu_focused(root_or_widget=None, event=None) -> bool:
    """Return True if focus is currently on a button or menu control (so Return activates it)."""
    widget = getattr(event, "widget", None)
    if widget is None and root_or_widget is not None:
        try:
            widget = root_or_widget.focus_get()
        except Exception:
            widget = None
    while widget is not None:
        if isinstance(widget, (tk.Button, ttk.Button, ctk.CTkButton, ctk.CTkOptionMenu, ctk.CTkComboBox)):
            return True
        try:
            if str(widget.winfo_class()) in INTERACTIVE_ACTION_CLASSES:
                return True
        except Exception:
            pass
        widget = getattr(widget, "master", None)
    return False


def event_has_shift(event) -> bool:
    """Cross-platform Shift modifier detection for Tk and Matplotlib events."""
    if event is None:
        return False
    key = str(getattr(event, "key", "") or "").lower()
    if "shift" in key:
        return True
    keysym = str(getattr(event, "keysym", "") or "").lower()
    if "shift" in keysym:
        return True
    gui_ev = getattr(event, "guiEvent", None)
    state = getattr(gui_ev, "state", None) if gui_ev is not None else getattr(event, "state", None)
    if isinstance(state, int):
        return bool(state & 0x0001)
    return False


def event_has_control(event) -> bool:
    """Cross-platform Control modifier detection for Tk and Matplotlib events."""
    if event is None:
        return False
    key = str(getattr(event, "key", "") or "").lower()
    if "ctrl" in key or "control" in key:
        return True
    gui_ev = getattr(event, "guiEvent", None)
    state = getattr(gui_ev, "state", None) if gui_ev is not None else getattr(event, "state", None)
    if isinstance(state, int):
        return bool(state & 0x0004)
    return False


def event_has_alt(event) -> bool:
    """Cross-platform Alt modifier detection (never treating Windows NumLock 0x0008 as Alt)."""
    if event is None:
        return False
    key = str(getattr(event, "key", "") or "").lower()
    if "alt" in key or "meta" in key:
        return True
    gui_ev = getattr(event, "guiEvent", None)
    state = getattr(gui_ev, "state", None) if gui_ev is not None else getattr(event, "state", None)
    if isinstance(state, int):
        return bool(state & 0x20000)
    return False


def select_step_size(event=None, *, coarse: float = 0.005, fine: float = 0.001, fine_mode: bool = False) -> float:
    """Select coarse or fine nudge step size based on explicit fine_mode or Shift modifier."""
    if fine_mode or event_has_shift(event):
        return float(fine)
    return float(coarse)


def bind_shortcut_map(widget, bindings, *, focus_guard=None):
    """
    Bind a sequence of (tk_sequence, handler) pairs onto widget with add="+".
    If focus_guard(event) returns True, the handler is skipped so text inputs work normally.
    """
    if widget is None:
        return

    def _wrap(fn):
        def _wrapped(event=None):
            if focus_guard is not None and focus_guard(event):
                return None
            result = fn(event)
            return "break" if result is None else result
        return _wrapped

    items = bindings.items() if isinstance(bindings, dict) else bindings
    for seq, handler in items:
        try:
            widget.bind(seq, _wrap(handler), add="+")
        except Exception:
            pass


def create_stepper_pair(
    parent,
    *,
    on_dec,
    on_inc,
    dec_text: str = "◀",
    inc_text: str = "▶",
    button_height: int = 28,
    button_width: int = 30,
    fg_color=("#E5E7EB", "#334155"),
    hover_color=("#D1D5DB", "#475569"),
    text_color=("#1F2937", "#F1F5F9"),
    padx: int = 2,
    pady: int = 2,
):
    """Create a pair of accessible (>= 28px tall) CTkReleaseButton steppers."""
    h = max(28, int(button_height))
    btn_dec = CTkReleaseButton(
        parent,
        text=dec_text,
        command=on_dec,
        corner_radius=12,
        height=h,
        width=button_width,
        fg_color=fg_color,
        hover_color=hover_color,
        text_color=text_color,
    )
    btn_dec.pack(side=tk.LEFT, padx=padx, pady=pady)

    btn_inc = CTkReleaseButton(
        parent,
        text=inc_text,
        command=on_inc,
        corner_radius=12,
        height=h,
        width=button_width,
        fg_color=fg_color,
        hover_color=hover_color,
        text_color=text_color,
    )
    btn_inc.pack(side=tk.LEFT, padx=padx, pady=pady)
    return btn_dec, btn_inc


def create_zoom_pan_strip(
    parent,
    *,
    on_zoom_out,
    on_zoom_in,
    on_zoom_reset=None,
    on_pan_left=None,
    on_pan_right=None,
    button_height: int = 28,
    reset_text: str = "1:1",
    fg_color="transparent",
    btn_fg_color=("#E5E7EB", "#334155"),
    btn_hover_color=("#D1D5DB", "#475569"),
    btn_text_color=("#1F2937", "#F1F5F9"),
    pack_container: bool = True,
    pack_side=tk.LEFT,
    pack_padx=(4, 4),
    pack_pady=2,
):
    """
    Create a shared single-pointer zoom/pan button strip with >= 28px button targets.
    Returns a dict of created widgets for reuse across SpectrogramPanel and VisualSplitter.
    """
    h = max(28, int(button_height))
    strip = ctk.CTkFrame(parent, fg_color=fg_color)
    if pack_container:
        strip.pack(side=pack_side, padx=pack_padx, pady=pack_pady)

    widgets = {"frame": strip}

    def _mk(key, text, cmd, width):
        btn = CTkReleaseButton(
            strip,
            text=text,
            command=cmd,
            corner_radius=12,
            height=h,
            width=width,
            fg_color=btn_fg_color,
            hover_color=btn_hover_color,
            text_color=btn_text_color,
        )
        btn.pack(side=tk.LEFT, padx=2, pady=2)
        widgets[key] = btn
        return btn

    if on_pan_left is not None:
        _mk("btn_pan_left", "◄", on_pan_left, 30)
    _mk("btn_zoom_out", "−", on_zoom_out, 30)
    if on_zoom_reset is not None:
        _mk("btn_zoom_reset", reset_text, on_zoom_reset, 40)
    _mk("btn_zoom_in", "+", on_zoom_in, 30)
    if on_pan_right is not None:
        _mk("btn_pan_right", "►", on_pan_right, 30)

    return widgets
