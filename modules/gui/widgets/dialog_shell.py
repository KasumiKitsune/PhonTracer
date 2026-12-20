"""
Shared dialog shell, dynamic window title formatting, standardized footer action bar,
and high-DPI adaptive sizing / parent-relative centering helpers.
"""
import math
import os
import sys
import tkinter as tk
import customtkinter as ctk

from modules.core.paths import get_asset_path
from modules.version import APP_NAME, __version__
from .ctk_patches import PHONTRACER_THEME
from .dropdown_popover import _get_physical_screen_bounds


def format_window_title(subtitle=None, *, app_role="main"):
    """
    Build a consistent dynamic window title reading APP_NAME and __version__.

    Parameters
    ----------
    subtitle : str | None
        Optional dialog/window subtitle appended after " - ".
    app_role : str
        "main" for the main PhonTracer application, or "toolkit" for PhonTracer Toolkit.
    """
    role = (app_role or "main").strip().lower()
    if role == "toolkit":
        base = f"{APP_NAME} 工具箱 V{__version__}"
    else:
        base = f"{APP_NAME}语音学标注与声学分析系统 V{__version__}"

    clean_sub = (subtitle or "").strip()
    if clean_sub:
        return f"{base} - {clean_sub}"
    return base


def _resolve_toplevel(widget):
    if widget is None:
        return None
    try:
        return widget.winfo_toplevel()
    except Exception:
        return widget


def apply_dialog_icon(window):
    """Safely apply the PhonTracer window icon if available."""
    try:
        icon_file = get_asset_path("icon.ico")
        if not os.path.exists(icon_file):
            return
        if sys.platform.startswith("win"):
            window.iconbitmap(icon_file)
            # CTkToplevel resets its default icon on Windows ~200ms after init
            try:
                window.after(220, lambda: window.winfo_exists() and window.iconbitmap(icon_file))
            except Exception:
                pass
    except Exception:
        pass


def configure_dialog_shell(
    window,
    parent=None,
    *,
    title=None,
    subtitle=None,
    app_role="main",
    modal=True,
    resizable=(True, True),
    fg_color=PHONTRACER_THEME["surface_card"],
    accent_color=PHONTRACER_THEME["primary"],
    show_accent_strip=True,
    apply_icon=True,
):
    """
    Configure a CTkToplevel dialog with unified title, dual-mode background,
    4px top accent bar, transient/grab modal binding, and window icon.
    """
    if title is not None:
        window.title(title)
    elif subtitle is not None or app_role == "toolkit":
        window.title(format_window_title(subtitle, app_role=app_role))

    try:
        window.configure(fg_color=fg_color)
    except Exception:
        pass

    if resizable is not None:
        try:
            window.resizable(bool(resizable[0]), bool(resizable[1]))
        except Exception:
            pass

    if apply_icon:
        apply_dialog_icon(window)

    parent_top = _resolve_toplevel(parent)
    if parent_top is not None:
        try:
            window.transient(parent_top)
        except Exception:
            pass

    if modal:
        try:
            window.grab_set()
        except Exception:
            pass
        try:
            window.focus_set()
        except Exception:
            pass

    accent_strip = None
    if show_accent_strip:
        accent_strip = ctk.CTkFrame(
            window,
            height=4,
            fg_color=accent_color,
            corner_radius=0,
        )
        accent_strip.pack(fill="x", side="top")
        try:
            window._accent_strip = accent_strip
        except Exception:
            pass

    return accent_strip


def build_dialog_footer(
    parent,
    *,
    primary_text=None,
    primary_command=None,
    secondary_text=None,
    secondary_command=None,
    extra_left_buttons=None,
    primary_width=120,
    secondary_width=100,
    height=36,
    corner_radius=18,
    font=None,
    primary_font=None,
    padx=20,
    pady=(12, 16),
    show_divider=True,
    divider_padx=0,
    fg_color="transparent",
    primary_fg_color=PHONTRACER_THEME["primary"],
    primary_hover_color=PHONTRACER_THEME["primary_hover"],
    primary_text_color=PHONTRACER_THEME["text_on_accent"],
    secondary_fg_color=PHONTRACER_THEME["secondary_action_bg"],
    secondary_hover_color=PHONTRACER_THEME["secondary_action_hover"],
    secondary_text_color=PHONTRACER_THEME["text_secondary"],
    secondary_border_color=PHONTRACER_THEME["border_strong"],
    pack_container=True,
):
    """
    Build a standardized bottom-anchored dialog footer action bar.

    Enforces left-to-right action hierarchy:
    - Left side: optional extra_left_buttons + secondary / cancel / back button
    - Right side: primary confirm / execute button

    Returns a dict with keys:
        container, divider, button_bar, primary_button, secondary_button, extra_left_buttons
    """
    if font is None:
        font = ctk.CTkFont(family="Microsoft YaHei", size=13)
    if primary_font is None:
        primary_font = ctk.CTkFont(family="Microsoft YaHei", size=13, weight="bold")

    container = ctk.CTkFrame(parent, fg_color=fg_color)
    if pack_container:
        container.pack(side="bottom", fill="x")

    divider = None
    if show_divider:
        divider = ctk.CTkFrame(
            container,
            height=1,
            fg_color=PHONTRACER_THEME["border_subtle"],
            corner_radius=0,
        )
        divider.pack(fill="x", padx=divider_padx)

    button_bar = ctk.CTkFrame(container, fg_color="transparent")
    button_bar.pack(fill="x", padx=padx, pady=pady)

    created_extra = []
    if extra_left_buttons:
        for spec in extra_left_buttons:
            btn_kwargs = dict(
                text=spec.get("text", ""),
                width=spec.get("width", secondary_width),
                height=spec.get("height", height),
                corner_radius=spec.get("corner_radius", corner_radius),
                font=spec.get("font", font),
                fg_color=spec.get("fg_color", secondary_fg_color),
                hover_color=spec.get("hover_color", secondary_hover_color),
                text_color=spec.get("text_color", secondary_text_color),
                border_width=spec.get("border_width", 1),
                border_color=spec.get("border_color", secondary_border_color),
                command=spec.get("command"),
            )
            btn = ctk.CTkButton(button_bar, **btn_kwargs)
            btn.pack(side="left", padx=(0, 8))
            created_extra.append(btn)

    secondary_btn = None
    if secondary_text:
        secondary_btn = ctk.CTkButton(
            button_bar,
            text=secondary_text,
            width=secondary_width,
            height=height,
            corner_radius=corner_radius,
            font=font,
            fg_color=secondary_fg_color,
            hover_color=secondary_hover_color,
            text_color=secondary_text_color,
            border_width=1,
            border_color=secondary_border_color,
            command=secondary_command,
        )
        secondary_btn.pack(side="left")

    primary_btn = None
    if primary_text:
        primary_btn = ctk.CTkButton(
            button_bar,
            text=primary_text,
            width=primary_width,
            height=height,
            corner_radius=corner_radius,
            font=primary_font,
            fg_color=primary_fg_color,
            hover_color=primary_hover_color,
            text_color=primary_text_color,
            command=primary_command,
        )
        primary_btn.pack(side="right")

    return {
        "container": container,
        "divider": divider,
        "button_bar": button_bar,
        "primary_button": primary_btn,
        "secondary_button": secondary_btn,
        "extra_left_buttons": created_extra,
    }


def get_visible_screen_bounds(widget, scale=1.0, ref_x=None, ref_y=None):
    """
    Return usable physical screen bounds (left, top, right, bottom) for the monitor
    containing (ref_x, ref_y) or the widget.
    """
    if sys.platform.startswith("win"):
        return _get_physical_screen_bounds(widget=widget, scale=scale, ref_x=ref_x, ref_y=ref_y)

    try:
        sw = max(320, int(widget.winfo_screenwidth()))
        sh = max(240, int(widget.winfo_screenheight()))
    except Exception:
        sw, sh = 1920, 1080
    return (0, 0, sw, sh)


def fit_and_center_dialog(
    window,
    parent=None,
    *,
    preferred_width=None,
    preferred_height=None,
    min_width=None,
    min_height=None,
    max_width=None,
    max_height=None,
    pad_x=0,
    pad_y=12,
    allow_resize=True,
):
    """
    Measure laid-out content after update_idletasks(), compute DPI-safe logical width/height
    clamped to visible screen bounds, configure minsize(), and center relative to parent
    (with screen-edge clamping).

    Returns (logical_w, logical_h, phys_x, phys_y).
    """
    window.update_idletasks()

    try:
        scaling = max(1.0, float(window._get_window_scaling())) if hasattr(window, "_get_window_scaling") else 1.0
    except Exception:
        scaling = 1.0

    parent_top = _resolve_toplevel(parent)
    ref_x = None
    ref_y = None
    parent_valid = False
    if parent_top is not None:
        try:
            if parent_top.winfo_exists():
                pw = int(parent_top.winfo_width())
                ph = int(parent_top.winfo_height())
                if pw > 50 and ph > 50:
                    px = int(parent_top.winfo_rootx())
                    py = int(parent_top.winfo_rooty())
                    ref_x = px + pw // 2
                    ref_y = py + ph // 2
                    parent_valid = True
        except Exception:
            parent_valid = False

    left, top, right, bottom = get_visible_screen_bounds(
        window, scale=scaling, ref_x=ref_x, ref_y=ref_y
    )
    screen_w = max(320, right - left)
    screen_h = max(240, bottom - top)

    # Available logical size (leave comfortable margin for titlebar / taskbar)
    avail_logical_w = max(260, int((screen_w * 0.92) / scaling))
    avail_logical_h = max(120, int((screen_h * 0.90) / scaling))

    try:
        req_logical_w = math.ceil(window.winfo_reqwidth() / scaling) + int(pad_x)
        req_logical_h = math.ceil(window.winfo_reqheight() / scaling) + int(pad_y)
    except Exception:
        req_logical_w = preferred_width or 480
        req_logical_h = preferred_height or 360

    target_w = max(req_logical_w, int(preferred_width)) if preferred_width is not None else req_logical_w
    target_h = max(req_logical_h, int(preferred_height)) if preferred_height is not None else req_logical_h

    if max_width is not None:
        target_w = min(target_w, int(max_width))
    if max_height is not None:
        target_h = min(target_h, int(max_height))

    target_w = min(target_w, avail_logical_w)
    target_h = min(target_h, avail_logical_h)

    eff_min_w = min(target_w, int(min_width) if min_width is not None else min(target_w, max(240, req_logical_w)))
    eff_min_h = min(target_h, int(min_height) if min_height is not None else min(target_h, max(96, req_logical_h)))

    if allow_resize:
        try:
            window.resizable(True, True)
        except Exception:
            pass

    try:
        window.minsize(max(1, eff_min_w), max(1, eff_min_h))
    except Exception:
        pass

    phys_w = int(round(target_w * scaling))
    phys_h = int(round(target_h * scaling))

    if parent_valid and ref_x is not None and ref_y is not None:
        x = ref_x - phys_w // 2
        y = ref_y - phys_h // 2
    else:
        x = left + (screen_w - phys_w) // 2
        y = top + (screen_h - phys_h) // 2

    # Clamp coordinates inside visible screen area
    max_x = max(left, right - phys_w)
    max_y = max(top, bottom - phys_h)
    x = max(left, min(x, max_x))
    y = max(top, min(y, max_y))

    window.geometry(f"{target_w}x{target_h}+{x}+{y}")
    return (target_w, target_h, x, y)
