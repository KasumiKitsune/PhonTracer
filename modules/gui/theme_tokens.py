"""
Centralized WCAG 2.2 AA semantic design tokens for PhonTracer Main GUI and Toolkit GUI.

This module intentionally has zero Tkinter or CustomTkinter runtime imports so it can
be imported safely in headless CLI builds and automated contrast verification tests.
"""
from typing import Dict, Optional, Tuple, Union

ColorPair = Tuple[str, str]

PHONTRACER_THEME: Dict[str, ColorPair] = {
    # Surfaces & borders
    "bg_app": ("#F1F5F9", "#0F172A"),
    "surface_card": ("#FFFFFF", "#1E293B"),
    "surface_subtle": ("#F8FAFC", "#263244"),
    "surface_warm": ("#FAFAF8", "#1E293B"),
    "surface_muted": ("#F1F5F9", "#334155"),
    "surface_hover": ("#E2E8F0", "#475569"),
    "border_subtle": ("#E2E8F0", "#334155"),
    "border_strong": ("#CBD5E1", "#475569"),
    # Text hierarchy (all >= 4.5:1 against their respective surfaces)
    "text_primary": ("#0F172A", "#F8FAFC"),
    "text_secondary": ("#334155", "#E2E8F0"),
    "text_muted": ("#475569", "#94A3B8"),
    "text_subtle": ("#526071", "#94A3B8"),
    "muted_soft": ("#526071", "#94A3B8"),
    "text_on_accent": ("#FFFFFF", "#FFFFFF"),
    "text_on_primary": ("#FFFFFF", "#FFFFFF"),
    # Primary action (white text >= 5.17:1 / 6.70:1)
    "primary": ("#2563EB", "#2563EB"),
    "primary_hover": ("#1D4ED8", "#1D4ED8"),
    "primary_soft": ("#DBEAFE", "#1E3A8A"),
    "primary_text": ("#1E40AF", "#93C5FD"),
    # Success action & text (white text >= 5.48:1 / 7.68:1; text >= 4.98:1)
    "success": ("#047857", "#047857"),
    "success_hover": ("#065F46", "#065F46"),
    "success_soft": ("#D1FAE5", "#022C22"),
    "success_text": ("#047857", "#34D399"),
    # Accent (indigo/purple)
    "accent_soft": ("#EEF2FF", "#312E81"),
    "accent_text": ("#4338CA", "#A5B4FC"),
    "accent_hover": ("#E0E7FF", "#3730A3"),
    "accent_border": ("#C7D2FE", "#4338CA"),
    # Warning action & text (white text >= 5.02:1 / 7.09:1; text >= 6.37:1)
    "warning": ("#B45309", "#B45309"),
    "warning_hover": ("#92400E", "#92400E"),
    "warning_soft": ("#FEF3C7", "#451A03"),
    "warning_text": ("#92400E", "#FCD34D"),
    # Danger action & text (white text >= 4.83:1 / 6.47:1; text >= 5.30:1)
    "danger": ("#DC2626", "#DC2626"),
    "danger_hover": ("#B91C1C", "#B91C1C"),
    "danger_soft": ("#FEE2E2", "#450A0A"),
    "danger_soft_hover": ("#FED7D7", "#7F1D1D"),
    "danger_text": ("#B91C1C", "#FCA5A5"),
    "danger_border": ("#FCA5A5", "#991B1B"),
    # Additional semantic accents (white text >= 5.47:1)
    "purple": ("#4F46E5", "#4F46E5"),
    "purple_hover": ("#4338CA", "#4338CA"),
    "purple_soft": ("#EDE9FE", "#312E81"),
    "violet": ("#6D28D9", "#6D28D9"),
    "violet_hover": ("#5B21B6", "#5B21B6"),
    "teal": ("#0F766E", "#0F766E"),
    "teal_hover": ("#115E59", "#115E59"),
    # Tooltip surface & foreground
    "tooltip_bg": ("#1E293B", "#0F172A"),
    "tooltip_fg": ("#FFFFFF", "#F8FAFC"),
    # Secondary action & tree / filter states
    "secondary_action_bg": ("#E5E7EB", "#374151"),
    "secondary_action_hover": ("#D1D5DB", "#4B5563"),
    "secondary_action_text": ("#1D4ED8", "#93C5FD"),
    "excluded_text": ("#4B5563", "#9CA3AF"),
    "excluded_selected_bg": ("#E5E7EB", "#374151"),
    "filter_gray_active": ("#4B5563", "#4B5563"),
    "filter_gray_hover": ("#374151", "#374151"),
}

PHONTRACER_FONTS = {
    "ui": "Microsoft YaHei",
    "mono": "Consolas",
    "sizes": {
        "caption": 11,
        "small": 12,
        "body": 13,
        "title": 15,
        "section": 16,
        "heading": 24,
    },
}

PHONTRACER_RADII = {
    "container": 12,
    "card": 10,
    "control": 8,
    "badge": 6,
    "pill": 999,
}

PHONTRACER_TABLE = {
    "standard": {
        "rowheight": 34,
        "font_size": 12,
        "heading_padding": (10, 8),
    },
    "compact": {
        "rowheight": 26,
        "font_size": 10,
        "heading_padding": (8, 4),
    },
}


def theme_color(key: str, mode: str = "light") -> str:
    """Resolve a single hex color string from PHONTRACER_THEME for tk/ttk widgets."""
    val = PHONTRACER_THEME[key]
    if isinstance(val, (tuple, list)):
        idx = 1 if str(mode).strip().lower() == "dark" else 0
        return val[idx]
    return str(val)


def build_toolkit_colors(mode: str = "light") -> Dict[str, str]:
    """Build the toolkit color palette dictionary directly from PHONTRACER_THEME."""
    c = lambda k: theme_color(k, mode=mode)
    return {
        "bg": c("bg_app"),
        "surface": c("surface_card"),
        "surface_soft": c("surface_subtle"),
        "surface_warm": c("surface_warm"),
        "surface_muted": c("surface_muted"),
        "surface_hover": c("surface_hover"),
        "border": c("border_subtle"),
        "border_strong": c("border_strong"),
        "text": c("text_primary"),
        "text_soft": c("text_secondary"),
        "muted": c("text_muted"),
        "muted_soft": c("muted_soft"),
        "primary": c("primary"),
        "primary_hover": c("primary_hover"),
        "primary_soft": c("primary_soft"),
        "primary_text": c("primary_text"),
        "success": c("success"),
        "success_hover": c("success_hover"),
        "success_soft": c("success_soft"),
        "success_text": c("success_text"),
        "accent_soft": c("accent_soft"),
        "accent_text": c("accent_text"),
        "accent_hover": c("accent_hover"),
        "accent_border": c("accent_border"),
        "warning": c("warning"),
        "warning_hover": c("warning_hover"),
        "warning_soft": c("warning_soft"),
        "warning_text": c("warning_text"),
        "danger": c("danger"),
        "danger_hover": c("danger_hover"),
        "danger_soft": c("danger_soft"),
        "danger_soft_hover": c("danger_soft_hover"),
        "danger_text": c("danger_text"),
        "danger_border": c("danger_border"),
        "purple": c("purple"),
        "purple_hover": c("purple_hover"),
        "purple_soft": c("purple_soft"),
        "violet": c("violet"),
        "violet_hover": c("violet_hover"),
        "teal": c("teal"),
        "teal_hover": c("teal_hover"),
        "tooltip_bg": c("tooltip_bg"),
        "tooltip_fg": c("tooltip_fg"),
    }


TOOLKIT_COLORS: Dict[str, str] = build_toolkit_colors("light")
TOOLKIT_COLORS["bg"] = "#EEF2F6"
TOOLKIT_COLORS["text"] = "#17202A"


def get_theme_token(name: str, mode: Optional[str] = None) -> Union[ColorPair, str]:
    """Return a semantic color pair from PHONTRACER_THEME, or a single mode hex string."""
    pair = PHONTRACER_THEME[name]
    if mode is None:
        return pair
    normalized = mode.strip().lower()
    if normalized == "light":
        return pair[0]
    if normalized == "dark":
        return pair[1]
    raise ValueError(f"Unsupported theme mode: {mode!r} (expected 'light', 'dark', or None)")


def get_light_token(name: str) -> str:
    """Return the light-mode hex color for a semantic token."""
    return PHONTRACER_THEME[name][0]


def get_dark_token(name: str) -> str:
    """Return the dark-mode hex color for a semantic token."""
    return PHONTRACER_THEME[name][1]


def get_toolkit_colors() -> Dict[str, str]:
    """Return a mutable copy of the flat light-mode Toolkit color palette."""
    return dict(TOOLKIT_COLORS)


__all__ = [
    "PHONTRACER_THEME",
    "PHONTRACER_FONTS",
    "PHONTRACER_RADII",
    "PHONTRACER_TABLE",
    "TOOLKIT_COLORS",
    "theme_color",
    "build_toolkit_colors",
    "get_theme_token",
    "get_light_token",
    "get_dark_token",
    "get_toolkit_colors",
]
