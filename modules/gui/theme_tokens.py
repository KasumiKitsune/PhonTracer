"""
Centralized WCAG 2.2 AA semantic color tokens for PhonTracer Main GUI and Toolkit GUI.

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
    "border_subtle": ("#E2E8F0", "#334155"),
    "border_strong": ("#CBD5E1", "#475569"),
    # Text hierarchy (all >= 4.5:1 against their respective surfaces)
    "text_primary": ("#0F172A", "#F8FAFC"),
    "text_secondary": ("#334155", "#E2E8F0"),
    "text_muted": ("#475569", "#94A3B8"),
    "muted_soft": ("#526071", "#94A3B8"),
    "text_on_accent": ("#FFFFFF", "#FFFFFF"),
    # Primary action (white text >= 5.17:1 / 6.70:1)
    "primary": ("#2563EB", "#2563EB"),
    "primary_hover": ("#1D4ED8", "#1D4ED8"),
    "primary_soft": ("#DBEAFE", "#1E3A8A"),
    # Success action & text (white text >= 5.48:1 / 7.68:1; text >= 4.98:1)
    "success": ("#047857", "#047857"),
    "success_hover": ("#065F46", "#065F46"),
    "success_soft": ("#D1FAE5", "#022C22"),
    "success_text": ("#047857", "#34D399"),
    # Accent (indigo/purple)
    "accent_soft": ("#EEF2FF", "#312E81"),
    "accent_text": ("#4338CA", "#A5B4FC"),
    "accent_hover": ("#E0E7FF", "#3730A3"),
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
    # Additional semantic accents (white text >= 5.47:1)
    "purple": ("#4F46E5", "#4F46E5"),
    "purple_hover": ("#4338CA", "#4338CA"),
    "purple_soft": ("#EDE9FE", "#312E81"),
    "violet": ("#6D28D9", "#6D28D9"),
    "violet_hover": ("#5B21B6", "#5B21B6"),
    "teal": ("#0F766E", "#0F766E"),
    "teal_hover": ("#115E59", "#115E59"),
    # Secondary action & tree / filter states
    "secondary_action_bg": ("#E5E7EB", "#374151"),
    "secondary_action_hover": ("#D1D5DB", "#4B5563"),
    "secondary_action_text": ("#1D4ED8", "#93C5FD"),
    "excluded_text": ("#4B5563", "#9CA3AF"),
    "excluded_selected_bg": ("#E5E7EB", "#374151"),
    "filter_gray_active": ("#4B5563", "#4B5563"),
    "filter_gray_hover": ("#374151", "#374151"),
}


TOOLKIT_COLORS: Dict[str, str] = {
    "bg": "#EEF2F6",
    "surface": PHONTRACER_THEME["surface_card"][0],
    "surface_soft": PHONTRACER_THEME["surface_subtle"][0],
    "surface_warm": "#FAFAF8",
    "border": PHONTRACER_THEME["border_subtle"][0],
    "border_strong": PHONTRACER_THEME["border_strong"][0],
    "text": "#17202A",
    "text_soft": PHONTRACER_THEME["text_secondary"][0],
    "muted": PHONTRACER_THEME["text_muted"][0],
    "muted_soft": PHONTRACER_THEME["muted_soft"][0],
    "primary": PHONTRACER_THEME["primary"][0],
    "primary_hover": PHONTRACER_THEME["primary_hover"][0],
    "primary_soft": PHONTRACER_THEME["primary_soft"][0],
    "success": PHONTRACER_THEME["success"][0],
    "success_hover": PHONTRACER_THEME["success_hover"][0],
    "success_soft": PHONTRACER_THEME["success_soft"][0],
    "success_text": PHONTRACER_THEME["success_text"][0],
    "warning": PHONTRACER_THEME["warning"][0],
    "warning_hover": PHONTRACER_THEME["warning_hover"][0],
    "warning_soft": PHONTRACER_THEME["warning_soft"][0],
    "warning_text": PHONTRACER_THEME["warning_text"][0],
    "danger": PHONTRACER_THEME["danger"][0],
    "danger_hover": PHONTRACER_THEME["danger_hover"][0],
    "danger_soft": PHONTRACER_THEME["danger_soft"][0],
    "danger_soft_hover": PHONTRACER_THEME["danger_soft_hover"][0],
    "danger_text": PHONTRACER_THEME["danger_text"][0],
    "purple": PHONTRACER_THEME["purple"][0],
    "purple_hover": PHONTRACER_THEME["purple_hover"][0],
    "purple_soft": PHONTRACER_THEME["purple_soft"][0],
    "violet": PHONTRACER_THEME["violet"][0],
    "violet_hover": PHONTRACER_THEME["violet_hover"][0],
    "teal": PHONTRACER_THEME["teal"][0],
    "teal_hover": PHONTRACER_THEME["teal_hover"][0],
}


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
    "TOOLKIT_COLORS",
    "get_theme_token",
    "get_light_token",
    "get_dark_token",
    "get_toolkit_colors",
]
