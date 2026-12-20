# -*- coding: utf-8 -*-
"""
Headless WCAG 2.2 AA contrast verification suite for PhonTracer semantic color tokens
and static widget color styles across modules/gui/ and modules/toolkit_ui/.
"""
import ast
import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
THEME_TOKENS_PATH = REPO_ROOT / "modules" / "gui" / "theme_tokens.py"


def _load_theme_tokens_module():
    """Load modules/gui/theme_tokens.py without requiring GUI or DSP dependencies."""
    try:
        from modules.gui import theme_tokens as mod
        return mod
    except ImportError:
        spec = importlib.util.spec_from_file_location("theme_tokens_headless", THEME_TOKENS_PATH)
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(mod)
        return mod


theme_tokens = _load_theme_tokens_module()
PHONTRACER_THEME = theme_tokens.PHONTRACER_THEME
TOOLKIT_COLORS = theme_tokens.TOOLKIT_COLORS


def _normalize_hex(color: str):
    c = color.strip()
    if c.lower() == "white":
        return "#FFFFFF"
    if c.lower() == "black":
        return "#000000"
    if re.match(r"^#[0-9a-fA-F]{6}$", c):
        return c.upper()
    if re.match(r"^#[0-9a-fA-F]{3}$", c):
        return "#" + "".join(ch * 2 for ch in c[1:]).upper()
    return None


def relative_luminance(hex_color: str) -> float:
    """Compute WCAG 2.2 relative luminance for an sRGB hex color."""
    norm = _normalize_hex(hex_color)
    if norm is None:
        raise ValueError(f"Invalid hex color: {hex_color!r}")
    r, g, b = (int(norm[i : i + 2], 16) / 255.0 for i in (1, 3, 5))

    def _linearize(channel: float) -> float:
        if channel <= 0.04045:
            return channel / 12.92
        return ((channel + 0.055) / 1.055) ** 2.4

    return 0.2126 * _linearize(r) + 0.7152 * _linearize(g) + 0.0722 * _linearize(b)


def contrast_ratio(fg: str, bg: str) -> float:
    """Compute WCAG 2.2 contrast ratio between two sRGB hex colors."""
    l1 = relative_luminance(fg)
    l2 = relative_luminance(bg)
    lighter, darker = max(l1, l2), min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


def test_theme_tokens_imports_without_tkinter_or_customtkinter():
    """theme_tokens.py must remain free of tkinter/customtkinter runtime imports."""
    code = f"""
import importlib.util
import sys

sys.modules['tkinter'] = None
sys.modules['tkinter.ttk'] = None
sys.modules['customtkinter'] = None

spec = importlib.util.spec_from_file_location('theme_tokens_isolated', {str(THEME_TOKENS_PATH)!r})
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
assert 'primary' in mod.PHONTRACER_THEME
assert 'primary' in mod.TOOLKIT_COLORS
print('HEADLESS_THEME_TOKENS_OK')
"""
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert res.returncode == 0, f"Isolated import failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "HEADLESS_THEME_TOKENS_OK" in res.stdout


def test_helper_lookups_and_toolkit_colors_copy():
    assert theme_tokens.get_theme_token("primary") == PHONTRACER_THEME["primary"]
    assert theme_tokens.get_theme_token("primary", "light") == PHONTRACER_THEME["primary"][0]
    assert theme_tokens.get_theme_token("primary", "dark") == PHONTRACER_THEME["primary"][1]
    assert theme_tokens.get_light_token("success") == "#047857"
    assert theme_tokens.get_dark_token("danger_text") == "#FCA5A5"

    with pytest.raises(ValueError):
        theme_tokens.get_theme_token("primary", "sepia")

    copy_colors = theme_tokens.get_toolkit_colors()
    assert copy_colors == TOOLKIT_COLORS
    copy_colors["primary"] = "#000000"
    assert TOOLKIT_COLORS["primary"] == "#2563EB"


def test_phontracer_theme_text_pairs_meet_wcag_aa():
    """Every normal-text foreground/background pair in PHONTRACER_THEME must be >= 4.5:1."""
    white = PHONTRACER_THEME["text_on_accent"]
    text_pairs = [
        # Core text hierarchy on app, card, and subtle surfaces
        ("text_primary on bg_app", PHONTRACER_THEME["text_primary"], PHONTRACER_THEME["bg_app"]),
        ("text_primary on surface_card", PHONTRACER_THEME["text_primary"], PHONTRACER_THEME["surface_card"]),
        ("text_primary on surface_subtle", PHONTRACER_THEME["text_primary"], PHONTRACER_THEME["surface_subtle"]),
        ("text_secondary on bg_app", PHONTRACER_THEME["text_secondary"], PHONTRACER_THEME["bg_app"]),
        ("text_secondary on surface_card", PHONTRACER_THEME["text_secondary"], PHONTRACER_THEME["surface_card"]),
        ("text_secondary on surface_subtle", PHONTRACER_THEME["text_secondary"], PHONTRACER_THEME["surface_subtle"]),
        ("text_muted on bg_app", PHONTRACER_THEME["text_muted"], PHONTRACER_THEME["bg_app"]),
        ("text_muted on surface_card", PHONTRACER_THEME["text_muted"], PHONTRACER_THEME["surface_card"]),
        ("text_muted on surface_subtle", PHONTRACER_THEME["text_muted"], PHONTRACER_THEME["surface_subtle"]),
        ("muted_soft on surface_card", PHONTRACER_THEME["muted_soft"], PHONTRACER_THEME["surface_card"]),
        # Solid semantic buttons with white text
        ("white on primary", white, PHONTRACER_THEME["primary"]),
        ("white on primary_hover", white, PHONTRACER_THEME["primary_hover"]),
        ("white on success", white, PHONTRACER_THEME["success"]),
        ("white on success_hover", white, PHONTRACER_THEME["success_hover"]),
        ("white on warning", white, PHONTRACER_THEME["warning"]),
        ("white on warning_hover", white, PHONTRACER_THEME["warning_hover"]),
        ("white on danger", white, PHONTRACER_THEME["danger"]),
        ("white on danger_hover", white, PHONTRACER_THEME["danger_hover"]),
        ("white on purple", white, PHONTRACER_THEME["purple"]),
        ("white on purple_hover", white, PHONTRACER_THEME["purple_hover"]),
        ("white on violet", white, PHONTRACER_THEME["violet"]),
        ("white on violet_hover", white, PHONTRACER_THEME["violet_hover"]),
        ("white on teal", white, PHONTRACER_THEME["teal"]),
        ("white on teal_hover", white, PHONTRACER_THEME["teal_hover"]),
        # Semantic text on soft / neutral surfaces
        ("success_text on surface_card", PHONTRACER_THEME["success_text"], PHONTRACER_THEME["surface_card"]),
        ("success_text on success_soft", PHONTRACER_THEME["success_text"], PHONTRACER_THEME["success_soft"]),
        ("accent_text on accent_soft", PHONTRACER_THEME["accent_text"], PHONTRACER_THEME["accent_soft"]),
        ("warning_text on warning_soft", PHONTRACER_THEME["warning_text"], PHONTRACER_THEME["warning_soft"]),
        ("danger_text on danger_soft", PHONTRACER_THEME["danger_text"], PHONTRACER_THEME["danger_soft"]),
        ("danger_text on danger_soft_hover", PHONTRACER_THEME["danger_text"], PHONTRACER_THEME["danger_soft_hover"]),
        ("danger_text on neutral button", PHONTRACER_THEME["danger_text"], ("#F3F4F6", "#374151")),
        ("secondary_action_text on secondary_action_bg", PHONTRACER_THEME["secondary_action_text"], PHONTRACER_THEME["secondary_action_bg"]),
    ]

    failures = []
    for label, fg_pair, bg_pair in text_pairs:
        for mode_name, idx in (("light", 0), ("dark", 1)):
            ratio = contrast_ratio(fg_pair[idx], bg_pair[idx])
            if ratio < 4.5:
                failures.append(f"{label} [{mode_name}]: {fg_pair[idx]} on {bg_pair[idx]} = {ratio:.2f}:1 (< 4.5:1)")

    assert not failures, "WCAG AA text contrast failures in PHONTRACER_THEME:\n" + "\n".join(failures)


def test_toolkit_colors_text_pairs_meet_wcag_aa():
    """Every normal-text foreground/background pair in TOOLKIT_COLORS must be >= 4.5:1."""
    tk = TOOLKIT_COLORS
    pairs = [
        ("text on bg", tk["text"], tk["bg"]),
        ("text on surface", tk["text"], tk["surface"]),
        ("text on surface_soft", tk["text"], tk["surface_soft"]),
        ("text_soft on bg", tk["text_soft"], tk["bg"]),
        ("text_soft on surface", tk["text_soft"], tk["surface"]),
        ("muted on bg", tk["muted"], tk["bg"]),
        ("muted on surface", tk["muted"], tk["surface"]),
        ("muted on surface_soft", tk["muted"], tk["surface_soft"]),
        ("muted_soft on surface", tk["muted_soft"], tk["surface"]),
        ("white on primary", "#FFFFFF", tk["primary"]),
        ("white on primary_hover", "#FFFFFF", tk["primary_hover"]),
        ("white on success", "#FFFFFF", tk["success"]),
        ("white on success_hover", "#FFFFFF", tk["success_hover"]),
        ("success_text on surface", tk["success_text"], tk["surface"]),
        ("success_text on #F3F4F6", tk["success_text"], "#F3F4F6"),
        ("white on warning", "#FFFFFF", tk["warning"]),
        ("white on warning_hover", "#FFFFFF", tk["warning_hover"]),
        ("warning_text on warning_soft", tk["warning_text"], tk["warning_soft"]),
        ("white on danger", "#FFFFFF", tk["danger"]),
        ("white on danger_hover", "#FFFFFF", tk["danger_hover"]),
        ("danger_text on danger_soft", tk["danger_text"], tk["danger_soft"]),
        ("danger_text on danger_soft_hover", tk["danger_text"], tk["danger_soft_hover"]),
        ("white on purple", "#FFFFFF", tk["purple"]),
        ("white on purple_hover", "#FFFFFF", tk["purple_hover"]),
        ("purple on purple_soft", tk["purple"], tk["purple_soft"]),
        ("white on violet", "#FFFFFF", tk["violet"]),
        ("white on teal", "#FFFFFF", tk["teal"]),
    ]

    failures = []
    for label, fg, bg in pairs:
        ratio = contrast_ratio(fg, bg)
        if ratio < 4.5:
            failures.append(f"{label}: {fg} on {bg} = {ratio:.2f}:1 (< 4.5:1)")

    assert not failures, "WCAG AA text contrast failures in TOOLKIT_COLORS:\n" + "\n".join(failures)


def test_tree_excluded_rows_and_filter_icon_contrast():
    """Verify excluded Treeview rows (SC 1.4.3) and active filter CanvasButtons (SC 1.4.11)."""
    excluded_fg = PHONTRACER_THEME["excluded_text"][0]
    for bg_name, bg_hex in (
        ("white", "#FFFFFF"),
        ("even_row", "#F9FAFB"),
        ("drag_target", "#DBEAFE"),
        ("selected_excluded", PHONTRACER_THEME["excluded_selected_bg"][0]),
    ):
        ratio = contrast_ratio(excluded_fg, bg_hex)
        assert ratio >= 4.5, f"Excluded row {excluded_fg} on {bg_name} ({bg_hex}) = {ratio:.2f}:1 (< 4.5:1)"

    # Non-text icon contrast (SC 1.4.11 requires >= 3.0:1; these also exceed 4.5:1)
    for state_name, fill_hex in (
        ("gray_active", PHONTRACER_THEME["filter_gray_active"][0]),
        ("gray_hover", PHONTRACER_THEME["filter_gray_hover"][0]),
        ("blue_active", PHONTRACER_THEME["primary"][0]),
        ("blue_hover", PHONTRACER_THEME["primary_hover"][0]),
    ):
        ratio = contrast_ratio("#FFFFFF", fill_hex)
        assert ratio >= 3.0, f"Filter icon white on {state_name} ({fill_hex}) = {ratio:.2f}:1 (< 3.0:1)"


def test_backward_compatible_reexports():
    """Verify ctk_patches, widgets/__init__, ui_widgets, and app_shell_mixin use theme_tokens."""
    ctk_patches_src = (REPO_ROOT / "modules" / "gui" / "widgets" / "ctk_patches.py").read_text(encoding="utf-8")
    assert "from modules.gui.theme_tokens import" in ctk_patches_src and "PHONTRACER_THEME" in ctk_patches_src

    widgets_init_src = (REPO_ROOT / "modules" / "gui" / "widgets" / "__init__.py").read_text(encoding="utf-8")
    assert "PHONTRACER_THEME" in widgets_init_src

    app_shell_src = (REPO_ROOT / "modules" / "toolkit_ui" / "app_shell_mixin.py").read_text(encoding="utf-8")
    assert "from modules.gui.theme_tokens import get_toolkit_colors" in app_shell_src
    assert ("self.colors = get_toolkit_colors()" in app_shell_src) or ("self.colors = build_toolkit_colors()" in app_shell_src)


def test_static_widget_literal_contrast_audit():
    """Static AST check across modules/gui/ and modules/toolkit_ui/ for literal fg_color/text_color pairs."""
    # Widgets where fg_color styles an indicator/track rather than the text background
    non_text_bg_widgets = {
        "CTkCheckBox",
        "CTkRadioButton",
        "CTkSwitch",
        "CTkSlider",
        "CTkProgressBar",
    }
    non_text_bg_style_keys = {
        "checkbox_width",
        "checkbox_height",
        "radiobutton_width",
        "radiobutton_height",
        "switch_width",
        "switch_height",
    }

    def _call_name(node: ast.Call) -> str:
        if isinstance(node.func, ast.Name):
            return node.func.id
        if isinstance(node.func, ast.Attribute):
            return node.func.attr
        return ""

    def _extract_literal_pair(expr):
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            norm = _normalize_hex(expr.value)
            return (norm, norm) if norm else None
        if isinstance(expr, (ast.Tuple, ast.List)) and len(expr.elts) == 2:
            vals = []
            for elt in expr.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    norm = _normalize_hex(elt.value)
                    if not norm:
                        return None
                    vals.append(norm)
                else:
                    return None
            return (vals[0], vals[1])
        return None

    failures = []
    for rel_dir in ("modules/gui", "modules/toolkit_ui"):
        base_dir = REPO_ROOT / rel_dir
        for dirpath, _, filenames in os.walk(base_dir):
            for filename in sorted(filenames):
                if not filename.endswith(".py"):
                    continue
                filepath = Path(dirpath) / filename
                source = filepath.read_text(encoding="utf-8")
                tree = ast.parse(source, filename=str(filepath))
                for node in ast.walk(tree):
                    if not isinstance(node, ast.Call):
                        continue
                    if _call_name(node) in non_text_bg_widgets:
                        continue
                    kw = {k.arg: k.value for k in node.keywords if k.arg}
                    if _call_name(node) == "dict" and (non_text_bg_style_keys & kw.keys()):
                        continue
                    if "fg_color" not in kw or "text_color" not in kw:
                        continue
                    fg_pair = _extract_literal_pair(kw["fg_color"])
                    tc_pair = _extract_literal_pair(kw["text_color"])
                    if not fg_pair or not tc_pair:
                        continue
                    for mode_name, idx in (("light", 0), ("dark", 1)):
                        ratio = contrast_ratio(tc_pair[idx], fg_pair[idx])
                        if ratio < 4.5:
                            rel_path = filepath.relative_to(REPO_ROOT)
                            failures.append(
                                f"{rel_path}:{node.lineno} [{mode_name}] text={tc_pair[idx]} on bg={fg_pair[idx]} = {ratio:.2f}:1"
                            )

    assert not failures, "Found hardcoded widget styles failing WCAG AA 4.5:1:\n" + "\n".join(failures)
