"""Regression tests for global design tokens, Treeview unification, section numbering, and shared widgets."""
import pathlib
import re
import tkinter as tk
from tkinter import ttk
import customtkinter as ctk
import pytest

from modules.ui_widgets import (
    PHONTRACER_THEME,
    PHONTRACER_FONTS,
    PHONTRACER_RADII,
    PHONTRACER_TABLE,
    theme_color,
    build_toolkit_colors,
    configure_treeview_style,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_design_token_contracts():
    required_theme_keys = {
        "bg_app",
        "surface_card",
        "surface_subtle",
        "surface_muted",
        "surface_hover",
        "border_subtle",
        "border_strong",
        "text_primary",
        "text_secondary",
        "text_muted",
        "primary",
        "primary_hover",
        "primary_soft",
        "success",
        "success_hover",
        "accent_soft",
        "accent_text",
        "accent_hover",
        "accent_border",
        "warning",
        "warning_soft",
        "danger",
        "danger_hover",
        "danger_soft",
        "danger_text",
        "danger_border",
        "tooltip_bg",
        "tooltip_fg",
    }
    assert required_theme_keys.issubset(PHONTRACER_THEME.keys())

    assert PHONTRACER_FONTS["ui"] == "Microsoft YaHei"
    assert PHONTRACER_FONTS["mono"] == "Consolas"
    assert {"container", "card", "control", "badge", "pill"}.issubset(PHONTRACER_RADII.keys())
    assert set(PHONTRACER_TABLE.keys()) == {"standard", "compact"}
    assert PHONTRACER_TABLE["standard"]["rowheight"] > PHONTRACER_TABLE["compact"]["rowheight"]

    # build_toolkit_colors derives directly from PHONTRACER_THEME
    tk_colors = build_toolkit_colors("light")
    assert tk_colors["bg"] == theme_color("bg_app", "light")
    assert tk_colors["surface"] == theme_color("surface_card", "light")
    assert tk_colors["primary"] == theme_color("primary", "light")
    assert tk_colors["accent_soft"] == theme_color("accent_soft", "light")
    assert tk_colors["accent_text"] == theme_color("accent_text", "light")
    assert tk_colors["danger_soft"] == theme_color("danger_soft", "light")


def test_no_unused_phontracer_theme_imports():
    for rel in (
        "modules/gui/widgets/context_menu.py",
        "modules/gui/widgets/text_context_menu.py",
        "modules/gui/widgets/dropdown_popover.py",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "PHONTRACER_THEME" not in txt, f"Unused PHONTRACER_THEME still present in {rel}"


def test_toolkit_section_numbers_unique_and_continuous():
    found = []
    for p in sorted((REPO_ROOT / "modules/toolkit_ui").rglob("*.py")):
        txt = p.read_text(encoding="utf-8")
        for m in re.finditer(r'_section_header\([^\)]*icon_text=["\']([^"\']+)["\']', txt):
            found.append(m.group(1))
    assert len(found) == len(set(found)), f"Duplicate section numbers found: {found}"
    assert set(found) == {"01", "02", "03-1", "03-2", "05", "06"}


def test_no_manual_arrow_patch_in_layout_or_wordlist_editor():
    layout_txt = (REPO_ROOT / "modules/gui/app_core/layout_mixin.py").read_text(encoding="utf-8")
    assert "apply_custom_arrow(self.speaker_dropdown)" in layout_txt
    assert "def custom_draw_arrow" not in layout_txt

    editor_txt = (REPO_ROOT / "modules/gui/wordlist_editor/editor_table_mixin.py").read_text(encoding="utf-8")
    assert "def _apply_custom_arrow" not in editor_txt
    assert "apply_custom_arrow" in editor_txt


def test_configure_treeview_style_two_densities():
    root = tk.Tk()
    root.withdraw()
    try:
        style = ttk.Style(root)
        configure_treeview_style(style, "Treeview", density="standard")
        configure_treeview_style(style, "Converter.Treeview", density="compact")

        assert int(style.lookup("Treeview", "rowheight")) == PHONTRACER_TABLE["standard"]["rowheight"]
        assert int(style.lookup("Converter.Treeview", "rowheight")) == PHONTRACER_TABLE["compact"]["rowheight"]
        assert style.lookup("Treeview.Heading", "background").upper() == theme_color("surface_subtle").upper()
        assert style.lookup("Converter.Treeview.Heading", "background").upper() == theme_color("surface_subtle").upper()
    finally:
        root.destroy()


def test_toolkit_runtime_tokens_and_shared_widgets():
    from toolkit import ToolkitApp

    app = ToolkitApp(startup_files=[])
    try:
        app.update_idletasks()
        # Colors derived from PHONTRACER_THEME
        assert app.colors["primary"] == theme_color("primary")
        assert app.colors["bg"] == theme_color("bg_app")
        assert app.colors["accent_soft"] == theme_color("accent_soft")

        # Button corner_radius uses unified control radius (not 999 pill)
        assert app.btn_kwargs["corner_radius"] == PHONTRACER_RADII["control"]
        assert app.btn_run_script.cget("corner_radius") == PHONTRACER_RADII["control"]

        # AI prompt button uses accent_soft / accent_text and control radius
        assert app.btn_copy_prompt.cget("fg_color") == PHONTRACER_THEME["accent_soft"]
        assert app.btn_copy_prompt.cget("text_color") == PHONTRACER_THEME["accent_text"]
        assert app.btn_copy_prompt.cget("corner_radius") == PHONTRACER_RADII["control"]

        # Treeview styles converged to standard & compact densities
        style = ttk.Style()
        assert int(style.lookup("Treeview", "rowheight")) == PHONTRACER_TABLE["standard"]["rowheight"]
        assert int(style.lookup("Converter.Treeview", "rowheight")) == PHONTRACER_TABLE["compact"]["rowheight"]
        assert int(style.lookup("Wordlist.Treeview", "rowheight")) == PHONTRACER_TABLE["standard"]["rowheight"]

        # Context menu bound on search entry and textgrid group entry
        assert "<Button-3>" in (app.entry_script_search._entry.bind() or ())
        assert "<Button-3>" in (app.entry_textgrid_group._entry.bind() or ())
    finally:
        app.destroy()


def test_main_app_runtime_tokens_and_shared_widgets():
    from modules.app import PhoneticsApp

    root = ctk.CTk()
    app = PhoneticsApp(root, defer_startup_check=True)
    try:
        root.update_idletasks()
        assert root.cget("fg_color") == PHONTRACER_THEME["bg_app"]
        assert app.btn_apply_all.cget("corner_radius") == PHONTRACER_RADII["control"]
        assert app.btn_apply_all.cget("fg_color") == PHONTRACER_THEME["primary"]

        # Treeview uses unified standard density
        style = ttk.Style()
        assert int(style.lookup("Treeview", "rowheight")) == PHONTRACER_TABLE["standard"]["rowheight"]

        # Context menu bound on main search entry, parameter entry, and spectrogram time entries
        assert "<Button-3>" in (app.tree_panel.entry_search._entry.bind() or ())
        assert "<Button-3>" in (app.entry_points._entry.bind() or ())
        assert "<Button-3>" in (app.spectrogram_panel.entry_t_start._entry.bind() or ())
        assert "<Button-3>" in (app.spectrogram_panel.entry_t_end._entry.bind() or ())
    finally:
        try:
            app.executor.shutdown(wait=False)
        except Exception:
            pass
        root.destroy()

