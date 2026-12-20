"""
Tests for keyboard navigation, focus indicators, and WCAG 2.2 accessibility
across PhonTracer's shared CustomTkinter widgets and Toolkit Treeview tables.
"""
from pathlib import Path
import tkinter as tk
from tkinter import ttk
import pytest
import customtkinter as ctk

from modules.gui.widgets import (
    PHONTRACER_THEME,
    CTkReleaseButton,
    ToolTip,
    ModernContextMenu,
    _ACTIVE_DROPDOWN_POPOVER,
    _ACTIVE_CONTEXT_MENU,
    _close_active_dropdown_popover,
    _close_active_context_menu,
    _install_custom_dropdown_popover,
    bind_treeview_focus_indicator,
)
from modules.gui.tree.tree_dialogs import CanvasButton


@pytest.fixture
def tk_root():
    try:
        ctk.set_appearance_mode("Light")
        root = ctk.CTk()
    except tk.TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    root.geometry("640x480+50+50")
    root.update()
    yield root
    try:
        ToolTip.hide_current_tip()
        _close_active_dropdown_popover(mark_closed_owner=False, restore_focus=False)
        _close_active_context_menu(restore_focus=False)
    except Exception:
        pass
    try:
        root.destroy()
    except Exception:
        pass


def test_ctk_release_button_keyboard_focus_ring_and_activation(tk_root):
    calls = []
    btn = CTkReleaseButton(
        tk_root,
        text="Run Action",
        width=120,
        height=32,
        border_width=1,
        border_color="#CBD5E1",
        command=lambda: calls.append("fired"),
    )
    btn.pack(padx=12, pady=12)
    tk_root.update()

    # Accepts keyboard focus when enabled
    assert str(tk.Frame.cget(btn, "takefocus")) == "1"

    base_w, base_h = btn.winfo_width(), btn.winfo_height()

    # FocusIn draws visible focus ring using PHONTRACER_THEME["primary"] without shifting layout
    btn.focus_force()
    btn.event_generate("<FocusIn>")
    tk_root.update()
    assert btn._is_focused is True
    assert btn.cget("border_color") == PHONTRACER_THEME["primary"]
    assert int(btn.cget("border_width")) >= 2
    assert (btn.winfo_width(), btn.winfo_height()) == (base_w, base_h)

    # Return and Space activate _release_command when enabled
    btn.event_generate("<Return>")
    btn.event_generate("<space>")
    tk_root.update()
    assert calls == ["fired", "fired"]

    # FocusOut restores base border
    btn._on_focus_out()
    tk_root.update_idletasks()
    assert btn._is_focused is False
    assert int(btn.cget("border_width")) == 1
    assert btn.cget("border_color") == "#CBD5E1"

    # Disabled button drops out of Tab order and ignores Return/Space
    btn.configure(state="disabled")
    assert str(tk.Frame.cget(btn, "takefocus")) == "0"
    btn.event_generate("<Return>")
    btn.event_generate("<space>")
    tk_root.update_idletasks()
    assert calls == ["fired", "fired"]

    # Re-enabling restores takefocus=1
    btn.configure(state="normal")
    assert str(tk.Frame.cget(btn, "takefocus")) == "1"


def test_tooltip_focus_trigger_hoverable_and_escape_dismissal(tk_root):
    btn = CTkReleaseButton(tk_root, text="Hint Target", width=120, height=32)
    btn.pack(padx=20, pady=20)
    tk_root.update()

    tip = ToolTip(btn, "Keyboard accessible hint")

    # FocusIn schedules and shows tooltip positioned relative to widget bounds
    btn.focus_force()
    tk_root.update()
    tip.focus_in()
    assert tip.tipwindow is not None
    tk_root.update()

    assert tip.tipwindow is not None and tip.tipwindow.winfo_exists()
    assert ToolTip.active_tip is tip
    # Tooltip does not steal focus from the trigger widget
    assert tk_root.focus_get() == btn
    # Positioned near widget bounds (below or above widget)
    tip_x = tip.tipwindow.winfo_rootx()
    tip_y = tip.tipwindow.winfo_rooty()
    assert abs(tip_x - btn.winfo_rootx()) <= 40
    assert tip_y >= btn.winfo_rooty() + btn.winfo_height() or tip_y + tip.tipwindow.winfo_height() <= btn.winfo_rooty()

    # Escape dismisses tooltip without moving focus
    btn.event_generate("<Escape>")
    tk_root.update()
    assert tip.tipwindow is None
    assert ToolTip.active_tip is None
    assert tk_root.focus_get() == btn

    # Pointer-triggered tooltip stays open when pointer enters tipwindow
    tip._has_focus = False
    tip.enter()
    tip.showtip()
    tk_root.update()
    assert tip.tipwindow is not None
    tip.leave()
    # Grace-period hide job scheduled rather than immediate destruction
    assert tip.tipwindow is not None
    tip._on_tip_enter()
    assert tip._hide_job is None
    assert tip.tipwindow is not None

    # FocusOut hides focus-triggered tooltip
    tip.focus_in()
    tip.showtip()
    assert tip.tipwindow is not None
    other = tk.Entry(tk_root)
    other.pack()
    tk_root.update()
    other.focus_force()
    tk_root.update()
    tip.focus_out()
    assert tip.tipwindow is None


def test_dropdown_popover_keyboard_navigation_scroll_and_focus_restore(tk_root):
    selected = []
    values = [f"Option {i:02d}" for i in range(1, 21)]
    opt = ctk.CTkOptionMenu(tk_root, values=values, command=lambda v: selected.append(v))
    opt.set("Option 01")
    opt.pack(padx=20, pady=20)
    _install_custom_dropdown_popover(opt)
    tk_root.update()

    # OptionMenu is focusable and renders focus ring on FocusIn
    assert str(tk.Frame.cget(opt, "takefocus")) == "1"
    opt.focus_force()
    opt.event_generate("<FocusIn>")
    tk_root.update()
    assert opt._is_focused is True
    assert len(opt._canvas.find_withtag("phontracer_focus_ring")) > 0

    # Open via <Down>
    opt.event_generate("<Down>")
    tk_root.update()
    pop = _ACTIVE_DROPDOWN_POPOVER.get("window")
    assert pop is not None and pop.winfo_exists()
    assert pop._active_index == 0
    assert tk_root.focus_get() == pop

    # Navigate Down, End (scrolls CTkScrollableFrame), Home, Down, Return
    pop.event_generate("<Down>")
    tk_root.update()
    assert pop._active_index == 1

    pop.event_generate("<End>")
    tk_root.update()
    assert pop._active_index == len(values) - 1
    assert pop._scroll_container is not None
    top_frac, _ = pop._scroll_container._parent_canvas.yview()
    assert top_frac > 0.0

    pop.event_generate("<Home>")
    tk_root.update()
    assert pop._active_index == 0

    pop.event_generate("<Down>")
    pop.event_generate("<Down>")
    pop.event_generate("<Return>")
    tk_root.update()
    assert opt.get() == "Option 03"
    assert selected == ["Option 03"]
    assert _ACTIVE_DROPDOWN_POPOVER.get("window") is None
    assert tk_root.focus_get() == opt

    # Open via <space> and dismiss via <Escape>, restoring focus
    opt.event_generate("<space>")
    tk_root.update()
    pop2 = _ACTIVE_DROPDOWN_POPOVER.get("window")
    assert pop2 is not None and pop2.winfo_exists()
    assert pop2._active_index == 2  # Current value Option 03
    pop2.event_generate("<Escape>")
    tk_root.update()
    assert _ACTIVE_DROPDOWN_POPOVER.get("window") is None
    assert tk_root.focus_get() == opt


def test_modern_context_menu_keyboard_and_cascade_navigation(tk_root):
    trigger = tk.Entry(tk_root)
    trigger.pack(padx=20, pady=20)
    tk_root.update()
    trigger.focus_force()
    tk_root.update()
    assert tk_root.focus_get() == trigger

    events = []
    check_var = tk.BooleanVar(value=False)

    menu = ModernContextMenu(tk_root)
    menu.add_command(label="Disabled First", command=lambda: events.append("disabled"), state="disabled")
    menu.add_separator()
    menu.add_command(label="First Enabled", command=lambda: events.append("first"))
    menu.add_separator()
    menu.add_command(label="Disabled Middle", command=lambda: events.append("disabled2"), state="disabled")

    sub = ModernContextMenu(menu)
    sub.add_command(label="Sub Disabled", command=lambda: events.append("sub_dis"), state="disabled")
    sub.add_command(label="Sub Action", command=lambda: events.append("sub_action"))
    menu.add_cascade(label="More", menu=sub)
    menu.add_checkbutton(label="Toggle Flag", variable=check_var, command=lambda: events.append("toggled"))

    menu.tk_popup(100, 100)
    tk_root.update()

    assert menu._popup_win is not None and menu._popup_win.winfo_exists()
    assert tk_root.focus_get() == menu._popup_win
    # First enabled item skips initial disabled item & separator
    assert menu._item_entries[menu._active_index]["item"]["label"] == "First Enabled"

    # Down skips disabled middle item and lands on cascade "More"
    menu._popup_win.event_generate("<Down>")
    tk_root.update()
    assert menu._item_entries[menu._active_index]["item"]["label"] == "More"

    # Right opens cascade and moves focus into submenu
    menu._popup_win.event_generate("<Right>")
    tk_root.update()
    assert sub._popup_win is not None and sub._popup_win.winfo_exists()
    assert tk_root.focus_get() == sub._popup_win
    assert sub._item_entries[sub._active_index]["item"]["label"] == "Sub Action"

    # Left closes submenu and returns focus to parent menu
    sub._popup_win.event_generate("<Left>")
    tk_root.update()
    assert sub._popup_win is None
    assert tk_root.focus_get() == menu._popup_win

    # End selects last enabled item ("Toggle Flag") and Space invokes checkbutton + restores focus
    menu._popup_win.event_generate("<End>")
    tk_root.update()
    assert menu._item_entries[menu._active_index]["item"]["label"] == "Toggle Flag"
    menu._popup_win.event_generate("<space>")
    tk_root.update()
    assert check_var.get() is True
    assert events == ["toggled"]
    assert not _ACTIVE_CONTEXT_MENU.get("menus")
    assert tk_root.focus_get() == trigger

    # Re-open, enter cascade, and press Escape to close all menus and restore focus
    menu.tk_popup(100, 100)
    tk_root.update()
    menu._popup_win.event_generate("<Down>")
    menu._popup_win.event_generate("<Right>")
    tk_root.update()
    assert sub._popup_win is not None
    sub._popup_win.event_generate("<Escape>")
    tk_root.update()
    assert not _ACTIVE_CONTEXT_MENU.get("menus")
    assert tk_root.focus_get() == trigger


def test_canvas_button_keyboard_focus_ring_and_activation(tk_root):
    toggled = []
    btn = CanvasButton(tk_root, size=36, is_active=False, tooltip="测试按钮", command=lambda: toggled.append(True))
    btn.pack(padx=12, pady=12)
    tk_root.update()

    assert str(btn.cget("takefocus")) == "1"

    btn.focus_force()
    btn.event_generate("<FocusIn>")
    tk_root.update()
    assert btn.focused is True
    assert len(btn.find_withtag("focus_ring")) > 0

    btn.event_generate("<Return>")
    btn.event_generate("<space>")
    tk_root.update()
    assert len(toggled) == 2

    # Updating active/hover state preserves focus ring while focused
    btn.configure_button(is_active=True)
    btn.on_enter(None)
    assert len(btn.find_withtag("focus_ring")) >= 2  # outer primary + inner contrast ring

    btn.event_generate("<FocusOut>")
    tk_root.update()
    assert btn.focused is False
    assert len(btn.find_withtag("focus_ring")) == 0


def test_toolkit_treeviews_takefocus_and_focus_indicator(tk_root):
    # Static check: none of the four Toolkit Treeview sites configure takefocus=False
    repo_root = Path(__file__).resolve().parents[1]
    targets = [
        repo_root / "modules/toolkit_ui/tab_audio_batch_mixin.py",
        repo_root / "modules/toolkit_ui/tab_project_tools_mixin.py",
        repo_root / "modules/toolkit_ui/tab_textgrid_wordlist_mixin.py",
    ]
    for path in targets:
        text = path.read_text(encoding="utf-8")
        assert "takefocus=False" not in text, f"Found takefocus=False in {path}"
        assert "takefocus=True" in text, f"Expected takefocus=True in {path}"
        assert "bind_treeview_focus_indicator" in text, f"Expected focus indicator in {path}"

    # Runtime check for bind_treeview_focus_indicator + Delete key
    container = ctk.CTkFrame(tk_root, border_width=1, border_color="#E2E8F0")
    container.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)
    tree = ttk.Treeview(container, columns=("col1",), show="headings", takefocus=True)
    tree.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)
    bind_treeview_focus_indicator(tree, container)
    row1 = tree.insert("", "end", values=("Row 1",))
    row2 = tree.insert("", "end", values=("Row 2",))
    deleted = []
    tree.bind("<Delete>", lambda _e: deleted.extend(tree.selection()))
    tk_root.update()

    assert str(tree.cget("takefocus")) in ("1", "True")
    tree.focus_force()
    tree.event_generate("<FocusIn>")
    tk_root.update()
    assert container.cget("border_color") == PHONTRACER_THEME["primary"]
    assert int(container.cget("border_width")) >= 2
    assert tree.focus() == row1
    assert tree.selection() == (row1,)

    tree.event_generate("<Delete>")
    tk_root.update()
    assert deleted == [row1]

    tree.event_generate("<FocusOut>")
    tk_root.update()
    assert container.cget("border_color") == "#E2E8F0"
    assert int(container.cget("border_width")) == 1
