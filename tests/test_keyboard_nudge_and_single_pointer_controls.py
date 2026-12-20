# -*- coding: utf-8 -*-
"""
Regression and functional tests for keyboard nudge shortcuts and single-pointer
toolbar controls in SpectrogramPanel, VisualSplitter, LayoutMixin, and canvas_controls.
"""
import types
import tkinter as tk
import customtkinter as ctk
import numpy as np
import pytest

import modules._parselmouth_fallback as parselmouth_fb
try:
    import parselmouth
except ImportError:
    parselmouth = parselmouth_fb

from modules.gui.canvas_controls import (
    is_text_input_focused,
    select_step_size,
    create_zoom_pan_strip,
    create_stepper_pair,
)
from modules.gui.app_core.layout_mixin import AppLayoutMixin
from modules.gui.splitter.splitter_window import VisualSplitter
from modules.spectrogram_panel import SpectrogramPanel


_SHARED_ROOT = None


def _get_shared_root():
    global _SHARED_ROOT
    if _SHARED_ROOT is None:
        _SHARED_ROOT = ctk.CTk()
        _SHARED_ROOT.withdraw()
    tk._default_root = _SHARED_ROOT
    return _SHARED_ROOT


def teardown_module(module):
    import matplotlib.pyplot as plt
    plt.close("all")
    tk._default_root = None


def _make_sound(sr: int = 16000, duration: float = 1.2) -> "parselmouth.Sound":
    n = int(round(sr * duration))
    t = np.arange(n, dtype=np.float64) / sr
    sig = 0.5 * np.sin(2.0 * np.pi * 160.0 * t)
    return parselmouth.Sound(np.array([sig]), sampling_frequency=sr)


class _DummyApp:
    def __init__(self):
        self.modified_count = 0
        self.last_status = None
        self.last_params = {"analysis_mode": "f0", "pts": 11, "show_f3": False}
        self.items = {}
        self.tree_panel = None

    def mark_modified(self):
        self.modified_count += 1

    def set_status(self, text, color="#10B981", icon_key="status_success"):
        self.last_status = text


def _make_panel(app=None):
    root = _get_shared_root()
    host = ctk.CTkFrame(root)
    panel = SpectrogramPanel(
        parent=host,
        icons={},
        on_time_changed_callback=lambda item: None,
        on_auto_detect_callback=lambda item: None,
        on_export_callback=lambda: None,
        app=app,
    )
    return panel, host


def _make_bisyllabic_item(snd=None, mode="f0"):
    snd = snd or _make_sound(duration=1.0)
    xs = np.linspace(0.05, 0.95, 91)
    freqs = np.where((xs >= 0.10) & (xs <= 0.80), 150.0, 0.0)
    freqs[40] = 300.0  # Octave jump outlier
    item = {
        "snd": snd,
        "label": "发展",
        "macro_start": 0.05,
        "macro_end": 0.95,
        "start": 0.10,
        "end": 0.80,
        "chars_bounds": [[0.10, 0.45], [0.45, 0.80]],
        "inner_splits": [0.45],
        "analysis_mode": mode,
        "pitch_data": {"xs": xs, "freqs": freqs.copy()},
        "formant_data": {
            "xs": xs.copy(),
            "f1": np.full(len(xs), 650.0),
            "f2": np.full(len(xs), 1450.0),
            "f3": np.full(len(xs), 2600.0),
        },
    }
    return item


def test_canvas_controls_helpers_and_target_sizes():
    root = _get_shared_root()
    frame = ctk.CTkFrame(root)

    entry = ctk.CTkEntry(frame)
    spin = tk.Spinbox(frame, from_=0, to=10)
    btn = ctk.CTkButton(frame, text="OK")

    assert is_text_input_focused(root, types.SimpleNamespace(widget=entry)) is True
    assert is_text_input_focused(root, types.SimpleNamespace(widget=spin)) is True
    assert is_text_input_focused(root, types.SimpleNamespace(widget=btn)) is False

    assert select_step_size(None, coarse=0.005, fine=0.001, fine_mode=False) == 0.005
    assert select_step_size(None, coarse=0.005, fine=0.001, fine_mode=True) == 0.001
    shift_ev = types.SimpleNamespace(key="shift", state=0x0001)
    assert select_step_size(shift_ev, coarse=0.005, fine=0.001, fine_mode=False) == 0.001

    zoom_widgets = create_zoom_pan_strip(
        frame,
        on_zoom_out=lambda: None,
        on_zoom_in=lambda: None,
        on_zoom_reset=lambda: None,
        on_pan_left=lambda: None,
        on_pan_right=lambda: None,
        button_height=20,  # Should be clamped up to >= 28px
    )
    for key in ("btn_pan_left", "btn_zoom_out", "btn_zoom_reset", "btn_zoom_in", "btn_pan_right"):
        assert zoom_widgets[key].cget("height") >= 28

    b_dec, b_inc = create_stepper_pair(frame, on_dec=lambda: None, on_inc=lambda: None, button_height=22)
    assert b_dec.cget("height") >= 28
    assert b_inc.cget("height") >= 28
    frame.destroy()


def test_spectrogram_boundary_nudge_spinbox_snap_and_undo():
    app = _DummyApp()
    panel, host = _make_panel(app=app)
    item = _make_bisyllabic_item()
    panel.load_item(item)

    # Verify all new SpectrogramPanel toolbar buttons meet >= 28px target size guardrail
    for attr in (
        "boundary_selector", "btn_nudge_left", "btn_nudge_right", "btn_nudge_step",
        "btn_snap_zero", "btn_pan_left", "btn_zoom_out", "btn_zoom_reset", "btn_zoom_in",
        "btn_pan_right", "btn_prev_pt", "btn_next_pt", "btn_toggle_pt", "btn_fix_octave",
        "btn_eraser_click_mode", "btn_radius_dec", "btn_radius_inc",
    ):
        w = getattr(panel, attr)
        assert w.cget("height") >= 28, f"{attr} height must be >= 28px"

    # Cycle from outer start -> inner split 1 -> outer end
    assert panel.selected_boundary == ("start", 0)
    assert panel.cycle_selected_boundary(1) == ("inner", 0)
    assert "内界 1" in panel.playback_status_var.get()

    # Coarse nudge right (+5ms) on inner split
    assert panel.nudge_selected_boundary(1) is True
    assert abs(item["chars_bounds"][0][1] - 0.455) < 1e-6
    assert abs(item["chars_bounds"][1][0] - 0.455) < 1e-6
    assert abs(item["inner_splits"][0] - 0.455) < 1e-6
    assert item["is_manual_edited"] is True
    assert app.modified_count >= 1

    # Fine nudge left (-1ms) via fine mode toggle
    panel.toggle_nudge_step_mode()
    assert panel.fine_nudge_mode is True
    assert panel.nudge_selected_boundary(-1) is True
    assert abs(item["inner_splits"][0] - 0.454) < 1e-6

    # Numeric spinbox + apply_manual_time for inner split
    panel.var_boundary_time.set("0.500")
    panel.apply_manual_time()
    assert abs(item["chars_bounds"][0][1] - 0.500) < 1e-6
    assert abs(item["chars_bounds"][1][0] - 0.500) < 1e-6
    assert abs(item["inner_splits"][0] - 0.500) < 1e-6

    # Snap to zero crossing + undo/redo
    assert panel.snap_selected_boundary_to_zero_crossing() is True
    snapped_t = item["inner_splits"][0]
    panel.undo_last_action()
    assert abs(item["inner_splits"][0] - 0.500) < 1e-6
    panel.redo_last_action()
    assert abs(item["inner_splits"][0] - snapped_t) < 1e-6

    host.destroy()


def test_spectrogram_zoom_pan_octave_fix_and_point_editing():
    app = _DummyApp()
    panel, host = _make_panel(app=app)
    item = _make_bisyllabic_item()
    panel.load_item(item)

    # Zoom in, pan right, pan left, reset zoom
    orig_s, orig_e = panel.ax.get_xlim()
    assert panel.zoom_time_axis(1) is True
    z_s, z_e = panel.ax.get_xlim()
    assert (z_e - z_s) < (orig_e - orig_s)

    assert panel.pan_time_axis(1) is True
    p_s, p_e = panel.ax.get_xlim()
    assert p_s >= z_s

    assert panel.reset_time_zoom() is True
    r_s, r_e = panel.ax.get_xlim()
    assert abs(r_s - orig_s) < 1e-6 and abs(r_e - orig_e) < 1e-6

    # Explicit point index octave-jump repair (no Alt+Left-Click needed)
    assert item["pitch_data"]["freqs"][40] == 300.0
    assert panel._try_fix_octave_jump(point_index=40) is True
    assert abs(item["pitch_data"]["freqs"][40] - 150.0) < 1e-6
    panel.undo_last_action()
    assert abs(item["pitch_data"]["freqs"][40] - 300.0) < 1e-6

    # Keyboard point stepping + erase + restore + undo
    idx = panel.step_selected_point(1)
    assert idx is not None
    assert panel.selected_point_marker is not None
    orig_val = float(item["pitch_data"]["freqs"][idx])
    assert orig_val > 0

    assert panel.toggle_selected_point("erase") is True
    assert item["pitch_data"]["freqs"][idx] == 0.0
    assert panel.toggle_selected_point("restore") is True
    assert abs(item["pitch_data"]["freqs"][idx] - orig_val) < 1e-6

    # Single-click point toggle mode without dragging
    assert panel.toggle_eraser_single_click_mode() is True
    assert panel.eraser_mode is True
    t_pt = float(item["pitch_data"]["xs"][20])
    f_pt = float(item["pitch_data"]["freqs"][20])
    px, py = panel.ax2.transData.transform((t_pt, f_pt))
    click_ev = types.SimpleNamespace(
        inaxes=panel.ax2, button=1, x=px, y=py, xdata=t_pt, ydata=f_pt, key=None, guiEvent=None
    )
    panel.on_press(click_ev)
    assert panel.erasing is False
    assert item["pitch_data"]["freqs"][20] == 0.0
    # Second single click restores the erased point
    panel.on_press(click_ev)
    assert abs(item["pitch_data"]["freqs"][20] - f_pt) < 1e-6

    # Eraser radius steppers
    r0 = panel.erase_radius
    panel.adjust_erase_radius(4.0)
    assert panel.erase_radius == r0 + 4.0
    assert f"半径:{int(round(panel.erase_radius))}" == panel.lbl_erase_radius.cget("text")

    host.destroy()


def test_spectrogram_formant_point_stepping_and_toggle():
    app = _DummyApp()
    app.last_params["analysis_mode"] = "formant"
    panel, host = _make_panel(app=app)
    item = _make_bisyllabic_item(mode="formant")
    panel.load_item(item)

    idx = panel.step_selected_point(1)
    assert idx is not None
    assert np.isfinite(item["formant_data"]["f1"][idx])

    assert panel.toggle_selected_point("erase") is True
    assert np.isnan(item["formant_data"]["f1"][idx])

    assert panel.toggle_selected_point("restore") is True
    assert abs(item["formant_data"]["f1"][idx] - 650.0) < 1e-6
    host.destroy()


def test_layout_mixin_global_shortcuts_guard_text_inputs():
    root = _get_shared_root()

    class _MockApp(AppLayoutMixin):
        def __init__(self, r, panel):
            self.root = r
            self.spectrogram_panel = panel

    calls = []
    fake_panel = types.SimpleNamespace(
        play_selected=lambda: calls.append("play"),
        toggle_eraser_mode=lambda: calls.append("eraser"),
        undo_last_action=lambda: calls.append("undo"),
        redo_last_action=lambda: calls.append("redo"),
        cycle_selected_boundary=lambda d: calls.append(("cycle", d)),
        nudge_selected_boundary=lambda d, event=None, step_sec=None: calls.append(("nudge", d, step_sec)),
        zoom_time_axis=lambda d: calls.append(("zoom", d)),
        pan_time_axis=lambda d, fine=False: calls.append(("pan", d, fine)),
        adjust_erase_radius=lambda d: calls.append(("radius", d)),
        fix_octave_jump_at_selected_point=lambda: calls.append("octave"),
    )
    mock_app = _MockApp(root, fake_panel)
    entry = ctk.CTkEntry(root)
    spin = tk.Spinbox(root, from_=0, to=10)
    assert mock_app._is_text_input_focused(types.SimpleNamespace(widget=entry)) is True
    assert mock_app._is_text_input_focused(types.SimpleNamespace(widget=spin)) is True
    assert mock_app._is_text_input_focused(types.SimpleNamespace(widget=root)) is False
    entry.destroy()
    spin.destroy()


def test_visual_splitter_edit_mode_keyboard_and_single_pointer():
    root = _get_shared_root()
    snd = _make_sound(duration=2.0)
    existing = [
        {"id": 0, "label": "发展", "start": 0.20, "end": 0.80, "inner_splits": [0.50]},
        {"id": 1, "label": "语言", "start": 1.10, "end": 1.60, "inner_splits": [1.35]},
    ]
    win = VisualSplitter(root, snd, existing_items=existing)
    win.withdraw()
    win.update_idletasks()

    # Target size guardrail >= 28px
    for attr in (
        "bound_selector", "btn_nudge_left", "btn_nudge_right", "btn_nudge_step",
        "btn_insert_seg", "btn_toggle_delete_seg",
        "btn_pan_left", "btn_zoom_out", "btn_zoom_reset", "btn_zoom_in", "btn_pan_right",
    ):
        assert getattr(win, attr).cget("height") >= 28, f"{attr} height must be >= 28px"

    # Zoom in & out via single-pointer helper
    z0 = win.px_per_sec
    assert win.zoom_by_step(1) is True
    assert win.px_per_sec > z0
    assert win.pan_viewport(1) is True

    # Cycle boundary: start -> inner 1 -> end
    assert win.selected_seg_idx == 0
    assert win.selected_bound == ("start", None)
    assert win.cycle_selected_boundary(1) == ("inner", 0)

    # Nudge inner split right (+10ms) and undo/redo
    assert win.nudge_selected_boundary(1) is True
    assert abs(win.segments[0]["inner_splits"][0] - 0.51) < 1e-6
    win.undo()
    assert abs(win.segments[0]["inner_splits"][0] - 0.50) < 1e-6
    win.redo()
    assert abs(win.segments[0]["inner_splits"][0] - 0.51) < 1e-6

    # Fine nudge (-2ms)
    assert win.nudge_selected_boundary(-1, fine=True) is True
    assert abs(win.segments[0]["inner_splits"][0] - 0.508) < 1e-6

    # Insert segment in blank gap (around 0.95s) & undo
    assert win.insert_segment_at_cursor(target_time=0.95) is True
    assert len(win.segments) == 3
    win.undo()
    assert len(win.segments) == 2

    # Toggle delete selected segment & undo
    assert win.toggle_delete_selected_segment() is True
    assert 0 in win.deleted_indices
    win.undo()
    assert 0 not in win.deleted_indices

    win.destroy()


def test_visual_splitter_cut_mode_keyboard_and_single_pointer():
    root = _get_shared_root()
    snd = _make_sound(duration=2.0)
    win = VisualSplitter(root, snd)
    win.withdraw()
    win.update_idletasks()

    assert win.mode == "cut"
    for attr in ("btn_cut_left", "btn_cut_right", "btn_nudge_step", "btn_add_cut", "btn_remove_cut"):
        assert getattr(win, attr).cget("height") >= 28

    t0 = win.keyboard_cursor_t
    win.step_cut_cursor(1)
    assert win.keyboard_cursor_t > t0

    assert win.add_cut_at_cursor() is True
    assert len(win.cuts) == 1
    assert win.canvas.find_withtag("cut_cursor")

    assert win.remove_nearest_cut_at_cursor() is True
    assert len(win.cuts) == 0

    win.undo()
    assert len(win.cuts) == 1
    win.destroy()
