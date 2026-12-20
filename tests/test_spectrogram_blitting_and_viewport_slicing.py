# -*- coding: utf-8 -*-
"""
Unit tests and headless Agg regression benchmarks for Matplotlib blitting,
viewport-sliced eraser hit-testing, zero-crossing NumPy slicing, and wheel debouncing.
"""
import time
import types
import numpy as np
import pytest
import matplotlib
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

import modules._parselmouth_fallback as parselmouth_fb
try:
    import parselmouth
except ImportError:
    parselmouth = parselmouth_fb

from modules.gui.spectrogram import (
    ToolbarNavMixin,
    CanvasRendererMixin,
    InteractionMixin,
    AudioPlayerMixin,
    EraserMixin,
    SpectrogramPanel,
)


class _DummyVar:
    def __init__(self, value=""):
        self._val = value

    def get(self):
        return self._val

    def set(self, value):
        self._val = value


class _DummyTkWidget:
    def __init__(self):
        self._cursor = "arrow"
        self._next_id = 1
        self.scheduled = {}
        self.cancelled = []

    def config(self, **kwargs):
        if "cursor" in kwargs:
            self._cursor = kwargs["cursor"]

    def cget(self, key):
        if key == "cursor":
            return self._cursor
        return None

    def after(self, delay_ms, callback):
        job_id = f"job-{self._next_id}"
        self._next_id += 1
        self.scheduled[job_id] = (delay_ms, callback)
        return job_id

    def after_cancel(self, job_id):
        self.cancelled.append(job_id)
        self.scheduled.pop(job_id, None)

    def run_pending(self):
        pending = list(self.scheduled.items())
        self.scheduled.clear()
        for _job_id, (_delay, cb) in pending:
            cb()


class _HeadlessAggCanvas(FigureCanvasAgg):
    """Headless Agg canvas with Tk-compatible helper hooks for deterministic testing."""

    def __init__(self, figure):
        super().__init__(figure)
        self._tk_widget = _DummyTkWidget()
        self.draw_idle_calls = 0
        self.blit_calls = 0

    def get_tk_widget(self):
        return self._tk_widget

    def draw_idle(self, *args, **kwargs):
        self.draw_idle_calls += 1
        self.draw()

    def blit(self, bbox=None):
        self.blit_calls += 1
        return super().blit(bbox)


class _HeadlessSpectrogramPanel(
    ToolbarNavMixin,
    CanvasRendererMixin,
    InteractionMixin,
    AudioPlayerMixin,
    EraserMixin,
):
    """Lightweight headless SpectrogramPanel backed by Matplotlib Agg."""

    def __init__(self, width_px=1280, height_px=720, dpi=100):
        self.parent = None
        self.icons = {}
        self.on_time_changed = None
        self.on_auto_detect_callback = None
        self.on_export_callback = None
        self.app = None

        self.current_item = None
        self.current_item_iid = None
        self.dragging = None
        self.nav_lens_patch = None
        self.nav_bound_lines = []
        self.nav_span_fills = []
        self.switch_trim_silence = None
        self.bound_lines = []
        self.span_fills = []
        self.char_texts = []
        self.pitch_main_line = None
        self.anomaly_line = None
        self._pitch_view_indices = None

        self.is_playing = False
        self.play_rate = 1.0
        self.play_start_sys_time = 0
        self.play_start_audio_time = 0
        self.play_end_audio_time = 0
        self.cursor_x = None
        self.cursor_char_index = None
        self.cursor_line = None
        self.cursor_text = None
        self._playback_job = None
        self.playback_selection = None
        self.selection_patch = None
        self.selection_anchor_x = None
        self.selection_drag_started = False
        self.playback_loop_enabled = False
        self.playback_range_mode = "自动"
        self.playback_status_var = _DummyVar("0.000 / 0.000 s")
        self.playback_range_var = None
        self.playback_loop_var = None
        self.playback_mode_buttons = {}
        self.playback_domain_start = None
        self.playback_domain_end = None

        self.var_t_start = _DummyVar("0.000")
        self.var_t_end = _DummyVar("0.000")

        self.undo_stack = []
        self.redo_stack = []
        self._drag_pre_snapshot = None

        self._pan_start_x = None
        self._pan_start_xlim = None
        self._pan_moved = False
        self._suppress_next_context_menu = False
        self._manual_time_wheel_job = None
        self._manual_time_wheel_widget = None
        self._scroll_zoom_redraw_job = None
        self._zero_crossing_cache = None

        self.eraser_mode = False
        self.erasing = False
        self.restoring_points = False
        self.erase_radius = 15.0
        self.eraser_circle = None
        self.background = None
        self.session_erased_pitch_indices = set()
        self.session_erased_formant_indices = {"f1": set(), "f2": set(), "f3": set()}
        self.session_erased_pitch_points = {}
        self.session_erased_formant_points = {"f1": {}, "f2": {}, "f3": {}}
        self.erased_pitch_layer = None
        self.erased_f1_layer = None
        self.erased_f2_layer = None
        self.erased_f3_layer = None

        self.fig = Figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor="white")
        gs = self.fig.add_gridspec(
            2, 1, height_ratios=[1, 11], hspace=0.05, left=0.11, right=0.89, top=0.92, bottom=0.10
        )
        self.ax_nav = self.fig.add_subplot(gs[0])
        self.ax_nav.set_xticks([])
        self.ax_nav.set_yticks([])
        self.ax = self.fig.add_subplot(gs[1])
        self.ax2 = self.ax.twinx()
        self.ax2.yaxis.set_label_position("right")
        self.ax2.yaxis.tick_right()

        self.canvas = _HeadlessAggCanvas(self.fig)
        self.canvas.mpl_connect("draw_event", self.on_draw)


def _make_sound(sr=16000, duration=1.0):
    n = int(round(sr * duration))
    t = np.arange(n, dtype=np.float64) / sr
    sig = np.zeros(n, dtype=np.float64)
    m1 = (t >= 0.12) & (t <= 0.42)
    sig[m1] = 0.6 * np.sin(2.0 * np.pi * 150.0 * t[m1])
    m2 = (t >= 0.48) & (t <= 0.82)
    sig[m2] = 0.6 * np.sin(2.0 * np.pi * 125.0 * t[m2])
    return parselmouth.Sound(np.array([sig]), sampling_frequency=sr)


def _make_item(snd=None, mode="f0"):
    snd = snd or _make_sound()
    xs = np.linspace(0.05, 0.95, 91)
    freqs = np.where((xs >= 0.12) & (xs <= 0.82), 145.0, 0.0)
    item = {
        "snd": snd,
        "label": "发展",
        "macro_start": 0.05,
        "macro_end": 0.95,
        "start": 0.12,
        "end": 0.82,
        "chars_bounds": [[0.12, 0.42], [0.48, 0.82]],
        "pitch_data": {"xs": xs, "freqs": freqs.copy()},
        "analysis_mode": mode,
    }
    return item


def _mk_mouse_event(ax, x_time, y_data=2000.0, button=1):
    px, py = ax.transData.transform((x_time, y_data))
    return types.SimpleNamespace(
        inaxes=ax,
        button=button,
        xdata=x_time,
        ydata=y_data,
        x=float(px),
        y=float(py),
        key=None,
        dblclick=False,
        guiEvent=types.SimpleNamespace(state=0),
    )


def test_animated_artists_and_fallback_when_background_missing():
    """Verify all interactive overlay artists are animated and fallback works if background is None."""
    panel = _HeadlessSpectrogramPanel(1280, 720)
    panel.load_item(_make_item())

    assert panel.background is not None
    assert all(line_s.get_animated() and line_e.get_animated() for line_s, line_e in panel.bound_lines)
    assert all(span.get_animated() for span in panel.span_fills)
    assert all(txt.get_animated() for txt in panel.char_texts)
    assert all(line_s.get_animated() and line_e.get_animated() for line_s, line_e in panel.nav_bound_lines)
    assert all(span.get_animated() for span in panel.nav_span_fills)
    assert panel.cursor_line.get_animated()
    assert panel.cursor_text.get_animated()

    panel._set_playback_selection(0.20, 0.40, redraw=True, prefer_blit=True)
    assert panel.selection_patch is not None
    assert panel.selection_patch.get_animated()

    # Fallback to draw_idle when background is None
    panel.background = None
    before_draws = panel.canvas.draw_idle_calls
    panel.update_lines(prefer_blit=True)
    assert panel.canvas.draw_idle_calls == before_draws + 1
    assert panel.background is not None


@pytest.mark.parametrize(
    "width_px,height_px,budget_ms",
    [
        (1280, 720, 10.0),
        (1920, 1080, 12.0),
    ],
)
def test_boundary_drag_60_events_headless_agg_benchmark(width_px, height_px, budget_ms):
    """Headless 60-event boundary drag benchmark must stay well below 10ms (720p) and 12ms (1080p)."""
    panel = _HeadlessSpectrogramPanel(width_px, height_px)
    item = _make_item()
    item["label"] = "ba da"
    panel.load_item(item)

    # Press on the start boundary of syllable 0
    panel.on_press(_mk_mouse_event(panel.ax, 0.12, button=1))
    assert panel.dragging == ("start", 0)

    # Warm-up one motion event
    panel.on_motion(_mk_mouse_event(panel.ax, 0.14, button=1))

    panel.canvas.draw_idle_calls = 0
    panel.canvas.blit_calls = 0
    xs_path = np.linspace(0.14, 0.30, 60)
    events = [_mk_mouse_event(panel.ax, float(x), button=1) for x in xs_path]

    t0 = time.perf_counter()
    for ev in events:
        panel.on_motion(ev)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    per_event_ms = elapsed_ms / len(events)

    assert panel.canvas.draw_idle_calls == 0
    assert panel.canvas.blit_calls == 60
    assert per_event_ms < budget_ms, (
        f"Boundary drag at {width_px}x{height_px} took {per_event_ms:.2f} ms/event "
        f"(budget: < {budget_ms:.2f} ms/event)"
    )

    # Releasing triggers full draw_idle to refresh background + anomaly markers
    panel.on_release(_mk_mouse_event(panel.ax, 0.30, button=None))
    assert panel.canvas.draw_idle_calls >= 1


def test_snap_to_zero_crossing_matches_extract_part_without_calling_extract_part():
    """_snap_to_zero_crossing must match snd.extract_part without invoking extract_part."""
    snd = _make_sound(sr=16000, duration=1.0)
    panel = _HeadlessSpectrogramPanel(1280, 720)
    panel.load_item(_make_item(snd=snd))

    test_times = [0.1512, 0.2403, 0.3317, 0.5255, 0.7128]
    expected = []
    window = 0.0025
    dur = snd.get_total_duration()
    for t in test_times:
        s_t = max(0.0, t - window)
        e_t = min(dur, t + window)
        part = snd.extract_part(from_time=s_t, to_time=e_t)
        vals = part.values[0]
        xs = part.xs() + s_t
        crossings = np.where(vals[:-1] * vals[1:] <= 0)[0]
        cand = xs[crossings]
        expected.append(float(cand[int(np.argmin(np.abs(cand - t)))]))

    class _NoExtractSoundProxy:
        def __init__(self, wrapped):
            self._wrapped = wrapped
            self.values = wrapped.values
            self.sampling_frequency = wrapped.sampling_frequency
            self.xmin = wrapped.xmin

        def get_total_duration(self):
            return self._wrapped.get_total_duration()

        def extract_part(self, *args, **kwargs):
            raise AssertionError("snd.extract_part must not be called during _snap_to_zero_crossing")

    panel.current_item["snd"] = _NoExtractSoundProxy(snd)
    panel._zero_crossing_cache = None

    for t, exp in zip(test_times, expected):
        got = panel._snap_to_zero_crossing(t, window=window)
        assert abs(got - exp) < 1e-12, f"Mismatch at t={t}: got {got}, expected {exp}"


def test_play_select_and_hover_motion_use_single_blit_and_zero_draw_idle():
    """play_select and hover motion must trigger at most 1 blit pass and 0 canvas.draw_idle calls."""
    panel = _HeadlessSpectrogramPanel(1280, 720)
    panel.load_item(_make_item())
    assert panel.background is not None

    # Hover over start boundary -> highlight via single blit, 0 draw_idle
    panel.canvas.draw_idle_calls = 0
    panel.canvas.blit_calls = 0
    panel.on_motion(_mk_mouse_event(panel.ax, 0.12, button=None))
    assert panel.canvas.draw_idle_calls == 0
    assert panel.canvas.blit_calls == 1

    # Hover away -> unhighlight via single blit, 0 draw_idle
    panel.canvas.draw_idle_calls = 0
    panel.canvas.blit_calls = 0
    panel.on_motion(_mk_mouse_event(panel.ax, 0.25, button=None))
    assert panel.canvas.draw_idle_calls == 0
    assert panel.canvas.blit_calls == 1

    # Start play_select drag
    panel.on_press(_mk_mouse_event(panel.ax, 0.22, button=1))
    assert panel.dragging == "play_select"

    panel.canvas.draw_idle_calls = 0
    panel.canvas.blit_calls = 0
    panel.on_motion(_mk_mouse_event(panel.ax, 0.36, button=1))
    assert panel.canvas.draw_idle_calls == 0
    assert panel.canvas.blit_calls == 1
    assert panel.playback_selection is not None
    assert abs(panel.playback_selection[0] - 0.22) < 1e-4
    assert abs(panel.playback_selection[1] - 0.36) < 1e-4

    # Second motion event in play_select
    panel.canvas.draw_idle_calls = 0
    panel.canvas.blit_calls = 0
    panel.on_motion(_mk_mouse_event(panel.ax, 0.40, button=1))
    assert panel.canvas.draw_idle_calls == 0
    assert panel.canvas.blit_calls == 1


def test_eraser_viewport_slicing_formant_benchmark_and_global_index_mapping():
    """60 formant erase_points_near calls on 60s dataset (12,000 frames x 3 curves) < 0.25ms/event."""
    panel = _HeadlessSpectrogramPanel(1280, 720)
    n_frames = 12000
    xs = np.linspace(0.0, 60.0, n_frames)
    f1 = 500.0 + 50.0 * np.sin(xs)
    f2 = 1500.0 + 100.0 * np.cos(xs)
    f3 = 2600.0 + 80.0 * np.sin(2.0 * xs)

    panel.current_item = {
        "analysis_mode": "formant",
        "show_f3": True,
        "formant_data": {
            "xs": xs,
            "f1": f1.copy(),
            "f2": f2.copy(),
            "f3": f3.copy(),
        },
        "start": 30.0,
        "end": 31.0,
    }
    panel.ax.set_xlim(30.0, 31.0)
    panel.ax.set_ylim(0.0, 5500.0)
    panel.erased_f1_layer = panel.ax.scatter([], [], animated=True)
    panel.erased_f2_layer = panel.ax.scatter([], [], animated=True)
    panel.erased_f3_layer = panel.ax.scatter([], [], animated=True)
    panel.canvas.draw()

    # Verify exact global index mapping on a visible point near t=30.5s (global idx ~6100)
    target_idx = int(np.argmin(np.abs(xs - 30.5)))
    target_ev = _mk_mouse_event(panel.ax, float(xs[target_idx]), y_data=float(f2[target_idx]), button=1)
    panel.erase_points_near(target_ev)
    assert target_idx in panel.session_erased_formant_indices["f2"]

    # Benchmark 60 non-hitting motion events inside the visible window
    # (isolates viewport slicing + transform latency without mutating scatter layers)
    probe_xs = np.linspace(30.1, 30.9, 60)
    probe_events = [_mk_mouse_event(panel.ax, float(x), y_data=4800.0, button=1) for x in probe_xs]

    # Warm-up
    panel.erase_points_near(probe_events[0])

    t0 = time.perf_counter()
    for ev in probe_events:
        panel.erase_points_near(ev)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    per_event_ms = elapsed_ms / len(probe_events)

    assert per_event_ms < 0.25, (
        f"Formant erase_points_near took {per_event_ms:.3f} ms/event (budget: < 0.25 ms/event)"
    )


def test_eraser_viewport_slicing_pitch_global_index_mapping():
    """Pitch erase_points_near must map visible-window hits back to exact global array indices."""
    panel = _HeadlessSpectrogramPanel(1280, 720)
    xs = np.linspace(0.0, 60.0, 6001)
    freqs = np.full(6001, 200.0, dtype=float)
    panel.current_item = {
        "analysis_mode": "f0",
        "pitch_data": {"xs": xs, "freqs": freqs.copy()},
        "start": 40.0,
        "end": 41.0,
    }
    panel.ax.set_xlim(40.0, 41.0)
    panel.ax2.set_xlim(40.0, 41.0)
    panel.ax2.set_ylim(50.0, 500.0)
    panel.erased_pitch_layer = panel.ax2.plot([], [], "o", animated=True)[0]
    panel.canvas.draw()

    target_idx = 4050  # t = 40.50s
    ev = _mk_mouse_event(panel.ax2, float(xs[target_idx]), y_data=200.0, button=1)
    panel.erase_points_near(ev)
    assert target_idx in panel.session_erased_pitch_indices


def test_manual_time_entry_wheel_debounce_and_scroll_zoom_debounce():
    """10 rapid on_wheel events trigger only 1 apply_manual_time call; rapid on_scroll coalesces draw_idle."""
    panel = _HeadlessSpectrogramPanel(1280, 720)
    panel.load_item(_make_item())

    class _MockEntry(_DummyTkWidget):
        def __init__(self, var):
            super().__init__()
            self._var = var
            self.bindings = {}

        def get(self):
            return self._var.get()

        def configure(self, **kwargs):
            pass

        def bind(self, seq, func, add=None):
            self.bindings[seq] = func

    entry_start = _MockEntry(panel.var_t_start)
    panel.entry_t_start = entry_start
    panel.setup_entry_behavior(entry_start, "start_manual")

    apply_calls = []
    panel.apply_manual_time = lambda: apply_calls.append(panel.var_t_start.get())

    wheel_ev = types.SimpleNamespace(delta=120, num=None)
    initial_val = float(panel.var_t_start.get())
    for i in range(10):
        res = entry_start._on_wheel_handler(wheel_ev)
        assert res == "break"
        # Entry text updates immediately on every wheel tick
        assert abs(float(panel.var_t_start.get()) - (initial_val + (i + 1) * 0.005)) < 1e-6

    # Not applied yet during the burst; 9 prior timers cancelled, 1 pending at 60ms
    assert len(apply_calls) == 0
    assert len(entry_start.cancelled) == 9
    assert len(entry_start.scheduled) == 1
    only_delay, _ = next(iter(entry_start.scheduled.values()))
    assert only_delay == 60

    # Fire debounced callback -> exactly 1 apply_manual_time call
    entry_start.run_pending()
    assert len(apply_calls) == 1
    assert abs(float(apply_calls[0]) - (initial_val + 10 * 0.005)) < 1e-6

    # Now test rapid on_scroll zoom coalescing (16ms timer)
    tk_widget = panel.canvas.get_tk_widget()
    panel.canvas.draw_idle_calls = 0
    initial_span = panel.ax.get_xlim()[1] - panel.ax.get_xlim()[0]
    for _ in range(5):
        scroll_ev = types.SimpleNamespace(inaxes=panel.ax, step=1.0, xdata=0.5, x=500.0, y=300.0)
        panel.on_scroll(scroll_ev)

    # xlim updated immediately, draw_idle not yet called
    zoomed_span = panel.ax.get_xlim()[1] - panel.ax.get_xlim()[0]
    assert zoomed_span < initial_span
    assert panel.canvas.draw_idle_calls == 0
    assert len(tk_widget.scheduled) == 1
    zoom_delay, _ = next(iter(tk_widget.scheduled.values()))
    assert zoom_delay == 16

    tk_widget.run_pending()
    assert panel.canvas.draw_idle_calls == 1
