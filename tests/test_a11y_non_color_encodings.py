# -*- coding: utf-8 -*-
"""
Unit tests verifying WCAG 2.2 SC 1.4.1 (non-color encodings) and SC 1.4.11 (>= 3:1 contrast)
across PhonTracer's spectrogram canvas, boundary interactions, project tree, and chart engine.
"""
from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pytest

from modules.chart_engine.presets import PUBLICATION_PRESETS
from modules.chart_engine import AcousticChartExporter
from modules.chart_engine import tone_contour_plotters


def _relative_luminance(hex_color: str) -> float:
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i:i + 2], 16) / 255.0 for i in (0, 2, 4))

    def _chan(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * _chan(r) + 0.7152 * _chan(g) + 0.0722 * _chan(b)


def _contrast_ratio(c1: str, c2: str = "#FFFFFF") -> float:
    l1 = _relative_luminance(c1)
    l2 = _relative_luminance(c2)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def test_publication_presets_meet_wcag_contrast_and_triple_encoding():
    assert set(PUBLICATION_PRESETS.keys()) >= {"chinese_journal", "intl_journal", "presentation"}
    for name, preset in PUBLICATION_PRESETS.items():
        assert preset["triple_redundant_encoding"] is True, f"{name} must enable triple_redundant_encoding"
        bg = preset.get("ax_facecolor", "#FFFFFF")
        for color in preset["colors"]:
            ratio = _contrast_ratio(color, bg)
            assert ratio >= 3.0, f"{name} color {color} contrast {ratio:.2f}:1 < 3:1 on {bg}"

    # Verify presentation preset no longer uses red/green pair or sub-3:1 yellow
    pres_colors = set(PUBLICATION_PRESETS["presentation"]["colors"])
    assert "#DC2626" not in pres_colors
    assert "#16A34A" not in pres_colors
    assert "#CA8A04" not in pres_colors

    # Verify overflow series colors in _get_series_style also meet >= 3:1
    exporter = AcousticChartExporter(project_tree=None)
    for preset_name in ("chinese_journal", "intl_journal", "presentation"):
        exporter.preset_theme = preset_name
        exporter.params = {"preset_theme": preset_name}
        for idx in range(14):
            style = exporter._get_series_style(idx)
            ratio = _contrast_ratio(style["color"], "#FFFFFF")
            assert ratio >= 3.0, f"{preset_name} series {idx} color {style['color']} contrast {ratio:.2f}:1 < 3:1"


def test_tone_contour_plotters_uses_cvd_safe_colormaps_only():
    src = inspect.getsource(tone_contour_plotters)
    for forbidden in ("'RdBu_r'", '"RdBu_r"', "'RdYlBu_r'", '"RdYlBu_r"', "'Reds'", '"Reds"'):
        assert forbidden not in src, f"Forbidden colormap {forbidden} found in tone_contour_plotters.py"

    # Runtime check on tone overview heatmap (deviation, mean T-value, SD)
    exporter = AcousticChartExporter(project_tree=SimpleNamespace(app_state_params={"analysis_mode": "f0"}, items={}))
    entries = []
    for idx, label in enumerate(["阴平1", "阴平2", "阳平1", "阳平2"]):
        base = 220.0 + idx * 15.0
        t_vals = [2.0 + 0.3 * i for i in range(11)]
        hz_vals = [base + 5.0 * i for i in range(11)]
        entries.append({
            "item_id": f"it_{idx}",
            "label": label,
            "group": "阴平" if idx < 2 else "阳平",
            "speaker_name": "S1",
            "syl_data": [(0.2, hz_vals)],
            "normalized_syl_data": [(0.2, t_vals)],
        })

    # Deviation -> PuOr with explicit zero-reference label
    exporter.params = {
        "work_mode": "qc",
        "chart_type": "overview_heatmap",
        "overview_show_deviation": True,
        "scale_mode": "五度 T 值",
    }
    fig_dev = exporter.generate_plot(entries, is_preview=False)
    assert "PuOr" in fig_dev.axes[0].images[0].get_cmap().name
    cbar_labels = [ax.get_ylabel() for ax in fig_dev.axes[1:]]
    assert any("0 = 组均值" in lbl for lbl in cbar_labels)
    plt.close(fig_dev)

    # Mean T-value -> cividis
    exporter.params = {
        "work_mode": "pub",
        "chart_type": "overview_heatmap",
        "overview_show_deviation": False,
        "overview_metric": "均值热图",
        "scale_mode": "五度 T 值",
    }
    fig_mean = exporter.generate_plot(entries, is_preview=False)
    assert "cividis" in fig_mean.axes[0].images[0].get_cmap().name
    plt.close(fig_mean)

    # SD -> cividis
    exporter.params = {
        "work_mode": "pub",
        "chart_type": "overview_heatmap",
        "overview_show_deviation": False,
        "overview_metric": "标准差热图",
        "scale_mode": "五度 T 值",
    }
    fig_sd = exporter.generate_plot(entries, is_preview=False)
    assert "cividis" in fig_sd.axes[0].images[0].get_cmap().name
    plt.close(fig_sd)


class _DummySound:
    sampling_frequency = 16000.0

    def __init__(self, duration=0.6):
        self._dur = duration

    def get_total_duration(self):
        return self._dur

    def extract_part(self, from_time=0.0, to_time=0.6):
        return _DummySound(max(0.05, to_time - from_time))

    @property
    def values(self):
        return np.zeros((1, 100), dtype=float)

    def xs(self):
        return np.linspace(0.0, self._dur, 100)

    def to_spectrogram(self, window_length=0.005, maximum_frequency=5000.0):
        class _Spec:
            def x_grid(self):
                return np.linspace(0.0, 0.4, 20)

            def y_grid(self):
                return np.linspace(0.0, maximum_frequency, 20)

            @property
            def values(self):
                return np.ones((20, 20), dtype=float) * 1e-4

        return _Spec()


class _DummyCanvas:
    def __init__(self, fig):
        self.figure = fig
        self.draw_idle_calls = 0

    def draw_idle(self):
        self.draw_idle_calls += 1

    def draw(self):
        pass

    def get_tk_widget(self):
        class _W:
            def __init__(self):
                self._cursor = "arrow"

            def cget(self, key):
                return self._cursor

            def config(self, **kwargs):
                if "cursor" in kwargs:
                    self._cursor = kwargs["cursor"]

        if not hasattr(self, "_w"):
            self._w = _W()
        return self._w


def _make_headless_spectrogram_harness():
    from modules.gui.spectrogram.canvas_renderer_mixin import CanvasRendererMixin
    from modules.gui.spectrogram.interaction_mixin import InteractionMixin

    class _Harness(CanvasRendererMixin, InteractionMixin):
        def __init__(self):
            self.fig = plt.figure(figsize=(8, 4))
            gs = self.fig.add_gridspec(2, 1, height_ratios=[1, 4])
            self.ax_nav = self.fig.add_subplot(gs[0])
            self.ax = self.fig.add_subplot(gs[1])
            self.ax2 = self.ax.twinx()
            self.canvas = _DummyCanvas(self.fig)
            self.app = SimpleNamespace(
                last_params={"analysis_mode": "f0", "show_f3": True},
                mark_modified=lambda: None,
                project_manager=SimpleNamespace(trigger_auto_save=lambda: None),
            )
            self.current_item = None
            self.switch_trim_silence = None
            self.eraser_mode = False
            self.erasing = False
            self.restoring_points = False
            self.is_playing = False
            self.dragging = None
            self._pan_start_x = None
            self._pan_start_xlim = None
            self._pan_moved = False
            self._drag_pre_snapshot = None
            self.bound_lines = []
            self.span_fills = []
            self.nav_bound_lines = []
            self.nav_span_fills = []
            self.nav_lens_patch = None
            self.char_texts = []
            self.cursor_line = None
            self.cursor_text = None
            self.cursor_x = 0.1
            self.cursor_char_index = 0
            self.selection_patch = None
            self.playback_selection = None
            self.eraser_circle = None
            self.pitch_main_line = None
            self.anomaly_line = None
            self.erased_pitch_layer = None
            self.erased_f1_layer = None
            self.erased_f2_layer = None
            self.erased_f3_layer = None
            self.background = None
            self._pitch_view_indices = None

        def update_eraser_button_text(self):
            pass

        def _format_capsule_label(self, syl, c_s, c_e):
            return syl

        def _format_cursor_label(self):
            return "0.100s"

        def _update_playback_status(self):
            pass

        def _update_playback_selection_patch(self):
            pass

        def _update_selection_graphics(self, redraw=False):
            pass

        def _has_playback_selection(self):
            return False

        def _set_cursor_position(self, x, char_idx=None, redraw=True):
            self.cursor_x = x
            if char_idx is not None:
                self.cursor_char_index = char_idx

        def _event_has_shift(self, event):
            return False

        def _capture_item_snapshot(self, item):
            return {"chars_bounds": [list(b) for b in item.get("chars_bounds", [])]}

        def _snapshot_item_state(self):
            return {"chars_bounds": [list(b) for b in self.current_item.get("chars_bounds", [])]}

        def _push_undo_state(self, snap):
            pass

        def _snap_to_zero_crossing(self, x, window=0.0025):
            return x

        def _get_playback_domain(self):
            return (0.0, 0.6)

        def update_lines(self, prefer_blit=True):
            pass

        def update_ui_times(self):
            pass

        on_bounds_changed = None

        def _refresh_after_boundary_change(self):
            pass

    return _Harness()


def test_spectrogram_formant_and_f0_markers_legends_and_blitting():
    harness = _make_headless_spectrogram_harness()
    xs = np.linspace(0.1, 0.5, 15)

    # 1. Formant mode with F3 enabled
    harness.current_item = {
        "snd": _DummySound(0.6),
        "start": 0.1,
        "end": 0.5,
        "macro_start": 0.05,
        "macro_end": 0.55,
        "chars_bounds": [[0.1, 0.3], [0.3, 0.5]],
        "label": "衣乌",
        "analysis_mode": "formant",
        "show_f3": True,
        "formant_data": {
            "xs": xs,
            "f1": np.full_like(xs, 400.0),
            "f2": np.full_like(xs, 1800.0),
            "f3": np.full_like(xs, 2900.0),
        },
    }
    harness.plot_item_spectrogram()

    # Check animated=True preserved on erased formant layers
    assert harness.erased_f1_layer.get_animated() is True
    assert harness.erased_f2_layer.get_animated() is True
    assert harness.erased_f3_layer.get_animated() is True

    # Check compact legend on self.ax
    leg = harness.ax.get_legend()
    assert leg is not None
    leg_labels = [t.get_text() for t in leg.get_texts()]
    assert leg_labels == ["F1", "F2", "F3", "待剔除"]
    assert all(t.get_fontsize() == 8.0 for t in leg.get_texts())
    assert pytest.approx(leg.get_frame().get_alpha(), abs=1e-3) == 0.75

    # Check legend handles carry distinct marker shapes o, ^, s, x
    handles = leg.legend_handles
    assert [h.get_marker() for h in handles] == ["o", "^", "s", "x"]

    # 2. F0 mode with octave-jump anomaly
    f0_freqs = np.full_like(xs, 200.0)
    f0_freqs[7] = 420.0  # octave jump
    harness.current_item = {
        "snd": _DummySound(0.6),
        "start": 0.1,
        "end": 0.5,
        "macro_start": 0.05,
        "macro_end": 0.55,
        "chars_bounds": [[0.1, 0.3], [0.3, 0.5]],
        "label": "衣乌",
        "analysis_mode": "f0",
        "pitch_data": {"xs": xs, "freqs": f0_freqs},
    }
    harness.plot_item_spectrogram()

    assert harness.pitch_main_line.get_marker() == "o"
    assert harness.erased_pitch_layer.get_marker() == "x"
    assert harness.erased_pitch_layer.get_animated() is True
    assert harness.anomaly_line is not None
    assert harness.anomaly_line.get_marker() == "D"

    # Also verify _refresh_anomaly_layer keeps diamond marker
    harness._refresh_anomaly_layer()
    assert harness.anomaly_line is not None
    assert harness.anomaly_line.get_marker() == "D"

    leg2 = harness.ax2.get_legend()
    assert leg2 is not None
    assert [t.get_text() for t in leg2.get_texts()] == ["F0", "异常点", "待擦除"]
    assert [h.get_marker() for h in leg2.legend_handles] == ["o", "D", "x"]
    assert pytest.approx(leg2.get_frame().get_alpha(), abs=1e-3) == 0.75

    plt.close(harness.fig)


def test_boundary_drag_dashed_highlight_and_solid_restore():
    harness = _make_headless_spectrogram_harness()
    xs = np.linspace(0.1, 0.5, 10)
    harness.current_item = {
        "snd": _DummySound(0.6),
        "start": 0.1,
        "end": 0.5,
        "macro_start": 0.05,
        "macro_end": 0.55,
        "chars_bounds": [[0.1, 0.3], [0.3, 0.5]],
        "label": "衣乌",
        "analysis_mode": "f0",
        "pitch_data": {"xs": xs, "freqs": np.full_like(xs, 200.0)},
    }
    harness.plot_item_spectrogram()
    harness.fig.canvas.draw()

    # Press on start boundary of syllable 0 (x=0.1)
    start_px = harness.ax.transData.transform((0.1, 0.0))[0]
    press_ev = SimpleNamespace(
        inaxes=harness.ax, button=1, x=start_px, y=100.0, xdata=0.1, ydata=100.0, dblclick=False, key=None
    )
    harness.on_press(press_ev)

    assert harness.bound_lines[0][0].get_linestyle() == "--"
    assert harness.bound_lines[0][0].get_linewidth() == 4
    assert harness.nav_bound_lines[0][0].get_linestyle() == "--"
    assert harness.nav_bound_lines[0][0].get_linewidth() == 2.5

    # Release restores solid lines everywhere
    release_ev = SimpleNamespace(inaxes=harness.ax, button=1, x=start_px, y=100.0, xdata=0.1, ydata=100.0)
    harness.on_release(release_ev)

    for line_s, line_e in harness.bound_lines:
        assert line_s.get_linestyle() == "-"
        assert line_e.get_linestyle() == "-"
        assert line_s.get_linewidth() == 2
        assert line_e.get_linewidth() == 2
    for n_s, n_e in harness.nav_bound_lines:
        assert n_s.get_linestyle() == "-"
        assert n_e.get_linestyle() == "-"
        assert n_s.get_linewidth() == 1.0
        assert n_e.get_linewidth() == 1.0

    # Press on shared boundary (x=0.3) and drag right -> left side restores solid while right stays dashed
    shared_px = harness.ax.transData.transform((0.3, 0.0))[0]
    press_shared = SimpleNamespace(
        inaxes=harness.ax, button=1, x=shared_px, y=100.0, xdata=0.3, ydata=100.0, dblclick=False, key=None
    )
    harness.on_press(press_shared)
    assert harness.bound_lines[0][1].get_linestyle() == "--"
    assert harness.bound_lines[1][0].get_linestyle() == "--"

    move_right = SimpleNamespace(
        inaxes=harness.ax, button=1, x=shared_px + 8.0, y=100.0, xdata=0.32, ydata=100.0, key=None
    )
    harness.on_motion(move_right)
    assert harness.bound_lines[0][1].get_linestyle() == "-"
    assert harness.bound_lines[0][1].get_linewidth() == 2
    assert harness.nav_bound_lines[0][1].get_linestyle() == "-"
    assert harness.bound_lines[1][0].get_linestyle() == "--"

    harness.on_release(release_ev)
    assert harness.bound_lines[1][0].get_linestyle() == "-"

    plt.close(harness.fig)


def test_tree_item_info_text_override_badge_and_distinct_icons():
    from modules.gui.tree.anomaly_stats_mixin import AnomalyStatsMixin
    from modules.gui.tree.tree_dialogs import _render_slashed_circle_icon, _render_edited_square_icon

    class _DummyStats(AnomalyStatsMixin):
        pass

    stats = _DummyStats()

    # Plain item without overrides or warnings
    assert stats._get_item_info_text({"warnings": []}) == ""

    # Item with pitch_floor override
    assert "[自定参]" in stats._get_item_info_text({"warnings": [], "pitch_floor": 100.0})

    # Item with pitch_ceiling override
    assert "[自定参]" in stats._get_item_info_text({"warnings": [], "pitch_ceiling": 450.0})

    # Item with formant_max_hz override + warning
    txt = stats._get_item_info_text({"warnings": ["[警告] 相邻点跳变"], "formant_max_hz": 5000.0})
    assert "[自定参]" in txt
    assert "跳变" in txt

    # Distinct row icon bitmaps (non-identical shapes even in grayscale)
    excl_img = np.asarray(_render_slashed_circle_icon(16).convert("L"))
    edit_img = np.asarray(_render_edited_square_icon(16).convert("L"))
    assert excl_img.shape == edit_img.shape == (16, 16)
    assert not np.array_equal(excl_img, edit_img)


def test_tree_filter_buttons_distinct_icons_and_text_badges():
    from modules.gui.tree.panel_ui_mixin import TreePanelUIMixin

    class _StubButton:
        def __init__(self):
            self.active_bg = None
            self.active_hover = None
            self.image = None
            self.is_active = False
            self.badge_text = ""

        def update_active_colors(self, bg, hover):
            self.active_bg = bg
            self.active_hover = hover

        def configure_button(self, image=None, is_active=None, badge_text=None):
            if image is not None:
                self.image = image
            if is_active is not None:
                self.is_active = is_active
            if badge_text is not None:
                self.badge_text = badge_text

    class _StubVar:
        def __init__(self, val):
            self._v = val

        def get(self):
            return self._v

        def set(self, val):
            self._v = val

    class _Panel(TreePanelUIMixin):
        def __init__(self):
            self.filter_var = _StubVar("全部")
            self.tk_icons = {
                "filter_all_white": "ico_all_w",
                "filter_all_black": "ico_all_b",
                "filter_excluded_white": "ico_excl_w",
                "filter_warning_white": "ico_warn_w",
                "filter_warning_black": "ico_warn_b",
                "filter_check_white": "ico_chk_w",
                "filter_check_black": "ico_chk_b",
                "filter_unmodified_white": "ico_unmod_w",
                "excluded_icon": "ico_row_excl",
                "edited_icon": "ico_row_edit",
                "warning": "ico_row_warn",
            }
            self.btn_filter_all = _StubButton()
            self.btn_filter_warning = _StubButton()
            self.btn_filter_check = _StubButton()

    panel = _Panel()

    # Mode: 全部 vs 已忽略
    panel.filter_var.set("全部")
    panel._update_filter_buttons()
    icon_all, badge_all = panel.btn_filter_all.image, panel.btn_filter_all.badge_text

    panel.filter_var.set("已忽略")
    panel._update_filter_buttons()
    icon_excl, badge_excl = panel.btn_filter_all.image, panel.btn_filter_all.badge_text

    assert icon_all != icon_excl
    assert badge_all != badge_excl
    assert badge_all and badge_excl

    # Mode: 已修改 vs 未修改
    panel.filter_var.set("已修改")
    panel._update_filter_buttons()
    icon_mod, badge_mod = panel.btn_filter_check.image, panel.btn_filter_check.badge_text

    panel.filter_var.set("未修改")
    panel._update_filter_buttons()
    icon_unmod, badge_unmod = panel.btn_filter_check.image, panel.btn_filter_check.badge_text

    assert icon_mod != icon_unmod
    assert badge_mod != badge_unmod
    assert badge_mod and badge_unmod

    # Row status icon selection distinguishes excluded vs edited
    assert panel._get_row_status_icon({"is_excluded": True}) == "ico_row_excl"
    assert panel._get_row_status_icon({"is_manual_edited": True}) == "ico_row_edit"
    assert panel._get_row_status_icon({"is_excluded": True}) != panel._get_row_status_icon({"is_manual_edited": True})
