import ast
import os
import queue
import threading
import time
import tkinter as tk
import wave
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import parselmouth
import pytest

from modules.gui.tree import ProjectTreePanel
from modules.gui.tree.tree_export_mixin import (
    ProjectExportCancelled,
    ProjectExportSnapshot,
    ProjectExportWarning,
    SpeakerExportSnapshot,
)


def _write_synthetic_voiced_wav(path: Path, duration_sec: float = 1.5, sr: int = 16000, f0_start: float = 180.0, f0_end: float = 240.0):
    """Write a synthetic voiced 16-bit mono WAV clip with a smooth F0 contour."""
    n_samples = int(duration_sec * sr)
    t = np.linspace(0.0, duration_sec, n_samples, endpoint=False)
    # Linear chirp F0 with harmonics so Praat pitch tracking reliably detects voicing
    f0_t = f0_start + (f0_end - f0_start) * (t / duration_sec)
    phase = 2.0 * np.pi * np.cumsum(f0_t) / sr
    signal = (
        0.55 * np.sin(phase)
        + 0.25 * np.sin(2.0 * phase)
        + 0.12 * np.sin(3.0 * phase)
    )
    # Apply gentle fade-in/out and leave 0.1s silence at edges
    env = np.ones(n_samples, dtype=np.float64)
    edge = int(0.05 * sr)
    if edge > 0 and 2 * edge < n_samples:
        env[:edge] = np.linspace(0.0, 1.0, edge)
        env[-edge:] = np.linspace(1.0, 0.0, edge)
    pcm = np.clip(signal * env * 28000.0, -32767, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _make_loaded_item(
    label: str,
    group: str,
    wav_path: str,
    f0_base: float = 180.0,
    f0_step: float = 10.0,
    duration: float = 0.6,
    loaded: bool = True,
):
    start = 0.05
    end = max(start + 0.1, duration - 0.05)
    item = {
        "label": label,
        "group": group,
        "path": wav_path,
        "snd": None,
        "start": start,
        "end": end,
        "inner_splits": [],
        "chars_bounds": [[start, end]],
        "is_excluded": False,
    }
    if loaded:
        xs = np.linspace(0.01, duration - 0.01, 50)
        freqs = np.linspace(f0_base, f0_base + f0_step, 50)
        item["snd"] = parselmouth.Sound(wav_path) if os.path.exists(wav_path) else True
        item["pitch_data"] = {"xs": xs, "freqs": freqs}
        item["pitch_ceiling"] = 500.0
    return item


class _DummyVar:
    def __init__(self, value):
        self._val = value

    def get(self):
        return self._val


class _DummyTabView:
    def __init__(self, value="多条独立音频"):
        self._val = value

    def get(self):
        return self._val


class _DummyRoot:
    """Minimal synchronous-pollable Tk-like scheduler for unit tests without needing Xvfb."""

    def __init__(self):
        self._callbacks = []
        self._counter = 0

    def after(self, delay_ms, fn):
        self._counter += 1
        cid = f"after#{self._counter}"
        self._callbacks.append((cid, time.monotonic() + delay_ms / 1000.0, fn))
        return cid

    def after_cancel(self, cid):
        self._callbacks = [c for c in self._callbacks if c[0] != cid]

    def pump_until(self, predicate, timeout=15.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return True
            now = time.monotonic()
            ready = [c for c in self._callbacks if c[1] <= now]
            self._callbacks = [c for c in self._callbacks if c[1] > now]
            for _, _, fn in ready:
                fn()
            time.sleep(0.005)
        return predicate()


def _build_panel(speakers, root=None, tab_mode="多条独立音频", num_rule="per_group"):
    panel = ProjectTreePanel.__new__(ProjectTreePanel)
    panel.parent = root if root is not None else _DummyRoot()
    panel.app = SimpleNamespace(
        long_sound=None,
        pending_long_snd=None,
        tabview=_DummyTabView(tab_mode),
        last_params={"show_f3": False},
        speaker_manager=SimpleNamespace(get_active_speaker=lambda: speakers[0]),
    )
    panel.num_rule_var = _DummyVar(num_rule)
    panel.app_state_params = {
        "pts": 5,
        "min_f0": 75.0,
        "max_f0": 500.0,
        "voicing": 0.45,
        "octave": 0.01,
        "octave_jump": 0.35,
        "smooth": 0.0,
        "formant_sample_strategy": "整段11点",
    }
    panel.f0_bounds_method = "p5_p95_iqr"
    panel.items = speakers[0].items
    panel._get_all_items_by_group = lambda: panel._get_items_by_group_for_dict(panel.items)
    # Disable actual CTkToplevel creation in pure-logic tests unless testing with real Tk
    if isinstance(panel.parent, _DummyRoot):
        panel._create_project_export_progress_dialog = lambda title, status_text, cancel_event: None
    return panel


# ---------------------------------------------------------------------------
# 1. Static AST invariants: zero self.items swaps & zero matplotlib.pyplot
# ---------------------------------------------------------------------------
def test_tree_export_mixin_has_no_pyplot_and_no_self_items_swaps():
    mixin_path = Path(__file__).resolve().parent.parent / "modules" / "gui" / "tree" / "tree_export_mixin.py"
    source = mixin_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "matplotlib.pyplot", "matplotlib.pyplot must not be imported"
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "matplotlib.pyplot", "matplotlib.pyplot must not be imported"
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Attribute)
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "self"
                    and target.attr == "items"
                ):
                    pytest.fail(f"Found forbidden self.items assignment at line {node.lineno}")


# ---------------------------------------------------------------------------
# 2. Off-main-thread execution & self.items immutability across modes/formats
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["single", "separate", "integrated"])
@pytest.mark.parametrize("fmt", ["txt", "xlsx", "line_chart", "kde", "collection"])
def test_async_export_runs_on_daemon_worker_and_preserves_self_items(tmp_path, mode, fmt):
    wav1 = tmp_path / "s1_a.wav"
    wav2 = tmp_path / "s2_a.wav"
    _write_synthetic_voiced_wav(wav1, duration_sec=0.5, f0_start=180.0, f0_end=220.0)
    _write_synthetic_voiced_wav(wav2, duration_sec=0.5, f0_start=150.0, f0_end=190.0)

    s1_items = {
        "i1": _make_loaded_item("妈1", "阴平", str(wav1), f0_base=180.0, f0_step=20.0, duration=0.5),
        "i2": _make_loaded_item("妈2", "阴平", str(wav1), f0_base=190.0, f0_step=25.0, duration=0.5),
    }
    s2_items = {
        "j1": _make_loaded_item("麻1", "阴平", str(wav2), f0_base=140.0, f0_step=15.0, duration=0.5),
        "j2": _make_loaded_item("麻2", "阴平", str(wav2), f0_base=145.0, f0_step=18.0, duration=0.5),
    }
    sp1 = SimpleNamespace(id="sp1", name="SP1", items=s1_items, long_sound=None)
    sp2 = SimpleNamespace(id="sp2", name="SP2", items=s2_items, long_sound=None)
    speakers = [sp1] if mode == "single" else [sp1, sp2]

    root = _DummyRoot()
    panel = _build_panel(speakers, root=root)
    orig_items_ref = panel.items
    orig_items_keys = list(panel.items.keys())

    worker_threads_seen = []
    orig_ensure = panel._ensure_item_loaded

    def _spy_ensure(item):
        worker_threads_seen.append((threading.current_thread(), threading.current_thread().daemon))
        # Verify self.items was NEVER swapped even when processing sp2
        assert panel.items is orig_items_ref
        return orig_ensure(item)

    panel._ensure_item_loaded = _spy_ensure

    snapshot = panel._capture_project_export_snapshot(
        mode=mode,
        tree_structure=panel._get_items_by_group_for_dict(sp1.items) if mode == "single" else None,
        all_speakers=speakers,
    )

    if mode == "separate":
        out_target = str(tmp_path / f"out_{mode}_{fmt}")
        os.makedirs(out_target, exist_ok=True)
    else:
        ext_map = {
            "txt": ".txt",
            "xlsx": ".xlsx",
            "line_chart": ".png",
            "kde": ".png",
            "collection": ".Collection",
        }
        out_target = str(tmp_path / f"out_{mode}_{fmt}{ext_map[fmt]}")

    done_events = []

    with (
        patch("modules.gui.tree.tree_export_mixin.messagebox.showinfo", side_effect=lambda *a, **kw: done_events.append(("info", threading.current_thread(), a))),
        patch("modules.gui.tree.tree_export_mixin.messagebox.showwarning", side_effect=lambda *a, **kw: done_events.append(("warn", threading.current_thread(), a))),
        patch("modules.gui.tree.tree_export_mixin.messagebox.showerror", side_effect=lambda *a, **kw: done_events.append(("error", threading.current_thread(), a))),
    ):
        kde_params = (
            {
                "bw_method": 0.15,
                "f0_mode": "manual",
                "percentile_low": 5.0,
                "percentile_high": 95.0,
                "manual_min": 80.0,
                "manual_max": 350.0,
            }
            if fmt == "kde"
            else None
        )
        def _wrapped_task(cancel_event, progress_cb):
            def _spy_progress(p, m=None):
                worker_threads_seen.append((threading.current_thread(), threading.current_thread().daemon))
                assert panel.items is orig_items_ref
                return progress_cb(p, m)

            return panel._run_project_export_job(
                snapshot=snapshot,
                format_mode=fmt,
                mode=mode,
                out_path=out_target,
                inc_chart=False,
                kde_params=kde_params,
                cancel_event=cancel_event,
                progress_callback=_spy_progress,
            )

        started = panel._start_async_project_export(
            _wrapped_task,
            title=f"test-{mode}-{fmt}",
        )
        assert started is True
        assert root.pump_until(lambda: len(done_events) > 0, timeout=20.0)

    assert len(done_events) == 1
    kind, cb_thread, _ = done_events[0]
    assert kind == "info", f"Unexpected completion event: {done_events[0]}"
    assert cb_thread is threading.main_thread()

    assert worker_threads_seen, "Worker never invoked _ensure_item_loaded"
    for thr, is_daemon in worker_threads_seen:
        assert thr is not threading.main_thread()
        assert is_daemon is True

    assert panel.items is orig_items_ref
    assert list(panel.items.keys()) == orig_items_keys
    assert not panel._is_project_export_running()

    if mode == "separate":
        written = list(Path(out_target).iterdir())
        assert len(written) == 2
        assert all(p.stat().st_size > 0 for p in written)
    else:
        assert Path(out_target).exists()
        assert Path(out_target).stat().st_size > 0


# ---------------------------------------------------------------------------
# 3. Thread-safe matplotlib OO rendering in _draw_line_chart & _draw_kde_heatmap
# ---------------------------------------------------------------------------
def test_draw_line_chart_and_kde_heatmap_on_worker_thread_without_pyplot(tmp_path):
    sp = SimpleNamespace(name="SP1", items={}, long_sound=None)
    panel = _build_panel([sp])

    line_png = tmp_path / "line_worker.png"
    kde_png = tmp_path / "kde_worker.png"
    errors = []

    def _worker():
        try:
            panel._draw_line_chart(
                data={"阴平": [3.0, 3.2, 3.5, 3.8, 4.0], "阳平": [2.0, 2.5, 3.0, 3.6, 4.2]},
                max_syls=1,
                out_file=str(line_png),
                num_points=5,
            )
            group_norm_points = {
                "阴平": (
                    np.linspace(0.0, 1.0, 60).tolist() * 2,
                    np.concatenate([np.linspace(2.5, 4.0, 60), np.linspace(2.7, 4.2, 60)]).tolist(),
                )
            }
            panel._draw_kde_heatmap(
                group_norm_points=group_norm_points,
                max_syls=1,
                out_file=str(kde_png),
                bw_method=0.15,
            )
        except Exception as exc:
            errors.append(exc)

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join(timeout=15.0)

    assert not t.is_alive()
    assert not errors, f"Worker rendering failed: {errors}"
    assert line_png.exists() and line_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert kde_png.exists() and kde_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


# ---------------------------------------------------------------------------
# 4. Cooperative cancellation: aborts promptly, cleans up partial files
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("fmt,ext", [("txt", ".txt"), ("xlsx", ".xlsx"), ("collection", ".Collection")])
def test_cooperative_cancellation_aborts_before_item_7_and_leaves_no_partial_file(tmp_path, fmt, ext):
    wav = tmp_path / "clip.wav"
    _write_synthetic_voiced_wav(wav, duration_sec=0.3)

    items = {
        f"item_{i}": _make_loaded_item(f"词{i}", "G1", str(wav), f0_base=180.0 + i * 0.2, duration=0.3)
        for i in range(100)
    }
    sp = SimpleNamespace(id="sp1", name="SP1", items=items, long_sound=None)
    root = _DummyRoot()
    panel = _build_panel([sp], root=root)
    orig_items_ref = panel.items

    processed_count = 0
    cancel_event_holder = []

    def _counting_ensure(item):
        nonlocal processed_count
        processed_count += 1
        if processed_count >= 5 and cancel_event_holder:
            cancel_event_holder[0].set()

    panel._ensure_item_loaded = _counting_ensure
    snapshot = panel._capture_project_export_snapshot(
        mode="single",
        tree_structure=panel._get_items_by_group_for_dict(sp.items),
        all_speakers=[sp],
    )
    out_file = tmp_path / f"cancelled_export{ext}"
    popups = []

    def _worker(cancel_event, progress_cb):
        cancel_event_holder.append(cancel_event)

        def _counting_progress(p, m=None):
            nonlocal processed_count
            if fmt == "txt":
                processed_count += 1
                if processed_count >= 5:
                    cancel_event.set()
            return progress_cb(p, m)

        return panel._run_project_export_job(
            snapshot=snapshot,
            format_mode=fmt,
            mode="single",
            out_path=str(out_file),
            inc_chart=False,
            cancel_event=cancel_event,
            progress_callback=_counting_progress,
        )

    with (
        patch("modules.gui.tree.tree_export_mixin.messagebox.showinfo", side_effect=lambda *a, **kw: popups.append(("info", a))),
        patch("modules.gui.tree.tree_export_mixin.messagebox.showwarning", side_effect=lambda *a, **kw: popups.append(("warn", a))),
        patch("modules.gui.tree.tree_export_mixin.messagebox.showerror", side_effect=lambda *a, **kw: popups.append(("error", a))),
    ):
        assert panel._start_async_project_export(_worker, title="cancel-test") is True
        assert root.pump_until(lambda: not panel._is_project_export_running(), timeout=15.0)

    assert processed_count < 7, f"Expected cancellation before item 7, got {processed_count}"
    assert panel.items is orig_items_ref
    assert not out_file.exists(), f"Partial output file should not exist: {out_file}"
    leftover_tmp = [p for p in tmp_path.iterdir() if ".tmp" in p.name]
    assert not leftover_tmp, f"Leftover temp files found: {leftover_tmp}"
    # Cancellation should NOT show error/success popup
    assert popups == []


# ---------------------------------------------------------------------------
# 5. Overlap guard rejects concurrent export requests
# ---------------------------------------------------------------------------
def test_overlap_guard_rejects_second_export_while_active():
    sp = SimpleNamespace(name="SP1", items={"i1": _make_loaded_item("妈", "G1", "x.wav")}, long_sound=None)
    root = _DummyRoot()
    panel = _build_panel([sp], root=root)

    gate = threading.Event()
    started_event = threading.Event()
    warnings = []
    infos = []

    def _slow_worker(cancel_event, progress_cb):
        started_event.set()
        gate.wait(timeout=5.0)
        return "done"

    with (
        patch("modules.gui.tree.tree_export_mixin.messagebox.showwarning", side_effect=lambda *a, **kw: warnings.append(a)),
        patch("modules.gui.tree.tree_export_mixin.messagebox.showinfo", side_effect=lambda *a, **kw: infos.append(a)),
    ):
        assert panel._start_async_project_export(_slow_worker, title="job1") is True
        assert started_event.wait(timeout=2.0)

        # Second export must be rejected while first is still running
        assert panel._start_async_project_export(lambda c, p: "second", title="job2") is False
        assert len(warnings) == 1
        assert "已有导出任务正在进行" in warnings[0][1]

        gate.set()
        assert root.pump_until(lambda: len(infos) == 1 and not panel._is_project_export_running(), timeout=5.0)

    assert len(infos) == 1


# ---------------------------------------------------------------------------
# 6. Error & warning routing to main thread via queue
# ---------------------------------------------------------------------------
def test_worker_error_and_warning_routed_to_main_thread():
    sp = SimpleNamespace(name="SP1", items={}, long_sound=None)
    root = _DummyRoot()
    panel = _build_panel([sp], root=root)

    events = []

    with (
        patch("modules.gui.tree.tree_export_mixin.messagebox.showerror", side_effect=lambda *a, **kw: events.append(("error", threading.current_thread(), a))),
        patch("modules.gui.tree.tree_export_mixin.messagebox.showwarning", side_effect=lambda *a, **kw: events.append(("warn", threading.current_thread(), a))),
    ):
        def _fail_worker(cancel_event, progress_cb):
            raise RuntimeError("simulated worker boom")

        panel._start_async_project_export(_fail_worker, title="err-job")
        assert root.pump_until(lambda: len(events) == 1, timeout=5.0)
        assert events[0][0] == "error"
        assert events[0][1] is threading.main_thread()
        assert "simulated worker boom" in events[0][2][1]

        def _warn_worker(cancel_event, progress_cb):
            raise ProjectExportWarning("没有有效数据可供绘图。")

        panel._start_async_project_export(_warn_worker, title="warn-job")
        assert root.pump_until(lambda: len(events) == 2, timeout=5.0)
        assert events[1][0] == "warn"
        assert events[1][1] is threading.main_thread()
        assert "没有有效数据可供绘图" in events[1][2][1]


# ---------------------------------------------------------------------------
# 7. Output parity: async worker snapshot vs synchronous baseline
# ---------------------------------------------------------------------------
def test_output_parity_txt_xlsx_and_praat_collection(tmp_path):
    wav1 = tmp_path / "p1.wav"
    wav2 = tmp_path / "p2.wav"
    _write_synthetic_voiced_wav(wav1, duration_sec=0.5, f0_start=170.0, f0_end=210.0)
    _write_synthetic_voiced_wav(wav2, duration_sec=0.5, f0_start=140.0, f0_end=195.0)

    sp1 = SimpleNamespace(
        id="sp1",
        name="SpeakerA",
        items={
            "a1": _make_loaded_item("高", "阴平", str(wav1), f0_base=170.0, f0_step=30.0, duration=0.5),
            "a2": _make_loaded_item("低", "去声", str(wav1), f0_base=210.0, f0_step=-40.0, duration=0.5),
        },
        long_sound=None,
    )
    sp2 = SimpleNamespace(
        id="sp2",
        name="SpeakerB",
        items={
            "b1": _make_loaded_item("高", "阴平", str(wav2), f0_base=140.0, f0_step=25.0, duration=0.5),
            "b2": _make_loaded_item("低", "去声", str(wav2), f0_base=185.0, f0_step=-35.0, duration=0.5),
        },
        long_sound=None,
    )
    panel = _build_panel([sp1, sp2])
    struct1 = panel._get_items_by_group_for_dict(sp1.items)

    # --- Single TXT parity ---
    sync_txt = tmp_path / "sync_single.txt"
    async_txt = tmp_path / "async_single.txt"
    panel._export_txt(str(sync_txt), tree_structure=struct1, items_dict=sp1.items)
    snap_single = panel._capture_project_export_snapshot(mode="single", tree_structure=struct1, all_speakers=[sp1])
    panel._run_project_export_job(snap_single, "txt", "single", str(async_txt))
    assert async_txt.read_text(encoding="utf-8") == sync_txt.read_text(encoding="utf-8")

    # --- Integrated XLSX parity (headers + T-value sheet) ---
    sync_xlsx = tmp_path / "sync_int.xlsx"
    async_xlsx = tmp_path / "async_int.xlsx"
    panel._export_integrated(str(sync_xlsx), "xlsx", False, [sp1, sp2])
    snap_int = panel._capture_project_export_snapshot(mode="integrated", all_speakers=[sp1, sp2])
    panel._run_project_export_job(snap_int, "xlsx", "integrated", str(async_xlsx), inc_chart=False)

    with zipfile.ZipFile(sync_xlsx, "r") as zf_s, zipfile.ZipFile(async_xlsx, "r") as zf_a:
        sheet_xmls_s = sorted(n for n in zf_s.namelist() if n.startswith("xl/worksheets/sheet") or n == "xl/workbook.xml" or n == "xl/sharedStrings.xml")
        sheet_xmls_a = sorted(n for n in zf_a.namelist() if n.startswith("xl/worksheets/sheet") or n == "xl/workbook.xml" or n == "xl/sharedStrings.xml")
        assert sheet_xmls_a == sheet_xmls_s
        for xml_name in sheet_xmls_s:
            assert zf_a.read(xml_name) == zf_s.read(xml_name), f"Mismatch in {xml_name}"

    # --- Single Praat .Collection parity ---
    sync_col = tmp_path / "sync.Collection"
    async_col = tmp_path / "async.Collection"
    panel._export_praat_collection(str(sync_col), tree_structure=struct1, speaker=sp1, items_dict=sp1.items)
    panel._run_project_export_job(snap_single, "collection", "single", str(async_col))
    col_sync = parselmouth.read(str(sync_col))
    col_async = parselmouth.read(str(async_col))
    assert col_async.class_name == col_sync.class_name == "Collection"
    assert async_col.read_bytes() == sync_col.read_bytes()


# ---------------------------------------------------------------------------
# 8. Headless Tk responsiveness benchmark: 100 unloaded 1.5s 16 kHz WAV clips
# ---------------------------------------------------------------------------
def test_headless_tk_responsiveness_100_unloaded_clips(tmp_path):
    """Verify Tk main loop stays responsive (< 50 ms max dispatch delay) during 100-clip async export."""
    root = tk.Tk()
    root.withdraw()
    try:
        # Generate 100 unloaded 1.5s 16 kHz synthetic voiced WAV clips
        base_wav = tmp_path / "template_1p5s.wav"
        _write_synthetic_voiced_wav(base_wav, duration_sec=1.5, sr=16000, f0_start=180.0, f0_end=230.0)
        base_bytes = base_wav.read_bytes()

        items = {}
        for idx in range(100):
            clip_path = tmp_path / f"clip_{idx:03d}.wav"
            clip_path.write_bytes(base_bytes)
            grp = f"G{idx % 4}"
            items[f"iid_{idx:03d}"] = _make_loaded_item(
                label=f"词{idx:03d}",
                group=grp,
                wav_path=str(clip_path),
                duration=1.5,
                loaded=False,
            )

        sp = SimpleNamespace(name="BenchSpeaker", items=items, long_sound=None)
        panel = _build_panel([sp], root=root)
        # Keep progress dialog lightweight/headless-safe without CTkToplevel grab issues
        panel._create_project_export_progress_dialog = lambda title, status_text, cancel_event: None

        snapshot = panel._capture_project_export_snapshot(
            mode="single",
            tree_structure=panel._get_items_by_group_for_dict(sp.items),
            all_speakers=[sp],
        )
        out_txt = tmp_path / "bench_100_clips.txt"

        heartbeat_delays_ms = []
        last_tick = [time.perf_counter()]
        finished = [False]
        unexpected_errors = []

        def _heartbeat():
            now = time.perf_counter()
            delta_ms = (now - last_tick[0]) * 1000.0
            heartbeat_delays_ms.append(delta_ms)
            last_tick[0] = now
            if not finished[0]:
                root.after(10, _heartbeat)

        def _on_info(*args, **kwargs):
            finished[0] = True
            root.quit()

        def _on_err(*args, **kwargs):
            unexpected_errors.append(args)
            finished[0] = True
            root.quit()

        with (
            patch("modules.gui.tree.tree_export_mixin.messagebox.showinfo", side_effect=_on_info),
            patch("modules.gui.tree.tree_export_mixin.messagebox.showerror", side_effect=_on_err),
            patch("modules.gui.tree.tree_export_mixin.messagebox.showwarning", side_effect=_on_err),
            patch("modules.gui.tree.tree_export_mixin.ctk.CTkToplevel", side_effect=RuntimeError("skip CTkToplevel in bare tk.Tk")),
        ):
            t0 = [0.0]
            started_flag = [False]

            def _begin_export():
                t0[0] = time.perf_counter()
                last_tick[0] = time.perf_counter()
                root.after(10, _heartbeat)
                started_flag[0] = panel._start_async_project_export(
                    lambda cancel_event, progress_cb: panel._run_project_export_job(
                        snapshot=snapshot,
                        format_mode="txt",
                        mode="single",
                        out_path=str(out_txt),
                        cancel_event=cancel_event,
                        progress_callback=progress_cb,
                    ),
                    title="bench-100",
                )

            root.after(20, _begin_export)
            # Safety timeout so test never hangs
            root.after(30000, root.quit)
            root.mainloop()
            elapsed_s = time.perf_counter() - t0[0]

        assert started_flag[0] is True

        assert not unexpected_errors, f"Unexpected export error/warning: {unexpected_errors}"
        assert finished[0], "100-clip async export did not finish within timeout"
        assert out_txt.exists() and out_txt.stat().st_size > 0
        lines = out_txt.read_text(encoding="utf-8").splitlines()
        # 4 group headers + 100 items * (1 label + 1 duration + 5 F0 points) = 704 lines
        assert len(lines) == 704, f"Expected 704 lines for 100 items, got {len(lines)}"
        assert len(heartbeat_delays_ms) >= 5, "Heartbeat did not fire enough times during export"

        # Subtract nominal 10ms timer interval to measure event-loop dispatch delay
        dispatch_delays_ms = [max(0.0, d - 10.0) for d in heartbeat_delays_ms]
        max_dispatch_delay_ms = max(dispatch_delays_ms)
        print(
            f"\n[Benchmark] 100 unloaded 1.5s clips exported in {elapsed_s:.2f}s | "
            f"heartbeats={len(heartbeat_delays_ms)} | max_dispatch_delay={max_dispatch_delay_ms:.2f}ms"
        )
        assert max_dispatch_delay_ms < 50.0, (
            f"Tk event loop dispatch delay exceeded 50ms: {max_dispatch_delay_ms:.2f}ms"
        )
    finally:
        try:
            root.destroy()
        except Exception:
            pass
