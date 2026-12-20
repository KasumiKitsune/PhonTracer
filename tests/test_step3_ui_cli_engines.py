# -*- coding: utf-8 -*-
"""
第三步 GUI / Toolkit / CLI 引擎切换与段落编辑器「智能精修字界」回归测试。

覆盖范围：
1. AST 静态扫描：确认所有新增/修改的 GUI 按钮、标签、下拉项、右键菜单、提示语零技术黑话。
2. 主程序参数映射与持久化：
   - 切分方式下拉映射（"智能声学（推荐）" <-> "auto" / "经典能量" <-> "classic"）；
   - `vad_engine` / `split_engine` 默认值向后兼容、发音人切换同步、缓存键隔离、worker 参数透传。
3. 段落编辑器 `VisualSplitter`：
   - `'edit'` 与 `'textgrid_import'` 模式下提供「智能精修字界」工具栏按钮与右键菜单项；
   - `'review'` 与 `'cut'` 模式保持完全不受影响；
   - 单段精修与全部多字段一键精修正确调用 `refine_segment_inner_splits(..., engine=self.split_engine)`，
     写入撤销栈并支持一键 Ctrl+Z 撤销 / Ctrl+Y 重做，温和提示结果。
4. Toolkit 工具箱 `AudioBatchTabMixin`：
   - Tab 2 拆分设置区提供 `切分方式` 下拉选择，正确透传 `engine` 至 `macroscopic_vad` 与 `split_engine` 至 `VisualSplitter`。
5. CLI (`apply_wordlist`, `apply_textgrid`, `tool_split`, `batch_textgrid_import`, `import_batch_and_export`, `set_params`)：
   - 向后兼容旧命令语法（默认 `"auto"`）；
   - 支持 `--vad-engine auto|tgrid_vad|classic` 与 `--split-engine auto|tgrid_seg|classic` 解析、校验与透传。
"""
from __future__ import annotations

import ast
import json
import shlex
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from cli import PhonTracerCLI
from modules.cli_app.speaker_ingest_mixin import parse_engine_cli_args


REPO_ROOT = Path(__file__).resolve().parents[1]

# 严禁在 GUI 按钮、标签、下拉项、弹窗或提示语中出现的技术黑话（不区分大小写）
FORBIDDEN_GUI_JARGON = (
    "tgrid",
    "vadnetv2",
    "acouseg",
    "segnet",
    "convnext",
    "bigru",
    "int8",
    ".tgnn",
    "viterbi",
    "dsp",
    "tg_bridge",
    "dll",
    "neural",
    "auto_split",
)

_SHARED_ROOT = None


def _get_shared_root():
    global _SHARED_ROOT
    import tkinter as tk
    import customtkinter as ctk

    if _SHARED_ROOT is None:
        _SHARED_ROOT = ctk.CTk()
        _SHARED_ROOT.withdraw()
    tk._default_root = _SHARED_ROOT
    return _SHARED_ROOT


def teardown_module(module):
    import tkinter as tk

    tk._default_root = None


def _write_two_syllable_wav(path: Path, sr: int = 16000) -> Path:
    dur = 1.6
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float64) / sr
    sig = np.zeros(n, dtype=np.float64)
    # 两段清晰音节（中间留静音谷底）
    m1 = (t >= 0.15) & (t <= 0.45)
    sig[m1] = 0.55 * np.sin(2.0 * np.pi * 180.0 * t[m1])
    m2 = (t >= 0.60) & (t <= 0.92)
    sig[m2] = 0.50 * np.sin(2.0 * np.pi * 150.0 * t[m2])
    m3 = (t >= 1.15) & (t <= 1.45)
    sig[m3] = 0.52 * np.sin(2.0 * np.pi * 200.0 * t[m3])

    pcm = np.clip(sig * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _make_sound_with_two_words(sr: int = 16000):
    import parselmouth

    dur = 2.0
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float64) / sr
    sig = np.zeros(n, dtype=np.float64)
    for s, e, f in ((0.15, 0.40, 170.0), (0.45, 0.72, 145.0), (1.10, 1.38, 190.0), (1.44, 1.72, 160.0)):
        m = (t >= s) & (t <= e)
        sig[m] = 0.5 * np.sin(2.0 * np.pi * f * t[m])
    return parselmouth.Sound(np.array([sig]), sampling_frequency=sr)


def _quote(path: Path) -> str:
    return shlex.quote(str(path).replace("\\", "/"))


def _extract_ui_string_literals(py_path: Path) -> list[tuple[int, str]]:
    """
    通过 AST 提取 GUI 控件构建、菜单项、弹窗提示及精修提示调用中的用户可见字符串字面量。
    """
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    ui_call_names = {
        "CTkLabel",
        "CTkOptionMenu",
        "CTkReleaseButton",
        "CTkButton",
        "CTkSwitch",
        "CTkCheckBox",
        "CTkRadioButton",
        "add_command",
        "_set_refine_notice",
        "showinfo",
        "showwarning",
        "showerror",
        "askyesno",
        "askyesnocancel",
        "ToolTip",
    }
    ui_kw_names = {"text", "label", "values", "title", "message"}
    extracted: list[tuple[int, str]] = []

    def _collect_strings(node, lineno):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            extracted.append((lineno, node.value))
        elif isinstance(node, (ast.List, ast.Tuple)):
            for elt in node.elts:
                _collect_strings(elt, lineno)
        elif isinstance(node, ast.JoinedStr):
            for v in node.values:
                if isinstance(v, ast.Constant) and isinstance(v.value, str):
                    extracted.append((lineno, v.value))

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func_name = ""
        if isinstance(node.func, ast.Name):
            func_name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            func_name = node.func.attr

        if func_name not in ui_call_names:
            continue

        if func_name in {"showinfo", "showwarning", "showerror", "askyesno", "askyesnocancel", "_set_refine_notice"}:
            for arg in node.args:
                _collect_strings(arg, node.lineno)
        elif func_name == "ToolTip" and len(node.args) >= 2:
            _collect_strings(node.args[1], node.lineno)

        for kw in node.keywords:
            if kw.arg in ui_kw_names:
                _collect_strings(kw.value, node.lineno)

    return extracted


def test_gui_ast_zero_technical_jargon():
    """AST 静态扫描确认 GUI/Toolkit 用户可见文本零黑话。"""
    gui_files = [
        REPO_ROOT / "modules" / "gui" / "app_core" / "layout_mixin.py",
        REPO_ROOT / "modules" / "gui" / "app_core" / "speaker_param_mixin.py",
        REPO_ROOT / "modules" / "gui" / "app_core" / "batch_workflow_mixin.py",
        REPO_ROOT / "modules" / "gui" / "splitter" / "splitter_window.py",
        REPO_ROOT / "modules" / "toolkit_ui" / "tab_audio_batch_mixin.py",
    ]

    hits = []
    for path in gui_files:
        for lineno, text in _extract_ui_string_literals(path):
            lowered = text.lower()
            for term in FORBIDDEN_GUI_JARGON:
                if term in lowered:
                    hits.append(f"{path.name}:{lineno}: '{term}' in {text!r}")

    assert not hits, "发现禁止出现的 GUI 技术黑话:\n" + "\n".join(hits)

    # 同时确认必需的友好中文文案存在
    layout_texts = [t for _, t in _extract_ui_string_literals(gui_files[0])]
    splitter_texts = [t for _, t in _extract_ui_string_literals(gui_files[3])]
    toolkit_texts = [t for _, t in _extract_ui_string_literals(gui_files[4])]

    assert any("切分方式" in t for t in layout_texts)
    assert "智能声学（推荐）" in layout_texts
    assert "经典能量" in layout_texts
    assert "智能精修字界" in splitter_texts
    assert any("已精修" in t for t in splitter_texts)
    assert "切分方式" in toolkit_texts
    assert "智能声学（推荐）" in toolkit_texts
    assert "经典能量" in toolkit_texts


def test_speaker_param_mixin_split_engine_mapping_and_cache_key():
    from modules.gui.app_core.speaker_param_mixin import AppSpeakerParamMixin

    class _DummyVar:
        def __init__(self, v):
            self._v = v

        def get(self):
            return self._v

    class _DummyOption:
        def __init__(self):
            self.value = None

        def set(self, v):
            self.value = v

    class _DummyHost(AppSpeakerParamMixin):
        def __init__(self):
            self.last_params = {
                "pts": 11,
                "db": 60.0,
                "skip_front": 0.0,
                "pitch_floor": 75,
                "pitch_ceiling": 600,
                "voicing_threshold": 0.25,
                "analysis_mode": "f0",
            }
            self.switch_trim_silence = _DummyVar(True)
            self.option_split_engine = _DummyOption()
            self.modified_count = 0

        def mark_modified(self):
            self.modified_count += 1

    host = _DummyHost()
    # 默认缺省旧工程向后兼容 -> auto
    params = host._build_worker_params()
    assert params["vad_engine"] == "auto"
    assert params["split_engine"] == "auto"
    assert host._split_engine_value_to_label(None) == "智能声学（推荐）"
    assert host._split_engine_value_to_label("tgrid_seg") == "智能声学（推荐）"
    assert host._split_engine_value_to_label("classic") == "经典能量"

    key_auto = host._make_audio_cache_key("sample.wav", {"split_engine": "auto"})
    key_classic = host._make_audio_cache_key("sample.wav", {"split_engine": "classic"})
    assert key_auto != key_classic

    host.on_split_engine_change("经典能量")
    assert host.last_params["vad_engine"] == "classic"
    assert host.last_params["split_engine"] == "classic"
    assert host.modified_count == 1
    assert host._build_worker_params()["split_engine"] == "classic"

    host.on_split_engine_change("智能声学（推荐）")
    assert host.last_params["vad_engine"] == "auto"
    assert host.last_params["split_engine"] == "auto"
    assert host.modified_count == 2


def test_visual_splitter_refine_buttons_modes_and_undo_redo():
    from modules.gui.splitter.splitter_window import VisualSplitter

    root = _get_shared_root()
    snd = _make_sound_with_two_words()

    # 1. 'edit' 模式应包含「智能精修字界」按钮与结果提示，且支持单段/全部精修和一键撤销重做
    existing = [
        {"id": "w1", "label": "发展", "start": 0.12, "end": 0.75, "inner_splits": [0.435]},
        {"id": "w2", "label": "大", "start": 0.80, "end": 1.00, "inner_splits": []},
        {"id": "w3", "label": "北京", "start": 1.08, "end": 1.75, "inner_splits": [1.415]},
    ]
    vs_edit = VisualSplitter(
        root,
        snd,
        {},
        callback=lambda *a, **kw: None,
        existing_items=existing,
        split_engine="classic",
    )
    vs_edit.withdraw()
    try:
        assert vs_edit.mode == "edit"
        assert vs_edit.split_engine == "classic"
        assert hasattr(vs_edit, "btn_refine_splits")
        assert vs_edit.btn_refine_splits.cget("text") == "智能精修字界"

        calls = []

        def fake_refine(sound, s, e, label, *, engine="auto"):
            calls.append((s, e, label, engine))
            mid = round((s + e) / 2.0 + 0.03, 4)
            return {
                "chars_bounds": [[s, mid], [mid, e]],
                "inner_splits": [mid],
                "confidence": 0.92,
                "used_neural": False,
            }

        with patch("modules.audio_core.refine_segment_inner_splits", side_effect=fake_refine):
            # 单段右键精修
            ok = vs_edit.refine_segment_inner_splits_with_undo(0)
            assert ok is True
            assert len(calls) == 1
            assert calls[0][2] == "发展"
            assert calls[0][3] == "classic"
            refined_0 = vs_edit.segments[0]["inner_splits"][0]
            assert refined_0 != pytest.approx(0.435)
            assert vs_edit.segments[0]["_user_modified"] is True
            assert "已精修 1 个词条的单字边界" in vs_edit.lbl_refine_notice.cget("text")

            # Ctrl+Z 撤销回到原蓝线
            vs_edit.undo()
            assert vs_edit.segments[0]["inner_splits"][0] == pytest.approx(0.435)

            # Ctrl+Y 重做恢复精修结果
            vs_edit.redo()
            assert vs_edit.segments[0]["inner_splits"][0] == pytest.approx(refined_0)

            # 工具栏一键精修全部多字段（w1 与 w3，跳过单字 w2）
            calls.clear()
            count = vs_edit.refine_all_inner_splits_with_undo()
            assert count == 2
            assert [c[2] for c in calls] == ["发展", "北京"]
            assert "已精修 2 个词条的单字边界" in vs_edit.lbl_refine_notice.cget("text")

            # 一键撤销整个批量精修
            vs_edit.undo()
            assert vs_edit.segments[2]["inner_splits"][0] == pytest.approx(1.415)
    finally:
        vs_edit.destroy()

    # 2. 'review' 与 'cut' 模式不受影响（不创建精修按钮）
    vs_review = VisualSplitter(root, snd, {}, callback=lambda *a, **kw: None, vad_segments=[(0.15, 0.72)])
    vs_review.withdraw()
    try:
        assert vs_review.mode == "review"
        assert not hasattr(vs_review, "btn_refine_splits")
    finally:
        vs_review.destroy()

    vs_cut = VisualSplitter(root, snd, {}, callback=lambda *a, **kw: None)
    vs_cut.withdraw()
    try:
        assert vs_cut.mode == "cut"
        assert not hasattr(vs_cut, "btn_refine_splits")
    finally:
        vs_cut.destroy()


def test_visual_splitter_textgrid_import_mode_refine_and_undo():
    from modules.core.textgrid_codec import load_textgrid_document
    from modules.gui.splitter.splitter_window import VisualSplitter

    root = _get_shared_root()
    snd = _make_sound_with_two_words()

    tg_text = (
        'File type = "ooTextFile"\n'
        'Object class = "TextGrid"\n\n'
        "xmin = 0\n"
        "xmax = 2.0\n"
        "tiers? <exists>\n"
        "size = 1\n"
        "item []:\n"
        "    item [1]:\n"
        '        class = "IntervalTier"\n'
        '        name = "words"\n'
        "        xmin = 0\n"
        "        xmax = 2.0\n"
        "        intervals: size = 2\n"
        "        intervals [1]:\n"
        "            xmin = 0.12\n"
        "            xmax = 0.75\n"
        '            text = "人民"\n'
        "        intervals [2]:\n"
        "            xmin = 1.08\n"
        "            xmax = 1.75\n"
        '            text = "社会"\n'
    )
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".TextGrid", encoding="utf-8", delete=False) as tf:
        tf.write(tg_text)
        tg_path = Path(tf.name)

    try:
        doc = load_textgrid_document(str(tg_path), audio_duration=2.0)
        vs_tg = VisualSplitter(
            root,
            snd,
            {},
            callback=lambda *a, **kw: None,
            textgrid_doc=doc,
            mode="textgrid_import",
            split_engine="auto",
        )
        vs_tg.withdraw()
        try:
            assert vs_tg.mode == "textgrid_import"
            assert hasattr(vs_tg, "btn_refine_splits")
            orig_split_0 = vs_tg.segments[0]["inner_splits"][0]
            orig_split_1 = vs_tg.segments[1]["inner_splits"][0]

            # 走真实 refine_segment_inner_splits（当底层引擎就绪时可验证真实端到端行为）
            count = vs_tg.refine_all_inner_splits_with_undo()
            assert count == 2
            assert "已精修 2 个词条的单字边界" in vs_tg.lbl_refine_notice.cget("text")
            assert len(vs_tg.undo_stack) == 1

            # 确认 build_confirmed_textgrid_segments 输出一致的 chars_bounds / inner_splits
            confirmed = vs_tg.build_confirmed_textgrid_segments()
            assert len(confirmed) == 2
            assert confirmed[0]["inner_splits"] == vs_tg.segments[0]["inner_splits"]
            assert len(confirmed[0]["chars_bounds"]) == 2

            # Ctrl+Z 撤销恢复原蓝线
            vs_tg.undo()
            assert vs_tg.segments[0]["inner_splits"][0] == pytest.approx(orig_split_0)
            assert vs_tg.segments[1]["inner_splits"][0] == pytest.approx(orig_split_1)
        finally:
            vs_tg.destroy()
    finally:
        tg_path.unlink(missing_ok=True)


def test_toolkit_audio_batch_mixin_engine_forwarding(tmp_path):
    from modules.toolkit_ui.tab_audio_batch_mixin import AudioBatchTabMixin

    wav_path = _write_two_syllable_wav(tmp_path / "long_tk.wav")
    out_dir = tmp_path / "split_out"
    out_dir.mkdir()

    class _FakeVar:
        def __init__(self, val):
            self._val = val

        def get(self):
            return self._val

    class _FakeTextbox:
        def __init__(self, txt):
            self._txt = txt

        def get(self, *_a):
            return self._txt

    class _FakeToolkit(AudioBatchTabMixin):
        def __init__(self):
            self.split_source = str(wav_path)
            self.custom_segments = None
            self.wordlist = ["甲乙", "丙丁"]
            self.split_wordlist_document = None
            self.split_wordlist_text_snapshot = ""
            self.var_split_engine_label = _FakeVar("经典能量")
            self.var_trim = _FakeVar(True)
            self.var_buffer = _FakeVar("0.05")
            self.txt_wordlist = _FakeTextbox("甲乙\n丙丁\n")
            self.lbl_wordlist_status = type("Lbl", (), {"configure": lambda *a, **kw: None})()

        def set_loading(self, *a, **kw):
            pass

        def update_progress(self, *a, **kw):
            pass

        def after(self, _ms, fn):
            fn()

    tk_host = _FakeToolkit()
    assert tk_host._get_split_engine() == "classic"
    tk_host.var_split_engine_label = _FakeVar("智能声学（推荐）")
    assert tk_host._get_split_engine() == "auto"

    tk_host.var_split_engine_label = _FakeVar("经典能量")
    vad_engines_seen = []

    def spy_vad(snd, *args, **kwargs):
        vad_engines_seen.append(kwargs.get("engine"))
        return [[0.15, 0.45], [0.60, 0.92]]

    with patch("modules.toolkit_ui.tab_audio_batch_mixin.start_safe_thread", side_effect=lambda fn: fn()), \
         patch("modules.toolkit_ui.tab_audio_batch_mixin.macroscopic_vad", side_effect=spy_vad), \
         patch("modules.toolkit_ui.tab_audio_batch_mixin.messagebox.showinfo"):
        tk_host.match_segments_to_wordlist()

    assert vad_engines_seen == ["classic"]


def test_cli_engine_option_parsing_and_forwarding(tmp_path):
    # 1. parse_engine_cli_args 各种形式
    rem, vad_e, split_e = parse_engine_cli_args([
        "words.txt", "--vad-engine", "tgrid_vad", "--split-engine=classic", "fuzzy"
    ])
    assert rem == ["words.txt", "fuzzy"]
    assert vad_e == "tgrid_vad"
    assert split_e == "classic"

    with pytest.raises(ValueError):
        parse_engine_cli_args(["words.txt", "--vad-engine", "invalid_algo"])
    with pytest.raises(ValueError):
        parse_engine_cli_args(["words.txt", "--split-engine=bad_seg"])

    # 2. set_params & apply_wordlist & tool_split 真实 CLI 会话验证
    wav_path = _write_two_syllable_wav(tmp_path / "long_cli.wav")
    wl_path = tmp_path / "wl.txt"
    wl_path.write_text("发展\n北京\n上海\n", encoding="utf-8")
    out_dir = tmp_path / "cli_split_out"

    cli = PhonTracerCLI(workspace_dir=str(tmp_path / "ws"), quiet=True, json_mode=True)
    try:
        # 向后兼容默认值为 "auto"
        assert cli.params["vad_engine"] == "auto"
        assert cli.params["split_engine"] == "auto"

        # set_params 校验与设置
        cli.onecmd("set_params vad_engine=classic split_engine=tgrid_seg")
        assert cli.params["vad_engine"] == "classic"
        assert cli.params["split_engine"] == "tgrid_seg"

        cli.onecmd("set_params vad_engine=bad_val")
        assert cli._last_emit_success is False
        assert cli.params["vad_engine"] == "classic"

        # 恢复默认 auto
        cli.onecmd("set_params vad_engine=auto split_engine=auto")

        # load_long + apply_wordlist 透传 --vad-engine / --split-engine
        cli.onecmd(f"load_long {_quote(wav_path)}")
        assert cli._last_emit_success is True

        captured_vad_engines = []
        captured_split_engines = []
        from modules import audio_core as real_audio_core

        def spy_vad(*args, **kwargs):
            captured_vad_engines.append(kwargs.get("engine"))
            return real_audio_core.macroscopic_vad(*args, **kwargs)

        def spy_chars_bounds(*args, **kwargs):
            # 第 6 个位置参数为 params dict
            if len(args) >= 6 and isinstance(args[5], dict):
                captured_split_engines.append(args[5].get("split_engine"))
            return real_audio_core.auto_split_to_chars_bounds(*args, **kwargs)

        with patch("modules.cli_app.speaker_ingest_mixin.macroscopic_vad", side_effect=spy_vad), \
             patch("modules.cli_app.speaker_ingest_mixin.auto_split_to_chars_bounds", side_effect=spy_chars_bounds):
            cli.onecmd(f"apply_wordlist {_quote(wl_path)} --vad-engine classic --split-engine tgrid_seg")
        assert cli._last_emit_success is True
        assert captured_vad_engines == ["classic"]
        assert captured_split_engines and all(e == "tgrid_seg" for e in captured_split_engines)

        # 不传参数时向后兼容，走 speaker params ("auto")
        captured_vad_engines.clear()
        with patch("modules.cli_app.speaker_ingest_mixin.macroscopic_vad", side_effect=spy_vad):
            cli.onecmd(f"apply_wordlist {_quote(wl_path)}")
        assert cli._last_emit_success is True
        assert captured_vad_engines == ["auto"]

        # tool_split 支持 --vad-engine 并输出到 JSON
        tool_vad_engines = []

        def spy_tool_vad(*args, **kwargs):
            tool_vad_engines.append(kwargs.get("engine"))
            return real_audio_core.macroscopic_vad(*args, **kwargs)

        with patch("modules.cli_app.toolkit_script_mixin.macroscopic_vad", side_effect=spy_tool_vad):
            cli.onecmd(f"tool_split {_quote(wav_path)} {_quote(wl_path)} {_quote(out_dir)} --vad-engine tgrid_vad")
        assert cli._last_emit_success is True
        assert tool_vad_engines and all(e == "tgrid_vad" for e in tool_vad_engines)
        assert cli._last_emit_payload["vad_engine"] == "tgrid_vad"

        # batch 模式 apply_wordlist 与 batch_textgrid_import / import_batch_and_export 透传
        batch_dir = tmp_path / "batch_audio"
        batch_dir.mkdir()
        w1 = _write_two_syllable_wav(batch_dir / "01_发展.wav")
        w2 = _write_two_syllable_wav(batch_dir / "02_北京.wav")
        cli.onecmd(f"load_batch {_quote(w1)} {_quote(w2)}")
        assert cli._last_emit_success is True

        batch_split_engines = []

        def spy_batch_worker(path, params, trim, word_lbl=None):
            batch_split_engines.append(params.get("split_engine"))
            return real_audio_core.batch_process_worker(path, params, trim, word_lbl)

        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as thread_pool:
            with patch.object(cli, "_executor", thread_pool), \
                 patch("modules.cli_app.speaker_ingest_mixin.batch_process_worker", side_effect=spy_batch_worker), \
                 patch("modules.cli_app.speaker_ingest_mixin.auto_split_inner_word", side_effect=lambda *a, **kw: (batch_split_engines.append(kw.get("engine")), real_audio_core.auto_split_inner_word(*a, **kw))[1]), \
                 patch("modules.cli_app.speaker_ingest_mixin.auto_split_to_chars_bounds", side_effect=lambda *a, **kw: (batch_split_engines.append(kw.get("engine")), real_audio_core.auto_split_to_chars_bounds(*a, **kw))[1]):
                cli.onecmd(f"apply_wordlist {_quote(wl_path)} order --split-engine classic")
            assert cli._last_emit_success is True
            assert cli._last_emit_payload["matched"] == 2
            assert batch_split_engines and all(e == "classic" for e in batch_split_engines)

            # import_batch_and_export 支持 --vad-engine / --split-engine
            export_teproj = tmp_path / "exported_engines.teproj"
            iba_engines = []
            orig_tg_worker = real_audio_core.batch_process_worker_with_textgrid

            def spy_iba_worker(*args, **kwargs):
                iba_engines.append(args[2].get("split_engine"))
                return orig_tg_worker(*args, **kwargs)

            iba_dir = tmp_path / "iba_dir"
            iba_spk = iba_dir / "spkA"
            iba_spk.mkdir(parents=True)
            _write_two_syllable_wav(iba_spk / "01_发展.wav")
            (iba_spk / "01_发展.TextGrid").write_text(
                'File type = "ooTextFile"\nObject class = "TextGrid"\n\n'
                'xmin = 0\nxmax = 1.6\ntiers? <exists>\nsize = 1\nitem []:\n'
                '    item [1]:\n        class = "IntervalTier"\n        name = "words"\n'
                '        xmin = 0\n        xmax = 1.6\n        intervals: size = 1\n'
                '        intervals [1]:\n            xmin = 0.12\n            xmax = 0.95\n            text = "发展"\n',
                encoding="utf-8",
            )
            with patch.object(cli, "_executor", thread_pool), \
                 patch("modules.audio_core.batch_process_worker_with_textgrid", side_effect=spy_iba_worker):
                cli.onecmd(f"import_batch_and_export {_quote(iba_dir)} {_quote(export_teproj)} --vad-engine classic --split-engine tgrid_seg")
            assert cli._last_emit_success is True
            assert iba_engines == ["tgrid_seg"]
            assert export_teproj.exists()

            # batch_textgrid_import 支持 --vad-engine / --split-engine
            tg_dir = tmp_path / "batch_tg"
            tg_dir.mkdir()
            tg1 = tg_dir / "01_发展.TextGrid"
            tg1.write_text(
                'File type = "ooTextFile"\nObject class = "TextGrid"\n\n'
                'xmin = 0\nxmax = 1.6\ntiers? <exists>\nsize = 1\nitem []:\n'
                '    item [1]:\n        class = "IntervalTier"\n        name = "words"\n'
                '        xmin = 0\n        xmax = 1.6\n        intervals: size = 1\n'
                '        intervals [1]:\n            xmin = 0.12\n            xmax = 0.95\n            text = "发展"\n',
                encoding="utf-8",
            )
            tg_worker_engines = []

            def spy_tg_worker(*args, **kwargs):
                tg_worker_engines.append(args[2].get("split_engine"))
                return orig_tg_worker(*args, **kwargs)

            with patch.object(cli, "_executor", thread_pool), \
                 patch("modules.audio_core.batch_process_worker_with_textgrid", side_effect=spy_tg_worker):
                cli.onecmd(f"batch_textgrid_import {_quote(tg1)} --split-engine tgrid_seg")
            assert cli._last_emit_success is True
            assert tg_worker_engines == ["tgrid_seg"]
    finally:
        cli.do_exit("")


def test_batch_workflow_mixin_forwards_engines_to_vad_and_splitter():
    from modules.gui.app_core.batch_workflow_mixin import AppBatchWorkflowMixin

    snd = _make_sound_with_two_words()

    class _DummyRoot:
        def after(self, _ms, fn):
            fn()

    class _DummySpeakerMgr:
        active_speaker_id = "spk1"

    class _DummyWorkflowHost(AppBatchWorkflowMixin):
        def __init__(self):
            self.root = _DummyRoot()
            self.pending_long_snd = snd
            self.icons = {}
            self.items = {"i1": {"label": "发展", "snd": snd, "macro_start": 0.12, "macro_end": 0.75, "inner_splits": [0.435]}}
            self.last_params = {"vad_engine": "classic", "split_engine": "classic"}
            self.speaker_manager = _DummySpeakerMgr()
            self.tree_panel = type("TP", (), {"project_groups": [], "tree": None, "group_nodes": {}})()

        def _get_valid_macro_bounds(self, item):
            return (item["macro_start"], item["macro_end"])

        def _get_all_ordered_iids(self):
            return ["i1"]

        def start_loading(self, *_a):
            pass

        def stop_loading(self, *_a):
            pass

    host = _DummyWorkflowHost()
    splitter_calls = []

    with patch("modules.gui.app_core.batch_workflow_mixin.VisualSplitter", side_effect=lambda *a, **kw: splitter_calls.append(kw)):
        host.open_visual_splitter()
    assert len(splitter_calls) == 1
    assert splitter_calls[0]["split_engine"] == "classic"

    # 无现有词条时走 review + macroscopic_vad(engine=...)
    host.items = {}
    vad_engines = []
    splitter_calls.clear()
    with patch("modules.gui.app_core.batch_workflow_mixin.threading.Thread", side_effect=lambda target, daemon=True: type("T", (), {"start": lambda self: target()})()), \
         patch("modules.gui.app_core.batch_workflow_mixin.macroscopic_vad", side_effect=lambda s, **kw: (vad_engines.append(kw.get("engine")), [[0.15, 0.72]])[1]), \
         patch("modules.gui.app_core.batch_workflow_mixin.VisualSplitter", side_effect=lambda *a, **kw: splitter_calls.append(kw)):
        host.open_visual_splitter()
    assert vad_engines == ["classic"]
    assert splitter_calls[0]["split_engine"] == "classic"


def test_visual_splitter_real_neural_refine_with_example_audio():
    """真实语音端到端联调：VisualSplitter('edit') 使用默认智能声学引擎精修真实词条单字边界并撤销回滚。"""
    example_wav = REPO_ROOT / "Example" / "wordlist_tone16" / "女1.wav"
    if not example_wav.exists():
        pytest.skip("Example/wordlist_tone16/女1.wav 不存在")

    from modules.audio_core import is_neural_segmentation_available, load_compatible_sound, macroscopic_vad
    from modules.gui.splitter.splitter_window import VisualSplitter

    assert is_neural_segmentation_available() is True

    full_snd = load_compatible_sound(str(example_wav))
    clip_snd = full_snd.extract_part(from_time=0.0, to_time=min(3.5, full_snd.get_total_duration()))
    vad_segs = macroscopic_vad(clip_snd, engine="auto")
    assert len(vad_segs) >= 1

    s0, e0 = vad_segs[0]
    naive_mid = (s0 + e0) / 2.0
    root = _get_shared_root()
    vs = VisualSplitter(
        root,
        clip_snd,
        {},
        callback=lambda *a, **kw: None,
        existing_items=[{"id": "w0", "label": "青春", "start": s0, "end": e0, "inner_splits": [naive_mid]}],
        split_engine="auto",
    )
    vs.withdraw()
    try:
        refined_cnt = vs.refine_all_inner_splits_with_undo()
        assert refined_cnt == 1
        new_mid = vs.segments[0]["inner_splits"][0]
        assert s0 < new_mid < e0
        assert "已精修 1 个词条的单字边界" in vs.lbl_refine_notice.cget("text")

        vs.undo()
        assert vs.segments[0]["inner_splits"][0] == pytest.approx(naive_mid)
        vs.redo()
        assert vs.segments[0]["inner_splits"][0] == pytest.approx(new_mid)
    finally:
        vs.destroy()


def test_recalc_mixin_and_cli_analysis_mixin_forward_split_engine_and_text(tmp_path):
    """验证 AppRecalcMixin 与 CLIAnalysisMixin 重算路径均透传 split_engine='classic' 与词条 text。"""
    from modules.gui.app_core.recalc_mixin import AppRecalcMixin
    from modules import audio_core as real_audio_core

    snd = _make_sound_with_two_words()

    # 1. GUI AppRecalcMixin.recalculate_current_item & recalculate_all_audio
    class _DummyRoot:
        def after(self, _ms, fn):
            fn()

    class _DummySwitch:
        def get(self):
            return True

    class _DummyPanel:
        def __init__(self, item):
            self.current_item = item

        def flush_eraser_changes(self):
            pass

        def discard_eraser_changes(self):
            pass

        def plot_item_spectrogram(self):
            pass

        def update_ui_times(self):
            pass

    class _DummyRecalcHost(AppRecalcMixin):
        def __init__(self, item):
            self.root = _DummyRoot()
            self.items = {"i1": item}
            self.last_params = {
                "pts": 11,
                "db": 60.0,
                "skip_front": 0.0,
                "pitch_floor": 75,
                "pitch_ceiling": 600,
                "voicing_threshold": 0.25,
                "analysis_mode": "f0",
                "vad_engine": "classic",
                "split_engine": "classic",
            }
            self.switch_trim_silence = _DummySwitch()
            self.spectrogram_panel = _DummyPanel(item)
            self.tree_panel = type(
                "TP",
                (),
                {"update_item_icon": lambda *a: None, "update_preview": lambda *a: None},
            )()

        def _get_valid_macro_bounds(self, item):
            return (item["macro_start"], item["macro_end"])

        def _microscopic_vowel_nucleus(self, snd_obj, pitch, ms, me):
            return ms + 0.01, me - 0.01, ms + 0.01, me - 0.01

        def set_status(self, *a, **kw):
            pass

        def start_loading(self, *a, **kw):
            pass

        def stop_loading(self, *a, **kw):
            pass

        def set_progress(self, *a, **kw):
            pass

        def mark_modified(self):
            pass

        def on_param_change(self, **kw):
            pass

        def _stamp_formant_params_on_item(self, *a, **kw):
            pass

        def flush_eraser_changes(self):
            pass

    item = {
        "label": "发展",
        "snd": snd,
        "macro_start": 0.12,
        "macro_end": 0.75,
        "start": 0.13,
        "end": 0.74,
        "raw_start": 0.13,
        "raw_end": 0.74,
        "pitch_data": real_audio_core.extract_f0(snd, {"pitch_floor": 75, "pitch_ceiling": 600, "voicing_threshold": 0.25}),
    }
    host = _DummyRecalcHost(item)

    recalc_calls = []
    orig_inner = real_audio_core.auto_split_inner_word
    orig_chars = real_audio_core.auto_split_to_chars_bounds

    with patch("modules.gui.app_core.recalc_mixin.threading.Thread", side_effect=lambda target, daemon=True: type("T", (), {"start": lambda self: target()})()), \
         patch("modules.gui.app_core.recalc_mixin.auto_split_inner_word", side_effect=lambda *a, **kw: (recalc_calls.append(("gui_inner", kw.get("engine"), kw.get("text"))), orig_inner(*a, **kw))[1]), \
         patch("modules.audio_core.auto_split_to_chars_bounds", side_effect=lambda *a, **kw: (recalc_calls.append(("gui_chars", kw.get("engine"), kw.get("text"))), orig_chars(*a, **kw))[1]):
        host.recalculate_current_item()
    assert ("gui_inner", "classic", "发展") in recalc_calls
    assert ("gui_chars", "classic", "发展") in recalc_calls

    import concurrent.futures
    import threading
    all_audio_params = []
    done_ev = threading.Event()
    orig_stop = host.stop_loading
    host.stop_loading = lambda *a, **kw: (orig_stop(*a, **kw), done_ev.set())

    def spy_long_worker(*args):
        # args[6] is params dict
        all_audio_params.append(args[6].get("split_engine"))
        return real_audio_core.long_process_worker(*args)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        host.executor = pool
        with patch("modules.gui.app_core.recalc_mixin.long_process_worker", side_effect=spy_long_worker):
            host.recalculate_all_audio(recompute_pitch=False)
            assert done_ev.wait(timeout=10.0)
    assert all_audio_params == ["classic"]

    # 2. CLI CLIAnalysisMixin: do_modify_bounds / do_modify_params / do_recalculate
    wav_path = _write_two_syllable_wav(tmp_path / "cli_recalc.wav")
    wl_path = tmp_path / "wl_recalc.txt"
    wl_path.write_text("发展\n北京\n上海\n", encoding="utf-8")

    cli = PhonTracerCLI(workspace_dir=str(tmp_path / "ws_recalc"), quiet=True, json_mode=True)
    try:
        cli.onecmd("set_params vad_engine=classic split_engine=classic")
        cli.onecmd(f"load_long {_quote(wav_path)}")
        cli.onecmd(f"apply_wordlist {_quote(wl_path)}")
        assert cli._last_emit_success is True

        cli_calls = []

        with patch("modules.cli_app.analysis_mixin.auto_split_inner_word", side_effect=lambda *a, **kw: (cli_calls.append(("inner", kw.get("engine"), kw.get("text"))), orig_inner(*a, **kw))[1]), \
             patch("modules.cli_app.analysis_mixin.auto_split_to_chars_bounds", side_effect=lambda *a, **kw: (cli_calls.append(("chars", kw.get("engine"), kw.get("text"))), orig_chars(*a, **kw))[1]):
            cli.onecmd("modify_bounds item_0 0.14 0.46")
            assert cli._last_emit_success is True
            cli.onecmd("modify_params item_0 pitch_floor=80")
            assert cli._last_emit_success is True
            cli.onecmd("recalculate")
            assert cli._last_emit_success is True

        inner_calls = [c for c in cli_calls if c[0] == "inner"]
        chars_calls = [c for c in cli_calls if c[0] == "chars"]
        assert len(inner_calls) >= 3
        assert len(chars_calls) >= 3
        assert all(c[1] == "classic" for c in inner_calls)
        assert all(c[1] == "classic" for c in chars_calls)
        assert ("inner", "classic", "发展") in inner_calls
        assert ("chars", "classic", "发展") in chars_calls
    finally:
        cli.do_exit("")
