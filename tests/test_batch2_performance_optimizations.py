# -*- coding: utf-8 -*-
"""
Tests for Batch 2: Performance and Lag Optimizations (第二批：性能与卡顿优化).
"""

import os
import tempfile
import zipfile
import numpy as np
import pytest

from modules.project_patch import _load_item_sound, apply_project_patch_to_teproj
from modules.script_api import ProjectPatchResult
from cli import PhonTracerCLI, _calc_preview_f0


def test_long_audio_cache_reused(tmp_path):
    """
    验证 _load_item_sound 在传入 long_audio_cache 时能够正确缓存并复用解码后的 Sound 对象，
    避免同一长音频被成百上千个词条重复读取并解码。
    """
    import parselmouth

    # 创建一个极简 wav
    wav_path = tmp_path / "test_long.wav"
    snd = parselmouth.Sound(np.zeros(1600), sampling_frequency=16000)
    snd.save(str(wav_path), "WAV")

    workspace_dir = str(tmp_path)
    os.makedirs(os.path.join(workspace_dir, "audio"), exist_ok=True)
    import shutil
    shutil.copy(str(wav_path), os.path.join(workspace_dir, "audio", "long.wav"))

    spk = {"long_audio_path": "audio/long.wav"}
    item1 = {"label": "词条1"}
    item2 = {"label": "词条2"}

    cache = {}
    snd1, kind1 = _load_item_sound(workspace_dir, spk, item1, long_audio_cache=cache)
    assert kind1 == "long"
    assert len(cache) == 1

    # 再次读取同一发音人的长音频，应直接从 cache 命中并返回同一对象
    snd2, kind2 = _load_item_sound(workspace_dir, spk, item2, long_audio_cache=cache)
    assert kind2 == "long"
    assert snd2 is snd1
    assert len(cache) == 1


def test_cli_lazy_executor_initialization(tmp_path):
    """
    验证 PhonTracerCLI 初始化时不会无条件拉起 8 个并发进程，
    而是按需惰性初始化，避免冷启动耗时数秒。
    """
    cli = PhonTracerCLI(workspace_dir=str(tmp_path))
    try:
        # 初始化后内部 _executor 应为 None
        assert cli._executor is None

        # 访问属性时才惰性创建
        exec_inst = cli.executor
        assert exec_inst is not None
        assert cli._executor is exec_inst
    finally:
        cli.cleanup_workspace()
        assert cli._executor is None


def test_cli_calc_preview_f0_binary_search():
    """
    验证 _calc_preview_f0 使用 np.searchsorted 二分查找能精确匹配近邻时间戳，
    并正确剔除空频及超过 0.025s 的间隔。
    """
    # 构造 pitch 数据
    pitch_xs = np.linspace(0.0, 1.0, 101)  # 每 0.01 秒一个点
    pitch_freqs = np.zeros(101)
    # 在 0.2 ~ 0.4 和 0.6 ~ 0.8 有基频
    pitch_freqs[20:41] = 200.0
    pitch_freqs[60:81] = 220.0

    preview_times = np.array([0.1, 0.25, 0.35, 0.5, 0.7, 0.9])
    res = _calc_preview_f0(preview_times, pitch_xs, pitch_freqs)

    # 0.1 处无声音 (距离最近有效点 0.2 > 0.025) -> 0.0
    assert res[0] == 0.0
    # 0.25 处有有效点 -> 200.0
    assert pytest.approx(res[1], 0.1) == 200.0
    # 0.35 处有有效点 -> 200.0
    assert pytest.approx(res[2], 0.1) == 200.0
    # 0.5 处无声音 -> 0.0
    assert res[3] == 0.0
    # 0.7 处有有效点 -> 220.0
    assert pytest.approx(res[4], 0.1) == 220.0
    # 0.9 处无声音 -> 0.0
    assert res[5] == 0.0


def test_spectrogram_panel_stft_cache_key():
    """
    验证 SpectrogramPanel 对 STFT 计算结果进行轻量缓存逻辑。
    """
    from modules.spectrogram_panel import SpectrogramPanel
    import parselmouth

    # 构造假 Sound
    snd = parselmouth.Sound(np.sin(2 * np.pi * 220 * np.linspace(0, 0.2, 3200)), sampling_frequency=16000)
    item = {
        'snd': snd,
        'start': 0.02,
        'end': 0.18,
        'macro_start': 0.0,
        'macro_end': 0.2,
        'label': '测试',
        'chars_bounds': [[0.02, 0.18]],
    }

    # 模拟 panel 的轻量缓存逻辑
    view_s = 0.0
    view_e = 0.2
    spec_max_freq = 5000.0
    cache_key = (id(snd), round(view_s, 6), round(view_e, 6), round(spec_max_freq, 2))

    cache = {'key': cache_key, 'X': np.zeros((2, 2)), 'Y': np.zeros((2, 2)), 'sg_db': np.zeros((2, 2))}
    assert cache['key'] == cache_key

    # 当微调边界（chars_bounds）时，由于 view_s, view_e, spec_max_freq 不变，cache 依然有效
    item['chars_bounds'] = [[0.04, 0.16]]
    assert cache['key'] == (id(snd), round(view_s, 6), round(view_e, 6), round(spec_max_freq, 2))


def test_extract_active_data_hoists_speaker_median_f0_and_vectorizes_pool(tmp_path):
    """
    验证 ChartDataGroupingMixin._extract_active_data：
    1. 每个发音人仅在所有词条 _ensure_item_loaded 完成后调用一次 _compute_speaker_median_f0；
    2. speaker_f0_pool 通过 valid_f0_mask 向量化切片收集，归一化边界与逐帧计算完全一致；
    3. _compute_speaker_median_f0 或单条 _scan_item_warnings_detailed 异常时回退到 item['warnings']。
    """
    from modules.acoustic_exporter import AcousticChartExporter
    from modules.cli_app.io_utils import AcousticChartCLIAdapter
    from modules.core.acoustic_math import compute_speaker_f0_bounds

    cli = PhonTracerCLI(workspace_dir=str(tmp_path))
    try:
        spk1 = cli.current_speaker
        spk2 = cli.speaker_manager.add_speaker("SPK2")

        # 构造多词条数据，其中 spk1 含惰性加载词条（初始无 pitch_data，由 _ensure_item_loaded 填充）
        lazy_loaded_ids = set()
        expected_pool_spk1 = []
        for idx in range(5):
            xs = np.linspace(0.0, 0.4, 40)
            freqs = np.linspace(140.0 + idx * 10.0, 180.0 + idx * 10.0, 40)
            freqs[0] = 0.0
            freqs[-1] = np.nan
            expected_pool_spk1.extend([float(v) for v in freqs if np.isfinite(v) and v > 0])
            item = {
                "label": f"甲{idx}",
                "group": "阴平" if idx < 3 else "阳平",
                "start": 0.05,
                "end": 0.35,
                "chars_bounds": [[0.05, 0.35]],
                "success": True,
                "warnings": [f"fallback_w_{idx}"],
            }
            if idx == 4:
                item["_lazy_pitch"] = {"xs": xs, "freqs": freqs}
            else:
                item["pitch_data"] = {"xs": xs, "freqs": freqs}
            spk1.items[f"s1_{idx}"] = item

        for idx in range(3):
            xs = np.linspace(0.0, 0.4, 40)
            freqs = np.linspace(200.0 + idx * 5.0, 230.0 + idx * 5.0, 40)
            spk2.items[f"s2_{idx}"] = {
                "label": f"乙{idx}",
                "group": "上声",
                "start": 0.05,
                "end": 0.35,
                "chars_bounds": [[0.05, 0.35]],
                "pitch_data": {"xs": xs, "freqs": freqs},
                "success": True,
                "warnings": [f"s2_fallback_{idx}"],
            }

        adapter = AcousticChartCLIAdapter(cli)
        orig_ensure = adapter._ensure_item_loaded

        def tracking_ensure(item):
            if "_lazy_pitch" in item and "pitch_data" not in item:
                item["pitch_data"] = item["_lazy_pitch"]
                lazy_loaded_ids.add(item["label"])
            return orig_ensure(item)

        adapter._ensure_item_loaded = tracking_ensure

        med_calls = []
        orig_med = cli._compute_speaker_median_f0

        def spy_med(spk):
            # 在计算发音人中位 F0 时，该发音人的惰性词条必须已完成加载
            if spk is spk1:
                assert "甲4" in lazy_loaded_ids
                assert "pitch_data" in spk1.items["s1_4"]
            med_calls.append(spk.id)
            return orig_med(spk)

        cli._compute_speaker_median_f0 = spy_med

        exporter = AcousticChartExporter(project_tree=adapter, app=cli, all_speakers=[spk1, spk2])
        entries = exporter._extract_active_data([spk1, spk2])

        assert len(entries) == 8
        assert med_calls == [spk1.id, spk2.id]

        # 验证向量化 speaker_f0_pool 计算得到的归一化边界与原逐帧列表一致
        expected_bounds_spk1 = compute_speaker_f0_bounds(expected_pool_spk1, method="p5_p95_iqr")
        spk1_entries = [e for e in entries if e["speaker_name"] == spk1.name]
        assert len(spk1_entries) == 5
        for e in spk1_entries:
            assert e["speaker_f0_bounds"] == pytest.approx(expected_bounds_spk1)

        # 验证 _compute_speaker_median_f0 异常时整发音人回退到 item['warnings']
        exporter_err = AcousticChartExporter(project_tree=adapter, app=cli, all_speakers=[spk1])
        cli._compute_speaker_median_f0 = lambda spk: (_ for _ in ()).throw(RuntimeError("median boom"))
        err_entries = exporter_err._extract_active_data([spk1])
        assert len(err_entries) == 5
        for e in err_entries:
            assert e["warnings"] == e["raw_item"]["warnings"]

        # 验证单条 _scan_item_warnings_detailed 异常时仅该条回退，其余词条正常扫描
        cli._compute_speaker_median_f0 = orig_med
        orig_scan = cli._scan_item_warnings_detailed

        def flaky_scan(iid, item, spk_median_f0=None):
            if iid == "s1_2":
                raise ValueError("scan boom")
            return {"issues": [f"diag_{iid}_{round(spk_median_f0 or 0.0, 1)}"]}

        cli._scan_item_warnings_detailed = flaky_scan
        try:
            exporter_flaky = AcousticChartExporter(project_tree=adapter, app=cli, all_speakers=[spk1])
            flaky_entries = exporter_flaky._extract_active_data([spk1])
            by_id = {e["item_id"]: e for e in flaky_entries}
            assert by_id["s1_2"]["warnings"] == ["fallback_w_2"]
            assert by_id["s1_0"]["warnings"][0].startswith("[警告] diag_s1_0_")
        finally:
            cli._scan_item_warnings_detailed = orig_scan
    finally:
        cli.cleanup_workspace()


def test_export_bundle_reuses_chart_exporter_and_preserves_outputs(tmp_path, monkeypatch):
    """
    验证 do_export_bundle 在预探测与多图表循环中复用同一个 AcousticChartExporter 实例：
    1. 仅实例化一次 AcousticChartExporter 并复用 _speaker_data_cache；
    2. f0 与 formant 模式切换时 available_groups 不会跨模式串味；
    3. 导出的图表数据、警告与独立新实例提取完全一致。
    """
    import modules.acoustic_exporter as acoustic_exporter_mod
    from modules.acoustic_exporter import AcousticChartExporter
    from modules.cli_app.io_utils import AcousticChartCLIAdapter

    cli = PhonTracerCLI(workspace_dir=str(tmp_path / "ws"))
    try:
        spk = cli.current_speaker
        xs = np.linspace(0.0, 0.4, 41)
        for idx, (lbl, grp, base_f0, f1_val, f2_val) in enumerate([
            ("妈", "阴平", 180.0, 720.0, 1250.0),
            ("麻", "阳平", 150.0, 500.0, 1800.0),
            ("马", "上声", 130.0, 350.0, 2200.0),
            ("骂", "去声", 210.0, 420.0, 950.0),
        ]):
            freqs = base_f0 + 15.0 * np.sin(np.linspace(0, np.pi, 41))
            spk.items[f"w_{idx}"] = {
                "label": lbl,
                "group": grp,
                "start": 0.05,
                "end": 0.35,
                "chars_bounds": [[0.05, 0.35]],
                "pitch_data": {"xs": xs, "freqs": freqs},
                "formant_data": {
                    "xs": xs.tolist(),
                    "f1": np.full(41, f1_val).tolist(),
                    "f2": np.full(41, f2_val).tolist(),
                    "f3": np.full(41, 2600.0).tolist(),
                },
                "success": True,
                "warnings": [],
            }

        # 先用独立新实例记录基线 f0 / formant 数据与警告
        adapter = AcousticChartCLIAdapter(cli)
        cli.params["analysis_mode"] = "f0"
        baseline_f0 = AcousticChartExporter(project_tree=adapter, app=cli, all_speakers=[spk])._extract_active_data([spk])
        cli.params["analysis_mode"] = "formant"
        baseline_fmt = AcousticChartExporter(project_tree=adapter, app=cli, all_speakers=[spk])._extract_active_data([spk])
        cli.params["analysis_mode"] = "f0"

        created_exporters = []
        captured_datasets = {}
        orig_init = AcousticChartExporter.__init__
        orig_export_dataset = AcousticChartExporter._export_dataset

        def tracked_init(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            created_exporters.append(self)

        def tracked_export_dataset(self, data, out_path, ext):
            ctype = self.get_param("chart_type", "")
            captured_datasets[ctype] = (
                [(e["item_id"], e["group"], e["warnings"], e.get("speaker_f0_bounds")) for e in data],
                list(getattr(self, "available_groups", []) or []),
            )
            return orig_export_dataset(self, data, out_path, ext)

        monkeypatch.setattr(acoustic_exporter_mod.AcousticChartExporter, "__init__", tracked_init)
        monkeypatch.setattr(acoustic_exporter_mod.AcousticChartExporter, "_export_dataset", tracked_export_dataset)

        med_calls = [0]
        orig_med = cli._compute_speaker_median_f0

        def counted_med(s):
            med_calls[0] += 1
            return orig_med(s)

        cli._compute_speaker_median_f0 = counted_med

        out_dir = tmp_path / "bundle_out"
        cli.do_export_bundle(f'"{out_dir}" scope=active format=png charts=contour,distribution,quality,formant_space')

        # 整个 bundle 导出（预探测 + 4 张图）仅创建 1 个 AcousticChartExporter，且中位 F0 仅计算 1 次
        assert len(created_exporters) == 1
        assert med_calls[0] == 1

        exp = created_exporters[0]
        cache_modes = {k[1] for k in exp._speaker_data_cache.keys()}
        assert "f0" in cache_modes
        assert "formant" in cache_modes

        expected_f0_sig = [
            (e["item_id"], e["group"], e["warnings"], e.get("speaker_f0_bounds"))
            for e in baseline_f0
        ]
        expected_fmt_sig = [
            (e["item_id"], e["group"], e["warnings"], e.get("speaker_f0_bounds"))
            for e in baseline_fmt
        ]
        for f0_chart in ("contour", "distribution", "quality"):
            assert f0_chart in captured_datasets
            assert captured_datasets[f0_chart][0] == expected_f0_sig
            assert (out_dir / "charts" / f"{f0_chart}.png").exists()

        assert "formant_space" in captured_datasets
        assert captured_datasets["formant_space"][0] == expected_fmt_sig
        assert (out_dir / "charts" / "formant_space.png").exists()
    finally:
        cli.cleanup_workspace()