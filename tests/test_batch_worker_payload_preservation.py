# -*- coding: utf-8 -*-
"""
Regression tests for preserving worker DSP payloads, deferring main-thread audio decoding,
and passing pitch_data to auto_split_to_chars_bounds across CLI workflows.
"""
from __future__ import annotations

import concurrent.futures
import json
import multiprocessing
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import parselmouth
import pytest

from cli import PhonTracerCLI
from modules.audio_core import (
    auto_split_to_chars_bounds as real_auto_split_to_chars_bounds,
    batch_process_worker,
    build_worker_params_fingerprint,
)
import modules.cli_app.analysis_mixin as analysis_mixin_mod
import modules.cli_app.speaker_ingest_mixin as ingest_mixin_mod


def _make_multisyllable_wav(path: Path, sr: int = 16000, dur: float = 0.9) -> str:
    """Create a synthetic 3-syllable voiced WAV file."""
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
    sig = np.zeros_like(t)
    for s, e, f0 in [(0.08, 0.28, 180.0), (0.35, 0.55, 210.0), (0.62, 0.82, 165.0)]:
        m = (t >= s) & (t <= e)
        tt = t[m] - s
        env = np.sin(np.pi * tt / (e - s)) ** 0.5
        sig[m] = 0.35 * env * (
            np.sin(2.0 * np.pi * f0 * tt)
            + 0.5 * np.sin(2.0 * np.pi * 2.0 * f0 * tt)
            + 0.25 * np.sin(2.0 * np.pi * 3.0 * f0 * tt)
        )
    snd = parselmouth.Sound(sig, sampling_frequency=sr)
    snd.save(str(path), "WAV")
    return str(path)


class _SyncExecutor:
    """In-process fake executor for deterministic unit tests of worker payload handling."""

    def __init__(self, fn):
        self._fn = fn

    def submit(self, _func, *args, **kwargs):
        fut = concurrent.futures.Future()
        try:
            fut.set_result(self._fn(*args, **kwargs))
        except Exception as exc:
            fut.set_exception(exc)
        return fut

    def shutdown(self, wait=True):
        pass


def test_batch_wordlist_and_recalculate_zero_main_thread_dsp_and_deferred_snd(tmp_path):
    """
    Verify _process_batch_wordlist and batch do_recalculate perform zero main-thread
    parselmouth.Sound decodes, zero main-thread extract_f0 calls, and zero main-thread
    extract_formants calls when workers return complete payloads.
    """
    wav1 = _make_multisyllable_wav(tmp_path / "w1.wav")
    wav2 = _make_multisyllable_wav(tmp_path / "w2.wav")

    cli = PhonTracerCLI(workspace_dir=str(tmp_path / "ws"))
    try:
        cli._executor = concurrent.futures.ProcessPoolExecutor(
            max_workers=2,
            mp_context=multiprocessing.get_context("spawn"),
        )
        cli.mode = "batch"
        cli.batch_paths = [wav1, wav2]
        groups = [{"group": "G1", "items": ["大中小", "天地人"]}]

        def _forbid(*args, **kwargs):
            raise AssertionError(f"Unexpected main-thread DSP/decode call: {args!r} {kwargs!r}")

        with (
            patch.object(ingest_mixin_mod.parselmouth, "Sound", side_effect=_forbid),
            patch.object(ingest_mixin_mod, "load_compatible_sound", side_effect=_forbid),
            patch.object(ingest_mixin_mod, "extract_f0", side_effect=_forbid),
            patch.object(ingest_mixin_mod, "auto_split_inner_word", side_effect=_forbid),
            patch.object(ingest_mixin_mod, "auto_split_to_chars_bounds", side_effect=_forbid),
            patch("modules.audio_core.extract_formants", side_effect=_forbid),
        ):
            cli._process_batch_wordlist(groups, ["大中小", "天地人"], match_mode="order", emit_result=False)

        assert len(cli.items) == 2
        for iid, expected_label in [("item_0", "大中小"), ("item_1", "天地人")]:
            item = cli.items[iid]
            assert item["success"] is True
            assert item["label"] == expected_label
            assert item.get("snd") is None  # Deferred audio decode
            assert isinstance(item.get("pitch_data"), dict)
            assert len(item["pitch_data"]["xs"]) > 0
            assert isinstance(item.get("inner_splits"), list)
            assert len(item["inner_splits"]) == 2
            assert isinstance(item.get("chars_bounds"), list)
            assert len(item["chars_bounds"]) == 3
            assert item["params_fingerprint"] == build_worker_params_fingerprint(
                cli.params, cli.params["trim_silence"], label=expected_label, path=item["path"]
            )

        # Now switch to formant mode and run batch do_recalculate
        cli.params["analysis_mode"] = "formant"
        cli.params["pitch_floor"] = 80
        with (
            patch.object(analysis_mixin_mod.parselmouth, "Sound", side_effect=_forbid),
            patch.object(analysis_mixin_mod, "load_compatible_sound", side_effect=_forbid),
            patch.object(analysis_mixin_mod, "extract_f0", side_effect=_forbid),
            patch.object(analysis_mixin_mod, "extract_formants", side_effect=_forbid),
            patch.object(analysis_mixin_mod, "_sample_formants_helper", side_effect=_forbid),
            patch("modules.audio_core.extract_formants", side_effect=_forbid),
        ):
            cli.do_recalculate("")

        for iid, expected_label in [("item_0", "大中小"), ("item_1", "天地人")]:
            item = cli.items[iid]
            assert item.get("snd") is None  # Still deferred
            assert isinstance(item.get("pitch_data"), dict)
            assert isinstance(item.get("formant_data"), dict)
            assert "f1" in item["formant_data"] and "f2" in item["formant_data"]
            assert isinstance(item.get("preview_formants"), dict)
            assert item["pitch_floor"] == 80
            assert item["params_fingerprint"]["analysis_mode"] == "formant"
            assert item["params_fingerprint"]["pitch_floor"] == 80
            assert item["params_fingerprint"]["label"] == expected_label
    finally:
        cli.cleanup_workspace()


def test_batch_fallback_triggers_on_missing_fields_or_fingerprint_mismatch(tmp_path):
    """
    Verify main-thread fallback runs only when a worker payload is missing required
    fields or its parameter fingerprint does not match self.params.
    """
    wav1 = _make_multisyllable_wav(tmp_path / "w1.wav")
    real_res = batch_process_worker(
        wav1,
        {
            "db": 15,
            "skip_front": 0.0,
            "pitch_floor": 75,
            "pitch_ceiling": 600,
            "voicing_threshold": 0.25,
            "analysis_mode": "f0",
            "trim_silence": True,
        },
        True,
        "大中小",
    )

    # Case 1: Missing pitch_data during _process_batch_wordlist
    incomplete_res = dict(real_res)
    incomplete_res.pop("pitch_data", None)

    cli = PhonTracerCLI(workspace_dir=str(tmp_path / "ws1"))
    try:
        cli._executor = _SyncExecutor(lambda *_a, **_kw: dict(incomplete_res))
        cli.mode = "batch"
        cli.batch_paths = [wav1]
        cli._process_batch_wordlist(
            [{"group": "G1", "items": ["大中小"]}],
            ["大中小"],
            match_mode="order",
            emit_result=False,
        )
        item = cli.items["item_0"]
        assert isinstance(item.get("pitch_data"), dict)
        assert len(item["pitch_data"]["xs"]) > 0
        assert item["params_fingerprint"]["pitch_floor"] == cli.params["pitch_floor"]
    finally:
        cli.cleanup_workspace()

    # Case 2: Mismatched params_fingerprint during batch do_recalculate
    stale_res = dict(real_res)
    stale_res["params_fingerprint"] = dict(real_res["params_fingerprint"], pitch_floor=50)

    cli2 = PhonTracerCLI(workspace_dir=str(tmp_path / "ws2"))
    try:
        cli2.mode = "batch"
        cli2.params["pitch_floor"] = 90
        cli2.items["item_0"] = {
            "id": "item_0",
            "label": "大中小",
            "group": "G1",
            "path": wav1,
            "success": True,
            "missing": False,
        }
        cli2._executor = _SyncExecutor(lambda *_a, **_kw: dict(stale_res))
        cli2.do_recalculate("")

        item = cli2.items["item_0"]
        assert item["pitch_floor"] == 90
        assert item["params_fingerprint"]["pitch_floor"] == 90
        assert isinstance(item.get("pitch_data"), dict)
        assert len(item["pitch_data"]["xs"]) > 0
    finally:
        cli2.cleanup_workspace()


def test_lazy_snd_hydration_and_pitch_data_passthrough_in_modify_and_long_flows(tmp_path):
    """
    Verify:
    1. do_modify_bounds and do_modify_params lazily hydrate item['snd'] on batch items
       and pass non-null pitch_data to auto_split_to_chars_bounds.
    2. _process_long_wordlist and long-audio do_recalculate pass non-null pitch_data
       to auto_split_to_chars_bounds.
    3. Missing/unreadable WAV error handling is preserved.
    """
    wav1 = _make_multisyllable_wav(tmp_path / "w1.wav")
    cli = PhonTracerCLI(workspace_dir=str(tmp_path / "ws_batch"))
    try:
        cli._executor = concurrent.futures.ProcessPoolExecutor(max_workers=1)
        cli.mode = "batch"
        cli.batch_paths = [wav1]
        cli._process_batch_wordlist(
            [{"group": "G1", "items": ["大中小"]}],
            ["大中小"],
            match_mode="order",
            emit_result=False,
        )
        assert cli.items["item_0"].get("snd") is None

        # Spy on auto_split_to_chars_bounds in analysis_mixin
        seen_pitch_args = []

        def _spy_chars_bounds(*args, **kwargs):
            seen_pitch_args.append(kwargs.get("pitch_data"))
            return real_auto_split_to_chars_bounds(*args, **kwargs)

        with patch.object(analysis_mixin_mod, "auto_split_to_chars_bounds", side_effect=_spy_chars_bounds):
            cli.do_modify_bounds("item_0 0.08 0.82")
            assert cli.items["item_0"].get("snd") is not None
            assert len(seen_pitch_args) == 1
            assert seen_pitch_args[0] is not None

            # Reset snd to None to verify do_modify_params also lazily hydrates snd
            cli.items["item_0"]["snd"] = None
            cli.do_modify_params("item_0 pitch_floor=85")
            assert cli.items["item_0"].get("snd") is not None
            assert cli.items["item_0"]["pitch_floor"] == 85
            assert cli.items["item_0"]["params_fingerprint"]["pitch_floor"] == 85
            assert len(seen_pitch_args) == 2
            assert seen_pitch_args[1] is not None

        # Missing / unreadable WAV error handling on lazy hydration
        cli.items["item_bad"] = {
            "id": "item_bad",
            "label": "大中小",
            "group": "G1",
            "path": str(tmp_path / "does_not_exist.wav"),
            "start": 0.1,
            "end": 0.5,
            "success": True,
            "missing": False,
        }
        emitted = []
        cli._emit = lambda success, message="", **kw: emitted.append((success, message, kw))
        cli.do_modify_bounds("item_bad 0.1 0.5")
        assert emitted and emitted[-1][0] is False
        assert "no loaded audio data" in emitted[-1][2].get("error", "").lower()
    finally:
        cli.cleanup_workspace()

    # Long-audio wordlist ingestion + long-audio do_recalculate
    long_wav = _make_multisyllable_wav(tmp_path / "long.wav")
    cli_long = PhonTracerCLI(workspace_dir=str(tmp_path / "ws_long"))
    try:
        cli_long.mode = "long"
        cli_long.long_snd_path = long_wav
        cli_long.long_snd = parselmouth.Sound(long_wav)

        ingest_pitch_args = []
        recalc_pitch_args = []

        def _spy_ingest(*args, **kwargs):
            ingest_pitch_args.append(kwargs.get("pitch_data"))
            return real_auto_split_to_chars_bounds(*args, **kwargs)

        def _spy_recalc(*args, **kwargs):
            recalc_pitch_args.append(kwargs.get("pitch_data"))
            return real_auto_split_to_chars_bounds(*args, **kwargs)

        with patch.object(ingest_mixin_mod, "auto_split_to_chars_bounds", side_effect=_spy_ingest):
            cli_long._process_long_wordlist(
                [{"group": "G1", "items": ["大中小"]}],
                ["大中小"],
                emit_result=False,
            )
        assert len(ingest_pitch_args) == 1
        assert ingest_pitch_args[0] is not None

        with patch.object(analysis_mixin_mod, "auto_split_to_chars_bounds", side_effect=_spy_recalc):
            cli_long.do_recalculate("")
        assert len(recalc_pitch_args) == 1
        assert recalc_pitch_args[0] is not None
    finally:
        cli_long.cleanup_workspace()
