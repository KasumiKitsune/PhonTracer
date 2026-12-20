# -*- coding: utf-8 -*-
"""
Defensive unit tests for hardened script sandbox, read-only proxies,
non-pickle IPC validation, subprocess isolation & termination, and Toolkit trust gate.
"""

import io
import json
import math
import os
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pytest

from modules.script_api import FigureResult, ProjectPatchResult, ScriptContext, TableResult
from modules.script_runner import (
    SafeModuleProxy,
    SafeScriptContextProxy,
    _safe_import,
    check_script_safety,
    run_custom_script,
    validate_ast,
    wrap_module_proxy,
)
from modules.scripting.builtin_scripts_catalog import DEFAULT_SCRIPTS
from modules.scripting.ipc_protocol import (
    SerializedFigure,
    deserialize_script_response,
    dumps_ipc_json,
    loads_ipc_json,
)


# ---------------------------------------------------------------------------
# 1. Static AST & runtime rejection of sandbox bypass vectors
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_code",
    [
        # Re-exported disallowed modules via ImportFrom
        "from warnings import sys\ndef run(ctx):\n    return None\n",
        "from matplotlib import os\ndef run(ctx):\n    return None\n",
        "from numpy import sys\ndef run(ctx):\n    return None\n",
        "from collections import builtins\ndef run(ctx):\n    return None\n",
        # Re-exported disallowed modules via attribute access
        "import warnings\ndef run(ctx):\n    x = warnings.sys\n    return None\n",
        "import matplotlib\ndef run(ctx):\n    x = matplotlib.os\n    return None\n",
        "import numpy as np\ndef run(ctx):\n    x = np.os\n    return None\n",
        # parselmouth.praat via Import, ImportFrom, and attribute access
        "import parselmouth.praat\ndef run(ctx):\n    return None\n",
        "from parselmouth import praat\ndef run(ctx):\n    return None\n",
        "from parselmouth.praat import call\ndef run(ctx):\n    return None\n",
        "def run(ctx):\n    p = ctx.parselmouth.praat\n    return None\n",
        "import parselmouth as pm\ndef run(ctx):\n    p = pm.praat\n    return None\n",
        # Aliased ctx and arbitrary private/dunder attribute access
        "def run(ctx):\n    c = ctx\n    return c._cancel_event\n",
        "def run(ctx):\n    alias = ctx\n    return alias._teproj_path\n",
        "def run(ctx):\n    alias = ctx\n    return alias._logs\n",
        "def run(ctx):\n    x = {'a': 1}\n    return x._hidden\n",
        # Format-string attribute / dunder / subscript traversal
        "def run(ctx):\n    s = '{0.__class__}'.format(1)\n    return None\n",
        "def run(ctx):\n    s = '{x._logs}'.format(x=ctx)\n    return None\n",
        "def run(ctx):\n    s = '{0[__init__]}'.format({})\n    return None\n",
        "def run(ctx):\n    s = '{a.b}'.format_map({'a': 1})\n    return None\n",
        "def run(ctx):\n    tpl = '{0}'\n    s = tpl.format(1)\n    return None\n",
        "def run(ctx):\n    s = str.format('{0}', 1)\n    return None\n",
        # Removed variable-name exemptions for .write / .save
        "def run(ctx):\n    bio = object()\n    bio.write('x')\n    return None\n",
        "def run(ctx):\n    buf = object()\n    buf.write('x')\n    return None\n",
        "def run(ctx):\n    buffer = object()\n    buffer.save('x')\n    return None\n",
    ],
)
def test_bypass_vectors_rejected_by_ast_and_runner(bad_code):
    with pytest.raises(ValueError):
        check_script_safety(bad_code)
    with pytest.raises(ValueError):
        validate_ast(bad_code)

    res, logs, err = run_custom_script(bad_code, [], timeout=5)
    assert res is None
    assert err is not None
    assert logs and "安全检查失败" in logs[0]


def test_safe_literal_format_still_allowed():
    code = """
def run(ctx):
    label = "F0={:.1f} Hz ({name})".format(210.456, name="ma1")
    return ctx.table([[label]], ["结果"], title="安全格式化")
"""
    check_script_safety(code)
    res, logs, err = run_custom_script(code, [], timeout=10)
    assert err is None
    assert isinstance(res, TableResult)
    assert res.rows == [["F0=210.5 Hz (ma1)"]]


def test_namedtuple_asdict_allowed_while_proxy_private_blocked():
    code = """
from collections import namedtuple
Pt = namedtuple("Pt", ["x", "y"])

def run(ctx):
    p = Pt(1.0, 2.0)
    d = p._asdict()
    return ctx.table([[d["x"], d["y"]]], ["x", "y"], title="namedtuple")
"""
    check_script_safety(code)
    res, logs, err = run_custom_script(code, [], timeout=10)
    assert err is None
    assert isinstance(res, TableResult)
    assert res.rows == [[1.0, 2.0]]

    # Direct ctx._asdict is still rejected by AST
    with pytest.raises(ValueError):
        check_script_safety("def run(ctx):\n    return ctx._asdict\n")

    # Aliased ctx._asdict is still rejected at runtime by SafeScriptContextProxy
    res2, logs2, err2 = run_custom_script(
        "def run(ctx):\n    alias = ctx\n    return alias._asdict\n",
        [],
        timeout=10,
    )
    assert res2 is None
    assert err2 is not None
    assert "安全限制" in err2


# ---------------------------------------------------------------------------
# 2. Direct unit tests for _safe_import, SafeModuleProxy, SafeScriptContextProxy
# ---------------------------------------------------------------------------

def test_safe_import_blocks_disallowed_modules_and_reexports():
    with pytest.raises(ImportError):
        _safe_import("parselmouth.praat")
    with pytest.raises(ImportError):
        _safe_import("parselmouth", fromlist=("praat",))
    with pytest.raises(ImportError):
        _safe_import("warnings", fromlist=("sys",))
    with pytest.raises(ImportError):
        _safe_import("matplotlib", fromlist=("os",))
    with pytest.raises(ImportError):
        _safe_import("numpy", fromlist=("sys",))
    with pytest.raises(ImportError):
        _safe_import("math", fromlist=("*",))
    with pytest.raises(ImportError):
        _safe_import("math", level=1)
    with pytest.raises(ImportError):
        _safe_import("os")

    # Allowed imports return read-only SafeModuleProxy
    warnings_proxy = _safe_import("warnings")
    assert isinstance(warnings_proxy, SafeModuleProxy)
    with pytest.raises(AttributeError):
        _ = warnings_proxy.sys
    with pytest.raises(AttributeError):
        _ = warnings_proxy.__dict__
    with pytest.raises(AttributeError):
        _ = warnings_proxy._showwarnmsg
    with pytest.raises(AttributeError):
        warnings_proxy.custom_attr = 123

    pm_proxy = _safe_import("parselmouth")
    assert isinstance(pm_proxy, SafeModuleProxy)
    with pytest.raises(AttributeError):
        _ = pm_proxy.praat


def test_script_context_exposes_only_hardened_proxies():
    ctx = ScriptContext([])
    assert isinstance(ctx.np, SafeModuleProxy)
    assert isinstance(ctx.plt, SafeModuleProxy)
    assert isinstance(ctx.scipy, SafeModuleProxy)
    assert isinstance(ctx.parselmouth, SafeModuleProxy)
    if ctx.pd is not None:
        assert isinstance(ctx.pd, SafeModuleProxy)

    # Identity with _safe_import is preserved
    assert ctx.parselmouth is _safe_import("parselmouth")
    assert ctx.np is _safe_import("numpy")

    # Disallowed attributes blocked on ctx module proxies
    with pytest.raises(AttributeError):
        _ = ctx.parselmouth.praat
    with pytest.raises(AttributeError):
        _ = ctx.np.os
    with pytest.raises(AttributeError):
        _ = ctx.np.sys
    with pytest.raises(AttributeError):
        _ = ctx.np.__dict__
    with pytest.raises(AttributeError):
        ctx.np.evil = 1

    # Context proxy blocks private/dunder attributes and mutation
    ctx_proxy = SafeScriptContextProxy(ctx)
    with pytest.raises(AttributeError):
        _ = ctx_proxy._cancel_event
    with pytest.raises(AttributeError):
        _ = ctx_proxy._teproj_path
    with pytest.raises(AttributeError):
        _ = ctx_proxy._logs
    with pytest.raises(AttributeError):
        _ = ctx_proxy.__dict__
    with pytest.raises(AttributeError):
        ctx_proxy.params = {}

    # Public API continues to work through proxy
    ctx_proxy.log("hello")
    assert ctx._logs == ["hello"]


# ---------------------------------------------------------------------------
# 3. Subprocess isolation, stripped env, and strict timeout/cancel termination
# ---------------------------------------------------------------------------

def test_run_custom_script_executes_in_isolated_subprocess(monkeypatch):
    spawned_pids = []
    real_popen = subprocess.Popen

    def spy_popen(*args, **kwargs):
        proc = real_popen(*args, **kwargs)
        spawned_pids.append(proc.pid)
        # Verify stripped environment does not leak parent secrets
        env = kwargs.get("env") or {}
        assert "PHONTRACER_SENSITIVE_TEST_SECRET" not in env
        return proc

    monkeypatch.setenv("PHONTRACER_SENSITIVE_TEST_SECRET", "super-secret-token")
    monkeypatch.setattr("modules.scripting.sandbox_runner.subprocess.Popen", spy_popen)

    code = """
def run(ctx):
    return ctx.table([[42]], ["value"], title="子进程隔离测试")
"""
    res, logs, err = run_custom_script(code, [], timeout=10)
    assert err is None
    assert isinstance(res, TableResult)
    assert res.rows == [[42]]
    assert len(spawned_pids) == 1
    assert spawned_pids[0] != os.getpid()


def test_run_custom_script_kills_worker_cleanly_on_timeout():
    code = """
def run(ctx):
    while True:
        pass
"""
    t0 = time.monotonic()
    res, logs, err = run_custom_script(code, [], timeout=0.6)
    elapsed = time.monotonic() - t0

    assert res is None
    assert err is not None
    assert "超时" in err
    # Should terminate promptly after timeout + grace period, not hang
    assert elapsed < 4.0


def test_run_custom_script_kills_worker_cleanly_on_cancel():
    code = """
import time
def run(ctx):
    time.sleep(30)
    return None
"""
    cancel_event = threading.Event()

    def trigger_cancel():
        time.sleep(0.35)
        cancel_event.set()

    t = threading.Thread(target=trigger_cancel, daemon=True)
    t.start()

    t0 = time.monotonic()
    res, logs, err = run_custom_script(code, [], timeout=10, cancel_event=cancel_event)
    elapsed = time.monotonic() - t0

    assert res is None
    assert err is not None
    assert "取消" in err
    assert elapsed < 4.0


# ---------------------------------------------------------------------------
# 4. Non-pickle IPC serialization & strict payload validation
# ---------------------------------------------------------------------------

def test_ipc_json_codec_preserves_nan_inf_tuples_without_pickle():
    data = {
        "nan_v": float("nan"),
        "inf_v": float("inf"),
        "ninf_v": float("-inf"),
        "tuple_v": (0.25, [100.0, float("nan")]),
        "arr_v": np.array([1.0, 2.5]),
        "scalar_v": np.float64(3.5),
    }
    encoded_text = dumps_ipc_json(data)
    # Must be strict valid JSON (no bare NaN/Infinity tokens)
    raw_json = json.loads(encoded_text)
    assert isinstance(raw_json, dict)

    decoded = loads_ipc_json(encoded_text)
    assert math.isnan(decoded["nan_v"])
    assert math.isinf(decoded["inf_v"]) and decoded["inf_v"] > 0
    assert math.isinf(decoded["ninf_v"]) and decoded["ninf_v"] < 0
    assert isinstance(decoded["tuple_v"], tuple)
    assert decoded["tuple_v"][0] == 0.25
    assert math.isnan(decoded["tuple_v"][1][1])
    assert decoded["arr_v"] == [1.0, 2.5]
    assert decoded["scalar_v"] == 3.5


def test_ipc_deserializer_rejects_unexpected_payload_types_and_path_traversal(tmp_path):
    # Unexpected result type
    bad_type_resp = {
        "status": "ok",
        "logs": [],
        "payload": {
            "result_is_list": False,
            "is_none": False,
            "items": [{"type": "arbitrary_pickle_gadget", "data": "abc"}],
        },
    }
    with pytest.raises(ValueError, match="unexpected IPC payload type"):
        deserialize_script_response(bad_type_resp, str(tmp_path))

    # Path traversal in figure artifact filename
    bad_path_resp = {
        "status": "ok",
        "logs": [],
        "payload": {
            "result_is_list": False,
            "is_none": False,
            "items": [
                {
                    "type": "figure",
                    "filename": "chart.png",
                    "title": "t",
                    "formats": ["png"],
                    "dpi": 200,
                    "fig_key": "1",
                    "artifacts": {"png": "../escape.png"},
                    "preview_png": "fig_0_preview.png",
                }
            ],
        },
    }
    with pytest.raises(ValueError, match="Unsafe artifact filename"):
        deserialize_script_response(bad_path_resp, str(tmp_path))


def test_serialized_figure_multiformat_and_plt_close(tmp_path):
    code = """
def run(ctx):
    fig, ax = ctx.plt.subplots(figsize=(3, 2))
    ax.plot([0, 1, 2], [120, 180, 150])
    ax.set_title("多格式测试")
    return ctx.figure(fig, filename="multi.png", title="多格式测试", formats=("png", "pdf", "svg"), dpi=240)
"""
    res, logs, err = run_custom_script(code, [], timeout=10)
    assert err is None
    assert isinstance(res, FigureResult)
    assert isinstance(res.fig, SerializedFigure)

    out_png = tmp_path / "out.png"
    out_pdf = tmp_path / "out.pdf"
    out_svg = tmp_path / "out.svg"
    res.fig.savefig(str(out_png), dpi=240, bbox_inches="tight")
    res.fig.savefig(str(out_pdf), dpi=240, bbox_inches="tight")
    res.fig.savefig(str(out_svg), dpi=240, bbox_inches="tight")
    assert out_png.read_bytes().startswith(b"\x89PNG")
    assert out_pdf.read_bytes().startswith(b"%PDF")
    assert b"<svg" in out_svg.read_bytes()

    bio = io.BytesIO()
    res.fig.savefig(bio, format="png", dpi=200, bbox_inches="tight")
    assert bio.getvalue().startswith(b"\x89PNG")

    # Must not raise with matplotlib.pyplot.close
    plt.close(res.fig)


# ---------------------------------------------------------------------------
# 5. Built-in acoustic analysis scripts continue to work in subprocess sandbox
# ---------------------------------------------------------------------------

def test_builtin_acoustic_scripts_run_in_hardened_sandbox():
    builtin_map = {ds["id"]: ds for ds in DEFAULT_SCRIPTS}
    sample_items = [
        {
            "speaker_id": "spk1",
            "speaker_name": "发音人A",
            "speaker_f0_bounds": (100.0, 300.0),
            "item_id": "it1",
            "label": "妈",
            "word": "妈",
            "group": "阴平",
            "is_excluded": False,
            "syl_data": [(0.25, [220.0 + i for i in range(11)])],
            "syl_formants": [{"char": "妈", "bounds": [0.0, 0.25], "f1": [700.0] * 11, "f2": [1200.0] * 11, "f3": [2500.0] * 11}],
        },
        {
            "speaker_id": "spk1",
            "speaker_name": "发音人A",
            "speaker_f0_bounds": (100.0, 300.0),
            "item_id": "it2",
            "label": "衣",
            "word": "衣",
            "group": "阴平",
            "is_excluded": False,
            "syl_data": [(0.22, [210.0 + i for i in range(11)])],
            "syl_formants": [{"char": "衣", "bounds": [0.0, 0.22], "f1": [320.0] * 11, "f2": [2300.0] * 11, "f3": [3000.0] * 11}],
        },
    ]

    for sid in ("builtin_f0_group_mean", "builtin_vowel_space"):
        code = builtin_map[sid]["code"]
        check_script_safety(code)
        res, logs, err = run_custom_script(code, sample_items, timeout=15)
        assert err is None, f"{sid} failed: {err}"
        results = res if isinstance(res, list) else [res]
        assert any(isinstance(r, FigureResult) for r in results)


# ---------------------------------------------------------------------------
# 6. Toolkit trust boundary prompt for imported / non-builtin scripts
# ---------------------------------------------------------------------------

def test_toolkit_trust_boundary_prompt(monkeypatch):
    import types
    if "sounddevice" not in sys.modules:
        try:
            import sounddevice  # noqa: F401
        except Exception:
            monkeypatch.setitem(sys.modules, "sounddevice", types.ModuleType("sounddevice"))

    from modules.toolkit_ui import tab_script_workbench_mixin as wb_mod

    mixin = object.__new__(wb_mod.ScriptWorkbenchMixin)
    builtin = DEFAULT_SCRIPTS[0]
    mixin.local_scripts = [
        dict(builtin),
        {"id": "imp-1", "name": "外部导入脚本", "source": "imported", "code": "def run(ctx):\n    return None\n"},
    ]

    prompt_calls = []
    answer = {"value": False}

    def fake_askyesno(title, message, **kwargs):
        prompt_calls.append((title, message))
        return answer["value"]

    monkeypatch.setattr(wb_mod.messagebox, "askyesno", fake_askyesno)

    # 1) Unmodified builtin script does NOT prompt
    mixin.selected_script_id = builtin["id"]
    assert mixin._is_trusted_builtin_script(builtin["code"]) is True
    assert mixin._confirm_untrusted_script_execution(builtin["code"]) is True
    assert len(prompt_calls) == 0

    # 2) Modified builtin script DOES prompt; declining returns False
    modified_code = builtin["code"] + "\n# user edit\n"
    assert mixin._is_trusted_builtin_script(modified_code) is False
    answer["value"] = False
    assert mixin._confirm_untrusted_script_execution(modified_code) is False
    assert len(prompt_calls) == 1

    # 3) Imported script DOES prompt; accepting caches trust for identical code in session
    mixin.selected_script_id = "imp-1"
    imp_code = "def run(ctx):\n    return None\n"
    answer["value"] = True
    assert mixin._confirm_untrusted_script_execution(imp_code) is True
    assert len(prompt_calls) == 2

    # Same code again does not re-prompt
    assert mixin._confirm_untrusted_script_execution(imp_code) is True
    assert len(prompt_calls) == 2

    # Changing imported script code prompts again
    assert mixin._confirm_untrusted_script_execution(imp_code + "x = 1\n") is True
    assert len(prompt_calls) == 3
