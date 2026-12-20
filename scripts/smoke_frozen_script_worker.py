#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Smoke test for frozen PyInstaller executables (or Python entrypoints) running
PhonTracer's isolated custom-script worker (`--phontracer-script-worker`).

Usage:
    python scripts/smoke_frozen_script_worker.py <exe_or_script> [<exe_or_script> ...]
"""

import argparse
import io
import os
import shutil
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from modules.scripting.ipc_protocol import (
    SerializedFigure,
    deserialize_script_response,
    dumps_ipc_json,
    loads_ipc_json,
)
from modules.scripting.models import FigureResult, TableResult
from modules.scripting.sandbox_runner import _build_worker_env


_SMOKE_VALID_SCRIPT = """
def run(ctx):
    arr = ctx.np.array([100.0, 200.0, 300.0])
    mean_v = float(ctx.np.mean(arr))
    snd = ctx.parselmouth.Sound(
        ctx.np.zeros((1, 800), dtype=ctx.np.float64),
        sampling_frequency=16000.0,
    )
    dur = round(float(snd.get_total_duration()), 4)
    fig, ax = ctx.plt.subplots(figsize=(2.0, 1.5))
    ax.plot([0, 1], [mean_v, dur])
    return [
        ctx.table([[mean_v, dur]], ["mean", "dur"], title="frozen_smoke"),
        ctx.figure(fig, filename="smoke.png", title="frozen_smoke_fig", formats=("png",), dpi=120),
    ]
"""

_SMOKE_BLOCKED_SCRIPT = """
import os

def run(ctx):
    return None
"""


def _build_target_cmd(target_path, request_path, response_path):
    if target_path.lower().endswith(".py"):
        return [sys.executable, target_path, "--phontracer-script-worker", request_path, response_path]
    return [target_path, "--phontracer-script-worker", request_path, response_path]


def _run_worker_invocation(target_path, code, timeout=45):
    run_dir = tempfile.mkdtemp(prefix="phontracer_frozen_smoke_")
    try:
        work_dir = os.path.join(run_dir, "work")
        tmp_dir = os.path.join(run_dir, "tmp")
        artifacts_dir = os.path.join(run_dir, "artifacts")
        os.makedirs(work_dir, exist_ok=True)
        os.makedirs(tmp_dir, exist_ok=True)
        os.makedirs(artifacts_dir, exist_ok=True)

        request_path = os.path.join(run_dir, "request.json")
        response_path = os.path.join(run_dir, "response.json")
        cancel_file = os.path.join(run_dir, "cancel.flag")

        request_payload = {
            "code": code,
            "dataset_items": [],
            "params": {},
            "timeout": float(timeout),
            "audio_dir": None,
            "audio_manifest": None,
            "artifacts_dir": artifacts_dir,
            "cancel_file": cancel_file,
        }
        with open(request_path, "w", encoding="utf-8") as fh:
            fh.write(dumps_ipc_json(request_payload))

        cmd = _build_target_cmd(target_path, request_path, response_path)
        env = _build_worker_env(work_dir, tmp_dir)
        if target_path.lower().endswith(".py"):
            env["PYTHONPATH"] = REPO_ROOT

        proc = subprocess.run(
            cmd,
            cwd=work_dir,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
        stderr_text = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
        if proc.returncode != 0:
            raise RuntimeError(
                f"Worker exited with code {proc.returncode} for {target_path}\nSTDERR:\n{stderr_text}"
            )
        if not os.path.isfile(response_path):
            raise RuntimeError(
                f"Worker did not produce response.json for {target_path}\nSTDERR:\n{stderr_text}"
            )

        with open(response_path, "r", encoding="utf-8") as fh:
            response_data = loads_ipc_json(fh.read())
        return response_data, deserialize_script_response(response_data, artifacts_dir)
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)


def smoke_test_target(target_path, timeout=45):
    """Run positive and negative isolated-worker smoke tests against `target_path`."""
    abs_target = os.path.abspath(target_path)
    if not os.path.isfile(abs_target):
        raise FileNotFoundError(f"Smoke test target not found: {abs_target}")

    # 1. Valid scientific script (numpy + parselmouth + matplotlib figure + table)
    raw_ok, (res_ok, _logs_ok, err_ok) = _run_worker_invocation(
        abs_target,
        _SMOKE_VALID_SCRIPT,
        timeout=timeout,
    )
    if raw_ok.get("status") != "ok" or err_ok is not None:
        raise RuntimeError(f"Valid smoke script failed for {abs_target}: {err_ok}")
    if not isinstance(res_ok, list) or len(res_ok) != 2:
        raise RuntimeError(f"Unexpected smoke script result structure for {abs_target}: {res_ok!r}")

    table_res, fig_res = res_ok
    if not isinstance(table_res, TableResult) or table_res.rows != [[200.0, 0.05]]:
        raise RuntimeError(f"Unexpected table result for {abs_target}: {getattr(table_res, 'rows', None)!r}")
    if not isinstance(fig_res, FigureResult) or not isinstance(fig_res.fig, SerializedFigure):
        raise RuntimeError(f"Unexpected figure result for {abs_target}: {fig_res!r}")

    png_buf = io.BytesIO()
    fig_res.fig.savefig(png_buf, format="png")
    if not png_buf.getvalue().startswith(b"\x89PNG"):
        raise RuntimeError(f"Serialized figure did not produce valid PNG bytes for {abs_target}")

    # 2. Disallowed script must be rejected inside the worker (defense-in-depth)
    raw_bad, (res_bad, _logs_bad, err_bad) = _run_worker_invocation(
        abs_target,
        _SMOKE_BLOCKED_SCRIPT,
        timeout=timeout,
    )
    if raw_bad.get("status") != "error" or res_bad is not None or not err_bad:
        raise RuntimeError(f"Disallowed script was not rejected by worker {abs_target}: {raw_bad!r}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Smoke test frozen PhonTracer executables in --phontracer-script-worker mode."
    )
    parser.add_argument(
        "targets",
        nargs="+",
        help="Path(s) to frozen executable(s) or entrypoint .py script(s).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=45.0,
        help="Per-invocation timeout in seconds (default: 45).",
    )
    args = parser.parse_args(argv)

    for target in args.targets:
        smoke_test_target(target, timeout=args.timeout)
        print(f"[OK] Frozen script worker smoke test passed: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
