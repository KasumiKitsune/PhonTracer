# -*- coding: utf-8 -*-
"""
Isolated worker subprocess entry point for PhonTracer custom scripts.
Communicates with the parent process exclusively via non-pickle JSON + binary
artifact files.
"""

import math
import os
import sys
import traceback

import matplotlib
matplotlib.use("Agg", force=True)


def _apply_os_resource_limits(timeout_seconds):
    """Apply non-privileged POSIX resource limits where supported."""
    if os.name != "posix":
        return
    try:
        import resource
    except Exception:
        return

    # Disable core dumps
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except Exception:
        pass

    # Cap max file size written by worker (256 MB)
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
        limit_bytes = 256 * 1024 * 1024
        new_soft = limit_bytes if soft in (-1, resource.RLIM_INFINITY) else min(soft, limit_bytes)
        new_hard = hard if hard in (-1, resource.RLIM_INFINITY) else max(new_soft, min(hard, limit_bytes))
        resource.setrlimit(resource.RLIMIT_FSIZE, (new_soft, new_hard))
    except Exception:
        pass

    # Cap CPU time slightly above wall-clock timeout
    try:
        cpu_soft = max(5, int(math.ceil(float(timeout_seconds or 30))) + 5)
        cpu_hard = cpu_soft + 5
        soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
        if hard not in (-1, resource.RLIM_INFINITY):
            cpu_hard = min(cpu_hard, hard)
            cpu_soft = min(cpu_soft, cpu_hard)
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_soft, cpu_hard))
    except Exception:
        pass

    # Modest open-file descriptor cap
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        cap = 512
        if soft in (-1, resource.RLIM_INFINITY) or soft > cap:
            new_hard = hard if (hard not in (-1, resource.RLIM_INFINITY) and hard < cap) else (hard if hard not in (-1, resource.RLIM_INFINITY) else cap)
            new_soft = min(cap, new_hard)
            resource.setrlimit(resource.RLIMIT_NOFILE, (new_soft, new_hard))
    except Exception:
        pass


def _write_response(response_path, data):
    from .ipc_protocol import dumps_ipc_json
    tmp_path = response_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        fh.write(dumps_ipc_json(data))
    os.replace(tmp_path, response_path)


def run_worker(request_path, response_path):
    from .context import ScriptContext
    from .ipc_protocol import loads_ipc_json, serialize_script_results
    from .safe_proxies import SafeScriptContextProxy
    from .sandbox_runner import (
        SAFE_BUILTINS,
        _SafeOSNamespace,
        _safe_import,
        check_script_safety,
    )

    with open(request_path, "r", encoding="utf-8") as fh:
        request = loads_ipc_json(fh.read())

    code = str(request.get("code") or "")
    dataset_items = request.get("dataset_items") or []
    params = request.get("params") or {}
    timeout = request.get("timeout", 30)
    audio_dir = request.get("audio_dir")
    audio_manifest = request.get("audio_manifest")
    artifacts_dir = request.get("artifacts_dir")
    cancel_file = request.get("cancel_file")

    _apply_os_resource_limits(timeout)

    # Defense-in-depth AST check inside worker process
    try:
        check_script_safety(code)
    except Exception as exc:
        _write_response(
            response_path,
            {
                "status": "error",
                "logs": [f"安全检查失败: {exc}"],
                "error": str(exc),
                "traceback": None,
            },
        )
        return 0

    ctx = ScriptContext(
        dataset_items,
        cancel_event=None,
        teproj_path=None,
        params=params,
        _audio_dir=audio_dir,
        _audio_manifest=audio_manifest,
        _cancel_file=cancel_file,
    )
    ctx_proxy = SafeScriptContextProxy(ctx)

    def custom_print(*args, sep=" ", end="\n"):
        msg = sep.join(str(a) for a in args) + end
        ctx.log(msg.rstrip("\r\n"))

    safe_globals = {
        "ctx": ctx_proxy,
        "print": custom_print,
        "os": _SafeOSNamespace(),
        "__builtins__": {
            **SAFE_BUILTINS,
            "__import__": _safe_import,
            "print": custom_print,
        },
    }

    import matplotlib.pyplot as plt

    try:
        compiled = compile(code, "<custom_script>", "exec")
        exec(compiled, safe_globals)

        if "run" not in safe_globals:
            raise ValueError("脚本中未定义 `def run(ctx):` 函数入口。")

        run_func = safe_globals["run"]
        if not callable(run_func):
            raise ValueError("`run` 必须是可调用的函数。")

        res = run_func(ctx_proxy)
        payload = serialize_script_results(res, artifacts_dir)
        _write_response(
            response_path,
            {
                "status": "ok",
                "logs": list(ctx._logs),
                "payload": payload,
            },
        )
    except SystemExit:
        _write_response(
            response_path,
            {
                "status": "error",
                "logs": list(ctx._logs),
                "error": "用户取消或脚本运行超时",
                "traceback": None,
            },
        )
    except Exception as exc:
        _write_response(
            response_path,
            {
                "status": "error",
                "logs": list(ctx._logs),
                "error": str(exc),
                "traceback": traceback.format_exc(),
            },
        )
    finally:
        try:
            ctx.close()
        except Exception:
            pass
        try:
            plt.close("all")
        except Exception:
            pass

    return 0


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) < 2:
        if sys.stderr is not None:
            sys.stderr.write("Usage: worker_main <request_json> <response_json>\n")
        return 2
    return run_worker(args[0], args[1])


if __name__ == "__main__":
    raise SystemExit(main())
