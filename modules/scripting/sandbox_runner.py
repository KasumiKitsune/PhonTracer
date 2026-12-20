# -*- coding: utf-8 -*-
"""
PhonTracer 自定义脚本 AST 安全沙箱检查、声明式 PARAMS 解析与后台线程运行器。
"""

import ast
import builtins
import os
import shutil
import stat
import string
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import types
import matplotlib
matplotlib.use("Agg", force=True)

from .meta_parser import strip_markdown_code_fence
from .safe_proxies import (
    ALLOWED_IMPORT_ROOTS,
    FORBIDDEN_REEXPORT_MODULE_NAMES,
    is_allowed_module_name,
    wrap_module_proxy,
)

_ALLOWED_IMPORT_ROOTS = ALLOWED_IMPORT_ROOTS

_FORBIDDEN_IMPORT_ROOTS = {
    "os",
    "sys",
    "subprocess",
    "seaborn",
    "plotly",
    "requests",
    "shutil",
    "socket",
    "pathlib",
    "urllib",
    "http",
    "ctypes",
    "multiprocessing",
}

ALLOWED_BUILTINS = {
    "ArithmeticError": ArithmeticError,
    "AssertionError": AssertionError,
    "AttributeError": AttributeError,
    "Exception": Exception,
    "False": False,
    "IndexError": IndexError,
    "KeyError": KeyError,
    "LookupError": LookupError,
    "None": None,
    "RuntimeError": RuntimeError,
    "StopIteration": StopIteration,
    "True": True,
    "TypeError": TypeError,
    "ValueError": ValueError,
    "ZeroDivisionError": ZeroDivisionError,
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "callable": callable,
    "chr": chr,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "format": format,
    "int": int,
    "isinstance": isinstance,
    "issubclass": issubclass,
    "iter": iter,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "next": next,
    "object": object,
    "ord": ord,
    "pow": pow,
    "range": range,
    "repr": repr,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "type": type,
    "zip": zip,
}

# 明确移除 getattr / hasattr 以免通过反射逃逸沙箱
ALLOWED_BUILTINS.pop("getattr", None)
ALLOWED_BUILTINS.pop("hasattr", None)
SAFE_BUILTINS = dict(ALLOWED_BUILTINS)
_SAFE_BUILTINS = SAFE_BUILTINS

_AST_FORBIDDEN_FUNCS = {
    "__import__",
    "compile",
    "eval",
    "exec",
    "getattr",
    "hasattr",
    "globals",
    "input",
    "locals",
    "open",
    "setattr",
    "delattr",
    "vars",
}

_AST_FORBIDDEN_OUTPUT_CALLS = {
    "dump",
    "imsave",
    "save",
    "savefig",
    "savetxt",
    "savez",
    "savez_compressed",
    "to_csv",
    "to_excel",
    "to_feather",
    "to_file",
    "to_hdf",
    "to_parquet",
    "to_pickle",
    "to_sql",
    "write",
    "write_bytes",
    "write_text",
    "writelines",
    "writestr",
}

_AST_FORBIDDEN_PANDAS_IO = {
    "read_csv",
    "read_excel",
    "read_feather",
    "read_fwf",
    "read_hdf",
    "read_html",
    "read_json",
    "read_orc",
    "read_parquet",
    "read_pickle",
    "read_sas",
    "read_spss",
    "read_sql",
    "read_sql_query",
    "read_sql_table",
    "read_stata",
    "read_table",
    "read_xml",
}

_AST_FORBIDDEN_PRIVATE_ATTRS = {
    "_cancel_event",
    "_teproj_path",
    "_logs",
    "_long_sound_cache",
    "_max_sound_cache",
    "_project_json_cache",
    "_zip_file",
    "_zip_member_lookup",
    "_zip_cache_token",
    "_get_open_zip_and_lookup",
    "_decode_wav_bytes_in_memory",
    "_read_audio_resource",
    "_load_sound_from_resource",
    "_project_item_for_snapshot",
    "_frame",
    "_tb",
    "_getframe",
}

# Standard library collections.namedtuple public methods intentionally use a
# leading single underscore to avoid field name collisions (e.g. BUG-S04).
# SafeScriptContextProxy / SafeModuleProxy / _SafeOSNamespace still reject all
# leading-underscore attributes at runtime.
_AST_ALLOWED_SINGLE_UNDERSCORE_ATTRS = frozenset({
    "_asdict",
    "_replace",
    "_fields",
    "_field_defaults",
    "_make",
})

_AST_FORBIDDEN_NAMES = (
    _AST_FORBIDDEN_FUNCS
    | _AST_FORBIDDEN_OUTPUT_CALLS
    | _AST_FORBIDDEN_PANDAS_IO
    | _AST_FORBIDDEN_PRIVATE_ATTRS
)


class _SafeOSPathNamespace:
    """受控的只读/纯路径操作包装器，绝不暴露 underlying os 或 sys 模块"""
    join = staticmethod(os.path.join)
    basename = staticmethod(os.path.basename)
    dirname = staticmethod(os.path.dirname)
    splitext = staticmethod(os.path.splitext)
    split = staticmethod(os.path.split)
    normpath = staticmethod(os.path.normpath)
    normcase = staticmethod(os.path.normcase)
    abspath = staticmethod(os.path.abspath)
    expanduser = staticmethod(os.path.expanduser)
    commonpath = staticmethod(os.path.commonpath)
    commonprefix = staticmethod(os.path.commonprefix)
    exists = staticmethod(os.path.exists)
    isfile = staticmethod(os.path.isfile)
    isdir = staticmethod(os.path.isdir)
    isabs = staticmethod(os.path.isabs)
    relpath = staticmethod(os.path.relpath)
    sep = os.path.sep
    altsep = os.path.altsep
    extsep = os.path.extsep
    pathsep = os.path.pathsep

    def __getattribute__(self, name):
        if name.startswith("_") or name in ("os", "sys"):
            raise AttributeError(f"安全限制: 禁止访问 '{name}'")
        return super().__getattribute__(name)


class _SafeOSNamespace:
    """受控 os 命名空间，仅提供受限制的只读 path 操作"""
    def __init__(self, path=None):
        self.path = _SafeOSPathNamespace()

    def __getattribute__(self, name):
        if name == "path":
            return object.__getattribute__(self, "path")
        raise AttributeError(f"安全限制: 禁止通过 os 访问 '{name}'，仅允许受控 os.path")


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0:
        raise ImportError("安全检查拦截：禁止使用相对导入")
    mod_name = str(name or "").strip()
    if mod_name == "parselmouth.praat" or mod_name.startswith("parselmouth.praat."):
        raise ImportError(
            "安全检查拦截：不允许导入 parselmouth.praat；请使用 ctx.load_item_sound 和 Sound.to_spectrogram 等受控接口。"
        )
    if not is_allowed_module_name(mod_name, allowed_roots=ALLOWED_IMPORT_ROOTS):
        raise ImportError(f"安全检查拦截：禁止在第一版脚本中导入库 '{mod_name}'")

    clean_fromlist = tuple(fromlist) if fromlist else ()
    for item in clean_fromlist:
        item_str = str(item)
        if item_str == "*":
            raise ImportError("安全检查拦截：禁止使用通配符导入 '*'")
        if item_str.startswith("_"):
            raise ImportError(f"安全检查拦截：禁止从 '{mod_name}' 导入私有成员 '{item_str}'")
        if mod_name == "parselmouth" and item_str == "praat":
            raise ImportError(
                "安全检查拦截：不允许导入 parselmouth.praat；请使用 ctx.load_item_sound 和 Sound.to_spectrogram 等受控接口。"
            )
        if item_str in FORBIDDEN_REEXPORT_MODULE_NAMES:
            raise ImportError(f"安全检查拦截：禁止从 '{mod_name}' 导入未授权模块 '{item_str}'")

    mod = builtins.__import__(mod_name, globals, locals, clean_fromlist, level)

    if clean_fromlist:
        for item in clean_fromlist:
            item_str = str(item)
            if hasattr(mod, item_str):
                attr = getattr(mod, item_str)
                if isinstance(attr, types.ModuleType):
                    resolved_name = getattr(attr, "__name__", "")
                    if not is_allowed_module_name(resolved_name, allowed_roots=ALLOWED_IMPORT_ROOTS):
                        raise ImportError(
                            f"安全检查拦截：禁止从 '{mod_name}' 导入未授权模块 '{item_str}' ({resolved_name})"
                        )

    return wrap_module_proxy(mod, allowed_roots=ALLOWED_IMPORT_ROOTS)


_PARAM_TYPE_ALIASES = {
    "choice": "choice",
    "select": "choice",
    "option": "choice",
    "enum": "choice",
    "int": "int",
    "integer": "int",
    "float": "float",
    "number": "float",
    "bool": "bool",
    "boolean": "bool",
    "str": "str",
    "string": "str",
    "text": "str",
}


def _coerce_single_param_value(raw_val, schema_item):
    p_type = schema_item.get("type", "str")
    default = schema_item.get("default")
    min_v = schema_item.get("min")
    max_v = schema_item.get("max")
    choices = schema_item.get("choices") or []

    if p_type == "choice":
        if not choices:
            return raw_val if raw_val is not None else default
        if raw_val in choices:
            return raw_val
        raw_str = str(raw_val).strip()
        for c in choices:
            if str(c).strip() == raw_str:
                return c
        return default if default in choices else choices[0]

    if p_type == "bool":
        if isinstance(raw_val, bool):
            return raw_val
        if isinstance(raw_val, (int, float)):
            return bool(raw_val)
        if isinstance(raw_val, str):
            s = raw_val.strip().lower()
            if s in ("true", "1", "yes", "y", "on", "是"):
                return True
            if s in ("false", "0", "no", "n", "off", "否", ""):
                return False
        return bool(default)

    if p_type == "int":
        try:
            val = int(round(float(raw_val)))
        except (TypeError, ValueError):
            val = int(default) if default is not None else 0
        if min_v is not None:
            val = max(int(min_v), val)
        if max_v is not None:
            val = min(int(max_v), val)
        return val

    if p_type == "float":
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            val = float(default) if default is not None else 0.0
        if min_v is not None:
            val = max(float(min_v), val)
        if max_v is not None:
            val = min(float(max_v), val)
        return val

    if raw_val is None:
        return str(default) if default is not None else ""
    return str(raw_val)


def extract_script_params_schema(code: str) -> list:
    """
    通过 AST 安全解析脚本顶部的 PARAMS = [...] 声明式参数列表。
    支持 type 为 "choice", "int", "float", "bool", "str"，
    提取并规范化 key, label, type, default, choices, min, max。
    """
    if not isinstance(code, str) or not code.strip():
        return []
    clean_code = strip_markdown_code_fence(code)
    try:
        tree = ast.parse(clean_code)
    except SyntaxError:
        return []

    raw_params_list = None
    for node in tree.body:
        value_node = None
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "PARAMS":
                    value_node = node.value
                    break
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == "PARAMS":
                value_node = node.value
        if value_node is not None:
            try:
                evaluated = ast.literal_eval(value_node)
                if isinstance(evaluated, (list, tuple)):
                    raw_params_list = list(evaluated)
            except Exception:
                pass

    if not raw_params_list:
        return []

    schema = []
    seen_keys = set()
    for item in raw_params_list:
        if not isinstance(item, dict):
            continue
        key = str(item.get("key") or "").strip()
        if not key or key in seen_keys:
            continue
        seen_keys.add(key)

        label = str(item.get("label") or key).strip() or key
        raw_choices = item.get("choices")
        choices = list(raw_choices) if isinstance(raw_choices, (list, tuple)) and len(raw_choices) > 0 else None

        raw_type = str(item.get("type") or "").strip().lower()
        p_type = _PARAM_TYPE_ALIASES.get(raw_type)
        if not p_type:
            if choices:
                p_type = "choice"
            else:
                def_v = item.get("default")
                if isinstance(def_v, bool):
                    p_type = "bool"
                elif isinstance(def_v, int):
                    p_type = "int"
                elif isinstance(def_v, float):
                    p_type = "float"
                else:
                    p_type = "str"

        min_v = item.get("min")
        max_v = item.get("max")
        if p_type == "int":
            try:
                min_v = int(min_v) if min_v is not None else None
            except (TypeError, ValueError):
                min_v = None
            try:
                max_v = int(max_v) if max_v is not None else None
            except (TypeError, ValueError):
                max_v = None
        elif p_type == "float":
            try:
                min_v = float(min_v) if min_v is not None else None
            except (TypeError, ValueError):
                min_v = None
            try:
                max_v = float(max_v) if max_v is not None else None
            except (TypeError, ValueError):
                max_v = None
        else:
            min_v = None
            max_v = None

        raw_default = item.get("default")
        if p_type == "choice":
            if not choices:
                choices = [raw_default] if raw_default is not None else [""]
            default_val = raw_default if raw_default in choices else choices[0]
        elif p_type == "bool":
            default_val = bool(raw_default) if raw_default is not None else False
        elif p_type == "int":
            base_def = min_v if min_v is not None else 0
            try:
                default_val = int(round(float(raw_default))) if raw_default is not None else base_def
            except (TypeError, ValueError):
                default_val = base_def
            if min_v is not None:
                default_val = max(min_v, default_val)
            if max_v is not None:
                default_val = min(max_v, default_val)
        elif p_type == "float":
            base_def = min_v if min_v is not None else 0.0
            try:
                default_val = float(raw_default) if raw_default is not None else base_def
            except (TypeError, ValueError):
                default_val = base_def
            if min_v is not None:
                default_val = max(min_v, default_val)
            if max_v is not None:
                default_val = min(max_v, default_val)
        else:
            default_val = str(raw_default) if raw_default is not None else ""

        schema.append({
            "key": key,
            "label": label,
            "type": p_type,
            "default": default_val,
            "choices": choices,
            "min": min_v,
            "max": max_v,
        })

    return schema


def get_default_script_params(code: str) -> dict:
    """提取脚本顶部的 PARAMS 默认参数字典 {key: default}。"""
    schema = extract_script_params_schema(code)
    return {item["key"]: item["default"] for item in schema}


def coerce_script_params(code_or_schema, params=None) -> dict:
    """将用户传入的 params 与脚本 PARAMS 默认值合并并按声明类型安全转换。"""
    if isinstance(code_or_schema, str):
        schema = extract_script_params_schema(code_or_schema)
    elif isinstance(code_or_schema, list):
        schema = code_or_schema
    else:
        schema = []

    schema_map = {item["key"]: item for item in schema if isinstance(item, dict) and "key" in item}
    resolved = {k: item.get("default") for k, item in schema_map.items()}
    if isinstance(params, dict):
        for k, v in params.items():
            if k in schema_map:
                resolved[k] = _coerce_single_param_value(v, schema_map[k])
            else:
                resolved[k] = v
    return resolved


GAUSSIAN_KDE_ERROR_MSG = (
    "安全检查拦截：禁止使用 scipy.stats.gaussian_kde（点数较多时易长时间占用后台线程）；"
    "请改用 np.histogram + scipy.ndimage.gaussian_filter，或使用 ax.hist2d / ax.hexbin。"
)


def _validate_format_template_literal(template_str):
    """
    Validate a literal str.format template so it cannot traverse attributes
    (e.g. `{0.__class__}`, `{x.attr}`) or subscripts (e.g. `{0[__globals__]}`).
    """
    formatter = string.Formatter()

    def _check(tpl, depth=0):
        if depth > 4:
            raise ValueError("安全检查拦截：格式化字符串嵌套过深")
        try:
            parsed = list(formatter.parse(tpl))
        except ValueError as exc:
            raise ValueError(f"格式化字符串语法错误：{exc}") from exc
        for _literal, field_name, format_spec, _conv in parsed:
            if field_name is not None:
                if "." in field_name or "[" in field_name or "]" in field_name:
                    raise ValueError(
                        f"安全检查拦截：禁止在 format 格式化字符串中使用属性或索引遍历 '{field_name}'"
                    )
                if field_name.startswith("_") or "__" in field_name:
                    raise ValueError(
                        f"安全限制: 禁止访问私有或双下划线属性 '{field_name}'"
                    )
            if format_spec:
                _check(format_spec, depth + 1)

    _check(template_str)


def check_script_safety(code):
    """
    通过 AST 抽象语法树检查脚本是否包含危险的 import、属性访问、格式化遍历或函数调用。
    """
    code = strip_markdown_code_fence(code)
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise ValueError(f"脚本语法错误：{e}")

    def call_name(node):
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            parent = call_name(node.value)
            return f"{parent}.{node.attr}" if parent else node.attr
        return ""

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            is_ctx_or_os_priv = (
                isinstance(node.value, ast.Name)
                and node.value.id in ("ctx", "os")
                and node.attr.startswith("_")
            )
            is_disallowed_private = (
                node.attr.startswith("_")
                and node.attr not in _AST_ALLOWED_SINGLE_UNDERSCORE_ATTRS
            )
            if is_ctx_or_os_priv or is_disallowed_private or node.attr in _AST_FORBIDDEN_PRIVATE_ATTRS:
                raise ValueError(f"安全限制: 禁止访问私有或双下划线属性 '{node.attr}'")
            if node.attr == "praat":
                raise ValueError(
                    "安全检查拦截：不允许访问 parselmouth.praat；请使用 ctx.load_item_sound 和 Sound.to_spectrogram 等受控接口。"
                )
            if node.attr in FORBIDDEN_REEXPORT_MODULE_NAMES:
                raise ValueError(f"安全检查拦截：禁止访问受限模块属性 '{node.attr}'")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                full_name = alias.name
                if full_name == "parselmouth.praat" or full_name.startswith("parselmouth.praat."):
                    raise ValueError(
                        "安全检查拦截：不允许导入 parselmouth.praat；请使用 ctx.load_item_sound 和 Sound.to_spectrogram 等受控接口。"
                    )
                if not is_allowed_module_name(full_name, allowed_roots=ALLOWED_IMPORT_ROOTS):
                    raise ValueError(f"安全检查拦截：禁止在第一版脚本中导入库 '{full_name}'")
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level != 0:
                raise ValueError("安全检查拦截：禁止使用相对导入")
            if node.module:
                if node.module == "parselmouth.praat" or node.module.startswith("parselmouth.praat."):
                    raise ValueError(
                        "安全检查拦截：第一版脚本不允许导入 parselmouth.praat；请使用 ctx.load_item_sound 和 Sound.to_spectrogram 等受控接口。"
                    )
                if not is_allowed_module_name(node.module, allowed_roots=ALLOWED_IMPORT_ROOTS):
                    raise ValueError(f"安全检查拦截：禁止在第一版脚本中导入库 '{node.module}'")
                for alias in node.names:
                    imported_name = alias.name
                    if imported_name == "*":
                        raise ValueError("安全检查拦截：禁止使用通配符导入 '*'")
                    if imported_name.startswith("_"):
                        raise ValueError(f"安全限制: 禁止导入私有或双下划线属性 '{imported_name}'")
                    if node.module == "parselmouth" and imported_name == "praat":
                        raise ValueError(
                            "安全检查拦截：第一版脚本不允许导入 parselmouth.praat；请使用 ctx.load_item_sound 和 Sound.to_spectrogram 等受控接口。"
                        )
                    if imported_name in FORBIDDEN_REEXPORT_MODULE_NAMES:
                        raise ValueError(
                            f"安全检查拦截：禁止从 '{node.module}' 导入未授权模块或属性 '{imported_name}'"
                        )
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "format_map":
                raise ValueError("安全检查拦截：禁止调用 format_map 进行格式化属性遍历")
            if isinstance(node.func, ast.Attribute) and node.func.attr == "format":
                if isinstance(node.func.value, ast.Constant) and isinstance(node.func.value.value, str):
                    _validate_format_template_literal(node.func.value.value)
                else:
                    raise ValueError(
                        "安全检查拦截：禁止对动态字符串或 str 类调用 .format()；请使用字面量模板或 f-string。"
                    )

            name = call_name(node.func)
            short_name = name.split(".")[-1] if name else ""
            if short_name in _AST_FORBIDDEN_FUNCS:
                raise ValueError(f"安全检查拦截：禁止在第一版脚本中调用系统函数 '{short_name}'")
            if short_name in _AST_FORBIDDEN_PANDAS_IO:
                raise ValueError(f"安全检查拦截：禁止在脚本中调用磁盘读取函数 '{short_name}'；请使用 ctx.dataset.to_point_table() 或 to_syllable_table()。")
            if short_name in _AST_FORBIDDEN_OUTPUT_CALLS:
                raise ValueError(f"安全检查拦截：禁止在脚本中直接调用输出/写入函数 '{short_name}'；请通过 ctx.figure(...) 或 ctx.table(...) 返回结果。")


validate_ast = check_script_safety


def _build_worker_command(request_path, response_path):
    """Build worker subprocess command compatible with both source and PyInstaller frozen builds."""
    if getattr(sys, "frozen", False):
        return [sys.executable, "--phontracer-script-worker", request_path, response_path]
    return [sys.executable, "-m", "modules.scripting.worker_main", request_path, response_path]


def _build_worker_env(work_dir, tmp_dir):
    """Build a stripped allowlisted environment for the isolated worker subprocess."""
    env = {
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
        "MPLBACKEND": "Agg",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "TMPDIR": tmp_dir,
        "TEMP": tmp_dir,
        "TMP": tmp_dir,
    }

    # Reuse a writable matplotlib cache dir to avoid rebuilding font cache per run
    mpl_cache = os.environ.get("MPLCONFIGDIR")
    if not mpl_cache:
        mpl_cache = os.path.join(tempfile.gettempdir(), "phontracer_mpl_cache")
        try:
            os.makedirs(mpl_cache, exist_ok=True)
        except OSError:
            mpl_cache = tmp_dir
    env["MPLCONFIGDIR"] = mpl_cache

    if sys.platform == "win32":
        for key in ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "PATH", "PROCESSOR_ARCHITECTURE"):
            val = os.environ.get(key)
            if val:
                env[key] = val
        env["USERPROFILE"] = work_dir
        env["HOME"] = work_dir
    else:
        for key in ("PATH", "LANG", "LC_ALL", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"):
            val = os.environ.get(key)
            if val:
                env[key] = val
        env["HOME"] = work_dir

    if not getattr(sys, "frozen", False):
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        env["PYTHONPATH"] = repo_root

    return env


_MAX_WORKER_STDERR_BYTES = 64 * 1024


def _start_bounded_stream_drain(stream, max_bytes=_MAX_WORKER_STDERR_BYTES):
    """
    Continuously drain a subprocess pipe on a daemon thread while keeping only
    the last `max_bytes` in memory, preventing pipe-buffer deadlocks and
    unbounded memory growth.
    """
    state = {"buf": bytearray(), "truncated": False}
    if stream is None:
        return None, state

    def _reader():
        buf = state["buf"]
        try:
            while True:
                chunk = stream.read(4096)
                if not chunk:
                    break
                if len(chunk) >= max_bytes:
                    buf[:] = chunk[-max_bytes:]
                    state["truncated"] = True
                else:
                    buf.extend(chunk)
                    excess = len(buf) - max_bytes
                    if excess > 0:
                        del buf[:excess]
                        state["truncated"] = True
        except Exception:
            pass
        finally:
            try:
                stream.close()
            except Exception:
                pass

    thread = threading.Thread(target=_reader, daemon=True)
    thread.start()
    return thread, state


def _terminate_process_cleanly(proc, grace_seconds=0.5):
    """Enforce strict OS process termination: terminate() then kill() if still alive."""
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
    except OSError:
        pass
    try:
        proc.wait(timeout=grace_seconds)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=2.0)
    except Exception:
        pass


def run_custom_script(code, dataset_items, timeout=30, cancel_event=None, teproj_path=None, params=None):
    """
    在隔离的子进程沙箱中运行自定义 Python 脚本。
    :param code: 脚本源码
    :param dataset_items: 只读数据集条目列表（或 DatasetSnapshot）
    :param timeout: 超时时间（秒）
    :param cancel_event: 线程取消事件对象（可选）
    :param teproj_path: 当前工程文件路径（可选，父进程仅提取受控临时音频句柄供子进程读取）
    :param params: 运行时覆盖参数字典（可选，自动合并脚本顶部 PARAMS 默认值）
    :return: (result, logs, error_message)
    """
    code = strip_markdown_code_fence(code)

    # 1. 静态安全检查（父进程快速拦截）
    try:
        check_script_safety(code)
    except Exception as e:
        return None, [f"安全检查失败: {e}"], str(e)

    # 2. 解析并合并脚本参数
    resolved_params = coerce_script_params(code, params)

    # 兼容传入 DatasetSnapshot 或 list
    if hasattr(dataset_items, "items") and isinstance(dataset_items.items, list):
        raw_items = list(dataset_items.items)
    else:
        raw_items = list(dataset_items or [])

    from ..storage.archive_security import ArchiveSecurityError
    from .ipc_protocol import (
        deserialize_script_response,
        dumps_ipc_json,
        loads_ipc_json,
        prepare_scoped_audio_handles,
    )

    run_dir = tempfile.mkdtemp(prefix="phontracer_script_sandbox_")
    proc = None
    stderr_thread = None
    try:
        work_dir = os.path.join(run_dir, "work")
        tmp_dir = os.path.join(run_dir, "tmp")
        audio_dir = os.path.join(run_dir, "audio")
        artifacts_dir = os.path.join(run_dir, "artifacts")
        os.makedirs(work_dir, exist_ok=True)
        os.makedirs(tmp_dir, exist_ok=True)
        os.makedirs(artifacts_dir, exist_ok=True)

        audio_manifest = None
        if teproj_path and os.path.exists(teproj_path):
            try:
                audio_manifest = prepare_scoped_audio_handles(teproj_path, raw_items, audio_dir)
            except ArchiveSecurityError as exc:
                return None, [f"工程归档安全校验失败: {exc}"], str(exc)

        request_path = os.path.join(run_dir, "request.json")
        response_path = os.path.join(run_dir, "response.json")
        cancel_file = os.path.join(run_dir, "cancel.flag")

        request_payload = {
            "code": code,
            "dataset_items": raw_items,
            "params": resolved_params,
            "timeout": float(timeout),
            "audio_dir": audio_dir if audio_manifest is not None else None,
            "audio_manifest": audio_manifest,
            "artifacts_dir": artifacts_dir,
            "cancel_file": cancel_file,
        }
        with open(request_path, "w", encoding="utf-8") as fh:
            fh.write(dumps_ipc_json(request_payload))

        cmd = _build_worker_command(request_path, response_path)
        env = _build_worker_env(work_dir, tmp_dir)

        popen_kwargs = {
            "cwd": work_dir,
            "env": env,
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.PIPE,
        }
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        proc = subprocess.Popen(cmd, **popen_kwargs)
        stderr_thread, stderr_state = _start_bounded_stream_drain(proc.stderr)

        deadline = time.monotonic() + max(0.1, float(timeout))
        poll_interval = 0.05
        cancelled = False
        timed_out = False

        while True:
            if proc.poll() is not None:
                break
            if cancel_event and cancel_event.is_set():
                cancelled = True
                try:
                    with open(cancel_file, "w", encoding="utf-8") as cf:
                        cf.write("1")
                except OSError:
                    pass
                _terminate_process_cleanly(proc)
                break
            if time.monotonic() >= deadline:
                timed_out = True
                _terminate_process_cleanly(proc)
                break
            time.sleep(poll_interval)

        if stderr_thread is not None:
            stderr_thread.join(timeout=1.0)

        if cancelled:
            return None, [], "运行已取消：隔离脚本工作进程已安全终止。"

        if timed_out:
            return None, [], f"运行超时：脚本执行时间超过了限时 {timeout} 秒，隔离脚本工作进程已被强制终止。"

        stderr_text = ""
        if stderr_state["buf"]:
            stderr_text = bytes(stderr_state["buf"]).decode("utf-8", errors="replace").strip()
            if stderr_state["truncated"] and stderr_text:
                stderr_text = f"...[stderr truncated]...\n{stderr_text}"

        if not os.path.isfile(response_path):
            detail = f"\n{stderr_text}" if stderr_text else ""
            return None, [], f"脚本运行出错：隔离工作进程异常退出（退出码 {proc.returncode}）。{detail}"

        try:
            with open(response_path, "r", encoding="utf-8") as fh:
                response_data = loads_ipc_json(fh.read())
            return deserialize_script_response(response_data, artifacts_dir)
        except Exception as exc:
            return None, [], f"脚本 IPC 响应校验失败：{exc}"
    finally:
        _terminate_process_cleanly(proc)
        if stderr_thread is not None and stderr_thread.is_alive():
            stderr_thread.join(timeout=0.5)
        if proc is not None and getattr(proc, "stderr", None) is not None:
            try:
                proc.stderr.close()
            except Exception:
                pass
        try:
            for root_d, _dirs, files in os.walk(run_dir):
                for fname in files:
                    fpath = os.path.join(root_d, fname)
                    try:
                        os.chmod(fpath, stat.S_IWRITE | stat.S_IREAD)
                    except OSError:
                        pass
        except OSError:
            pass
        shutil.rmtree(run_dir, ignore_errors=True)
