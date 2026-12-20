# -*- coding: utf-8 -*-
"""
Read-only module and ScriptContext proxy wrappers for hardened custom script execution.
"""

import types
import weakref

ALLOWED_IMPORT_ROOTS = {
    "collections",
    "itertools",
    "math",
    "matplotlib",
    "numpy",
    "pandas",
    "parselmouth",
    "re",
    "scipy",
    "statistics",
    "time",
    "warnings",
}

BLOCKED_MODULE_PREFIXES = (
    "parselmouth.praat",
)

FORBIDDEN_REEXPORT_MODULE_NAMES = frozenset({
    "os",
    "sys",
    "builtins",
    "__builtins__",
    "subprocess",
    "ctypes",
    "importlib",
    "shutil",
    "socket",
    "pathlib",
    "urllib",
    "http",
    "multiprocessing",
    "threading",
    "signal",
    "inspect",
    "gc",
    "code",
    "codeop",
    "runpy",
    "pty",
    "posix",
    "nt",
    "pickle",
    "marshal",
    "shelve",
    "tempfile",
    "glob",
    "fnmatch",
    "linecache",
    "traceback",
    "pdb",
    "bdb",
    "praat",
    "seaborn",
    "plotly",
    "requests",
})

# Store real targets outside instance __dict__ so reflection cannot inspect them.
_MODULE_PROXY_TARGETS = weakref.WeakKeyDictionary()
_MODULE_PROXY_CACHE = {}
_CONTEXT_PROXY_TARGETS = weakref.WeakKeyDictionary()


def is_allowed_module_name(mod_name, allowed_roots=None):
    """Return True iff dotted module path `mod_name` is permitted by the allowlist."""
    if not isinstance(mod_name, str) or not mod_name.strip():
        return False
    roots = ALLOWED_IMPORT_ROOTS if allowed_roots is None else allowed_roots
    parts = mod_name.split(".")
    if any(not p or p.startswith("_") for p in parts):
        return False
    if parts[0] not in roots:
        return False
    for blocked in BLOCKED_MODULE_PREFIXES:
        if mod_name == blocked or mod_name.startswith(blocked + "."):
            return False
    return True


class SafeModuleProxy:
    """
    Read-only proxy for an allowlisted Python module.
    Blocks private/dunder attributes, parselmouth.praat, and re-exported
    disallowed modules (e.g. os, sys, builtins, subprocess, ctypes, importlib).
    """

    def __init__(self, module, allowed_roots=None):
        if not isinstance(module, types.ModuleType):
            raise TypeError("SafeModuleProxy requires a module object")
        _MODULE_PROXY_TARGETS[self] = (module, allowed_roots)

    def __getattribute__(self, name):
        if not isinstance(name, str):
            raise AttributeError("安全限制: 非法的模块属性名")
        if name.startswith("_"):
            raise AttributeError(f"安全限制: 禁止访问模块私有或双下划线属性 '{name}'")
        if name == "praat":
            raise AttributeError("安全检查拦截：不允许访问 parselmouth.praat；请使用 ctx.load_item_sound 和 Sound.to_spectrogram 等受控接口。")
        if name in FORBIDDEN_REEXPORT_MODULE_NAMES:
            raise AttributeError(f"安全限制: 禁止通过模块访问受限属性 '{name}'")

        target_mod, allowed_roots = _MODULE_PROXY_TARGETS[self]
        val = getattr(target_mod, name)

        if isinstance(val, types.ModuleType):
            mod_name = getattr(val, "__name__", "")
            if not is_allowed_module_name(mod_name, allowed_roots=allowed_roots):
                raise AttributeError(f"安全限制: 禁止通过模块重导出访问未授权模块 '{mod_name}'")
            return wrap_module_proxy(val, allowed_roots=allowed_roots)

        return val

    def __setattr__(self, name, value):
        raise AttributeError("安全限制: 模块代理为只读对象，禁止修改属性")

    def __delattr__(self, name):
        raise AttributeError("安全限制: 模块代理为只读对象，禁止删除属性")

    def __repr__(self):
        target_mod, _ = _MODULE_PROXY_TARGETS[self]
        return f"<SafeModuleProxy '{getattr(target_mod, '__name__', 'unknown')}'>"

    def __dir__(self):
        target_mod, allowed_roots = _MODULE_PROXY_TARGETS[self]
        safe_names = []
        for attr in dir(target_mod):
            if attr.startswith("_") or attr == "praat" or attr in FORBIDDEN_REEXPORT_MODULE_NAMES:
                continue
            try:
                val = getattr(target_mod, attr)
                if isinstance(val, types.ModuleType):
                    if not is_allowed_module_name(getattr(val, "__name__", ""), allowed_roots=allowed_roots):
                        continue
            except Exception:
                continue
            safe_names.append(attr)
        return safe_names


def wrap_module_proxy(module, allowed_roots=None):
    """
    Wrap `module` in a cached read-only SafeModuleProxy so identity checks
    such as `ctx.parselmouth is parselmouth` continue to hold.
    """
    if module is None:
        return None
    if isinstance(module, SafeModuleProxy):
        return module
    if not isinstance(module, types.ModuleType):
        return module

    mod_name = getattr(module, "__name__", "")
    if not is_allowed_module_name(mod_name, allowed_roots=allowed_roots):
        raise ImportError(f"安全检查拦截：禁止访问未授权模块 '{mod_name}'")

    roots = ALLOWED_IMPORT_ROOTS if allowed_roots is None else allowed_roots
    roots_key = frozenset(roots)
    cache_key = (id(module), roots_key)
    cached = _MODULE_PROXY_CACHE.get(cache_key)
    if cached is not None:
        target_mod, _ = _MODULE_PROXY_TARGETS.get(cached, (None, None))
        if target_mod is module:
            return cached

    proxy = SafeModuleProxy(module, allowed_roots=allowed_roots)
    _MODULE_PROXY_CACHE[cache_key] = proxy
    return proxy


class SafeScriptContextProxy:
    """
    Read-only proxy for ScriptContext exposed to user scripts in `run(ctx)`.
    Prevents accessing private/dunder attributes even through aliased references
    while allowing public bound methods to execute against the real context.
    """

    def __init__(self, context):
        _CONTEXT_PROXY_TARGETS[self] = context

    def __getattribute__(self, name):
        if not isinstance(name, str) or name.startswith("_"):
            raise AttributeError(f"安全限制: 禁止访问私有或双下划线属性 '{name}'")
        target_ctx = _CONTEXT_PROXY_TARGETS[self]
        val = getattr(target_ctx, name)
        if isinstance(val, types.ModuleType):
            return wrap_module_proxy(val)
        return val

    def __setattr__(self, name, value):
        raise AttributeError("安全限制: 脚本上下文为只读代理，禁止修改属性")

    def __delattr__(self, name):
        raise AttributeError("安全限制: 脚本上下文为只读代理，禁止删除属性")

    def __repr__(self):
        return "<SafeScriptContextProxy>"
