# -*- coding: utf-8 -*-
"""
PhonTracer Rust `tg-core` C-ABI 动态库桥接封装 (Layer 0 - 仅依赖 Python 标准库)

通过 `modules.core.paths` 定位平台动态库：
  - Windows: `modules/core/_native/tg_bridge.dll`
  - macOS:   `modules/core/_native/libtg_bridge.dylib`
  - Linux:   `modules/core/_native/libtg_bridge.so`

当动态库缺失或当前环境无法加载时，`is_tg_bridge_available()` 会优雅降级返回 `False`，
不会影响主程序启动与既有 Python 路径。
"""
from __future__ import annotations

import array
import ctypes
import json
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from modules.core.paths import get_asset_path, get_exe_dir, get_resource_root


class TgBridgeUnavailableError(RuntimeError):
    """当 Rust tg-bridge 动态库缺失、无法加载或缺少所需符号时抛出。"""


_NEURAL_SYMBOLS: Tuple[str, ...] = (
    "tg_bridge_detect_speech_vad_v2_json",
    "tg_bridge_align_split_seg_v2_json",
    "tg_bridge_snap_boundary_seg_v2_json",
)


_LIB_LOCK = threading.RLock()
_CACHED_LIB: Optional[ctypes.CDLL] = None
_CACHED_LIB_PATH: Optional[Path] = None
_CACHED_LOAD_ERROR: Optional[str] = None
_LOAD_ATTEMPTED: bool = False


def _platform_library_name() -> str:
    if sys.platform == "win32":
        return "tg_bridge.dll"
    if sys.platform == "darwin":
        return "libtg_bridge.dylib"
    return "libtg_bridge.so"


def _candidate_library_paths() -> List[Path]:
    """按优先级生成动态库候选路径（兼容源码态与 PyInstaller onedir/onefile）。"""
    lib_name = _platform_library_name()
    candidates: List[Path] = [
        # 1. PyInstaller _MEIPASS / 源码根目录下的标准约定路径
        get_resource_root() / "modules" / "core" / "_native" / lib_name,
        # 2. 同模块目录相对路径（直接 import modules.core.tg_bridge 时）
        Path(__file__).resolve().parent / "_native" / lib_name,
        # 3. 冻结模式下若库位于 exe 同级目录
        get_exe_dir() / "modules" / "core" / "_native" / lib_name,
        # 4. 资产目录兜底（利用 paths.get_asset_path）
        Path(get_asset_path("_native", lib_name)),
    ]
    seen = set()
    unique: List[Path] = []
    for path in candidates:
        key = str(path)
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def get_bridge_library_path() -> Optional[Path]:
    """返回已存在的 `tg_bridge` 动态库绝对路径；若未找到则返回 `None`。"""
    for candidate in _candidate_library_paths():
        if candidate.is_file():
            return candidate.resolve()
    return None


def _configure_library_signatures(lib: ctypes.CDLL) -> None:
    """绑定 C-ABI 符号签名；返回指针一律使用 c_void_p 以便安全调用 free。"""
    lib.tg_bridge_version.argtypes = []
    lib.tg_bridge_version.restype = ctypes.c_void_p

    lib.tg_bridge_models_info_json.argtypes = []
    lib.tg_bridge_models_info_json.restype = ctypes.c_void_p

    lib.tg_bridge_parse_textgrid_json.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.tg_bridge_parse_textgrid_json.restype = ctypes.c_void_p

    lib.tg_bridge_free_string.argtypes = [ctypes.c_void_p]
    lib.tg_bridge_free_string.restype = None

    # 神经推理 C-ABI 符号可选绑定，确保旧版 DLL 仍可加载基础能力并优雅降级
    for sym_name in _NEURAL_SYMBOLS:
        fn = getattr(lib, sym_name, None)
        if fn is not None:
            fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_char_p]
            fn.restype = ctypes.c_void_p


def _reset_bridge_cache() -> None:
    """重置进程内加载缓存（供测试或热探测使用）。"""
    global _CACHED_LIB, _CACHED_LIB_PATH, _CACHED_LOAD_ERROR, _LOAD_ATTEMPTED
    with _LIB_LOCK:
        _CACHED_LIB = None
        _CACHED_LIB_PATH = None
        _CACHED_LOAD_ERROR = None
        _LOAD_ATTEMPTED = False


def _load_bridge_library() -> ctypes.CDLL:
    """懒加载并缓存 `tg_bridge` 动态库；不可用时抛出 TgBridgeUnavailableError。"""
    global _CACHED_LIB, _CACHED_LIB_PATH, _CACHED_LOAD_ERROR, _LOAD_ATTEMPTED
    with _LIB_LOCK:
        if _CACHED_LIB is not None:
            return _CACHED_LIB

        lib_path = get_bridge_library_path()
        if lib_path is None:
            _LOAD_ATTEMPTED = True
            _CACHED_LIB_PATH = None
            _CACHED_LOAD_ERROR = f"tg_bridge library ({_platform_library_name()}) not found"
            raise TgBridgeUnavailableError(_CACHED_LOAD_ERROR)

        if _LOAD_ATTEMPTED and _CACHED_LIB_PATH == lib_path and _CACHED_LOAD_ERROR:
            raise TgBridgeUnavailableError(_CACHED_LOAD_ERROR)

        _LOAD_ATTEMPTED = True
        _CACHED_LIB_PATH = lib_path
        try:
            lib = ctypes.CDLL(str(lib_path))
            _configure_library_signatures(lib)
        except Exception as exc:
            _CACHED_LOAD_ERROR = f"Failed to load tg_bridge from {lib_path}: {exc}"
            raise TgBridgeUnavailableError(_CACHED_LOAD_ERROR) from exc

        _CACHED_LIB = lib
        _CACHED_LOAD_ERROR = None
        return lib


def _consume_json_ptr(lib: ctypes.CDLL, raw_ptr: Optional[int]) -> Dict[str, Any]:
    """将 Rust 返回的 UTF-8 JSON 字符串指针解码为 dict，并保证释放内存。"""
    if not raw_ptr:
        raise RuntimeError("tg_bridge returned NULL JSON pointer")
    ptr = ctypes.c_void_p(raw_ptr)
    try:
        raw_bytes = ctypes.string_at(ptr)
        text = raw_bytes.decode("utf-8")
    finally:
        lib.tg_bridge_free_string(ptr)
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object from tg_bridge, got {type(parsed).__name__}")
    return parsed


def is_tg_bridge_available() -> bool:
    """检查 Rust `tg_bridge` 动态库是否可用；不可用时优雅降级返回 `False`。"""
    try:
        _load_bridge_library()
        return True
    except Exception:
        return False


def get_bridge_info() -> Dict[str, Any]:
    """获取 `tg_bridge` 版本与能力清单（调用 `tg_bridge_version`）。"""
    lib = _load_bridge_library()
    ptr = lib.tg_bridge_version()
    return _consume_json_ptr(lib, ptr)


def get_models_info() -> Dict[str, Any]:
    """初始化并校验内嵌 `SegNetV2` / `VadNetV2` `.tgnn v2` 模型元数据。"""
    lib = _load_bridge_library()
    ptr = lib.tg_bridge_models_info_json()
    return _consume_json_ptr(lib, ptr)


def parse_textgrid_bytes_via_bridge(raw_bytes: bytes) -> Dict[str, Any]:
    """
    通过 Rust `tg-core` 解析 Praat TextGrid/Collection 字节流并执行 QA 诊断。

    返回字典结构：
      - 成功：`{"ok": True, "sourceFormat": str, "textgrid": {...}, "diagnostics": [...]}`
      - 失败：`{"ok": False, "error": str}`
    """
    if isinstance(raw_bytes, (bytearray, memoryview)):
        raw_bytes = bytes(raw_bytes)
    if not isinstance(raw_bytes, bytes):
        raise TypeError(f"raw_bytes must be bytes-like, got {type(raw_bytes).__name__}")

    lib = _load_bridge_library()
    length = len(raw_bytes)
    if length == 0:
        ptr = lib.tg_bridge_parse_textgrid_json(None, 0)
    else:
        # 使用显式定长缓冲区传递，确保包含 \x00 字节（如 UTF-16BE 或 Binary Praat）不被截断
        buf = ctypes.create_string_buffer(raw_bytes, length)
        ptr = lib.tg_bridge_parse_textgrid_json(ctypes.cast(buf, ctypes.c_void_p), length)
    return _consume_json_ptr(lib, ptr)


def _as_float32_pointer(samples: Any) -> Tuple[ctypes.c_void_p, int, Any]:
    """
    将音频样本转为零拷贝（或最小拷贝）连续 `float32` 裸指针 `(ptr, length, owner)`。
    - 连续 1D `numpy.ndarray(dtype=float32)`：零拷贝直接取 `arr.ctypes.data`
    - `array.array('f')`：零拷贝直接取 `buffer_info()[0]`
    - 其他序列/数组（`float64` ndarray、`list`、`tuple`、`memoryview` 等）：转换为连续 `float32`
    返回值中的 `owner` 必须在 C-ABI 调用期间保持存活以防 GC 回收底层内存。
    """
    if samples is None:
        raise TypeError("samples must be a float32 array or numeric sequence, got None")

    # Duck-typed numpy.ndarray 检测（不引入 numpy 依赖，维持 Layer 0 轻量特性）
    if (
        hasattr(samples, "__array_interface__")
        and hasattr(samples, "ctypes")
        and hasattr(samples, "dtype")
        and hasattr(samples, "flags")
    ):
        arr = samples
        if getattr(arr, "ndim", 1) != 1:
            arr = arr.reshape(-1)
        if str(arr.dtype) != "float32":
            arr = arr.astype("float32", copy=False)
        if not arr.flags["C_CONTIGUOUS"]:
            arr = arr.copy(order="C")
        length = int(arr.size)
        if length == 0:
            return ctypes.c_void_p(0), 0, arr
        return ctypes.c_void_p(int(arr.ctypes.data)), length, arr

    if isinstance(samples, array.array):
        buf = samples if samples.typecode == "f" else array.array("f", samples)
        length = len(buf)
        if length == 0:
            return ctypes.c_void_p(0), 0, buf
        addr, _ = buf.buffer_info()
        return ctypes.c_void_p(addr), length, buf

    if isinstance(samples, (bytes, bytearray, str)):
        raise TypeError(f"samples must be a numeric sequence/array, got {type(samples).__name__}")

    buf = array.array("f", samples)
    length = len(buf)
    if length == 0:
        return ctypes.c_void_p(0), 0, buf
    addr, _ = buf.buffer_info()
    return ctypes.c_void_p(addr), length, buf


def _require_neural_symbol(lib: ctypes.CDLL, sym_name: str) -> Any:
    fn = getattr(lib, sym_name, None)
    if fn is None:
        raise TgBridgeUnavailableError(
            f"Loaded tg_bridge library does not export neural symbol '{sym_name}'"
        )
    return fn


def has_neural_capabilities() -> bool:
    """
    检查当前加载的 `tg_bridge` 动态库是否导出全部神经推理 C-ABI 符号
    (`vad_v2` / `seg_v2` / `snap_v2`)；DLL 缺失、损坏或为旧版时优雅降级返回 `False`。
    """
    try:
        lib = _load_bridge_library()
    except Exception:
        return False
    return all(getattr(lib, sym, None) is not None for sym in _NEURAL_SYMBOLS)


def detect_speech_segments_vad_v2(
    samples: Any,
    sample_rate: int,
    *,
    min_speech_sec: Optional[float] = None,
    min_silence_sec: Optional[float] = None,
    threshold: Optional[float] = None,
    options: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    通过 `TGrid-VAD 1.0` (`VadNetV2`) 执行零拷贝语音活动检测（内置 30s 分块 + 全局能量预扫描）。

    返回：
      - 成功：`{"ok": True, "segments": [[start, end], ...], "durationSec": float, "usedNeural": bool, "modelTag": str}`
      - 失败：`{"ok": False, "error": str}`
    """
    lib = _load_bridge_library()
    fn = _require_neural_symbol(lib, "tg_bridge_detect_speech_vad_v2_json")
    ptr, length, _owner = _as_float32_pointer(samples)

    payload: Dict[str, Any] = dict(options) if options else {}
    if min_speech_sec is not None:
        payload["minSpeechSec"] = float(min_speech_sec)
    if min_silence_sec is not None:
        payload["minSilenceSec"] = float(min_silence_sec)
    if threshold is not None:
        payload["threshold"] = float(threshold)

    opts_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload else b"{}"
    raw_ptr = fn(ptr, length, int(sample_rate), opts_bytes)
    return _consume_json_ptr(lib, raw_ptr)


def align_split_boundaries_seg_v2(
    samples: Any,
    sample_rate: int,
    *,
    unit_count: int,
    start_sec: float = 0.0,
    end_sec: Optional[float] = None,
    duration_weights: Optional[List[float]] = None,
    acoustic_classes: Optional[List[str]] = None,
    granularity: str = "syllable",
    allow_fallback: bool = True,
) -> Dict[str, Any]:
    """
    通过 `TGrid-AcouSeg 2.0` (`SegNetV2`) 在 `[start_sec, end_sec]` 内执行约束半马尔可夫声学切分对齐。
    建议调用方传入在 `[start_sec, end_sec]` 两侧各保留 `>= 0.65 s` 上下文缓冲的完整 `samples`。

    返回：
      - 成功：`{"ok": True, "boundaries": [float, ...], "charsBounds": [[s, e], ...], "confidence": float, "usedNeural": bool, "fallbackReason": str | None}`
      - 失败：`{"ok": False, "error": str}`
    """
    lib = _load_bridge_library()
    fn = _require_neural_symbol(lib, "tg_bridge_align_split_seg_v2_json")
    ptr, length, _owner = _as_float32_pointer(samples)

    request: Dict[str, Any] = {
        "startSec": float(start_sec),
        "unitCount": int(unit_count),
        "granularity": str(granularity),
        "allowFallback": bool(allow_fallback),
    }
    if end_sec is not None:
        request["endSec"] = float(end_sec)
    if duration_weights is not None:
        request["durationWeights"] = [float(w) for w in duration_weights]
    if acoustic_classes is not None:
        request["acousticClasses"] = [str(c) for c in acoustic_classes]

    req_bytes = json.dumps(request, ensure_ascii=False).encode("utf-8")
    raw_ptr = fn(ptr, length, int(sample_rate), req_bytes)
    return _consume_json_ptr(lib, raw_ptr)


def snap_boundary_to_acoustic_edge_seg_v2(
    samples: Any,
    sample_rate: int,
    *,
    target_time: float,
    min_time: float,
    max_time: float,
    max_snap_sec: float = 0.08,
) -> Dict[str, Any]:
    """
    通过 `TGrid-AcouSeg 2.0` 将目标边界时刻吸附至 `[min_time, max_time]` 内最近的显著声学边缘。

    返回：
      - 成功：`{"ok": True, "snappedTime": float, "originalTime": float, "deltaMs": float, "confidence": float, "snapped": bool}`
      - 失败：`{"ok": False, "error": str}`
    """
    lib = _load_bridge_library()
    fn = _require_neural_symbol(lib, "tg_bridge_snap_boundary_seg_v2_json")
    ptr, length, _owner = _as_float32_pointer(samples)

    request: Dict[str, Any] = {
        "targetTime": float(target_time),
        "minTime": float(min_time),
        "maxTime": float(max_time),
        "maxSnapSec": float(max_snap_sec),
    }
    req_bytes = json.dumps(request, ensure_ascii=False).encode("utf-8")
    raw_ptr = fn(ptr, length, int(sample_rate), req_bytes)
    return _consume_json_ptr(lib, raw_ptr)


__all__ = [
    "TgBridgeUnavailableError",
    "get_bridge_library_path",
    "is_tg_bridge_available",
    "has_neural_capabilities",
    "get_bridge_info",
    "get_models_info",
    "parse_textgrid_bytes_via_bridge",
    "detect_speech_segments_vad_v2",
    "align_split_boundaries_seg_v2",
    "snap_boundary_to_acoustic_edge_seg_v2",
]
