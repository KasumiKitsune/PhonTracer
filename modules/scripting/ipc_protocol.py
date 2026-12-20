# -*- coding: utf-8 -*-
"""
Non-pickle JSON + safe binary IPC protocol for isolated script worker execution.
"""

import io
import json
import math
import os
import stat
import zipfile

import numpy as np
from matplotlib.figure import Figure

from ..storage import archive_security
from ..storage.archive_security import (
    ArchiveSecurityError,
    ensure_confined_path,
    safe_copy_zip_member_stream,
    safe_read_zip_member,
    validate_project_archive_members,
)
from .models import (
    FigureResult,
    ProjectPatchResult,
    TableResult,
    _build_zip_member_lookup,
    _coerce_time,
    _normalize_audio_resource_path,
)

ALLOWED_FIGURE_FORMATS = ("png", "jpg", "jpeg", "svg", "pdf")
ALLOWED_RESULT_TYPES = frozenset({"figure", "table", "project_patch"})
_TYPE_TAG = "__pt_ipc_type__"


def encode_json_safe(obj):
    """
    Recursively convert Python / NumPy data structures into strict RFC-8259
    JSON-serializable structures without pickle.
    """
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        if math.isnan(obj):
            return {_TYPE_TAG: "nan"}
        if math.isinf(obj):
            return {_TYPE_TAG: "inf" if obj > 0 else "-inf"}
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        if math.isnan(val):
            return {_TYPE_TAG: "nan"}
        if math.isinf(val):
            return {_TYPE_TAG: "inf" if val > 0 else "-inf"}
        return val
    if isinstance(obj, np.ndarray):
        return encode_json_safe(obj.tolist())
    if isinstance(obj, tuple):
        return {_TYPE_TAG: "tuple", "items": [encode_json_safe(v) for v in obj]}
    if isinstance(obj, list):
        return [encode_json_safe(v) for v in obj]
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            key_str = str(k)
            if key_str == _TYPE_TAG:
                raise ValueError("Forbidden IPC tag key in payload")
            out[key_str] = encode_json_safe(v)
        return out
    return str(obj)


def decode_json_safe(obj):
    """Reverse `encode_json_safe` back into safe Python primitives/lists/dicts/tuples."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, list):
        return [decode_json_safe(v) for v in obj]
    if isinstance(obj, dict):
        tag = obj.get(_TYPE_TAG)
        if tag is not None:
            if tag == "nan":
                return float("nan")
            if tag == "inf":
                return float("inf")
            if tag == "-inf":
                return float("-inf")
            if tag == "tuple":
                items = obj.get("items")
                if not isinstance(items, list):
                    raise ValueError("Malformed tuple IPC payload")
                return tuple(decode_json_safe(v) for v in items)
            raise ValueError(f"Unsupported IPC value tag: {tag!r}")
        return {str(k): decode_json_safe(v) for k, v in obj.items()}
    raise ValueError(f"Unsupported JSON decoded type: {type(obj).__name__}")


def dumps_ipc_json(payload):
    """Serialize payload to strict JSON text (no NaN/Infinity literals, no pickle)."""
    return json.dumps(encode_json_safe(payload), ensure_ascii=False, allow_nan=False)


def loads_ipc_json(text):
    """Deserialize strict JSON text produced by `dumps_ipc_json`."""
    raw = json.loads(text)
    return decode_json_safe(raw)


def _validate_artifact_filename(filename):
    """Ensure an artifact filename is a plain basename with no path traversal."""
    if not isinstance(filename, str) or not filename:
        raise ValueError("Invalid artifact filename")
    if "/" in filename or "\\" in filename or ".." in filename or os.path.isabs(filename):
        raise ValueError(f"Unsafe artifact filename rejected: {filename!r}")
    if os.path.basename(filename) != filename:
        raise ValueError(f"Unsafe artifact filename rejected: {filename!r}")
    return filename


class SerializedFigure(Figure):
    """
    Lightweight Matplotlib Figure subclass backed by pre-rendered binary
    figure bytes returned from the isolated worker subprocess.
    Compatible with `fig.savefig(...)`, `isinstance(fig, Figure)`, and `plt.close(fig)`.
    """

    def __init__(self, artifacts=None, preview_png=None, fig_key=None):
        # Intentionally skip heavy Figure canvas/renderer allocation;
        # isinstance(self, Figure) and plt.close(self) both work cleanly.
        self._artifacts = dict(artifacts or {})
        self._preview_png = preview_png
        self._fig_key = fig_key

    def _merge_artifacts(self, artifacts=None, preview_png=None):
        if artifacts:
            self._artifacts.update(artifacts)
        if preview_png and not self._preview_png:
            self._preview_png = preview_png

    def savefig(self, fname, dpi=None, format=None, bbox_inches=None, **kwargs):
        fmt = None
        if format:
            fmt = str(format).strip().lower().lstrip(".")
        elif isinstance(fname, (str, os.PathLike)):
            _, ext = os.path.splitext(os.fspath(fname))
            if ext:
                fmt = ext.lower().lstrip(".")
        if not fmt:
            fmt = "png"

        if fmt == "jpg" and "jpg" not in self._artifacts and "jpeg" in self._artifacts:
            fmt = "jpeg"
        elif fmt == "jpeg" and "jpeg" not in self._artifacts and "jpg" in self._artifacts:
            fmt = "jpg"

        data = None
        if fmt == "png" and dpi == 200 and self._preview_png is not None:
            data = self._preview_png
        elif fmt in self._artifacts:
            data = self._artifacts[fmt]
        elif fmt == "png" and self._preview_png is not None:
            data = self._preview_png

        if data is None:
            raise ValueError(f"序列化图表不包含格式 '{fmt}' 的预渲染数据（可用格式: {sorted(self._artifacts.keys())}）")

        if isinstance(fname, (str, os.PathLike)):
            with open(fname, "wb") as fh:
                fh.write(data)
        elif hasattr(fname, "write"):
            fname.write(data)
        else:
            raise TypeError(f"Unsupported savefig target: {type(fname).__name__}")


def prepare_scoped_audio_handles(teproj_path, dataset_items, audio_dir):
    """
    Extract ONLY audio resources referenced by `dataset_items` from `teproj_path`
    into `audio_dir` as read-only scoped temporary files and return an
    `audio_manifest` dict for the worker subprocess.
    """
    if not teproj_path or not os.path.exists(teproj_path):
        return None

    os.makedirs(audio_dir, exist_ok=True)
    with zipfile.ZipFile(teproj_path, "r") as zf:
        validate_project_archive_members(zf)
        try:
            raw_proj = safe_read_zip_member(
                zf,
                "project.json",
                max_bytes=archive_security.MAX_PROJECT_JSON_BYTES,
            )
        except KeyError:
            return None
        project_data = json.loads(raw_proj.decode("utf-8"))
        member_lookup = _build_zip_member_lookup(zf)
        speakers = project_data.get("speakers", {}) or {}

        extracted_resources = {}  # norm_audio_path -> scoped filename
        manifest = {"by_pair": {}, "by_item": {}}
        total_written = len(raw_proj)
        if total_written > archive_security.MAX_TOTAL_UNCOMPRESSED_BYTES:
            raise ArchiveSecurityError("工程归档总解压体积超过安全上限")

        def _sanitize_audio_suffix(norm_path):
            raw_ext = os.path.splitext(norm_path)[1].lower()
            if (
                raw_ext.startswith(".")
                and 1 < len(raw_ext) <= 10
                and raw_ext[1:].isalnum()
            ):
                return raw_ext
            return ".wav"

        def _extract_resource(rel_path):
            nonlocal total_written
            norm_path = _normalize_audio_resource_path(rel_path)
            if norm_path in extracted_resources:
                return extracted_resources[norm_path]
            member_name = member_lookup.get(norm_path)
            if not member_name:
                return None

            member_info = (
                member_name
                if isinstance(member_name, zipfile.ZipInfo)
                else zf.getinfo(member_name)
            )
            file_type = (member_info.external_attr >> 16) & 0o170000
            if file_type == stat.S_IFLNK:
                raise ArchiveSecurityError("工程文件不能包含符号链接")

            suffix = _sanitize_audio_suffix(norm_path)
            scoped_name = f"audio_{len(extracted_resources)}{suffix}"
            dst_path = ensure_confined_path(audio_dir, os.path.join(audio_dir, scoped_name))
            try:
                with zf.open(member_info, "r") as source, open(dst_path, "wb") as target:
                    _, total_written = safe_copy_zip_member_stream(
                        source,
                        target,
                        member_info,
                        max_member_bytes=archive_security.MAX_SINGLE_MEMBER_BYTES,
                        max_total_bytes=archive_security.MAX_TOTAL_UNCOMPRESSED_BYTES,
                        total_written=total_written,
                        check_ratio=True,
                    )
            except Exception:
                try:
                    if os.path.exists(dst_path):
                        os.remove(dst_path)
                except OSError:
                    pass
                raise
            try:
                os.chmod(dst_path, stat.S_IREAD | stat.S_IRUSR)
            except OSError:
                pass
            extracted_resources[norm_path] = scoped_name
            return scoped_name

        # Determine which items to expose (items present in dataset_items, or all if empty)
        allowed_item_ids = set()
        for it in (dataset_items or []):
            if isinstance(it, dict) and it.get("item_id"):
                allowed_item_ids.add(str(it.get("item_id")))

        for spk_id, spk in speakers.items():
            if not isinstance(spk, dict):
                continue
            items = spk.get("items", {}) or {}
            long_audio_path = spk.get("long_audio_path")
            for item_id, project_item in items.items():
                if not isinstance(project_item, dict):
                    continue
                if allowed_item_ids and str(item_id) not in allowed_item_ids:
                    continue

                item_path = project_item.get("path")
                if item_path:
                    try:
                        scoped_file = _extract_resource(item_path)
                    except ArchiveSecurityError:
                        raise
                    except ValueError:
                        scoped_file = None
                    is_long = False
                elif long_audio_path:
                    try:
                        scoped_file = _extract_resource(long_audio_path)
                    except ArchiveSecurityError:
                        raise
                    except ValueError:
                        scoped_file = None
                    is_long = True
                else:
                    scoped_file = None
                    is_long = False

                entry = {
                    "audio_file": scoped_file,
                    "start": _coerce_time(project_item.get("start"), 0.0) if project_item.get("start") is not None else None,
                    "end": _coerce_time(project_item.get("end"), 0.0) if project_item.get("end") is not None else None,
                    "is_long_audio": is_long,
                    "label": str(project_item.get("label") or ""),
                }
                pair_key = f"{spk_id}::{item_id}"
                manifest["by_pair"][pair_key] = entry
                if str(item_id) not in manifest["by_item"]:
                    manifest["by_item"][str(item_id)] = entry

    return manifest


def _resolve_figure_formats(fig_res):
    raw_fname = str(fig_res.filename or "custom_chart.png")
    _, ext = os.path.splitext(raw_fname)
    primary_fmt = ext.lower().lstrip(".") if ext else "png"
    if primary_fmt not in ALLOWED_FIGURE_FORMATS:
        primary_fmt = "png"

    fmts = []
    if fig_res.formats:
        for f in fig_res.formats:
            fc = str(f or "").strip().lower().lstrip(".")
            if fc in ALLOWED_FIGURE_FORMATS and fc not in fmts:
                fmts.append(fc)
    if not fmts:
        fmts = [primary_fmt]
    elif primary_fmt not in fmts:
        fmts.append(primary_fmt)
    return fmts


def serialize_script_results(res, artifacts_dir):
    """
    Serialize `run(ctx)` return value into non-pickle IPC payload plus binary
    figure files in `artifacts_dir`.
    """
    if res is None:
        return {"result_is_list": False, "is_none": True, "items": []}

    is_list = isinstance(res, (list, tuple))
    raw_items = list(res) if is_list else [res]
    os.makedirs(artifacts_dir, exist_ok=True)

    serialized_items = []
    for idx, item in enumerate(raw_items):
        if item is None:
            continue
        if isinstance(item, FigureResult):
            if item.fig is None or not hasattr(item.fig, "savefig"):
                raise ValueError("FigureResult.fig 必须是有效的 Matplotlib Figure 对象。")
            save_dpi = int(getattr(item, "dpi", None) or 300)
            formats_to_render = _resolve_figure_formats(item)
            artifact_files = {}
            for fmt in formats_to_render:
                fname = f"fig_{idx}.{fmt}"
                fpath = os.path.join(artifacts_dir, fname)
                item.fig.savefig(fpath, format=fmt, dpi=save_dpi, bbox_inches="tight")
                artifact_files[fmt] = fname

            preview_fname = f"fig_{idx}_preview.png"
            preview_path = os.path.join(artifacts_dir, preview_fname)
            item.fig.savefig(preview_path, format="png", dpi=200, bbox_inches="tight")

            serialized_items.append({
                "type": "figure",
                "filename": str(item.filename or f"custom_chart_{idx + 1}.png"),
                "title": str(item.title or "自定义图表"),
                "formats": list(item.formats) if item.formats is not None else None,
                "dpi": item.dpi,
                "fig_key": str(id(item.fig)),
                "artifacts": artifact_files,
                "preview_png": preview_fname,
            })
        elif isinstance(item, TableResult):
            rows = item.rows
            if hasattr(rows, "tolist"):
                rows = rows.tolist()
            else:
                rows = [list(r) if isinstance(r, (list, tuple)) else [r] for r in (rows or [])]
            cols = list(item.columns or [])
            serialized_items.append({
                "type": "table",
                "title": str(item.title or "自定义表格"),
                "columns": cols,
                "rows": rows,
            })
        elif isinstance(item, ProjectPatchResult):
            serialized_items.append({
                "type": "project_patch",
                "title": str(item.title or "数据处理脚本结果"),
                "description": str(item.description or ""),
                "operations": list(item.operations or []),
            })
        else:
            raise ValueError(
                f"不支持的脚本返回值类型: {type(item).__name__}；"
                "脚本只能返回 None、ctx.figure(...)、ctx.table(...)、ctx.project_patch(...) 或它们的列表。"
            )

    return {
        "result_is_list": is_list,
        "is_none": False,
        "items": serialized_items,
    }


def deserialize_script_response(response_data, artifacts_dir):
    """
    Strictly validate and reconstruct `(result, logs, error_message)` from
    non-pickle JSON IPC payload + binary figure artifacts.
    Rejects unexpected payload types and unsafe artifact paths.
    """
    if not isinstance(response_data, dict):
        raise ValueError("Invalid worker IPC response: expected JSON object")

    status = response_data.get("status")
    if status not in ("ok", "error"):
        raise ValueError(f"Invalid worker IPC status: {status!r}")

    raw_logs = response_data.get("logs", [])
    if not isinstance(raw_logs, list) or not all(isinstance(x, str) for x in raw_logs):
        raise ValueError("Invalid worker IPC logs payload")
    logs = list(raw_logs)

    if status == "error":
        err_msg = str(response_data.get("error") or "未知脚本错误")
        tb = response_data.get("traceback")
        if tb:
            return None, logs, f"脚本运行出错：\n{err_msg}\n\n堆栈信息：\n{tb}"
        return None, logs, f"脚本运行出错：{err_msg}"

    payload = response_data.get("payload")
    if not isinstance(payload, dict):
        raise ValueError("Invalid worker IPC payload")

    if payload.get("is_none"):
        return None, logs, None

    items = payload.get("items")
    if not isinstance(items, list):
        raise ValueError("Invalid worker IPC items list")

    fig_cache = {}
    reconstructed = []

    for entry in items:
        if not isinstance(entry, dict):
            raise ValueError("Invalid worker IPC result entry")
        rtype = entry.get("type")
        if rtype not in ALLOWED_RESULT_TYPES:
            raise ValueError(f"Rejected unexpected IPC payload type: {rtype!r}")

        if rtype == "figure":
            artifacts_map = entry.get("artifacts")
            if not isinstance(artifacts_map, dict) or not artifacts_map:
                raise ValueError("Invalid figure artifacts map in IPC payload")

            artifacts_bytes = {}
            for fmt, rel_fname in artifacts_map.items():
                fmt_clean = str(fmt).strip().lower().lstrip(".")
                if fmt_clean not in ALLOWED_FIGURE_FORMATS:
                    raise ValueError(f"Rejected unexpected figure format in IPC payload: {fmt!r}")
                safe_fname = _validate_artifact_filename(rel_fname)
                full_path = os.path.join(artifacts_dir, safe_fname)
                with open(full_path, "rb") as fh:
                    artifacts_bytes[fmt_clean] = fh.read()

            preview_bytes = None
            preview_fname = entry.get("preview_png")
            if preview_fname:
                safe_prev = _validate_artifact_filename(preview_fname)
                prev_path = os.path.join(artifacts_dir, safe_prev)
                if os.path.exists(prev_path):
                    with open(prev_path, "rb") as fh:
                        preview_bytes = fh.read()

            fig_key = entry.get("fig_key")
            if fig_key and fig_key in fig_cache:
                fig_obj = fig_cache[fig_key]
                fig_obj._merge_artifacts(artifacts_bytes, preview_bytes)
            else:
                fig_obj = SerializedFigure(
                    artifacts=artifacts_bytes,
                    preview_png=preview_bytes,
                    fig_key=fig_key,
                )
                if fig_key:
                    fig_cache[fig_key] = fig_obj

            reconstructed.append(
                FigureResult(
                    fig_obj,
                    filename=str(entry.get("filename") or "custom_chart.png"),
                    title=str(entry.get("title") or "自定义图表"),
                    formats=entry.get("formats"),
                    dpi=entry.get("dpi"),
                )
            )
        elif rtype == "table":
            cols = entry.get("columns")
            rows = entry.get("rows")
            if not isinstance(cols, list) or not isinstance(rows, list):
                raise ValueError("Invalid table payload in IPC response")
            reconstructed.append(
                TableResult(
                    rows,
                    cols,
                    title=str(entry.get("title") or "自定义表格"),
                )
            )
        elif rtype == "project_patch":
            ops = entry.get("operations")
            if not isinstance(ops, list):
                raise ValueError("Invalid project_patch payload in IPC response")
            reconstructed.append(
                ProjectPatchResult(
                    ops,
                    title=str(entry.get("title") or "数据处理脚本结果"),
                    description=str(entry.get("description") or ""),
                )
            )

    if payload.get("result_is_list"):
        return reconstructed, logs, None
    return (reconstructed[0] if reconstructed else None), logs, None
