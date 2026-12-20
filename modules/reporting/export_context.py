# -*- coding: utf-8 -*-
"""
Internal per-export archive context sharing one open ZipFile, normalized member index,
cached SHA-256 hash, cached WAV parameters, per-export NPZ cache, item inspection cache,
and per-speaker acoustic statistics cache.
"""
import zipfile
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Set, Tuple

from ..storage.archive_security import validate_project_archive_members
from . import item_inspector

__all__ = ["ArchiveExportContext"]

MAX_NPZ_CACHE_ENTRIES = 256


class _BoundedNpzCache(OrderedDict):
    """Per-export LRU cache for decoded read-only NPZ arrays."""

    def __init__(self, max_entries: int = MAX_NPZ_CACHE_ENTRIES) -> None:
        super().__init__()
        self.max_entries = max(1, int(max_entries))

    def __getitem__(self, key):
        val = super().__getitem__(key)
        self.move_to_end(key)
        return val

    def __setitem__(self, key, value) -> None:
        if key in self:
            self.move_to_end(key)
        super().__setitem__(key, value)
        while len(self) > self.max_entries:
            self.popitem(last=False)


def _freeze_params_key(params: Optional[Dict[str, Any]]) -> Tuple[Tuple[str, Any], ...]:
    if not isinstance(params, dict):
        return ()
    items: List[Tuple[str, Any]] = []
    for k in sorted(params.keys(), key=str):
        v = params[k]
        if isinstance(v, (str, int, float, bool, type(None))):
            items.append((str(k), v))
        else:
            items.append((str(k), repr(v)))
    return tuple(items)


class ArchiveExportContext:
    """Single-pass per-export context for .teproj reporting and bundle exports.

    Lifecycle: callers should use this as a context manager (or call ``clear()``
    when done) so cached NumPy arrays and archive handles are never retained
    beyond a single export run.
    """

    def __init__(
        self,
        teproj_path: Optional[str] = None,
        zip_ref: Optional[zipfile.ZipFile] = None,
        *,
        owns_zip: bool = False,
    ) -> None:
        self.teproj_path: Optional[str] = teproj_path
        self.zip_ref: Optional[zipfile.ZipFile] = zip_ref
        self._owns_zip: bool = owns_zip
        self._validated: bool = False
        self._infos: Optional[List[zipfile.ZipInfo]] = None
        self._member_map: Optional[Dict[str, str]] = None
        self._member_names: Optional[Set[str]] = None
        self._file_hash: Optional[str] = None
        self._wav_params: Optional[Dict[str, Tuple[int, int, int]]] = None
        self.npz_cache: Dict[Tuple[str, str], Tuple[Optional[Dict[str, Any]], str]] = _BoundedNpzCache()
        self.item_inspection_cache: Dict[
            Tuple[str, str, Tuple[Tuple[str, Any], ...]], Tuple[Any, Any, str, str, Tuple[str, ...]]
        ] = {}
        self.speaker_stats_cache: Dict[
            Tuple[str, str], Tuple[List[Dict[str, Any]], Dict[str, Any]]
        ] = {}

    @classmethod
    def open(cls, teproj_path: str) -> "ArchiveExportContext":
        """Open a .teproj archive once and return an owning context."""
        zip_ref = zipfile.ZipFile(teproj_path, "r")
        return cls(teproj_path=teproj_path, zip_ref=zip_ref, owns_zip=True)

    def __enter__(self) -> "ArchiveExportContext":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        """Close the owned ZipFile (if any) and release all cached data."""
        zip_ref = self.zip_ref
        if self._owns_zip and zip_ref is not None:
            try:
                zip_ref.close()
            finally:
                self.zip_ref = None
                self._owns_zip = False
        self.clear()

    def clear(self) -> None:
        """Release all per-export caches so no NumPy arrays are retained."""
        self.npz_cache.clear()
        self.item_inspection_cache.clear()
        self.speaker_stats_cache.clear()
        self._infos = None
        self._member_map = None
        self._member_names = None
        self._wav_params = None
        self._validated = False

    def ensure_validated(self) -> List[zipfile.ZipInfo]:
        """Run validate_project_archive_members once and index members from infos."""
        if self.zip_ref is None:
            return []
        if not self._validated:
            infos = validate_project_archive_members(self.zip_ref)
            self._infos = infos
            self._member_map = {
                info.filename.replace("\\", "/"): info.filename for info in infos
            }
            self._member_names = set(self._member_map.keys())
            self._validated = True
        return self._infos if self._infos is not None else []

    def get_infos(self) -> List[zipfile.ZipInfo]:
        return self.ensure_validated()

    def get_member_map(self) -> Dict[str, str]:
        if self._member_map is None:
            if self.zip_ref is None:
                self._member_map = {}
                self._member_names = set()
            elif self._infos is not None:
                self._member_map = {
                    info.filename.replace("\\", "/"): info.filename
                    for info in self._infos
                }
                self._member_names = set(self._member_map.keys())
            else:
                self._member_map = {
                    name.replace("\\", "/"): name for name in self.zip_ref.namelist()
                }
                self._member_names = set(self._member_map.keys())
        return self._member_map

    def get_member_names(self) -> Set[str]:
        if self._member_names is None:
            self.get_member_map()
        return self._member_names if self._member_names is not None else set()

    def get_file_hash(self, teproj_path: Optional[str] = None) -> str:
        if self._file_hash is None:
            target = teproj_path or self.teproj_path
            if target:
                self._file_hash = item_inspector.calculate_sha256(target)
            else:
                self._file_hash = "无法计算指纹"
        return self._file_hash

    def get_wav_params(self) -> Dict[str, Tuple[int, int, int]]:
        if self._wav_params is None:
            if self.zip_ref is None:
                self._wav_params = {}
            else:
                self._wav_params = item_inspector.extract_project_wav_params(
                    self.zip_ref,
                    member_map=self.get_member_map(),
                )
        return self._wav_params

    def get_or_inspect_item(
        self,
        spk_id: str,
        item_id: str,
        item: Dict[str, Any],
        params: Dict[str, Any],
        spk: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Any, Any, str, str, List[str]]:
        """Load cached NPZ data and run anomaly analysis once per (spk_id, item_id, params)."""
        key = (str(spk_id), str(item_id), _freeze_params_key(params))
        cached = self.item_inspection_cache.get(key)
        if cached is not None:
            pitch_data, formant_data, p_status, f_status, warnings_tuple = cached
            return pitch_data, formant_data, p_status, f_status, list(warnings_tuple)

        member_names = self.get_member_names() if self.zip_ref is not None else None
        member_map = self.get_member_map() if self.zip_ref is not None else None
        pitch_data, formant_data, p_status, f_status = item_inspector.load_item_cache_if_any(
            item,
            self.zip_ref,
            spk=spk,
            member_names=member_names,
            npz_cache=self.npz_cache,
            member_map=member_map,
        )
        item_warnings = item_inspector.analyze_item_anomalies(
            item, pitch_data, formant_data, params, p_status, f_status
        )
        warnings_tuple = tuple(item_warnings)
        self.item_inspection_cache[key] = (
            pitch_data,
            formant_data,
            p_status,
            f_status,
            warnings_tuple,
        )
        return pitch_data, formant_data, p_status, f_status, list(warnings_tuple)
