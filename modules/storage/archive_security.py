import hashlib
import os
import stat
import zipfile


class ArchiveSecurityError(ValueError):
    """ZIP 工程归档安全校验不通过时抛出的异常（继承自 ValueError 以保持向后兼容）。"""


MAX_ARCHIVE_MEMBERS = 100000
MAX_ARCHIVE_MEMBER_COUNT = MAX_ARCHIVE_MEMBERS
MAX_SINGLE_MEMBER_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB
MAX_TOTAL_UNCOMPRESSED_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB
MAX_ARCHIVE_MEMBER_BYTES = MAX_SINGLE_MEMBER_BYTES
MAX_ARCHIVE_SINGLE_MEMBER_BYTES = MAX_SINGLE_MEMBER_BYTES
MAX_ARCHIVE_TOTAL_BYTES = MAX_TOTAL_UNCOMPRESSED_BYTES
MAX_ARCHIVE_TOTAL_UNCOMPRESSED_BYTES = MAX_TOTAL_UNCOMPRESSED_BYTES
MAX_ARCHIVE_EXPANSION_RATIO = 500.0
MIN_ARCHIVE_EXPANSION_CHECK_BYTES = 16 * 1024 * 1024  # 16 MiB floor to avoid false positives on silence-padded WAVs / sparse NPZ caches
MAX_PROJECT_JSON_BYTES = 20 * 1024 * 1024
MAX_CACHE_MEMBER_BYTES = 64 * 1024 * 1024  # 64 MiB per .npz cache member
ARCHIVE_READ_CHUNK_BYTES = 64 * 1024  # 64 KiB streaming chunk size


def _check_expansion_ratio(uncompressed_bytes, compress_size, member_name=""):
    """校验解压体积与压缩体积之比，低于体积下限时跳过以避免小文件误报。"""
    ratio_limit = MAX_ARCHIVE_EXPANSION_RATIO
    if ratio_limit is None or ratio_limit <= 0:
        return
    if uncompressed_bytes <= 0 or uncompressed_bytes < MIN_ARCHIVE_EXPANSION_CHECK_BYTES:
        return
    if compress_size <= 0 or (uncompressed_bytes / compress_size) > ratio_limit:
        raise ArchiveSecurityError(f"归档成员压缩比超过安全上限: {member_name}")


def safe_resource_token(value, fallback, max_length=96):
    """把工程内 ID 转成跨平台安全的资源文件名片段，但不改动逻辑 ID。"""
    raw = str(value or "").strip()
    safe = "".join(
        "_" if ord(char) < 32 or char in '<>:"/\\|?*' else char
        for char in raw
    ).rstrip(" .")
    safe = safe or fallback
    if safe.split(".", 1)[0].upper() in {
        "CON", "PRN", "AUX", "NUL",
        *(f"COM{index}" for index in range(1, 10)),
        *(f"LPT{index}" for index in range(1, 10)),
    }:
        safe = f"_{safe}"
    if safe != raw or len(safe) > max_length:
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]
        prefix_length = max(1, max_length - len(digest) - 1)
        safe = f"{safe[:prefix_length].rstrip(' .') or fallback[:prefix_length]}_{digest}"
    else:
        safe = safe[:max_length]
    return safe


def normalize_archive_member_name(filename):
    """规范化并校验 ZIP 成员路径，返回规范化后的相对路径字符串。"""
    normalized = str(filename or "").replace("\\", "/")
    if not normalized:
        raise ArchiveSecurityError("工程文件包含空路径成员")
    parts = [part for part in normalized.split("/") if part not in ("", ".")]
    if not parts or normalized.startswith("/") or any(part == ".." for part in parts):
        raise ArchiveSecurityError("工程文件包含非法路径")
    for part in parts:
        if (
            any(ord(char) < 32 or char in '<>:"|?*' for char in part)
            or part.endswith((" ", "."))
            or part.split(".", 1)[0].upper() in {
                "CON", "PRN", "AUX", "NUL",
                *(f"COM{index}" for index in range(1, 10)),
                *(f"LPT{index}" for index in range(1, 10)),
            }
        ):
            raise ArchiveSecurityError("工程文件包含跨平台不兼容路径")
    return "/".join(parts)


def validate_project_archive_members(zip_file):
    infos = zip_file.infolist()
    if len(infos) > MAX_ARCHIVE_MEMBERS:
        raise ArchiveSecurityError(f"工程文件包含过多成员：{len(infos)} 个")

    seen = set()
    total_size = 0
    for member in infos:
        normalized = member.filename.replace("\\", "/")
        canonical_rel = normalize_archive_member_name(normalized)
        parts = canonical_rel.split("/")

        # Windows 与默认配置的 macOS 文件系统通常不区分大小写；按折叠后的
        # 规范路径去重，避免同一成员在解压时被静默覆盖。
        portable_key = "/".join(parts).casefold()
        if portable_key in seen:
            raise ArchiveSecurityError(f"工程文件包含重复成员：{normalized}")
        seen.add(portable_key)

        file_type = (member.external_attr >> 16) & 0o170000
        if file_type == stat.S_IFLNK:
            raise ArchiveSecurityError("工程文件不能包含符号链接")
        if member.file_size > MAX_SINGLE_MEMBER_BYTES:
            raise ArchiveSecurityError(f"归档成员体积超过安全上限: {normalized}")
        if not member.is_dir():
            _check_expansion_ratio(member.file_size, member.compress_size, normalized)
        total_size += member.file_size
        if total_size > MAX_TOTAL_UNCOMPRESSED_BYTES:
            raise ArchiveSecurityError("工程归档总解压体积超过安全上限")

    return infos


def safe_copy_zip_member_stream(
    source,
    target,
    member,
    *,
    max_member_bytes=None,
    max_total_bytes=None,
    total_written=0,
    check_ratio=True,
):
    """按固定分块流式复制 ZIP 成员并实时校验单文件体积、总体积与压缩比。"""
    normalized = member.filename.replace("\\", "/")
    member_limit = MAX_SINGLE_MEMBER_BYTES if max_member_bytes is None else min(int(max_member_bytes), MAX_SINGLE_MEMBER_BYTES)
    total_limit = MAX_TOTAL_UNCOMPRESSED_BYTES if max_total_bytes is None else min(int(max_total_bytes), MAX_TOTAL_UNCOMPRESSED_BYTES)

    file_written = 0
    while True:
        chunk = source.read(ARCHIVE_READ_CHUNK_BYTES)
        if not chunk:
            break
        file_written += len(chunk)
        total_written += len(chunk)
        if file_written > member_limit or total_written > total_limit:
            raise ArchiveSecurityError(f"解压数据超出安全上限: {normalized}")
        if check_ratio:
            _check_expansion_ratio(file_written, member.compress_size, normalized)
        target.write(chunk)
    return file_written, total_written


def safe_read_zip_member(zip_ref, member_or_name, max_bytes=None, check_ratio=True):
    """校验单个 ZIP 成员并按固定分块受限读取其字节内容，超限时立即抛出 ArchiveSecurityError。"""
    if isinstance(member_or_name, zipfile.ZipInfo):
        member = member_or_name
    else:
        member = zip_ref.getinfo(member_or_name)

    normalized = member.filename.replace("\\", "/")
    normalize_archive_member_name(normalized)

    file_type = (member.external_attr >> 16) & 0o170000
    if file_type == stat.S_IFLNK:
        raise ArchiveSecurityError("工程文件不能包含符号链接")

    limit = MAX_SINGLE_MEMBER_BYTES if max_bytes is None else min(max(0, int(max_bytes)), MAX_SINGLE_MEMBER_BYTES)
    if member.file_size > limit:
        raise ArchiveSecurityError(f"归档成员体积超过安全上限: {normalized}")
    if check_ratio and not member.is_dir():
        _check_expansion_ratio(member.file_size, member.compress_size, normalized)

    chunks = []
    total_read = 0
    with zip_ref.open(member, "r") as source:
        while True:
            remaining = limit - total_read
            to_read = min(ARCHIVE_READ_CHUNK_BYTES, remaining + 1)
            chunk = source.read(to_read)
            if not chunk:
                break
            total_read += len(chunk)
            if total_read > limit:
                raise ArchiveSecurityError(f"归档成员解压数据超出安全上限: {normalized}")
            if check_ratio:
                _check_expansion_ratio(total_read, member.compress_size, normalized)
            chunks.append(chunk)
    return b"".join(chunks)


def safe_extract_zip(zip_ref, destination):
    destination_abs = os.path.abspath(destination)
    infos = validate_project_archive_members(zip_ref)
    total_written = 0
    extracted_paths = []
    try:
        for member in infos:
            normalized = member.filename.replace("\\", "/")
            canonical_rel = normalize_archive_member_name(normalized)
            member_path = os.path.abspath(os.path.join(destination_abs, *canonical_rel.split("/")))
            if os.path.commonpath([member_path, destination_abs]) != destination_abs:
                raise ArchiveSecurityError("工程文件包含非法路径")
            if member.is_dir() or normalized.endswith("/"):
                os.makedirs(member_path, exist_ok=True)
                continue
            os.makedirs(os.path.dirname(member_path), exist_ok=True)
            with zip_ref.open(member, "r") as source, open(member_path, "wb") as target:
                extracted_paths.append(member_path)
                _, total_written = safe_copy_zip_member_stream(
                    source,
                    target,
                    member,
                    total_written=total_written,
                    check_ratio=True,
                )
    except Exception:
        for p in reversed(extracted_paths):
            try:
                if os.path.isfile(p):
                    os.remove(p)
            except OSError:
                pass
        raise
    return len(extracted_paths)


def resolve_workspace_path(path, workspace_dir):
    if not path:
        return path
    norm = str(path).replace("\\", "/")
    if norm.startswith("audio/") or norm.startswith("data/"):
        return os.path.join(workspace_dir, *norm.split("/"))
    if os.path.isabs(path):
        return path
    return os.path.join(workspace_dir, path)


def ensure_confined_path(base_dir, candidate_path):
    """校验导出路径是否严格位于目标目录内，越界时抛出 ArchiveSecurityError。"""
    if not base_dir or not str(base_dir).strip():
        raise ArchiveSecurityError("导出目标目录不能为空")
    base_abs = os.path.abspath(base_dir)
    candidate_abs = os.path.abspath(candidate_path)
    try:
        common = os.path.commonpath([candidate_abs, base_abs])
    except ValueError as exc:
        raise ArchiveSecurityError("导出路径超出目标目录安全范围") from exc
    if common != base_abs or candidate_abs == base_abs:
        raise ArchiveSecurityError("导出路径超出目标目录安全范围")
    return candidate_abs


def build_confined_export_path(
    base_dir,
    raw_name,
    suffix="",
    fallback="speaker",
    prefix="",
    max_length=96,
    used_names=None,
):
    """基于 safe_resource_token 构造安全导出路径，并强制限制在 base_dir 内。"""
    if not base_dir or not str(base_dir).strip():
        raise ArchiveSecurityError("导出目标目录不能为空")
    prefix_str = str(prefix or "")
    suffix_str = str(suffix or "")
    for part in (prefix_str, suffix_str):
        if any(ord(ch) < 32 or ch in "/\\" for ch in part):
            raise ArchiveSecurityError("导出文件名包含非法路径分隔符或控制字符")

    token = safe_resource_token(raw_name, fallback=fallback, max_length=max_length)
    filename = f"{prefix_str}{token}{suffix_str}"
    if used_names is not None:
        key = filename.casefold()
        if key in used_names:
            counter = 2
            while True:
                dedup_filename = f"{prefix_str}{token}_{counter}{suffix_str}"
                dedup_key = dedup_filename.casefold()
                if dedup_key not in used_names:
                    filename = dedup_filename
                    key = dedup_key
                    break
                counter += 1
        used_names.add(key)

    base_abs = os.path.abspath(base_dir)
    candidate = os.path.join(base_abs, filename)
    candidate_abs = ensure_confined_path(base_abs, candidate)
    if os.path.dirname(candidate_abs) != base_abs:
        raise ArchiveSecurityError("导出路径超出目标目录安全范围")
    return candidate_abs


def build_confined_prefixed_export_path(
    out_path,
    raw_name,
    default_ext="",
    fallback="speaker",
    max_length=96,
    used_names=None,
):
    """为非目录文件前缀导出分支构造安全路径，并限制在 out_path 所在父目录内。"""
    if not out_path or not str(out_path).strip():
        raise ArchiveSecurityError("导出目标路径不能为空")
    out_abs = os.path.abspath(out_path)
    parent_dir = os.path.dirname(out_abs)
    base_stem, ext = os.path.splitext(os.path.basename(out_abs))
    prefix = f"{base_stem}_" if base_stem else ""
    return build_confined_export_path(
        parent_dir,
        raw_name,
        suffix=ext or default_ext,
        fallback=fallback,
        prefix=prefix,
        max_length=max_length,
        used_names=used_names,
    )


__all__ = [
    "ArchiveSecurityError",
    "MAX_ARCHIVE_MEMBERS",
    "MAX_ARCHIVE_MEMBER_COUNT",
    "MAX_SINGLE_MEMBER_BYTES",
    "MAX_TOTAL_UNCOMPRESSED_BYTES",
    "MAX_ARCHIVE_MEMBER_BYTES",
    "MAX_ARCHIVE_SINGLE_MEMBER_BYTES",
    "MAX_ARCHIVE_TOTAL_BYTES",
    "MAX_ARCHIVE_TOTAL_UNCOMPRESSED_BYTES",
    "MAX_ARCHIVE_EXPANSION_RATIO",
    "MIN_ARCHIVE_EXPANSION_CHECK_BYTES",
    "MAX_PROJECT_JSON_BYTES",
    "MAX_CACHE_MEMBER_BYTES",
    "ARCHIVE_READ_CHUNK_BYTES",
    "safe_resource_token",
    "normalize_archive_member_name",
    "validate_project_archive_members",
    "safe_copy_zip_member_stream",
    "safe_read_zip_member",
    "safe_extract_zip",
    "resolve_workspace_path",
    "ensure_confined_path",
    "build_confined_export_path",
    "build_confined_prefixed_export_path",
]
