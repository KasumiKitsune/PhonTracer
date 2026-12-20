import json
import math
import os
import shutil
import uuid
import zipfile
import numpy as np

from ..core.text_io import split_into_syllables
from ..dsp.sound_loader import repair_wav_header, load_compatible_sound
from .archive_security import (
    MAX_PROJECT_JSON_BYTES,
    safe_resource_token,
    validate_project_archive_members,
    resolve_workspace_path,
)

CURRENT_SCHEMA_VERSION = "1.0"
ENGINE_PROTOCOL_VERSION = "1.0"
SUPPORTED_PROJECT_VERSIONS = {"1.0"}


def to_list(val):
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        return [t.strip() for t in val.split(",") if t.strip()]
    return []


def to_dict(val):
    if isinstance(val, dict):
        return val
    return {}


def validate_project_version(state):
    version = str(state.get("version", "1.0"))
    if version not in SUPPORTED_PROJECT_VERSIONS:
        raise ValueError(f"不支持的工程版本：{version}")
    return version


def read_project_metadata_from_open_archive(zip_file, infos=None):
    if infos is None:
        infos = validate_project_archive_members(zip_file)
    info_by_name = {info.filename.replace("\\", "/"): info for info in infos}
    project_info = info_by_name.get("project.json")
    if project_info is None:
        raise ValueError("工程文件损坏：未找到 project.json")
    if project_info.file_size > MAX_PROJECT_JSON_BYTES:
        raise ValueError("工程文件中的 project.json 过大")

    with zip_file.open(project_info) as project_file:
        raw = project_file.read(MAX_PROJECT_JSON_BYTES + 1)
    if len(raw) > MAX_PROJECT_JSON_BYTES:
        raise ValueError("工程文件中的 project.json 过大")

    try:
        state = json.loads(raw.decode("utf-8"))
    except UnicodeDecodeError:
        state = json.loads(raw.decode("gb18030"))

    if not isinstance(state, dict):
        raise ValueError("工程文件损坏：project.json 顶层必须是对象")
    validate_project_version(state)
    return state, infos


def read_project_metadata_from_archive(zip_path):
    if not zipfile.is_zipfile(zip_path):
        raise ValueError("该文件不是有效的工程压缩包 (ZIP/teproj)")

    with zipfile.ZipFile(zip_path, "r") as zip_file:
        state, infos = read_project_metadata_from_open_archive(zip_file)

    return state, [info.filename.replace("\\", "/") for info in infos]


def normalize_independent_item_boundaries(item, duration, label=None):
    """为独立音频补齐并校正本地时间轴边界，返回是否发生修改。"""
    try:
        duration = float(duration)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(duration) or duration <= 0:
        return False

    changed = False

    def valid_pair(start, end, lower=0.0, upper=duration):
        try:
            start = float(start)
            end = float(end)
        except (TypeError, ValueError):
            return None
        tolerance = max(1e-6, duration * 1e-7)
        if not math.isfinite(start) or not math.isfinite(end):
            return None
        if start < lower - tolerance or end > upper + tolerance or start >= end:
            return None
        return max(lower, start), min(upper, end)

    local_pair = valid_pair(item.get("start"), item.get("end"))
    if local_pair is None:
        local_pair = (0.0, duration)
        changed = True
    start, end = local_pair
    if item.get("start") != start or item.get("end") != end:
        changed = True
    item["start"], item["end"] = start, end

    for start_key, end_key, fallback in (
        ("raw_start", "raw_end", (start, end)),
        ("macro_start", "macro_end", (0.0, duration)),
    ):
        pair = valid_pair(item.get(start_key), item.get(end_key))
        if pair is None:
            pair = fallback
            changed = True
        if item.get(start_key) != pair[0] or item.get(end_key) != pair[1]:
            changed = True
        item[start_key], item[end_key] = pair

    item_label = label if label else (item.get("label") or item.get("word") or "")
    syllable_count = max(1, len(split_into_syllables(item_label)))
    old_bounds = item.get("chars_bounds")
    normalized_bounds = []
    if isinstance(old_bounds, (list, tuple)) and len(old_bounds) >= 1:
        previous_end = start
        is_valid = True
        temp_bounds = []
        for pair in old_bounds:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                is_valid = False
                break
            valid = valid_pair(pair[0], pair[1], start, end)
            if valid is None or valid[0] < previous_end - 1e-6:
                is_valid = False
                break
            temp_bounds.append([valid[0], valid[1]])
            previous_end = valid[1]
        if is_valid and temp_bounds:
            normalized_bounds = temp_bounds

    if not normalized_bounds:
        edges = np.linspace(start, end, syllable_count + 1).tolist()
        normalized_bounds = [[float(edges[i]), float(edges[i + 1])] for i in range(syllable_count)]
        changed = True
    elif not isinstance(old_bounds, (list, tuple)) or old_bounds != normalized_bounds:
        changed = True
    item["chars_bounds"] = normalized_bounds

    expected_splits_count = len(normalized_bounds) - 1
    old_splits = item.get("inner_splits")
    valid_splits = False
    if isinstance(old_splits, (list, tuple)) and len(old_splits) == expected_splits_count:
        valid_splits = True
        prev_s = start
        checked_splits = []
        for i, s_val in enumerate(old_splits):
            try:
                s = float(s_val)
            except (TypeError, ValueError):
                valid_splits = False
                break
            if not math.isfinite(s) or s < prev_s - 1e-6:
                valid_splits = False
                break
            left_bound = normalized_bounds[i]
            right_bound = normalized_bounds[i + 1]
            in_gap = (left_bound[1] - 1e-6 <= s <= right_bound[0] + 1e-6)
            in_span = (left_bound[0] - 1e-6 <= s <= right_bound[1] + 1e-6)
            if not (in_gap or in_span):
                valid_splits = False
                break
            checked_splits.append(s)
            prev_s = s

    if valid_splits:
        final_splits = checked_splits
    else:
        final_splits = [float(bound[1]) for bound in normalized_bounds[:-1]]

    if item.get("inner_splits") != final_splits:
        changed = True
    item["inner_splits"] = final_splits
    return changed


def _iter_state_resource_refs(state):
    for spk_id, spk_data in state.get("speakers", {}).items():
        if not isinstance(spk_data, dict):
            continue
        long_audio_rel = spk_data.get("long_audio_path")
        if long_audio_rel:
            yield spk_data, "long_audio_path", None, long_audio_rel

        long_pitch_rel = spk_data.get("long_pitch_data_file")
        if long_pitch_rel:
            yield spk_data, "long_pitch_data_file", None, long_pitch_rel

        for idx, p in enumerate(spk_data.get("pending_batch_paths", [])):
            if p:
                yield spk_data["pending_batch_paths"], idx, None, p

        for item_id, item in spk_data.get("items", {}).items():
            if not isinstance(item, dict):
                continue
            for key in ("path", "pitch_data_file", "formant_data_file"):
                path = item.get(key)
                if path:
                    yield item, key, None, path


def _resource_cache_key(path):
    return os.path.normcase(os.path.abspath(path))


def validate_project_structure(state, workspace_dir):
    speakers = state.get("speakers")
    if not isinstance(speakers, dict) or not speakers:
        raise ValueError("工程文件损坏：未找到发音人数据")

    speaker_ids = []
    for old_spk_id, spk_data in speakers.items():
        if not isinstance(spk_data, dict):
            raise ValueError(f"工程文件损坏：发音人 {old_spk_id} 数据格式错误")
        speaker_id = spk_data.get("id", old_spk_id)
        if not isinstance(speaker_id, str) or not speaker_id:
            raise ValueError(f"工程文件损坏：发音人 {old_spk_id} 的 ID 格式错误")
        speaker_ids.append(speaker_id)
        pending_batch_paths = spk_data.get("pending_batch_paths", [])
        if not isinstance(pending_batch_paths, list):
            raise ValueError(f"工程文件损坏：发音人 {old_spk_id} 的批量音频路径格式错误")
        items = spk_data.get("items", {})
        if not isinstance(items, dict):
            raise ValueError(f"工程文件损坏：发音人 {old_spk_id} 的条目格式错误")
        if any(not isinstance(item, dict) for item in items.values()):
            raise ValueError(f"工程文件损坏：发音人 {old_spk_id} 的条目内容格式错误")
    if len(set(speaker_ids)) != len(speaker_ids):
        raise ValueError("工程文件损坏：存在重复的发音人 ID")

    audio_paths = set()
    cache_paths = {}
    workspace_abs = os.path.abspath(workspace_dir)
    for _owner, key, _index, rel_path in _iter_state_resource_refs(state):
        normalized = str(rel_path).replace("\\", "/")
        if not normalized.startswith(("audio/", "data/")):
            raise ValueError(f"工程资源路径必须位于 audio/ 或 data/：{rel_path}")
        file_path = resolve_workspace_path(rel_path, workspace_dir=workspace_dir)
        file_path_abs = os.path.abspath(file_path)
        try:
            if os.path.commonpath([file_path_abs, workspace_abs]) != workspace_abs:
                raise ValueError(f"工程资源路径越界：{rel_path}")
        except ValueError:
            raise ValueError(f"工程资源路径越界：{rel_path}")
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"工程文件缺少资源：{rel_path}")
        if normalized.startswith("audio/"):
            audio_paths.add(file_path)
        elif key in ("pitch_data_file", "long_pitch_data_file"):
            existing = cache_paths.get(file_path, ())
            cache_paths[file_path] = tuple(dict.fromkeys((*existing, "xs", "freqs")))
        elif key == "formant_data_file":
            existing = cache_paths.get(file_path, ())
            cache_paths[file_path] = tuple(dict.fromkeys((*existing, "xs", "f1", "f2")))

    return audio_paths, cache_paths


def validate_and_load_project_resources(state, workspace_dir, *, decode_media=True, target_paths=None):
    audio_paths, cache_paths = validate_project_structure(state, workspace_dir)
    decoded = {"audio": {}, "caches": {}}
    if not decode_media:
        return decoded

    target_keys = None
    if target_paths is not None:
        target_keys = set()
        for target_path in target_paths:
            if not target_path:
                continue
            normalized = str(target_path).replace("\\", "/")
            if not os.path.isabs(target_path) and normalized.startswith(("audio/", "data/")):
                resolved = resolve_workspace_path(normalized, workspace_dir=workspace_dir)
            else:
                resolved = target_path
            target_keys.add(_resource_cache_key(resolved))

    for audio_path in sorted(audio_paths):
        cache_key = _resource_cache_key(audio_path)
        if target_keys is not None and cache_key not in target_keys:
            continue
        decoded["audio"][cache_key] = load_compatible_sound(audio_path)

    for cache_path, required_keys in cache_paths.items():
        cache_key = _resource_cache_key(cache_path)
        if target_keys is not None and cache_key not in target_keys:
            continue
        with np.load(cache_path, allow_pickle=False) as loaded:
            missing = [key for key in required_keys if key not in loaded]
            if missing:
                raise ValueError(f"工程缓存损坏：{os.path.basename(cache_path)} 缺少 {', '.join(missing)}")
            decoded["caches"][cache_key] = {k: loaded[k].copy() for k in loaded.files}

    return decoded


def validate_project_resources(state, workspace_dir):
    validate_and_load_project_resources(state, workspace_dir, decode_media=True)


def adapt_project_state(state: dict, workspace_dir: str):
    """确保工程状态符合规范，处理字表合并、ID对齐、长音频切片、音频重命名与缓存失效。"""
    warnings = []
    summary = {
        "merged_speakers": 0,
        "sliced_items": 0,
        "missing_items": 0,
        "downgraded_items": 0
    }

    # 1. 识别或重构 groups
    groups = state.get("groups", [])
    has_groups = isinstance(groups, list) and len(groups) > 0 and any(len(g.get("items", [])) > 0 for g in groups)

    global_slots = []
    groups_slots_map = {}

    if not has_groups:
        # 重构：旧 PhonTracer 工程以发音人条目为源进行合并
        active_spk_id = state.get("active_speaker_id")
        speakers = state.get("speakers", {})
        spk_ids = list(speakers.keys())

        ordered_spk_ids = []
        if active_spk_id in speakers:
            ordered_spk_ids.append(active_spk_id)
        for sid in spk_ids:
            if sid not in ordered_spk_ids:
                ordered_spk_ids.append(sid)

        slot_to_canonical = {}

        # 遍历所有发音人，收集词项语义并集并按原始顺序合并
        for spk_id in ordered_spk_ids:
            spk_data = speakers[spk_id]
            occ_counts = {}
            spk_slots = []
            for item_id, item_data in spk_data.get("items", {}).items():
                grp_name = item_data.get("group") or item_data.get("group_name") or "默认组"
                word_label = item_data.get("label") or item_data.get("word") or "未命名"
                key = (grp_name, word_label)
                occ = occ_counts.get(key, 0)
                occ_counts[key] = occ + 1
                slot = (grp_name, word_label, occ)
                spk_slots.append(slot)

                if slot not in slot_to_canonical:
                    global_slots.append(slot)
                    canonical_id = str(item_data.get("id") or item_id or "").strip()
                    if not canonical_id:
                        canonical_id = f"slot_{len(global_slots)}"
                    slot_to_canonical[slot] = {
                        "id": canonical_id,
                        "label": word_label,
                        "note": item_data.get("item_note") or item_data.get("note") or "",
                        "tags": to_list(item_data.get("item_tags") or item_data.get("tags") or []),
                        "aliases": to_list(item_data.get("item_aliases") or item_data.get("aliases") or []),
                        "meta": to_dict(item_data.get("item_meta") or item_data.get("meta") or {}),
                        "metadata_source": item_data.get("metadata_source") or "导入工程",
                        "group_name": grp_name,
                        "group_note": item_data.get("group_note") or "",
                        "group_tags": to_list(item_data.get("group_tags") or []),
                        "group_meta": to_dict(item_data.get("group_meta") or {}),
                    }
                else:
                    # 语义并集
                    canon = slot_to_canonical[slot]
                    # 合并标签与别名
                    for t_val in to_list(item_data.get("item_tags") or item_data.get("tags") or []):
                        if t_val not in canon["tags"]:
                            canon["tags"].append(t_val)
                    for a_val in to_list(item_data.get("item_aliases") or item_data.get("aliases") or []):
                        if a_val not in canon["aliases"]:
                            canon["aliases"].append(a_val)
                    # 合并 meta
                    other_meta = to_dict(item_data.get("item_meta") or item_data.get("meta") or {})
                    for mk, mv in other_meta.items():
                        if mk not in canon["meta"]:
                            canon["meta"][mk] = mv
                    other_group_meta = to_dict(item_data.get("group_meta") or {})
                    for mk, mv in other_group_meta.items():
                        if mk not in canon["group_meta"]:
                            canon["group_meta"][mk] = mv
                    # 检查备注冲突
                    other_note = item_data.get("item_note") or item_data.get("note") or ""
                    if other_note and other_note != canon["note"]:
                        warnings.append(f"词项 '{word_label}' (分组: '{grp_name}') 在发音人 {spk_data.get('name', spk_id)} 中的备注与主发音人不同")

            # 检查顺序差异
            indices = [global_slots.index(slot) for slot in spk_slots if slot in global_slots]
            if indices != sorted(indices):
                warnings.append(f"发音人 {spk_data.get('name', spk_id)} 词项顺序与规范顺序存在差异")

        # 检查发音人缺项 (缺失词项)
        for spk_id in ordered_spk_ids:
            spk_data = speakers[spk_id]
            spk_slots_set = set()
            occ_counts = {}
            for item_id, item_data in spk_data.get("items", {}).items():
                grp_name = item_data.get("group") or item_data.get("group_name") or "默认组"
                word_label = item_data.get("label") or item_data.get("word") or "未命名"
                key = (grp_name, word_label)
                occ = occ_counts.get(key, 0)
                occ_counts[key] = occ + 1
                spk_slots_set.add((grp_name, word_label, occ))

            for slot in global_slots:
                if slot not in spk_slots_set:
                    warnings.append(f"发音人 {spk_data.get('name', spk_id)} 缺少词项 '{slot[1]}' (分组: '{slot[0]}')")
                    summary["missing_items"] += 1

        # 构建规范 groups
        group_order = []
        grouped_items = {}
        for slot in global_slots:
            grp_name = slot[0]
            canon = slot_to_canonical[slot]
            if grp_name not in grouped_items:
                grouped_items[grp_name] = []
                group_order.append(grp_name)
            grouped_items[grp_name].append({
                "id": canon["id"],
                "label": canon["label"],
                "note": canon["note"],
                "tags": canon["tags"],
                "aliases": canon["aliases"],
                "meta": canon["meta"],
                "metadata_source": canon["metadata_source"]
            })

        groups = []
        for grp_name in group_order:
            grp_note = ""
            grp_tags = []
            grp_meta = {}
            for slot in global_slots:
                if slot[0] == grp_name:
                    canonical = slot_to_canonical[slot]
                    if not grp_note and canonical["group_note"]:
                        grp_note = canonical["group_note"]
                    for tag in canonical["group_tags"]:
                        if tag not in grp_tags:
                            grp_tags.append(tag)
                    for key, value in canonical["group_meta"].items():
                        if key not in grp_meta:
                            grp_meta[key] = value
            groups.append({
                "id": f"grp_{uuid.uuid4().hex[:8]}",
                "name": grp_name,
                "note": grp_note,
                "tags": grp_tags,
                "meta": grp_meta,
                "items": grouped_items[grp_name]
            })

        state["groups"] = groups
        summary["merged_speakers"] = len(ordered_spk_ids)

    # 建立 global_slots & groups_slots_map 从事实源 groups
    global_slots = []
    groups_slots_map = {}
    groups_ids_map = {}
    for group_idx, group in enumerate(state.get("groups", []), start=1):
        grp_name = group.get("name", "默认组")
        grp_note = group.get("note", "")
        grp_tags = group.get("tags", []) if isinstance(group.get("tags", []), list) else []
        grp_meta = group.get("meta", {}) if isinstance(group.get("meta", {}), dict) else {}
        occ_counts = {}
        for item_idx, item in enumerate(group.get("items", []), start=1):
            word_label = item.get("label") or item.get("word") or "未命名"
            occ = occ_counts.get(word_label, 0)
            occ_counts[word_label] = occ + 1
            slot = (grp_name, word_label, occ)
            global_slots.append(slot)

            raw_id = str(item.get("id") or "").strip()
            item_id = raw_id if raw_id else f"slot_{group_idx}_{item_idx}"
            item["id"] = item_id

            canonical_info = {
                "id": item_id,
                "label": word_label,
                "note": item.get("note", ""),
                "tags": item.get("tags", []),
                "aliases": item.get("aliases", []),
                "meta": item.get("meta", {}),
                "metadata_source": item.get("metadata_source", "导入字表"),
                "group_name": grp_name,
                "group_note": grp_note,
                "group_tags": grp_tags,
                "group_meta": grp_meta,
            }
            groups_slots_map[slot] = canonical_info
            groups_ids_map[item_id] = canonical_info
            if raw_id:
                groups_ids_map[raw_id] = canonical_info

    # 2. 规范化并对齐每个发音人的 items，执行录音转换
    for spk_id, spk_data in list(state.get("speakers", {}).items()):
        spk_name = spk_data.get("name", spk_id)
        safe_spk_id = safe_resource_token(spk_id, "speaker", 64)
        tab_mode = spk_data.get("tab_mode", "多条独立音频")
        old_items = spk_data.get("items", {})
        has_long_audio = bool(spk_data.get("long_audio_path"))
        # 当发音人存在 long_audio_path 时，即便部分词条拥有独立 path（如已做单条裁剪），整体仍保留长音频切片，不可强制退化为纯独立音频模式
        is_long_mode = "单条" in tab_mode or "长音频" in tab_mode or has_long_audio

        long_audio_abs = None
        long_source_sound = None
        long_audio_error = None
        if is_long_mode:
            long_audio_rel = spk_data.get("long_audio_path")
            if long_audio_rel:
                long_audio_abs = resolve_workspace_path(long_audio_rel, workspace_dir)
                if os.path.isfile(long_audio_abs):
                    try:
                        # 长音频只读取一次，避免按条目重复解析大文件。
                        long_source_sound = load_compatible_sound(long_audio_abs)
                    except Exception as exc:
                        long_audio_error = exc

        new_items = {}

        # 扫描发音人的条目，映射到规范字表 slot
        spk_occ = {}
        for old_id, item_data in old_items.items():
            grp_name = item_data.get("group") or item_data.get("group_name") or "默认组"
            word_label = item_data.get("label") or item_data.get("word") or "未命名"
            key = (grp_name, word_label)
            occ = spk_occ.get(key, 0)
            spk_occ[key] = occ + 1
            slot = (grp_name, word_label, occ)

            canonical_item = None
            if old_id in groups_ids_map:
                canonical_item = groups_ids_map[old_id]
            elif slot in groups_slots_map:
                canonical_item = groups_slots_map[slot]

            if canonical_item is not None:
                canonical_id = canonical_item["id"]

                # 转换已有录音
                has_own_path = bool(item_data.get("path"))
                if is_long_mode and not has_own_path:
                    # 长音频切片
                    start = item_data.get("macro_start")
                    end = item_data.get("macro_end")
                    if start is None or end is None:
                        start = item_data.get("start")
                        end = item_data.get("end")

                    sliced_successfully = False
                    if long_source_sound is not None and start is not None and end is not None:
                        try:
                            source_sound = long_source_sound
                            duration = source_sound.duration
                            if start < 0 or end > duration or start >= end:
                                raise ValueError(f"切分边界无效 [{start}, {end}], 音频总长: {duration:.2f}s")

                            safe_canonical_id = safe_resource_token(canonical_id, "item", 64)
                            dest_dir = os.path.join(workspace_dir, "audio", safe_spk_id)
                            os.makedirs(dest_dir, exist_ok=True)
                            dest_filename = f"{safe_spk_id}_{safe_canonical_id}.wav"
                            dest_path = os.path.join(dest_dir, dest_filename)
                            source_sound.extract_part(
                                from_time=float(start),
                                to_time=float(end),
                                preserve_times=False,
                            ).save(dest_path, "WAV")

                            item_data["path"] = f"audio/{safe_spk_id}/{dest_filename}"
                            slice_start = float(start)
                            slice_end = float(end)
                            duration_local = float(slice_end - slice_start)

                            def _clamp(val, low=0.0, high=duration_local):
                                return max(low, min(high, float(val)))

                            # 边界转换到单项音频本地时间轴，平移并保留人工精修
                            has_explicit_bounds = (item_data.get("start") is not None and item_data.get("end") is not None)
                            orig_s = item_data.get("start")
                            orig_e = item_data.get("end")
                            if has_explicit_bounds:
                                new_start = _clamp(float(orig_s) - slice_start)
                                new_end = _clamp(float(orig_e) - slice_start)
                                if new_start >= new_end:
                                    new_start, new_end = 0.0, duration_local
                            else:
                                new_start = 0.0
                                new_end = duration_local

                            item_data["start"] = new_start
                            item_data["end"] = new_end
                            item_data["macro_start"] = 0.0
                            item_data["macro_end"] = duration_local

                            orig_bounds = item_data.get("chars_bounds")
                            if isinstance(orig_bounds, (list, tuple)) and orig_bounds:
                                if len(orig_bounds) == 1 and not has_explicit_bounds:
                                    item_data["chars_bounds"] = [[0.0, duration_local]]
                                else:
                                    shifted_bounds = []
                                    for pair in orig_bounds:
                                        if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                                            bs = _clamp(float(pair[0]) - slice_start, new_start, new_end)
                                            be = _clamp(float(pair[1]) - slice_start, new_start, new_end)
                                            if be > bs:
                                                shifted_bounds.append([bs, be])
                                    if shifted_bounds:
                                        item_data["chars_bounds"] = shifted_bounds
                                    else:
                                        item_data["chars_bounds"] = [[new_start, new_end]]
                            else:
                                item_data["chars_bounds"] = [[new_start, new_end]]

                            orig_splits = item_data.get("inner_splits")
                            if isinstance(orig_splits, (list, tuple)) and orig_splits:
                                shifted_splits = []
                                for s in orig_splits:
                                    try:
                                        sv = _clamp(float(s) - slice_start, new_start, new_end)
                                        if new_start <= sv <= new_end:
                                            shifted_splits.append(sv)
                                    except (TypeError, ValueError):
                                        pass
                                if shifted_splits:
                                    item_data["inner_splits"] = sorted(shifted_splits)

                            item_data["source_segment"] = {
                                "path": spk_data.get("long_audio_path"),
                                "start": float(start),
                                "end": float(end),
                            }

                            # 迁移保留 .npz 缓存并将时间轴平移截取
                            c_pitch = item_data.get("pitch_data_file") or spk_data.get("long_pitch_data_file")
                            if c_pitch:
                                c_abs = resolve_workspace_path(c_pitch, workspace_dir)
                                if os.path.isfile(c_abs):
                                    try:
                                        with np.load(c_abs, allow_pickle=False) as loaded:
                                            if "xs" in loaded and "freqs" in loaded:
                                                xs = loaded["xs"]
                                                mask = (xs >= slice_start - 0.05) & (xs <= slice_end + 0.05)
                                                dest_c_rel = f"data/{safe_spk_id}_{safe_canonical_id}.npz"
                                                dest_c_abs = os.path.join(workspace_dir, dest_c_rel)
                                                os.makedirs(os.path.dirname(dest_c_abs), exist_ok=True)
                                                np.savez_compressed(dest_c_abs, xs=xs[mask] - slice_start, freqs=loaded["freqs"][mask])
                                                item_data["pitch_data_file"] = dest_c_rel
                                            else:
                                                item_data.pop("pitch_data_file", None)
                                    except Exception as exc:
                                        item_data.pop("pitch_data_file", None)
                                        warnings.append(f"词项 '{word_label}' (ID: {canonical_id}) 的基频缓存迁移跳过: {exc}")
                                else:
                                    item_data.pop("pitch_data_file", None)

                            c_formant = item_data.get("formant_data_file")
                            if c_formant:
                                c_abs = resolve_workspace_path(c_formant, workspace_dir)
                                if os.path.isfile(c_abs):
                                    try:
                                        with np.load(c_abs, allow_pickle=False) as loaded:
                                            if "xs" in loaded and "f1" in loaded and "f2" in loaded:
                                                xs = loaded["xs"]
                                                mask = (xs >= slice_start - 0.05) & (xs <= slice_end + 0.05)
                                                f_dict = {
                                                    "xs": xs[mask] - slice_start,
                                                    "f1": loaded["f1"][mask],
                                                    "f2": loaded["f2"][mask],
                                                }
                                                if "f3" in loaded:
                                                    f_dict["f3"] = loaded["f3"][mask]
                                                dest_f_rel = f"data/{safe_spk_id}_{safe_canonical_id}_formant.npz"
                                                dest_f_abs = os.path.join(workspace_dir, dest_f_rel)
                                                os.makedirs(os.path.dirname(dest_f_abs), exist_ok=True)
                                                np.savez_compressed(dest_f_abs, **f_dict)
                                                item_data["formant_data_file"] = dest_f_rel
                                            else:
                                                item_data.pop("formant_data_file", None)
                                    except Exception as exc:
                                        item_data.pop("formant_data_file", None)
                                        warnings.append(f"词项 '{word_label}' (ID: {canonical_id}) 的共振峰缓存迁移跳过: {exc}")
                                else:
                                    item_data.pop("formant_data_file", None)

                            for cache_key in (
                                "pitch_data", "formant_data", "preview_f0", "preview_formants",
                                "has_empty_data", "raw_start", "raw_end", "analysis_params", "analysis_state",
                            ):
                                item_data.pop(cache_key, None)

                            normalize_independent_item_boundaries(
                                item_data,
                                duration_local,
                                label=canonical_item["label"],
                            )

                            summary["sliced_items"] += 1
                            sliced_successfully = True
                        except Exception as e:
                            warnings.append(f"发音人 {spk_name} 词项 '{word_label}' (ID: {canonical_id}) 的长音频切片失败: {e}")
                            summary["downgraded_items"] += 1

                    elif long_audio_error is not None:
                        warnings.append(
                            f"发音人 {spk_name} 词项 '{word_label}' (ID: {canonical_id}) 的长音频切片失败: {long_audio_error}"
                        )
                        summary["downgraded_items"] += 1

                    if not sliced_successfully:
                        # 降级为未录制
                        item_data.pop("path", None)
                        for k in (
                            "start", "end", "macro_start", "macro_end", "pitch_data_file", "formant_data_file",
                            "pitch_data", "formant_data", "preview_f0", "preview_formants", "has_empty_data",
                            "raw_start", "raw_end", "chars_bounds", "inner_splits", "analysis_params", "analysis_state",
                        ):
                            item_data.pop(k, None)
                else:
                    # 独立音频重命名并映射
                    old_path_rel = item_data.get("path")
                    if old_path_rel:
                        safe_old_id = safe_resource_token(old_id, "item", 64)
                        safe_canonical_id = safe_resource_token(canonical_id, "item", 64)
                        # 寻找源 WAV 文件
                        src_wav = None
                        candidates = [
                            resolve_workspace_path(old_path_rel, workspace_dir),
                            os.path.join(workspace_dir, "audio", safe_spk_id, f"{safe_spk_id}_{safe_old_id}.wav"),
                            os.path.join(workspace_dir, "audio", f"{safe_spk_id}_{safe_old_id}.wav"),
                        ]
                        for c in candidates:
                            if os.path.isfile(c):
                                src_wav = c
                                break

                        if not src_wav:
                            suffix = f"{safe_spk_id}_{safe_old_id}.wav".lower()
                            for r, _, files in os.walk(os.path.join(workspace_dir, "audio")):
                                for f in files:
                                    if f.lower().endswith(suffix):
                                        src_wav = os.path.join(r, f)
                                        break
                                if src_wav:
                                    break

                        if src_wav:
                            dest_rel = f"audio/{safe_spk_id}/{safe_spk_id}_{safe_canonical_id}.wav"
                            dest_abs = os.path.join(workspace_dir, dest_rel)
                            if os.path.normpath(src_wav) != os.path.normpath(dest_abs):
                                os.makedirs(os.path.dirname(dest_abs), exist_ok=True)
                                shutil.copy2(src_wav, dest_abs)
                                try:
                                    os.remove(src_wav)
                                except OSError:
                                    pass
                            item_data["path"] = dest_rel

                            try:
                                independent_sound = load_compatible_sound(dest_abs)
                                normalize_independent_item_boundaries(
                                    item_data,
                                    independent_sound.duration,
                                    label=canonical_item["label"],
                                )
                            except Exception as exc:
                                item_data.pop("path", None)
                                for cache_key in (
                                    "pitch_data_file", "formant_data_file", "pitch_data", "formant_data",
                                    "preview_f0", "preview_formants", "has_empty_data",
                                ):
                                    item_data.pop(cache_key, None)
                                warnings.append(
                                    f"发音人 {spk_name} 词项 '{word_label}' (ID: {canonical_id}) 的独立音频读取失败: {exc}"
                                )
                                summary["downgraded_items"] += 1

                            # 同样重命名 pitch and formantNPZ cache files
                            for cache_key, cache_suffix in (("pitch_data_file", ".npz"), ("formant_data_file", "_formant.npz")):
                                c_path = item_data.get(cache_key)
                                if c_path:
                                    c_abs = resolve_workspace_path(c_path, workspace_dir)
                                    if os.path.isfile(c_abs):
                                        dest_cache_rel = f"data/{safe_spk_id}_{safe_canonical_id}{cache_suffix}"
                                        dest_cache_abs = os.path.join(workspace_dir, dest_cache_rel)
                                        if os.path.normpath(c_abs) != os.path.normpath(dest_cache_abs):
                                            os.makedirs(os.path.dirname(dest_cache_abs), exist_ok=True)
                                            shutil.copy2(c_abs, dest_cache_abs)
                                            try:
                                                os.remove(c_abs)
                                            except OSError:
                                                pass
                                        item_data[cache_key] = dest_cache_rel
                        else:
                            # 缺失音频降级为未录制
                            item_data.pop("path", None)
                            for k in ("pitch_data_file", "formant_data_file", "preview_f0", "has_empty_data"):
                                item_data.pop(k, None)
                            warnings.append(f"发音人 {spk_name} 词项 '{word_label}' (ID: {canonical_id}) 的独立音频文件缺失，已降级为未录制")
                            summary["downgraded_items"] += 1

                # 对齐元数据字段
                item_data["id"] = canonical_id
                item_data["label"] = canonical_item["label"]
                item_data["note"] = canonical_item["note"]
                item_data["tags"] = canonical_item["tags"]
                item_data["aliases"] = canonical_item["aliases"]
                item_data["meta"] = canonical_item["meta"]
                item_data["metadata_source"] = canonical_item["metadata_source"]
                item_data["group"] = grp_name
                for dead_k in (
                    "wordlist_version", "wordlist_title", "wordlist_note", "wordlist_tags",
                    "item_note", "item_tags", "item_aliases", "item_meta",
                    "group_note", "group_tags", "group_meta"
                ):
                    item_data.pop(dead_k, None)

                new_items[canonical_id] = item_data
            else:
                # 多余条目丢弃
                warnings.append(f"发音人 {spk_name} 的多余录音条目 {old_id} 已删除")

        # 补全缺项
        for slot in global_slots:
            canonical_item = groups_slots_map[slot]
            canonical_id = canonical_item["id"]
            if canonical_id not in new_items:
                new_items[canonical_id] = {
                    "id": canonical_id,
                    "label": canonical_item["label"],
                    "note": canonical_item["note"],
                    "tags": canonical_item["tags"],
                    "aliases": canonical_item["aliases"],
                    "meta": canonical_item["meta"],
                    "metadata_source": canonical_item["metadata_source"],
                    "group": canonical_item["group_name"],
                }
                summary["missing_items"] += 1

        spk_data["items"] = new_items
        spk_data["pending_batch_paths"] = list(dict.fromkeys(
            item["path"] for item in new_items.values()
            if isinstance(item, dict) and item.get("path")
        ))

        # 强制转换为多条独立音频
        spk_data["tab_mode"] = "多条独立音频"
        spk_data.pop("long_audio_path", None)
        spk_data.pop("pending_long_snd", None)
        spk_data.pop("current_macro_segments", None)
        spk_data.pop("manual_segments", None)

    # 3. 记录转换摘要和来源信息
    state["migration_info"] = {
        "version": "1.0",
        "source": "compatibility_converter",
        "warnings": warnings,
        "summary": summary
    }

    return state, warnings, summary


def prune_unreferenced_resources(state: dict, workspace_dir: str):
    """扫描 audio/ 与 data/ 文件夹，事务化删除未引用的音频及缓存文件，最后清理空文件夹。"""
    referenced = set()
    for spk_id, spk_data in state.get("speakers", {}).items():
        if not isinstance(spk_data, dict):
            continue
        long_audio = spk_data.get("long_audio_path")
        if long_audio:
            referenced.add(os.path.normpath(resolve_workspace_path(long_audio, workspace_dir)))
        long_pitch = spk_data.get("long_pitch_data_file")
        if long_pitch:
            referenced.add(os.path.normpath(resolve_workspace_path(long_pitch, workspace_dir)))
        for p in spk_data.get("pending_batch_paths", []):
            if p:
                referenced.add(os.path.normpath(resolve_workspace_path(p, workspace_dir)))
        for item_id, item_data in spk_data.get("items", {}).items():
            if not isinstance(item_data, dict):
                continue
            path = item_data.get("path")
            if path:
                referenced.add(os.path.normpath(resolve_workspace_path(path, workspace_dir)))
            pitch = item_data.get("pitch_data_file")
            if pitch:
                referenced.add(os.path.normpath(resolve_workspace_path(pitch, workspace_dir)))
            formant = item_data.get("formant_data_file")
            if formant:
                referenced.add(os.path.normpath(resolve_workspace_path(formant, workspace_dir)))

    for subdir in ("audio", "data"):
        dir_path = os.path.join(workspace_dir, subdir)
        if not os.path.exists(dir_path):
            continue
        for root, dirs, files in os.walk(dir_path, topdown=False):
            for file in files:
                file_path = os.path.normpath(os.path.join(root, file))
                if file.endswith(".tmp") or file.endswith(".temp"):
                    continue
                if file_path not in referenced:
                    try:
                        os.remove(file_path)
                    except OSError:
                        pass
            for d in dirs:
                sub_dir_path = os.path.join(root, d)
                try:
                    if not os.listdir(sub_dir_path):
                        os.rmdir(sub_dir_path)
                except OSError:
                    pass


class ProjectSchemaAdaptor:
    """工程版本校验、资源校验与跨版本/跨端模式迁移适配器。"""

    CURRENT_SCHEMA_VERSION = CURRENT_SCHEMA_VERSION
    ENGINE_PROTOCOL_VERSION = ENGINE_PROTOCOL_VERSION
    SUPPORTED_PROJECT_VERSIONS = SUPPORTED_PROJECT_VERSIONS

    validate_project_version = staticmethod(validate_project_version)
    read_project_metadata_from_archive = staticmethod(read_project_metadata_from_archive)
    normalize_independent_item_boundaries = staticmethod(normalize_independent_item_boundaries)
    validate_project_structure = staticmethod(validate_project_structure)
    validate_and_load_project_resources = staticmethod(validate_and_load_project_resources)
    validate_project_resources = staticmethod(validate_project_resources)
    adapt_project_state = staticmethod(adapt_project_state)
    prune_unreferenced_resources = staticmethod(prune_unreferenced_resources)
    migrate = staticmethod(adapt_project_state)


__all__ = [
    "CURRENT_SCHEMA_VERSION",
    "ENGINE_PROTOCOL_VERSION",
    "SUPPORTED_PROJECT_VERSIONS",
    "ProjectSchemaAdaptor",
    "to_list",
    "to_dict",
    "validate_project_version",
    "read_project_metadata_from_archive",
    "normalize_independent_item_boundaries",
    "_iter_state_resource_refs",
    "_resource_cache_key",
    "validate_project_structure",
    "validate_and_load_project_resources",
    "validate_project_resources",
    "adapt_project_state",
    "prune_unreferenced_resources",
    "repair_wav_header",
    "load_compatible_sound",
]
