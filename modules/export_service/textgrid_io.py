"""
modules.export_service.textgrid_io - TextGrid 导出与逆向解析模块
支持词条级 TextGrid 层级组装与从标注文件提取字表。
"""

from typing import List, Dict, Optional, Any, Tuple, Union
import os
import numpy as np
import textgrid

from ..core.text_io import split_into_syllables
from ..core.textgrid_codec import (
    extract_segments_from_document,
    is_interval_tier,
    load_textgrid_document,
)


def _escape_praat_string(text: Any) -> str:
    return str("" if text is None else text).replace('"', '""')


def _format_praat_float(value: Any) -> str:
    val = float(0.0 if value is None else value)
    if val == 0.0:
        return "0"
    return f"{val:.15g}"


def serialize_textgrid_safe(tg: Any) -> str:
    """
    安全序列化 Praat Long `ooTextFile` TextGrid：
    - 同时转义 `tier.name` 与 `interval.mark`/`point.mark` 中的双引号 (`"` -> `""`)；
    - 保留完整浮点精度，避免 5 位小数截断。
    """
    tiers = list(getattr(tg, "tiers", ()) or ())
    xmin = float(getattr(tg, "minTime", 0.0) or 0.0)
    xmax = getattr(tg, "maxTime", None)
    if xmax is None or float(xmax) <= xmin:
        tier_maxes = [float(getattr(t, "maxTime", 0.0) or 0.0) for t in tiers]
        xmax = max(tier_maxes, default=xmin)
    xmax = float(xmax)

    lines: List[str] = [
        'File type = "ooTextFile"',
        'Object class = "TextGrid"',
        "",
        f"xmin = {_format_praat_float(xmin)} ",
        f"xmax = {_format_praat_float(xmax)} ",
        "tiers? <exists> ",
        f"size = {len(tiers)} ",
        "item []: ",
    ]
    for idx, tier in enumerate(tiers, start=1):
        t_name = _escape_praat_string(getattr(tier, "name", ""))
        t_min = float(getattr(tier, "minTime", xmin) if getattr(tier, "minTime", None) is not None else xmin)
        t_max = float(getattr(tier, "maxTime", xmax) if getattr(tier, "maxTime", None) is not None else xmax)
        lines.append(f"    item [{idx}]:")
        if is_interval_tier(tier):
            intervals = list(getattr(tier, "intervals", tier))
            lines.append('        class = "IntervalTier" ')
            lines.append(f'        name = "{t_name}" ')
            lines.append(f"        xmin = {_format_praat_float(t_min)} ")
            lines.append(f"        xmax = {_format_praat_float(t_max)} ")
            lines.append(f"        intervals: size = {len(intervals)} ")
            for j, iv in enumerate(intervals, start=1):
                mark = _escape_praat_string(getattr(iv, "mark", ""))
                lines.append(f"        intervals [{j}]:")
                lines.append(f"            xmin = {_format_praat_float(getattr(iv, 'minTime', 0.0))} ")
                lines.append(f"            xmax = {_format_praat_float(getattr(iv, 'maxTime', 0.0))} ")
                lines.append(f'            text = "{mark}" ')
        else:
            points = list(getattr(tier, "points", tier))
            lines.append('        class = "TextTier" ')
            lines.append(f'        name = "{t_name}" ')
            lines.append(f"        xmin = {_format_praat_float(t_min)} ")
            lines.append(f"        xmax = {_format_praat_float(t_max)} ")
            lines.append(f"        points: size = {len(points)} ")
            for j, pt in enumerate(points, start=1):
                mark = _escape_praat_string(getattr(pt, "mark", ""))
                p_time = getattr(pt, "time", getattr(pt, "number", 0.0))
                lines.append(f"        points [{j}]:")
                lines.append(f"            number = {_format_praat_float(p_time)} ")
                lines.append(f'            mark = "{mark}" ')
    return "\n".join(lines) + "\n"


def write_textgrid_safe(tg: Any, path: Union[str, os.PathLike], *, encoding: str = "utf-8") -> str:
    """以安全转义与稳健编码（默认 UTF-8）写出 Praat Long TextGrid 文件。"""
    path_str = os.fspath(path)
    content = serialize_textgrid_safe(tg)
    with open(path_str, "w", encoding=encoding, newline="\n") as fp:
        fp.write(content)
    return path_str

def get_export_textgrid_for_item(item, max_time=None):
    if item.get('start') is None or item.get('end') is None: return None
    t_s, t_e = item['start'], item['end']

    label = item.get('label', '')
    inner_splits = item.get('inner_splits', [])
    syls = split_into_syllables(label)
    is_word_mode = len(syls) > 1

    tg = textgrid.TextGrid(maxTime=max_time if max_time else t_e)

    # Create Groups tier
    group_name = item.get('group', '导入内容')
    group_tier = textgrid.IntervalTier(name="groups", minTime=0.0, maxTime=max_time if max_time else t_e)
    if t_s > 0:
        group_tier.add(0.0, t_s, "")
    group_tier.add(t_s, t_e, group_name)
    if (max_time and max_time > t_e) or (not max_time):
        end_time = max_time if max_time else t_e
        if end_time > t_e:
            group_tier.add(t_e, end_time, "")
    tg.append(group_tier)

    # Create Words tier
    word_tier = textgrid.IntervalTier(name="words", minTime=0.0, maxTime=max_time if max_time else t_e)
    if t_s > 0:
        word_tier.add(0.0, t_s, "")
    word_tier.add(t_s, t_e, label)
    if (max_time and max_time > t_e) or (not max_time):
        end_time = max_time if max_time else t_e
        if end_time > t_e:
            word_tier.add(t_e, end_time, "")
    tg.append(word_tier)

    char_tier = textgrid.IntervalTier(name="chars", minTime=0.0, maxTime=max_time if max_time else t_e)
    if t_s > 0:
        char_tier.add(0.0, t_s, "")

    if is_word_mode:
        chars_bounds = item.get('chars_bounds', [])
        if not chars_bounds:
            import numpy as np
            splits = [t_s] + [s for s in inner_splits if t_s < s < t_e] + [t_e]
            if len(splits) != len(syls) + 1:
                splits = np.linspace(t_s, t_e, len(syls) + 1).tolist()
            chars_bounds = [(splits[j], splits[j+1]) for j in range(len(splits)-1)]

        last_e = t_s
        for i in range(len(syls)):
            char = syls[i]
            if i < len(chars_bounds):
                c_start, c_end = chars_bounds[i]
                if c_start > last_e:
                    char_tier.add(last_e, c_start, "")
                char_tier.add(c_start, c_end, char)
                last_e = c_end

        if last_e < t_e:
            char_tier.add(last_e, t_e, "")

        end_time = max_time if max_time else t_e
        if end_time > t_e:
            char_tier.add(t_e, end_time, "")
    else:
        char_tier.add(t_s, t_e, label)
        end_time = max_time if max_time else t_e
        if end_time > t_e:
            char_tier.add(t_e, end_time, "")

    tg.append(char_tier)

    return tg


def extract_wordlist_from_textgrid(path):
    doc = load_textgrid_document(path)
    if not doc.tiers or not doc.recommended_word_tier:
        raise ValueError("TextGrid 中没有找到有效的标注层 (words)。")

    segments = extract_segments_from_document(doc, clamp_to_audio=False)
    group_to_words: Dict[str, List[str]] = {}
    for seg in segments:
        w_lbl = str(seg.get("label", "") or "").strip()
        if not w_lbl:
            continue
        grp_name = str(seg.get("group", "导入内容") or "导入内容")
        group_to_words.setdefault(grp_name, []).append(w_lbl)

    # Format as wordlist text
    lines = []
    for grp_name, words in group_to_words.items():
        lines.append(f"【{grp_name}】")
        lines.append(" ".join(words))
    return "\n".join(lines)
