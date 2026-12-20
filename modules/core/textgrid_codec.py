# -*- coding: utf-8 -*-
"""
Layer 0: PhonTracer 全格式 TextGrid 统一导入总闸门、宽容解析与诊断核心模块。

职责：
1. 统一解析总闸门 `load_textgrid(path, *, strict=False, prefer_bridge=True)`：
   - 默认优先走 Rust `tg-core` (`modules.core.tg_bridge.parse_textgrid_bytes_via_bridge`)，
     原生支持 Long / Short(含 TextTier/PointTier) / Chronological / Binary (`ooBinaryFile`) /
     单层文件 (`IntervalTier`/`TextTier`) / `.Collection`。
   - 编码预处理：非 `ooBinaryFile` 字节流自动识别 UTF-8(有无 BOM) / UTF-16(BE/LE 有无 BOM) /
     UTF-32 / GB18030 / GBK / ANSI 及 CRLF/LF/CR，统一转 UTF-8 字节送入 Rust 桥接器；
     `ooBinaryFile` 原样透传给 Rust 桥接器解码。
   - 优雅降级：当 Rust DLL 缺失或解析异常时，自动降级至内置增强纯 Python 宽容解析器
     （移植 TGrid `AbcioTextScanner` 词法状态机，支持 Long / Short(含 PointTier) / Chronological /
     单层 / `.Collection` / `!` 注释 / `""` 引号转义 / 多行文本 / 科学计数法 / `--undefined--` /
     保留完整浮点精度无 5 位小数截断）。
2. 文档级诊断与零黑话提示：
   - `TextGridTierInfo` / `TextGridDiagnostics` / `TextGridDocument`
   - `load_textgrid_document(path, *, audio_duration=None, prefer_bridge=True)`
   - `format_friendly_notices(doc, ...)`：通俗、温和、零技术黑话的中文提示。
3. 宽容段落提取：
   - `extract_segments_from_document(doc, ...)`：统一支持 `IntervalTier` / `PointTier` 作词层与字层、
     分组匹配、微小重叠平滑、非零起点归零平移、音频时长裁剪。
4. 层名查找与自动推荐：
   - 兼容标准三层 (`words`/`word`, `chars`/`char`, `groups`/`group`) 及 MFA / WebMAUS / ELAN /
     Praat / TGrid 常见层名。
5. 可插拔引擎挂钩：`register_textgrid_engine` / `unregister_textgrid_engine`。
"""
from __future__ import annotations

import codecs
import importlib
import inspect
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

from modules.core.text_io import split_into_syllables

PathLike = Union[str, os.PathLike]
TextGridLoader = Callable[..., Any]

WORDS_TIER_ALIASES: Tuple[str, ...] = ("words", "word")
CHARS_TIER_ALIASES: Tuple[str, ...] = ("chars", "char")
GROUPS_TIER_ALIASES: Tuple[str, ...] = ("groups", "group")

WORD_TIER_RECOMMEND_ALIASES: Tuple[str, ...] = (
    "words",
    "word",
    "ort",
    "utterance",
    "utterances",
    "sentence",
    "sentences",
    "text",
    "transcript",
    "transcription",
    "items",
    "item",
    "词",
    "词条",
    "词项",
    "条目",
    "字",
    "句",
    "语句",
    "标签",
)

CHAR_TIER_RECOMMEND_ALIASES: Tuple[str, ...] = (
    "chars",
    "char",
    "syllables",
    "syllable",
    "phones",
    "phone",
    "phonemes",
    "phoneme",
    "core",
    "cores",
    "nucleus",
    "vowel",
    "vowels",
    "字",
    "单字",
    "音节",
    "音素",
    "核心",
    "韵母",
)

GROUP_TIER_RECOMMEND_ALIASES: Tuple[str, ...] = (
    "groups",
    "group",
    "category",
    "categories",
    "tone",
    "tones",
    "分组",
    "组",
    "组别",
    "声调",
    "调类",
)

_DISABLE_TIER_SENTINELS = frozenset({"", "无", "自动切分", "默认分组", "none", "__none__"})
_DEFAULT_GROUP_NAME = "导入内容"

_KNOWN_BINARY_MAGIC: Tuple[Tuple[bytes, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", "PNG 图片文件"),
    (b"\xff\xd8\xff", "JPEG 图片文件"),
    (b"PK\x03\x04", "ZIP / Office 压缩包文件"),
    (b"PK\x05\x06", "ZIP 空压缩包文件"),
    (b"%PDF-", "PDF 文档"),
    (b"fLaC", "FLAC 音频文件"),
    (b"OggS", "Ogg 音频文件"),
    (b"ID3", "MP3 音频文件"),
    (b"\x7fELF", "ELF 二进制可执行文件"),
)

_FALLBACK_TEXT_ENCODINGS: Tuple[str, ...] = (
    "utf-8-sig",
    "utf-8",
    "gb18030",
    "gbk",
    "cp1252",
)

_ENGINE_LOADERS: Dict[str, TextGridLoader] = {}
_DEFAULT_PREFER_BRIDGE: bool = True

_EPS = 1e-6
_TINY_OVERLAP_SEC = 0.02
_MICRO_SEGMENT_SEC = 0.005


class TextGridParseError(ValueError):
    """TextGrid 文件读取或解析失败时抛出的统一异常（兼容 ValueError 捕获）。"""


class StandardTiers(NamedTuple):
    """标准三层查找结果，支持元组解包与具名属性访问。"""

    words: Optional[Any]
    chars: Optional[Any]
    groups: Optional[Any]


@dataclass
class TextGridTierInfo:
    """单层摘要元数据（`kind` 为 `"interval"` 或 `"point"`）。"""

    name: str
    kind: str
    count: int
    non_empty_count: int
    xmin: float
    xmax: float


@dataclass
class TextGridDiagnostics:
    """文档级结构诊断结果，用于决定是否需要温和提示或自动平滑修正。"""

    overlap_count: int
    tiny_overlap_count: int
    gap_count: int
    zero_duration_count: int
    micro_segment_count: int
    out_of_domain_count: int
    exceeds_audio_count: int
    has_nonzero_xmin: bool
    xmin: float
    xmax: float


@dataclass
class TextGridDocument:
    """统一加载后的 TextGrid 文档封装（同时携带兼容对象、诊断、层推荐与来源元信息）。"""

    path: str
    tg: object
    xmin: float
    xmax: float
    tiers: List[TextGridTierInfo]
    diagnostics: TextGridDiagnostics
    recommended_word_tier: Optional[str]
    recommended_char_tier: Optional[str]
    recommended_group_tier: Optional[str]
    source_format: str
    source_encoding: str
    used_bridge: bool
    is_standard_clean: bool


# ---------------------------------------------------------------------------
# 可插拔引擎注册
# ---------------------------------------------------------------------------

def register_textgrid_engine(name: str, loader: TextGridLoader) -> None:
    """
    注册自定义 TextGrid 解析引擎（例如 `"bridge"` 或 `"compat"`）。
    `loader` 应接受 `(path: str, *, strict: bool = False)` 并返回兼容 `textgrid.TextGrid` 的对象。
    """
    key = str(name or "").strip().lower()
    if not key:
        raise ValueError("引擎名称不能为空。")
    if not callable(loader):
        raise TypeError(f"引擎加载器必须可调用，当前类型：{type(loader).__name__}")
    _ENGINE_LOADERS[key] = loader


def unregister_textgrid_engine(name: str) -> None:
    """注销已注册的自定义 TextGrid 解析引擎。"""
    key = str(name or "").strip().lower()
    _ENGINE_LOADERS.pop(key, None)


def get_registered_engines() -> Tuple[str, ...]:
    """返回当前已注册的自定义引擎名称列表。"""
    return tuple(sorted(_ENGINE_LOADERS.keys()))


def set_default_prefer_bridge(enabled: bool) -> None:
    """全局配置默认是否优先使用 Rust `tg_bridge` 引擎。"""
    global _DEFAULT_PREFER_BRIDGE
    _DEFAULT_PREFER_BRIDGE = bool(enabled)


def get_default_prefer_bridge() -> bool:
    """返回当前全局默认是否优先使用 Rust `tg_bridge` 引擎。"""
    return _DEFAULT_PREFER_BRIDGE


def _import_textgrid_module():
    """延迟导入 `textgrid` 模块；若未安装则安全触发轻量回退。"""
    try:
        import textgrid
        return textgrid
    except ImportError:
        from modules._fallbacks.textgrid_fallback import _install_textgrid_fallback_if_missing

        _install_textgrid_fallback_if_missing()
        import textgrid
        return textgrid


def _invoke_loader(loader: TextGridLoader, path_str: str, *, strict: bool) -> Any:
    """兼容调用带或不带 `strict` 关键字参数的引擎加载器。"""
    try:
        sig = inspect.signature(loader)
    except (TypeError, ValueError):
        return loader(path_str, strict=strict)

    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if has_var_kw or "strict" in params:
        return loader(path_str, strict=strict)
    return loader(path_str)


# ---------------------------------------------------------------------------
# 二进制嗅探与编码预处理
# ---------------------------------------------------------------------------

def _sniff_bomless_utf16(raw_bytes: bytes) -> Optional[str]:
    """检测无 BOM 的 UTF-16LE / UTF-16BE Praat 文本文件。"""
    if len(raw_bytes) < 8 or len(raw_bytes) % 2 != 0:
        return None

    sample = raw_bytes[:64]
    even_zeros = sum(1 for b in sample[0::2] if b == 0)
    odd_zeros = sum(1 for b in sample[1::2] if b == 0)
    half = len(sample) // 2

    candidates: Tuple[str, ...] = ()
    if odd_zeros >= max(4, int(half * 0.6)) and even_zeros == 0:
        candidates = ("utf-16-le",)
    elif even_zeros >= max(4, int(half * 0.6)) and odd_zeros == 0:
        candidates = ("utf-16-be",)

    for enc in candidates:
        try:
            decoded = raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
        head = decoded[:256]
        if any(token in head for token in ("ooTextFile", "File type", "TextGrid", "Praat chronological")):
            return enc
    return None


def _has_binary_control_bytes(raw_bytes: bytes) -> bool:
    """判断非 UTF-16 样本中是否存在 NUL 或高比例非文本 C0 控制字节。"""
    sample = raw_bytes[:4096]
    if b"\x00" in sample:
        return True
    bad_ctrl = sum(
        1
        for b in sample
        if (b < 0x09) or (0x0E <= b <= 0x1F and b != 0x1B)
    )
    if bad_ctrl == 0:
        return False
    if len(sample) <= 512 and bad_ctrl >= 4:
        return True
    return (bad_ctrl / max(len(sample), 1)) > 0.05


def _check_non_textgrid_binary_magic(raw_bytes: bytes, path_hint: str = "") -> None:
    """拦截空文件及明显非 TextGrid 的二进制文件头（WAV/PNG/ZIP/PDF/MP3 等）。"""
    suffix = f"：{path_hint}" if path_hint else ""
    if not raw_bytes or not raw_bytes.strip():
        raise TextGridParseError(f"TextGrid 文件为空，无法解析{suffix}")

    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WAVE":
        raise TextGridParseError(
            f"检测到非文本二进制文件（WAV 音频文件），不是有效的 Praat TextGrid 文件{suffix}"
        )

    for magic, label in _KNOWN_BINARY_MAGIC:
        if raw_bytes.startswith(magic):
            raise TextGridParseError(
                f"检测到非文本二进制文件（{label}），不是有效的 Praat TextGrid 文件{suffix}"
            )

    if raw_bytes.startswith(b"MZ") and b"\x00" in raw_bytes[:512]:
        raise TextGridParseError(
            f"检测到非文本二进制文件（Windows 可执行文件），不是有效的 Praat TextGrid 文件{suffix}"
        )


def detect_textgrid_encoding(raw_bytes: bytes, path_hint: str = "") -> str:
    """
    校验原始字节头并探测文本文件的安全编码（用于纯文本模式）。
    对空文件、Praat 二进制 (`ooBinaryFile`) 及常见二进制文件给出清晰中文报错。
    """
    suffix = f"：{path_hint}" if path_hint else ""
    _check_non_textgrid_binary_magic(raw_bytes, path_hint=path_hint)

    if raw_bytes.startswith(b"ooBinaryFile"):
        raise TextGridParseError(
            "检测到 Praat 二进制格式 (ooBinaryFile) 的 TextGrid，当前纯文本解析模式仅支持文本格式 (ooTextFile)。"
            f"请在 Praat 中另存为文本格式或启用原生解析引擎后再导入{suffix}"
        )

    if raw_bytes.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        try:
            raw_bytes.decode("utf-32")
            return "utf-32"
        except UnicodeDecodeError as exc:
            raise TextGridParseError(f"TextGrid UTF-32 编码解码失败，文件可能已损坏{suffix}") from exc

    if raw_bytes.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        try:
            raw_bytes.decode("utf-16")
            return "utf-16"
        except UnicodeDecodeError as exc:
            raise TextGridParseError(f"TextGrid UTF-16 编码解码失败，文件可能已损坏{suffix}") from exc

    if raw_bytes.startswith(codecs.BOM_UTF8):
        try:
            raw_bytes.decode("utf-8-sig")
            return "utf-8-sig"
        except UnicodeDecodeError as exc:
            raise TextGridParseError(f"TextGrid UTF-8(BOM) 编码解码失败，文件可能已损坏{suffix}") from exc

    bomless_utf16 = _sniff_bomless_utf16(raw_bytes)
    if bomless_utf16 is not None:
        return bomless_utf16

    if _has_binary_control_bytes(raw_bytes):
        raise TextGridParseError(
            f"检测到非文本二进制内容（含 NUL 或不可打印控制字节），不是有效的 Praat TextGrid 文件{suffix}"
        )

    for encoding in _FALLBACK_TEXT_ENCODINGS:
        try:
            raw_bytes.decode(encoding)
            return encoding
        except UnicodeDecodeError:
            continue

    raise TextGridParseError(
        f"无法识别 TextGrid 文件的文本编码（支持 UTF-8 / UTF-16 / GB18030 / GBK），请确认文件未损坏{suffix}"
    )


def _prepare_bytes_for_bridge_and_python(
    raw_bytes: bytes,
    path_hint: str = "",
) -> Tuple[bytes, Optional[str], str, bool]:
    """
    统一编码预处理：
    返回 `(bridge_bytes, decoded_text_or_none, source_encoding, is_binary_praat)`。
    - `ooBinaryFile`: 原样透传给 Rust `tg_bridge`，`decoded_text=None`，`source_encoding="binary"`。
    - 合法 UTF-8 / 带 BOM UTF-16：保留原始编码标签；若含老 Mac 仅 `\\r` 换行则规范化为 `\\n` UTF-8 字节。
    - 无 BOM UTF-16 BE/LE / UTF-32 / GB18030 / GBK / CP1252：解码后统一转 UTF-8 字节送入 Rust `tg_bridge`。
    """
    _check_non_textgrid_binary_magic(raw_bytes, path_hint=path_hint)

    if raw_bytes.startswith(b"ooBinaryFile"):
        return raw_bytes, None, "binary", True

    suffix = f"：{path_hint}" if path_hint else ""
    source_encoding: str
    decoded: str
    needs_utf8_reencode = False

    if raw_bytes.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        try:
            decoded = raw_bytes.decode("utf-32")
            source_encoding = "utf-32-le" if raw_bytes.startswith(codecs.BOM_UTF32_LE) else "utf-32-be"
            needs_utf8_reencode = True
        except UnicodeDecodeError as exc:
            raise TextGridParseError(f"TextGrid UTF-32 编码解码失败，文件可能已损坏{suffix}") from exc
    elif raw_bytes.startswith(codecs.BOM_UTF16_BE):
        try:
            decoded = raw_bytes.decode("utf-16")
            source_encoding = "utf-16-be"
        except UnicodeDecodeError as exc:
            raise TextGridParseError(f"TextGrid UTF-16BE 编码解码失败，文件可能已损坏{suffix}") from exc
    elif raw_bytes.startswith(codecs.BOM_UTF16_LE):
        try:
            decoded = raw_bytes.decode("utf-16")
            source_encoding = "utf-16-le"
        except UnicodeDecodeError as exc:
            raise TextGridParseError(f"TextGrid UTF-16LE 编码解码失败，文件可能已损坏{suffix}") from exc
    elif raw_bytes.startswith(codecs.BOM_UTF8):
        try:
            decoded = raw_bytes.decode("utf-8-sig")
            source_encoding = "utf-8-sig"
        except UnicodeDecodeError as exc:
            raise TextGridParseError(f"TextGrid UTF-8(BOM) 编码解码失败，文件可能已损坏{suffix}") from exc
    else:
        bomless = _sniff_bomless_utf16(raw_bytes)
        if bomless is not None:
            decoded = raw_bytes.decode(bomless)
            source_encoding = bomless
            needs_utf8_reencode = True
        else:
            if _has_binary_control_bytes(raw_bytes):
                raise TextGridParseError(
                    f"检测到非文本二进制内容（含 NUL 或不可打印控制字节），不是有效的 Praat TextGrid 文件{suffix}"
                )
            decoded_ok: Optional[Tuple[str, str]] = None
            for enc in _FALLBACK_TEXT_ENCODINGS:
                try:
                    decoded_ok = (raw_bytes.decode(enc), enc)
                    break
                except UnicodeDecodeError:
                    continue
            if decoded_ok is None:
                raise TextGridParseError(
                    f"无法识别 TextGrid 文件的文本编码（支持 UTF-8 / UTF-16 / GB18030 / GBK），请确认文件未损坏{suffix}"
                )
            decoded, source_encoding = decoded_ok
            if source_encoding not in ("utf-8", "utf-8-sig"):
                needs_utf8_reencode = True

    # 处理老 Mac CR-only 换行，确保 Rust 与 Python 解析器均按统一行边界处理
    normalized_text = decoded.replace("\r\n", "\n").replace("\r", "\n")
    if needs_utf8_reencode or ("\r" in decoded and "\n" not in decoded):
        bridge_bytes = normalized_text.encode("utf-8")
    else:
        bridge_bytes = raw_bytes

    return bridge_bytes, normalized_text, source_encoding, False


# ---------------------------------------------------------------------------
# 构造与 `textgrid.TextGrid` 100% 兼容的宽容对象
# ---------------------------------------------------------------------------

def _make_interval(tg_mod: Any, xmin: float, xmax: float, text: str, *, strict: bool) -> Any:
    iv_min = float(xmin)
    iv_max = float(xmax)
    mark = "" if text is None else str(text)
    if strict or iv_min < iv_max:
        iv = tg_mod.Interval(iv_min, iv_max, mark)
        if hasattr(iv, "strict"):
            iv.strict = strict
        return iv
    # 宽容模式下保留零时长或倒置区间，避免 kylebgorman/textgrid.Interval.__init__ 直接崩溃
    iv = object.__new__(tg_mod.Interval)
    iv.minTime = iv_min
    iv.maxTime = iv_max
    iv.mark = mark
    iv.strict = False
    return iv


def _build_compat_textgrid_from_dict(payload: Dict[str, Any], *, strict: bool = False) -> Any:
    """将统一字典结构（Rust `tg_bridge` 或 Python Abcio 解析结果）组装为 `textgrid.TextGrid`。"""
    tg_mod = _import_textgrid_module()
    tg_cls = tg_mod.TextGrid

    xmin = float(payload.get("xmin", 0.0) or 0.0)
    xmax = float(payload.get("xmax", 0.0) or 0.0)
    name = payload.get("name") or None

    try:
        tg = tg_cls(name=name, minTime=xmin, maxTime=xmax, strict=strict)
    except TypeError:
        tg = tg_cls(name=name, minTime=xmin, maxTime=xmax)

    for raw_tier in payload.get("tiers", []) or []:
        kind_raw = str(raw_tier.get("kind", "") or "").lower()
        t_name = str(raw_tier.get("name", "") or "")
        t_min = float(raw_tier.get("xmin", xmin) if raw_tier.get("xmin") is not None else xmin)
        t_max = float(raw_tier.get("xmax", xmax) if raw_tier.get("xmax") is not None else xmax)

        if "point" in kind_raw or "texttier" in kind_raw or kind_raw == "text":
            tier = tg_mod.PointTier(name=t_name, minTime=t_min, maxTime=t_max)
            if hasattr(tier, "strict"):
                tier.strict = strict
            for pt in raw_tier.get("points", []) or []:
                p_time = float(pt.get("number", pt.get("time", 0.0)) or 0.0)
                p_mark = str(pt.get("mark", "") or "")
                if strict:
                    tier.add(p_time, p_mark)
                else:
                    tier.points.append(tg_mod.Point(p_time, p_mark))
        else:
            tier = tg_mod.IntervalTier(name=t_name, minTime=t_min, maxTime=t_max)
            if hasattr(tier, "strict"):
                tier.strict = strict
            for iv in raw_tier.get("intervals", []) or []:
                iv_min = float(iv.get("xmin", 0.0) or 0.0)
                iv_max = float(iv.get("xmax", 0.0) or 0.0)
                iv_text = str(iv.get("text", iv.get("mark", "")) or "")
                if strict:
                    tier.add(iv_min, iv_max, iv_text)
                else:
                    tier.intervals.append(_make_interval(tg_mod, iv_min, iv_max, iv_text, strict=False))

        if strict:
            tg.append(tier)
        else:
            tg.tiers.append(tier)

    return tg


# ---------------------------------------------------------------------------
# 增强纯 Python 宽容解析器（移植 TGrid AbcioTextScanner 词法思路）
# ---------------------------------------------------------------------------

def _is_praat_space(ch: str) -> bool:
    return ch in (" ", "\t", "\n", "\r", "\x0b", "\x0c")


def _parse_praat_float(token: str) -> float:
    tok = token.strip()
    if tok == "--undefined--":
        return math.nan
    if "/" in tok:
        parts = tok.split("/", 1)
        try:
            num = float(parts[0])
            den = float(parts[1])
            if den == 0.0 or not math.isfinite(num) or not math.isfinite(den):
                return math.nan
            return num / den
        except ValueError:
            return math.nan
    try:
        return float(tok)
    except ValueError as exc:
        raise TextGridParseError(f"无法解析数值标记：{token!r}") from exc


class _AbcioTextScanner:
    """
    移植自 Praat / TGrid `AbcioTextScanner` 的宽容词法扫描器。
    原生支持：
    - Praat Long / Short 格式与无空格赋值（如 `xmin=0`、`intervals[1]:`）
    - `!` 行注释（仅在引号外生效）
    - `""` 双引号转义与跨行多行标注（正文含 `item [1]:` / `!` / 空行均不受影响）
    - 科学计数法（`1.5e-3`）、分数形式与 `--undefined--`
    - 完整 IEEE-754 float64 精度（无 5 位小数截断）
    """

    def __init__(self, text: str) -> None:
        self.text = text
        self.n = len(text)
        self.pos = 0

    def has_more(self) -> bool:
        p = self.pos
        n = self.n
        s = self.text
        while p < n:
            ch = s[p]
            if _is_praat_space(ch):
                p += 1
                continue
            if ch == "!":
                while p < n and s[p] != "\n":
                    p += 1
                continue
            return True
        return False

    def _scan_to_start(self, valid: str, err_starts: str) -> str:
        s = self.text
        n = self.n
        while True:
            if self.pos >= n:
                raise TextGridParseError("TextGrid 内容不完整（提前遇到文件结尾）。")
            ch = s[self.pos]
            self.pos += 1
            if _is_praat_space(ch) or ch == "=":
                continue
            if ch == "!":
                while self.pos < n and s[self.pos] != "\n":
                    self.pos += 1
                continue
            if ch in valid:
                return ch
            if ch in err_starts:
                raise TextGridParseError(f"TextGrid 语法异常：意外的起始字符 {ch!r}（偏移 {self.pos - 1}）。")
            # 跳过元数据标签词（例如 xmin / item / [1]: / intervals: / text），遇到空白或 `=` 停止
            while self.pos < n:
                nc = s[self.pos]
                if _is_praat_space(nc) or nc == "=":
                    if nc == "=":
                        self.pos += 1
                    break
                if nc == "!":
                    break
                self.pos += 1

    def read_string(self) -> str:
        self._scan_to_start('"', "0123456789+-<")
        out: List[str] = []
        s = self.text
        n = self.n
        while True:
            if self.pos >= n:
                raise TextGridParseError("TextGrid 字符串引号未闭合。")
            ch = s[self.pos]
            self.pos += 1
            if ch == '"':
                if self.pos < n and s[self.pos] == '"':
                    self.pos += 1
                    out.append('"')
                elif self.pos >= n or _is_praat_space(s[self.pos]) or s[self.pos] == "!":
                    return "".join(out)
                else:
                    raise TextGridParseError(
                        f"TextGrid 引号闭合后出现非法字符 {s[self.pos]!r}（偏移 {self.pos}）。"
                    )
            else:
                out.append(ch)

    def read_enum(self) -> str:
        self._scan_to_start("<", '0123456789+-"')
        out: List[str] = []
        s = self.text
        n = self.n
        while True:
            if self.pos >= n:
                raise TextGridParseError("TextGrid 枚举标记 <...> 未闭合。")
            ch = s[self.pos]
            self.pos += 1
            if ch == ">":
                val = "".join(out).strip()
                if not val:
                    raise TextGridParseError("TextGrid 存在空的 <> 枚举标记。")
                return val
            out.append(ch)

    def read_exists(self) -> bool:
        tok = self.read_enum().lower()
        if tok == "exists":
            return True
        if tok == "absent":
            return False
        raise TextGridParseError(f"无效的 tiers? 存在性标记：<{tok}>")

    def _read_numeric_word(self, first: str) -> str:
        chars = [first]
        s = self.text
        n = self.n
        while self.pos < n:
            ch = s[self.pos]
            if _is_praat_space(ch) or ch == "!":
                break
            self.pos += 1
            chars.append(ch)
        return "".join(chars)

    def read_int(self) -> int:
        first = self._scan_to_start("0123456789+-", '"<')
        word = self._read_numeric_word(first)
        try:
            return int(word)
        except ValueError as exc:
            raise TextGridParseError(f"无法解析整数标记：{word!r}") from exc

    def read_float(self) -> float:
        while True:
            first = self._scan_to_start("0123456789+-", '"<')
            word = self._read_numeric_word(first)
            if word != "+":
                val = _parse_praat_float(word)
                return 0.0 if math.isnan(val) else val


def _split_praat_class_token(raw_cls: str) -> str:
    return raw_cls.strip().split()[0] if raw_cls.strip() else ""


def _read_interval_tier_abcio(sc: _AbcioTextScanner, fallback_name: str = "") -> Dict[str, Any]:
    name = fallback_name
    if not fallback_name:
        name = sc.read_string()
    xmin = sc.read_float()
    xmax = sc.read_float()
    size = max(0, sc.read_int())
    intervals = []
    for _ in range(size):
        iv_min = sc.read_float()
        iv_max = sc.read_float()
        iv_text = sc.read_string()
        intervals.append({"xmin": iv_min, "xmax": iv_max, "text": iv_text})
    return {
        "kind": "intervalTier",
        "name": name,
        "xmin": xmin,
        "xmax": xmax,
        "intervals": intervals,
    }


def _read_text_tier_abcio(sc: _AbcioTextScanner, fallback_name: str = "") -> Dict[str, Any]:
    name = fallback_name
    if not fallback_name:
        name = sc.read_string()
    xmin = sc.read_float()
    xmax = sc.read_float()
    size = max(0, sc.read_int())
    points = []
    for _ in range(size):
        p_time = sc.read_float()
        p_mark = sc.read_string()
        points.append({"number": p_time, "mark": p_mark})
    return {
        "kind": "textTier",
        "name": name,
        "xmin": xmin,
        "xmax": xmax,
        "points": points,
    }


def _read_textgrid_abcio(sc: _AbcioTextScanner) -> Dict[str, Any]:
    xmin = sc.read_float()
    xmax = sc.read_float()
    has_tiers = sc.read_exists()
    tiers: List[Dict[str, Any]] = []
    if has_tiers:
        size = max(0, sc.read_int())
        for _ in range(size):
            cls_name = _split_praat_class_token(sc.read_string())
            if cls_name == "IntervalTier":
                tiers.append(_read_interval_tier_abcio(sc))
            elif cls_name in ("TextTier", "MarkTier"):
                tiers.append(_read_text_tier_abcio(sc))
            else:
                raise TextGridParseError(f"不支持的 TextGrid 层类型：{cls_name!r}")
    return {"name": "", "xmin": xmin, "xmax": xmax, "tiers": tiers}


def _read_chronological_textgrid_python(text: str) -> Dict[str, Any]:
    """解析 Praat Chronological TextGrid 文本格式（原生无 `<exists>`，同时宽容兼容带 `<exists>`）。"""
    sc = _AbcioTextScanner(text)
    header = sc.read_string()
    if header != "Praat chronological TextGrid text file":
        raise TextGridParseError(f"无效的 Chronological TextGrid 文件头：{header!r}")

    xmin = sc.read_float()
    xmax = sc.read_float()

    # 检查是否可选带有 <exists>/<absent>（标准 Praat Chronological 直接跟层数）
    saved_pos = sc.pos
    has_tiers = True
    try:
        # 跳过空白和注释看下一个非空白字符是否为 '<'
        p = sc.pos
        while p < sc.n:
            ch = sc.text[p]
            if _is_praat_space(ch):
                p += 1
            elif ch == "!":
                while p < sc.n and sc.text[p] != "\n":
                    p += 1
            else:
                break
        if p < sc.n and sc.text[p] == "<":
            has_tiers = sc.read_exists()
    except Exception:
        sc.pos = saved_pos

    tiers: List[Dict[str, Any]] = []
    if has_tiers:
        size = max(0, sc.read_int())
        for _ in range(size):
            cls_name = _split_praat_class_token(sc.read_string())
            t_name = sc.read_string()
            t_min = sc.read_float()
            t_max = sc.read_float()
            if cls_name == "IntervalTier":
                tiers.append({
                    "kind": "intervalTier",
                    "name": t_name,
                    "xmin": t_min,
                    "xmax": t_max,
                    "intervals": [],
                })
            elif cls_name in ("TextTier", "MarkTier"):
                tiers.append({
                    "kind": "textTier",
                    "name": t_name,
                    "xmin": t_min,
                    "xmax": t_max,
                    "points": [],
                })
            else:
                raise TextGridParseError(f"Chronological TextGrid 含不支持的层类型：{cls_name!r}")

        while sc.has_more():
            tier_num = sc.read_int()
            if tier_num < 1 or tier_num > len(tiers):
                raise TextGridParseError(f"Chronological TextGrid 层编号越界：{tier_num}")
            tier = tiers[tier_num - 1]
            if tier["kind"] == "intervalTier":
                iv_min = sc.read_float()
                iv_max = sc.read_float()
                iv_text = sc.read_string()
                tier["intervals"].append({"xmin": iv_min, "xmax": iv_max, "text": iv_text})
            else:
                p_time = sc.read_float()
                p_mark = sc.read_string()
                tier["points"].append({"number": p_time, "mark": p_mark})

    for tier in tiers:
        if tier["kind"] == "intervalTier":
            tier["intervals"].sort(key=lambda iv: (iv["xmin"], iv["xmax"]))
        else:
            tier["points"].sort(key=lambda pt: pt["number"])

    return {"name": "", "xmin": xmin, "xmax": xmax, "tiers": tiers}


def _skip_sound_object_abcio(sc: _AbcioTextScanner) -> None:
    """在 `.Collection` 中遇到 Sound 对象时跳过其字段以继续寻找内嵌 TextGrid。"""
    _xmin = sc.read_float()
    _xmax = sc.read_float()
    nx = max(0, sc.read_int())
    _dx = sc.read_float()
    _x1 = sc.read_float()
    _ymin = sc.read_float()
    _ymax = sc.read_float()
    ny = max(0, sc.read_int())
    _dy = sc.read_float()
    _y1 = sc.read_float()
    for _ in range(ny * nx):
        sc.read_float()


def _parse_praat_text_python(text: str, path_hint: str = "") -> Tuple[Dict[str, Any], str]:
    """
    增强纯 Python Praat 文本解析器，返回 `(tg_dict, source_format)`。
    支持：Long / Short(含 PointTier) / Chronological / 单层 IntervalTier & TextTier / 文本 Collection。
    """
    cleaned = text.lstrip("\ufeff")
    stripped = cleaned.lstrip()
    if stripped.startswith('"Praat chronological TextGrid text file"'):
        return _read_chronological_textgrid_python(cleaned), "chronological"

    if "\n" in cleaned:
        line1, rest = cleaned.split("\n", 1)
    else:
        line1, rest = cleaned, ""

    if "ooText2File" in line1:
        raise TextGridParseError("暂不支持 ooText2File 格式的 Praat 文件。")

    if "ooTextFile" not in line1:
        suffix = f"：{path_hint}" if path_hint else ""
        raise TextGridParseError(f"无法识别为有效的 Praat TextGrid 文本文件（缺少 ooTextFile 文件头）{suffix}")

    sc = _AbcioTextScanner(rest)
    top_cls = _split_praat_class_token(sc.read_string())

    if top_cls == "TextGrid":
        tg_dict = _read_textgrid_abcio(sc)
        fmt = "longText" if ("xmin =" in rest or "item [" in rest) else "shortText"
        return tg_dict, fmt

    if top_cls == "IntervalTier":
        tier = _read_interval_tier_abcio(sc, fallback_name=Path(path_hint).stem if path_hint else "tier1")
        return {
            "name": tier["name"],
            "xmin": tier["xmin"],
            "xmax": tier["xmax"],
            "tiers": [tier],
        }, "standaloneIntervalTier"

    if top_cls in ("TextTier", "MarkTier"):
        tier = _read_text_tier_abcio(sc, fallback_name=Path(path_hint).stem if path_hint else "tier1")
        return {
            "name": tier["name"],
            "xmin": tier["xmin"],
            "xmax": tier["xmax"],
            "tiers": [tier],
        }, "standaloneTextTier"

    if top_cls == "Collection":
        size = max(0, sc.read_int())
        for _ in range(size):
            item_cls = _split_praat_class_token(sc.read_string())
            item_name = sc.read_string()
            if item_cls == "TextGrid":
                tg_dict = _read_textgrid_abcio(sc)
                tg_dict["name"] = item_name
                return tg_dict, "collection"
            if item_cls == "IntervalTier":
                tier = _read_interval_tier_abcio(sc, fallback_name=item_name or "tier1")
                return {
                    "name": item_name,
                    "xmin": tier["xmin"],
                    "xmax": tier["xmax"],
                    "tiers": [tier],
                }, "collection"
            if item_cls in ("TextTier", "MarkTier"):
                tier = _read_text_tier_abcio(sc, fallback_name=item_name or "tier1")
                return {
                    "name": item_name,
                    "xmin": tier["xmin"],
                    "xmax": tier["xmax"],
                    "tiers": [tier],
                }, "collection"
            if item_cls == "Sound":
                _skip_sound_object_abcio(sc)
            else:
                raise TextGridParseError(f"Collection 中包含不支持的对象类型：{item_cls!r}")
        raise TextGridParseError("Collection 文件中未找到任何 TextGrid 对象。")

    raise TextGridParseError(f"不支持的 Praat 对象类型：{top_cls!r}")


# ---------------------------------------------------------------------------
# 内部统一解析调度（Rust tg_bridge 优先 + Python Abcio 降级）
# ---------------------------------------------------------------------------

def _normalize_path(path: PathLike) -> str:
    if path is None:
        raise TextGridParseError("TextGrid 文件路径不能为空。")
    path_str = os.fspath(path)
    if not isinstance(path_str, str):
        path_str = os.fsdecode(path_str)
    if not os.path.exists(path_str):
        raise FileNotFoundError(f"找不到 TextGrid 文件：{path_str}")
    if os.path.isdir(path_str):
        raise TextGridParseError(f"目标路径是目录而非 TextGrid 文件：{path_str}")
    return path_str


def _try_parse_via_rust_bridge(bridge_bytes: bytes) -> Optional[Tuple[Dict[str, Any], str]]:
    """尝试调用 `modules.core.tg_bridge.parse_textgrid_bytes_via_bridge`，失败时返回 None 以触发降级。"""
    try:
        tg_bridge = importlib.import_module("modules.core.tg_bridge")
    except Exception:
        return None

    parse_fn = getattr(tg_bridge, "parse_textgrid_bytes_via_bridge", None)
    if not callable(parse_fn):
        return None

    try:
        res = parse_fn(bridge_bytes)
    except Exception:
        return None

    if not isinstance(res, dict) or not res.get("ok"):
        return None

    tg_payload = res.get("textgrid")
    if not isinstance(tg_payload, dict):
        return None

    source_format = str(res.get("sourceFormat") or "unknown")
    return tg_payload, source_format


def _parse_file_internal(
    path: PathLike,
    *,
    strict: bool = False,
    prefer_bridge: bool = True,
) -> Tuple[str, Any, str, str, bool]:
    """
    核心解析实现，返回 `(path_str, tg_obj, source_format, source_encoding, used_bridge)`。
    """
    path_str = _normalize_path(path)

    # 1. 若显式注册了自定义 `"bridge"` 引擎且允许使用 bridge，先走自定义挂钩（异常时降级）
    if prefer_bridge:
        registered_bridge = _ENGINE_LOADERS.get("bridge")
        if registered_bridge is not None:
            try:
                tg_obj = _invoke_loader(registered_bridge, path_str, strict=strict)
                return path_str, tg_obj, "bridge_custom", "custom", True
            except Exception:
                pass

    raw_bytes = Path(path_str).read_bytes()
    bridge_bytes, decoded_text, source_encoding, is_binary = _prepare_bytes_for_bridge_and_python(
        raw_bytes, path_hint=path_str
    )

    # 2. 优先调用 Rust `tg_bridge`
    if prefer_bridge:
        bridge_res = _try_parse_via_rust_bridge(bridge_bytes)
        if bridge_res is not None:
            tg_dict, source_format = bridge_res
            tg_obj = _build_compat_textgrid_from_dict(tg_dict, strict=strict)
            return path_str, tg_obj, source_format, source_encoding, True

    # 3. 显式注册了自定义 `"compat"` 引擎覆盖
    compat_override = _ENGINE_LOADERS.get("compat")
    if compat_override is not None:
        tg_obj = _invoke_loader(compat_override, path_str, strict=strict)
        return path_str, tg_obj, "compat_custom", source_encoding, False

    # 4. 二进制 Praat 文件在无 Rust 桥接时给出清晰中文报错
    if is_binary or decoded_text is None:
        raise TextGridParseError(
            "检测到 Praat 二进制格式 (ooBinaryFile) 的 TextGrid，当前原生解析组件不可用。"
            f"请在 Praat 中通过 Save -> Save as text file... 另存为文本格式后再导入：{path_str}"
        )

    # 5. 自动降级至增强纯 Python 宽容解析器（AbcioTextScanner）
    try:
        tg_dict, source_format = _parse_praat_text_python(decoded_text, path_hint=path_str)
        tg_obj = _build_compat_textgrid_from_dict(tg_dict, strict=strict)
        return path_str, tg_obj, source_format, source_encoding, False
    except TextGridParseError:
        raise
    except Exception as exc:
        raise TextGridParseError(f"解析 TextGrid 文件失败（{path_str}）：{exc}") from exc


def load_textgrid(
    path: PathLike,
    *,
    strict: bool = False,
    prefer_bridge: bool = True,
) -> Any:
    """
    PhonTracer TextGrid 统一导入入口。

    - 默认 `prefer_bridge=True`：优先调用 Rust `tg_bridge`，缺失或异常时自动降级到增强纯 Python
      `AbcioTextScanner` 宽容解析器，零回归返回与 `textgrid.TextGrid` 完全兼容的对象。
    """
    _path_str, tg_obj, _fmt, _enc, _used_bridge = _parse_file_internal(
        path,
        strict=strict,
        prefer_bridge=bool(prefer_bridge and _DEFAULT_PREFER_BRIDGE) if prefer_bridge else False,
    )
    return tg_obj


# ---------------------------------------------------------------------------
# 层分类、层名查找与自动推荐
# ---------------------------------------------------------------------------

def is_interval_tier(tier: Any) -> bool:
    """判断层级对象是否为 `IntervalTier`（同时兼容未来桥接层鸭子类型）。"""
    if tier is None:
        return False
    tg_mod = _import_textgrid_module()
    interval_cls = getattr(tg_mod, "IntervalTier", None)
    if interval_cls is not None and isinstance(tier, interval_cls):
        return True
    point_cls = getattr(tg_mod, "PointTier", None)
    if point_cls is not None and isinstance(tier, point_cls):
        return False
    intervals = getattr(tier, "intervals", None)
    return isinstance(intervals, (list, tuple))


def is_point_tier(tier: Any) -> bool:
    """判断层级对象是否为 `PointTier` / `TextTier`。"""
    if tier is None:
        return False
    if is_interval_tier(tier):
        return False
    tg_mod = _import_textgrid_module()
    point_cls = getattr(tg_mod, "PointTier", None)
    if point_cls is not None and isinstance(tier, point_cls):
        return True
    points = getattr(tier, "points", None)
    return isinstance(points, (list, tuple))


def _normalize_aliases(aliases: Union[str, Sequence[str]]) -> Tuple[str, ...]:
    if isinstance(aliases, str):
        raw_items: Sequence[str] = (aliases,)
    else:
        raw_items = aliases
    normalized = []
    for item in raw_items:
        text = str(item or "").strip()
        if text:
            normalized.append(text)
    return tuple(normalized)


def find_tier(
    tg: Any,
    aliases: Union[str, Sequence[str]],
    *,
    case_sensitive: bool = False,
    interval_only: bool = False,
) -> Optional[Any]:
    """
    按名称或别名列表查找层，按别名顺序优先匹配。
    默认忽略大小写与首尾空白。
    """
    norm_aliases = _normalize_aliases(aliases)
    if not norm_aliases:
        return None

    tiers = list(getattr(tg, "tiers", ()) or ())
    if interval_only:
        tiers = [t for t in tiers if is_interval_tier(t)]
    if not tiers:
        return None

    for alias in norm_aliases:
        target = alias if case_sensitive else alias.lower()
        for tier in tiers:
            raw_name = str(getattr(tier, "name", "") or "").strip()
            cmp_name = raw_name if case_sensitive else raw_name.lower()
            if cmp_name == target:
                return tier
    return None


def find_interval_tier(
    tg: Any,
    aliases: Union[str, Sequence[str]],
    *,
    case_sensitive: bool = False,
) -> Optional[Any]:
    """按名称或别名列表查找 `IntervalTier`（默认大小写不敏感）。"""
    return find_tier(tg, aliases, case_sensitive=case_sensitive, interval_only=True)


def resolve_standard_tiers(
    tg: Any,
    *,
    fallback_first_interval: bool = True,
) -> StandardTiers:
    """
    统一解析 PhonTracer 标准三层（words / chars / groups）。
    - 统一大小写不敏感与单复数别名：`words`/`word`、`chars`/`char`、`groups`/`group`。
    - 若未找到 `words` 层且 `fallback_first_interval=True`，回退到首个 `IntervalTier`。
    """
    words_tier = find_interval_tier(tg, WORDS_TIER_ALIASES)
    chars_tier = find_interval_tier(tg, CHARS_TIER_ALIASES)
    groups_tier = find_interval_tier(tg, GROUPS_TIER_ALIASES)

    if words_tier is None and fallback_first_interval:
        for tier in getattr(tg, "tiers", ()) or ():
            if is_interval_tier(tier):
                words_tier = tier
                break

    return StandardTiers(words=words_tier, chars=chars_tier, groups=groups_tier)


def _iter_tier_items(tier: Any) -> List[Any]:
    if is_interval_tier(tier):
        return list(getattr(tier, "intervals", None) if getattr(tier, "intervals", None) is not None else tier)
    if is_point_tier(tier):
        return list(getattr(tier, "points", None) if getattr(tier, "points", None) is not None else tier)
    try:
        return list(tier)
    except TypeError:
        return []


def _build_tier_infos(tg: Any, tg_xmin: float, tg_xmax: float) -> List[TextGridTierInfo]:
    infos: List[TextGridTierInfo] = []
    for tier in getattr(tg, "tiers", ()) or ():
        interval_flag = is_interval_tier(tier)
        kind = "interval" if interval_flag else "point"
        items = _iter_tier_items(tier)
        non_empty = sum(1 for item in items if str(getattr(item, "mark", "") or "").strip())
        t_xmin = float(getattr(tier, "minTime", tg_xmin) if getattr(tier, "minTime", None) is not None else tg_xmin)
        t_xmax = float(getattr(tier, "maxTime", tg_xmax) if getattr(tier, "maxTime", None) is not None else tg_xmax)
        infos.append(
            TextGridTierInfo(
                name=str(getattr(tier, "name", "") or ""),
                kind=kind,
                count=len(items),
                non_empty_count=non_empty,
                xmin=t_xmin,
                xmax=t_xmax,
            )
        )
    return infos


def _recommend_tiers(tiers: Sequence[TextGridTierInfo]) -> Tuple[Optional[str], Optional[str], Optional[str], bool]:
    """
    按扩展别名表推荐 `(word_tier, char_tier, group_tier, matched_standard_word)`。
    """
    interval_tiers = [t for t in tiers if t.kind == "interval"]
    point_tiers = [t for t in tiers if t.kind == "point"]

    def match_by_aliases(
        pool: Sequence[TextGridTierInfo],
        aliases: Sequence[str],
        excluded: set,
    ) -> Optional[str]:
        for alias in aliases:
            target = alias.lower()
            for t in pool:
                if t.name in excluded:
                    continue
                if t.name.strip().lower() == target:
                    return t.name
        return None

    # 1. 分组层（仅区间层）
    rec_group = match_by_aliases(interval_tiers, GROUP_TIER_RECOMMEND_ALIASES, set())
    used = {rec_group} if rec_group else set()

    # 2. 词层：优先标准 words/word -> 扩展区间层别名 -> 首个非空区间层 -> 首个区间层 -> 标记点层
    matched_standard_word = False
    rec_word = match_by_aliases(interval_tiers, WORDS_TIER_ALIASES, used)
    if rec_word is not None:
        matched_standard_word = True
    else:
        rec_word = match_by_aliases(interval_tiers, WORD_TIER_RECOMMEND_ALIASES, used)

    if rec_word is None and interval_tiers:
        remaining_iv = [t for t in interval_tiers if t.name not in used]
        if not remaining_iv:
            remaining_iv = list(interval_tiers)
        non_empty_iv = [t for t in remaining_iv if t.non_empty_count > 0]
        rec_word = (non_empty_iv[0] if non_empty_iv else remaining_iv[0]).name

    if rec_word is None and point_tiers:
        rec_word = match_by_aliases(point_tiers, WORD_TIER_RECOMMEND_ALIASES, used)
        if rec_word is None:
            non_empty_pt = [t for t in point_tiers if t.non_empty_count > 0]
            rec_word = (non_empty_pt[0] if non_empty_pt else point_tiers[0]).name

    if rec_word:
        used.add(rec_word)

    # 3. 字/核层：先查剩余区间层，再查剩余标记点层
    rec_char = match_by_aliases(interval_tiers, CHAR_TIER_RECOMMEND_ALIASES, used)
    if rec_char is None:
        rec_char = match_by_aliases(point_tiers, CHAR_TIER_RECOMMEND_ALIASES, used)

    return rec_word, rec_char, rec_group, matched_standard_word


def _compute_diagnostics(
    tg: Any,
    tg_xmin: float,
    tg_xmax: float,
    *,
    audio_duration: Optional[float] = None,
) -> TextGridDiagnostics:
    overlap_count = 0
    tiny_overlap_count = 0
    gap_count = 0
    zero_duration_count = 0
    micro_segment_count = 0
    out_of_domain_count = 0
    exceeds_audio_count = 0

    has_audio = audio_duration is not None and float(audio_duration) > 0.0
    audio_dur = float(audio_duration) if has_audio else 0.0

    for tier in getattr(tg, "tiers", ()) or ():
        t_xmin = float(getattr(tier, "minTime", tg_xmin) if getattr(tier, "minTime", None) is not None else tg_xmin)
        t_xmax = float(getattr(tier, "maxTime", tg_xmax) if getattr(tier, "maxTime", None) is not None else tg_xmax)
        dom_lo = min(tg_xmin, t_xmin) - _EPS
        dom_hi = max(tg_xmax, t_xmax) + _EPS

        if is_interval_tier(tier):
            intervals = _iter_tier_items(tier)
            prev_max: Optional[float] = None
            for iv in intervals:
                iv_min = float(getattr(iv, "minTime", 0.0) or 0.0)
                iv_max = float(getattr(iv, "maxTime", 0.0) or 0.0)
                mark = str(getattr(iv, "mark", "") or "").strip()
                dur = iv_max - iv_min

                if dur <= 1e-9:
                    zero_duration_count += 1
                elif dur < _MICRO_SEGMENT_SEC and mark:
                    micro_segment_count += 1

                if iv_min < dom_lo or iv_max > dom_hi:
                    out_of_domain_count += 1

                if has_audio and mark and iv_max > audio_dur + 1e-3:
                    exceeds_audio_count += 1

                if prev_max is not None:
                    diff = prev_max - iv_min
                    if diff > _EPS:
                        overlap_count += 1
                        if diff <= _TINY_OVERLAP_SEC:
                            tiny_overlap_count += 1
                    elif -diff > 1e-5:
                        gap_count += 1
                prev_max = iv_max if prev_max is None else max(prev_max, iv_max)
        elif is_point_tier(tier):
            points = _iter_tier_items(tier)
            for pt in points:
                p_time = float(getattr(pt, "time", getattr(pt, "number", 0.0)) or 0.0)
                mark = str(getattr(pt, "mark", "") or "").strip()
                if p_time < dom_lo or p_time > dom_hi:
                    out_of_domain_count += 1
                if has_audio and mark and p_time > audio_dur + 1e-3:
                    exceeds_audio_count += 1

    has_nonzero_xmin = abs(tg_xmin) > 1e-4

    return TextGridDiagnostics(
        overlap_count=overlap_count,
        tiny_overlap_count=tiny_overlap_count,
        gap_count=gap_count,
        zero_duration_count=zero_duration_count,
        micro_segment_count=micro_segment_count,
        out_of_domain_count=out_of_domain_count,
        exceeds_audio_count=exceeds_audio_count,
        has_nonzero_xmin=has_nonzero_xmin,
        xmin=tg_xmin,
        xmax=tg_xmax,
    )


def _compute_is_standard_clean(
    tiers: Sequence[TextGridTierInfo],
    diagnostics: TextGridDiagnostics,
    recommended_word_tier: Optional[str],
    matched_standard_word: bool,
) -> bool:
    if not recommended_word_tier:
        return False

    word_info = next((t for t in tiers if t.name == recommended_word_tier), None)
    if word_info is None or word_info.kind != "interval":
        return False

    interval_tiers = [t for t in tiers if t.kind == "interval"]
    # 多区间层文件若未命中明确标准 words/word 层，则需要用户确认层映射
    if not matched_standard_word and len(interval_tiers) > 1:
        return False

    # 存在非零起点、重叠或越界高危问题时不静默直通
    if (
        diagnostics.has_nonzero_xmin
        or diagnostics.overlap_count > 0
        or diagnostics.out_of_domain_count > 0
        or diagnostics.exceeds_audio_count > 0
    ):
        return False

    return True


def load_textgrid_document(
    path: PathLike,
    *,
    audio_duration: Optional[float] = None,
    prefer_bridge: bool = True,
) -> TextGridDocument:
    """
    加载 TextGrid 并返回带层级摘要、诊断与自动层推荐的 `TextGridDocument`。
    """
    path_str, tg_obj, source_format, source_encoding, used_bridge = _parse_file_internal(
        path,
        strict=False,
        prefer_bridge=bool(prefer_bridge and _DEFAULT_PREFER_BRIDGE) if prefer_bridge else False,
    )

    tg_xmin = float(getattr(tg_obj, "minTime", 0.0) or 0.0)
    tg_xmax = float(getattr(tg_obj, "maxTime", 0.0) or 0.0)

    tier_infos = _build_tier_infos(tg_obj, tg_xmin, tg_xmax)
    if tg_xmax <= tg_xmin and tier_infos:
        tg_xmax = max(t.xmax for t in tier_infos)

    diagnostics = _compute_diagnostics(
        tg_obj,
        tg_xmin,
        tg_xmax,
        audio_duration=audio_duration,
    )
    rec_word, rec_char, rec_group, matched_standard_word = _recommend_tiers(tier_infos)
    is_clean = _compute_is_standard_clean(
        tier_infos,
        diagnostics,
        rec_word,
        matched_standard_word,
    )

    return TextGridDocument(
        path=path_str,
        tg=tg_obj,
        xmin=tg_xmin,
        xmax=tg_xmax,
        tiers=tier_infos,
        diagnostics=diagnostics,
        recommended_word_tier=rec_word,
        recommended_char_tier=rec_char,
        recommended_group_tier=rec_group,
        source_format=source_format,
        source_encoding=source_encoding,
        used_bridge=used_bridge,
        is_standard_clean=is_clean,
    )


# ---------------------------------------------------------------------------
# 零黑话中文友好提示
# ---------------------------------------------------------------------------

def _count_exceeds_audio(doc: TextGridDocument, audio_duration: Optional[float], shift_nonzero_xmin: bool) -> int:
    if audio_duration is None or float(audio_duration) <= 0.0:
        return doc.diagnostics.exceeds_audio_count
    dur = float(audio_duration)
    offset = doc.xmin if (shift_nonzero_xmin and abs(doc.xmin) > 1e-9) else 0.0
    count = 0
    for tier in getattr(doc.tg, "tiers", ()) or ():
        if is_interval_tier(tier):
            for iv in _iter_tier_items(tier):
                if str(getattr(iv, "mark", "") or "").strip():
                    if float(getattr(iv, "maxTime", 0.0) or 0.0) - offset > dur + 1e-3:
                        count += 1
        elif is_point_tier(tier):
            for pt in _iter_tier_items(tier):
                if str(getattr(pt, "mark", "") or "").strip():
                    if float(getattr(pt, "time", getattr(pt, "number", 0.0)) or 0.0) - offset > dur + 1e-3:
                        count += 1
    return count


def format_friendly_notices(
    doc: TextGridDocument,
    *,
    audio_duration: Optional[float] = None,
    fix_overlaps: bool = True,
    shift_nonzero_xmin: bool = False,
    clamp_to_audio: bool = True,
) -> List[Dict[str, str]]:
    """
    生成通俗易懂、零技术黑话的中文提示列表：
    每项格式 `{"level": "ok"|"info"|"warn", "text": "..."}`。
    """
    notices: List[Dict[str, str]] = []
    diag = doc.diagnostics

    word_info = next((t for t in doc.tiers if t.name == doc.recommended_word_tier), None)
    if word_info is not None and word_info.kind == "point":
        notices.append({
            "level": "info",
            "text": "当前选中的是标记点层，将按相邻标记点自动连成词条区间。",
        })

    if diag.has_nonzero_xmin:
        if shift_nonzero_xmin:
            notices.append({
                "level": "info",
                "text": f"标注起点位于 {doc.xmin:.2f} 秒，导入时已自动对齐到音频开头。",
            })
        else:
            notices.append({
                "level": "warn",
                "text": f"标注起点不是从 0 秒开始（当前为 {doc.xmin:.2f} 秒），如与音频错位可勾选“起点对齐音频开头”。",
            })

    if diag.overlap_count > 0:
        if fix_overlaps:
            notices.append({
                "level": "info",
                "text": f"检测到 {diag.overlap_count} 处边界轻微重叠，导入时已自动平滑衔接。",
            })
        else:
            notices.append({
                "level": "warn",
                "text": f"检测到 {diag.overlap_count} 处边界轻微重叠，建议勾选“平滑轻微重叠”。",
            })

    exceeds_cnt = _count_exceeds_audio(doc, audio_duration, shift_nonzero_xmin)
    if exceeds_cnt > 0:
        if clamp_to_audio:
            notices.append({
                "level": "info",
                "text": f"有 {exceeds_cnt} 条标注超出音频长度，导入时已自动裁剪到音频范围内。",
            })
        else:
            notices.append({
                "level": "warn",
                "text": f"有 {exceeds_cnt} 条标注超出音频长度，建议勾选“裁剪超出音频的部分”。",
            })

    if diag.zero_duration_count > 0:
        notices.append({
            "level": "info",
            "text": f"检测到 {diag.zero_duration_count} 处零时长边界，导入时将自动跳过。",
        })

    if not notices:
        word_count = word_info.non_empty_count if word_info is not None else 0
        if word_count > 0:
            notices.append({
                "level": "ok",
                "text": f"对齐良好 · 共 {word_count} 个词条",
            })
        else:
            notices.append({
                "level": "ok",
                "text": "文件格式正常，可选择对应标注层导入。",
            })

    return notices


# ---------------------------------------------------------------------------
# 宽容段落提取（支持 IntervalTier + PointTier + 平滑/归零/裁剪）
# ---------------------------------------------------------------------------

def _resolve_requested_tier(
    tg: Any,
    requested_name: Optional[str],
    recommended_name: Optional[str],
) -> Optional[Any]:
    if requested_name is not None:
        cleaned = str(requested_name).strip()
        if cleaned.lower() in _DISABLE_TIER_SENTINELS or cleaned in _DISABLE_TIER_SENTINELS:
            return None
        tier = find_tier(tg, cleaned, case_sensitive=True)
        if tier is None:
            tier = find_tier(tg, cleaned, case_sensitive=False)
        return tier

    if recommended_name:
        tier = find_tier(tg, recommended_name, case_sensitive=True)
        if tier is None:
            tier = find_tier(tg, recommended_name, case_sensitive=False)
        return tier
    return None


def _smooth_sorted_spans(spans: List[Tuple[float, float, str]]) -> List[Tuple[float, float, str]]:
    """对按时间排序的区间列表做温和中点平滑，消除相邻重叠。"""
    if len(spans) <= 1:
        return spans
    out: List[Tuple[float, float, str]] = [spans[0]]
    for start, end, label in spans[1:]:
        p_start, p_end, p_label = out[-1]
        if start < p_end:
            mid = (p_end + start) / 2.0
            if p_start < mid < end:
                out[-1] = (p_start, mid, p_label)
                start = mid
            else:
                start = p_end
        if end > start + 1e-9:
            out.append((start, end, label))
    return out


def _extract_word_spans_from_tier(
    word_tier: Any,
    *,
    offset: float,
    domain_end: float,
    point_mode: str,
) -> List[Tuple[float, float, str]]:
    spans: List[Tuple[float, float, str]] = []
    if is_interval_tier(word_tier):
        for iv in _iter_tier_items(word_tier):
            lbl = str(getattr(iv, "mark", "") or "").strip()
            if not lbl:
                continue
            s = float(getattr(iv, "minTime", 0.0) or 0.0) - offset
            e = float(getattr(iv, "maxTime", 0.0) or 0.0) - offset
            if e > s + 1e-9:
                spans.append((s, e, lbl))
        spans.sort(key=lambda item: (item[0], item[1]))
        return spans

    if is_point_tier(word_tier):
        raw_pts: List[Tuple[float, str]] = []
        for pt in _iter_tier_items(word_tier):
            t = float(getattr(pt, "time", getattr(pt, "number", 0.0)) or 0.0) - offset
            m = str(getattr(pt, "mark", "") or "").strip()
            raw_pts.append((t, m))
        raw_pts.sort(key=lambda item: item[0])
        if not raw_pts:
            return []

        if point_mode == "window":
            half_win = 0.05
            for t, m in raw_pts:
                if not m:
                    continue
                s = max(0.0, t - half_win)
                e = t + half_win
                if e > s + 1e-9:
                    spans.append((s, e, m))
            return spans

        # 默认 point_mode == "intervals"：相邻点构成区间，以起点非空标记为文本
        for idx, (t, m) in enumerate(raw_pts):
            if not m:
                continue
            next_t = raw_pts[idx + 1][0] if idx + 1 < len(raw_pts) else domain_end
            if next_t > t + 1e-9:
                spans.append((t, next_t, m))
        return spans

    return []


def _match_group_label(
    group_tier: Optional[Any],
    start: float,
    end: float,
    *,
    offset: float,
) -> str:
    if group_tier is None:
        return _DEFAULT_GROUP_NAME

    center = (start + end) / 2.0
    if is_interval_tier(group_tier):
        best_overlap = 0.0
        best_label = _DEFAULT_GROUP_NAME
        for g_iv in _iter_tier_items(group_tier):
            g_lbl = str(getattr(g_iv, "mark", "") or "").strip()
            if not g_lbl:
                continue
            gs = float(getattr(g_iv, "minTime", 0.0) or 0.0) - offset
            ge = float(getattr(g_iv, "maxTime", 0.0) or 0.0) - offset
            if gs <= center <= ge:
                return g_lbl
            ov = min(end, ge) - max(start, gs)
            if ov > best_overlap:
                best_overlap = ov
                best_label = g_lbl
        return best_label

    if is_point_tier(group_tier):
        candidate = _DEFAULT_GROUP_NAME
        best_t = -math.inf
        for pt in _iter_tier_items(group_tier):
            g_lbl = str(getattr(pt, "mark", "") or "").strip()
            if not g_lbl:
                continue
            t = float(getattr(pt, "time", getattr(pt, "number", 0.0)) or 0.0) - offset
            if t <= center + _EPS and t >= best_t:
                best_t = t
                candidate = g_lbl
        return candidate

    return _DEFAULT_GROUP_NAME


def _extract_chars_for_word(
    char_tier: Optional[Any],
    start: float,
    end: float,
    label: str,
    *,
    offset: float,
    fix_overlaps: bool,
) -> Tuple[List[List[float]], List[float]]:
    if char_tier is not None:
        if is_interval_tier(char_tier):
            matched: List[Tuple[float, float, str]] = []
            for c_iv in _iter_tier_items(char_tier):
                c_lbl = str(getattr(c_iv, "mark", "") or "").strip()
                if not c_lbl:
                    continue
                cs = float(getattr(c_iv, "minTime", 0.0) or 0.0) - offset
                ce = float(getattr(c_iv, "maxTime", 0.0) or 0.0) - offset
                if ce <= cs + 1e-9:
                    continue
                c_center = (cs + ce) / 2.0
                ov = min(end, ce) - max(start, cs)
                if (start <= c_center <= end) or (ov > 0.0 and ov >= 0.5 * (ce - cs)):
                    clamped_s = max(start, cs)
                    clamped_e = min(end, ce)
                    if clamped_e > clamped_s + 1e-9:
                        matched.append((clamped_s, clamped_e, c_lbl))
            matched.sort(key=lambda item: (item[0], item[1]))
            if fix_overlaps and len(matched) > 1:
                matched = _smooth_sorted_spans(matched)
            if matched:
                chars_bounds = [[s, e] for s, e, _ in matched]
                inner_splits = [matched[j][1] for j in range(len(matched) - 1)]
                return chars_bounds, inner_splits

        elif is_point_tier(char_tier):
            split_pts: List[float] = []
            for pt in _iter_tier_items(char_tier):
                t = float(getattr(pt, "time", getattr(pt, "number", 0.0)) or 0.0) - offset
                if start + 1e-5 < t < end - 1e-5:
                    split_pts.append(t)
            split_pts.sort()
            deduped: List[float] = []
            for t in split_pts:
                if not deduped or t - deduped[-1] > 1e-5:
                    deduped.append(t)
            if deduped:
                edges = [start] + deduped + [end]
                chars_bounds = [[edges[j], edges[j + 1]] for j in range(len(edges) - 1)]
                return chars_bounds, deduped

    # 回退：按音节数均分
    syls = split_into_syllables(label)
    w_len = len(syls)
    if w_len > 1:
        step = (end - start) / float(w_len)
        edges = [start + step * j for j in range(w_len)] + [end]
        chars_bounds = [[edges[j], edges[j + 1]] for j in range(w_len)]
        inner_splits = edges[1:-1]
        return chars_bounds, inner_splits
    return [[start, end]], []


def extract_segments_from_document(
    doc: TextGridDocument,
    *,
    word_tier_name: Optional[str] = None,
    char_tier_name: Optional[str] = None,
    group_tier_name: Optional[str] = None,
    audio_duration: Optional[float] = None,
    fix_overlaps: bool = True,
    shift_nonzero_xmin: bool = False,
    clamp_to_audio: bool = True,
    point_mode: str = "intervals",
) -> List[Dict[str, Any]]:
    """
    从 `TextGridDocument` 宽容提取标准词条段落列表。
    每项返回：
    `{"label", "group", "start", "end", "chars_bounds", "inner_splits", "from_textgrid": True}`。
    """
    word_tier = _resolve_requested_tier(doc.tg, word_tier_name, doc.recommended_word_tier)
    if word_tier is None:
        return []

    char_tier = _resolve_requested_tier(doc.tg, char_tier_name, doc.recommended_char_tier)
    group_tier = _resolve_requested_tier(doc.tg, group_tier_name, doc.recommended_group_tier)

    # 避免字层或分组层意外指向词层本身（仅在未显式指定时保护）
    if char_tier is word_tier and char_tier_name is None:
        char_tier = None
    if group_tier is word_tier and group_tier_name is None:
        group_tier = None

    offset = doc.xmin if (shift_nonzero_xmin and abs(doc.xmin) > 1e-9) else 0.0
    t_max_raw = float(getattr(word_tier, "maxTime", doc.xmax) or doc.xmax)
    domain_end = max(t_max_raw, doc.xmax) - offset
    if audio_duration is not None and float(audio_duration) > 0.0:
        domain_end = max(domain_end, float(audio_duration))

    spans = _extract_word_spans_from_tier(
        word_tier,
        offset=offset,
        domain_end=domain_end,
        point_mode=point_mode,
    )
    if not spans:
        return []

    if fix_overlaps:
        spans = _smooth_sorted_spans(spans)

    has_audio = audio_duration is not None and float(audio_duration) > 0.0
    audio_dur = float(audio_duration) if has_audio else 0.0

    segments: List[Dict[str, Any]] = []
    for start, end, label in spans:
        if clamp_to_audio:
            start = max(0.0, start)
            if has_audio:
                end = min(audio_dur, end)
        if end <= start + _EPS:
            continue

        group_name = _match_group_label(group_tier, start, end, offset=offset)
        chars_bounds, inner_splits = _extract_chars_for_word(
            char_tier,
            start,
            end,
            label,
            offset=offset,
            fix_overlaps=fix_overlaps,
        )
        segments.append({
            "label": label,
            "group": group_name,
            "start": float(start),
            "end": float(end),
            "chars_bounds": chars_bounds,
            "inner_splits": inner_splits,
            "from_textgrid": True,
        })

    return segments


__all__ = [
    "WORDS_TIER_ALIASES",
    "CHARS_TIER_ALIASES",
    "GROUPS_TIER_ALIASES",
    "WORD_TIER_RECOMMEND_ALIASES",
    "CHAR_TIER_RECOMMEND_ALIASES",
    "GROUP_TIER_RECOMMEND_ALIASES",
    "TextGridParseError",
    "StandardTiers",
    "TextGridTierInfo",
    "TextGridDiagnostics",
    "TextGridDocument",
    "detect_textgrid_encoding",
    "load_textgrid",
    "load_textgrid_document",
    "format_friendly_notices",
    "extract_segments_from_document",
    "is_interval_tier",
    "is_point_tier",
    "find_tier",
    "find_interval_tier",
    "resolve_standard_tiers",
    "register_textgrid_engine",
    "unregister_textgrid_engine",
    "get_registered_engines",
    "set_default_prefer_bridge",
    "get_default_prefer_bridge",
]
