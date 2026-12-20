# -*- coding: utf-8 -*-
"""
纯 Python 标准库文本切分先验分析器 (Layer 0)

移植自 `TGrid/apps/web/src/utils/smartSplit.ts`，为 `TGrid-AcouSeg 2.0` (`SegNetV2`)
神经声学切分提供：
  - `units`: 切分出的语义/声学单元列表
  - `duration_weights`: 各单元相对时长先验权重
  - `acoustic_classes`: 各单元声学发音类别（`voiceless-obs` / `voiced-obs` / `nasal-liquid` / `vowel` / `syllable` / `other`）
  - `granularity`: `"syllable"` 或 `"phone"`

规则要点：
  - 汉字/多字词/假名/谚文/拼音/调尾锚点多音节串默认判定为 `"syllable"`；
  - 显式 `/` 分隔音素（如 `p/a/t`、`tɕʰ/y/ə/n`）或纯 IPA 音素串（如 `tɕʰiŋ`、`pʰaːt`、`[sɪt]`）自动判定为 `"phone"`；
  - 若传入 `expected_count` 且默认切分单元数与 `expected_count` 不一致，优先选取匹配长度的候选方案，
    若仍不匹配则平滑对齐生成与 `expected_count` 长度严格一致的先验。
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Character & Phonetic Classification Tables (ported from smartSplit.ts)
# ---------------------------------------------------------------------------

_SMALL_YOON_KANA = frozenset("ゃゅょぁぃぅぇぉゎャュョァィゥェォヮヵヶ")
_SENTENCE_END_PUNCT_RE = re.compile(r"[。！？!?…]")
_SENTENCE_EDGE_PUNCT_CHARS = ".,!?;:，。！？；：、…“”‘’\"'（）()《》【】「」『』"

_CHAO_TONE_CHARS = frozenset("˥˦˧˨˩")
_CHAO_TONE_RE = re.compile(r"[˥˦˧˨˩]")
_NUMERIC_TONE_SEQ_RE = re.compile(r"^[0-5]{1,3}(?:[-/][0-5]{1,3})?$")
_PURE_TONE_TEXT_RE = re.compile(
    r"^(?:[˥˦˧˨˩]+(?:[-/][˥˦˧˨˩]+)?|[0-5]{1,3}(?:[-/][0-5]{1,3})?)$"
)
_TRAILING_CHAO_TONE_RE = re.compile(r"([˥˦˧˨˩]+(?:[-/][˥˦˧˨˩]+)?)$")
_TRAILING_NUMERIC_TONE_RE = re.compile(r"([0-5]{1,3}(?:[-/][0-5]{1,3})?)$")

_COMBINING_TONE_MARKS = frozenset(
    "\u0300\u0301\u0302\u0304\u030B\u030C\u030F\u1DC4\u1DC5\u1DC6\u1DC7\u1DC8\u1DC9"
)
_SYLLABIC_MARKS = frozenset("\u0329\u030D")
_VOICELESS_DIACRITICS = frozenset("\u0325\u030A")

_STRESS_MARKS = frozenset(["ˈ", "ˌ"])
_PRE_NASAL_SUPERSCRIPTS = frozenset(["ᵐ", "ⁿ", "ᵑ", "ᶮ", "ᶯ"])
_IPA_POST_MODIFIERS = frozenset(
    [
        "ʰ", "ʱ", "ʷ", "ʲ", "ˠ", "ˤ", "ˀ", "ⁿ", "ˡ", "˞", "ʼ", "ː", "ˑ",
        "ʳ", "ʴ", "ʵ", "ʶ", "ʸ", "ˢ", "ˣ", "ᵐ", "ᵑ", "ᶿ", "ᶹ", "ˁ", "ᶣ",
        "ᶢ", "ᶭ", "ᶠ", "ᵈ", "ᵗ", "ᶮ", "ᶯ",
    ]
)

_IMPLICIT_AFFRICATES = frozenset(
    [
        "ts", "dz", "tʂ", "dʐ", "ʈʂ", "ɖʐ", "tɕ", "dʑ", "tʃ", "dʒ",
        "pf", "bv", "tɬ", "dɮ", "cç", "ɟʝ",
    ]
)

_IPA_VOWELS = frozenset(
    [
        "a", "e", "i", "o", "u", "y",
        "ɪ", "ʏ", "ʊ", "ø", "ɘ", "ɵ", "ɤ", "ə", "ɛ", "œ", "ɜ", "ɞ",
        "ʌ", "ɔ", "æ", "ɐ", "ɶ", "ɑ", "ɒ", "ɨ", "ʉ", "ɯ",
        "ɚ", "ɝ", "ɿ", "ʅ", "ʮ", "ʯ",
    ]
)

_SHORT_HIGH_CENTRAL_VOWELS = frozenset(
    ["ə", "ɨ", "ʉ", "ɪ", "ʏ", "ʊ", "ɘ", "ɵ", "ɿ", "ʅ", "ʮ", "ʯ"]
)

_VOICELESS_STOPS = frozenset(["p", "t", "ʈ", "c", "k", "q", "ʡ", "ʔ"])
_VOICED_STOPS = frozenset(
    ["b", "d", "ɖ", "ɟ", "g", "ɡ", "ɢ", "ɓ", "ɗ", "ᶑ", "ʄ", "ɠ", "ʛ"]
)
_VOICELESS_FRICATIVES = frozenset(
    ["ɸ", "f", "θ", "s", "ʃ", "ʂ", "ç", "x", "χ", "ħ", "h", "ɬ", "ɕ", "ɧ"]
)
_VOICED_FRICATIVES = frozenset(
    ["β", "v", "ð", "z", "ʒ", "ʐ", "ʝ", "ɣ", "ʁ", "ʕ", "ɦ", "ɮ", "ʑ"]
)
_NASALS = frozenset(["m", "ɱ", "n", "ɳ", "ɲ", "ŋ", "ɴ"])
_LIQUIDS = frozenset(["l", "ɭ", "ʎ", "ʟ", "r", "ɾ", "ɽ", "ʀ", "ʙ", "ɺ", "ɹ", "ɻ"])
_GLIDES = frozenset(["j", "w", "ɥ", "ɰ", "ʋ"])

_VOICELESS_AFFRICATES = frozenset(["ts", "tʂ", "ʈʂ", "tɕ", "tʃ", "pf", "tɬ", "cç"])
_VOICED_AFFRICATES = frozenset(["dz", "dʐ", "ɖʐ", "dʑ", "dʒ", "bv", "dɮ", "ɟʝ"])

_STOP_LIKE_FOR_EJECTIVE = frozenset(
    ["p", "t", "ʈ", "c", "k", "q", "ts", "tʂ", "ʈʂ", "tɕ", "tʃ", "tɬ", "cç"]
)

_IPA_DISTINCTIVE_RE = re.compile(
    r"[ʰʱʷʲˠˤˀːˑʼˈˌɑɒæɐəɚɛɜɝɪɨɯɵøœɔʊʉʌɤɿʅʮʯʈɖɟɡɢʔɸβθðʃʒʂʐɕʑçʝɣχʁħʕɦɬɮɱɳɲŋɴɾɽɹɻɭʎʟɥɰʋ\u0361\u035C˥˦˧˨˩]"
)

_CJK_LIGHT_CLITICS = frozenset(
    "的了着过吗呢吧啊呀嘛个子儿嘅咗啦咩啲"
)

_HANZI_ORDINAL_PREFIX = frozenset(
    "第共约近达超满剩差前后增减加乘除正负每按分拆选含有"
)
_HANZI_MEASURE_AFTER_NUM = frozenset(
    "声调组次个段层遍名位种类级号章节页行列秒分时天日月年岁米克元块人条句字词音"
)

_HANGUL_L = [
    "ㄱ", "ㄲ", "ㄴ", "ㄷ", "ㄸ", "ㄹ", "ㅁ", "ㅂ", "ㅃ",
    "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅉ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
]
_HANGUL_V = [
    "ㅏ", "ㅐ", "ㅑ", "ㅒ", "ㅓ", "ㅔ", "ㅕ", "ㅖ", "ㅗ", "ㅘ",
    "ㅙ", "ㅚ", "ㅛ", "ㅜ", "ㅝ", "ㅞ", "ㅟ", "ㅠ", "ㅡ", "ㅢ", "ㅣ",
]
_HANGUL_T = [
    "", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ", "ㄽ", "ㄾ",
    "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
]

_VOICELESS_JAMO = frozenset(
    ["ㄱ", "ㄲ", "ㄷ", "ㄸ", "ㅂ", "ㅃ", "ㅅ", "ㅆ", "ㅈ", "ㅉ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ"]
)
_NASAL_LIQUID_JAMO = frozenset(["ㄴ", "ㄹ", "ㅁ", "ㅇ"])

_PINYIN_SYLLABLES = frozenset(
    [
        "a", "o", "e", "ai", "ei", "ao", "ou", "an", "en", "ang", "eng", "er",
        "yi", "ya", "ye", "yao", "you", "yan", "yin", "yang", "ying", "yong",
        "wu", "wa", "wo", "wai", "wei", "wan", "wen", "wang", "weng",
        "yu", "yue", "yuan", "yun", "yo", "lo", "hm", "hng", "ng", "m", "n",
        "ba", "bo", "bai", "bei", "bao", "ban", "ben", "bang", "beng",
        "bi", "bie", "biao", "bian", "bin", "bing", "bu",
        "pa", "po", "pai", "pei", "pao", "pou", "pan", "pen", "pang", "peng",
        "pi", "pie", "piao", "pian", "pin", "ping", "pu",
        "ma", "mo", "me", "mai", "mei", "mao", "mou", "man", "men", "mang", "meng",
        "mi", "mie", "miao", "miu", "mian", "min", "ming", "mu",
        "fa", "fo", "fei", "fou", "fan", "fen", "fang", "feng", "fu", "fiao",
        "da", "de", "dai", "dei", "dao", "dou", "dan", "den", "dang", "deng", "dong",
        "di", "dia", "die", "diao", "diu", "dian", "ding",
        "du", "duo", "dui", "duan", "dun",
        "ta", "te", "tai", "tei", "tao", "tou", "tan", "tang", "teng", "tong",
        "ti", "tie", "tiao", "tian", "ting",
        "tu", "tuo", "tui", "tuan", "tun",
        "na", "ne", "nai", "nei", "nao", "nou", "nan", "nen", "nang", "neng", "nong",
        "ni", "nie", "niao", "niu", "nian", "nin", "niang", "ning",
        "nu", "nuo", "nuan", "nun", "nv", "nve",
        "la", "le", "lai", "lei", "lao", "lou", "lan", "lang", "leng", "long",
        "li", "lia", "lie", "liao", "liu", "lian", "lin", "liang", "ling",
        "lu", "luo", "luan", "lun", "lv", "lve",
        "ga", "ge", "gai", "gei", "gao", "gou", "gan", "gen", "gang", "geng", "gong",
        "gu", "gua", "guo", "guai", "gui", "guan", "gun", "guang",
        "ka", "ke", "kai", "kei", "kao", "kou", "kan", "ken", "kang", "keng", "kong",
        "ku", "kua", "kuo", "kuai", "kui", "kuan", "kun", "kuang",
        "ha", "he", "hai", "hei", "hao", "hou", "han", "hen", "hang", "heng", "hong",
        "hu", "hua", "huo", "huai", "hui", "huan", "hun", "huang",
        "ji", "jia", "jie", "jiao", "jiu", "jian", "jin", "jiang", "jing", "jiong",
        "ju", "jue", "juan", "jun",
        "qi", "qia", "qie", "qiao", "qiu", "qian", "qin", "qiang", "qing", "qiong",
        "qu", "que", "quan", "qun",
        "xi", "xia", "xie", "xiao", "xiu", "xian", "xin", "xiang", "xing", "xiong",
        "xu", "xue", "xuan", "xun",
        "zha", "zhe", "zhi", "zhai", "zhei", "zhao", "zhou", "zhan", "zhen", "zhang", "zheng", "zhong",
        "zhu", "zhua", "zhuo", "zhuai", "zhui", "zhuan", "zhun", "zhuang",
        "cha", "che", "chi", "chai", "chao", "chou", "chan", "chen", "chang", "cheng", "chong",
        "chu", "chua", "chuo", "chuai", "chui", "chuan", "chun", "chuang",
        "sha", "she", "shi", "shai", "shei", "shao", "shou", "shan", "shen", "shang", "sheng",
        "shu", "shua", "shuo", "shuai", "shui", "shuan", "shun", "shuang",
        "re", "ri", "rao", "rou", "ran", "ren", "rang", "reng", "rong",
        "ru", "rua", "ruo", "rui", "ruan", "run",
        "za", "ze", "zi", "zai", "zei", "zao", "zou", "zan", "zen", "zang", "zeng", "zong",
        "zu", "zuo", "zui", "zuan", "zun",
        "ca", "ce", "ci", "cai", "cao", "cou", "can", "cen", "cang", "ceng", "cong",
        "cu", "cuo", "cui", "cuan", "cun",
        "sa", "se", "si", "sai", "sei", "sao", "sou", "san", "sen", "sang", "seng", "song",
        "su", "suo", "sui", "suan", "sun",
    ]
)

_PINYIN_TONE_CHAR_MAP: Dict[str, str] = {
    "ā": "a", "á": "a", "ǎ": "a", "à": "a",
    "ē": "e", "é": "e", "ě": "e", "è": "e", "ê": "e",
    "ī": "i", "í": "i", "ǐ": "i", "ì": "i",
    "ō": "o", "ó": "o", "ǒ": "o", "ò": "o",
    "ū": "u", "ú": "u", "ǔ": "u", "ù": "u",
    "ǖ": "v", "ǘ": "v", "ǚ": "v", "ǜ": "v", "ü": "v",
    "ń": "n", "ň": "n", "ǹ": "n", "ḿ": "m",
    "Ā": "a", "Á": "a", "Ǎ": "a", "À": "a",
    "Ē": "e", "É": "e", "Ě": "e", "È": "e", "Ê": "e",
    "Ī": "i", "Í": "i", "Ǐ": "i", "Ì": "i",
    "Ō": "o", "Ó": "o", "Ǒ": "o", "Ò": "o",
    "Ū": "u", "Ú": "u", "Ǔ": "u", "Ù": "u",
    "Ǖ": "v", "Ǘ": "v", "Ǚ": "v", "Ǜ": "v", "Ü": "v",
}

_ASYMMETRIC_WRAPPERS: Tuple[Tuple[str, str, bool], ...] = (
    ("[", "]", True),
    ("⟨", "⟩", True),
    ("(", ")", False),
    ("（", "）", False),
    ("“", "”", False),
    ("‘", "’", False),
    ("「", "」", False),
    ("『", "』", False),
    ("【", "】", False),
    ("《", "》", False),
)

_SANDHI_PLACEHOLDER = "\uE001"
_TONE_SANDHI_SLASH_NUM_RE = re.compile(r"([^\s/\d][0-5]{1,3})/([0-5]{1,3})(?=$|[^\d/])")
_TONE_SANDHI_SLASH_CHAO_RE = re.compile(r"([^\s/˥˦˧˨˩][˥˦˧˨˩]+)/([˥˦˧˨˩]+)(?=$|[^˥˦˧˨˩/])")
_TONE_SANDHI_HYPHEN_NUM_RE = re.compile(r"([0-5]{1,3})-([0-5]{1,3})(?=$|[^\d-])")
_TONE_SANDHI_HYPHEN_CHAO_RE = re.compile(r"([˥˦˧˨˩]+)-([˥˦˧˨˩]+)(?=$|[^˥˦˧˨˩-])")
_TONE_ANCHOR_RE = re.compile(r"[˥˦˧˨˩]+(?:[-/][˥˦˧˨˩]+)?|[0-5]{1,3}(?:[-/][0-5]{1,3})?")


# ---------------------------------------------------------------------------
# Unicode Script & Category Helpers
# ---------------------------------------------------------------------------

def _is_combining_mark(ch: str) -> bool:
    return len(ch) == 1 and unicodedata.category(ch).startswith("M")


def _is_punct_char(ch: str) -> bool:
    return len(ch) == 1 and unicodedata.category(ch).startswith("P")


def _is_punct_unit(text: str) -> bool:
    return bool(text) and all(_is_punct_char(ch) for ch in text)


def _is_hanzi_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x20000 <= cp <= 0x2A6DF
        or 0x2A700 <= cp <= 0x2B73F
        or 0x2B740 <= cp <= 0x2B81F
        or 0x2B820 <= cp <= 0x2CEAF
        or 0xF900 <= cp <= 0xFAFF
        or 0x2F800 <= cp <= 0x2FA1F
        or cp == 0x3007
    )


def _is_hangul_syllable(ch: str) -> bool:
    cp = ord(ch)
    return 0xAC00 <= cp <= 0xD7A3


def _is_hangul_any(ch: str) -> bool:
    cp = ord(ch)
    return (
        0xAC00 <= cp <= 0xD7A3
        or 0x1100 <= cp <= 0x11FF
        or 0x3130 <= cp <= 0x318F
        or 0xA960 <= cp <= 0xA97F
        or 0xD7B0 <= cp <= 0xD7FF
    )


def _is_kana_char(ch: str) -> bool:
    cp = ord(ch)
    return 0x3040 <= cp <= 0x309F or 0x30A0 <= cp <= 0x30FF or cp == 0x30FC


def _is_cjk_char(ch: str) -> bool:
    return _is_hanzi_char(ch) or _is_hangul_any(ch) or _is_kana_char(ch)


def _has_hanzi(text: str) -> bool:
    return any(_is_hanzi_char(ch) for ch in text)


def _has_hangul(text: str) -> bool:
    return any(_is_hangul_any(ch) for ch in text)


def _has_kana(text: str) -> bool:
    return any(_is_kana_char(ch) for ch in text)


def _has_cjk(text: str) -> bool:
    return any(_is_cjk_char(ch) for ch in text)


def _strip_combining_to_base(s: str) -> str:
    nfd = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in nfd if not _is_combining_mark(ch)).lower()


def _strip_sentence_edge_punct(s: str) -> str:
    return s.strip(_SENTENCE_EDGE_PUNCT_CHARS)


# ---------------------------------------------------------------------------
# IPA Atomic Tokenizer
# ---------------------------------------------------------------------------

class _IpaAtom:
    __slots__ = (
        "text",
        "base",
        "kind",
        "sonority",
        "acoustic_class",
        "has_aspiration",
        "is_long",
        "is_half_long",
        "is_stressed",
        "weight",
    )

    def __init__(
        self,
        text: str,
        base: str,
        kind: str,
        sonority: int,
        acoustic_class: str,
        has_aspiration: bool,
        is_long: bool,
        is_half_long: bool,
        is_stressed: bool,
        weight: float,
    ) -> None:
        self.text = text
        self.base = base
        self.kind = kind
        self.sonority = sonority
        self.acoustic_class = acoustic_class
        self.has_aspiration = has_aspiration
        self.is_long = is_long
        self.is_half_long = is_half_long
        self.is_stressed = is_stressed
        self.weight = weight


def _classify_single_base(
    raw_segment: str,
    base: str,
    has_aspiration: bool,
    is_long: bool,
    is_half_long: bool,
) -> Tuple[str, int, str, float]:
    nfd = unicodedata.normalize("NFD", raw_segment)
    is_nasalized = "\u0303" in nfd
    is_unreleased = "\u031A" in raw_segment or "̚" in raw_segment
    is_extra_short = "˘" in raw_segment or "\u0306" in nfd

    if any(ch in _SYLLABIC_MARKS for ch in raw_segment) and base not in _IPA_VOWELS:
        w = 1.8 if is_long else (1.5 if is_half_long else (0.95 if is_extra_short else 1.30))
        return ("vowel", 6, "vowel", w)

    if base in _IPA_VOWELS:
        if is_long:
            w = 1.98
        elif is_half_long:
            w = 1.68
        elif base in _SHORT_HIGH_CENTRAL_VOWELS:
            w = 1.20
        else:
            w = 1.42
        if is_nasalized:
            w *= 1.12
        if is_extra_short:
            w *= 0.78
        return ("vowel", 6, "vowel", round(w, 3))

    if base in _VOICELESS_AFFRICATES:
        return ("consonant", 1, "voiceless-obs", 1.05 if has_aspiration else 0.85)

    if base in _VOICED_AFFRICATES:
        return ("consonant", 1, "voiced-obs", 0.85)

    if "\u0361" in raw_segment or "\u035C" in raw_segment:
        first = base[0] if base else ""
        is_voiceless = (
            first in _VOICELESS_STOPS
            or first in _VOICELESS_FRICATIVES
            or any(ch in _VOICELESS_DIACRITICS for ch in raw_segment)
            or has_aspiration
        )
        return (
            "consonant",
            1,
            "voiceless-obs" if is_voiceless else "voiced-obs",
            1.05 if has_aspiration else 0.85,
        )

    if base in _VOICELESS_STOPS:
        if has_aspiration:
            w_stop = 1.02
        elif is_unreleased or base == "ʔ":
            w_stop = 0.50
        else:
            w_stop = 0.65
        return ("consonant", 1, "voiceless-obs", w_stop)

    if base in _VOICED_STOPS:
        devoiced = any(ch in _VOICELESS_DIACRITICS for ch in raw_segment) or has_aspiration
        return ("consonant", 1, "voiceless-obs" if devoiced else "voiced-obs", 0.75)

    if base in _VOICELESS_FRICATIVES:
        return ("consonant", 2, "voiceless-obs", 1.0)

    if base in _VOICED_FRICATIVES:
        devoiced = any(ch in _VOICELESS_DIACRITICS for ch in raw_segment)
        return ("consonant", 2, "voiceless-obs" if devoiced else "voiced-obs", 0.85)

    if base in _NASALS:
        return ("consonant", 3, "nasal-liquid", 1.3 if is_long else 0.95)

    if base in _LIQUIDS:
        return ("consonant", 4, "nasal-liquid", 1.25 if is_long else 0.9)

    if base in _GLIDES:
        return ("glide", 5, "nasal-liquid", 0.85)

    return ("other", 0, "other", 0.8)


def _is_stop_base(ch: str) -> bool:
    b = _strip_combining_to_base(ch)
    return b in _VOICELESS_STOPS or b in _VOICED_STOPS


def tokenize_ipa_atoms(text: str) -> List[_IpaAtom]:
    if not text:
        return []
    cps = list(text)

    units: List[str] = []
    for ch in cps:
        if ch in ("\u0361", "\u035C"):
            if units:
                units[-1] += ch
            else:
                units.append(ch)
            continue
        if _is_combining_mark(ch) and units:
            units[-1] += ch
        else:
            units.append(ch)

    bridged: List[str] = []
    i = 0
    while i < len(units):
        u = units[i]
        while (u.endswith("\u0361") or u.endswith("\u035C")) and i + 1 < len(units):
            i += 1
            u += units[i]
        bridged.append(u)
        i += 1

    raw_atoms: List[List[str]] = []  # [prefix, core, base, suffix]
    pending_prefix = ""
    i = 0
    while i < len(bridged):
        u = bridged[i]
        nxt = bridged[i + 1] if i + 1 < len(bridged) else ""

        if u in _STRESS_MARKS:
            pending_prefix += u
            i += 1
            continue

        if (
            u in _PRE_NASAL_SUPERSCRIPTS
            and nxt
            and _is_stop_base(nxt)
            and (
                not raw_atoms
                or bool(pending_prefix)
                or raw_atoms[-1][2] in _IPA_VOWELS
            )
        ):
            pending_prefix += u
            i += 1
            continue

        if u == "ʰ" and (not raw_atoms or bool(pending_prefix)) and nxt and _is_stop_base(nxt):
            pending_prefix += u
            i += 1
            continue

        if (
            (u in _IPA_POST_MODIFIERS or u in ("̚", "˘") or bool(_CHAO_TONE_RE.search(u)))
            and raw_atoms
            and not pending_prefix
        ):
            raw_atoms[-1][3] += u
            while i + 1 < len(bridged) and (
                bool(_CHAO_TONE_RE.search(bridged[i + 1]))
                or (
                    bridged[i + 1] in ("/", "-")
                    and i + 2 < len(bridged)
                    and bool(_CHAO_TONE_RE.search(bridged[i + 2]))
                )
            ):
                i += 1
                raw_atoms[-1][3] += bridged[i]
            i += 1
            continue

        if (
            u == ":"
            and raw_atoms
            and not pending_prefix
            and raw_atoms[-1][2] in _IPA_VOWELS
        ):
            raw_atoms[-1][3] += u
            i += 1
            continue

        if (
            u == "'"
            and raw_atoms
            and not pending_prefix
            and raw_atoms[-1][2] in _STOP_LIKE_FOR_EJECTIVE
        ):
            raw_atoms[-1][3] += u
            i += 1
            continue

        cur_base = _strip_combining_to_base(u)
        nxt_base = _strip_combining_to_base(nxt) if nxt else ""
        if (
            nxt
            and "\u0361" not in u
            and "\u035C" not in u
            and (cur_base + nxt_base) in _IMPLICIT_AFFRICATES
        ):
            raw_atoms.append([pending_prefix, u + nxt, cur_base + nxt_base, ""])
            pending_prefix = ""
            i += 2
            continue

        raw_atoms.append([pending_prefix, u, cur_base, ""])
        pending_prefix = ""
        i += 1

    if pending_prefix:
        if raw_atoms:
            raw_atoms[-1][3] += pending_prefix
        else:
            raw_atoms.append(["", pending_prefix, "", ""])

    out: List[_IpaAtom] = []
    for prefix, core, base, suffix in raw_atoms:
        full_text = prefix + core + suffix
        has_aspiration = ("ʰ" in suffix) or ("ʱ" in suffix) or ("'" in suffix)
        is_long = ("ː" in suffix) or (":" in suffix)
        is_half_long = "ˑ" in suffix
        is_stressed = ("ˈ" in prefix) or ("ˌ" in prefix)
        kind, sonority, acoustic_class, weight = _classify_single_base(
            core + suffix, base, has_aspiration, is_long, is_half_long
        )
        out.append(
            _IpaAtom(
                text=full_text,
                base=base,
                kind=kind,
                sonority=sonority,
                acoustic_class=acoustic_class,
                has_aspiration=has_aspiration,
                is_long=is_long,
                is_half_long=is_half_long,
                is_stressed=is_stressed,
                weight=weight,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Outer Wrapper Unwrapping & Tone Helpers
# ---------------------------------------------------------------------------

def _is_balanced_wrapped(text: str, open_ch: str, close_ch: str) -> bool:
    if len(text) < 2 or not text.startswith(open_ch) or not text.endswith(close_ch):
        return False
    if open_ch == close_ch:
        return open_ch not in text[len(open_ch) : len(text) - len(close_ch)]
    depth = 0
    for idx, ch in enumerate(text):
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
        if depth == 0 and idx < len(text) - 1:
            return False
        if depth < 0:
            return False
    return depth == 0


def _unwrap_outer_pairs(trimmed: str) -> Tuple[str, bool, bool]:
    cur = trimmed
    stripped_wrapper = False
    stripped_phonetic_bracket = False
    for _ in range(4):
        changed = False
        if _is_balanced_wrapped(cur, "/", "/"):
            cur = cur[1:-1].strip()
            stripped_wrapper = True
            stripped_phonetic_bracket = True
            changed = True
        elif _is_balanced_wrapped(cur, '"', '"'):
            cur = cur[1:-1].strip()
            stripped_wrapper = True
            changed = True
        else:
            for open_ch, close_ch, is_phon in _ASYMMETRIC_WRAPPERS:
                if _is_balanced_wrapped(cur, open_ch, close_ch):
                    cur = cur[len(open_ch) : len(cur) - len(close_ch)].strip()
                    stripped_wrapper = True
                    if is_phon:
                        stripped_phonetic_bracket = True
                    changed = True
                    break
        if not changed or not cur:
            break
    return cur, stripped_wrapper, stripped_phonetic_bracket


def _split_trailing_tone(text: str) -> Tuple[str, str]:
    m = _TRAILING_CHAO_TONE_RE.search(text)
    if m and m.start() > 0:
        return text[: m.start()], m.group(1)
    m = _TRAILING_NUMERIC_TONE_RE.search(text)
    if m and m.start() > 0:
        core = text[: m.start()]
        if not re.fullmatch(r"[A-Z]", core):
            return core, m.group(1)
    return text, ""


def _mask_tone_sandhi_slash(text: str) -> str:
    text = _TONE_SANDHI_SLASH_NUM_RE.sub(rf"\1{_SANDHI_PLACEHOLDER}\2", text)
    text = _TONE_SANDHI_SLASH_CHAO_RE.sub(rf"\1{_SANDHI_PLACEHOLDER}\2", text)
    return text


def _mask_tone_sandhi_hyphen(text: str) -> str:
    text = _TONE_SANDHI_HYPHEN_NUM_RE.sub(rf"\1{_SANDHI_PLACEHOLDER}\2", text)
    text = _TONE_SANDHI_HYPHEN_CHAO_RE.sub(rf"\1{_SANDHI_PLACEHOLDER}\2", text)
    return text


def _is_phonetic_token_list(tokens: Sequence[str]) -> bool:
    if not tokens:
        return False
    phonetic_count = 0
    for tok in tokens:
        if _has_cjk(tok):
            return False
        body, _, _ = _unwrap_outer_pairs(tok)
        if not body:
            continue
        if _IPA_DISTINCTIVE_RE.search(body):
            phonetic_count += 1
    if phonetic_count > 0:
        return True
    return all(
        bool(re.fullmatch(r"[a-z0-5'ː:]+", _unwrap_outer_pairs(t)[0]))
        and len(_unwrap_outer_pairs(t)[0]) <= 6
        for t in tokens
    )


def _split_tokens_into_phones(tokens: Sequence[str]) -> List[str]:
    out: List[str] = []
    for tok in tokens:
        body, _, _ = _unwrap_outer_pairs(tok)
        core, tone = _split_trailing_tone(body)
        atoms = tokenize_ipa_atoms(core)
        if not atoms:
            if body:
                out.append(body)
            continue
        parts = [a.text for a in atoms]
        if tone:
            parts[-1] += tone
        out.extend(parts)
    return out


# ---------------------------------------------------------------------------
# Weight & Acoustic Class Estimation (ported from smartSplit.ts)
# ---------------------------------------------------------------------------

def _estimate_segment_weight_and_class(text: str, granularity: str) -> Tuple[float, str]:
    trimmed = text.strip()
    if not trimmed:
        return 1.0, "other"

    if _PURE_TONE_TEXT_RE.fullmatch(trimmed):
        return 0.65, "other"
    if _is_punct_unit(trimmed):
        return 0.35, "other"

    if len(trimmed) == 1 and 0x3131 <= ord(trimmed) <= 0x314E:
        if trimmed in _VOICELESS_JAMO:
            return 0.85, "voiceless-obs"
        if trimmed in _NASAL_LIQUID_JAMO:
            return 0.95, "nasal-liquid"
        return 0.95, "voiced-obs"
    if len(trimmed) == 1 and 0x314F <= ord(trimmed) <= 0x3163:
        return 1.4, "vowel"

    if _has_cjk(trimmed):
        cleaned = _strip_sentence_edge_punct(trimmed)
        core, _ = _split_trailing_tone(cleaned)
        chars = list(core)
        if len(chars) <= 1:
            has_explicit_tone = len(core) < len(cleaned)
            w_cjk = (
                0.72
                if (not has_explicit_tone and len(chars) == 1 and chars[0] in _CJK_LIGHT_CLITICS)
                else 1.04
            )
            return w_cjk, "syllable"
        return float(max(1.0, len(chars))), "syllable"

    body, _, _ = _unwrap_outer_pairs(trimmed)
    core, _ = _split_trailing_tone(body)
    atoms = tokenize_ipa_atoms(core)
    if not atoms:
        return max(0.8, min(2.5, len(trimmed) * 0.45)), "other"

    total_weight = sum(a.weight for a in atoms)
    if granularity == "phone" or len(atoms) == 1:
        return round(max(0.4, total_weight), 2), atoms[0].acoustic_class

    return round(max(0.6, total_weight), 2), "syllable"


def _estimate_profile(
    units: Sequence[str],
    granularity: str,
) -> Tuple[List[float], List[str]]:
    weights: List[float] = []
    classes: List[str] = []
    n = len(units)
    for i, u in enumerate(units):
        w, cls = _estimate_segment_weight_and_class(u, granularity)
        if granularity == "syllable" and n >= 3 and i == n - 1:
            w = round(w * 1.16, 3)
        elif (
            granularity == "phone"
            and n >= 4
            and i == n - 1
            and cls in ("vowel", "voiceless-obs", "nasal-liquid")
        ):
            w = round(w * 1.18, 3)
        weights.append(float(w))
        classes.append(cls)
    return weights, classes


# ---------------------------------------------------------------------------
# Stage 2: CJK / Kana / Hangul Tokenizers
# ---------------------------------------------------------------------------

def _tokenize_japanese_mora(text: str) -> List[str]:
    raw: List[str] = []
    for ch in text:
        if not ch or ch.isspace():
            continue
        if (
            ch in _SMALL_YOON_KANA
            and raw
            and _has_kana(raw[-1])
            and not _is_punct_unit(raw[-1])
        ):
            raw[-1] += ch
        else:
            raw.append(ch)
    return [u for u in raw if not _is_punct_unit(u)]


def _is_tone_suffix_at(chars: Sequence[str], digit_start: int, digit_end: int, prev_unit: str) -> bool:
    if not prev_unit or not _has_hanzi(prev_unit):
        return False
    digit_str = "".join(chars[digit_start:digit_end])
    if not _NUMERIC_TONE_SEQ_RE.fullmatch(digit_str):
        return False
    prev_hanzi = prev_unit[0]
    next_ch = chars[digit_end] if digit_end < len(chars) else ""
    if prev_hanzi in _HANZI_ORDINAL_PREFIX:
        return False
    if len(digit_str) == 1 and next_ch and next_ch in _HANZI_MEASURE_AFTER_NUM:
        return False
    return True


def _tokenize_cjk_units(text: str) -> List[str]:
    chars = list(text)
    units: List[str] = []
    i = 0
    n = len(chars)
    while i < n:
        ch = chars[i]
        if not ch or ch.isspace():
            i += 1
            continue
        if _is_punct_char(ch):
            units.append(ch)
            i += 1
            continue
        if ch in _CHAO_TONE_CHARS:
            j = i
            while j < n and (
                chars[j] in _CHAO_TONE_CHARS
                or (chars[j] in ("/", "-") and j + 1 < n and chars[j + 1] in _CHAO_TONE_CHARS)
            ):
                j += 1
            tone_str = "".join(chars[i:j])
            if units and not _is_punct_unit(units[-1]):
                units[-1] += tone_str
            else:
                units.append(tone_str)
            i = j
            continue
        if _is_hanzi_char(ch) or _is_hangul_syllable(ch):
            units.append(ch)
            i += 1
            continue
        if _is_kana_char(ch):
            if ch in _SMALL_YOON_KANA and units and _has_kana(units[-1]):
                units[-1] += ch
            else:
                units.append(ch)
            i += 1
            continue
        if ch.isdigit():
            j = i
            while j < n and (
                chars[j].isdigit()
                or (chars[j] in ("/", "-", ".") and j + 1 < n and chars[j + 1].isdigit())
            ):
                j += 1
            num_str = "".join(chars[i:j])
            if units and _is_tone_suffix_at(chars, i, j, units[-1]):
                units[-1] += num_str
            else:
                units.append(num_str)
            i = j
            continue
        if ch.isascii() and ch.isalpha():
            j = i
            while j < n and (chars[j].isascii() and (chars[j].isalnum() or chars[j] in ("_", "'"))):
                j += 1
            units.append("".join(chars[i:j]))
            i = j
            continue
        units.append(ch)
        i += 1
    return [u for u in units if not _is_punct_unit(u)]


def _decompose_single_hangul(ch: str) -> Optional[List[str]]:
    code = ord(ch)
    if code < 0xAC00 or code > 0xD7A3:
        return None
    offset = code - 0xAC00
    l_idx = offset // 588
    v_idx = (offset % 588) // 28
    t_idx = offset % 28
    out = [_HANGUL_L[l_idx], _HANGUL_V[v_idx]]
    if t_idx > 0:
        out.append(_HANGUL_T[t_idx])
    return out


def _merge_erhua(units: Sequence[str]) -> Optional[List[str]]:
    out: List[str] = []
    merged = False
    for cur in units:
        if cur == "儿" and out and _has_hanzi(out[-1]) and out[-1] != "儿":
            out[-1] += cur
            merged = True
        else:
            out.append(cur)
    return out if (merged and len(out) >= 2) else None


# ---------------------------------------------------------------------------
# Stage 3: Tone Anchors & Continuous Pinyin
# ---------------------------------------------------------------------------

def _split_by_tone_anchors(text: str) -> Optional[List[str]]:
    matches = [(m.start(), m.end()) for m in _TONE_ANCHOR_RE.finditer(text)]
    if not matches:
        return None
    has_trailing_after_single = (
        len(matches) == 1
        and matches[0][0] > 0
        and matches[0][1] < len(text)
        and any(a.kind == "vowel" for a in tokenize_ipa_atoms(text[matches[0][1] :]))
    )
    if len(matches) < 2 and not has_trailing_after_single:
        return None

    segments: List[str] = []
    cursor = 0
    for start, end in matches:
        if start <= cursor:
            return None
        segments.append(text[cursor:end])
        cursor = end
    if cursor < len(text):
        tail = text[cursor:]
        if tail.strip():
            segments.append(tail)
    return segments if len(segments) >= 2 else None


def _normalize_pinyin(text: str) -> Optional[Tuple[str, bool]]:
    if _IPA_DISTINCTIVE_RE.search(text) or any(ch.isdigit() for ch in text):
        return None
    norm_chars: List[str] = []
    has_tone_mark = False
    for ch in text:
        if ch in _PINYIN_TONE_CHAR_MAP:
            norm_chars.append(_PINYIN_TONE_CHAR_MAP[ch])
            has_tone_mark = True
        elif ch.isascii() and ch.isalpha():
            norm_chars.append(ch.lower())
        else:
            return None
    return "".join(norm_chars), has_tone_mark


def _segment_single_pinyin_chunk(original: str, norm: str) -> Optional[List[str]]:
    n = len(norm)
    if n == 0:
        return None
    inf = 10**9
    dp = [inf] * (n + 1)
    nxt_idx = [-1] * (n + 1)
    dp[n] = 0
    for i in range(n - 1, -1, -1):
        max_len = min(6, n - i)
        for length in range(1, max_len + 1):
            sub = norm[i : i + length]
            if sub not in _PINYIN_SYLLABLES:
                continue
            cand_cost = 1 + dp[i + length]
            if cand_cost < dp[i]:
                dp[i] = cand_cost
                nxt_idx[i] = i + length
            elif cand_cost == dp[i] and nxt_idx[i] != -1:
                cur_next = norm[nxt_idx[i]] if nxt_idx[i] < n else ""
                new_next = norm[i + length] if i + length < n else ""
                if cur_next in ("a", "e", "o") and new_next not in ("a", "e", "o"):
                    nxt_idx[i] = i + length
    if dp[0] >= inf:
        return None
    orig_chars = list(original)
    out: List[str] = []
    pos = 0
    while pos < n:
        end = nxt_idx[pos]
        if end <= pos:
            return None
        out.append("".join(orig_chars[pos:end]))
        pos = end
    return out


def _segment_continuous_pinyin(text: str) -> Optional[List[str]]:
    if len(text) < 2:
        return None
    if "'" in text:
        chunks = text.split("'")
        if any(not c for c in chunks):
            return None
        all_syls: List[str] = []
        for chunk in chunks:
            normed = _normalize_pinyin(chunk)
            if normed is None:
                return None
            segs = _segment_single_pinyin_chunk(chunk, normed[0])
            if not segs:
                return None
            all_syls.extend(segs)
        return all_syls if len(all_syls) >= 2 else None
    normed = _normalize_pinyin(text)
    if normed is None:
        return None
    segs = _segment_single_pinyin_chunk(text, normed[0])
    return segs if (segs and len(segs) >= 2) else None


# ---------------------------------------------------------------------------
# Stage 4: IPA Syllabification & Phoneme Extraction
# ---------------------------------------------------------------------------

def _find_vowel_peaks(atoms: Sequence[_IpaAtom]) -> List[Tuple[int, int]]:
    peaks: List[Tuple[int, int]] = []
    i = 0
    n = len(atoms)
    while i < n:
        if atoms[i].kind == "vowel":
            start = i
            while i + 1 < n and atoms[i + 1].kind == "vowel" and not atoms[i + 1].is_stressed:
                i += 1
            peaks.append((start, i))
        i += 1
    return peaks


def _can_form_onset_cluster(prev: _IpaAtom, nxt: _IpaAtom) -> bool:
    if prev.sonority <= 2 and nxt.sonority >= 4:
        return True
    if prev.base in ("s", "ʃ") and nxt.sonority == 1 and nxt.acoustic_class == "voiceless-obs":
        return True
    return False


def _syllabify_ipa_atoms(atoms: Sequence[_IpaAtom], peaks: Sequence[Tuple[int, int]]) -> List[str]:
    if len(peaks) < 2:
        return ["".join(a.text for a in atoms)]
    split_indices: List[int] = []
    for p in range(len(peaks) - 1):
        left_end = peaks[p][1]
        right_start = peaks[p + 1][0]
        cons_count = right_start - left_end - 1
        if cons_count <= 0:
            split_indices.append(right_start)
            continue
        stress_split = -1
        for k in range(left_end + 1, right_start):
            if atoms[k].is_stressed:
                stress_split = k
                break
        if stress_split != -1:
            split_indices.append(stress_split)
            continue
        if cons_count == 1:
            split_indices.append(left_end + 1)
            continue
        onset_start = right_start - 1
        while onset_start > left_end + 1 and _can_form_onset_cluster(
            atoms[onset_start - 1], atoms[onset_start]
        ):
            onset_start -= 1
        split_indices.append(onset_start)

    syllables: List[str] = []
    prev_idx = 0
    for idx in split_indices:
        seg = "".join(a.text for a in atoms[prev_idx:idx])
        if seg:
            syllables.append(seg)
        prev_idx = idx
    tail = "".join(a.text for a in atoms[prev_idx:])
    if tail:
        syllables.append(tail)
    return syllables


# ---------------------------------------------------------------------------
# Candidate Generation & Expected-Count Smooth Alignment
# ---------------------------------------------------------------------------

def _collect_candidates(raw_text: str) -> List[Tuple[List[str], str]]:
    """
    返回有序候选列表 `[(units, granularity), ...]`，其中 `granularity` 严格为 `"syllable"` 或 `"phone"`。
    """
    trimmed = raw_text.strip()
    if not trimmed:
        return []

    body, _, stripped_phon_bracket = _unwrap_outer_pairs(trimmed)
    if not body:
        return []

    candidates: List[Tuple[List[str], str]] = []

    def add(units: Sequence[str], gran: str) -> None:
        clean = [u for u in units if u]
        if not clean:
            return
        g = "phone" if gran == "phone" else "syllable"
        candidates.append((clean, g))

    # --- Stage 1a: Strong explicit delimiters (| :: // \t \n) ---
    for pat in (r"[|｜‖]+", r"::+", r"//+", r"\t+", r"\r?\n+"):
        if re.search(pat, body):
            parts = [p.strip() for p in re.split(pat, body) if p.strip()]
            if len(parts) >= 2:
                is_phon = _is_phonetic_token_list(parts)
                all_atomic = is_phon and all(
                    len(tokenize_ipa_atoms(_split_trailing_tone(_unwrap_outer_pairs(p)[0])[0])) <= 1
                    for p in parts
                )
                add(parts, "phone" if all_atomic else "syllable")
                if is_phon:
                    phones = _split_tokens_into_phones(parts)
                    if len(phones) > len(parts):
                        add(phones, "phone")
                return candidates

    # --- Stage 1b: Explicit internal '/' (phoneme delimiter or general delimiter) ---
    ws_parts = [p for p in re.split(r"\s+", body) if p]
    all_wrapped_slash = len(ws_parts) >= 2 and all(
        bool(re.fullmatch(r"/[^/\s]+/", tok)) for tok in ws_parts
    )
    if not all_wrapped_slash and ("/" in body or "／" in body):
        masked = _mask_tone_sandhi_slash(body)
        if "/" in masked or "／" in masked:
            parts = [
                p.replace(_SANDHI_PLACEHOLDER, "/").strip()
                for p in re.split(r"[/／]+", masked)
            ]
            parts = [p for p in parts if p]
            if len(parts) >= 2:
                has_cjk = any(_has_cjk(p) for p in parts)
                # 显式 `/` 分隔非 CJK 音素串自动判定为 "phone"
                if not has_cjk and (_is_phonetic_token_list(parts) or all(len(p) <= 4 for p in parts)):
                    add(parts, "phone")
                    phones = _split_tokens_into_phones(parts)
                    if len(phones) > len(parts):
                        add(phones, "phone")
                else:
                    add(parts, "syllable")
                    if has_cjk:
                        cjk_chars = _tokenize_cjk_units("".join(parts))
                        if len(cjk_chars) > len(parts):
                            add(cjk_chars, "syllable")
                return candidates

    # --- Stage 1c: Whitespace separated tokens ---
    if len(ws_parts) >= 2:
        is_phon = _is_phonetic_token_list(ws_parts)
        has_cjk = any(_has_cjk(t) for t in ws_parts)
        ws_tokens = ws_parts
        if not all_wrapped_slash and not is_phon:
            stripped = [_strip_sentence_edge_punct(t).strip() for t in ws_parts]
            stripped = [t for t in stripped if t]
            if len(stripped) >= 2:
                ws_tokens = stripped

        all_atomic = is_phon and all(
            len(tokenize_ipa_atoms(_split_trailing_tone(_unwrap_outer_pairs(t)[0])[0])) <= 1
            for t in ws_parts
        )
        add(ws_tokens, "phone" if all_atomic else "syllable")
        if is_phon:
            phones = _split_tokens_into_phones(ws_parts)
            if len(phones) > len(ws_tokens):
                add(phones, "phone")
        if has_cjk:
            cjk_chars = _tokenize_cjk_units(body)
            if len(cjk_chars) > len(ws_tokens):
                add(cjk_chars, "syllable")
        return candidates

    # --- Stage 1d: Enumeration delimiters (、 ; ； , ，) ---
    for pat, strict_short in ((r"、+", False), (r"[;；]+", True), (r"[,，]+", True)):
        if not re.search(pat, body):
            continue
        parts = [p.strip() for p in re.split(pat, body) if p.strip()]
        if len(parts) < 2:
            continue
        if strict_short:
            if _SENTENCE_END_PUNCT_RE.search(body):
                continue
            lengths = [len(p) for p in parts]
            has_cjk_part = any(_has_cjk(p) for p in parts)
            max_allowed = 4 if has_cjk_part else 12
            if max(lengths) > max_allowed or (max(lengths) / max(1, min(lengths))) > 3:
                continue
            if not has_cjk_part and any(any(c.isspace() for c in p) for p in parts):
                continue
        is_phon = _is_phonetic_token_list(parts)
        all_atomic = is_phon and all(
            len(tokenize_ipa_atoms(_split_trailing_tone(_unwrap_outer_pairs(p)[0])[0])) <= 1
            for p in parts
        )
        add(parts, "phone" if all_atomic else "syllable")
        if any(_has_cjk(p) for p in parts):
            cjk_chars = _tokenize_cjk_units(body)
            if len(cjk_chars) > len(parts):
                add(cjk_chars, "syllable")
        return candidates

    # --- Stage 1e: Hyphen delimiters (- – —) ---
    if re.search(r"[-–—]", body):
        masked = _mask_tone_sandhi_hyphen(body)
        if re.search(r"[-–—]", masked):
            parts = [
                p.replace(_SANDHI_PLACEHOLDER, "-").strip()
                for p in re.split(r"[-–—]+", masked)
            ]
            parts = [p for p in parts if p]
            if len(parts) >= 2:
                is_phon = _is_phonetic_token_list(parts)
                all_atomic = is_phon and all(
                    len(tokenize_ipa_atoms(_split_trailing_tone(_unwrap_outer_pairs(p)[0])[0])) <= 1
                    for p in parts
                )
                add(parts, "phone" if all_atomic else "syllable")
                return candidates

    # --- Stage 2: CJK & Mixed-Script ---
    if _has_cjk(body):
        has_hz = _has_hanzi(body)
        has_hg = _has_hangul(body)
        has_kn = _has_kana(body)
        if has_kn and not has_hz and not has_hg:
            morae = _tokenize_japanese_mora(body)
            add(morae if morae else [body], "syllable")
            return candidates
        if has_hg and not has_hz and not has_kn:
            syls = _tokenize_cjk_units(body)
            if len(syls) >= 2:
                add(syls, "syllable")
                return candidates
            if len(syls) == 1 and len(syls[0]) == 1:
                jamo = _decompose_single_hangul(syls[0])
                if jamo and len(jamo) >= 2:
                    add(jamo, "phone")
                    return candidates
            add(syls if syls else [body], "syllable")
            return candidates

        units = _tokenize_cjk_units(body)
        add(units if units else [body], "syllable")
        erhua = _merge_erhua(units)
        if erhua:
            add(erhua, "syllable")
        return candidates

    # --- Stage 3: Tone-anchored polysyllabic strings & Continuous Pinyin ---
    tone_segs = _split_by_tone_anchors(body)
    if tone_segs:
        add(tone_segs, "syllable")
        phones = _split_tokens_into_phones(tone_segs)
        if len(phones) > len(tone_segs):
            add(phones, "phone")
        return candidates

    if not stripped_phon_bracket and not _IPA_DISTINCTIVE_RE.search(body):
        py_syls = _segment_continuous_pinyin(body)
        if py_syls:
            add(py_syls, "syllable")
            phones = _split_tokens_into_phones(py_syls)
            if len(phones) > len(py_syls):
                add(phones, "phone")
            return candidates

    # --- Stage 4: IPA Atomic Tokenizer / Syllable Dot / Pure IPA String ---
    if "." in body and not body.startswith(".") and not body.endswith("."):
        dot_parts = [p for p in body.split(".") if p]
        if len(dot_parts) >= 2:
            add(dot_parts, "syllable")
            phones = _split_tokens_into_phones(dot_parts)
            if len(phones) > len(dot_parts):
                add(phones, "phone")
            return candidates

    core, tone = _split_trailing_tone(body)
    atoms = tokenize_ipa_atoms(core)
    if not atoms:
        add([body], "syllable")
        return candidates

    phone_texts = [a.text for a in atoms]
    if tone:
        phone_texts[-1] += tone

    peaks = _find_vowel_peaks(atoms)
    is_pure_ipa = stripped_phon_bracket or bool(_IPA_DISTINCTIVE_RE.search(body))

    if len(peaks) >= 2:
        syl_texts = _syllabify_ipa_atoms(atoms, peaks)
        if tone and syl_texts:
            syl_texts[-1] += tone
        if is_pure_ipa:
            # 纯 IPA 音素串优先 phone，同时保留音节候选供 expected_count 自动匹配
            add(phone_texts, "phone")
            if len(syl_texts) >= 2:
                add(syl_texts, "syllable")
        else:
            if len(syl_texts) >= 2:
                add(syl_texts, "syllable")
            add(phone_texts, "phone")
        return candidates

    # Monosyllabic IPA or consonant cluster -> atomic phones
    add(phone_texts, "phone")
    return candidates


def _smooth_align_priors(
    units: List[str],
    weights: List[float],
    classes: List[str],
    granularity: str,
    expected_count: int,
    fallback_text: str,
) -> Tuple[List[str], List[float], List[str]]:
    """当切分单元数与 `expected_count` 不一致时，生成长度严格等于 `expected_count` 的平滑先验。"""
    n = max(1, int(expected_count))
    m = len(units)
    default_class = "syllable" if granularity == "syllable" else "other"

    if m == 0:
        out_units = [fallback_text] if n == 1 else [f"{fallback_text or 'u'}{i + 1}" for i in range(n)]
        out_weights = [1.0] * n
        if granularity == "syllable" and n >= 3:
            out_weights[-1] = 1.16
        return out_units, out_weights, [default_class] * n

    if n == 1:
        merged_text = "".join(units) if fallback_text == "" else fallback_text.strip()
        w_sum = sum(w for w in weights if w > 0) or 1.0
        return [merged_text], [round(w_sum, 3)], [classes[0] if classes else default_class]

    if m > n:
        # 按比例将 M 个原单元平滑归并为 N 组
        out_units: List[str] = []
        out_weights: List[float] = []
        out_classes: List[str] = []
        for idx in range(n):
            lo = (idx * m) // n
            hi = ((idx + 1) * m) // n
            if hi <= lo:
                hi = min(m, lo + 1)
            group_u = units[lo:hi]
            group_w = weights[lo:hi]
            group_c = classes[lo:hi]
            out_units.append("".join(group_u))
            out_weights.append(round(sum(group_w) / max(1, len(group_w)), 3))
            out_classes.append(group_c[0] if len(group_c) == 1 else default_class)
        return out_units, out_weights, out_classes

    # m < n: 无法无歧义细分到更多单元时，使用平滑插值权重保证与 unit_count 严格等长
    out_units = []
    out_weights = []
    out_classes = []
    for idx in range(n):
        pos = (idx * (m - 1)) / max(1, n - 1) if m > 1 else 0.0
        lo = int(pos)
        hi = min(m - 1, lo + 1)
        frac = pos - lo
        w = weights[lo] * (1.0 - frac) + weights[hi] * frac
        out_units.append(units[lo] if idx < m and n == m else f"{units[lo]}")
        out_weights.append(round(max(0.4, w), 3))
        out_classes.append(classes[lo] if classes else default_class)
    return out_units, out_weights, out_classes


def analyze_text_split_priors(
    text: str,
    *,
    expected_count: Optional[int] = None,
) -> Dict[str, Any]:
    """
    分析文本切分先验，供 `TGrid-AcouSeg 2.0` (`SegNetV2`) 神经声学对齐使用。

    Args:
        text: 待切分的词条或音标文本（支持汉字、多字词、假名、谚文、拼音、显式 `/` 分隔音素、IPA 音素串等）。
        expected_count: 可选的目标切分单元数量；传入时保证返回的 `units`、`duration_weights`、
            `acoustic_classes` 三者长度严格等于 `expected_count`。

    Returns:
        `{"units": list[str], "duration_weights": list[float], "acoustic_classes": list[str], "granularity": "syllable" | "phone"}`
    """
    raw_text = "" if text is None else str(text)
    candidates = _collect_candidates(raw_text)

    if not candidates:
        granularity = "syllable"
        if expected_count is not None and expected_count >= 1:
            units, weights, classes = _smooth_align_priors(
                [], [], [], granularity, expected_count, raw_text.strip()
            )
        else:
            units, weights, classes = [], [], []
        return {
            "units": units,
            "duration_weights": weights,
            "acoustic_classes": classes,
            "granularity": granularity,
        }

    chosen_units, chosen_gran = candidates[0]
    if expected_count is not None and expected_count >= 1:
        for cand_units, cand_gran in candidates:
            if len(cand_units) == expected_count:
                chosen_units, chosen_gran = cand_units, cand_gran
                break

    weights, classes = _estimate_profile(chosen_units, chosen_gran)

    if expected_count is not None and expected_count >= 1 and len(chosen_units) != expected_count:
        chosen_units, weights, classes = _smooth_align_priors(
            chosen_units,
            weights,
            classes,
            chosen_gran,
            expected_count,
            raw_text.strip(),
        )

    return {
        "units": list(chosen_units),
        "duration_weights": [float(w) for w in weights],
        "acoustic_classes": list(classes),
        "granularity": chosen_gran,
    }


__all__ = [
    "analyze_text_split_priors",
    "tokenize_ipa_atoms",
]
