"""Unified Chinese UI glossary constants and file-dialog filter presets.

This module intentionally contains only pure string and tuple constants with
zero external dependencies or runtime business logic.
"""

# ---------------------------------------------------------------------------
# Core domain glossary (单一事实来源)
# ---------------------------------------------------------------------------
TERM_ITEM = "词条"
TERM_WORDLIST = "字表"
TERM_VOICING_THRESHOLD = "浊音阈值"
TERM_TAG = "标签"
TERM_GROUP_TAG = "组标签"
TERM_ITEM_TAG = "词条标签"
TERM_ITEM_NOTE = "词条备注"
TERM_ITEM_CUSTOM_SOURCE = "词条自定"
TERM_SPEAKER_DEFAULT_SOURCE = "发音人默认"
TERM_AI_PROMPT = "AI 提示词"
TERM_COPY_AI_PROMPT = "复制 AI 提示词"
TERM_IMPORT_WORDLIST_FILE = "导入字表文件"

# ---------------------------------------------------------------------------
# Shared UI control labels & guidance copy
# ---------------------------------------------------------------------------
LABEL_AUTO_ARCHIVE = "自动归档"
LABEL_WRITE_TO_PROJECT = "写入工程"
LOG_SCRIPT_ARCHIVE_HINT = (
    f"提示：如需将本次运行写入工程记录，可点击右下角 [{LABEL_WRITE_TO_PROJECT}] "
    f"或勾选 [{LABEL_AUTO_ARCHIVE}]。\n"
)

MSG_MANUAL_NOT_FOUND_TEMPLATE = (
    "未找到本地使用手册文件：\n{path}\n\n"
    "请检查安装目录是否完整，或重新获取完整安装包。"
)

# ---------------------------------------------------------------------------
# Standardized Chinese file-dialog filter entries (preserving exact wildcards)
# ---------------------------------------------------------------------------
FILETYPE_ALL = ("所有文件", "*.*")
FILETYPE_PROJECT = ("PhonTracer 工程", "*.teproj")
FILETYPE_PROJECT_OR_ZIP = ("PhonTracer 工程", "*.teproj *.zip")
FILETYPE_PTWL = ("PhonTracer 高级字表", "*.ptwl")
FILETYPE_TEXT = ("文本文件", "*.txt")
FILETYPE_CSV = ("CSV 文件", "*.csv")
FILETYPE_TEXT_CSV = ("文本/CSV 文件", "*.txt *.csv")
FILETYPE_WORDLIST_SUPPORTED = ("支持的文件", "*.txt *.csv *.ptwl")
FILETYPE_WORDLIST_AND_TEXTGRID = ("支持的文件", "*.txt *.csv *.ptwl *.TextGrid")
FILETYPE_TEXTGRID = ("TextGrid 文件", "*.TextGrid")
FILETYPE_TEXTGRID_BOTH_CASE = ("TextGrid 文件", "*.TextGrid *.textgrid")
FILETYPE_AUDIO = ("音频文件", "*.wav *.mp3")
FILETYPE_WAV = ("WAV 音频文件", "*.wav")
FILETYPE_JSON = ("JSON 文件", "*.json")
FILETYPE_EXCEL = ("Excel 表格", "*.xlsx")
FILETYPE_COLLECTION = ("Praat 集合文件 (*.Collection)", "*.Collection")
FILETYPE_PNG = ("PNG 图片", "*.png")
FILETYPE_SVG = ("SVG 矢量图", "*.svg")
FILETYPE_PDF = ("PDF 文档", "*.pdf")

# ---------------------------------------------------------------------------
# Standardized filetypes presets for tkinter.filedialog
# ---------------------------------------------------------------------------
FILETYPES_PROJECT = (FILETYPE_PROJECT,)
FILETYPES_PROJECT_IMPORT = (FILETYPE_PROJECT_OR_ZIP,)
FILETYPES_PTWL = (FILETYPE_PTWL, FILETYPE_ALL)
FILETYPES_TEXT = (FILETYPE_TEXT, FILETYPE_ALL)
FILETYPES_TEXT_ONLY = (FILETYPE_TEXT,)
FILETYPES_CSV = (FILETYPE_CSV, FILETYPE_ALL)
FILETYPES_WORDLIST_TEXT_CSV = (
    ("字表文件", "*.txt *.csv"),
    ("普通字表", "*.txt"),
    FILETYPE_CSV,
)
FILETYPES_WORDLIST_IMPORT = (
    FILETYPE_WORDLIST_SUPPORTED,
    FILETYPE_TEXT_CSV,
    FILETYPE_PTWL,
    FILETYPE_ALL,
)
FILETYPES_LEGACY_WORDLIST_IMPORT = (
    FILETYPE_WORDLIST_AND_TEXTGRID,
    FILETYPE_TEXT_CSV,
    FILETYPE_PTWL,
    FILETYPE_TEXTGRID,
    FILETYPE_ALL,
)
FILETYPES_TEXTGRID = (FILETYPE_TEXTGRID, FILETYPE_ALL)
FILETYPES_TEXTGRID_ONLY = (FILETYPE_TEXTGRID,)
FILETYPES_TEXTGRID_OPEN = (FILETYPE_TEXTGRID_BOTH_CASE, FILETYPE_ALL)
FILETYPES_AUDIO = (FILETYPE_AUDIO,)
FILETYPES_WAV = (FILETYPE_WAV,)
FILETYPES_JSON = (FILETYPE_JSON,)
FILETYPES_EXCEL = (FILETYPE_EXCEL,)
FILETYPES_COLLECTION = (FILETYPE_COLLECTION, FILETYPE_ALL)
FILETYPES_CHART_EXPORT = (FILETYPE_PNG, FILETYPE_SVG, FILETYPE_PDF)
FILETYPES_PNG = (FILETYPE_PNG,)
FILETYPES_SCRIPT_FIGURE = (
    ("PNG 高清位图", "*.png"),
    ("PDF 矢量图", "*.pdf"),
    ("SVG 矢量图", "*.svg"),
    ("JPEG 图像", "*.jpg"),
)
FILETYPES_SCRIPT_TABLE = (
    ("CSV 表格 (UTF-8 BOM)", "*.csv"),
    FILETYPE_EXCEL,
)
