"""
modules/export_service/spreadsheet_security.py - 电子表格公式注入防护 (CWE-1236)

提供统一的 Excel 工作簿安全工厂与 CSV 单元格中和工具：
- create_safe_workbook: 创建禁用隐式字符串转公式 (strings_to_formulas=False) 的 xlsxwriter.Workbook
- sanitize_csv_cell / sanitize_csv_row / sanitize_csv_dict: 中和可能触发电子表格公式求值的文本前缀
  ('=', '+', '-', '@', '\\t', '\\r')，同时完整保留数值类型与合法有符号数字字符串（如 '-12.5'）。
"""

from __future__ import annotations

import math
import numbers
from typing import Any, Dict, Iterable, List, Mapping, Optional

_FORMULA_PREFIX_CHARS = ("=", "+", "-", "@", "\t", "\r")
_LEADING_WHITESPACE_TRIGGERS = ("\t", "\r")
_NON_WHITESPACE_FORMULA_CHARS = ("=", "+", "-", "@")


def create_safe_workbook(out_file: Any, options: Optional[Dict[str, Any]] = None):
    """创建禁用隐式字符串转公式的 xlsxwriter.Workbook。

    显式调用 ``ws.write_formula()`` / ``ws.write_array_formula()`` 仍可正常写入分析公式。
    """
    import xlsxwriter

    merged_options: Dict[str, Any] = dict(options or {})
    merged_options["strings_to_formulas"] = False
    return xlsxwriter.Workbook(out_file, merged_options)


def _is_finite_numeric_string(text: str) -> bool:
    """判断字符串是否为合法有限实数表示（如 '-12.5'、'+3.14'、'-1e-5'），排除下划线与 inf/nan。"""
    stripped = text.strip()
    if not stripped or "_" in stripped:
        return False
    try:
        return math.isfinite(float(stripped))
    except ValueError:
        return False


def _needs_csv_neutralization(text: str) -> bool:
    if not text:
        return False
    first = text[0]
    if first in _LEADING_WHITESPACE_TRIGGERS:
        return True
    if _is_finite_numeric_string(text):
        return False
    if first in _FORMULA_PREFIX_CHARS:
        return True
    stripped_leading = text.lstrip()
    if stripped_leading and stripped_leading[0] in _NON_WHITESPACE_FORMULA_CHARS:
        return True
    return False


def sanitize_csv_cell(value: Any) -> Any:
    """中和可能触发 CSV/Excel 公式注入的单元格值。

    - ``None``、``int``、``float`` 及其他数值类型保持原样；
    - 合法有限数字字符串（如 ``'-12.5'``、``'+0.25'``）保持原样；
    - 首字符为 ``=``、``+``、``-``、``@``、``\\t``、``\\r``，或前导空白后首非空字符为
      ``=``、``+``、``-``、``@`` 的文本，在开头添加单引号 ``'``。
    """
    if value is None or isinstance(value, numbers.Number):
        return value
    if isinstance(value, str):
        if _needs_csv_neutralization(value):
            return f"'{value}"
        return value
    text = str(value)
    if _needs_csv_neutralization(text):
        return f"'{text}"
    return value


def sanitize_csv_row(row: Iterable[Any]) -> List[Any]:
    """对 CSV 行序列中的所有单元格执行公式注入中和。"""
    return [sanitize_csv_cell(cell) for cell in row]


def sanitize_csv_dict(row: Mapping[Any, Any]) -> Dict[Any, Any]:
    """对 csv.DictWriter 使用的字典行中的所有值执行公式注入中和。"""
    return {key: sanitize_csv_cell(val) for key, val in row.items()}
