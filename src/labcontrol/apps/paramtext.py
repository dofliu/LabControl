"""參數值與文字的互換，供屬性表單使用。不依賴 Qt。"""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Any

import numpy as np

from labcontrol.core.spec import ParameterError, ParamKind, ParamSpec
from labcontrol.core.units import Quantity

_INTEGER = re.compile(r"[+-]?[0-9]{1,15}")  # 15 位以內，轉成浮點數不會改變
_ROW = re.compile(r"\[([^\[\]]*)\]")
_ARRAY_FIX = "向量例如 [1, 2, 3]，矩陣例如 [[1, 2], [3, 4]] 或 1, 2; 3, 4"


def format_number(value: float) -> str:
    return format(value, ".10g")


def exact_number(value: float) -> str:
    """供編輯的文字；讀回時和原本的值完全相同。"""
    text = format_number(value)
    return text if float(text) == value else repr(float(value))


def value_text(value: Any) -> str:
    """供編輯的文字；陣列使用和模型檔相同的寫法。``Quantity`` 請分開顯示數值與單位。"""
    if isinstance(value, (np.ndarray, np.generic)):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return f"[{', '.join(map(value_text, value))}]"
    return exact_number(value) if isinstance(value, float) else str(value)


def parse_number(text: str, label: str) -> float:
    """使用者輸入的數值；接受全形數字。"""
    try:
        return float(normalized(text))
    except ValueError:
        raise ParameterError(
            f"「{label}」的值「{text}」不是數值", fix="輸入數值，例如 1.5 或 2e-3"
        ) from None


def parse_array(text: str, label: str, ndim: tuple[int, ...] = (0, 1, 2)) -> Any:
    """純量、向量或矩陣。元素以逗號或空白分開，矩陣的列以分號、換行或內層的中括號分開。

    寫法不能分辨維度時（例如只有一個數值），使用 ``ndim`` 允許的最小維度。
    """

    def wrong(reason: str) -> ParameterError:
        return ParameterError(f"「{label}」的值{reason}", fix=_ARRAY_FIX)

    source = normalized(text).replace("、", ",")
    if not source:
        raise wrong("是空白的")
    bracketed = source.startswith("[")
    if bracketed:
        if not source.endswith("]"):
            raise wrong("缺少右側的中括號")
        source = source[1:-1].strip()
    nested = "[" in source or "]" in source
    if nested:
        rest = re.sub(r"\s+", "", _ROW.sub("#", source))
        if not bracketed or not re.fullmatch(r"#([,;]?#)*[,;]?", rest):
            raise wrong("的中括號沒有成對")
        lines = _ROW.findall(source)
    else:
        lines = [line for line in re.split(r"[;\n]", source) if line.strip()]
    rows = []
    for line in lines:
        items = line.split(",") if "," in line else line.split()
        if not items or not all(item.strip() for item in items):
            raise wrong("有空白的元素")
        rows.append([_element(item.strip(), label) for item in items])
    if not rows:
        raise wrong("沒有任何數值")
    if nested or len(rows) > 1:
        return rows
    if len(rows[0]) == 1 and not bracketed and 0 in ndim:
        return rows[0][0]
    return rows[0] if 1 in ndim or 2 not in ndim else rows


def _element(text: str, label: str) -> int | float:
    value = parse_number(text, label)
    return int(text) if _INTEGER.fullmatch(text) else value


def normalized(text: str) -> str:
    """全形字元換成半形，並去除前後的空白。"""
    return unicodedata.normalize("NFKC", text).strip().replace("−", "-")


def parse_param(spec: ParamSpec, text: str, unit: str = "") -> Any:
    """把欄位的文字轉成可以存入模型的值；有單位時是 ``Quantity``。還沒有檢查範圍與單位。"""
    if spec.kind is ParamKind.ARRAY:
        value = parse_array(text, spec.label, spec.ndim)
    elif spec.kind in (ParamKind.REAL, ParamKind.INTEGER):
        value = parse_number(text, spec.label)
        # 整數參數只接受整數型別；數值參數保留使用者寫的整數，存檔才不會多出小數點。
        whole = value.is_integer() and spec.kind is ParamKind.INTEGER
        if whole or _INTEGER.fullmatch(normalized(text)):
            value = int(value)
    else:
        return text
    return Quantity(value, unit.strip()) if unit.strip() else value


def describe_param(spec: ParamSpec, value: Any) -> str:
    """計算用的值（SI）與單位，供說明使用；很長時省略。"""
    if spec.kind is ParamKind.BOOLEAN:
        return "真" if value else "假"
    if spec.choices:
        return spec.choices[value]
    if spec.kind is ParamKind.TEXT:
        text = " ".join(value.split())
    else:
        array = np.asarray(value)
        shown = array if array.size <= 12 else array.ravel()[:12]
        text = _short(shown.tolist())
        if array.size > 12:
            text = f"{text[:-1]}, …]（共 {' × '.join(map(str, array.shape))}）"
        return text + _unit(spec)
    return text if len(text) <= 60 else f"{text[:60]}…"


def _short(value: Any) -> str:
    if isinstance(value, list):
        return f"[{', '.join(map(_short, value))}]"
    return f"{value:.6g}" if math.isfinite(value) else str(value)


def describe_range(spec: ParamSpec) -> str:
    """允許的範圍；沒有限制時是空白。"""
    return "，且".join(spec.limit_rules())


def _unit(spec: ParamSpec) -> str:
    return "" if spec.unit in (None, "1") else f" {spec.unit}"
