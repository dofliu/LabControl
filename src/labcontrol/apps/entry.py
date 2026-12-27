"""把輸入或貼上的文字換成數值：一行是一列，用來直接輸入矩陣與向量。不依賴 Qt。"""

from __future__ import annotations

import unicodedata

import numpy as np

from labcontrol.core.errors import LabControlError

_MOST_SHOWN = 30  # 錯誤訊息中最多列出的字數


class EntryError(LabControlError):
    """文字不能換成數值。"""


def parse_values(text: str, *, matrix: bool = False) -> np.ndarray:
    """一行是一列，數字之間以 Tab、逗號或空白分隔；空白的行略過。

    只有一個數字時是純量，只有一列或一欄時是向量；``matrix`` 表示一律當成矩陣。
    複數寫成 ``1+2j``。各列的數量不同，或有不是數字的內容時，指出是第幾行。
    """
    # 全形的數字與標點、數學的負號，常由文件複製而來。
    text = unicodedata.normalize("NFKC", text).replace("\u2212", "-")
    rows: list[list[complex]] = []
    first = 0
    for number, line in enumerate(text.split("\n"), 1):
        if not line.strip():
            continue
        cells = _cells(line)
        rows.append([_value(cell.strip(), number, i) for i, cell in enumerate(cells, 1)])
        if len(rows) == 1:
            first = number
        elif len(rows[-1]) != len(rows[0]):
            raise EntryError(
                f"第 {number} 行有 {len(rows[-1])} 個數字，但第 {first} 行有 {len(rows[0])} 個",
                fix="讓每一行的數量相同；0 也要寫出來",
            )
    if not rows:
        raise EntryError("還沒有輸入數值", fix="一行是一列，數字之間以空白、逗號或 Tab 分隔")
    values = np.array(rows, dtype=np.complex128)
    if not any("j" in line.lower() for line in text.split("\n")):
        values = values.real
    if not matrix and 1 in values.shape:
        return values.reshape(()) if values.size == 1 else values.ravel()
    return values


def _cells(line: str) -> list[str]:
    """由試算表貼上的內容以 Tab 分隔；分隔符號之間不可空白，否則各欄會錯位。"""
    for separator in ("\t", ","):
        if separator in line:
            return line.split(separator)
    return line.split()


def _value(cell: str, line: int, place: int) -> complex:
    where = f"第 {line} 行第 {place} 個"
    if not cell:
        raise EntryError(f"{where}是空白", fix="填入數字，沒有資料時填 nan；並移除多餘的分隔符號")
    try:
        value = complex(cell)
    except ValueError:
        shown = cell if len(cell) <= _MOST_SHOWN else cell[:_MOST_SHOWN] + "…"
        raise EntryError(
            f"{where}「{shown}」不是數字",
            fix="只填數字，例如 0.5、-2 或 1e-3；複數寫成 1+2j。單位填在另一個欄位",
        ) from None
    if np.isinf(value) and "inf" not in cell.lower():
        raise EntryError(f"{where}「{cell}」超出浮點數的範圍", fix="改用較大的單位")
    return value
