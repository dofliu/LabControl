"""把模擬結果與工作區的變數輸出成 CSV。每個檔案只有一個時間軸，因此各記錄模組分開存檔。"""

from __future__ import annotations

import csv
import io
import os
import re
from collections.abc import Iterable, Iterator, Sequence

import numpy as np

from labcontrol.analysis.workspace import Variable
from labcontrol.core.errors import LabControlError
from labcontrol.core.files import replacing
from labcontrol.core.signals import EnumSpec
from labcontrol.engine.recording import Record, Series

_ROWS_PER_CHUNK = 10_000
_MAX_NAME_LENGTH = 60
_FORBIDDEN = re.compile(r'[<>:"/\\|?*\s]')  # Windows 檔名不可使用的字元，以及空白


class ExportError(LabControlError):
    """結果無法輸出成檔案。"""


def csv_names(prefix: str, names: Iterable[str]) -> list[str]:
    """各記錄模組的檔名。不可用的字元換成底線；重複時加上編號（不分大小寫，配合 Windows）。"""
    used: set[str] = set()
    result = []
    for name in names:
        base = f"{prefix}-{_FORBIDDEN.sub('_', name)[:_MAX_NAME_LENGTH]}"
        candidate, number = base, 2
        while candidate.casefold() in used:
            candidate, number = f"{base}-{number}", number + 1
        used.add(candidate.casefold())
        result.append(f"{candidate}.csv")
    return result


def write_csv(path: str | os.PathLike[str], record: Record) -> None:
    """輸出一個記錄模組。數值是 SI，並以能完整還原的位數寫出。

    第一欄是時間，其後依輸入埠的順序；向量與矩陣的每個元素各占一欄，編號由 1 開始。
    開頭有 BOM，Excel 才能正確顯示中文。名稱不會被試算表當成公式執行。
    """
    columns = [column for series in record.series for column in _columns(series)]
    _write(path, record.time, columns)


def write_samples(path: str | os.PathLike[str], variables: Sequence[Variable]) -> None:
    """輸出時刻完全相同的時間序列，每個時刻一個值，格式和 ``write_csv`` 相同。

    只寫出名稱、單位與數值，不含變數的說明。再匯入後數值與時刻完全相同。
    """
    time = variables[0].time
    for variable in variables:
        if variable.time is None or variable.values.ndim != 1:
            raise ExportError(
                f"「{variable.name}」不是每個時刻一個值的時間序列", fix="只選擇這種變數"
            )
        if not np.array_equal(variable.time, time):
            raise ExportError(
                f"「{variable.name}」和「{variables[0].name}」的時刻不同", fix="分別存成不同的檔案"
            )
    _write(path, time, [(*_column(v.name, v.unit, v.values), v.enum) for v in variables])


def _write(
    path: str | os.PathLike[str],
    time: np.ndarray,
    found: Sequence[tuple[str, np.ndarray, EnumSpec | None]],
) -> None:
    """``found`` 的每一項是標題、數值與列舉；列舉以名稱輸出，單看檔案就能明白意義。"""
    header = ["時間 [s]", *(title for title, _, _ in found)]
    columns = [time, *(values for _, values, _ in found)]
    enums = [None, *(enum for _, _, enum in found)]
    try:
        with replacing(path) as file:
            text = io.TextIOWrapper(file, encoding="utf-8-sig", newline="")
            writer = csv.writer(text, lineterminator="\n")
            writer.writerow(header)
            for start in range(0, len(time), _ROWS_PER_CHUNK):
                part = slice(start, start + _ROWS_PER_CHUNK)
                values = [
                    c[part].tolist()
                    if enum is None
                    else [_plain(enum.members[x]) for x in c[part].tolist()]
                    for c, enum in zip(columns, enums, strict=True)
                ]
                writer.writerows(zip(*values, strict=True))
            text.detach()  # 寫出緩衝區，並把檔案交還給 replacing 關閉
    except OSError as error:
        raise ExportError(
            f"無法寫入「{path}」：{error.strerror or error}",
            fix="確認資料夾存在、有寫入權限、磁碟還有空間，且檔案沒有被其他程式開啟",
        ) from error


def _columns(series: Series) -> Iterator[tuple[str, np.ndarray, EnumSpec | None]]:
    for name, values in series.elements():
        yield *_column(name, series.unit, values), series.enum


def _column(name: str, unit: str | None, values: np.ndarray) -> tuple[str, np.ndarray]:
    if values.dtype == np.bool_:
        values = values.astype(np.int64)  # 寫成 0 與 1，試算表才能直接畫圖
    return _plain(name if unit is None else f"{name} [{unit}]"), values


def _plain(text: str) -> str:
    """試算表會執行以這些字元開頭的文字；模型檔可能來自別人，因此在前面加上單引號。"""
    return f"'{text}" if text.startswith(("=", "+", "-", "@")) else text
