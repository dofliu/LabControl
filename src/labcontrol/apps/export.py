"""把模擬結果輸出成 CSV。每個記錄模組有自己的時間軸，因此各存成一個檔案。"""

from __future__ import annotations

import csv
import io
import os
import re
from collections.abc import Iterable, Iterator

import numpy as np

from labcontrol.core.errors import LabControlError
from labcontrol.core.files import replacing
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
    columns = [record.time]
    header = ["時間 [s]"]
    for series in record.series:
        for title, column in _columns(series):
            header.append(title)
            columns.append(column)
    # 列舉以名稱輸出，單看檔案就能明白意義。
    enums = [None, *(s.enum for s in record.series for _ in range(_width(s)))]
    try:
        with replacing(path) as file:
            text = io.TextIOWrapper(file, encoding="utf-8-sig", newline="")
            writer = csv.writer(text, lineterminator="\n")
            writer.writerow(header)
            for start in range(0, len(record.time), _ROWS_PER_CHUNK):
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


def _width(series: Series) -> int:
    return int(np.prod(series.values.shape[1:], dtype=int))


def _columns(series: Series) -> Iterator[tuple[str, np.ndarray]]:
    unit = "" if series.unit is None else f" [{series.unit}]"
    values = series.values
    if values.dtype == np.bool_:
        values = values.astype(np.int64)  # 寫成 0 與 1，試算表才能直接畫圖
    for index in np.ndindex(values.shape[1:]):
        position = f"({','.join(str(i + 1) for i in index)})" if index else ""
        yield _plain(f"{series.name}{position}{unit}"), values[(slice(None), *index)]


def _plain(text: str) -> str:
    """試算表會執行以這些字元開頭的文字；模型檔可能來自別人，因此在前面加上單引號。"""
    return f"'{text}" if text.startswith(("=", "+", "-", "@")) else text
