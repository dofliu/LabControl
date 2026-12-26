"""把模擬結果換成工作區的變數。"""

from __future__ import annotations

import re

from labcontrol.analysis.workspace import Variable, checked_name
from labcontrol.engine.recording import Record, Result, Series

_UNUSABLE = re.compile(r"\W+")


def result_variables(result: Result) -> tuple[Variable, ...]:
    """結果中的每個訊號各成為一個時間序列，數值與時間都和 ``result`` 相同。

    「記錄到工作區」使用模組指定的變數名稱；「示波器資料」使用「模組_訊號」，不能當成名稱的字元
    換成底線，重複時加上編號。同一個模型每次得到的名稱相同，因此可以用
    ``workspace.add(*result_variables(result), replace=True)`` 取代上一次的結果。
    """
    used = {checked_name(name) for name in result.variables}
    variables = []
    for record in result.records:
        for series in record.series:
            if record.variable is not None:
                name = record.variable
            else:
                name = _unused(f"{record.name}_{series.name}", used)
                used.add(name)
            variables.append(_variable(name, record, series))
    return tuple(variables)


def _unused(text: str, used: set[str]) -> str:
    base = _UNUSABLE.sub("_", text).strip("_")
    if not base.isidentifier():  # 以數字開頭，或只有符號
        base = f"_{base}"
    base = checked_name(base)
    name, number = base, 2
    while name in used:
        name, number = f"{base}_{number}", number + 1
    return name


def _variable(name: str, record: Record, series: Series) -> Variable:
    note = f"模擬結果：「{record.name}」記錄的「{series.name}」"
    if record.recording.every > 1:
        note += f"，每 {record.recording.every} 個取樣時刻一筆"
    if record.dropped:
        lost = "最早的" if record.recording.keep == "latest" else "後來的"
        note += f"；達到筆數上限，缺少{lost} {record.dropped} 筆"
    return Variable(
        name, series.values, series.unit, record.time, series.temperature, series.enum, note
    )
