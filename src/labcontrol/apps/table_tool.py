"""運算工作台的查表換算：以校正表（內插）把讀值換算成另一個量。"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from labcontrol.analysis.interpolation import Interpolated, Method, interpolate
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.workbench import (
    MOST_MARKS,
    Chart,
    Outcome,
    Pick,
    Script,
    SettingsError,
    Trace,
    element,
    labelled,
    named,
    number,
    reading_axis,
)

_GRID = 401  # 校正點之間另外計算的點數，曲線才會平滑
_MOST_ROWS = 200  # 表格只用來確認結果；全部的結果在變數中
_CONVERTED = "換算"


@dataclass(frozen=True, eq=False)
class TableSettings:
    """``element`` 是讀值的元素；``x`` 與 ``y`` 是校正表的兩欄，由 x 換算成 y。

    ``outside_as_nan`` 表示超出校正範圍的讀值換算成 NaN；否則不換算並說明原因。
    """

    x: Pick | None = None
    y: Pick | None = None
    element: tuple[int, ...] = ()
    method: Method = Method.LINEAR
    outside_as_nan: bool = False


def _columns(settings: TableSettings) -> tuple[Pick, Pick]:
    if settings.x is None or settings.y is None:
        raise SettingsError(
            "沒有選擇校正表的兩欄", fix="先在工作區加入校正時的讀值與對應的標準值，各是一個變數"
        )
    if settings.x.value.name == settings.y.value.name:
        raise SettingsError(f"校正表的兩欄都是「{settings.x.value.name}」", fix="選擇對應的標準值")
    return settings.x, settings.y


def analyse(variable: Variable, settings: TableSettings) -> Outcome:
    reading = element(variable, settings.element)
    x, y = (pick.value for pick in _columns(settings))
    done = interpolate(x, y, reading, settings.method, outside_as_nan=settings.outside_as_nan)
    result = named(done.value, f"{reading.name}_{_CONVERTED}", _note(reading, x, y, settings))
    label, _ = reading_axis(reading)
    count = len(result.values)
    notes = list(done.notes)
    if count > _MOST_ROWS:
        notes.append(f"表格只列出前 {_MOST_ROWS} 筆，加入工作區的變數包含全部 {count} 筆")
    return Outcome(
        (result,),
        (_table_chart(x, y, reading, result, settings.method), _result_chart(reading, result, y)),
        (label, labelled(reading.name, reading.unit), labelled(result.name, result.unit)),
        _rows(reading, result),
        tuple(notes),
    )


# --- 圖與表格 ---


def _table_chart(
    x: Variable, y: Variable, reading: Variable, result: Variable, method: Method
) -> Chart:
    """校正點、內插的曲線與各讀值的位置。橫軸使用校正表的單位。"""
    order = np.argsort(x.values, kind="stable")
    known = x.values[order]
    grid = np.unique(np.concatenate([known, np.linspace(known[0], known[-1], _GRID)]))
    curve: Interpolated = interpolate(
        x, y, replace(x, values=grid, time=None), method, outside_as_nan=True
    )
    traces = [
        Trace("校正點", known, y.values[order], marks=len(known) <= MOST_MARKS, layer=2),
        Trace("內插", grid, curve.value.values),
    ]
    if len(reading.values) <= MOST_MARKS:  # 更多時會蓋住整條曲線
        at = reading.matched(x).values
        found = np.flatnonzero(np.isfinite(result.values))
        found = found[np.argsort(at[found], kind="stable")]
        traces.append(Trace("讀值", at[found], result.values[found], marks=True, layer=1))
    return Chart(tuple(traces), labelled(x.name, x.unit), labelled(y.name, y.unit), title="校正表")


def _result_chart(reading: Variable, result: Variable, y: Variable) -> Chart:
    label, at = reading_axis(reading)
    marks = len(at) == 1 or (reading.time is None and len(at) <= MOST_MARKS)
    trace = Trace(_CONVERTED, at, result.values, marks=marks)
    return Chart((trace,), label, labelled(y.name, y.unit), title="換算的結果")


def _rows(reading: Variable, result: Variable) -> tuple[tuple[str, ...], ...]:
    _, at = reading_axis(reading)
    columns = (at, reading.values, result.values)
    return tuple(
        tuple(number(value) for value in row)
        for row in zip(*(column[:_MOST_ROWS] for column in columns), strict=True)
    )


def _note(reading: Variable, x: Variable, y: Variable, settings: TableSettings) -> str:
    """寫在變數的說明，之後才知道是如何算出來的。"""
    return f"由「{reading.name}」以校正表「{x.name}」與「{y.name}」換算，{settings.method.value}"


# --- 對應的 Python 程式 ---


def program(variable: Variable, settings: TableSettings) -> str:
    """和 ``analyse`` 得到相同變數的程式。"""
    x, y = _columns(settings)
    name = f"{element(variable, settings.element).name}_{_CONVERTED}"
    script = Script(variable, [name], [x.variable, y.variable])
    given = [script.element(pick.index, pick.variable) for pick in (x, y)]
    reading = script.element(settings.element)
    options = {"outside_as_nan": True} if settings.outside_as_nan else {}
    result = script.temporary("result")
    call = script.call(interpolate, *given, reading, method=settings.method, **options)
    script.add(f"{result} = {call}")
    script.add(f"{name} = {result}.value")
    script.add(f"print({name}.values, {name}.unit)")
    script.add(f'print(*{result}.notes, sep="\\n")')
    return script.text()
