"""把工作區的變數換成要畫的曲線：決定橫軸、拆開向量與矩陣，並說明沒有畫出的內容。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from labcontrol.analysis.workspace import Variable, WorkspaceError


@dataclass(frozen=True, eq=False)
class Curve:
    """一條曲線。``discrete`` 表示布林或列舉，兩筆之間的值沒有意義，不可連成斜線。"""

    name: str
    x: np.ndarray
    y: np.ndarray
    unit: str | None
    discrete: bool


@dataclass(frozen=True)
class Figure:
    """一張圖。``ordered`` 表示橫軸是時間或編號，因此依序遞增；``notes`` 說明沒有畫出的內容。"""

    curves: tuple[Curve, ...]
    label: str
    ordered: bool
    notes: tuple[str, ...]


def usable_as_axis(variable: Variable) -> bool:
    """能否當成橫軸：一維的實數，或每個時刻一個實數的時間序列。"""
    return (
        variable.values.ndim == 1
        and variable.values.dtype == np.float64  # 列舉是整數，布林與複數也不適合
    )


def figure(variables: Sequence[Variable], axis: Variable | None = None, limit: int = 32) -> Figure:
    """``variables`` 的曲線，最多 ``limit`` 條。

    ``axis`` 為 None 時，時間序列以時間為橫軸，其他陣列以由 1 開始的編號為橫軸，兩者不能畫在
    一起。指定 ``axis`` 時以它的值為橫軸，每一筆依序對應，因此筆數與時間都必須相同。

    向量的時間序列每個元素一條曲線；不是時間序列的矩陣每一欄一條。
    """
    if axis is not None and not usable_as_axis(axis):
        raise WorkspaceError(
            f"「{axis.name}」不能當成橫軸", fix="選擇一維的數值，或每個時刻一個數值的時間序列"
        )
    notes = []
    drawn = []
    for variable in variables:
        if variable.values.ndim == 0:
            notes.append(f"「{variable.name}」只有一個值，沒有畫出")
        elif variable.values.dtype == np.complex128:
            notes.append(f"「{variable.name}」是複數，沒有畫出")
        else:
            drawn.append(variable)
    if axis is None:
        series = [v for v in drawn if v.time is not None]
        arrays = [v for v in drawn if v.time is None]
        if series and arrays:
            raise WorkspaceError(
                f"「{series[0].name}」的橫軸是時間，「{arrays[0].name}」的橫軸是編號，不能畫在同一張圖",
                fix="只選擇其中一種，或指定另一個變數當成橫軸",
            )
        label = "時間 (s)" if series else "編號"
    else:
        for variable in drawn:
            _check_pair(variable, axis)
        label = axis.name if axis.unit is None else f"{axis.name} ({axis.unit})"
    curves: list[Curve] = []
    omitted = 0
    for variable in drawn:
        x = _positions(variable) if axis is None else axis.values
        columns = variable.values.reshape(len(variable.values), -1) if len(x) else None
        if columns is None:
            notes.append(f"「{variable.name}」沒有資料")
            continue
        shape = variable.values.shape[1:]
        room = limit - len(curves)
        omitted += max(0, columns.shape[1] - room)
        for i in range(min(columns.shape[1], room)):
            index = ",".join(str(k + 1) for k in np.unravel_index(i, shape)) if shape else ""
            name = f"{variable.name}({index})" if shape else variable.name
            if shape and variable.time is None:
                name = f"{variable.name}(:,{index})"
            y = columns[:, i]
            curves.append(Curve(name, x, y, variable.unit, y.dtype != np.float64))
    if omitted:
        notes.append(f"只畫出前 {limit} 條曲線，另有 {omitted} 條沒有畫出")
    return Figure(tuple(curves), label, axis is None, tuple(notes))


def _positions(variable: Variable) -> np.ndarray:
    if variable.time is not None:
        return variable.time
    return np.arange(1.0, len(variable.values) + 1)


def _check_pair(variable: Variable, axis: Variable) -> None:
    fix = "選擇同一次記錄的資料，或改用時間當成橫軸"
    if len(variable.values) != len(axis.values):
        raise WorkspaceError(
            f"「{variable.name}」有 {len(variable.values)} 筆，"
            f"橫軸「{axis.name}」有 {len(axis.values)} 筆，不能互相對應",
            fix=fix,
        )
    if (variable.time is None) != (axis.time is None):
        raise WorkspaceError(
            f"「{variable.name}」與橫軸「{axis.name}」只有一個是時間序列，無法確認是否對應",
            fix=fix,
        )
    if variable.time is not None and not np.array_equal(variable.time, axis.time):
        raise WorkspaceError(f"「{variable.name}」與橫軸「{axis.name}」的時間不同", fix=fix)
