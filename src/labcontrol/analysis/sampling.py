"""取樣：確認時間序列的間隔固定並求得取樣率，以及頻率的單位換算。濾波與頻譜都以此為前提。"""

from __future__ import annotations

from typing import Any

import numpy as np

from labcontrol.analysis.workspace import Variable
from labcontrol.core.errors import LabControlError
from labcontrol.core.units import Quantity, UnitError, conversion

_JITTER = 0.01  # 各筆的時刻和固定間隔相差的上限，單位是一個間隔


class SamplingError(LabControlError):
    """不是間隔固定的時間序列。"""


def sampling_rate(variable: Variable) -> float:
    """時間序列的取樣率（Hz）。間隔不固定時拒絕，並指出第一個有問題的位置。"""
    time = variable.time
    if time is None:
        raise SamplingError(f"「{variable.name}」不是時間序列", fix="使用有時間的變數")
    if len(time) < 2:
        raise SamplingError(f"「{variable.name}」只有 {len(time)} 筆，不能求得間隔", fix="增加資料")
    # 用中位數找出有問題的位置：缺少一段資料時，平均的間隔會使每一筆都不合。
    steps = np.diff(time)
    usual = float(np.median(steps))
    wrong = np.flatnonzero(np.abs(steps - usual) > 2 * _JITTER * usual)
    step = float(time[-1] - time[0]) / (len(time) - 1)
    if not len(wrong):
        away = np.abs(time - (time[0] + step * np.arange(len(time))))
        wrong = np.flatnonzero(away > _JITTER * step)
    if len(wrong):
        i = min(int(wrong[0]), len(steps) - 1)
        raise SamplingError(
            f"「{variable.name}」的間隔不固定：一般是 {usual:.6g} 秒，"
            f"第 {i + 1} 筆到第 {i + 2} 筆是 {steps[i]:.6g} 秒",
            fix="先以「時間整理」或 resample 換成固定的間隔",
        )
    return 1 / step


def hertz_of(name: str, value: Any, error: type[LabControlError]) -> np.ndarray:
    """換算成 Hz；沒有單位的數字就是 Hz。角頻率除以 2π。"""
    unit: str | None = None
    if isinstance(value, Variable):
        value, unit = value.values, value.unit
    elif isinstance(value, Quantity):
        value, unit = value.value, value.unit
    try:
        numbers = np.asarray(value)
    except ValueError:
        numbers = np.asarray(None)
    if numbers.dtype.kind not in "iuf":
        raise error(f"{name}不是實數", fix="使用以 Hz 為單位的數字，或 Quantity")
    numbers = numbers.astype(np.float64)
    if unit is not None:
        try:
            factor = conversion(unit, "Hz").factor
        except UnitError:
            try:
                factor = conversion(unit, "rad/s").factor / (2 * np.pi)
            except UnitError as wrong:
                raise error(f"{name}的單位「{unit}」不是頻率", fix="使用 Hz 或 rad/s") from wrong
        numbers = numbers * factor
    if not np.isfinite(numbers).all():
        raise error(f"{name}含有 NaN 或無限大", fix="填入有限的數字")
    return numbers
