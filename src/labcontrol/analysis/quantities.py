"""運算的輸入：把數字、``Quantity`` 或變數換成一個有單位的純量，以及和 SI 之間的換算。"""

from __future__ import annotations

import math

import numpy as np

from labcontrol.analysis.workspace import Variable
from labcontrol.core.errors import LabControlError
from labcontrol.core.units import Conversion, Quantity, conversion

type Value = Variable | Quantity | float


def scalar(name: str, value: Value, error: type[LabControlError]) -> Variable:
    """換成純量的變數，同時檢查數值與單位；不能當成一個固定的值時丟出 ``error``。"""
    if isinstance(value, Variable):
        if value.time is not None:
            raise error(f"「{name}」是時間序列，不是一個固定的值", fix="選擇其中一個時刻的值")
        one = value
    elif isinstance(value, Quantity):
        one = Variable(name, value.value, value.unit)
    else:
        one = Variable(name, np.asarray(value))
    if one.values.ndim or one.values.dtype != np.float64:
        raise error(f"「{name}」不是一個實數", fix="使用一個數字；向量拆成多個變數")
    if not math.isfinite(one.values):
        raise error(f"「{name}」是 NaN 或無限大", fix="填入有限的數字")
    return one


def change(one: Variable) -> Conversion:
    """換算成 SI 的方式；沒有單位時不改變數值。"""
    return Conversion(1.0) if one.unit is None else conversion(one.unit, None, one.temperature)


def si(one: Variable) -> float:
    return float(change(one).apply(float(one.values)))
