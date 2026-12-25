"""斷點的條件：某個訊號符合條件時暫停。暫停由 ``Execution`` 處理，這裡只判斷。"""

from __future__ import annotations

import operator
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from math import isfinite
from types import MappingProxyType
from typing import Any

import numpy as np

from labcontrol.core.errors import LabControlError
from labcontrol.core.signals import SignalKind
from labcontrol.core.spec import PortSpec


class BreakpointError(LabControlError):
    """斷點的條件不合規定，或不適用於這個訊號。"""


class Trigger(Enum):
    ABOVE = "大於"
    AT_LEAST = "大於或等於"
    BELOW = "小於"
    AT_MOST = "小於或等於"
    EQUAL = "等於"
    NOT_EQUAL = "不等於"
    CHANGED = "改變"
    NOT_FINITE = "是無限大或 NaN"

    @property
    def needs_value(self) -> bool:
        return self in _COMPARISONS


_COMPARISONS: Mapping[Trigger, Callable[[Any, Any], Any]] = MappingProxyType(
    {
        Trigger.ABOVE: operator.gt,
        Trigger.AT_LEAST: operator.ge,
        Trigger.BELOW: operator.lt,
        Trigger.AT_MOST: operator.le,
        Trigger.EQUAL: operator.eq,
        Trigger.NOT_EQUAL: operator.ne,
    }
)
_TRIGGERS = {
    SignalKind.NUMBER: tuple(Trigger),
    SignalKind.BOOLEAN: (Trigger.EQUAL, Trigger.CHANGED),
    SignalKind.ENUM: (Trigger.EQUAL, Trigger.NOT_EQUAL, Trigger.CHANGED),
}


def triggers_for(port: PortSpec) -> tuple[Trigger, ...]:
    """這種訊號可以使用的條件。"""
    return _TRIGGERS[port.kind]


def choices_for(port: PortSpec) -> dict[int, str]:
    """布林與列舉訊號可以比較的值；數值訊號是空的。"""
    if port.kind is SignalKind.BOOLEAN:
        return {1: "真", 0: "假"}
    return {} if port.enum is None else dict(port.enum.members)


@dataclass(frozen=True)
class Condition:
    """``value`` 使用訊號的單位（SI）；布林以 1 與 0、列舉以整數值表示。不需要比較的值時為 None。

    向量與矩陣只要有一個元素符合就算成立。
    """

    trigger: Trigger
    value: float | None = None

    def check(self, port: PortSpec) -> None:
        """不適用於這個訊號時丟出錯誤。"""
        if self.trigger not in triggers_for(port):
            names = "、".join(t.value for t in triggers_for(port))
            raise BreakpointError(
                f"{port.kind.label}訊號不能使用「{self.trigger.value}」", fix=f"改用{names}"
            )
        if not self.trigger.needs_value:
            if self.value is not None:
                raise BreakpointError(f"「{self.trigger.value}」不需要比較的值", fix="移除比較的值")
            return
        if (
            isinstance(self.value, bool)
            or not isinstance(self.value, (int, float))
            or not isfinite(self.value)
        ):
            raise BreakpointError("比較的值不是有限的數值", fix="輸入數值，例如 1.5")
        choices = choices_for(port)
        if choices and self.value not in choices:
            names = "、".join(choices.values())
            raise BreakpointError(f"這個訊號沒有值 {self.value:g}", fix=f"可用的值：{names}")

    def describe(self, port: PortSpec) -> str:
        """接在訊號名稱後面的文字，例如「大於 3 V」。"""
        if not self.trigger.needs_value:
            return self.trigger.value
        choices = choices_for(port)
        if self.value in choices:
            text = choices[self.value]
        else:
            text = f"{self.value:.10g}"
            text = text if float(text) == self.value else repr(self.value)
        unit = f" {port.unit}" if port.unit not in (None, "1") else ""
        return f"{self.trigger.value} {text}{unit}"


@dataclass(frozen=True)
class Breakpoint:
    """``index`` 是訊號在 ``Plan.signals`` 中的位置。"""

    index: int
    condition: Condition


class Watch:
    """執行中的一個斷點。

    只在條件由不成立變成成立時觸發，繼續執行後才不會每一步都停住；第一次檢查時已經成立也算。
    「改變」則是每次和前一次檢查的值不同時觸發。
    """

    def __init__(self, breakpoint: Breakpoint) -> None:
        self.breakpoint = breakpoint
        self.restart()

    def restart(self) -> None:
        self._held = False  # 前一次檢查時是否成立
        self._last: Any = None  # 前一次的值，只有「改變」使用

    def hit(self, value: Any) -> bool:
        """以新的值檢查一次；回傳是否應該暫停。"""
        condition = self.breakpoint.condition
        if condition.trigger is Trigger.CHANGED:
            last, self._last = self._last, np.array(value)  # 複製，模組可能重複使用同一個陣列
            if last is None:
                return False
            # NaN 不等於自己，維持 NaN 不算改變。
            same = (last == self._last) | ((last != last) & (self._last != self._last))
            return not bool(np.all(same))
        if condition.trigger is Trigger.NOT_FINITE:
            holds = not bool(np.all(np.isfinite(value)))
        else:
            result = _COMPARISONS[condition.trigger](value, condition.value)
            holds = bool(result.any() if isinstance(result, np.ndarray) else result)
        held, self._held = self._held, holds
        return holds and not held
