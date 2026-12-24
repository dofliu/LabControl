"""訊號的型別：數值、布林、列舉；維度可為純量、向量、矩陣。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

import numpy as np

from labcontrol.core.errors import LabControlError, SpecError

Shape = tuple[int, ...]


class SignalError(LabControlError):
    """訊號的值與埠的型別或維度不符。"""


class SignalKind(Enum):
    NUMBER = "number"
    BOOLEAN = "boolean"
    ENUM = "enum"

    @property
    def dtype(self) -> np.dtype:
        return _DTYPES[self]

    @property
    def label(self) -> str:
        return _LABELS[self]

    @property
    def fix(self) -> str:
        """需要這種訊號，卻收到其他型別時的修正方式。"""
        return f"改接{self.label}訊號{_CONVERSIONS[self]}"


_DTYPES = {
    SignalKind.NUMBER: np.dtype(np.float64),
    SignalKind.BOOLEAN: np.dtype(np.bool_),
    SignalKind.ENUM: np.dtype(np.int64),
}
_LABELS = {SignalKind.NUMBER: "數值", SignalKind.BOOLEAN: "布林", SignalKind.ENUM: "列舉"}
_CONVERSIONS = {
    SignalKind.NUMBER: "；布林可先用切換開關換成數值",
    SignalKind.BOOLEAN: "；數值可先用比較模組換成布林",
    SignalKind.ENUM: "",
}


@dataclass(frozen=True)
class EnumSpec:
    """列舉的名稱表：``members`` 是「整數值 → 顯示名稱」。

    兩個埠的 ``name`` 與 ``members`` 都相同，才是同一種列舉。
    """

    name: str
    members: Mapping[int, str]

    def __post_init__(self) -> None:
        members = dict(self.members)
        labels = list(members.values())
        valid = (
            isinstance(self.name, str)
            and bool(self.name.strip())
            and bool(members)
            and all(type(k) is int and -(2**63) <= k < 2**63 for k in members)
            and all(isinstance(x, str) and x.strip() for x in labels)
            and len(set(labels)) == len(labels)
        )
        if not valid:
            raise SpecError(
                f"列舉「{self.name}」不合規定",
                fix="填入名稱與至少一個成員；值為 64 位元整數，顯示名稱不可空白或重複",
            )
        object.__setattr__(self, "members", MappingProxyType(members))

    def describe(self) -> str:
        return "、".join(f"{value}（{label}）" for value, label in self.members.items())


def describe_shape(shape: Shape) -> str:
    """維度的中文說明，供錯誤訊息與介面使用。"""
    if shape == ():
        return "純量"
    if len(shape) == 1:
        return f"長度 {shape[0]} 的向量"
    return f"{'×'.join(map(str, shape))} 的矩陣"
