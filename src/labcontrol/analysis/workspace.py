"""工作區：以名稱存放計算用的變數與線性系統，供運算、主控台與繪圖共用。"""

from __future__ import annotations

import unicodedata
from collections.abc import Container, Iterable, Iterator
from dataclasses import dataclass, replace
from keyword import iskeyword
from typing import TYPE_CHECKING, Any

import numpy as np

from labcontrol.core.errors import LabControlError
from labcontrol.core.signals import EnumSpec, describe_shape
from labcontrol.core.units import Temperature, UnitError, conversion, is_temperature

if TYPE_CHECKING:  # 它的模組會匯入這裡
    from labcontrol.analysis.namedsystem import NamedSystem

    Item = Variable | NamedSystem

_MAX_DIMENSIONS = 2  # 時間序列的時間不計


class WorkspaceError(LabControlError):
    """變數不合規定，或工作區沒有要找的變數。"""


@dataclass(frozen=True, eq=False)
class Variable:
    """一個變數，建立後不可修改；``values`` 與 ``time`` 是唯讀的副本。

    ``values`` 是純量、向量或矩陣，型別為 ``float64``、``complex128``、``bool``，列舉為 ``int64``。
    ``time`` 不是 None 時是時間序列：單位為秒、嚴格遞增，``values`` 的第一個維度是時間。

    ``unit`` 保留原本的單位，不換算為 SI；None 表示未指定，和無單位（``1``）不同。
    單純的溫度單位須以 ``temperature`` 指明是溫度或溫差。``note`` 是給人看的說明，例如資料的來源。
    """

    name: str
    values: np.ndarray
    unit: str | None = None
    time: np.ndarray | None = None
    temperature: Temperature | None = None
    enum: EnumSpec | None = None
    note: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", checked_name(self.name))
        values = self._checked_values()
        time = None if self.time is None else self._checked_time()
        if time is not None and (values.ndim == 0 or len(values) != len(time)):
            count = "只有一個值" if values.ndim == 0 else f"有 {len(values)} 筆"
            raise self._error(f"時間有 {len(time)} 筆，數值{count}", "讓兩者的筆數相同")
        shape = values.shape if time is None else values.shape[1:]
        if len(shape) > _MAX_DIMENSIONS:
            raise self._error(f"有 {len(shape)} 個維度", "只使用純量、向量或矩陣，或拆成多個變數")
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "time", time)
        self._check_unit()
        if not isinstance(self.note, str):
            raise self._error("說明不是文字", "改用文字")

    @property
    def shape(self) -> tuple[int, ...]:
        """每個時刻的維度；不是時間序列時就是 ``values`` 的維度。"""
        return self.values.shape if self.time is None else self.values.shape[1:]

    def describe(self) -> str:
        """型別與大小的中文說明，例如「數值，時間序列 1001 筆，純量」。"""
        kind = "列舉" if self.enum is not None else _KINDS[self.values.dtype]
        count = "" if self.time is None else f"時間序列 {len(self.time)} 筆，"
        return f"{kind}，{count}{describe_shape(self.shape)}"

    def to(self, unit: str) -> Variable:
        """換算成其他單位的變數，例如把 rad/s 換成 rpm。"""
        if self.unit is None:
            raise self._error("沒有指定單位，不能換算", "先以 with_unit 指定單位")
        values = conversion(self.unit, unit, self.temperature).apply(self.values)
        return replace(self, values=values, unit=unit)

    def with_unit(self, unit: str | None, temperature: Temperature | None = None) -> Variable:
        """只改變單位的標示，數值不變；換算使用 ``to``。"""
        return replace(self, unit=unit, temperature=temperature)

    def matched(self, other: Variable) -> Variable:
        """換算成和 ``other`` 相同的單位；單位未指定，或溫度與溫差不同時拒絕。"""
        if self.unit == other.unit and self.temperature is other.temperature:
            return self
        if self.unit is None or other.unit is None:
            missing, known = (self, other) if self.unit is None else (other, self)
            raise WorkspaceError(
                f"「{missing.name}」沒有指定單位，但「{known.name}」的單位是 {known.unit}",
                fix="以 with_unit 指定單位",
            )
        if None not in (self.temperature, other.temperature) and (
            self.temperature is not other.temperature
        ):
            raise WorkspaceError(
                f"「{self.name}」和「{other.name}」一個是溫度，另一個是溫差",
                fix="以 with_unit 指明",
            )
        return self.to(other.unit)

    def _error(self, reason: str, fix: str) -> WorkspaceError:
        return WorkspaceError(f"變數「{self.name}」{reason}", fix=fix)

    def _array(self, value: Any, what: str) -> np.ndarray:
        if isinstance(value, np.ma.MaskedArray):
            raise self._error(f"的{what}是含有遮罩的陣列", "先以 filled 填入缺少的值，例如 NaN")
        try:
            array = np.asarray(value)
        except (ValueError, TypeError, OverflowError) as error:
            raise self._error(
                f"的{what}不能轉成陣列", "讓每一列的長度相同，且只使用數值"
            ) from error
        if array.dtype.kind not in "biufc":
            raise self._error(f"的{what}不是數值", "只使用數值、複數或布林值")
        return array

    def _checked_values(self) -> np.ndarray:
        array = self._array(self.values, "值")
        kind = array.dtype.kind
        if self.enum is not None:
            if not isinstance(self.enum, EnumSpec) or kind not in "iu":
                raise self._error("是列舉，但值不是整數", "使用整數值與 EnumSpec")
            unknown = sorted(set(np.unique(array).tolist()) - set(self.enum.members))
            if unknown:
                raise self._error(
                    f"的值 {unknown[0]} 不在列舉「{self.enum.name}」中",
                    f"改用 {self.enum.describe()}",
                )
            return _frozen(array, np.int64)
        if kind == "b":
            return _frozen(array, np.bool_)
        if kind == "c":
            return _frozen(array, np.complex128)
        return self._exact(array, "值")

    def _checked_time(self) -> np.ndarray:
        array = self._array(self.time, "時間")
        if array.ndim != 1 or array.dtype.kind not in "iuf":
            raise self._error("的時間不是一維的數值", "以秒為單位，每筆資料一個時間")
        time = self._exact(array, "時間")
        if not np.isfinite(time).all():
            raise self._error("的時間含有 NaN 或無限大", "移除沒有時間的資料")
        backward = np.flatnonzero(np.diff(time) <= 0)
        if len(backward):
            i = int(backward[0])
            raise self._error(
                f"的時間沒有遞增：第 {i + 1} 筆是 {float(time[i])!r} 秒，"
                f"第 {i + 2} 筆是 {float(time[i + 1])!r} 秒",
                "依時間排序，並移除時間重複的資料",
            )
        return time

    def _exact(self, array: np.ndarray, what: str) -> np.ndarray:
        """換成 ``float64``；整數太大而不能完整表示時拒絕，不悄悄改變數值。"""
        whole = array.dtype.kind in "iu" and array.size > 0
        if whole and max(int(array.max()), -int(array.min())) > 2**53:
            raise self._error(
                f"的{what}含有超過 2 的 53 次方的整數", "先減去起點，或改用較大的單位"
            )
        return _frozen(array, np.float64)

    def _check_unit(self) -> None:
        unit, temperature = self.unit, self.temperature
        if temperature is not None and not isinstance(temperature, Temperature):
            raise self._error("的 temperature 設定不合規定", "使用 Temperature")
        if unit is None:
            if temperature is not None:
                raise self._error("指明了溫度或溫差，但沒有單位", "加上單位，例如 degC")
            return
        if self.enum is not None or self.values.dtype == np.bool_:
            raise self._error("不是數值，不能有單位", "移除單位")
        try:
            thermal = is_temperature(unit)
            if thermal and temperature is None:
                raise self._error(
                    f"的單位「{unit}」可能是溫度或溫差",
                    "指明 Temperature.ABSOLUTE（溫度）或 Temperature.DIFFERENCE（溫差）",
                )
            if temperature is not None and not thermal:
                raise self._error(f"的單位「{unit}」不是溫度", "移除 temperature")
            conversion(unit, temperature=temperature)
        except UnitError as error:
            raise self._error(f"：{error.reason}", error.fix) from error


_KINDS = {
    np.dtype(np.float64): "數值",
    np.dtype(np.complex128): "複數",
    np.dtype(np.bool_): "布林",
}


def _frozen(array: np.ndarray, dtype: Any) -> np.ndarray:
    result = np.array(array, dtype=dtype, order="C")
    result.flags.writeable = False
    return result


def checked_name(name: str) -> str:
    """檢查變數名稱，並換成 Python 使用的標準寫法。

    Python 把 ``Ａ``（全形）與 ``A`` 當成同一個名稱，因此工作區也必須如此。
    """
    normal = unicodedata.normalize("NFKC", name) if isinstance(name, str) else ""
    if not normal.isidentifier() or iskeyword(normal):
        raise WorkspaceError(
            f"「{name}」不能當成變數名稱",
            fix="只用文字、數字與底線，不可以數字開頭、含空白，或使用 Python 保留字",
        )
    return normal


def usable_name(text: str, used: Container[str] = ()) -> str:
    """由任意的文字產生變數名稱：不能使用的字元換成底線，和 ``used`` 重複時加上編號。"""
    normal = unicodedata.normalize("NFKC", text)
    letters = (c if f"a{c}".isidentifier() else " " for c in normal)
    base = "_".join("".join(letters).split()).strip("_")
    if not base.isidentifier() or iskeyword(base):  # 空白、以數字開頭，或 Python 保留字
        base = f"_{base}"
    base = name = checked_name(base)
    number = 2
    while name in used:
        name, number = f"{base}_{number}", number + 1
    return name


class Workspace:
    """依加入順序存放變數與系統，兩者的名稱不可相同。每個修改動作不是全部成功，就是丟出錯誤且工作區不變。"""

    def __init__(self, variables: Iterable[Item] = ()) -> None:
        self._variables: dict[str, Item] = {}
        self.add(*variables)

    def __iter__(self) -> Iterator[Item]:
        return iter(tuple(self._variables.values()))

    @property
    def variables(self) -> tuple[Variable, ...]:
        """只有變數，不含系統。"""
        return tuple(v for v in self if isinstance(v, Variable))

    @property
    def systems(self) -> tuple[NamedSystem, ...]:
        return tuple(v for v in self if not isinstance(v, Variable))

    def __len__(self) -> int:
        return len(self._variables)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and unicodedata.normalize("NFKC", name) in self._variables

    def __getitem__(self, name: str) -> Item:
        if name not in self:
            raise WorkspaceError(
                f"工作區沒有變數「{name}」",
                fix=f"可用的變數：{'、'.join(self._variables) or '（無）'}",
            )
        return self._variables[unicodedata.normalize("NFKC", name)]

    def add(self, *variables: Item, replace: bool = False) -> None:
        """加入變數。名稱已存在時拒絕；``replace`` 表示取代，並保留原本的順序。"""
        added = {v.name: v for v in variables}
        if len(added) != len(variables):
            names = [v.name for v in variables]
            repeated = next(n for n in names if names.count(n) > 1)
            raise WorkspaceError(f"要加入的變數名稱「{repeated}」重複", fix="改用不同的名稱")
        existing = [n for n in added if n in self._variables]
        if existing and not replace:
            raise WorkspaceError(
                f"工作區已經有變數「{'、'.join(existing)}」", fix="改用其他名稱，或確認後取代"
            )
        self._variables.update(added)

    def rename(self, old: str, new: str) -> None:
        """改名，順序不變。"""
        variable = self[old]
        renamed = replace(variable, name=new)
        if renamed.name != variable.name and renamed.name in self._variables:
            raise WorkspaceError(f"工作區已經有變數「{renamed.name}」", fix="改用其他名稱")
        self._variables = {
            (renamed.name if v is variable else n): (renamed if v is variable else v)
            for n, v in self._variables.items()
        }

    def remove(self, *names: str) -> None:
        """刪除變數；其中一個不存在時全部不刪除。"""
        for name in {self[n].name for n in names}:
            del self._variables[name]
