"""運算工作台的共用部分：計算結果要顯示的內容，以及寫出相同計算的 Python 程式。不依賴 Qt。"""

from __future__ import annotations

import enum
import math
import re
from collections.abc import Callable, Container, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from labcontrol.analysis.workspace import Variable
from labcontrol.core.errors import LabControlError
from labcontrol.core.expression import Expression, normalize

if TYPE_CHECKING:
    from labcontrol.analysis.namedsystem import NamedSystem

MOST_MARKS = 2000  # 更多的資料連成線，否則畫面很慢，點也會互相蓋住
ERROR_SUFFIX = "_誤差"  # 量測的誤差範圍，名稱是量測的名稱加上這個
_PERIOD_ROUNDING = 1e-6  # 模組的取樣週期可以和資料相差的比例
_SMALLEST, _LARGEST = 1e-15, 1e15  # 時間與頻率等欄位；超出時計算會溢位
_MOST_ELEMENTS = 100  # 元素更多的矩陣不列在選單中，否則選單會太長


@dataclass(frozen=True, eq=False)
class Trace:
    """圖中的一組資料，除了 ``path`` 以外 ``x`` 由小到大。``marks`` 表示只畫出各點，不連成線。

    ``joined`` 表示和前一組是一對，例如區間的下限與上限：使用相同的顏色，圖例只列一次。
    ``layer`` 較大的畫在前面，相同時後面的蓋住前面的。``cross`` 表示各點畫成 ×，例如極點。
    ``path`` 表示依先後連成線，``x`` 不必依序，例如奈奎斯特圖；這種圖須指定 ``Chart.focus``。
    """

    name: str
    x: np.ndarray
    y: np.ndarray
    marks: bool = False
    joined: bool = False
    layer: int = 0
    cross: bool = False
    path: bool = False


@dataclass(frozen=True, eq=False)
class Chart:
    """``focus`` 是一開始顯示的範圍（左、右、下、上），這時兩軸的比例相同，圓不會變成橢圓。"""

    traces: tuple[Trace, ...]
    x_label: str
    y_label: str
    logarithmic: bool | None = None  # 縱軸預設是否用對數；None 表示有負值，不能使用
    title: str = ""  # 有多張圖時，用來選擇
    log_x: bool = False  # 橫軸固定使用對數，``x`` 須大於 0
    focus: tuple[float, float, float, float] | None = None


@dataclass(frozen=True, eq=False)
class Outcome:
    """一次計算的結果。``variables`` 是可以加入工作區的變數與系統，``rows`` 是表格的各列。

    ``block`` 是可以加入方塊圖的模組：類型代號與參數。
    ``problem`` 是沒有答案的原因；這時只有圖，用來幫助使用者修改設定。計算分成兩段而只完成
    第一段時，``rows`` 與 ``variables`` 是已經得到的部分。
    """

    variables: tuple[Variable | NamedSystem, ...]
    charts: tuple[Chart, ...]
    titles: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    notes: tuple[str, ...] = ()
    block: tuple[str, dict[str, Any]] | None = None
    problem: str = ""


class SettingsError(LabControlError):
    """畫面上的設定不合規定。"""


def tidy_period(period: float) -> float:
    """位數最少的相近值。由量測時刻求得的週期有尾數，不會是模擬步長的整數倍。"""
    for digits in range(1, 18):
        short = float(f"{period:.{digits}g}")
        if math.isclose(short, period, rel_tol=_PERIOD_ROUNDING):
            return short
    return period


def usable(variable: Variable) -> bool:
    """能否用於頻譜與濾波：有資料的實數時間序列。間隔是否固定在計算時檢查，並說明原因。"""
    return (
        variable.time is not None
        and variable.values.dtype == np.float64
        and variable.values.size > 0
    )


def fittable(variable: Variable) -> bool:
    """能否用於擬合：有資料的實數，且為時間序列，或每筆一個數值的向量。"""
    return (
        variable.values.dtype == np.float64
        and variable.values.size > 0
        and (variable.time is not None or variable.values.ndim == 1)
    )


def timed(variable: Variable) -> bool:
    """能否整理時間：有資料的時間序列，包含布林、列舉與複數。"""
    return variable.time is not None and len(variable.time) > 0


def labelled(name: str, unit: str | None) -> str:
    return name if unit is None or unit == "1" else f"{name} ({unit})"


def in_range(name: str, value: float) -> float:
    """欄位中的時間、頻率或比例；不是有限的數字，或大小沒有實際意義時丟出錯誤。"""
    if value and not _SMALLEST <= abs(value) <= _LARGEST:  # NaN 也不符合
        raise SettingsError(
            f"{name} {value:g} 超出可以使用的範圍",
            fix=f"使用大小在 {_SMALLEST:g} 到 {_LARGEST:g} 之間的數字",
        )
    return value


def number(value: Any) -> str:
    return "—" if np.isnan(value) else f"{float(value):.6g}"


def unit_ratio(above: str | None, below: str | None) -> str:
    """兩個單位相除的文字；沒有單位的部分省略。"""
    above, below = ("" if unit in (None, "1") else unit for unit in (above, below))
    if above == below:
        return ""
    if not below:
        return above
    if any(mark in below for mark in "*/· "):
        below = f"({below})"
    return f"{above or 1}/{below}"


def value_row(name: str, variable: Variable) -> tuple[str, str, str]:
    """純量變數在（項目、數值、單位）表格中的一列。"""
    return name, number(variable.values), variable.unit or ""


def named(variable: Variable, name: str, note: str) -> Variable:
    return replace(variable, name=name, note=note)


def names_in(expression: str) -> tuple[str, ...]:
    """算式中的名稱，依出現的順序；算式有錯誤時丟出說明。"""
    names = Expression(expression).names
    found = re.findall(r"[^\W\d]\w*", normalize(expression))
    return tuple(dict.fromkeys(name for name in found if name in names))


# --- 選擇一個元素 ---


def elements(variable: Variable) -> tuple[tuple[int, ...], ...]:
    """時間序列中每個元素的位置，由 0 開始；純量只有一個 ``()``。"""
    return tuple(np.ndindex(variable.shape))


def element_label(index: tuple[int, ...]) -> str:
    """給人看的編號由 1 開始，和工作區的圖例相同。"""
    return ",".join(str(i + 1) for i in index)


def element(variable: Variable, index: tuple[int, ...]) -> Variable:
    """只取出一個元素的時間序列。"""
    if not index:
        return variable
    name = _element_name(variable, index)
    return replace(variable, name=name, values=variable.values[(slice(None), *index)])


def places(variable: Variable) -> tuple[tuple[int, ...], ...]:
    """每筆是一個數值的資料；沒有時間的向量整個是一組資料。"""
    return ((),) if variable.time is None else elements(variable)


@dataclass(frozen=True, eq=False)
class Pick:
    """選取的變數，以及其中的一個元素。"""

    variable: Variable
    index: tuple[int, ...] = ()

    @property
    def value(self) -> Variable:
        return element(self.variable, self.index)


def picks(every: Iterable[Variable]) -> list[Pick]:
    """可以列在選單中的變數與元素。"""
    return [
        Pick(v, place) for v in every if len(places(v)) <= _MOST_ELEMENTS for place in places(v)
    ]


def error_of(variable: Variable, every: Sequence[Pick]) -> int | None:
    """``variable`` 的誤差範圍在 ``every`` 中的位置；影片量測的兩者名稱對應，時刻相同。"""
    for i, pick in enumerate(every):
        same = pick.variable.name == variable.name + ERROR_SUFFIX
        if same and np.array_equal(pick.variable.time, variable.time):
            return i
    return None


def reading_axis(variable: Variable) -> tuple[str, np.ndarray]:
    """逐筆畫出時的橫軸：時間，沒有時間時是由 1 開始的第幾筆。"""
    if variable.time is not None:
        return "時間 (s)", variable.time
    return "第幾筆", np.arange(1.0, len(variable.values) + 1)


def _element_name(variable: Variable, index: tuple[int, ...]) -> str:
    return "_".join([variable.name, *(str(i + 1) for i in index)])


# --- 對應的 Python 程式 ---


class Script:
    """寫出可以在主控台執行的程式。``others`` 是 ``source`` 以外用到的變數，兩者都可以沒有。

    變數的名稱由使用者決定，可能和函式的名稱相同，因此匯入與暫時的名稱都會避開 ``used``。
    """

    def __init__(
        self,
        source: Variable | None,
        results: Iterable[str],
        others: Sequence[Variable | NamedSystem] = (),
    ) -> None:
        self.source = source
        self._needed = list(dict.fromkeys(v.name for v in (source, *others) if v is not None))
        self._used = {*self._needed, *results}
        self._imports: dict[str, set[str]] = {}
        self._locals: dict[object, str] = {}
        self._lines: list[str] = []

    def use(self, thing: type | Callable[..., Any]) -> str:
        """匯入函式或類別，傳回程式中使用的名稱。"""
        if thing not in self._locals:
            name = _free(thing.__name__, self._used)
            self._used.add(name)
            self._locals[thing] = name
            renamed = "" if name == thing.__name__ else f" as {name}"
            self._imports.setdefault(thing.__module__, set()).add(thing.__name__ + renamed)
        return self._locals[thing]

    def temporary(self, name: str) -> str:
        """不和其他名稱重複的變數名稱。"""
        name = _free(name, self._used)
        self._used.add(name)
        return name

    def literal(self, value: Any) -> str:
        if isinstance(value, enum.Enum):
            return f"{self.use(type(value))}.{value.name}"
        return repr(value)

    def call(self, function: Callable[..., Any], *arguments: str, **options: Any) -> str:
        """``arguments`` 已經是程式碼，``options`` 是數值。"""
        name = self.use(function)
        given = [f"{key}={self.literal(value)}" for key, value in options.items()]
        return f"{name}({', '.join([*arguments, *given])})"

    def add(self, line: str) -> None:
        self._lines.append(line)

    def element(self, index: tuple[int, ...], source: Variable | None = None) -> str:
        """取出一個元素，傳回它在程式中的名稱；省略 ``source`` 時使用主要的變數。"""
        source = self.source if source is None else source
        if not index:
            return source.name
        part = self.temporary("part")
        place = ", ".join([":", *map(str, index)])
        name = _element_name(source, index)
        self.add(
            f"{part} = {self.use(replace)}({source.name}, name={name!r}, "
            f"values={source.name}.values[{place}])"
        )
        return part

    def text(self) -> str:
        imports = [
            f"from {module} import {', '.join(sorted(names))}"
            for module, names in sorted(self._imports.items())
        ]
        note = []
        if self._needed:
            note = [f"# 先在工作區選取「{'、'.join(self._needed)}」，並送入主控台"]
        return "\n".join([*note, *imports, "", *self._lines, ""])


def _free(name: str, used: Container[str]) -> str:
    while name in used:
        name += "_"
    return name
