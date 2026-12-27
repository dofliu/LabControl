"""運算工作台的常微分方程式：解讀輸入的方程式，計算並整理成圖與表格，以及對應的 Python 程式。"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from labcontrol.analysis.ode import TIME, solve_ode
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.workbench import (
    Chart,
    Outcome,
    Script,
    SettingsError,
    Trace,
    labelled,
    named,
    names_in,
    number,
)
from labcontrol.core.errors import LabControlError
from labcontrol.core.expression import is_variable_name
from labcontrol.core.units import Quantity, Temperature

_MOST_TRACES = 6  # 一張圖最多的曲線，再多就分不出來
# 左邊的寫法：x' 或 dx/dt。
_LEFT = re.compile(r"(?P<name>[^\W\d]\w*)\s*(?P<marks>'+)|d(?P<other>[^\W\d]\w*)\s*/\s*dt")
_QUOTES = str.maketrans(dict.fromkeys("\u2018\u2019\u2032`\u00b4", "'") | {'"': "''"})
_EXAMPLE = "例如 x' = v，或 dx/dt = v"


@dataclass(frozen=True)
class Entered:
    """在表格中填寫的數值；``unit`` 為 None 表示沒有指定單位。"""

    value: float
    unit: str | None = None
    temperature: Temperature | None = None

    def code(self, name: str, script: Script) -> str:
        """在程式中的寫法。"""
        if self.unit is None:
            return repr(self.value)
        if self.temperature is None:
            return f"{script.use(Quantity)}({self.value!r}, {self.unit!r})"
        options = f"temperature={script.literal(self.temperature)}"
        return f"{script.use(Variable)}({name!r}, {self.value!r}, {self.unit!r}, {options})"


type Given = Entered | Variable  # Variable 是工作區中的純量


@dataclass(frozen=True, eq=False)
class OdeSettings:
    """``equations`` 每行一個方程式；``given`` 是各變數的初始值與各參數的數值。

    ``times`` 不是 None 時使用它的時刻，不使用 ``begin``、``end`` 與 ``step``。
    ``step`` 為 None 時分成 1000 等份。
    """

    equations: str
    given: Mapping[str, Given]
    begin: float = 0.0
    end: float = 10.0
    step: float | None = None
    times: Variable | None = None
    accuracy: float = 1e-6


def usable_value(variable: Variable) -> bool:
    """能否當成初始值或參數：工作區中的一個實數。"""
    return variable.time is None and variable.values.ndim == 0 and _real(variable)


def usable_times(variable: Variable) -> bool:
    return variable.time is not None and len(variable.time) > 1


def _real(variable: Variable) -> bool:
    return variable.values.dtype == np.float64


# --- 方程式 ---


def parse_equations(text: str) -> dict[str, str]:
    """每行一個方程式，例如 ``x' = v`` 或 ``dx/dt = v``；空白的行略過。

    傳回各變數的變化率，依輸入的順序。有錯誤時指出是第幾行。
    """
    # NFKC 會把上標的符號拆成空白與另一個字元，因此先換掉。
    text = unicodedata.normalize("NFKC", text.translate(_QUOTES)).translate(_QUOTES)
    rates: dict[str, str] = {}
    lines: dict[str, int] = {}
    for line, content in enumerate(text.split("\n"), 1):
        if not content.strip():
            continue
        where = f"第 {line} 行"
        left, equals, right = content.partition("=")
        if not equals or "=" in right:
            raise SettingsError(f"{where}不是一個方程式", fix=f"寫成變化率等於算式，{_EXAMPLE}")
        name = _left(left.strip(), where)
        if name in rates:
            raise SettingsError(
                f"{where}和第 {lines[name]} 行都是「{name}」的方程式", fix="每個變數只寫一個方程式"
            )
        if "'" in right:
            raise SettingsError(
                f"{where}的右邊有變化率",
                fix="為變化率取一個名稱，例如加上一行 x' = v，並在右邊使用 v",
            )
        try:
            names_in(right)
        except LabControlError as error:
            raise SettingsError(f"{where}：{error.reason}", fix=error.fix) from None
        rates[name], lines[name] = right.strip(), line
    if not rates:
        raise SettingsError("還沒有輸入方程式", fix=f"一行一個，{_EXAMPLE}")
    return rates


def _left(text: str, where: str) -> str:
    found = _LEFT.fullmatch(text)
    if found is None:
        raise SettingsError(f"{where}的左邊「{text}」不是變數的變化率", fix=f"左邊{_EXAMPLE}")
    if len(found["marks"] or "'") > 1:
        name = found["name"]
        raise SettingsError(
            f"{where}是高階的方程式",
            fix=f"拆成一階：為變化率取一個名稱，例如 {name}' = v，再寫 v' = 原本的右邊",
        )
    name = found["name"] or found["other"]
    if name == TIME or not is_variable_name(name):
        meaning = "代表時間" if name == TIME else "是算式中的函數或常數"
        raise SettingsError(f"{where}的「{name}」{meaning}，不能當成變數", fix="改用其他名稱")
    return name


def parameters_in(rates: Mapping[str, str]) -> tuple[str, ...]:
    """算式中需要填入數值的參數，依出現的順序。"""
    found = [name for rate in rates.values() for name in names_in(rate)]
    return tuple(name for name in dict.fromkeys(found) if name != TIME and name not in rates)


# --- 計算 ---


def analyse(settings: OdeSettings) -> Outcome:
    rates = parse_equations(settings.equations)
    parameters = parameters_in(rates)
    solution = solve_ode(
        rates,
        {name: _value(name, settings) for name in rates},
        settings.times or (settings.begin, settings.end),
        parameters={name: _value(name, settings) for name in parameters},
        step=None if settings.times is not None else settings.step,
        accuracy=settings.accuracy,
    )
    note = _note(rates, parameters, settings)
    rows = tuple(
        (
            v.name,
            v.unit or "",
            *(number(x) for x in (v.values[0], v.values[-1], v.values.min(), v.values.max())),
            f"{solution.errors[v.name]:.2g}",
        )
        for v in solution.variables
    )
    return Outcome(
        tuple(named(v, v.name, note) for v in solution.variables),
        _charts(solution.variables),
        ("變數", "單位", "開始", "結束", "最小", "最大", "估計的誤差"),
        rows,
        solution.notes,
    )


def _given(name: str, settings: OdeSettings) -> Given:
    try:
        return settings.given[name]
    except KeyError:
        raise SettingsError(f"「{name}」沒有數值", fix="填入數字") from None


def _value(name: str, settings: OdeSettings) -> Variable:
    given = _given(name, settings)
    if isinstance(given, Variable):
        return given
    return Variable(name, given.value, given.unit, temperature=given.temperature)


def _charts(variables: Sequence[Variable]) -> tuple[Chart, ...]:
    """單位相同的變數畫在同一張圖。"""
    groups: dict[object, list[Variable]] = {}
    for variable in variables:
        groups.setdefault((variable.unit, variable.temperature), []).append(variable)
    charts = []
    for group in groups.values():
        for first in range(0, len(group), _MOST_TRACES):
            part = group[first : first + _MOST_TRACES]
            title = "、".join(v.name for v in part)
            traces = tuple(Trace(v.name, v.time, v.values) for v in part)
            charts.append(Chart(traces, "時間 (s)", labelled(title, part[0].unit), title=title))
    return tuple(charts)


def _note(rates: Mapping[str, str], parameters: Sequence[str], settings: OdeSettings) -> str:
    """寫在變數的說明，之後才知道是由哪些數值算出來的。"""

    def shown(name: str) -> str:
        value = _value(name, settings)
        return f"{name} = {number(value.values)} {value.unit or ''}".rstrip()

    parts = ["、".join(f"{name}' = {rate}" for name, rate in rates.items())]
    if parameters:
        parts.append("、".join(map(shown, parameters)))
    parts.append("開始時 " + "、".join(map(shown, rates)))
    return "；".join(parts)


# --- 對應的 Python 程式 ---


def program(settings: OdeSettings) -> str:
    """和 ``analyse`` 得到相同變數的程式。"""
    rates = parse_equations(settings.equations)
    parameters = parameters_in(rates)
    used = [_given(name, settings) for name in (*rates, *parameters)]
    if settings.times is not None:
        used.append(settings.times)
    script = Script(None, rates, [one for one in used if isinstance(one, Variable)])

    def value(name: str) -> str:
        given = _given(name, settings)
        return given.name if isinstance(given, Variable) else given.code(name, script)

    def table(names: Sequence[str]) -> str:
        return "{" + ", ".join(f"{name!r}: {value(name)}" for name in names) + "}"

    result = script.temporary("solution")
    script.add(f"{result} = {script.use(solve_ode)}(")
    script.add("    {")
    for name, rate in rates.items():
        script.add(f"        {name!r}: {rate!r},")
    script.add("    },")
    script.add(f"    {table(tuple(rates))},")
    if settings.times is not None:
        script.add(f"    {settings.times.name},")
    else:
        script.add(f"    {(settings.begin, settings.end)!r},")
    if parameters:
        script.add(f"    parameters={table(parameters)},")
    if settings.times is None and settings.step is not None:
        script.add(f"    step={settings.step!r},")
    script.add(f"    accuracy={settings.accuracy!r},")
    script.add(")")
    for name in rates:
        script.add(f"{name} = {result}[{name!r}]")
    script.add(f"print(dict({result}.errors))")
    script.add(f'print(*{result}.notes, sep="\\n")')
    return script.text()
