"""運算工作台的最佳化：解讀目標與限制條件，計算並整理成圖與表格，以及對應的 Python 程式。"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from labcontrol.analysis.optimization import Optimum, Range, optimize, split_constraint
from labcontrol.analysis.workspace import Variable, usable_name
from labcontrol.apps.ode_tool import Entered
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
from labcontrol.core.expression import normalize

_GOAL = "目標"

type Term = Range | Entered | Variable  # 要調整的範圍、固定的值，或工作區中的純量


@dataclass(frozen=True, eq=False)
class OptimizeSettings:
    """``constraints`` 每行一個限制條件；``terms`` 是算式中每個名稱的範圍或固定的值。

    ``unit`` 是目標要使用的單位，None 表示 SI 的數值。
    """

    goal: str
    terms: Mapping[str, Term]
    constraints: str = ""
    maximize: bool = False
    unit: str | None = None


# --- 算式 ---


def parse_constraints(text: str) -> tuple[str, ...]:
    """每行一個限制條件，空白的行略過。有錯誤時指出是第幾行。"""
    found = []
    for line, content in enumerate(text.split("\n"), 1):
        if not content.strip():
            continue
        try:
            left, _, right = split_constraint(content.strip())
            for side in (left, right):
                names_in(side)
        except LabControlError as error:
            raise SettingsError(f"第 {line} 行：{error.reason}", fix=error.fix) from None
        found.append(content.strip())
    return tuple(found)


def names_used(goal: str, constraints: str) -> tuple[str, ...]:
    """算式中需要範圍或數值的名稱，依出現的順序；算式有錯誤時丟出說明。"""
    if not goal.strip():
        raise SettingsError("還沒有輸入目標", fix="填入要最小或最大的算式，例如 2 * (a + b)")
    if re.search("[=<>≤≥]", normalize(goal)):
        raise SettingsError(
            "目標含有等號或比較符號", fix="目標只寫算式，不寫等號；條件填在「限制條件」"
        )
    found = list(names_in(goal))
    for one in parse_constraints(constraints):
        left, _, right = split_constraint(one)
        found += [*names_in(left), *names_in(right)]
    return tuple(dict.fromkeys(found))


# --- 計算 ---


def analyse(settings: OptimizeSettings) -> Outcome:
    names, constraints, ranges, fixed = _parts(settings)
    best = optimize(
        settings.goal,
        ranges,
        constraints=constraints,
        parameters={name: _value(name, one) for name, one in fixed.items()},
        maximize=settings.maximize,
        unit=settings.unit,
    )
    note = _note(settings, constraints, ranges, fixed)
    return Outcome(
        (
            *(named(v, v.name, note) for v in best.variables),
            named(best.value, _goal_name(names), note),
        ),
        tuple(_chart(best, v) for v in best.variables),
        ("項目", "數值", "單位", "說明"),
        _rows(settings, constraints, best, ranges),
        best.notes,
    )


def _parts(
    settings: OptimizeSettings,
) -> tuple[tuple[str, ...], tuple[str, ...], dict[str, Range], dict[str, Entered | Variable]]:
    """算式中的名稱、限制條件、要調整的範圍與固定的值。"""
    names = names_used(settings.goal, settings.constraints)
    missing = [name for name in names if name not in settings.terms]
    if missing:
        raise SettingsError(f"「{'、'.join(missing)}」沒有數值", fix="填入範圍或固定的值")
    terms = {name: settings.terms[name] for name in names}
    ranges = {name: one for name, one in terms.items() if isinstance(one, Range)}
    fixed = {name: one for name, one in terms.items() if not isinstance(one, Range)}
    return names, parse_constraints(settings.constraints), ranges, fixed


def _goal_name(names: tuple[str, ...]) -> str:
    return usable_name(_GOAL, names)


def _value(name: str, one: Entered | Variable) -> Variable:
    if isinstance(one, Variable):
        return one
    return Variable(name, one.value, one.unit, temperature=one.temperature)


def _rows(
    settings: OptimizeSettings,
    constraints: tuple[str, ...],
    best: Optimum,
    ranges: Mapping[str, Range],
) -> tuple[tuple[str, ...], ...]:
    units = [one.unit for one in settings.terms.values()]
    raw = settings.unit is None and any(unit is not None for unit in units)
    kind = "最大" if settings.maximize else "最小"
    rows = [
        (
            f"{_GOAL}（{kind}）",
            number(best.value.values),
            settings.unit or "",
            "沒有指定單位，是 SI 的數值" if raw else "",
        )
    ]
    for v in best.variables:
        one = ranges[v.name]
        place = {one.low: "停在下限", one.high: "停在上限"}.get(float(v.values), "")
        rows.append((v.name, number(v.values), v.unit or "", place))
    for text, sides in zip(constraints, best.sides, strict=True):
        left, sign, right = split_constraint(text)
        if sign in ("=", "=="):
            state = "相等"
        else:
            tight = f"{left}{sign}{right}" in best.active
            state = "剛好達到界線" if tight else "還有餘裕"
        # 兩邊可能是不同單位的量組成的算式，因此只列出 SI 的數值。
        rows.append((text, f"{number(sides[0])} {sign} {number(sides[1])}", "SI", state))
    return tuple(rows)


def _chart(best: Optimum, variable: Variable) -> Chart:
    """只改變這個參數時的目標；違反限制條件的部分使用另一種顏色。"""
    name = variable.name
    line = best.along(name)
    # 交界的一段兩邊都畫，線才不會中斷。
    broken = ~line.met
    beside = broken.copy()
    beside[1:] |= broken[:-1]
    beside[:-1] |= broken[1:]
    at = np.atleast_1d(variable.values)
    if best.sides:
        traces = [
            Trace("符合限制條件", line.at, np.where(line.met, line.goal, np.nan)),
            Trace("違反限制條件", line.at, np.where(beside, line.goal, np.nan)),
        ]
    else:
        traces = [Trace(_GOAL, line.at, line.goal)]
    traces.append(Trace("最佳", at, np.atleast_1d(best.value.values), marks=True, layer=1))
    size = np.append(line.goal, best.value.values)
    size = size[np.isfinite(size)]
    return Chart(
        tuple(traces),
        labelled(name, variable.unit) + "，其他參數固定在最佳值",
        labelled(_GOAL, best.value.unit),
        logarithmic=False if (size > 0).all() else None,
        title=name,
        log_x=line.logarithmic and bool(line.at[0] > 0),
    )


def _note(
    settings: OptimizeSettings,
    constraints: tuple[str, ...],
    ranges: Mapping[str, Range],
    fixed: Mapping[str, Entered | Variable],
) -> str:
    """寫在變數的說明，之後才知道是由哪些條件算出來的。"""

    def shown(name: str) -> str:
        one = _value(name, fixed[name])
        return f"{name} = {number(one.values)} {one.unit or ''}".rstrip()

    parts = [f"使 {settings.goal.strip()} {'最大' if settings.maximize else '最小'}"]
    if constraints:
        parts.append("限制條件 " + "、".join(constraints))
    parts.append(
        "範圍 "
        + "、".join(
            f"{name} = {number(one.low)} 到 {number(one.high)} {one.unit or ''}".rstrip()
            for name, one in ranges.items()
        )
    )
    if fixed:
        parts.append("、".join(map(shown, fixed)))
    return "；".join(parts)


# --- 對應的 Python 程式 ---


def program(settings: OptimizeSettings) -> str:
    """和 ``analyse`` 得到相同變數的程式。"""
    names, constraints, ranges, fixed = _parts(settings)
    goal = _goal_name(names)
    given = [one for one in fixed.values() if isinstance(one, Variable)]
    script = Script(None, (*names, goal), given)
    result = script.temporary("best")
    script.add(f"{result} = {script.use(optimize)}(")
    script.add(f"    {settings.goal.strip()!r},")
    script.add("    {")
    for name, one in ranges.items():
        options = "" if one.unit is None else f", {one.unit!r}"
        if one.temperature is not None:
            options += f", {script.literal(one.temperature)}"
        script.add(f"        {name!r}: {script.use(Range)}({one.low!r}, {one.high!r}{options}),")
    script.add("    },")
    if constraints:
        script.add("    constraints=[")
        for text in constraints:
            script.add(f"        {text!r},")
        script.add("    ],")
    if fixed:
        script.add("    parameters={")
        for name, one in fixed.items():
            value = one.name if isinstance(one, Variable) else one.code(name, script)
            script.add(f"        {name!r}: {value},")
        script.add("    },")
    if settings.maximize:
        script.add("    maximize=True,")
    if settings.unit is not None:
        script.add(f"    unit={settings.unit!r},")
    script.add(")")
    for name in ranges:
        script.add(f"{name} = {result}[{name!r}]")
    script.add(f"{goal} = {result}.value")
    script.add(f"print({goal}.values, {goal}.unit or '')")
    script.add(f'print(*{result}.active, *{result}.notes, sep="\\n")')
    return script.text()
