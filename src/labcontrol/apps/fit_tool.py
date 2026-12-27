"""運算工作台的曲線擬合：依設定計算並整理成圖與表格，以及對應的 Python 程式。"""

from __future__ import annotations

import enum
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, fields, replace

import numpy as np

from labcontrol.analysis.expression_fitting import Start, fit_expression
from labcontrol.analysis.fitting import Fit, FitError, Prediction, aligned, fit_polynomial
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
from labcontrol.core.errors import LabControlError
from labcontrol.core.expression import Expression, normalize

_GRID = 401  # 資料點之間另外計算的點數，稀疏的資料才會畫成平滑的曲線
_RESULTS = {"fitted": "擬合", "residual": "殘差"}
# 由讀值換算的結果，名稱以讀值開頭；單一讀值的區間另外包含量測的誤差。
_CONVERTED = {
    "value": "換算",
    "low": "曲線下限",
    "high": "曲線上限",
    "new_low": "單一讀值下限",
    "new_high": "單一讀值上限",
}
_MOST_ROWS = 20  # 表格列出的換算結果；全部的結果在變數中


class Kind(enum.Enum):
    POLYNOMIAL = "多項式"
    EXPRESSION = "自訂的算式"


@dataclass(frozen=True, eq=False)
class FitSettings:
    """``element`` 是 y 的元素；``x`` 與 ``variables`` 中的 None 表示 y 的時間。

    ``variables`` 是算式中的名稱與對應的資料，``starts`` 是各係數的起始值；多項式不使用這些設定。
    ``reading`` 是以擬合的結果換算的讀值，和 x 是同一種量；None 表示不換算。
    """

    kind: Kind = Kind.POLYNOMIAL
    element: tuple[int, ...] = ()
    confidence: float = 0.95
    degree: int = 1
    x: Pick | None = None
    expression: str = ""
    variables: tuple[tuple[str, Pick | None], ...] = ()
    starts: tuple[tuple[str, Start], ...] = ()
    reading: Pick | None = None


def names_in(expression: str) -> tuple[str, ...]:
    """算式中的變數與係數，依出現的順序；算式有錯誤時丟出說明。"""
    names = Expression(expression).names
    found = re.findall(r"[^\W\d]\w*", normalize(expression))
    return tuple(dict.fromkeys(name for name in found if name in names))


def analyse(variable: Variable, settings: FitSettings) -> Outcome:
    y = element(variable, settings.element)
    _check(y, settings)
    if settings.kind is Kind.POLYNOMIAL:
        x = None if settings.x is None else settings.x.value
        fit = fit_polynomial(x, y, settings.degree, confidence=settings.confidence)
        terms: Sequence[Variable | None] = (x,)
    else:
        given = {name: None if p is None else p.value for name, p in settings.variables}
        terms = tuple(given.values())
        try:
            fit = fit_expression(
                y, settings.expression, given, dict(settings.starts), confidence=settings.confidence
            )
        except FitError as error:
            return _without_answer(y, terms, settings, error)
    level = f"{100 * settings.confidence:.6g}%"
    variables = _collected(y, fit, settings, level)
    charts = [_comparison(y, terms, fit, level), _residuals(y, terms, fit)]
    rows, notes = _rows(y, fit), fit.notes
    if settings.reading is not None:
        reading = settings.reading.value
        done = fit.predict(reading)
        variables += _converted(reading, done, fit, _note(y, settings), level)
        charts.append(_conversion(reading, done, fit, labelled(y.name, y.unit), level))
        rows = _converted_rows(reading, done) + rows  # 不必捲動就看得到
        notes += done.notes
        if len(reading.values) > _MOST_ROWS:
            notes += (
                f"表格只列出前 {_MOST_ROWS} 筆換算的結果，"
                f"加入工作區的變數包含全部 {len(reading.values)} 筆",
            )
    return Outcome(
        variables,
        tuple(charts),
        ("項目", "數值", "單位", "標準誤差", f"{level} 下限", f"{level} 上限"),
        rows,
        notes,
    )


def _check(y: Variable, settings: FitSettings) -> None:
    for name, _ in settings.starts:
        if name in _RESULTS.values():
            raise SettingsError(
                f"係數的名稱「{name}」和加入工作區的結果重複", fix="係數改用其他名稱"
            )
    if settings.reading is None:
        return
    if settings.kind is Kind.EXPRESSION and len(settings.variables) != 1:
        raise SettingsError(
            f"算式有 {len(settings.variables)} 個變數，不能只由一個讀值換算",
            fix="換算讀值選擇「不換算」，或在主控台以 predict 依序提供各變數",
        )
    converted = {f"{settings.reading.value.name}_{name}" for name in _CONVERTED.values()}
    for name, _ in settings.starts:
        if f"{y.name}_{name}" in converted:
            raise SettingsError(
                f"係數「{name}」和換算的結果都會命名為「{y.name}_{name}」",
                fix="係數改用其他名稱",
            )


# --- 圖 ---


@dataclass(frozen=True, eq=False)
class _Axis:
    """橫軸。只有一個變數時使用它；多個變數時使用時間，沒有時間則是第幾筆。"""

    label: str
    values: np.ndarray
    term: Variable | None  # 只有一個變數時，用來計算資料點之間的曲線


def _axis(y: Variable, terms: Sequence[Variable | None]) -> _Axis:
    given = [Variable("時間", y.time, "s") if term is None else term for term in terms]
    if len(given) == 1:
        term = given[0]
        return _Axis(labelled(term.name, term.unit), term.values, term)
    return _Axis(*reading_axis(y), None)


def _dense(axis: _Axis) -> np.ndarray:
    """曲線的橫座標：包含每個資料點，算式變化很快時才不會漏掉。"""
    x = axis.values
    return np.unique(np.concatenate([x, np.linspace(x.min(), x.max(), _GRID)]))


def _points(name: str, axis: _Axis, values: np.ndarray) -> Trace:
    order = np.argsort(axis.values, kind="stable")
    marks = len(values) <= MOST_MARKS
    return Trace(name, axis.values[order], values[order], marks=marks)


def _comparison(y: Variable, terms: Sequence[Variable | None], fit: Fit, level: str) -> Chart:
    axis = _axis(y, terms)
    traces = [_points("資料", axis, y.values)]
    if axis.term is None:
        traces.append(replace(_points("擬合", axis, fit.fitted.values), marks=False))
    else:
        x = _dense(axis)
        try:
            curve = fit.predict(replace(axis.term, values=x, time=None))
        except FitError:  # 資料點之間可能有不能計算的位置，例如除以 0
            x = np.unique(axis.values)
            curve = fit.predict(replace(axis.term, values=x, time=None))
        traces.append(Trace("擬合", x, curve.value.values, layer=2))
        if fit.freedom:
            layer = -1 if traces[0].marks else 1  # 資料連成線時占滿一整片，區間要畫在前面
            traces += [
                Trace(f"曲線的 {level} 區間", x, curve.low.values, layer=layer),
                Trace("", x, curve.high.values, joined=True, layer=layer),
                Trace(f"單一讀值的 {level} 區間", x, curve.new_low.values, layer=layer),
                Trace("", x, curve.new_high.values, joined=True, layer=layer),
            ]
    return Chart(tuple(traces), axis.label, labelled(y.name, y.unit), title="資料與擬合")


def _residuals(y: Variable, terms: Sequence[Variable | None], fit: Fit) -> Chart:
    axis = _axis(y, terms)
    ends = np.array([axis.values.min(), axis.values.max()])
    residual = fit.residual
    return Chart(
        (_points("殘差", axis, residual.values), Trace("0", ends, np.zeros(2))),
        axis.label,
        labelled("資料 − 擬合", residual.unit),
        title="殘差",
    )


def _conversion(reading: Variable, done: Prediction, fit: Fit, y_label: str, level: str) -> Chart:
    """各讀值換算的結果與區間。沒有時間的讀值彼此沒有先後，因此只畫點。"""
    label, at = reading_axis(reading)
    marks = len(at) == 1 or (reading.time is None and len(at) <= MOST_MARKS)

    def trace(name: str, variable: Variable, joined: bool = False, layer: int = 0) -> Trace:
        return Trace(name, at, variable.values, marks=marks, joined=joined, layer=layer)

    traces = [trace("換算", done.value, layer=1)]
    if fit.freedom:
        traces += [
            trace(f"曲線的 {level} 區間", done.low),
            trace("", done.high, joined=True),
            trace(f"單一讀值的 {level} 區間", done.new_low),
            trace("", done.new_high, joined=True),
        ]
    return Chart(tuple(traces), label, y_label, title="換算的結果")


def _without_answer(
    y: Variable, terms: Sequence[Variable | None], settings: FitSettings, error: FitError
) -> Outcome:
    """沒有收斂時畫出資料與起始值的曲線，使用者才知道要往哪裡修改。"""
    try:
        axis = _axis(y, terms)
        aligned([*(term for term in terms if term is not None), y])
        x = axis.values if axis.term is None else _dense(axis)
        inputs = {name: one.value for name, one in settings.starts}
        for (name, _), term in zip(settings.variables, terms, strict=True):
            inputs[name] = x if axis.term is not None else (y.time if term is None else term.values)
        curve = np.broadcast_to(Expression(settings.expression).array(inputs), x.shape)
    except (LabControlError, KeyError):  # 資料或設定本身有問題，畫不出圖
        raise error from None
    traces = (_points("資料", axis, y.values), Trace("以起始值計算", x, curve))
    return Outcome(
        (),
        (Chart(traces, axis.label, labelled(y.name, y.unit), title="資料與起始值"),),
        (),
        (),
        problem=str(error),
    )


# --- 表格與變數 ---


def _rows(y: Variable, fit: Fit) -> tuple[tuple[str, ...], ...]:
    rows = [
        (
            name,
            number(c.value.values),
            c.value.unit or "",
            number(c.standard_error),
            number(c.low),
            number(c.high),
        )
        for name, c in fit.coefficients.items()
    ]
    rows += [
        ("殘差的標準差", number(fit.residual_std), fit.residual.unit or "", "", "", ""),
        ("R²", number(fit.r_squared), "", "", "", ""),
        ("調整後的 R²", number(fit.adjusted_r_squared), "", "", "", ""),
        ("資料筆數", str(len(y.values)), "", "", "", ""),
        ("自由度", str(fit.freedom), "", "", "", ""),
    ]
    return tuple(rows)


def _collected(y: Variable, fit: Fit, settings: FitSettings, level: str) -> tuple[Variable, ...]:
    note = _note(y, settings)
    results = [
        named(getattr(fit, field), f"{y.name}_{name}", note) for field, name in _RESULTS.items()
    ]
    for name, c in fit.coefficients.items():
        interval = "沒有信賴區間"
        if not math.isnan(c.standard_error):
            interval = f"{level} 區間 {number(c.low)} 到 {number(c.high)}"
        results.append(named(c.value, f"{y.name}_{name}", f"{note}，{interval}"))
    return tuple(results)


def _converted_rows(reading: Variable, done: Prediction) -> tuple[tuple[str, ...], ...]:
    """單一讀值的區間；沒有誤差的估計時是「—」。"""
    unit = labelled("", reading.unit)
    columns = (reading.values, done.value.values, done.new_low.values, done.new_high.values)
    return tuple(
        (f"讀值 {number(at)}{unit}", number(value), done.value.unit or "", "", number(a), number(b))
        for at, value, a, b in zip(*(c[:_MOST_ROWS] for c in columns), strict=True)
    )


def _converted(
    reading: Variable, done: Prediction, fit: Fit, note: str, level: str
) -> tuple[Variable, ...]:
    note = f"由「{reading.name}」換算，{note}"
    return tuple(
        named(
            getattr(done, field),
            f"{reading.name}_{name}",
            note if field == "value" else f"{note}，{level} 區間",
        )
        for field, name in _converted_fields(fit.freedom)
    )


def _converted_fields(freedom: int) -> tuple[tuple[str, str], ...]:
    """沒有自由度時不能估計誤差，因此只有換算的結果。"""
    return tuple(_CONVERTED.items()) if freedom else (("value", _CONVERTED["value"]),)


def _note(y: Variable, settings: FitSettings) -> str:
    """寫在變數的說明，之後才知道是如何算出來的。"""

    def source(pick: Pick | None) -> str:
        return "時間" if pick is None else f"「{pick.value.name}」"

    if settings.kind is Kind.POLYNOMIAL:
        what = [f"{settings.degree} 次多項式", f"x 是{source(settings.x)}"]
    else:
        what = [settings.expression.strip()]
        what += [f"{name} 是{source(pick)}" for name, pick in settings.variables]
    return "，".join([f"由「{y.name}」擬合", *what])


# --- 對應的 Python 程式 ---


def program(variable: Variable, settings: FitSettings) -> str:
    """和 ``analyse`` 得到相同變數的程式。"""
    base = element(variable, settings.element).name
    polynomial = settings.kind is Kind.POLYNOMIAL
    if polynomial:
        picks = [settings.x]
        coefficients = [f"c{k}" for k in range(settings.degree + 1)]
    else:
        picks = [pick for _, pick in settings.variables]
        coefficients = [name for name, _ in settings.starts]
    names = {name: f"{base}_{name}" for name in (*_RESULTS.values(), *coefficients)}
    converted = {}
    if settings.reading is not None:
        freedom = len(variable.values) - len(coefficients)
        start = settings.reading.value.name
        converted = {field: f"{start}_{name}" for field, name in _converted_fields(freedom)}
    others = [p.variable for p in (*picks, settings.reading) if p is not None]
    script = Script(variable, [*names.values(), *converted.values()], others)
    y = script.element(settings.element)
    given = ["None" if p is None else script.element(p.index, p.variable) for p in picks]
    if settings.reading is not None:
        reading = script.element(settings.reading.index, settings.reading.variable)
    fit = script.temporary("fit")
    level = {"confidence": settings.confidence}
    if polynomial:
        call = script.call(fit_polynomial, given[0], y, str(settings.degree), **level)
        script.add(f"{fit} = {call}")
    else:
        used = (f"{n!r}: {text}" for (n, _), text in zip(settings.variables, given, strict=True))
        script.add(f"{fit} = {script.use(fit_expression)}(")
        script.add(f"    {y},")
        script.add(f"    {settings.expression.strip()!r},")
        script.add(f"    {{{', '.join(used)}}},")
        script.add("    {")
        for name, start in settings.starts:
            script.add(f"        {name!r}: {_start_code(script, start)},")
        script.add("    },")
        script.add(f"    confidence={settings.confidence!r},")
        script.add(")")
    for field, name in _RESULTS.items():
        script.add(f"{names[name]} = {fit}.{field}")
    for name in coefficients:
        script.add(f"{names[name]} = {fit}[{name!r}].value")
    name, c = script.temporary("name"), script.temporary("c")
    script.add(f"for {name}, {c} in {fit}.coefficients.items():")
    script.add(f'    print({name}, {c}.value.values, {c}.value.unit, "區間", {c}.low, {c}.high)')
    script.add(f'print("殘差的標準差", {fit}.residual_std, "R²", {fit}.r_squared)')
    script.add(f'print(*{fit}.notes, sep="\\n")')
    if settings.reading is not None:
        done = script.temporary("converted")
        script.add(f"{done} = {fit}.predict({reading})")
        for field, name in converted.items():
            script.add(f"{name} = {done}.{field}")
        script.add(f"print({done}.value.values, {done}.value.unit)")
        script.add(f'print(*{done}.notes, sep="\\n")')
    return script.text()


def _start_code(script: Script, start: Start) -> str:
    """只寫出和預設不同的項目；無限大不能直接寫成程式。"""
    given = {
        field.name: getattr(start, field.name)
        for field in fields(Start)
        if field.name != "value" and getattr(start, field.name) != field.default
    }
    return script.call(Start, repr(start.value), **given)
