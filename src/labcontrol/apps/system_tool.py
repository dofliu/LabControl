"""以轉移函數、零點與極點或狀態空間輸入線性系統，並整理成表格、極零點圖與對應的程式。不依賴 Qt。"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.systems import (
    Form,
    LinearSystem,
    LinearSystemError,
    Stability,
    from_parts,
    state_space,
    transfer_function,
    zero_pole_gain,
)
from labcontrol.apps.entry import parse_values
from labcontrol.apps.workbench import Chart, Outcome, Script, SettingsError, Trace, tidy_period
from labcontrol.core.errors import LabControlError

TITLES = ("項目", "數值", "自然頻率 (rad/s)", "阻尼比", "時間常數 (s)", "說明")
_MOST_GAINS = 30  # 輸入與輸出更多時不逐一列出穩態增益


@dataclass(frozen=True)
class SystemSettings:
    """對話框中填寫的內容。只使用和 ``form`` 有關的文字，``sample_time`` 空白表示連續。"""

    name: str = "G"
    form: Form = Form.POLYNOMIALS
    numerator: str = ""
    denominator: str = ""
    zeros: str = ""
    poles: str = ""
    gain: str = "1"
    a: str = ""
    b: str = ""
    c: str = ""
    d: str = "0"
    discrete: bool = False
    sample_time: str = ""
    note: str = ""


def settings_of(item: NamedSystem) -> SystemSettings:
    """修改既有的系統時，欄位一開始的內容；數字不損失精確度。"""
    system = item.system
    result = SystemSettings(
        item.name,
        system.form,
        discrete=not system.continuous,
        sample_time="" if system.sample_time is None else digits(system.sample_time),
        note=item.note,
    )
    if system.form is Form.POLYNOMIALS:
        return replace(
            result, numerator=_line(system.numerator), denominator=_line(system.denominator)
        )
    if system.form is Form.ROOTS:
        zeros, poles, gain = system.as_roots()
        return replace(result, zeros=_line(zeros), poles=_line(poles), gain=digits(gain))
    texts = {name: "\n".join(map(_line, getattr(system, name))) for name in "abcd"}
    return replace(result, **texts)


def same_content(one: SystemSettings, other: SystemSettings) -> bool:
    """除了名稱與說明以外是否相同。"""
    return replace(one, name="", note="") == replace(other, name="", note="")


def _line(values: np.ndarray) -> str:
    return "  ".join(digits(value) for value in values)


def digits(value: complex) -> str:
    """最短而且能還原成相同數值的文字，不含空白。"""
    if isinstance(value, (complex, np.complexfloating)):
        if value.imag:
            imaginary = digits(value.imag)
            sign = "" if imaginary.startswith("-") else "+"
            return f"{digits(value.real)}{sign}{imaginary}j"
        value = value.real
    return repr(float(value)).removesuffix(".0")


# --- 建立 ---


def _parts(settings: SystemSettings) -> tuple[Callable[..., LinearSystem], list[Any], float | None]:
    """建立系統的函式、引數與取樣週期。"""
    period = None
    if settings.discrete:
        period = _single("取樣週期", settings.sample_time, "填入以秒為單位的數字，例如 0.01")
    if settings.form is Form.POLYNOMIALS:
        row = (_row("分子", settings.numerator), _row("分母", settings.denominator))
        return transfer_function, list(row), period
    if settings.form is Form.ROOTS:
        zeros, poles = _row("零點", settings.zeros, True), _row("極點", settings.poles, True)
        gain = _single("倍率", settings.gain, "填入最高次係數的比值，例如 1")
        return zero_pole_gain, [zeros, poles, gain], period
    blank = not any(getattr(settings, name).strip() for name in "abc")
    d = _values("D", settings.d, True) if settings.d.strip() else np.zeros((1, 1))
    if blank and (d.any() or d.size > 1):  # 只有倍率，沒有狀態；只填一個 0 是還沒有填寫
        if d.dtype.kind == "c":
            raise SettingsError("D 不是實數", fix="填入實數")
        return _only_gain, [d.tolist()], period
    matrices = [_values(name.upper(), getattr(settings, name), True).tolist() for name in "abc"]
    # 只填一個 0 表示沒有直接饋通，不論有幾個輸入與輸出。
    return state_space, [*matrices, 0.0 if not d.any() and d.size == 1 else d.tolist()], period


def _only_gain(d: list[list[float]], sample_time: float | None = None) -> LinearSystem:
    rows, columns = np.shape(d)
    a, b, c = np.zeros((0, 0)), np.zeros((0, columns)), np.zeros((rows, 0))
    return from_parts({"a": a, "b": b, "c": c, "d": np.array(d, float)}, sample_time)


def _values(name: str, text: str, matrix: bool = False) -> np.ndarray:
    if not text.strip():
        raise SettingsError(f"還沒有填寫{name}", fix="填入數字，以空白或逗號分隔")
    try:
        return parse_values(text, matrix=matrix)
    except LabControlError as error:
        raise SettingsError(f"{name}：{error.reason}", fix=error.fix) from error


def _row(name: str, text: str, optional: bool = False) -> list[Any]:
    if optional and not text.strip():
        return []
    return np.atleast_1d(_values(name, text)).tolist()


def _single(name: str, text: str, fix: str) -> float:
    if not text.strip():
        raise SettingsError(f"還沒有填寫{name}", fix=fix)
    value = _values(name, text)
    if value.ndim or value.dtype.kind == "c":
        raise SettingsError(f"{name}不是一個實數", fix=fix)
    return float(value)


def build(settings: SystemSettings) -> LinearSystem:
    function, arguments, period = _parts(settings)
    return function(*arguments, sample_time=period)


# --- 結果 ---


def analyse(settings: SystemSettings, known: LinearSystem | None = None) -> Outcome:
    """``known`` 是內容沒有改變時原本的系統，直接沿用。"""
    system = build(settings) if known is None else known
    item = NamedSystem(settings.name.strip(), system, settings.note.strip())
    return replace(summary(system), variables=(item,))


def summary(system: LinearSystem) -> Outcome:
    """極點、零點、穩定性與穩態增益；沒有可以加入工作區的變數。"""
    notes = list(system.notes)
    rows = [("整個系統", "", "", "", "", system.stability.value)]
    rows += _gain_rows(system, notes)
    for mode in system.modes:
        if mode.pole.imag < 0:
            continue
        name = "極點" if mode.count == 1 else f"極點（重複 {mode.count} 次）"
        growing = mode.stability is Stability.UNSTABLE
        rows.append(
            (
                name,
                pair_text(mode.pole),
                _shown(mode.frequency),
                _shown(mode.damping),
                "—" if growing else _shown(mode.time_constant),
                mode.stability.value,
            )
        )
    rows += [("零點", pair_text(z), "", "", "", "") for z in system.zeros if z.imag >= 0]
    return Outcome((), _charts(system), TITLES, tuple(rows), tuple(notes))


def _gain_rows(system: LinearSystem, notes: list[str]) -> list[tuple[str, ...]]:
    if system.d.size > _MOST_GAINS:
        notes.append(f"輸入與輸出共有 {system.d.size} 組，沒有逐一列出穩態增益")
        return []
    try:
        gain = system.steady_gain
    except LinearSystemError as error:
        notes.append(f"不能計算穩態增益：{error.reason}")
        return []
    # 輸出不會停在這個值，仍列出它，因為回授後的計算會用到。
    remark = "不穩定，輸出不會停在這個值" if system.stability is Stability.UNSTABLE else ""
    rows = []
    for i, j in np.ndindex(gain.shape):
        which = "" if gain.size == 1 else f"輸入 {j + 1} 到輸出 {i + 1}"
        text = "；".join(part for part in (which, remark) if part)
        rows.append(("穩態增益", _shown(gain[i, j]), "", "", "", text))
    return rows


def _shown(value: float) -> str:
    if math.isnan(value):
        return "—"
    if math.isinf(value):
        return "∞" if value > 0 else "-∞"
    return f"{float(value) + 0.0:.6g}"


def pair_text(value: complex) -> str:
    """共軛的一對寫成一項，例如 ``-1 ± 2j``。"""
    if not value.imag:
        return _shown(value.real)
    real = f"{_shown(value.real)} " if value.real else ""
    return f"{real}± {_shown(abs(value.imag))}j"


def _charts(system: LinearSystem) -> tuple[Chart, ...]:
    if not len(system.poles) and not len(system.zeros):
        return ()
    traces = []
    if len(system.poles):
        traces.append(marks("極點", system.poles, cross=True))
    if len(system.zeros):
        traces.append(marks("零點", system.zeros))
    points = np.concatenate([system.poles, system.zeros])
    return (plane_chart(traces, points, system.continuous, "極零點圖"),)


def plane_chart(traces: list[Trace], points: np.ndarray, continuous: bool, title: str) -> Chart:
    """在 s 平面或 z 平面加上穩定的界線；``points`` 是圖中全部的點，決定虛軸的長度。"""
    if continuous:
        tall = max(1.0, *(1.2 * np.abs(points.imag)))
        bounds = [Trace("穩定的界線（虛軸）", np.zeros(2), np.array([-tall, tall]))]
    else:
        x = np.cos(np.linspace(np.pi, 0, 201))
        y = np.sqrt(np.maximum(0.0, 1 - x**2))
        bounds = [Trace("穩定的界線（單位圓）", x, y), Trace("", x, -y, joined=True)]
    unit = " (rad/s)" if continuous else ""
    return Chart((*traces, *bounds), f"實部{unit}", f"虛部{unit}", title=title)


def marks(name: str, points: np.ndarray, cross: bool = False) -> Trace:
    """``poles`` 與 ``zeros`` 已經依實部排序，符合 ``Trace`` 的規定。"""
    return Trace(name, points.real, points.imag, marks=True, layer=1, cross=cross)


# --- 加入方塊圖 ---


def block_of(item: NamedSystem) -> tuple[str, dict[str, Any]]:
    """行為相同的模組：類型代號與參數，初始狀態是 0。

    有多項式的係數時使用轉移函數，之後才看得懂也能修改；其餘使用狀態空間，狀態的順序不變。
    """
    system = item.system
    params: dict[str, Any]
    if system.numerator is None and system.order:
        kind, params = "state_space", {name: getattr(system, name) for name in "abcd"}
    elif system.d.shape == (1, 1):
        kind = "transfer_function"
        numerator, denominator = system.as_transfer_function()
        params = {"numerator": numerator, "denominator": denominator}
    else:
        raise SettingsError(
            f"系統「{item.name}」只有倍率，而且有 {system.inputs} 個輸入、{system.outputs} 個輸出，"
            "沒有對應的模組",
            fix="在方塊圖以「分解」、「增益」、「加減」與「合併」模組組成",
        )
    if system.sample_time is None:
        return f"labcontrol.continuous.{kind}", params
    return f"labcontrol.discrete.{kind}", params | {"period": tidy_period(system.sample_time)}


# --- 對應的 Python 程式 ---


def program(settings: SystemSettings) -> str:
    """和 ``analyse`` 得到相同系統的程式。"""
    function, arguments, period = _parts(settings)
    name = NamedSystem(settings.name.strip(), transfer_function([1], [1])).name
    script = Script(None, (name,))
    options = {} if period is None else {"sample_time": period}
    if function is _only_gain:
        zeros, system = script.use(np.zeros), script.use(from_parts)
        rows, columns = np.shape(arguments[0])
        script.add(f"{name} = {system}({{  # 只有倍率，沒有狀態")
        script.add(f'    "a": {zeros}((0, 0)),')
        script.add(f'    "b": {zeros}((0, {columns})),')
        script.add(f'    "c": {zeros}(({rows}, 0)),')
        script.add(f'    "d": {script.use(np.array)}({arguments[0]!r}, float),')
        script.add("}" if period is None else f"}}, {period!r}")
        script.add(")")
    elif settings.form is Form.MATRICES:  # 一個矩陣一行，才看得清楚
        script.add(f"{name} = {script.use(function)}(")
        for label, value in zip("abcd", arguments, strict=True):
            script.add(f"    {label}={value!r},")
        if period is not None:
            script.add(f"    sample_time={period!r},")
        script.add(")")
    else:
        script.add(f"{name} = {script.call(function, *map(repr, arguments), **options)}")
    script.add(f'print("穩定性", {name}.stability.value)')
    script.add(f'print("穩態增益", {name}.steady_gain)')
    script.add(f'print("極點", {name}.poles)')
    script.add(f'print("零點", {name}.zeros)')
    script.add(f'print(*{name}.notes, sep="\\n")')
    return script.text()
