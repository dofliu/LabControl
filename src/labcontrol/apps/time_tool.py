"""運算工作台的時間整理：取出一段時間、換成固定的間隔，或使用其他變數的時刻。"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass

import numpy as np

from labcontrol.analysis.curves import figure
from labcontrol.analysis.interpolation import Method, resample, select_time
from labcontrol.analysis.sampling import SamplingError, sampling_rate
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.workbench import (
    Chart,
    Outcome,
    Script,
    SettingsError,
    Trace,
    labelled,
    named,
)

_MOST_ELEMENTS = 3  # 每個元素有整理前後兩條線，更多時難以分辨
_MOST_MARKS = 2000  # 更多的資料連成線，否則畫面很慢，點也會互相蓋住


class Kind(enum.Enum):
    SECTION = "取出一段時間"
    EVEN = "換成固定的間隔"
    ALIGN = "使用其他變數的時刻"


_SUFFIX = {Kind.SECTION: "區段", Kind.EVEN: "重取樣", Kind.ALIGN: "重取樣"}


@dataclass(frozen=True, eq=False)
class TimeSettings:
    """``others`` 是以相同方式一起處理的變數。時間的單位都是秒。

    ``start`` 與 ``stop`` 為 None 時到資料的一端。使用 ``like`` 的時刻時，``like`` 也會列入結果，
    因為共同的時段可能比它短，之後才能一起計算。
    """

    kind: Kind = Kind.SECTION
    others: tuple[Variable, ...] = ()
    start: float | None = None
    stop: float | None = None
    from_zero: bool = False
    step: float | None = None
    like: Variable | None = None
    method: Method = Method.LINEAR


def usual_step(variable: Variable) -> float | None:
    """沒有指定間隔時使用的值：一般的間隔，取 6 位有效數字；只有一筆時是 None。"""
    if variable.time is None or len(variable.time) < 2:
        return None
    return float(f"{np.median(np.diff(variable.time)):.6g}")


def analyse(variable: Variable, settings: TimeSettings) -> Outcome:
    given = _given(variable, settings)
    if settings.kind is Kind.SECTION:
        done = select_time(given, settings.start, settings.stop, from_zero=settings.from_zero)
    else:
        done = resample(given, step=settings.step, like=settings.like, method=settings.method)
    results = tuple(
        named(new, f"{old.name}_{_SUFFIX[settings.kind]}", _note(old, settings))
        for old, new in zip(given, done.variables, strict=True)
    )
    charts, omitted = [], []
    for old, new in zip(given, results, strict=True):
        charts.append(_chart(old, new, moved=settings.from_zero))
        if math.prod(old.shape) > _MOST_ELEMENTS and old.values.dtype != np.complex128:
            omitted.append(f"「{old.name}」的圖只畫出前 {_MOST_ELEMENTS} 個元素，結果包含全部")
        elif old.values.dtype == np.complex128:
            omitted.append(f"「{old.name}」是複數，沒有畫出")
    return Outcome(
        results,
        tuple(charts),
        ("變數", "原本的筆數", "筆數", "開始 (s)", "結束 (s)", "間隔 (s)"),
        tuple(_row(old, new) for old, new in zip(given, results, strict=True)),
        (*done.notes, *omitted),
    )


def _given(variable: Variable, settings: TimeSettings) -> tuple[Variable, ...]:
    """要處理的變數，不重複。"""
    given = [variable, *settings.others]
    if settings.kind is Kind.ALIGN:
        if settings.like is None:
            raise SettingsError("沒有其他變數的時刻可以使用", fix="先加入另一個有時間的變數")
        given.append(settings.like)
    return tuple({v.name: v for v in given}.values())


# --- 圖與表格 ---


def _chart(old: Variable, new: Variable, moved: bool) -> Chart:
    """整理前後的曲線。時間重新由 0 開始時橫軸不同，因此只畫出結果。"""
    marks = not moved and len(new.values) <= _MOST_MARKS
    traces = []
    for name, variable in (("結果", new),) if moved else (("原本", old), ("結果", new)):
        points = marks and variable is new
        for curve in figure([variable], limit=_MOST_ELEMENTS).curves:
            # 變數的名稱已經在標題，圖例只列出元素，否則會太長。
            title = name + curve.name.removeprefix(variable.name)
            traces.append(_trace(title, curve.x, curve.y, curve.discrete and not points, points))
    return Chart(tuple(traces), "時間 (s)", labelled(old.name, old.unit), title=old.name)


def _trace(name: str, x: np.ndarray, y: np.ndarray, steps: bool, marks: bool = False) -> Trace:
    """``steps`` 表示保持到下一筆，畫成階梯：布林與列舉在兩筆之間沒有斜線。"""
    y = y.astype(np.float64)
    if steps:
        x, y = np.repeat(x, 2)[1:], np.repeat(y, 2)[:-1]
    return Trace(name, x, y, marks=marks)


def _row(old: Variable, new: Variable) -> tuple[str, ...]:
    time = new.time
    assert time is not None
    try:
        interval = f"{1 / sampling_rate(new):.6g}"
    except SamplingError:
        interval = "—" if len(time) < 2 else "不固定"
    ends = (f"{time[0]:.6g}", f"{time[-1]:.6g}")
    return (new.name, str(len(old.values)), str(len(time)), *ends, interval)


def _note(source: Variable, settings: TimeSettings) -> str:
    """寫在變數的說明，之後才知道是如何算出來的。"""
    parts = [f"由「{source.name}」{settings.kind.value}"]
    if settings.kind is Kind.SECTION:
        start = "最早" if settings.start is None else f"{settings.start:.6g} 秒"
        stop = "最後" if settings.stop is None else f"{settings.stop:.6g} 秒"
        parts.append(f"{start}到{stop}")
        if settings.from_zero:
            parts.append("時間重新由 0 開始")
    elif settings.kind is Kind.EVEN:
        parts.append(f"{settings.step:.6g} 秒")
    elif settings.like is not None:
        parts.append(f"「{settings.like.name}」")
    if settings.kind is not Kind.SECTION:
        discrete = source.values.dtype.kind not in "fc"
        parts.append((Method.PREVIOUS if discrete else settings.method).value)
    return "，".join(parts)


# --- 對應的 Python 程式 ---


def program(variable: Variable, settings: TimeSettings) -> str:
    """和 ``analyse`` 得到相同變數的程式。"""
    given = _given(variable, settings)
    names = [f"{v.name}_{_SUFFIX[settings.kind]}" for v in given]
    script = Script(variable, names, given[1:])
    sources = f"[{', '.join(v.name for v in given)}]"
    if settings.kind is Kind.SECTION:
        limits = {"start": settings.start, "stop": settings.stop}
        options = {key: value for key, value in limits.items() if value is not None}
        if settings.from_zero:
            options["from_zero"] = True
        call = script.call(select_time, sources, **options)
    elif settings.kind is Kind.EVEN:
        call = script.call(resample, sources, step=settings.step, method=settings.method)
    else:
        assert settings.like is not None
        like = f"like={settings.like.name}"
        call = script.call(resample, sources, like, method=settings.method)
    result = script.temporary("result")
    script.add(f"{result} = {call}")
    script.add(f"{', '.join(names)}{',' if len(names) == 1 else ''} = {result}.variables")
    script.add(f'print(*{result}.notes, sep="\\n")')
    return script.text()
