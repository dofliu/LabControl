"""運算工作台的誤差比對：對齊模擬與量測的時間，整理誤差的圖與表格，以及對應的 Python 程式。"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Any

import numpy as np

from labcontrol.analysis.comparison import Comparison, compare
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
    value_row,
)

# 加入工作區的結果。
_RESULTS = (
    "simulated",
    "error",
    "delay",
    "rmse",
    "largest",
    "mean",
    "deviation",
    "steady",
)


class Alignment(enum.Enum):
    NONE = "不調整"
    GIVEN = "指定延遲"
    SEARCH = "尋找延遲"


@dataclass(frozen=True, eq=False)
class CompareSettings:
    """量測是主要的變數，``element`` 是它的元素。時間的單位都是秒，以量測的時間為準。"""

    simulated: Pick | None = None
    element: tuple[int, ...] = ()
    uncertainty: Pick | None = None
    alignment: Alignment = Alignment.NONE
    delay: float = 0.0
    low: float = 0.0
    high: float = 0.0
    at_rest: bool = False
    start: float | None = None
    stop: float | None = None
    steady: float | None = None

    @property
    def options(self) -> dict[str, Any]:
        """``compare`` 的選項；和預設相同的不列出，程式才容易閱讀。"""
        given: dict[str, Any] = {}
        if self.alignment is Alignment.GIVEN:
            given["delay"] = self.delay
        elif self.alignment is Alignment.SEARCH:
            given["delay"] = (self.low, self.high)
        limits = {"start": self.start, "stop": self.stop, "steady": self.steady}
        given |= {key: value for key, value in limits.items() if value is not None}
        if self.at_rest:
            given["at_rest"] = True
        return given


def usual_reach(measured: Variable, simulated: Variable) -> float:
    """沒有填入範圍時尋找的最大延遲：兩者較短的時間的 10%，取 2 位有效數字。"""
    spans = [float(np.ptp(v.time)) for v in (measured, simulated) if v.time is not None]
    return float(f"{min(spans) / 10:.2g}")


def analyse(measured: Variable, settings: CompareSettings) -> Outcome:
    simulated = _simulated(settings).value
    limits = None if settings.uncertainty is None else settings.uncertainty.value
    source = element(measured, settings.element)
    found = compare(simulated, source, uncertainty=limits, **settings.options)
    note = _note(source, simulated, settings)
    results = (getattr(found, field) for field in _RESULTS)
    return Outcome(
        tuple(named(variable, variable.name, note) for variable in results),
        (_overlay(found, simulated.matched(source)), _errors(found)),
        ("項目", "數值", "單位"),
        _rows(found),
        found.notes,
    )


def _simulated(settings: CompareSettings) -> Pick:
    if settings.simulated is None:
        raise SettingsError(
            "沒有另一個變數可以比對", fix="先取得模擬結果，並匯入量測資料或使用影片量測"
        )
    return settings.simulated


def _rows(found: Comparison) -> tuple[tuple[str, str, str], ...]:
    rows = [
        value_row("延遲（量測較晚）", found.delay),
        value_row("RMSE", found.rmse),
        value_row(f"最大誤差（在 {found.largest_time:.6g} 秒）", found.largest),
        value_row(f"穩態誤差（{found.steady_start:.6g} 秒以後的平均）", found.steady),
        value_row("平均誤差（固定的偏移）", found.mean),
        value_row("誤差標準差（扣除平均後）", found.deviation),
    ]
    if found.relative is not None:
        rows.append(("RMSE 占量測變化範圍", number(100 * found.relative), "%"))
    if found.within is not None:
        rows.append(("在量測誤差範圍內的比例", number(100 * found.within), "%"))
    rows.append(("比對的筆數", str(len(found.error.values)), "筆"))
    if found.searched is not None:
        rows.append(
            ("求延遲使用的時段", f"{found.searched[0]:.6g} 到 {found.searched[1]:.6g}", "s")
        )
    return tuple(rows)


def _overlay(found: Comparison, original: Variable) -> Chart:
    measured, model = found.measured, found.simulated
    assert measured.time is not None and model.time is not None and original.time is not None
    few = len(measured.values) <= MOST_MARKS
    traces = [
        Trace("量測", measured.time, measured.values, marks=few),
        Trace("模擬", model.time, model.values, layer=2),
    ]
    if found.delay.values != 0:
        # 只畫出附近的時段，否則起點不同時，比對的部分會縮得很小。
        reach = abs(float(found.delay.values))
        near = (original.time >= measured.time[0] - reach) & (
            original.time <= measured.time[-1] + reach
        )
        if near.any():
            traces.append(
                Trace("對齊前的模擬", original.time[near], original.values[near], layer=1)
            )
    label = labelled(measured.name, measured.unit)
    return Chart(tuple(traces), "量測的時間 (s)", label, title="量測與模擬")


def _errors(found: Comparison) -> Chart:
    error, limits = found.error, found.uncertainty
    assert error.time is not None
    traces = [Trace("模擬減量測", error.time, error.values, layer=1)]
    if limits is not None:
        traces += [
            Trace("量測誤差的範圍", error.time, -limits.values),
            Trace("", error.time, limits.values, joined=True),
        ]
    return Chart(tuple(traces), "量測的時間 (s)", labelled("誤差", error.unit), title="誤差")


def _note(source: Variable, simulated: Variable, settings: CompareSettings) -> str:
    """寫在變數的說明，之後才知道是如何算出來的。"""
    parts = [f"「{simulated.name}」減「{source.name}」"]
    if settings.alignment is Alignment.GIVEN:
        parts.append(f"延遲 {settings.delay:.6g} 秒")
    elif settings.alignment is Alignment.SEARCH:
        parts.append(f"在 {settings.low:.6g} 到 {settings.high:.6g} 秒尋找延遲")
    if settings.start is not None or settings.stop is not None:
        start = "最早" if settings.start is None else f"{settings.start:.6g} 秒"
        stop = "最後" if settings.stop is None else f"{settings.stop:.6g} 秒"
        parts.append(f"比對{start}到{stop}")
    if settings.steady is not None:
        parts.append(f"穩態由 {settings.steady:.6g} 秒開始")
    if settings.at_rest:
        parts.append("模擬開始之前保持初始值")
    return "，".join(parts)


# --- 對應的 Python 程式 ---


def program(measured: Variable, settings: CompareSettings) -> str:
    """和 ``analyse`` 得到相同變數的程式。"""
    simulated, limits = _simulated(settings), settings.uncertainty
    base = element(measured, settings.element).name
    suffixes = ("對齊模擬", "比對誤差", "延遲", "RMSE", "最大誤差", "平均誤差", "誤差標準差",
                "穩態誤差")  # fmt: skip
    results = {field: f"{base}_{text}" for field, text in zip(_RESULTS, suffixes, strict=True)}
    others = [simulated.variable, *([] if limits is None else [limits.variable])]
    script = Script(measured, results.values(), others)
    given = [
        script.element(simulated.index, simulated.variable),
        script.element(settings.element),
    ]
    if limits is not None:
        given.append(f"uncertainty={script.element(limits.index, limits.variable)}")
    call = script.call(compare, *given, **settings.options)
    result = script.temporary("result")
    script.add(f"{result} = {call}")
    for field, name in results.items():
        script.add(f"{name} = {result}.{field}")
    script.add(f'print(*{result}.notes, sep="\\n")')
    return script.text()
