"""運算工作台的狀態估計：以極點位置或雜訊求增益，可以和狀態回授組合並檢查裕度。不依賴 Qt。"""

from __future__ import annotations

import enum
import itertools
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from labcontrol.analysis.estimation import (
    Estimator,
    OutputFeedback,
    kalman,
    output_feedback,
    place_observer,
)
from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.statefeedback import feedback_with_gain
from labcontrol.analysis.systems import LinearSystem, LinearSystemError
from labcontrol.analysis.timeresponse import TimeResponse, impulse_response, step_response
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.state_feedback_tool import (
    INTEGRAL_GAIN,
    NO_INTEGRAL,
    STATE_GAIN,
    disturbance_rows,
    gain_rows,
    loop_charts,
    margin_rows,
    margins_of,
    output_choices,
    pole_charts,
    pole_rows,
)
from labcontrol.apps.time_response_tool import held
from labcontrol.apps.workbench import Chart, Outcome, Script, Trace, number, tidy_period
from labcontrol.blocks.control import StateEstimator, estimator_params

TITLES = ("項目", "數值", "單位", "說明")
# 加入工作區時接在系統名稱後面的文字
_GAIN, _FILTER, _LOOP = "估計的增益", "狀態估計", "估計回授的開迴路"
_ERROR_POLES = "估計誤差的極點"
_ALONE = "直接使用狀態"
_TIME = "時間 (s)"
_MOST_CHOICES = 60  # 選單中最多列出幾種輸出的組合
_MOST_CURVES = 8  # 狀態更多時，誤差的圖只畫出前面的幾個
_MOST_CHARTS = 6  # 干擾的響應最多畫出幾張


class Design(enum.Enum):
    """由什麼決定增益。"""

    NOISE = "雜訊（卡爾曼濾波）"
    POLES = "極點的位置"


class Entry(enum.Enum):
    """干擾由哪裡進入受控體。"""

    INPUT = "和輸入相同"
    STATES = "每個狀態"


@dataclass(frozen=True, eq=False)
class EstimationSettings:
    """``poles`` 的規定和狀態回授相同。兩種雜訊是變異數，可以是一個數字、對角線的數字或矩陣。

    ``measured`` 是有量測的輸出，由 0 開始，None 表示全部。``current`` 只用於離散系統。
    ``feedback`` 是要組合的狀態回授的增益，None 時只設計估計器；``integral`` 是積分的增益，
    ``tracked`` 是它消除誤差的輸出。
    """

    design: Design = Design.NOISE
    poles: tuple[complex, ...] = ()
    entry: Entry = Entry.INPUT
    process_noise: Any = 1
    measurement_noise: Any = 1
    measured: tuple[int, ...] | None = None
    current: bool = True
    feedback: Variable | None = None
    integral: Variable | None = None
    tracked: tuple[int, ...] | None = None


# --- 欄位 ---


def measured_choices(system: LinearSystem) -> list[tuple[int, ...] | None]:
    """有量測的輸出，第一個是全部。"""
    some = (
        chosen
        for count in range(1, system.outputs)
        for chosen in itertools.combinations(range(system.outputs), count)
    )
    return [None, *itertools.islice(some, _MOST_CHOICES)]


def measured_label(chosen: tuple[int, ...] | None) -> str:
    return "全部的輸出" if chosen is None else f"輸出 {_listed(chosen)}"


def _listed(chosen: Iterable[int]) -> str:
    return "、".join(str(i + 1) for i in chosen)


def feedback_choices(system: LinearSystem, variables: Iterable[Variable]) -> list[Variable]:
    """大小符合狀態回授增益的變數。"""
    return [v for v in variables if _size(v) == (system.inputs, system.order)]


def integral_choices(system: LinearSystem, variables: Iterable[Variable]) -> list[Variable]:
    """大小符合積分增益的變數。"""
    most = min(system.inputs, system.outputs)
    return [
        v
        for v in variables
        if (size := _size(v)) is not None and size[0] == system.inputs and 1 <= size[1] <= most
    ]


def _size(variable: Variable) -> tuple[int, ...] | None:
    """當成矩陣時的大小；不能當成增益時是 None。"""
    values = variable.values
    if variable.time is not None or values.dtype != np.float64:
        return None
    return np.atleast_2d(values).shape if np.isfinite(values).all() else None


def usual_feedback(name: str, choices: Sequence[Variable]) -> Variable | None:
    """由這個系統設計的狀態回授，有多個時是最後加入的。"""
    found = [v for v in choices if v.name.startswith(f"{name}_{STATE_GAIN}")]
    return found[-1] if found else None


def usual_integral(feedback: Variable | None, choices: Sequence[Variable]) -> Variable | None:
    """和狀態的增益一起加入的積分增益，兩者的名稱對應。"""
    if feedback is None or STATE_GAIN not in feedback.name or NO_INTEGRAL in feedback.note:
        return None
    name = feedback.name.replace(STATE_GAIN, INTEGRAL_GAIN)
    return next((v for v in choices if v.name == name), None)


def tracked_choices(system: LinearSystem, integral: Variable) -> list[tuple[int, ...]]:
    """積分可能對應的輸出，個數等於積分增益的行數。"""
    size = _size(integral)
    assert size is not None
    every = [tuple(range(system.outputs)) if c is None else c for c in output_choices(system)]
    return [chosen for chosen in dict.fromkeys(every) if len(chosen) == size[1]]


# --- 計算 ---


def _estimator(system: LinearSystem, settings: EstimationSettings) -> Estimator:
    design, options = _options(system, settings)
    if settings.design is Design.NOISE and settings.entry is Entry.INPUT:
        options["noise_input"] = system.b
    return design(system, **options)


def _options(system: LinearSystem, settings: EstimationSettings) -> tuple[Any, dict[str, Any]]:
    """設計的函式與它的設定，只包含需要指定的項目；不包含干擾由哪裡進入。"""
    options: dict[str, Any] = {}
    if settings.design is Design.POLES:
        options["poles"] = [p if p.imag else p.real for p in settings.poles]
    else:
        options["process_noise"] = settings.process_noise
        options["measurement_noise"] = settings.measurement_noise
    if settings.measured is not None:
        options["measured"] = settings.measured
    if not system.continuous and not settings.current:
        options["current"] = False
    return (place_observer if settings.design is Design.POLES else kalman), options


def _combined(estimator: Estimator, settings: EstimationSettings) -> OutputFeedback:
    assert settings.feedback is not None
    options: dict[str, Any] = {}
    if settings.integral is not None:
        options = {"tracked": settings.tracked, "integral_gain": settings.integral.values}
    control = feedback_with_gain(estimator.plant, settings.feedback.values, **options)
    return output_feedback(control, estimator)


def analyse(item: NamedSystem, settings: EstimationSettings) -> Outcome:
    system = item.system
    try:
        found = _estimator(system, settings)
    except LinearSystemError as error:  # 仍可查看原本的極點，才知道如何修改設定
        charts = pole_charts(system, {}) if system.order else ()
        return Outcome((), charts, TITLES, (), problem=str(error))
    notes = list(found.notes)
    usual = np.array_equal(settings.process_noise, 1), np.array_equal(settings.measurement_noise, 1)
    if settings.design is Design.NOISE and all(usual):
        notes.append("兩種雜訊的變異數都是 1，只是起點；填入實際的大小後，估計誤差的標準差才有意義")
    results, rows = _results(item, found), list(_rows(found))
    decay, more = _decay_chart(found)
    notes += more
    if settings.feedback is None:
        charts = (decay, *pole_charts(system, {_ERROR_POLES: found.poles}))
        return Outcome(results, charts, TITLES, tuple(rows), tuple(notes), block=_block(found))
    try:
        whole = _combined(found, settings)
    except LinearSystemError as error:  # 估計器已經完成，不能組合的原因另外說明
        charts = (decay, *pole_charts(system, {_ERROR_POLES: found.poles}))
        problem = f"狀態估計已經完成，但不能和狀態回授組合：{error}"
        return Outcome(results, charts, TITLES, tuple(rows), problem=problem)
    notes += whole.notes
    if system.inputs > 1:
        notes.append("輸入不只一個，沒有單一的裕度，因此沒有列出裕度與開迴路的波德圖")
    responses, more = _disturbance_charts(whole)
    notes += more
    poles = {_ERROR_POLES: found.poles, "狀態回授的極點": whole.feedback.poles}
    text = f"「{item.name}」以估計的狀態控制時，在受控體的輸入端切開的迴路"
    results = (*results, NamedSystem(f"{item.name}_{_LOOP}", whole.open_loop, text))
    return Outcome(
        results,
        (decay, *responses, *pole_charts(system, poles), *loop_charts(whole)),
        TITLES,
        (*rows, *_combined_rows(whole)),
        tuple(notes),
        block=_block(found),
    )


def _block(found: Estimator) -> tuple[str, dict[str, Any]]:
    params = estimator_params(found)
    if "period" in params:
        params["period"] = tidy_period(params["period"])
    return StateEstimator.spec.type_id, params


def _used_gain(found: Estimator) -> np.ndarray:
    """「狀態估計」模組使用的增益。"""
    return found.gain if found.update_gain is None else found.update_gain


def _results(item: NamedSystem, found: Estimator) -> tuple[Variable | NamedSystem, ...]:
    name, outputs = item.name, _listed(found.measured)
    text = f"「{name}」的狀態估計，每個狀態一列、每個量測一行，量測依序是輸出 {outputs}"
    if found.current:
        text += "；使用這一次的量測修正時的 M"
    inputs = f"受控體的 {found.plant.inputs} 個輸入，再來是輸出 {outputs} 的量測"
    return (
        Variable(f"{name}_{_GAIN}", _used_gain(found), note=text),
        NamedSystem(
            f"{name}_{_FILTER}", found.filter, f"「{name}」全部狀態的估計值，輸入依序是{inputs}"
        ),
    )


# --- 表格 ---


def _rows(found: Estimator) -> Iterable[tuple[str, ...]]:
    yield from gain_rows(_GAIN, _used_gain(found), "量測", "狀態")
    if found.plant.sample_time is not None:
        yield "取樣週期", number(found.plant.sample_time), "s", "每隔這段時間估計一次"
    yield from pole_rows(found.filter, _ERROR_POLES)
    if found.deviation is not None:
        for i, value in enumerate(found.deviation):
            text = f"狀態 {i + 1}，模型與雜訊的大小都正確，且執行一段時間之後"
            yield "估計誤差的標準差", number(value), "", text


def _combined_rows(whole: OutputFeedback) -> Iterable[tuple[str, ...]]:
    control = whole.feedback
    yield from pole_rows(control.disturbance, "狀態回授的極點")
    yield from margin_rows(whole)
    alone = margins_of(control)
    if margins_of(whole) is not None and alone is not None:
        text = "使用估計值之前，用來比較"
        phase = "∞" if np.isinf(alone.phase_margin) else number(alone.phase_margin)
        yield f"相位裕度（{_ALONE}）", phase, "度", text
        yield f"靈敏度的最大值（{_ALONE}）", number(alone.sensitivity_peak), "", text
    outputs = range(control.plant.outputs)
    cancelled = control.tracked if control.integral_gain is not None else ()
    yield from disturbance_rows(whole.disturbance, outputs, cancelled)
    yield from disturbance_rows(control.disturbance, outputs, cancelled, _ALONE)


# --- 圖 ---


def _line(name: str, response: TimeResponse, hold: bool) -> Trace:
    x, y = response.time, response.values
    return Trace(name, *(held(x, y) if hold else (x, y)))


def _decay_chart(found: Estimator) -> tuple[Chart, list[str]]:
    """只畫出各狀態自己的誤差；不同狀態的單位通常不同，互相的影響不能畫在一起。"""
    hold, count = not found.plant.continuous, found.plant.order
    curves = [
        impulse_response(found.error_decay.channel(i, i)) for i in range(min(count, _MOST_CURVES))
    ]
    traces = tuple(_line(f"狀態 {i + 1}", curve, hold) for i, curve in enumerate(curves))
    notes = []
    if count > _MOST_CURVES:
        notes.append(f"估計的誤差只畫出前 {_MOST_CURVES} 個狀態")
    if any(curve.notes for curve in curves):
        notes.append("估計誤差的變化很慢或阻尼很小，圖中只有一部分的時間")
    label = "估計誤差（一開始是 1）"
    return Chart(traces, _TIME, label, title="估計的誤差"), notes


def _disturbance_charts(whole: OutputFeedback) -> tuple[list[Chart], list[str]]:
    control = whole.feedback
    outputs, inputs = control.plant.outputs, control.plant.inputs
    every = list(itertools.product(range(outputs), range(inputs)))
    hold, charts, cut = not control.plant.continuous, [], False
    for i, j in every[:_MOST_CHARTS]:
        both = [step_response(s.disturbance.channel(i, j)) for s in (whole, control)]
        cut = cut or any(response.notes for response in both)
        parts = [f"輸出 {i + 1}"] if outputs > 1 else []
        parts += [f"輸入 {j + 1}"] if inputs > 1 else []
        title = "干擾的響應" + (f"（{'，'.join(parts)}）" if parts else "")
        names = ("使用估計的狀態", _ALONE)
        traces = tuple(_line(n, r, hold) for n, r in zip(names, both, strict=True))
        charts.append(Chart(traces, _TIME, "輸出（干擾是 1）", title=title))
    notes = []
    if len(every) > _MOST_CHARTS:
        notes.append(f"干擾的響應只畫出前 {_MOST_CHARTS} 張，表格列出全部的影響")
    if cut:
        notes.append("干擾的響應變化很慢或阻尼很小，圖中只有一部分的時間")
    return charts, notes


# --- 對應的 Python 程式 ---


def program(item: NamedSystem, settings: EstimationSettings) -> str:
    """和 ``analyse`` 得到相同結果的程式。"""
    name, system = item.name, item.system
    design, options = _options(system, settings)
    gain, whole_filter, loop = (f"{name}_{end}" for end in (_GAIN, _FILTER, _LOOP))
    used = [v for v in (settings.feedback, settings.integral) if v is not None]
    script = Script(None, (gain, whole_filter, loop), (item, *used))
    found = script.temporary("found")
    entered = settings.design is Design.NOISE and settings.entry is Entry.INPUT
    given = [f"noise_input={name}.b"] if entered else []
    script.add(f"{found} = {script.call(design, name, *given, **options)}")
    corrected = not system.continuous and settings.current
    source = f"{found}.{'update_gain' if corrected else 'gain'}"
    script.add(f"{gain} = {script.use(Variable)}({gain!r}, {source})")
    script.add(f"{whole_filter} = {found}.filter  # 輸入依序是受控體的輸入與量測")
    script.add(f'print("估計的增益", {source})')
    script.add(f'print("估計誤差的極點", {found}.poles)')
    if settings.design is Design.NOISE:
        script.add(f'print("估計誤差的標準差", {found}.deviation)')
    script.add(f'print(*{found}.notes, sep="\\n")')
    if settings.feedback is None:
        return script.text()
    control, whole = script.temporary("control"), script.temporary("whole")
    given = [name, f"{settings.feedback.name}.values"]
    chosen = {}
    if settings.integral is not None:
        given.append(f"integral_gain={settings.integral.name}.values")
        chosen["tracked"] = settings.tracked
    script.add(f"{control} = {script.call(feedback_with_gain, *given, **chosen)}")
    script.add(f"{whole} = {script.call(output_feedback, control, found)}")
    script.add(f"{loop} = {whole}.open_loop")
    if system.inputs == 1:
        script.add(f'print("裕度", {whole}.margins)')
    script.add(f'print(*{whole}.notes, sep="\\n")')
    return script.text()
