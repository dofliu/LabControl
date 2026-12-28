"""運算工作台的 PID 整定：由受控體求增益，列出裕度與響應，以及對應的程式。不依賴 Qt。"""

from __future__ import annotations

import enum
import math
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any

from labcontrol.analysis.frequency import frequency_response
from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.systems import LinearSystem, LinearSystemError
from labcontrol.analysis.timeresponse import TimeResponse
from labcontrol.analysis.tuning import ControllerKind, Tuning, tune_pid
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.frequency_tool import CLOSED, FrequencySettings, base_name, bode
from labcontrol.apps.time_response_tool import Rise, held, levels_of, metric_rows
from labcontrol.apps.workbench import Chart, Outcome, Script, SettingsError, Trace, number
from labcontrol.blocks.control import PID

TITLES = ("項目", "數值", "單位", "說明")
_STEP = "步階響應"  # 加入工作區時接在系統名稱後面的文字
_TIME = "時間 (s)"
_ROUNDING = 1e-9  # 有積分時穩態誤差是 0，計算的結果只剩捨入誤差


class Goal(enum.Enum):
    """由什麼決定控制器的速度。"""

    AUTOMATIC = "自動選擇"
    CROSSOVER = "交越頻率"
    BANDWIDTH = "閉迴路的頻寬"


@dataclass(frozen=True)
class TuningSettings:
    """``frequency`` 是交越頻率或頻寬（rad/s），自動選擇時不使用。

    ``phase_margin`` 是度，P 控制器指定頻率時不使用。時間的單位都是秒：``sample_time`` 是 None
    時連續執行，離散的受控體使用它本身的週期；``filter_time`` 是 None 時由微分時間決定。
    ``place`` 是受控體的輸出與輸入的編號，由 0 開始。
    """

    kind: ControllerKind = ControllerKind.PID
    goal: Goal = Goal.AUTOMATIC
    frequency: float | None = None
    phase_margin: float = 60.0
    delay: float = 0.0
    sample_time: float | None = None
    filter_time: float | None = None
    place: tuple[int, int] = (0, 0)


def uses_margin(kind: ControllerKind, goal: Goal) -> bool:
    """P 控制器只有一個增益，指定頻率之後不能再指定相位裕度。"""
    return kind is not ControllerKind.P or goal is Goal.AUTOMATIC


def uses_filter(kind: ControllerKind) -> bool:
    return kind in (ControllerKind.PD, ControllerKind.PID)


def _options(item: NamedSystem, settings: TuningSettings) -> dict[str, Any]:
    """``tune_pid`` 的設定，只包含需要指定的項目。"""
    options: dict[str, Any] = {}
    if settings.goal is not Goal.AUTOMATIC:
        if settings.frequency is None:
            raise SettingsError(
                f"還沒有填寫{settings.goal.value}",
                fix="填入大於 0 的數字，單位是 rad/s；愈高反應愈快，但控制器的輸出也愈大",
            )
        name = "crossover" if settings.goal is Goal.CROSSOVER else "bandwidth"
        options[name] = settings.frequency
    if uses_margin(settings.kind, settings.goal):
        options["phase_margin"] = settings.phase_margin
    if settings.delay:
        options["delay"] = settings.delay
    if settings.sample_time is not None and item.system.continuous:
        options["sample_time"] = settings.sample_time
    if settings.filter_time is not None and uses_filter(settings.kind):
        options["filter_time"] = settings.filter_time
    return options


# --- 計算 ---


def analyse(item: NamedSystem, settings: TuningSettings) -> Outcome:
    options = _options(item, settings)
    plant = item.system.channel(*settings.place)
    try:
        found = tune_pid(plant, settings.kind, **options)
    except LinearSystemError as error:  # 仍可查看受控體，才知道如何修改設定
        return Outcome((), _plant_charts(plant), TITLES, (), problem=str(error))
    approximate = settings.delay > 0 and found.sample_time is None
    notes = list(found.notes)
    if approximate:
        notes.append("閉迴路系統中的延遲是近似的，以它另外計算步階響應時，延遲期間會有不實的起伏")
    base, kind = base_name(item, settings.place), settings.kind.value
    gains = "，".join(f"{k} = {v:.6g}" for k, v in _gains(found).items())
    closed = f"「{base}」以 {kind} 控制器接回" + ("，延遲是近似的" if approximate else "")
    step = f"{base}_{_STEP}"
    results = (
        NamedSystem(f"{base}_{kind}", found.controller, f"「{base}」的 {kind} 控制器，{gains}"),
        NamedSystem(f"{base}_{CLOSED}", found.closed_loop, closed),
        Variable(
            step,
            found.output.values,
            time=found.output.time,
            note=f"「{base}」以 {kind} 控制時的輸出，命令由 0 變成 1",
        ),
    )
    charts = (*_step_charts(found), *_loop_charts(found, settings.delay if approximate else 0.0))
    return Outcome(
        results,
        charts,
        TITLES,
        tuple(_rows(found)),
        tuple(notes),
        block=(PID.spec.type_id, found.parameters),
    )


def _gains(found: Tuning) -> dict[str, float]:
    every = {"kp": found.kp, "ki": found.ki, "kd": found.kd}
    return {name: value for name, value in every.items() if value or name == "kp"}


def _rows(found: Tuning) -> Iterable[tuple[str, ...]]:
    yield "比例增益 kp", number(found.kp), "", ""
    if found.ki:
        yield "積分增益 ki", number(found.ki), "", f"積分時間 {number(found.integral_time)} s"
    if found.kd:
        yield "微分增益 kd", number(found.kd), "", f"微分時間 {number(found.derivative_time)} s"
        yield "微分濾波時間", number(found.filter_time), "s", ""
    if found.sample_time is not None:
        yield "取樣週期", number(found.sample_time), "s", "控制器每隔這段時間計算一次"
    hertz = found.crossover / (2 * math.pi)
    yield "交越頻率", number(found.crossover), "rad/s", f"{number(hertz)} Hz，開迴路的倍率是 1"
    yield "相位裕度", number(found.phase_margin), "度", "交越頻率的相位最多可以再落後幾度"
    limits = found.margins
    if math.isinf(limits.gain_margin):
        yield "增益裕度", "∞", "", "倍率增加時不會不穩定"
    else:
        decibels = f"{number(limits.gain_margin_decibels)} dB，倍率最多可以增加為幾倍"
        yield "增益裕度", number(limits.gain_margin), "倍", decibels
    if limits.lowest_gain > 0:
        yield "倍率的下限", number(limits.lowest_gain), "倍", "倍率降到這個比例時也會不穩定"
    delay = "∞" if math.isinf(limits.delay_margin) else number(limits.delay_margin)
    yield "延遲裕度", delay, "s", "最多可以再增加的延遲"
    yield "靈敏度的最大值", number(limits.sensitivity_peak), "", "一般以不超過 2 為原則"
    if found.bandwidth is not None:
        width = found.bandwidth.frequency
        if math.isinf(width):
            yield "閉迴路的頻寬", "∞", "", "倍率沒有降到穩態的 0.707 倍"
        else:
            yield "閉迴路的頻寬", number(width), "rad/s", f"{number(width / (2 * math.pi))} Hz"
    if found.step is not None:
        # 有延遲時指標由紀錄計算，也會列出穩態誤差；這裡統一另外列出
        rows = metric_rows(found.step, Rise.USUAL, "", system_error=False)
        yield from (row for row in rows if row[0] != "穩態誤差")
        error = found.step.steady_error
        if abs(error) < _ROUNDING:
            error = 0.0
        yield "穩態誤差", number(error), "", "命令 1 減去最終值"
    text = "命令改變 1 時；乘上命令的大小，不可超過致動器的範圍"
    yield "控制器一開始的輸出", number(found.first_output), "", text
    values = found.effort.values
    largest = values[abs(values).argmax()]
    yield "控制器最大的輸出", number(largest), "", "命令改變 1 時，圖中離 0 最遠的值"


# --- 圖 ---


def _step_charts(found: Tuning) -> tuple[Chart, Chart]:
    time = found.output.time
    ends = float(time[0]), float(time[-1])
    traces = [_curve("輸出", found.output, found)]
    if found.step is not None:
        traces += levels_of(found.step, *ends)
    effort = [_curve("控制器的輸出", found.effort, found)]
    return (
        Chart(tuple(traces), _TIME, "輸出（命令改變 1）", title="步階響應"),
        Chart(tuple(effort), _TIME, "控制器的輸出（命令改變 1）", title="控制器的輸出"),
    )


def _curve(name: str, response: TimeResponse, found: Tuning) -> Trace:
    x, y = response.time, response.values
    if found.sample_time is not None:  # 取樣之間保持不變
        x, y = held(x, y)
    return Trace(name, x, y)


def _loop_charts(found: Tuning, delay: float) -> tuple[Chart, ...]:
    """開迴路的波德圖。延遲是近似的，因此只畫到它落後 360 度，誤差小於 0.2% 的部分。"""
    response, limits = frequency_response(found.open_loop), found.margins
    if delay:
        top = 2 * math.pi / delay
        shown = response.frequency <= top
        response = replace(
            response,
            frequency=response.frequency[shown],
            values=response.values[shown],
            phase=response.phase[shown],
        )
        limits = replace(
            limits,
            gains=tuple(g for g in limits.gains if g.frequency <= top),
            phases=tuple(p for p in limits.phases if p.frequency <= top),
        )
    charts = bode(response, FrequencySettings(), limits)
    return tuple(replace(chart, title=f"開迴路的{chart.title}") for chart in charts)


def _plant_charts(plant: LinearSystem) -> tuple[Chart, ...]:
    """不能整定時，以受控體的頻率響應幫助選擇頻率。"""
    try:
        charts = bode(frequency_response(plant), FrequencySettings())
    except LinearSystemError:
        return ()
    return tuple(replace(chart, title=f"受控體的{chart.title}") for chart in charts)


# --- 對應的 Python 程式 ---


def program(item: NamedSystem, settings: TuningSettings) -> str:
    """和 ``analyse`` 得到相同結果的程式。"""
    base = base_name(item, settings.place)
    names = [f"{base}_{last}" for last in (settings.kind.value, CLOSED, _STEP)]
    script = Script(None, names, (item,))
    plant = item.name
    if item.system.d.size > 1:
        plant = script.temporary("part")
        script.add(f"{plant} = {item.name}.channel{settings.place!r}  # 輸出與輸入的編號")
    found = script.temporary("found")
    options = _options(item, settings)
    kind = script.literal(settings.kind)
    script.add(f"{found} = {script.call(tune_pid, plant, kind, **options)}")
    controller, closed, step = names
    script.add(f"{controller} = {found}.controller")
    script.add(f"{closed} = {found}.closed_loop")
    output = f"{found}.output"
    variable = script.use(Variable)
    script.add(f"{step} = {variable}({step!r}, {output}.values, time={output}.time)")
    script.add(f'print("PID 模組的參數", {found}.parameters)')
    script.add(f'print("交越頻率（rad/s）", {found}.crossover, "相位裕度", {found}.phase_margin)')
    script.add(f'print("控制器一開始的輸出", {found}.first_output)')
    script.add(f'print(*{found}.notes, sep="\\n")')
    return script.text()
