"""運算工作台的時域分析：步階與脈衝響應、紀錄的響應指標，以及對應的 Python 程式。不依賴 Qt。"""

from __future__ import annotations

import enum
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from labcontrol.analysis.interconnection import feedback
from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.systems import LinearSystem, LinearSystemError
from labcontrol.analysis.timeresponse import (
    StepMetrics,
    TimeResponse,
    TimeResponseError,
    impulse_response,
    measure_step,
    steady_errors,
    step_metrics,
    step_response,
)
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.frequency_tool import CLOSED, Role, base_name
from labcontrol.apps.workbench import Chart, Outcome, Pick, Script, Trace, element, labelled, number
from labcontrol.core.errors import LabControlError

_TITLES = ("項目", "數值", "單位", "說明")
_TIME = "時間 (s)"
# 誤差常數依開迴路中積分的個數命名
_CONSTANTS = (("位置誤差常數", ""), ("速度誤差常數", "1/s"), ("加速度誤差常數", "1/s²"))


class Response(enum.Enum):
    STEP = "步階響應"
    IMPULSE = "脈衝響應"


class Rise(enum.Enum):
    """上升時間由變化量的百分之幾算到百分之幾。"""

    USUAL = "10% 到 90%"
    WIDE = "5% 到 95%"
    NARROW = "20% 到 80%"

    @property
    def levels(self) -> tuple[float, float]:
        return {Rise.USUAL: (0.1, 0.9), Rise.WIDE: (0.05, 0.95), Rise.NARROW: (0.2, 0.8)}[self]


@dataclass(frozen=True)
class SystemSettings:
    """``place`` 是輸出與輸入的編號，由 0 開始。``length`` 是畫到幾秒，None 表示自動選擇。"""

    role: Role = Role.WHOLE
    response: Response = Response.STEP
    place: tuple[int, int] = (0, 0)
    length: float | None = None
    band: float = 0.02
    rise: Rise = Rise.USUAL


@dataclass(frozen=True, eq=False)
class RecordSettings:
    """``element`` 是輸出的元素。其餘和 ``measure_step`` 的參數相同，None 表示由資料決定。"""

    element: tuple[int, ...] = ()
    command: Pick | None = None
    at: float | None = None
    stop: float | None = None
    initial: float | None = None
    final: float | None = None
    band: float = 0.02
    rise: Rise = Rise.USUAL


# --- 自動選擇命令 ---


def commands_for(output: Variable, every: Sequence[Pick]) -> list[Pick]:
    """可以作為命令的變數：實數的時間序列，不含輸出本身。"""
    return [
        pick
        for pick in every
        if pick.variable.time is not None
        and pick.variable.values.dtype == np.float64
        and pick.variable.values.size > 0
        and not (pick.variable is output and not pick.index)
    ]


def looks_like_command(variable: Variable) -> bool:
    """是否像命令：只在少數時刻改變，每次一筆就到位。"""
    return len(_changes(variable)) > 0


def _changes(variable: Variable) -> np.ndarray:
    """像命令時，傳回改變的時刻，否則是空的。"""
    values = variable.values
    nothing = np.empty(0)
    if variable.time is None or values.dtype != np.float64 or values.ndim != 1:
        return nothing
    if not np.isfinite(values).all():
        return nothing
    changed = np.flatnonzero(np.diff(values)) + 1
    if (np.diff(changed) == 1).any():
        return nothing
    return variable.time[changed]


def usual_command(
    output: Variable, every: Sequence[Pick], together: Sequence[Variable] = ()
) -> int | None:
    """一起選取的優先，其次是第一個在輸出的時間內改變的命令；都沒有時是 None。"""
    assert output.time is not None
    likely = []
    for i, pick in enumerate(every):
        times = _changes(pick.value)
        if len(times) and output.time[0] <= times[0] < output.time[-1]:
            likely.append(i)
    chosen = [i for i in likely if any(every[i].variable is v for v in together)]
    return next(iter([*chosen, *likely]), None)


# --- 線性系統 ---


def analyse_system(item: NamedSystem, settings: SystemSettings) -> Outcome:
    system = item.system.channel(*settings.place)
    base = base_name(item, settings.place)
    results: tuple[Variable | NamedSystem, ...] = ()
    loop = settings.role is Role.LOOP
    if loop:
        opened, system = system, feedback(system)
        note = f"「{base}」以負回授接回"
        base = f"{base}_{CLOSED}"
        results = (NamedSystem(base, system, note),)
    step = settings.response is Response.STEP
    curve = (step_response if step else impulse_response)(system, settings.length)
    name = f"{base}_{settings.response.value}"
    values = Variable(name, curve.values, time=curve.time, note=f"「{base}」的{name_of(settings)}")
    notes = curve.notes
    rows = [("閉迴路" if loop else "穩定性", system.stability.value, "", "")]
    traces = [_curve(system, curve)]
    if not step:
        rows += _impulse_rows(curve)
    else:
        try:
            found = step_metrics(system, settings.band, settings.rise.levels)
        except LinearSystemError as error:
            rows.append(("響應指標", "—", "", error.reason))
            notes = (*notes, f"沒有響應指標：{error.reason}")  # 表格的欄位放不下
        else:
            rows += _metric_rows(found, settings.rise, "", system_error=not loop)
            traces += _levels(found, float(curve.time[0]), float(curve.time[-1]))
            # 指標不受畫出的時間影響，但超出時不畫記號
            at = found.settling_time
            if at <= curve.time[-1]:
                height = step_response(system, [at]).values
                traces.append(Trace("安定時間", np.array([at]), height, marks=True, layer=1))
            if found.peak_time <= curve.time[-1]:
                traces.append(_peak(found))
        if loop and system.stable:
            rows += _error_rows(opened)
    chart = Chart(tuple(traces), _TIME, "輸出")
    return Outcome((values, *results), (chart,), _TITLES, tuple(rows), notes)


def name_of(settings: SystemSettings) -> str:
    given = "輸入由 0 變成 1" if settings.response is Response.STEP else "輸入是脈衝"
    return f"{settings.response.value}，{given}"


def _curve(system: LinearSystem, curve: TimeResponse) -> Trace:
    x, y = curve.time, curve.values
    if system.sample_time is not None:  # 取樣之間保持不變
        x, y = _held(x, y)
    return Trace("輸出", x, y)


def _held(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.repeat(x, 2)[1:], np.repeat(y, 2)[:-1]


def _impulse_rows(curve: TimeResponse) -> list[tuple[str, ...]]:
    rows = []
    for name, i in (("最大值", curve.values.argmax()), ("最小值", curve.values.argmin())):
        place = f"在 {number(curve.time[i])} 秒；只包含畫出的時間"
        rows.append((name, number(curve.values[i]), "", place))
    if curve.impulse:
        rows.append(("時刻 0 的脈衝面積", number(curve.impulse), "", "沒有畫在圖上"))
    return rows


def _error_rows(opened: LinearSystem) -> list[tuple[str, ...]]:
    found = steady_errors(opened)
    name, unit = ("誤差常數", "") if found.type > 2 else _CONSTANTS[found.type]
    return [
        ("開迴路的積分個數", str(found.type), "", ""),
        (name, _shown(found.constant), unit, ""),
        ("步階命令的穩態誤差", _shown(found.step), "", "命令由 0 變成 1"),
        ("斜坡命令的穩態誤差", _shown(found.ramp), "", "命令每秒增加 1；∞ 表示持續變大"),
        ("拋物線命令的穩態誤差", _shown(found.parabola), "", "命令是 t²/2；∞ 表示持續變大"),
    ]


# --- 時間序列 ---


def analyse_record(output: Variable, settings: RecordSettings) -> Outcome:
    source = element(output, settings.element)
    command = None if settings.command is None else settings.command.value
    traces = _record_traces(source, command)
    label = labelled(source.name, source.unit)
    try:
        found = measure_step(source, command, **_options(settings))
    except TimeResponseError as error:  # 仍可查看資料，才知道如何修改設定
        chart = Chart(tuple(traces), _TIME, label)
        return Outcome((), (chart,), _TITLES, (), problem=str(error))
    begin, end = found.span
    traces += _levels(found, begin, end)
    if math.isfinite(found.settling_time):
        at = begin + found.settling_time
        height = _height(source, found, at)
        mark = Trace("安定時間", np.array([at]), np.array([height]), marks=True, layer=1)
        traces.append(mark)
    if math.isfinite(found.peak):
        traces.append(_peak(found))
    origin = "" if command is None else f"，命令是「{command.name}」"
    note = f"「{source.name}」在 {begin:.6g} 秒的步階響應{origin}"
    return Outcome(
        _record_variables(source, found, note),
        (Chart(tuple(traces), _TIME, label),),
        _TITLES,
        (
            ("步階的時刻", number(begin), "s", f"分析到 {number(end)} 秒；其他時間由此起算"),
            *_metric_rows(found, settings.rise, source.unit or "", system_error=False),
        ),
        found.notes,
    )


def _height(source: Variable, found: StepMetrics, at: float) -> float:
    """步階之後某個時刻的輸出；步階的時刻沒有資料時，和指標相同，由起始值開始。"""
    begin = found.span[0]
    known = np.isfinite(source.values)
    x, y = source.time[known], source.values[known]
    if not np.isclose(x, begin, rtol=1e-9, atol=1e-9).any():
        later = x > begin
        x, y = np.append(begin, x[later]), np.append(found.initial, y[later])
    return float(np.interp(at, x, y))


def _options(settings: RecordSettings) -> dict[str, float | tuple[float, float]]:
    """有指定的參數。"""
    given = {name: getattr(settings, name) for name in ("at", "stop", "initial", "final")}
    options = {name: value for name, value in given.items() if value is not None}
    return {**options, "band": settings.band, "levels": settings.rise.levels}


def _record_traces(source: Variable, command: Variable | None) -> list[Trace]:
    values = np.where(np.isfinite(source.values), source.values, np.nan)
    traces = [Trace(source.name, source.time, values)]
    if command is not None:
        try:
            same = command.matched(source)
        except LabControlError:  # 單位不同，不能畫在同一個縱軸
            return traces
        x, y = _held(command.time, np.where(np.isfinite(same.values), same.values, np.nan))
        traces.append(Trace(command.name, x, y, layer=-1))
    return traces


_RESULTS = (
    ("上升時間", "rise_time"),
    ("安定時間", "settling_time"),
    ("超越量", "overshoot"),
    ("最終值", "final"),
)


def _record_variables(source: Variable, found: StepMetrics, note: str) -> tuple[Variable, ...]:
    variables = []
    for name, field in _RESULTS:
        kind = {"unit": "1" if field == "overshoot" else "s"}
        if field == "final":
            kind = {"unit": source.unit, "temperature": source.temperature}
        value = getattr(found, field)
        variables.append(Variable(f"{source.name}_{name}", value, note=note, **kind))
    return tuple(variables)


# --- 共用的部分 ---


def _metric_rows(
    found: StepMetrics, rise: Rise, unit: str, system_error: bool
) -> list[tuple[str, ...]]:
    """``system_error`` 表示命令是 1 的系統，輸出不一定和命令是同一個量。"""
    late = math.isinf(found.settling_time)
    rows = []
    if found.initial:
        rows.append(("起始值", number(found.initial), unit, ""))
    rows += [
        ("最終值", number(found.final), unit, ""),
        (f"上升時間（{rise.value}）", _duration(found.rise_time), "s", ""),
        (
            f"安定時間（±{100 * found.band:.4g}%）",
            _duration(found.settling_time),
            "s",
            "結束時仍在範圍之外" if late else "之後都在最終值附近的範圍內",
        ),
    ]
    if found.overshoot:
        text = f"最大值 {number(found.peak)}，在步階之後 {number(found.peak_time)} 秒"
        if found.final < found.initial:
            text = text.replace("最大值", "最小值")
        rows.append(("超越量", number(100 * found.overshoot), "%", text))
    else:
        rows.append(("超越量", "0", "%", "沒有超過最終值"))
    if found.undershoot:
        text = "往相反的方向超過起始值"
        rows.append(("反向的最大量", number(100 * found.undershoot), "%", text))
    if system_error:
        text = "命令 1 減去最終值；輸出和命令是同一個量時才有意義"
        rows.append(("穩態誤差", number(found.steady_error + 0.0), unit, text))
    elif not math.isinf(found.span[1]) and not math.isnan(found.steady_error):
        rows.append(("穩態誤差", number(found.steady_error + 0.0), unit, "命令減去最終值"))
    return rows


def _levels(found: StepMetrics, begin: float, end: float) -> list[Trace]:
    """最終值與安定的範圍。"""
    x, room = np.array([begin, end]), found.band * (found.final - found.initial)
    return [
        Trace("最終值", x, np.full(2, found.final), layer=-1),
        Trace("安定的範圍", x, np.full(2, found.final - room), layer=-2),
        Trace("安定的範圍", x, np.full(2, found.final + room), joined=True, layer=-2),
    ]


def _peak(found: StepMetrics) -> Trace:
    at = found.span[0] + found.peak_time
    return Trace("最大的超越", np.array([at]), np.array([found.peak]), marks=True, layer=1)


def _duration(value: float) -> str:
    return "—" if math.isinf(value) else number(value)


def _shown(value: float) -> str:
    return "∞" if math.isinf(value) else number(value)


# --- 對應的 Python 程式 ---


def system_program(item: NamedSystem, settings: SystemSettings) -> str:
    """和 ``analyse_system`` 得到相同變數的程式。"""
    base = base_name(item, settings.place)
    loop = settings.role is Role.LOOP
    closed = f"{base}_{CLOSED}"
    result = f"{closed if loop else base}_{settings.response.value}"
    script = Script(None, (result, *([closed] if loop else [])), (item,))
    system = opened = item.name
    if item.system.d.size > 1:
        system = opened = script.temporary("part")
        script.add(f"{system} = {item.name}.channel{settings.place!r}  # 輸出與輸入的編號")
    if loop:
        script.add(f"{closed} = {script.call(feedback, system)}")
        system = closed
    step = settings.response is Response.STEP
    curve = script.temporary("curve")
    length = [] if settings.length is None else [repr(settings.length)]
    call = script.call(step_response if step else impulse_response, system, *length)
    script.add(f"{curve} = {call}")
    variable = script.use(Variable)
    script.add(f"{result} = {variable}({result!r}, {curve}.values, time={curve}.time)")
    script.add(f'print(*{curve}.notes, sep="\\n")')
    if not step:
        return script.text()
    # 沒有穩定值時印出原因，曲線仍可使用
    found = script.temporary("found")
    options = {"band": settings.band, "levels": settings.rise.levels}
    script.add("try:")
    script.add(f"    {found} = {script.call(step_metrics, system, **options)}")
    _print_metrics(script, found, "    ")
    if loop:
        errors = script.temporary("errors")
        script.add(f"    {errors} = {script.call(steady_errors, opened)}")
        script.add(
            f'    print("步階、斜坡與拋物線命令的穩態誤差", '
            f"{errors}.step, {errors}.ramp, {errors}.parabola)"
        )
    script.add(f"except {script.use(LinearSystemError)} as problem:")
    script.add("    print(problem)")
    return script.text()


def record_program(output: Variable, settings: RecordSettings) -> str:
    """和 ``analyse_record`` 得到相同變數的程式。"""
    source = element(output, settings.element)
    names = [f"{source.name}_{name}" for name, _ in _RESULTS]
    others = () if settings.command is None else (settings.command.variable,)
    script = Script(output, names, others)
    arguments = [script.element(settings.element)]
    if settings.command is not None:
        arguments.append(script.element(settings.command.index, settings.command.variable))
    found = script.temporary("found")
    script.add(f"{found} = {script.call(measure_step, *arguments, **_options(settings))}")
    for name, (_, field) in zip(names, _RESULTS, strict=True):
        unit = "1" if field == "overshoot" else "s"
        more = ""
        if field == "final":
            unit = source.unit
            if source.temperature is not None:
                more = f", temperature={script.literal(source.temperature)}"
        script.add(f"{name} = {script.use(Variable)}({name!r}, {found}.{field}, {unit!r}{more})")
    _print_metrics(script, found)
    script.add(f'print("穩態誤差", {found}.steady_error)')
    script.add(f'print(*{found}.notes, sep="\\n")')
    return script.text()


def _print_metrics(script: Script, found: str, indent: str = "") -> None:
    script.add(f'{indent}print("最終值", {found}.final, "超越量", {found}.overshoot)')
    script.add(f'{indent}print("上升時間", {found}.rise_time, "安定時間", {found}.settling_time)')
