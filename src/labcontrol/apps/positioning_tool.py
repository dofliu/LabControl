"""運算工作台的速度、延遲與死區：整理估計的圖與表格，以及對應的 Python 程式。"""

from __future__ import annotations

import enum
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from labcontrol.analysis.positioning import (
    Change,
    DeadBand,
    Estimate,
    Motion,
    PositioningError,
    command_times,
    measure_dead_band,
    measure_motion,
    resting_positions,
)
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.workbench import (
    ERROR_SUFFIX,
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
)

_MOST_NOTES = 5  # 移動很多次時，每次都可能有提醒
_TITLES = ("項目", "數值", "單位", "不確定度 ±", "其中隨機 ±")


class Kind(enum.Enum):
    MOTION = "速度與延遲"
    DEAD_BAND = "死區"


@dataclass(frozen=True, eq=False)
class PositioningSettings:
    """位置是主要的變數，``element`` 是它的元素。

    ``command`` 是命令或指示燈；估計速度與延遲時可以沒有，改用 ``times`` 與 ``late``（s）。
    ``uncertainty`` 只用於速度與延遲。``noise`` 只用於死區，單位和位置相同；None 表示由停止時的
    起伏與沒有移動時的偏差估計，位置沒有時間時必須填入。
    """

    kind: Kind = Kind.MOTION
    element: tuple[int, ...] = ()
    command: Pick | None = None
    change: Change = Change.ANY
    times: tuple[float, ...] = field(default=())
    late: float = 0.0
    uncertainty: Pick | None = None
    noise: float | None = None


# --- 自動選擇 ---


def looks_like_command(variable: Variable) -> bool:
    """是否像命令：有時間，並且只在少數時刻改變。"""
    try:
        command_times(variable)
    except PositioningError:
        return False
    return True


def commands_for(position: Variable, kind: Kind, every: Sequence[Pick]) -> list[Pick]:
    """可以作為命令的變數。指示燈只有亮暗，因此只能用於速度與延遲。"""
    kinds = (np.float64, np.int64, np.bool_) if kind is Kind.MOTION else (np.float64,)
    found = []
    for pick in every:
        values = pick.variable.values
        if pick.variable is position and len(pick.index) == 0:
            continue
        if values.dtype not in kinds or values.size == 0:
            continue
        if kind is Kind.MOTION or position.time is not None:
            fits = pick.variable.time is not None
        else:
            fits = pick.variable.time is None and values.shape == position.values.shape
        if fits:
            found.append(pick)
    return found


def usual_command(
    position: Variable, every: Sequence[Pick], together: Sequence[Variable] = ()
) -> int | None:
    """依序是一起選取的變數、影片量測的指示燈，以及其他像命令的變數；都沒有時是 None。

    指示燈被遮住時會多出改變而不像命令，仍然選擇它，由使用者移除多餘的時刻。
    """
    likely = [
        i
        for i, pick in enumerate(every)
        if not pick.variable.name.endswith(ERROR_SUFFIX)
        and (
            pick.variable.time is None
            or pick.variable.values.dtype == np.bool_
            or looks_like_command(pick.value)
        )
    ]
    chosen = [i for i in likely if any(every[i].variable is v for v in together)]
    # 位置的名稱是「名稱_x」與「名稱_y」，指示燈是「名稱_指示燈」。
    lamps = {f"{name}_指示燈" for name in (position.name, position.name.rpartition("_")[0])}
    named_lamps = [i for i in likely if every[i].variable.name in lamps]
    return next(iter([*chosen, *named_lamps, *likely]), None)


# --- 計算 ---


def analyse(position: Variable, settings: PositioningSettings) -> Outcome:
    source = element(position, settings.element)
    if settings.kind is Kind.MOTION:
        return _motion(source, settings)
    return _dead_band(source, settings)


def _motion(source: Variable, settings: PositioningSettings) -> Outcome:
    if settings.command is None:
        times, late = settings.times, settings.late
        origin = "命令的時刻由使用者填入"
    else:
        command = settings.command.value
        times, late = command_times(command, settings.change)
        origin = f"命令是「{command.name}」{settings.change.value}的時刻"
    limits = None if settings.uncertainty is None else settings.uncertainty.value
    found = measure_motion(source, times, command_error=late, uncertainty=limits)
    notes = _brief(found.notes)
    if limits is None:
        notes.append("沒有選擇位置的誤差範圍，不確定度只包含資料的起伏與命令時刻的誤差")
    rows = [
        _row(f"速度（{len(found.moves)} 次的平均）", found.speed),
        _row("延遲（平均）", found.delay),
    ]
    if len(found.moves) > 1:
        rows += [
            ("最短的延遲", number(found.shortest), "s", "", ""),
            ("最長的延遲", number(found.longest), "s", "", ""),
        ]
        for i, move in enumerate(found.moves, 1):
            for what, estimate in (("速度", move.speed), ("延遲", move.delay)):
                rows.append(_row(f"第 {i} 次{what}（{move.command:.4g} 秒）", estimate))
    return Outcome(
        _variables(source, origin, {"速度": found.speed, "延遲": found.delay}),
        (_motion_chart(source, found),),
        _TITLES,
        tuple(rows),
        tuple(notes),
    )


def _dead_band(source: Variable, settings: PositioningSettings) -> Outcome:
    command = _needed(settings, source).value
    basis: tuple[str, ...] = ()
    if source.time is None:
        commands, positions, noise = command, source, settings.noise
    else:
        rests = resting_positions(source, command)
        commands, positions = rests.commands, rests.positions
        noise = settings.noise
        if noise is None:
            noise, basis = rests.noise, rests.notes
    assert noise is not None
    found = measure_dead_band(commands, positions, noise)
    unit = commands.unit or ""
    rows = [
        _row("死區", found.band),
        ("沒有移動的最大差距", number(found.below), unit, "", ""),
        ("有移動的最小差距", number(found.above), unit, "", ""),
        _row("每單位命令的位置改變", found.slope),
        _row("停止的位置和命令的差距", found.shortfall),
        (
            "造成移動的命令",
            f"{np.count_nonzero(found.moved)}／{len(found.moved) - 1}",
            "次",
            "",
            "",
        ),
        ("位置讀值的誤差", number(noise), positions.unit or "", "", ""),
    ]
    return Outcome(
        _variables(source, f"命令是「{command.name}」", {"死區": found.band, "斜率": found.slope}),
        (_gap_chart(commands, found), _rest_chart(commands, positions)),
        _TITLES,
        tuple(rows),
        (*basis, *found.notes),
    )


def _needed(settings: PositioningSettings, source: Variable) -> Pick:
    """估計死區必須有的命令。"""
    if settings.command is None:
        fix = (
            "輸入每次的命令，數量和位置相同"
            if source.time is None
            else "選擇有時間、逐步改變的命令；指示燈只有亮暗，不能用來估計死區"
        )
        raise SettingsError("沒有可以使用的命令", fix=fix)
    if source.time is None and settings.noise is None:
        raise SettingsError(
            "沒有填入讀值的誤差", fix="在同一個位置重複讀取數次，填入約 95% 的讀值不會超過的誤差"
        )
    return settings.command


def _row(name: str, estimate: Estimate) -> tuple[str, str, str, str, str]:
    return (
        name,
        number(estimate.value),
        estimate.unit or "",
        f"{estimate.error:.2g}",
        f"{estimate.random:.2g}",
    )


def _brief(notes: Sequence[str]) -> list[str]:
    """整體的提醒在各次的提醒之後，因此保留最後的幾項。"""
    if len(notes) <= _MOST_NOTES:
        return list(notes)
    return [f"另有 {len(notes) - _MOST_NOTES} 項各次的提醒沒有列出", *notes[-_MOST_NOTES:]]


def _variables(
    source: Variable, origin: str, estimates: dict[str, Estimate]
) -> tuple[Variable, ...]:
    found = []
    for what, estimate in estimates.items():
        name = f"{source.name}_{what}"
        for one in (estimate.variable(name), estimate.margin(name + ERROR_SUFFIX)):
            found.append(named(one, one.name, f"由「{source.name}」估計，{origin}；{one.note}"))
    return tuple(found)


# --- 圖 ---


def _motion_chart(source: Variable, found: Motion) -> Chart:
    """量測的位置，以及以各次的速度與延遲畫出的移動；兩者不重合時，估計的結果不可靠。"""
    assert source.time is not None
    x, y = [float(source.time[0])], [found.moves[0].start]
    for move in found.moves:
        begun = move.command + move.delay.value
        x += [begun, begun + (move.stop - move.start) / move.speed.value]
        y += [move.start, move.stop]
    x.append(float(source.time[-1]))
    y.append(found.moves[-1].stop)
    traces = (
        Trace(source.name, source.time, source.values, marks=len(source.values) <= MOST_MARKS),
        Trace("以估計值計算", np.maximum.accumulate(x), np.array(y), layer=1),
        Trace(
            "命令",
            np.array([m.command for m in found.moves]),
            np.array([m.start for m in found.moves]),
            marks=True,
            layer=2,
        ),
    )
    label = labelled(source.name, source.unit)
    return Chart(traces, "時間 (s)", label, title="位置與估計值")


def _gap_chart(commands: Variable, found: DeadBand) -> Chart:
    order = np.arange(1.0, len(found.gap) + 1)
    still = ~found.moved
    still[0] = False  # 第一個命令不使用
    ends = order[[0, -1]]
    low, high = found.band.value - found.band.error, found.band.value + found.band.error
    traces = (
        Trace("有移動", order[found.moved], found.gap[found.moved], marks=True, layer=1),
        Trace("沒有移動", order[still], found.gap[still], marks=True, layer=1),
        Trace("死區的範圍", ends, np.full(2, max(low, 0.0))),
        Trace("", ends, np.full(2, high), joined=True),
    )
    return Chart(traces, "第幾個命令", labelled("差距", commands.unit), title="命令和位置的差距")


def _rest_chart(commands: Variable, positions: Variable) -> Chart:
    """兩個方向分開畫出，才看得到因死區而錯開的距離。"""
    way = np.sign(np.diff(commands.values, prepend=commands.values[0]))
    traces = []
    for name, chosen in (("命令增加時", way > 0), ("命令減少時", way < 0)):
        index = np.flatnonzero(chosen)
        index = index[np.argsort(commands.values[index], kind="stable")]
        traces.append(Trace(name, commands.values[index], positions.values[index], marks=True))
    return Chart(
        tuple(traces),
        labelled(commands.name, commands.unit),
        labelled(positions.name, positions.unit),
        title="停止的位置",
    )


# --- 對應的 Python 程式 ---


def program(position: Variable, settings: PositioningSettings) -> str:
    """和 ``analyse`` 得到相同變數的程式。"""
    source = element(position, settings.element)
    motion = settings.kind is Kind.MOTION
    if not motion:
        _needed(settings, source)
    whats = {"速度": "speed", "延遲": "delay"} if motion else {"死區": "band", "斜率": "slope"}
    results = {f"{source.name}_{what}": place for what, place in whats.items()}
    command, limits = settings.command, settings.uncertainty if motion else None
    others = [pick.variable for pick in (command, limits) if pick is not None]
    script = Script(position, [n + end for n in results for end in ("", ERROR_SUFFIX)], others)
    place = script.element(settings.element)
    given = None if command is None else script.element(command.index, command.variable)
    if motion:
        if given is None:
            times, late = script.literal(list(settings.times)), script.literal(settings.late)
        else:
            times, late = script.temporary("times"), script.temporary("late")
            changes = {} if settings.change is Change.ANY else {"change": settings.change}
            script.add(f"{times}, {late} = {script.call(command_times, given, **changes)}")
        arguments = [place, times, f"command_error={late}"]
        if limits is not None:
            arguments.append(f"uncertainty={script.element(limits.index, limits.variable)}")
        call, basis = script.call(measure_motion, *arguments), ""
    else:
        assert given is not None
        commands, positions, noise = given, place, script.literal(settings.noise)
        basis = ""
        if source.time is not None:
            rests = script.temporary("rests")
            script.add(f"{rests} = {script.call(resting_positions, place, given)}")
            commands, positions = f"{rests}.commands", f"{rests}.positions"
            if settings.noise is None:
                noise, basis = f"{rests}.noise", f"*{rests}.notes, "
        call = script.call(measure_dead_band, commands, positions, noise)
    result = script.temporary("result")
    script.add(f"{result} = {call}")
    for name, attribute in results.items():
        script.add(f'{name} = {result}.{attribute}.variable("{name}")')
        script.add(f'{name}{ERROR_SUFFIX} = {result}.{attribute}.margin("{name}{ERROR_SUFFIX}")')
    script.add(f'print({basis}*{result}.notes, sep="\\n")')
    return script.text()
