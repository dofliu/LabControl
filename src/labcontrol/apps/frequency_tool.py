"""運算工作台的頻域分析：波德圖、奈奎斯特圖、裕度與頻寬，以及對應的 Python 程式。不依賴 Qt。"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass

import numpy as np

from labcontrol.analysis.frequency import (
    FrequencyResponse,
    Margins,
    Nyquist,
    bandwidth,
    frequency_response,
    margins,
    nyquist,
)
from labcontrol.analysis.interconnection import feedback
from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.systems import LinearSystem, LinearSystemError, Stability
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.workbench import Chart, Outcome, Script, Trace

_MOST_LEVELS = 9  # 相位圖中最多畫出幾條 ±180 度的線
_WHOLE = 10.0  # 奈奎斯特圖的大小不超過這個值時顯示全部，否則只顯示 -1 附近


class Role(enum.Enum):
    LOOP = "開迴路（以負回授接回）"
    WHOLE = "整個系統（命令到輸出）"


class FrequencyUnit(enum.Enum):
    RADIANS = "rad/s"
    HERTZ = "Hz"


@dataclass(frozen=True)
class FrequencySettings:
    """``place`` 是輸出與輸入的編號，由 0 開始。"""

    role: Role = Role.LOOP
    unit: FrequencyUnit = FrequencyUnit.RADIANS
    place: tuple[int, int] = (0, 0)


# 加入工作區時接在系統名稱後面的文字
_FREQUENCY, _MAGNITUDE, _PHASE, CLOSED = "頻率", "倍率", "相位", "閉迴路"


def places(item: NamedSystem) -> tuple[tuple[int, int], ...]:
    """每一組輸出與輸入的編號。"""
    return tuple(np.ndindex(item.system.outputs, item.system.inputs))


def place_label(place: tuple[int, int]) -> str:
    output, given = place
    return f"輸入 {given + 1} 到輸出 {output + 1}"


def base_name(item: NamedSystem, place: tuple[int, int]) -> str:
    """結果的名稱的開頭；有多組輸入與輸出時加上編號。"""
    if item.system.d.size == 1:
        return item.name
    return "_".join([item.name, *(str(i + 1) for i in place)])


def analyse(item: NamedSystem, settings: FrequencySettings) -> Outcome:
    system = item.system.channel(*settings.place)
    response = frequency_response(system)
    found = _loop if settings.role is Role.LOOP else _whole
    return found(item, system, response, settings)


# --- 開迴路 ---


def _loop(
    item: NamedSystem,
    system: LinearSystem,
    response: FrequencyResponse,
    settings: FrequencySettings,
) -> Outcome:
    titles = _titles(settings)
    try:
        found, closed = margins(system), feedback(system)
    except LinearSystemError as error:  # 仍可查看開迴路的頻率響應
        return Outcome((), _bode(response, settings), titles, (), problem=str(error))
    charts = _bode(response, settings, found)
    notes = list(found.notes)
    curve = None
    try:
        curve = nyquist(system)
    except LinearSystemError as error:
        notes.append(f"沒有奈奎斯特圖：{error.reason}")
    else:
        chart, whole = _nyquist_chart(curve, found)
        charts = (*charts, chart)
        notes += [note for note in curve.notes if note not in notes]
        if not whole:
            notes.append("奈奎斯特圖只顯示 -1 附近，以滾輪縮小可以看到其餘的部分")
    base = base_name(item, settings.place)
    result = NamedSystem(f"{base}_{CLOSED}", closed, f"「{base}」以負回授接回")
    rows = _loop_rows(found, curve, closed, settings)
    return Outcome(
        (*_variables(base, response, settings), result), charts, titles, rows, tuple(notes)
    )


def _loop_rows(
    found: Margins, curve: Nyquist | None, closed: LinearSystem, settings: FrequencySettings
) -> tuple[tuple[str, ...], ...]:
    stable = found.closed_loop is Stability.STABLE

    def meaning(text: str) -> str:
        return text if stable else "閉迴路沒有穩定，僅供參考"

    def at(w: float) -> str:
        return _shown(_scaled(w, settings))

    rows = [("閉迴路", found.closed_loop.value, "", "")]
    limit = next((g for g in found.gains if g.factor == found.gain_margin), None)
    if limit is None:
        rows.append(("增益裕度", "∞", "", meaning("倍率增加時不會到達界線")))
    else:
        rows.append(
            (
                "增益裕度",
                _factor(limit.factor),
                at(limit.frequency),
                meaning("倍率最多可以增加為幾倍"),
            )
        )
    lowest = next((g for g in found.gains if g.factor == found.lowest_gain), None)
    if lowest is not None:
        text = meaning("倍率最少可以減少為幾倍")
        rows.append(("倍率的下限", _factor(lowest.factor), at(lowest.frequency), text))
    nearest = next((p for p in found.phases if p.margin == found.phase_margin), None)
    if nearest is None:
        rows.append(("相位裕度", "∞", "", meaning("倍率沒有經過 1")))
    else:
        text = meaning("最多可以再落後幾度" if nearest.margin >= 0 else "負值：超前時先到達界線")
        rows.append(("相位裕度", f"{_shown(nearest.margin)} 度", at(nearest.frequency), text))
    delay = "∞" if math.isinf(found.delay_margin) else f"{_shown(found.delay_margin)} s"
    rows.append(("延遲裕度", delay, "", meaning("最多可以增加的延遲")))
    peak = f"靈敏度的最大值 {_shown(found.sensitivity_peak)}"
    rows.append(("和 -1 的最短距離", _shown(found.distance), at(found.distance_frequency), peak))
    if curve is not None:
        turns = "沒有定義" if curve.encirclements is None else str(curve.encirclements)
        text = f"逆時針為正；開迴路有 {curve.open_unstable} 個不穩定的極點"
        rows.append(("圍繞 -1 的圈數", turns, "", text))
    if stable:
        rows += _bandwidth_rows(closed, settings, "閉迴路的")[0]
    if len(found.gains) > 1:
        rows += [
            ("相位是 ±180 度", _factor(g.factor), at(g.frequency), "倍率乘上這個值時到達界線")
            for g in found.gains
        ]
    if len(found.phases) > 1:
        rows += [
            (
                "倍率是 1",
                f"{_shown(p.phase)} 度",
                at(p.frequency),
                f"相位裕度 {_shown(p.margin)} 度",
            )
            for p in found.phases
        ]
    return tuple(rows)


# --- 整個系統 ---


def _whole(
    item: NamedSystem,
    system: LinearSystem,
    response: FrequencyResponse,
    settings: FrequencySettings,
) -> Outcome:
    rows = [("穩定性", system.stability.value, "", "")]
    more, notes, mark = _bandwidth_rows(system, settings)
    return Outcome(
        _variables(base_name(item, settings.place), response, settings),
        _bode(response, settings, extra=mark),
        _titles(settings),
        tuple(rows + more),
        tuple(notes),
    )


def _bandwidth_rows(
    system: LinearSystem, settings: FrequencySettings, prefix: str = ""
) -> tuple[list[tuple[str, ...]], list[str], tuple[Trace, ...]]:
    """表格的各列、需要注意的事，以及圖上頻寬的位置。"""
    try:
        found = bandwidth(system)
        steady = float(system.steady_gain[0, 0])
    except LinearSystemError as error:
        return [(f"{prefix}頻寬", "—", "", error.reason)], [], ()
    size = f"{_shown(abs(steady))} 倍"
    rows = [(f"{prefix}穩態倍率", size, "0", "" if steady > 0 else "輸出的方向相反")]
    at = _shown(_scaled(found.frequency, settings))
    mark: tuple[Trace, ...] = ()
    if math.isinf(found.frequency):
        rows.append((f"{prefix}頻寬", "∞", "", "倍率沒有降到穩態的 0.707 倍"))
    else:
        text = "倍率降到穩態的 0.707 倍"
        rows.append((f"{prefix}頻寬", f"{at} {settings.unit.value}", "", text))
        level = 20 * math.log10(abs(steady) * found.ratio)
        if found.frequency > 0:
            place = np.array([_scaled(found.frequency, settings)])
            mark = (Trace("頻寬", place, np.array([level]), marks=True, layer=1),)
    if found.peak > 1 + 1e-9:
        peak_at = _shown(_scaled(found.peak_frequency, settings))
        rows.append((f"{prefix}共振", _factor(found.peak), peak_at, "最大的倍率是穩態的幾倍"))
    else:
        rows.append((f"{prefix}共振", "沒有", "", "倍率不超過穩態的倍率"))
    return rows, list(found.notes), mark


# --- 圖 ---


def _bode(
    response: FrequencyResponse,
    settings: FrequencySettings,
    found: Margins | None = None,
    extra: tuple[Trace, ...] = (),
) -> tuple[Chart, Chart]:
    x = _scaled(response.frequency, settings)
    decibels = np.where(response.values == 0, np.nan, response.decibels)
    sizes, phases = [Trace("倍率", x, decibels)], [Trace("相位", x, response.phase)]
    if found is not None:
        ends = np.array([x[0], x[-1]])
        sizes.append(Trace("0 dB", ends, np.zeros(2), layer=-1))
        for i, level in enumerate(_half_turns(response.phase)):
            line = Trace("±180 度", ends, np.full(2, level), joined=i > 0, layer=-1)
            phases.append(line)
        # 頻率 0 與無限大不能畫在對數的橫軸上，只列在表格。
        gains = [g for g in found.gains if 0 < g.frequency < math.inf]
        at = np.array([g.frequency for g in gains])
        if len(at):
            place = _scaled(at, settings)
            heights = np.array([-g.decibels for g in gains])
            sizes.append(Trace("相位是 ±180 度", place, heights, marks=True, layer=1))
            near = np.interp(np.log(at), np.log(response.frequency), _filled(response.phase))
            phases.append(Trace("增益裕度", place, _odd_half_turn(near), marks=True, layer=1))
        at = np.array([p.frequency for p in found.phases])
        if len(at):
            place = _scaled(at, settings)
            sizes.append(Trace("倍率是 1", place, np.zeros(len(at)), marks=True, layer=1))
            angles = np.array([p.phase for p in found.phases])
            phases.append(Trace("相位裕度", place, angles, marks=True, layer=1))

    def chart(title: str, unit: str, traces: list[Trace]) -> Chart:
        label = f"頻率 ({settings.unit.value})"
        return Chart(tuple(traces), label, f"{title} ({unit})", title=title, log_x=True)

    return chart("倍率", "dB", [*sizes, *extra]), chart("相位", "deg", phases)


def _filled(phase: np.ndarray) -> np.ndarray:
    """倍率是 0 而沒有相位的頻率，使用前一個的相位。"""
    known = np.flatnonzero(np.isfinite(phase))
    if not len(known):
        return np.zeros(len(phase))
    return phase[known[np.maximum(np.searchsorted(known, np.arange(len(phase)), "right") - 1, 0)]]


def _odd_half_turn(phase: np.ndarray) -> np.ndarray:
    """最接近的 180 度的奇數倍。"""
    return 360 * np.round((phase - 180) / 360) + 180


def _half_turns(phase: np.ndarray) -> list[float]:
    """曲線範圍內 180 度的奇數倍；沒有時是最接近曲線的一個，才看得出還差多少。"""
    known = phase[np.isfinite(phase)]
    if not len(known):
        return []
    low, high = known.min(), known.max()
    levels = [
        360.0 * k + 180
        for k in range(math.ceil((low - 180) / 360), math.floor((high - 180) / 360) + 1)
    ]
    if not levels:
        ends = np.array([low, high])
        near = _odd_half_turn(ends)
        levels = [float(near[np.abs(near - ends).argmin()])]
    return levels[-_MOST_LEVELS:]


def _nyquist_chart(curve: Nyquist, found: Margins) -> tuple[Chart, bool]:
    """第二項表示一開始是否看得到不含圓弧的全部曲線。"""
    values, detour = curve.values, curve.detour
    middle = len(values) // 2
    # 連續系統的最後一點是頻率無限大，由它回到負的頻率。
    if np.isinf(curve.points[-1]):
        middle = (len(values) - 1) // 2
        values = np.concatenate([values[-1:], values])
        detour = np.concatenate([detour[-1:], detour])
        middle += 1
    straight = np.where(detour, complex(math.nan, math.nan), values)
    traces = [
        _path("頻率大於 0", straight[middle:]),
        _path("頻率小於 0", straight[: middle + 1]),
    ]
    if detour.any():  # 包含兩端相鄰的點，才會和其他部分相連
        wide = detour | np.append(detour[1:], False) | np.append(False, detour[:-1])
        traces.append(_path("繞過極點", np.where(wide, values, complex(math.nan, math.nan))))
    traces.append(_path("單位圓", np.exp(1j * np.linspace(0, 2 * math.pi, 361))))
    traces.append(Trace("-1", np.array([-1.0]), np.zeros(1), marks=True, layer=2, cross=True))

    size = np.abs(straight[np.isfinite(straight)])
    largest = float(size.max(initial=0.0))
    if largest <= _WHOLE:
        x, y = straight.real, straight.imag
        x_low, x_high = min(-1.0, np.nanmin(x, initial=-1)), max(1.0, np.nanmax(x, initial=1))
        tall = max(1.0, float(np.nanmax(np.abs(y), initial=1)))
    else:
        near = [1 / g.factor for g in found.gains if 1 / g.factor <= _WHOLE]
        tall = max([2.0, *near])
        x_low, x_high = -tall, tall
    room = 0.1 * max(x_high - x_low, 2 * tall)
    focus = (float(x_low - room), float(x_high + room), -tall - room, tall + room)
    chart = Chart(tuple(traces), "實部", "虛部", title="奈奎斯特圖", focus=focus)
    return chart, largest <= _WHOLE


def _path(name: str, values: np.ndarray) -> Trace:
    return Trace(name, values.real, values.imag, path=True)


# --- 共用的部分 ---


def _scaled(frequency: np.ndarray | float, settings: FrequencySettings) -> np.ndarray | float:
    """由 rad/s 換成選擇的單位。"""
    return frequency / (2 * math.pi) if settings.unit is FrequencyUnit.HERTZ else frequency


def _titles(settings: FrequencySettings) -> tuple[str, ...]:
    return "項目", "數值", f"頻率 ({settings.unit.value})", "說明"


def _shown(value: float) -> str:
    return "∞" if math.isinf(value) else f"{float(value) + 0.0:.6g}"


def _factor(value: float) -> str:
    return f"{_shown(value)} 倍（{20 * math.log10(value) + 0.0:.4g} dB）"


def _variables(
    base: str, response: FrequencyResponse, settings: FrequencySettings
) -> tuple[Variable, ...]:
    note = f"「{base}」的頻率響應"
    hertz = settings.unit is FrequencyUnit.HERTZ
    return (
        Variable(
            f"{base}_{_FREQUENCY}",
            response.hertz if hertz else response.frequency,
            settings.unit.value,
            note=note,
        ),
        Variable(f"{base}_{_MAGNITUDE}", response.magnitude, "1", note=note),
        Variable(f"{base}_{_PHASE}", response.phase, "deg", note=note),
    )


# --- 對應的 Python 程式 ---


def program(item: NamedSystem, settings: FrequencySettings) -> str:
    """和 ``analyse`` 得到相同變數的程式。"""
    base = base_name(item, settings.place)
    names = [f"{base}_{end}" for end in (_FREQUENCY, _MAGNITUDE, _PHASE)]
    closed = f"{base}_{CLOSED}"
    script = Script(None, (*names, closed), (item,))
    system = item.name
    if item.system.d.size > 1:
        system = script.temporary("part")
        script.add(f"{system} = {item.name}.channel{settings.place!r}  # 輸出與輸入的編號")
    response = script.temporary("response")
    script.add(f"{response} = {script.call(frequency_response, system)}")
    hertz = settings.unit is FrequencyUnit.HERTZ
    fields = ("hertz" if hertz else "frequency", "magnitude", "phase")
    units = (settings.unit.value, "1", "deg")
    for name, field, unit in zip(names, fields, units, strict=True):
        script.add(f"{name} = {script.use(Variable)}({name!r}, {response}.{field}, {unit!r})")
    if settings.role is Role.LOOP:
        found, curve = script.temporary("found"), script.temporary("curve")
        script.add(f"{closed} = {script.call(feedback, system)}")
        script.add(f"{found} = {script.call(margins, system)}")
        script.add(f'print("閉迴路", {found}.closed_loop.value)')
        script.add(f'print("增益裕度", {found}.gain_margin, "下限", {found}.lowest_gain)')
        script.add(f'print("相位裕度（度）", {found}.phase_margin)')
        script.add(f'print("延遲裕度（秒）", {found}.delay_margin)')
        script.add(f'print("和 -1 的最短距離", {found}.distance)')
        script.add(f'print(*{found}.notes, sep="\\n")')
        script.add(f"{curve} = {script.call(nyquist, system)}")
        script.add(f'print("圍繞 -1 的圈數", {curve}.encirclements)')
    elif not item.system.channel(*settings.place).stable:
        script.add("# 系統沒有穩定，不能計算頻寬")
    else:
        found = script.temporary("found")
        script.add(f"{found} = {script.call(bandwidth, system)}")
        script.add(f'print("頻寬（rad/s）", {found}.frequency, "共振", {found}.peak)')
        script.add(f'print(*{found}.notes, sep="\\n")')
    return script.text()
