"""運算工作台的系統識別：由輸入與輸出的紀錄估計系統，並以另一組資料檢查。不依賴 Qt。"""

from __future__ import annotations

import enum
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from itertools import product
from typing import Any

import numpy as np

from labcontrol.analysis.fitting import aligned
from labcontrol.analysis.frequency import FrequencyResponse, frequency_response
from labcontrol.analysis.identification import (
    EstimatedPole,
    Identification,
    Validation,
    identify_state_space,
    identify_transfer_function,
    validate,
)
from labcontrol.analysis.interpolation import select_time
from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.systems import LinearSystemError
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.frequency_tool import FrequencySettings, bode
from labcontrol.apps.system_tool import pair_text
from labcontrol.apps.time_response_tool import held, looks_like_command, usual_command
from labcontrol.apps.workbench import (
    Chart,
    Outcome,
    Pick,
    Script,
    SettingsError,
    Trace,
    labelled,
    number,
    unit_ratio,
)
from labcontrol.core.errors import LabControlError
from labcontrol.core.units import Temperature

TITLES = ("項目", "數值", "標準差", "單位", "說明")
# 加入工作區時接在輸出名稱後面的文字
_MODEL, _CONTINUOUS, _SIMULATED, _RESIDUAL, _CHECKED = "識別", "識別_連續", "模擬", "殘差", "檢查"
_TIME = "時間 (s)"
_SHARE = 2 / 3  # 沒有指定時，紀錄的前面這個比例用於識別，其餘用於檢查


class Shape(enum.Enum):
    TRANSFER = "轉移函數"
    MATRICES = "狀態空間"


class Check(enum.Enum):
    """以哪些資料檢查。"""

    LATER = "同一份紀錄的後段"
    OTHER = "另一份紀錄"
    NOTHING = "不檢查"


@dataclass(frozen=True, eq=False)
class IdentifySettings:
    """``element`` 是輸出的元素，``command`` 是輸入。

    ``zeros`` 是 None 時比極點少一個；它和 ``delay``（秒）只用於轉移函數，``feedthrough`` 只用於
    狀態空間。``until`` 是識別使用到幾秒，之後的資料用於檢查；``other_output`` 與 ``other_input``
    是另一份紀錄。

    ``more_outputs`` 與 ``more_inputs`` 是其他的輸出與輸入，只用於狀態空間；``more_checks`` 依序是
    它們在另一份紀錄中的對應，先輸出、後輸入，None 表示還沒有選擇。
    """

    element: tuple[int, ...] = ()
    command: Pick | None = None
    shape: Shape = Shape.TRANSFER
    order: int = 2
    zeros: int | None = None
    delay: float = 0.0
    feedthrough: bool = False
    offset: bool = True
    check: Check = Check.LATER
    until: float | None = None
    other_output: Pick | None = None
    other_input: Pick | None = None
    more_outputs: tuple[Pick, ...] = ()
    more_inputs: tuple[Pick, ...] = ()
    more_checks: tuple[Pick | None, ...] = ()


# --- 自動選擇變數 ---


def usual_input(
    output: Variable, every: Sequence[Pick], together: Sequence[Variable] = ()
) -> int | None:
    """時刻和輸出相同的變數中最像輸入的一個；分不出來時是 None。"""
    same = [i for i, pick in enumerate(every) if _same_time(pick.variable, output)]
    likely = usual_command(output, [every[i] for i in same], together)
    if likely is not None:
        return same[likely]
    others = [i for i in same if every[i].variable is not output]
    chosen = [i for i in others if any(every[i].variable is v for v in together)]
    if chosen:
        return chosen[0]
    return others[0] if len(others) == 1 else None


def recorded_with(output: Variable, every: Sequence[Pick]) -> list[Pick]:
    """和輸出一起記錄的資料：時刻相同。"""
    return [pick for pick in every if _same_time(pick.variable, output)]


def usual_checks(
    outputs: Sequence[Pick],
    inputs: Sequence[Pick],
    every: Sequence[Pick],
    together: Sequence[Variable] = (),
) -> tuple[Pick, ...] | None:
    """另一份紀錄中對應的輸出與輸入，先輸出、後輸入：單位須相同，全部的時刻也相同；沒有時是 None。

    單位相同的有好幾個時，依 ``every`` 的順序對應，因為兩次記錄的順序通常相同。
    """
    wanted = [*outputs, *inputs]
    if not outputs or not inputs:
        return None
    left = [p for p in every if not any(p.variable is w.variable for w in wanted)]
    acts = {id(p): looks_like_command(p.value) for p in left}
    places = {(id(p.variable), p.index): i for i, p in enumerate(every)}

    def doubt(role: int, pick: Pick) -> tuple[bool, bool]:
        is_input = role >= len(outputs)
        chosen = any(pick.variable is v for v in together)
        return not chosen, acts[id(pick)] is not is_input

    order = sorted(
        range(len(wanted)), key=lambda i: places.get((id(wanted[i].variable), wanted[i].index), i)
    )
    best: tuple[tuple[int, int], tuple[Pick, ...]] | None = None
    while left:
        record = recorded_with(left[0].variable, left)
        left = [p for p in left if not any(p is r for r in record)]
        found: dict[int, Pick] = {}
        for i in order:
            fitting = [p for p in record if _same_kind(p.variable, wanted[i].variable)]
            if not fitting:
                break
            found[i] = min(fitting, key=lambda p: (*doubt(i, p), p.index != wanted[i].index))
            record = [p for p in record if p is not found[i]]
        else:
            doubts = [doubt(i, p) for i, p in found.items()]
            total = sum(d[0] for d in doubts), sum(d[1] for d in doubts)
            if best is None or total < best[0]:
                best = total, tuple(found[i] for i in range(len(wanted)))
    return None if best is None else best[1]


def _same_time(one: Variable, other: Variable) -> bool:
    return one.time is not None and np.array_equal(one.time, other.time)


def _same_kind(one: Variable, other: Variable) -> bool:
    return (one.unit, one.temperature) == (other.unit, other.temperature)


# --- 計算 ---


def analyse(output: Variable, settings: IdentifySettings) -> Outcome:
    outs, ins = _signals(output, settings)
    record = _Record(tuple(p.value for p in outs), tuple(p.value for p in ins))
    others = _other(outs, settings)
    checked = None
    if others is not None:
        checked = _Record(*(tuple(p.value for p in part) for part in others))
    source = record.outputs[0]
    if settings.check is Check.LATER:
        stop, start = _split(source, settings.until)
    try:
        aligned([*record.outputs, *record.inputs])  # 時刻不同時，不可用輸出的時刻切開輸入
        used = record
        if settings.check is Check.LATER:
            used = record.section(source.time <= stop)
            checked = record.section(source.time >= start)
        found = _identify(settings, settings.order, used)
    except LabControlError as error:  # 仍可查看資料，才知道如何修改設定
        charts = (*_overlays(_MODEL, record.outputs), *_input_charts(record.inputs))
        return Outcome((), charts, TITLES, (), problem=str(error))
    check, notes = None, [*found.notes]
    if checked is None:
        notes.append("沒有以另一組資料檢查：階數太高時，識別所用的資料仍然會符合得很好")
    else:
        try:
            check = validate(found, checked.outputs, checked.inputs)
        except LabControlError as error:
            notes.append(f"沒有完成檢查：{error.reason}")
        else:
            notes += [f"檢查的資料：{note}" for note in check.notes]
    trials = [_trial(settings, order, used, checked) for order in range(1, settings.order)]
    trials.append((settings.order, found, check, ""))
    best = min((t for t in trials if t[1] is not None), key=lambda t: t[1].criterion)
    if best[0] < settings.order:
        notes.append(f"{best[0]} 階的 BIC 較小，較簡單的模型可能已經足夠")
    systems, more = _systems(record, found, settings)
    return Outcome(
        (*systems, *_variables(record, found, check)),
        _charts(record, used, checked, found, check, trials),
        TITLES,
        tuple(_rows(record, found, check, trials, settings)),
        tuple([*notes, *more]),
    )


@dataclass(frozen=True, eq=False)
class _Record:
    """一起記錄的輸出與輸入，都已經取出一個元素。"""

    outputs: tuple[Variable, ...]
    inputs: tuple[Variable, ...]

    @property
    def single(self) -> bool:
        return len(self.outputs) == len(self.inputs) == 1

    def section(self, inside: np.ndarray) -> _Record:
        return _Record(
            tuple(_section(v, inside) for v in self.outputs),
            tuple(_section(v, inside) for v in self.inputs),
        )


# 階數、結果與檢查；不能識別時是 None，並附上原因
_Trial = tuple[int, Identification | None, Validation | None, str]


def _signals(output: Variable, settings: IdentifySettings) -> tuple[list[Pick], list[Pick]]:
    """全部的輸出與輸入，第一個是主要的；轉移函數只有各一個。"""
    if settings.command is None:
        raise SettingsError(
            "還沒有選擇輸入",
            fix="選擇和輸出一起記錄的輸入，例如馬達的電壓或加熱器的功率；兩者的時刻須相同",
        )
    outs, ins = [Pick(output, settings.element)], [settings.command]
    if settings.shape is Shape.MATRICES:
        outs += settings.more_outputs
        ins += settings.more_inputs
    _distinct([*outs, *ins], "只勾選一次，並分清楚它是輸出還是輸入")
    names = [p.value.name for p in outs]
    for name in names:
        if names.count(name) > 1:
            raise SettingsError(f"有兩個輸出的名稱都是「{name}」", fix="在工作區修改其中一個的名稱")
    return outs, ins


def _distinct(picks: Sequence[Pick], fix: str) -> None:
    seen = set()
    for pick in picks:
        key = id(pick.variable), pick.index
        if key in seen:
            raise SettingsError(f"「{pick.value.name}」選擇了兩次", fix=fix)
        seen.add(key)


def _other(
    outs: Sequence[Pick], settings: IdentifySettings
) -> tuple[list[Pick], list[Pick]] | None:
    """用於檢查的另一份紀錄，順序和識別的相同。"""
    if settings.check is not Check.OTHER:
        return None
    more: list[Pick | None] = []
    if settings.shape is Shape.MATRICES:
        count = len(settings.more_outputs) + len(settings.more_inputs)
        more = [*settings.more_checks, *[None] * count][:count]
    split = len(outs) - 1
    chosen = [settings.other_output, *more[:split], settings.other_input, *more[split:]]
    known = [p for p in chosen if p is not None]
    if len(known) < len(chosen):
        what = "輸出" if None in chosen[: len(outs)] else "輸入"
        raise SettingsError(
            f"還沒有選擇檢查的{what}",
            fix="選擇另外一次記錄的輸出與輸入；只有一份紀錄時，改用「同一份紀錄的後段」",
        )
    for one in known[: len(outs)]:
        if any(one.variable is p.variable and one.index == p.index for p in outs):
            raise SettingsError(
                f"檢查的輸出和識別的都是「{one.value.name}」",
                fix="選擇沒有參與識別的紀錄；只有一份紀錄時，改用「同一份紀錄的後段」",
            )
    _distinct(known, "檢查的每一項各選擇不同的資料")
    return known[: len(outs)], known[len(outs) :]


def _split(source: Variable, until: float | None) -> tuple[float, float]:
    """識別所用的最後一個時刻，以及檢查所用的第一個時刻。"""
    time = source.time
    assert time is not None
    if until is None:
        count = round(len(time) * _SHARE)
    else:
        room = 1e-9 * (time[-1] - time[0]) / max(len(time) - 1, 1)  # 和取出一段時間的規則相同
        count = int(np.count_nonzero(time <= until + room))
    if not 0 < count < len(time):
        if until is None:
            raise SettingsError(f"「{source.name}」只有 {len(time)} 筆", fix="選擇較長的紀錄")
        raise SettingsError(
            f"識別使用到 {until:.6g} 秒，沒有把紀錄分成兩段",
            fix=f"填入 {time[0]:.6g} 到 {time[-1]:.6g} 秒之間的時刻，之後的資料用於檢查",
        )
    return float(time[count - 1]), float(time[count])


def _section(variable: Variable, inside: np.ndarray) -> Variable:
    assert variable.time is not None
    return replace(variable, values=variable.values[inside], time=variable.time[inside])


def _call(settings: IdentifySettings, order: int) -> tuple[Callable[..., Identification], Any]:
    """識別的函式與設定，只包含和預設不同的項目。"""
    options: dict[str, Any] = {} if settings.offset else {"offset": False}
    if settings.shape is Shape.MATRICES:
        if settings.feedthrough:
            options["feedthrough"] = True
        return identify_state_space, options
    if settings.zeros is not None:
        zeros = settings.zeros
        options["zeros"] = zeros if order == settings.order else min(zeros, order)
    if settings.delay:
        options["delay"] = settings.delay
    return identify_transfer_function, options


def _identify(settings: IdentifySettings, order: int, record: _Record) -> Identification:
    function, options = _call(settings, order)
    if settings.shape is Shape.TRANSFER:
        return function(record.outputs[0], record.inputs[0], order, **options)
    return function(record.outputs, record.inputs, order, **options)


def _trial(
    settings: IdentifySettings, order: int, used: _Record, checked: _Record | None
) -> _Trial:
    try:
        found = _identify(settings, order, used)
    except LabControlError as error:
        return order, None, None, error.reason
    if checked is None:
        return order, found, None, ""
    try:
        return order, found, validate(found, checked.outputs, checked.inputs), ""
    except LabControlError:  # 選擇的階數已經說明原因
        return order, found, None, ""


# --- 加入工作區的結果 ---


def _systems(
    record: _Record, found: Identification, settings: IdentifySettings
) -> tuple[tuple[NamedSystem, ...], list[str]]:
    given, taken = (_listed(part) for part in (record.inputs, record.outputs))
    note = f"由{given}到{taken}識別，{settings.order} 階"
    notes = []
    if not record.single:
        notes.append(f"系統的輸入依序是{given}，輸出依序是{taken}")
    if found.delay:
        text = f"延遲 {found.delay:.6g} 秒沒有包含在系統內"
        note += f"，另有{text}"
        notes.append(f"{text}，用於整定或模擬時須另外加入")
    base = record.outputs[0].name
    systems = [NamedSystem(f"{base}_{_MODEL}", found.system, note)]
    try:
        same = NamedSystem(f"{base}_{_CONTINUOUS}", found.continuous(), f"{note}，換成連續")
        systems.append(same)
    except LabControlError as error:
        notes.append(f"沒有連續的系統：{error.reason}")
    units = [v.unit for v in (*record.inputs, *record.outputs) if v.unit not in (None, "1")]
    if units:
        listed = "、".join(dict.fromkeys(units))
        notes.append(f"係數使用紀錄的單位（{listed}），和其他系統或模組一起使用時須一致")
    return tuple(systems), notes


def _listed(variables: Sequence[Variable]) -> str:
    return "、".join(f"「{v.name}」" for v in variables)


def _variables(
    record: _Record, found: Identification, check: Validation | None
) -> Iterable[Variable]:
    for i, source in enumerate(record.outputs):
        base, text = source.name, "只由輸入計算的輸出"
        yield replace(found.simulated[i], name=f"{base}_{_SIMULATED}", note=f"識別的系統{text}")
        text = "量測減去模擬"
        note = f"識別所用的資料，{text}"
        yield replace(found.residual[i], name=f"{base}_{_RESIDUAL}", note=note)
        if check is not None:
            text = "以沒有參與識別的輸入計算的輸出"
            yield replace(check.simulated[i], name=f"{base}_{_CHECKED}", note=f"識別的系統{text}")


# --- 表格 ---


def _rows(
    record: _Record,
    found: Identification,
    check: Validation | None,
    trials: Sequence[_Trial],
    settings: IdentifySettings,
) -> Iterable[tuple[str, ...]]:
    # 共軛的一對只列一次；最慢的在最前面
    poles = [p for p in found.poles if p.pole.imag >= 0]
    poles.sort(key=lambda p: -abs(p.pole))
    for i, pole in enumerate(poles):
        yield f"極點 {i + 1}" if len(poles) > 1 else "極點", *_pole(pole)
    text = "輸入固定不變時，輸出的變化和輸入的比值"
    if not record.single:
        text += "，其他的輸入不變"
    for (o, source), (i, command) in product(enumerate(record.outputs), enumerate(record.inputs)):
        gain, spread = found.steady_gain[o, i], found.steady_gain_deviation[o, i]
        name = "穩態增益" if record.single else f"穩態增益：{command.name} → {source.name}"
        yield name, _shown(gain), _spread(spread), unit_ratio(source.unit, command.unit), text
    # 有多個輸出時，各列加上輸出的名稱
    outputs = [
        (i, v.unit or "", "" if len(record.outputs) == 1 else f"：{v.name}")
        for i, v in enumerate(record.outputs)
    ]
    if settings.offset:
        for i, unit, of in outputs:
            text = "輸入是 0 而且穩定時的輸出"
            yield f"輸出的偏移{of}", number(found.offset[i]), "", unit, text
    for i, unit, of in outputs:
        text = f"識別所用的資料，符合 {number(found.fit[i])}%；100% 是完全相同，0% 和平均值一樣"
        yield f"識別的殘差{of}", number(found.residual_std[i]), "", unit, text
    if check is not None:
        for i, unit, of in outputs:
            text = f"沒有參與識別的資料，符合 {number(check.fit[i])}%；和識別的殘差相近時較可靠"
            yield f"檢查的殘差{of}", number(check.residual_std[i]), "", unit, text
    for order, trial, again, reason in trials:
        if trial is None:
            yield f"{order} 階", "—", "", "", reason
            continue
        for i, unit, of in outputs:
            text = f"識別的殘差；BIC {number(trial.criterion)}，較小的較適合"
            if again is not None:
                text += f"；檢查的殘差 {number(again.residual_std[i])}"
            yield f"{order} 階{of}", number(trial.residual_std[i]), "", unit, text
    if found.numerator_deviation is not None and found.denominator_deviation is not None:
        ratio = unit_ratio(record.outputs[0].unit, record.inputs[0].unit)
        yield from _coefficients("分子", found.system.numerator, found.numerator_deviation, ratio)
        bottom = _coefficients("分母", found.system.denominator, found.denominator_deviation, "")
        yield from list(bottom)[1:]  # 第一個固定是 1


def _pole(found: EstimatedPole) -> tuple[str, str, str, str]:
    """數值、標準差、單位與說明，以相同衰減的連續極點表示。"""
    z, s = found.pole, found.equivalent
    place = f"z 平面的 {pair_text(z)}"
    if z == 0 or (z.real < 0 and not z.imag):
        text = "相當於一個取樣週期的延遲" if z == 0 else "每次取樣正負交替，沒有對應的連續極點"
        return pair_text(z), _spread(found.real_deviation), "", f"{place}，{text}"
    if s.imag:
        spread = f"{_spread(found.equivalent_real_deviation)}，"
        spread += f"{_spread(found.equivalent_imag_deviation)}（虛部）"
        size = abs(s)
        text = f"自然頻率 {number(size)} rad/s，阻尼比 {number(-s.real / size)}；{place}"
        return pair_text(s), spread, "rad/s", text
    spread = _spread(found.equivalent_real_deviation)
    text = f"時間常數 {number(-1 / s.real)} s；{place}" if s.real < 0 else place
    return pair_text(s), spread, "rad/s", text


def _coefficients(
    name: str, values: np.ndarray, spread: np.ndarray, unit: str
) -> Iterable[tuple[str, ...]]:
    top = len(values) - 1
    for i, (value, deviation) in enumerate(zip(values, spread, strict=True)):
        text = f" z^{top - i} 的係數" if i < top else "的常數項"
        yield f"{name}{text}", number(value), _spread(deviation), unit, ""


def _spread(value: float) -> str:
    return "無法決定" if not math.isfinite(value) else f"{value:.2g}"


def _shown(value: float) -> str:
    return number(value) if math.isfinite(value) else "—"


# --- 圖 ---


def _charts(
    record: _Record,
    used: _Record,
    checked: _Record | None,
    found: Identification,
    check: Validation | None,
    trials: Sequence[_Trial],
) -> tuple[Chart, ...]:
    charts = _overlays(_MODEL, used.outputs, found)
    if checked is not None:
        charts += _overlays(_CHECKED, checked.outputs, check)
    for unit, places in _by_unit(record.outputs):
        rest = []
        for i in places:
            of = "" if len(record.outputs) == 1 else f"：{record.outputs[i].name}"
            for name, result in ((_MODEL, found), (_CHECKED, check)):
                if result is not None:
                    part = result.residual[i]
                    rest.append(Trace(f"{name}{of}", part.time, part.values))
        title = _title(_RESIDUAL, record.outputs, places)
        charts.append(Chart(tuple(rest), _TIME, labelled(_RESIDUAL, unit), title=title))
    if len(trials) > 1:
        charts.append(_order_chart(trials, record.outputs))
    charts += _frequency_charts(found, record)
    charts += _input_charts(record.inputs)
    return tuple(charts)


def _by_unit(variables: Sequence[Variable]) -> list[tuple[str | None, list[int]]]:
    """單位相同的畫在同一張圖：單位，以及各變數的編號。"""
    found: dict[tuple[str, Temperature | None], list[int]] = {}
    for i, v in enumerate(variables):
        found.setdefault((v.unit or "1", v.temperature), []).append(i)
    return [(variables[places[0]].unit, places) for places in found.values()]


def _title(title: str, variables: Sequence[Variable], places: Sequence[int]) -> str:
    """分成好幾張圖時，加上變數的名稱。"""
    if len(places) == len(variables):
        return title
    return f"{title}：{'、'.join(variables[i].name for i in places)}"


def _axis(variables: Sequence[Variable], places: Sequence[int]) -> str:
    return labelled("、".join(variables[i].name for i in places), variables[places[0]].unit)


def _overlays(
    title: str, sources: Sequence[Variable], found: Validation | None = None
) -> list[Chart]:
    charts = []
    for _, places in _by_unit(sources):
        traces = []
        for i in places:
            traces.append(Trace(sources[i].name, sources[i].time, _finite(sources[i])))
            if found is not None:
                name = _SIMULATED if len(sources) == 1 else f"{_SIMULATED}：{sources[i].name}"
                simulated = found.simulated[i]
                traces.append(Trace(name, simulated.time, simulated.values, layer=1))
        shown = _title(title, sources, places)
        charts.append(Chart(tuple(traces), _TIME, _axis(sources, places), title=shown))
    return charts


def _input_charts(commands: Sequence[Variable]) -> list[Chart]:
    charts = []
    for _, places in _by_unit(commands):
        given = [Trace(v.name, *held(v.time, _finite(v))) for v in (commands[i] for i in places)]
        shown = _title("輸入", commands, places)
        charts.append(Chart(tuple(given), _TIME, _axis(commands, places), title=shown))
    return charts


def _finite(variable: Variable) -> np.ndarray:
    return np.where(np.isfinite(variable.values), variable.values, np.nan)


def _order_chart(trials: Sequence[_Trial], outputs: Sequence[Variable]) -> Chart:
    """有多個輸出時單位可能不同，因此改為和各輸出的變化相比。"""
    single = len(outputs) == 1

    def marks(name: str, output: int, found: list[tuple[int, Validation | None]]) -> list[Trace]:
        known = [
            (order, v.residual_std[0] if single else 100 - v.fit[output])
            for order, v in found
            if v is not None
        ]
        x, y = np.array(known, float).reshape(-1, 2).T
        name = name if single else f"{name}：{outputs[output].name}"
        return [Trace(name, x, y, marks=True)] if len(x) else []

    traces = []
    for i in range(len(outputs)):
        traces += marks(_MODEL, i, [(t[0], t[1]) for t in trials])
        traces += marks(_CHECKED, i, [(t[0], t[2]) for t in trials])
    label = labelled("殘差的標準差", outputs[0].unit) if single else "殘差和輸出變化的比值 (%)"
    return Chart(tuple(traces), "階數", label, logarithmic=False, title="階數的比較")


def _frequency_charts(found: Identification, record: _Record) -> tuple[Chart, ...]:
    """包含延遲的頻率響應；倍率另外畫出加減一倍標準差的範圍。每一對輸入與輸出各一組曲線。"""
    pairs = []
    for (o, source), (i, command) in product(enumerate(record.outputs), enumerate(record.inputs)):
        try:
            response = frequency_response(found.system.channel(o, i))
        except LinearSystemError:
            continue
        w, size = response.frequency, np.abs(response.values)
        spread = found.frequency_response(w)[1][:, o, i]
        with np.errstate(all="ignore"):
            low, high = (
                20 * np.log10(np.where(v > 0, v, np.nan)) for v in (size - spread, size + spread)
            )
        low, high = (np.where(np.isfinite(v), v, np.nan) for v in (low, high))
        band = "± 標準差"
        # 有多對時，範圍和自己的曲線使用相同的顏色
        extra = (
            Trace(band, w, low, joined=not record.single, layer=-1),
            Trace(band, w, high, joined=True, layer=-1),
        )
        lag = w * found.delay
        late = FrequencyResponse(
            w, response.values * np.exp(-1j * lag), response.phase - np.degrees(lag)
        )
        charts = bode(late, FrequencySettings(), extra=extra)
        if record.single:
            return charts
        name = f"{command.name} → {source.name}"
        pairs.append(
            [replace(c, traces=(replace(c.traces[0], name=name), *c.traces[1:])) for c in charts]
        )
    return tuple(
        replace(same[0], traces=tuple(t for c in same for t in c.traces))
        for same in zip(*pairs, strict=True)
    )


# --- 對應的 Python 程式 ---


def program(output: Variable, settings: IdentifySettings) -> str:
    """和 ``analyse`` 得到相同變數的程式。"""
    outs, ins = _signals(output, settings)
    other = _other(outs, settings)
    source, bases = outs[0].value, [p.value.name for p in outs]
    system, continuous = (f"{source.name}_{last}" for last in (_MODEL, _CONTINUOUS))
    lasts = (_SIMULATED, _RESIDUAL, _CHECKED)
    results = [system, continuous, *(f"{base}_{last}" for base in bases for last in lasts)]
    given = [*outs, *ins]
    again = [] if other is None else [*other[0], *other[1]]
    script = Script(output, results, [p.variable for p in [*given[1:], *again]])
    single = len(given) == 2

    def arguments(names: Sequence[str]) -> str:
        if single:
            return ", ".join(names)
        return f"[{', '.join(names[: len(outs)])}], [{', '.join(names[len(outs) :])}]"

    names = [script.element(p.index, p.variable) for p in given]
    used, checked = arguments(names), None
    if settings.check is Check.LATER:
        stop, start = _split(source, settings.until)
        first, rest = script.temporary("first"), script.temporary("rest")
        listed = f"[{', '.join(names)}]"
        script.add(f"{first} = {script.call(select_time, listed, stop=stop)}.variables")
        script.add(f"{rest} = {script.call(select_time, listed, start=start)}.variables")
        used, checked = (
            f"*{part}" if single else f"{part}[:{len(outs)}], {part}[{len(outs)}:]"
            for part in (first, rest)
        )
    elif other is not None:
        checked = arguments([script.element(p.index, p.variable) for p in again])
    model, change = script.temporary("model"), script.use(replace)
    problem = script.temporary("problem")
    function, options = _call(settings, settings.order)
    script.add(f"{model} = {script.call(function, used, str(settings.order), **options)}")
    script.add(f"{system} = {model}.system" + ("  # 不包含延遲" if "delay" in options else ""))
    for i, base in enumerate(bases):
        for last, field in ((_SIMULATED, "simulated"), (_RESIDUAL, "residual")):
            name = f"{base}_{last}"
            script.add(f"{name} = {change}({model}.{field}[{i}], name={name!r})")
    if single:
        script.add(f'print("穩態增益", {model}.steady_gain[0, 0], "殘差", {model}.residual_std[0])')
    else:
        script.add(f'print("穩態增益（每列一個輸出）", {model}.steady_gain, sep="\\n")')
        script.add(f'print("殘差", *{model}.residual_std)')
    script.add(f'print("極點（rad/s）", *(p.equivalent for p in {model}.poles))')
    script.add(f'print(*{model}.notes, sep="\\n")')
    failed = script.use(LabControlError)
    script.add("try:")
    script.add(f"    {continuous} = {model}.continuous()")
    script.add(f"except {failed} as {problem}:")
    script.add(f"    print({problem})")
    if checked is not None:
        found = script.temporary("found")
        script.add("try:")
        script.add(f"    {found} = {script.call(validate, model, checked)}")
        for i, base in enumerate(bases):
            name = f"{base}_{_CHECKED}"
            script.add(f"    {name} = {change}({found}.simulated[{i}], name={name!r})")
        script.add(f'    print("檢查的殘差", *{found}.residual_std, "符合（%）", *{found}.fit)')
        script.add(f'    print(*{found}.notes, sep="\\n")')
        script.add(f"except {failed} as {problem}:")
        script.add(f"    print({problem})")
    return script.text()
