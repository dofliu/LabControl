"""運算工作台的系統識別：由輸入與輸出的紀錄估計系統，並以另一組資料檢查。不依賴 Qt。"""

from __future__ import annotations

import enum
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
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
    element,
    labelled,
    number,
    unit_ratio,
)
from labcontrol.core.errors import LabControlError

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


def usual_check(
    output: Variable,
    command: Variable | None,
    every: Sequence[Pick],
    together: Sequence[Variable] = (),
) -> tuple[Pick, Pick] | None:
    """另一份紀錄的輸出與輸入：單位和識別的相同，兩者的時刻也相同；沒有時是 None。"""
    if command is None:
        return None
    left = [p for p in every if p.variable is not output and p.variable is not command]
    pairs = [
        (one, other)
        for one in left
        if _same_kind(one.variable, output)
        for other in left
        if other is not one
        and _same_kind(other.variable, command)
        and _same_time(other.variable, one.variable)
    ]
    if not pairs:
        return None
    acts = {id(p): looks_like_command(p.value) for pair in pairs for p in pair}

    def doubt(pair: tuple[Pick, Pick]) -> tuple[int, int]:
        chosen = sum(any(p.variable is v for v in together) for p in pair)
        return -chosen, acts[id(pair[0])] + (not acts[id(pair[1])])

    return min(pairs, key=doubt)


def _same_time(one: Variable, other: Variable) -> bool:
    return one.time is not None and np.array_equal(one.time, other.time)


def _same_kind(one: Variable, other: Variable) -> bool:
    return (one.unit, one.temperature) == (other.unit, other.temperature)


# --- 計算 ---


def analyse(output: Variable, settings: IdentifySettings) -> Outcome:
    source, command = element(output, settings.element), _command(settings).value
    checked = _other(output, settings)
    if settings.check is Check.LATER:
        stop, start = _split(source, settings.until)
    try:
        aligned([source, command])  # 時刻不同時，不可用輸出的時刻切開輸入
        used = (source, command)
        if settings.check is Check.LATER:
            used = tuple(_section(v, source.time <= stop) for v in used)
            checked = tuple(_section(v, source.time >= start) for v in (source, command))
        found = _identify(settings, settings.order, *used)
    except LabControlError as error:  # 仍可查看資料，才知道如何修改設定
        charts = (_overlay(_MODEL, source), _input_chart(command))
        return Outcome((), charts, TITLES, (), problem=str(error))
    check, notes = None, [*found.notes]
    if checked is None:
        notes.append("沒有以另一組資料檢查：階數太高時，識別所用的資料仍然會符合得很好")
    else:
        try:
            check = validate(found, *checked)
        except LabControlError as error:
            notes.append(f"沒有完成檢查：{error.reason}")
        else:
            notes += [f"檢查的資料：{note}" for note in check.notes]
    trials = [_trial(settings, order, used, checked) for order in range(1, settings.order)]
    trials.append((settings.order, found, check, ""))
    best = min((t for t in trials if t[1] is not None), key=lambda t: t[1].criterion)
    if best[0] < settings.order:
        notes.append(f"{best[0]} 階的 BIC 較小，較簡單的模型可能已經足夠")
    systems, more = _systems(source, command, found, settings)
    return Outcome(
        (*systems, *_variables(source.name, found, check)),
        _charts(source, command, used, checked, found, check, trials),
        TITLES,
        tuple(_rows(source, command, found, check, trials, settings)),
        tuple([*notes, *more]),
    )


# 階數、結果與檢查；不能識別時是 None，並附上原因
_Trial = tuple[int, Identification | None, Validation | None, str]


def _command(settings: IdentifySettings) -> Pick:
    if settings.command is None:
        raise SettingsError(
            "還沒有選擇輸入",
            fix="選擇和輸出一起記錄的輸入，例如馬達的電壓或加熱器的功率；兩者的時刻須相同",
        )
    return settings.command


def _other(output: Variable, settings: IdentifySettings) -> tuple[Variable, Variable] | None:
    """用於檢查的另一份紀錄。"""
    if settings.check is not Check.OTHER:
        return None
    one, other = settings.other_output, settings.other_input
    if one is None or other is None:
        what = "輸出" if one is None else "輸入"
        raise SettingsError(
            f"還沒有選擇檢查的{what}",
            fix="選擇另外一次記錄的輸出與輸入；只有一份紀錄時，改用「同一份紀錄的後段」",
        )
    if one.variable is output and one.index == settings.element:
        raise SettingsError(
            f"檢查的輸出和識別的都是「{one.value.name}」",
            fix="選擇沒有參與識別的紀錄；只有一份紀錄時，改用「同一份紀錄的後段」",
        )
    return one.value, other.value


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


def _identify(
    settings: IdentifySettings, order: int, source: Variable, command: Variable
) -> Identification:
    function, options = _call(settings, order)
    return function(source, command, order, **options)


def _trial(
    settings: IdentifySettings,
    order: int,
    used: tuple[Variable, Variable],
    checked: tuple[Variable, Variable] | None,
) -> _Trial:
    try:
        found = _identify(settings, order, *used)
    except LabControlError as error:
        return order, None, None, error.reason
    try:
        return order, found, None if checked is None else validate(found, *checked), ""
    except LabControlError:  # 選擇的階數已經說明原因
        return order, found, None, ""


# --- 加入工作區的結果 ---


def _systems(
    source: Variable, command: Variable, found: Identification, settings: IdentifySettings
) -> tuple[tuple[NamedSystem, ...], list[str]]:
    note = f"由「{command.name}」到「{source.name}」識別，{settings.order} 階"
    notes = []
    if found.delay:
        text = f"延遲 {found.delay:.6g} 秒沒有包含在系統內"
        note += f"，另有{text}"
        notes.append(f"{text}，用於整定或模擬時須另外加入")
    name = f"{source.name}_{_MODEL}"
    systems = [NamedSystem(name, found.system, note)]
    try:
        same = NamedSystem(f"{source.name}_{_CONTINUOUS}", found.continuous(), f"{note}，換成連續")
        systems.append(same)
    except LabControlError as error:
        notes.append(f"沒有連續的系統：{error.reason}")
    units = [unit for unit in (command.unit, source.unit) if unit not in (None, "1")]
    if units:
        listed = "、".join(dict.fromkeys(units))
        notes.append(f"係數使用紀錄的單位（{listed}），和其他系統或模組一起使用時須一致")
    return tuple(systems), notes


def _variables(base: str, found: Identification, check: Validation | None) -> Iterable[Variable]:
    text = "只由輸入計算的輸出"
    yield replace(found.simulated[0], name=f"{base}_{_SIMULATED}", note=f"識別的系統{text}")
    text = "量測減去模擬"
    yield replace(found.residual[0], name=f"{base}_{_RESIDUAL}", note=f"識別所用的資料，{text}")
    if check is not None:
        text = "以沒有參與識別的輸入計算的輸出"
        yield replace(check.simulated[0], name=f"{base}_{_CHECKED}", note=f"識別的系統{text}")


# --- 表格 ---


def _rows(
    source: Variable,
    command: Variable,
    found: Identification,
    check: Validation | None,
    trials: Sequence[_Trial],
    settings: IdentifySettings,
) -> Iterable[tuple[str, ...]]:
    unit, ratio = source.unit or "", unit_ratio(source.unit, command.unit)
    # 共軛的一對只列一次；最慢的在最前面
    poles = [p for p in found.poles if p.pole.imag >= 0]
    poles.sort(key=lambda p: -abs(p.pole))
    for i, pole in enumerate(poles):
        yield f"極點 {i + 1}" if len(poles) > 1 else "極點", *_pole(pole)
    gain, spread = found.steady_gain[0, 0], found.steady_gain_deviation[0, 0]
    text = "輸入固定不變時，輸出的變化和輸入的比值"
    yield "穩態增益", _shown(gain), _spread(spread), ratio, text
    if settings.offset:
        yield "輸出的偏移", number(found.offset[0]), "", unit, "輸入是 0 而且穩定時的輸出"
    text = f"識別所用的資料，符合 {number(found.fit[0])}%；100% 是完全相同，0% 和平均值一樣"
    yield "識別的殘差", number(found.residual_std[0]), "", unit, text
    if check is not None:
        text = f"沒有參與識別的資料，符合 {number(check.fit[0])}%；和識別的殘差相近時較可靠"
        yield "檢查的殘差", number(check.residual_std[0]), "", unit, text
    for order, trial, again, reason in trials:
        name = f"{order} 階"
        if trial is None:
            yield name, "—", "", "", reason
            continue
        text = f"識別的殘差；BIC {number(trial.criterion)}，較小的較適合"
        if again is not None:
            text += f"；檢查的殘差 {number(again.residual_std[0])}"
        yield name, number(trial.residual_std[0]), "", unit, text
    if found.numerator_deviation is not None and found.denominator_deviation is not None:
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
    source: Variable,
    command: Variable,
    used: tuple[Variable, Variable],
    checked: tuple[Variable, Variable] | None,
    found: Identification,
    check: Validation | None,
    trials: Sequence[_Trial],
) -> tuple[Chart, ...]:
    charts = [_overlay(_MODEL, used[0], found)]
    rest = [Trace(_MODEL, found.residual[0].time, found.residual[0].values)]
    if checked is not None:
        charts.append(_overlay(_CHECKED, checked[0], check))
    if check is not None:
        rest.append(Trace(_CHECKED, check.residual[0].time, check.residual[0].values))
    charts.append(Chart(tuple(rest), _TIME, labelled(_RESIDUAL, source.unit), title=_RESIDUAL))
    if len(trials) > 1:
        charts.append(_order_chart(trials, source.unit))
    charts += _frequency_charts(found)
    charts.append(_input_chart(command))
    return tuple(charts)


def _overlay(title: str, source: Variable, found: Validation | None = None) -> Chart:
    traces = [Trace(source.name, source.time, _finite(source))]
    if found is not None:
        simulated = found.simulated[0]
        traces.append(Trace(_SIMULATED, simulated.time, simulated.values, layer=1))
    return Chart(tuple(traces), _TIME, labelled(source.name, source.unit), title=title)


def _input_chart(command: Variable) -> Chart:
    given = Trace(command.name, *held(command.time, _finite(command)))
    return Chart((given,), _TIME, labelled(command.name, command.unit), title="輸入")


def _finite(variable: Variable) -> np.ndarray:
    return np.where(np.isfinite(variable.values), variable.values, np.nan)


def _order_chart(trials: Sequence[_Trial], unit: str | None) -> Chart:
    def marks(name: str, found: list[tuple[int, Validation | None]]) -> list[Trace]:
        known = [(order, v.residual_std[0]) for order, v in found if v is not None]
        x, y = np.array(known, float).reshape(-1, 2).T
        return [Trace(name, x, y, marks=True)] if len(x) else []

    traces = marks(_MODEL, [(t[0], t[1]) for t in trials])
    traces += marks(_CHECKED, [(t[0], t[2]) for t in trials])
    label = labelled("殘差的標準差", unit)
    return Chart(tuple(traces), "階數", label, logarithmic=False, title="階數的比較")


def _frequency_charts(found: Identification) -> tuple[Chart, ...]:
    """包含延遲的頻率響應；倍率另外畫出加減一倍標準差的範圍。"""
    try:
        response = frequency_response(found.system)
    except LinearSystemError:
        return ()
    w, size = response.frequency, np.abs(response.values)
    spread = found.frequency_response(w)[1].ravel()
    with np.errstate(all="ignore"):
        low, high = (
            20 * np.log10(np.where(v > 0, v, np.nan)) for v in (size - spread, size + spread)
        )
    low, high = (np.where(np.isfinite(v), v, np.nan) for v in (low, high))
    band = "± 標準差"
    extra = (Trace(band, w, low, layer=-1), Trace(band, w, high, joined=True, layer=-1))
    lag = w * found.delay
    late = FrequencyResponse(
        w, response.values * np.exp(-1j * lag), response.phase - np.degrees(lag)
    )
    return bode(late, FrequencySettings(), extra=extra)


# --- 對應的 Python 程式 ---


def program(output: Variable, settings: IdentifySettings) -> str:
    """和 ``analyse`` 得到相同變數的程式。"""
    source, command = element(output, settings.element), _command(settings)
    other = _other(output, settings)
    base = source.name
    names = [f"{base}_{last}" for last in (_MODEL, _CONTINUOUS, _SIMULATED, _RESIDUAL, _CHECKED)]
    picks = [command]
    if other is not None:
        picks += [p for p in (settings.other_output, settings.other_input) if p is not None]
    script = Script(output, names, [p.variable for p in picks])
    pair = f"{script.element(settings.element)}, "
    pair += script.element(command.index, command.variable)
    used, checked = pair, None
    if settings.check is Check.LATER:
        stop, start = _split(source, settings.until)
        first, rest = script.temporary("first"), script.temporary("rest")
        script.add(f"{first} = {script.call(select_time, f'[{pair}]', stop=stop)}.variables")
        script.add(f"{rest} = {script.call(select_time, f'[{pair}]', start=start)}.variables")
        used, checked = f"*{first}", f"*{rest}"
    elif other is not None:
        checked = ", ".join(script.element(p.index, p.variable) for p in picks[1:])
    model, change = script.temporary("model"), script.use(replace)
    problem = script.temporary("problem")
    function, options = _call(settings, settings.order)
    script.add(f"{model} = {script.call(function, used, str(settings.order), **options)}")
    system, continuous, simulated, residual, check = names
    script.add(f"{system} = {model}.system" + ("  # 不包含延遲" if settings.delay else ""))
    script.add(f"{simulated} = {change}({model}.simulated[0], name={simulated!r})")
    script.add(f"{residual} = {change}({model}.residual[0], name={residual!r})")
    script.add(f'print("穩態增益", {model}.steady_gain[0, 0], "殘差", {model}.residual_std[0])')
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
        script.add(f"    {check} = {change}({found}.simulated[0], name={check!r})")
        script.add(f'    print("檢查的殘差", {found}.residual_std[0], "符合（%）", {found}.fit[0])')
        script.add(f'    print(*{found}.notes, sep="\\n")')
        script.add(f"except {failed} as {problem}:")
        script.add(f"    print({problem})")
    return script.text()
