"""運算工作台的狀態回授：以極點位置或權重求增益，列出裕度與響應，以及對應的程式。不依賴 Qt。"""

from __future__ import annotations

import enum
import itertools
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from labcontrol.analysis.estimation import OutputFeedback
from labcontrol.analysis.frequency import Margins, frequency_response
from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.statefeedback import StateFeedback, lqr, place_poles
from labcontrol.analysis.systems import LinearSystem, LinearSystemError
from labcontrol.analysis.timeresponse import (
    StepMetrics,
    TimeResponse,
    step_metrics,
    step_response,
)
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.frequency_tool import CLOSED, FrequencySettings, bode
from labcontrol.apps.paramtext import normalized, parse_array
from labcontrol.apps.system_tool import marks, pair_text, plane_chart
from labcontrol.apps.time_response_tool import Rise, held, levels_of, metric_rows
from labcontrol.apps.workbench import (
    Chart,
    Outcome,
    Script,
    SettingsError,
    Trace,
    number,
    tidy_period,
)
from labcontrol.blocks.control import StateFeedback as FeedbackBlock
from labcontrol.blocks.control import feedback_params

TITLES = ("項目", "數值", "單位", "說明")
# 加入工作區時接在系統名稱後面的文字
STATE_GAIN, _REFERENCE, INTEGRAL_GAIN = "狀態的增益", "命令的倍率", "積分的增益"
NO_INTEGRAL = "沒有積分控制"  # 記在增益的說明；重新設計後，工作區可能還有先前的積分增益
_STATES, _STEP = "狀態輸出", "步階響應"
_CLOSED_POLES = "閉迴路的極點"
_TIME = "時間 (s)"
_MOST_GAINS = 40  # 增益更多時不逐一列出
_MOST_CHOICES = 60  # 選單中最多列出幾種輸出的組合
_ROUNDING = 1e-9  # 有積分時誤差是 0，計算的結果只剩捨入誤差
_TINY = 1e-14  # 和最大的增益相比小於這個比例時，是捨入誤差，表格顯示 0


class Design(enum.Enum):
    """由什麼決定增益。"""

    WEIGHTS = "權重（LQR）"
    POLES = "極點的位置"


class Plane(enum.Enum):
    """離散系統的極點填在哪個平面。"""

    S = "s 平面（自動換算）"
    Z = "z 平面"


class Command(enum.Enum):
    """跟隨命令的方式，和「狀態回授」模組的選項相同。"""

    GAIN = "命令的倍率"
    INTEGRAL = "誤差的積分"


@dataclass(frozen=True)
class FeedbackSettings:
    """``poles`` 是希望的極點，連續系統在 s 平面，離散系統在 z 平面（由 ``read_poles`` 換算）。

    各權重是一個數字、對角線的數字或矩陣。``tracked`` 是跟隨命令的輸出，由 0 開始；None 表示
    全部的輸出，做不到時只求回授的增益。
    """

    design: Design = Design.WEIGHTS
    poles: tuple[complex, ...] = ()
    state_weight: Any = 1
    input_weight: Any = 1
    command: Command = Command.GAIN
    integral_weight: Any = 1
    tracked: tuple[int, ...] | None = None


# --- 欄位 ---


def output_choices(system: LinearSystem) -> list[tuple[int, ...] | None]:
    """可以跟隨命令的輸出，第一個是預設；個數不能多於輸入。"""
    whole: list[tuple[int, ...] | None] = [None]
    most = min(system.inputs, system.outputs - 1)
    some = [
        chosen
        for count in range(1, most + 1)
        for chosen in itertools.islice(
            itertools.combinations(range(system.outputs), count), _MOST_CHOICES
        )
    ][:_MOST_CHOICES]
    return [*whole, *some] if system.outputs <= system.inputs else [*some, *whole]


def output_label(system: LinearSystem, chosen: tuple[int, ...] | None) -> str:
    if chosen is None:
        return "全部的輸出" if system.outputs <= system.inputs else "不跟隨命令"
    return "輸出 " + "、".join(str(i + 1) for i in chosen)


def pole_count(system: LinearSystem, settings: FeedbackSettings) -> int:
    """須填入幾個極點；每個誤差的積分增加一個。"""
    if settings.command is not Command.INTEGRAL:
        return system.order
    return system.order + len(_followed(system, settings.tracked))


def _followed(system: LinearSystem, tracked: tuple[int, ...] | None) -> tuple[int, ...]:
    return tuple(range(system.outputs)) if tracked is None else tracked


def read_poles(text: str, count: int, period: float | None, plane: Plane) -> tuple[complex, ...]:
    """以逗號、頓號或空白分開；``-1±2j`` 是共軛的一對。``period`` 是 None 表示連續系統。"""
    fix = f"填入 {count} 個極點，以逗號分開，例如 -2, -3±1j"
    if period is not None and plane is Plane.Z:
        fix = f"填入 {count} 個極點，以逗號分開，例如 0.8, 0.7±0.1j"
    plain = normalized(text).lower().replace("、", ",").replace("i", "j")
    if not plain:
        raise SettingsError("還沒有填寫極點", fix=fix)
    # 複數的加減號前後可能有空白，例如由表格複製的「-1 ± 2j」
    plain = re.sub(r"\s*±\s*", "±", plain)
    plain = re.sub(r"(?<=[\d.])\s+([+-])\s+(?=[\d.]+(?:e[+-]?\d+)?j)", r"\1", plain)
    poles: list[complex] = []
    for word in re.split(r"[,;\s]+", plain):
        if not word:
            continue
        pair = [word.replace("±", "+"), word.replace("±", "-")] if "±" in word else [word]
        try:
            found = [complex(one) for one in pair]
        except ValueError:
            found = [complex(math.nan)]
        if not np.isfinite(found).all():
            raise SettingsError(f"極點「{word}」不是有限的數字", fix=fix)
        poles += found
    if len(poles) != count:
        raise SettingsError(f"填入 {len(poles)} 個極點，應為 {count} 個", fix=fix)
    if period is None or plane is Plane.Z:
        return tuple(poles)
    for pole in poles:
        if pole.real >= 0:
            raise SettingsError(
                f"s 平面的極點 {pair_text(pole)} 不穩定",
                fix="實部須小於 0；填入的是 z 平面的位置時，改變「極點的平面」",
            )
        if abs(pole.imag) >= math.pi / period:
            raise SettingsError(
                f"極點 {pair_text(pole)} 振盪太快，每個週期取樣不到兩次",
                fix=f"虛部的大小須小於 {math.pi / period:.6g} rad/s，或縮短取樣週期",
            )
    return tuple(complex(z) for z in np.exp(np.array(poles) * period))


def read_weight(name: str, text: str) -> Any:
    """一個數字、對角線的數字或矩陣；空白時是 1。"""
    return parse_array(text, name) if text.strip() else 1


# --- 計算 ---


def _options(settings: FeedbackSettings) -> tuple[Any, dict[str, Any]]:
    """設計的函式與它的設定，只包含需要指定的項目。"""
    integral = settings.command is Command.INTEGRAL
    options: dict[str, Any] = {}
    if settings.tracked is not None:
        options["tracked"] = settings.tracked
    if settings.design is Design.POLES:
        options = {"poles": [_simple(p) for p in settings.poles], **options}
        return place_poles, {**options, "integral": True} if integral else options
    options = {
        "state_weight": settings.state_weight,
        "input_weight": settings.input_weight,
        **options,
    }
    return lqr, {**options, "integral_weight": settings.integral_weight} if integral else options


def _simple(pole: complex) -> complex | float:
    return pole if pole.imag else pole.real


def analyse(item: NamedSystem, settings: FeedbackSettings) -> Outcome:
    design, options = _options(settings)
    try:
        found = design(item.system, **options)
    except LinearSystemError as error:  # 仍可查看原本的極點，才知道如何修改設定
        charts = pole_charts(item.system, {}) if item.system.order else ()
        return Outcome((), charts, TITLES, (), problem=str(error))
    notes = list(found.notes)
    if _needs_states(item.system):
        name = f"{item.name}_{_STATES}"
        notes.append(
            f"模組需要受控體全部的狀態。加入工作區後，「{name}」的輸出就是全部的狀態，"
            "可以一起加入方塊圖"
        )
    curves, loop = _curves(found), loop_charts(found)
    notes += curves.notes
    if item.system.inputs > 1:
        notes.append("輸入不只一個，沒有單一的裕度，因此沒有列出裕度與開迴路的波德圖")
    params = feedback_params(found)
    if "period" in params:
        params["period"] = tidy_period(params["period"])
    return Outcome(
        _results(item, found, curves),
        (
            *_step_charts(found, curves),
            *pole_charts(item.system, {_CLOSED_POLES: found.poles}),
            *loop,
        ),
        TITLES,
        tuple(_rows(found, curves)),
        tuple(notes),
        block=(FeedbackBlock.spec.type_id, params),
    )


def _needs_states(system: LinearSystem) -> bool:
    """輸出是否不同於全部的狀態。"""
    return not np.array_equal(system.c, np.eye(system.order)) or bool(system.d.any())


def _results(
    item: NamedSystem, found: StateFeedback, curves: _Curves
) -> tuple[Variable | NamedSystem, ...]:
    name = item.name
    alone = "" if found.integral_gain is not None else f"，{NO_INTEGRAL}"
    results: list[Variable | NamedSystem] = [
        Variable(
            f"{name}_{STATE_GAIN}",
            found.gain,
            note=f"「{name}」的狀態回授，每個輸入一列、每個狀態一行{alone}",
        )
    ]
    follow = _follow(found)
    if follow is not None:
        kind, matrix = follow
        which = "、".join(str(i + 1) for i in found.tracked)
        text = f"「{name}」的狀態回授，每個輸入一列、每個命令一行，命令依序是輸出 {which}"
        results.append(Variable(f"{name}_{kind}", matrix, note=text))
    if _needs_states(item.system):
        text = f"「{name}」，輸出改成全部的狀態"
        results.append(NamedSystem(f"{name}_{_STATES}", found.plant_states, text))
    if follow is None:
        text = f"「{name}」加上狀態回授，輸入是加在受控體輸入端的干擾"
        results.append(NamedSystem(f"{name}_{CLOSED}", found.disturbance, text))
        return tuple(results)
    text = f"「{name}」加上狀態回授，輸入是命令"
    results.append(NamedSystem(f"{name}_{CLOSED}", found.closed_loop, text))
    if len(found.tracked) == 1:
        output = curves.outputs[found.tracked[0]][0]
        text = f"「{name}」以狀態回授控制時的輸出 {found.tracked[0] + 1}，命令由 0 變成 1"
        step = Variable(f"{name}_{_STEP}", output.values, time=output.time, note=text)
        results.append(step)
    return tuple(results)


def _follow(found: StateFeedback) -> tuple[str, np.ndarray] | None:
    if found.integral_gain is not None:
        return INTEGRAL_GAIN, found.integral_gain
    return None if found.reference_gain is None else (_REFERENCE, found.reference_gain)


# --- 步階響應 ---


@dataclass(frozen=True, eq=False)
class _Curves:
    """每個命令分別由 0 變成 1 時的響應，依序以輸出（或受控體的輸入）與命令編號。

    ``metrics`` 是各命令對應的輸出的指標，不能計算時是 None，原因在 ``notes``。
    """

    outputs: tuple[tuple[TimeResponse, ...], ...] = ()
    efforts: tuple[tuple[TimeResponse, ...], ...] = ()
    metrics: tuple[StepMetrics | None, ...] = ()
    notes: tuple[str, ...] = ()


def _curves(found: StateFeedback) -> _Curves:
    if _follow(found) is None:
        return _Curves()

    def every(system: LinearSystem) -> tuple[tuple[TimeResponse, ...], ...]:
        return tuple(
            tuple(step_response(system.channel(i, j)) for j in range(system.inputs))
            for i in range(system.outputs)
        )

    outputs, efforts = every(found.closed_loop), every(found.control)
    notes = []
    if any(response.notes for row in outputs for response in row):
        notes.append(
            "變化很慢或阻尼很小，圖中只有一部分的時間；"
            "需要更長的時間時，把閉迴路加入工作區，再以「時域分析」計算"
        )
    metrics: list[StepMetrics | None] = []
    for j, output in enumerate(found.tracked):
        try:
            metrics.append(step_metrics(found.closed_loop.channel(output, j)))
        except LinearSystemError as error:
            metrics.append(None)
            notes.append(f"沒有輸出 {output + 1} 的響應指標：{error.reason}")
    return _Curves(outputs, efforts, tuple(metrics), tuple(notes))


# --- 表格 ---


def _rows(found: StateFeedback, curves: _Curves) -> Iterable[tuple[str, ...]]:
    yield from gain_rows(STATE_GAIN, found.gain, "狀態")
    follow = _follow(found)
    if follow is not None:
        yield from gain_rows(*follow, "命令")
    if found.plant.sample_time is not None:
        yield "取樣週期", number(found.plant.sample_time), "s", "控制器每隔這段時間計算一次"
    yield from pole_rows(found.disturbance, _CLOSED_POLES)
    yield from margin_rows(found)
    most = max((abs(r.values).max() for row in curves.efforts for r in row), default=0.0)
    for j, output in enumerate(found.tracked):
        single = len(found.tracked) == 1
        lead = "" if single else f"輸出 {output + 1}："
        metrics = curves.metrics[j]
        if metrics is not None:
            for name, value, unit, text in metric_rows(metrics, Rise.USUAL, "", system_error=False):
                yield f"{lead}{name}", value, unit, text
            error = metrics.steady_error
            shown = number(0.0 if abs(error) < _ROUNDING else error)
            yield f"{lead}穩態誤差", shown, "", "命令 1 減去最終值"
        for i, row in enumerate(curves.efforts):
            parts = [] if single else [f"命令 {j + 1}"]
            parts += [f"輸入 {i + 1}"] if len(curves.efforts) > 1 else []
            where = f"（{'，'.join(parts)}）" if parts else ""
            values = _cleaned(row[j].values, most)
            text = "命令改變 1 時；乘上命令的大小，不可超過致動器的範圍"
            yield f"控制器一開始的輸出{where}", number(values[0]), "", text
            largest = values[np.abs(values).argmax()]
            text = "命令改變 1 時，圖中離 0 最遠的值"
            yield f"控制器最大的輸出{where}", number(largest), "", text
    if found.tracked:
        cancelled = found.tracked if found.integral_gain is not None else ()
        yield from disturbance_rows(found.disturbance, found.tracked, cancelled)


def gain_rows(
    name: str, matrix: np.ndarray, column: str, row: str = "輸入"
) -> Iterable[tuple[str, ...]]:
    if matrix.size > _MOST_GAINS:
        size = "×".join(map(str, matrix.shape))
        yield name, f"{size} 的矩陣", "", "加入工作區後可以查看全部的內容"
        return
    matrix = _cleaned(matrix, np.abs(matrix).max())
    for i, j in np.ndindex(matrix.shape):
        lead = f"{row} {i + 1}，" if len(matrix) > 1 else ""
        yield name, number(matrix[i, j]), "", f"{lead}{column} {j + 1}"


def _cleaned(values: np.ndarray, most: float) -> np.ndarray:
    return np.where(np.abs(values) <= _TINY * most, 0.0, values)


def pole_rows(system: LinearSystem, title: str) -> Iterable[tuple[str, ...]]:
    unit = "rad/s" if system.continuous else ""
    for mode in system.modes:
        if mode.pole.imag < 0:
            continue
        name = title + (f"（重複 {mode.count} 次）" if mode.count > 1 else "")
        text = f"時間常數 {number(mode.time_constant)} s"
        if mode.pole.imag:
            text += f"，自然頻率 {number(mode.frequency)} rad/s，阻尼比 {number(mode.damping)}"
        yield name, pair_text(mode.pole), unit, text


def margin_rows(found: StateFeedback | OutputFeedback) -> Iterable[tuple[str, ...]]:
    limits = margins_of(found)
    if limits is None:
        return
    if math.isinf(limits.gain_margin):
        yield "增益裕度", "∞", "", "倍率增加時不會不穩定"
    else:
        decibels = f"{number(limits.gain_margin_decibels)} dB，倍率最多可以增加為幾倍"
        yield "增益裕度", number(limits.gain_margin), "倍", decibels
    if limits.lowest_gain > 0:
        yield "倍率的下限", number(limits.lowest_gain), "倍", "倍率降到這個比例時也會不穩定"
    if math.isinf(limits.phase_margin):
        yield "相位裕度", "∞", "", "倍率沒有經過 1"
    else:
        text = "最多可以再落後幾度" if limits.phase_margin >= 0 else "負值：超前時先到達界線"
        yield "相位裕度", number(limits.phase_margin), "度", text
    delay = "∞" if math.isinf(limits.delay_margin) else number(limits.delay_margin)
    yield "延遲裕度", delay, "s", "最多可以再增加的延遲"
    yield "靈敏度的最大值", number(limits.sensitivity_peak), "", "一般以不超過 2 為原則"


def margins_of(found: StateFeedback | OutputFeedback) -> Margins | None:
    """只有一個輸入而且有回授時才有；不能計算的原因已經在 ``notes`` 中。"""
    if not found.open_loop.c.any():
        return None
    try:
        return found.margins
    except LinearSystemError:
        return None


def disturbance_rows(
    system: LinearSystem, outputs: Sequence[int], cancelled: Sequence[int], which: str = ""
) -> Iterable[tuple[str, ...]]:
    """``system`` 由干擾到輸出；``cancelled`` 是以積分消除影響的輸出。"""
    gain = system.steady_gain
    # 各狀態的影響不互相抵消時的大小；相比之下很小的值只是捨入誤差
    settled = np.linalg.inv(system._origin * np.eye(system.order) - system.a)
    reach = abs(system.c) @ abs(settled) @ abs(system.b) + abs(system.d)
    for output, given in itertools.product(outputs, range(gain.shape[1])):
        value = gain[output, given]
        parts = [f"輸出 {output + 1}"] if len(outputs) > 1 else []
        parts += [f"輸入 {given + 1}"] if gain.shape[1] > 1 else []
        parts += [which] if which else []
        where = f"（{'，'.join(parts)}）" if parts else ""
        limit = _TINY * reach[output, given]
        if output in cancelled:
            limit = _ROUNDING * max(1, abs(gain).max())
        if abs(value) <= limit:
            value = 0.0
        text = "受控體的輸入端固定多出 1 時，輸出最後的改變量"
        yield f"干擾的影響{where}", number(value), "", text


# --- 圖 ---


def _step_charts(found: StateFeedback, curves: _Curves) -> Iterable[Chart]:
    """每個命令各有自己的圖；其他輸出的單位通常不同，因此和跟隨命令的輸出分開。"""
    hold = found.plant.sample_time is not None

    def lines(name: str, rows: Iterable[tuple[int, TimeResponse]], count: int) -> list[Trace]:
        traces = []
        for i, response in rows:
            x, y = response.time, response.values
            if hold:  # 取樣之間保持不變
                x, y = held(x, y)
            traces.append(Trace(name if count == 1 else f"{name} {i + 1}", x, y))
        return traces

    many = len(curves.outputs)
    for j, output in enumerate(found.tracked if curves.outputs else ()):
        which = "" if len(found.tracked) == 1 else f"（命令 {j + 1}）"
        rows = [(i, row[j]) for i, row in enumerate(curves.outputs)]
        # 對應這個命令的輸出排在最前面，顏色才固定
        main = lines("輸出", [rows[output]], many)
        main += lines("輸出", [r for r in rows if r[0] in found.tracked and r[0] != output], many)
        time = rows[output][1].time
        metrics = curves.metrics[j]
        if metrics is not None:
            main += levels_of(metrics, float(time[0]), float(time[-1]))
        label = "（命令改變 1）"
        yield Chart(tuple(main), _TIME, f"輸出{label}", title=f"步階響應{which}")
        others = lines("輸出", [r for r in rows if r[0] not in found.tracked], many)
        if others:
            title = f"其他的輸出{which}"
            yield Chart(tuple(others), _TIME, f"輸出{label}", title=title)
        efforts = [(i, row[j]) for i, row in enumerate(curves.efforts)]
        drawn = lines("控制器的輸出", efforts, len(efforts))
        title = f"控制器的輸出{which}"
        yield Chart(tuple(drawn), _TIME, f"控制器的輸出{label}", title=title)


def pole_charts(system: LinearSystem, found: Mapping[str, np.ndarray]) -> tuple[Chart, ...]:
    """``found`` 是各組極點的名稱與位置，和原本的極點畫在一起。"""
    groups = {"原本的極點": system.poles, **found}
    traces = [marks(name, poles, cross=True) for name, poles in groups.items()]
    points = np.concatenate(list(groups.values()))
    return (plane_chart(traces, points, system.continuous, "極點"),)


def loop_charts(found: StateFeedback | OutputFeedback) -> tuple[Chart, ...]:
    limits = margins_of(found)
    if limits is None:
        return ()
    charts = bode(frequency_response(found.open_loop), FrequencySettings(), limits)
    return tuple(replace(chart, title=f"開迴路的{chart.title}") for chart in charts)


# --- 對應的 Python 程式 ---


def program(item: NamedSystem, settings: FeedbackSettings) -> str:
    """和 ``analyse`` 得到相同結果的程式。哪些結果存在由計算決定，因此程式也會檢查。"""
    design, options = _options(settings)
    name = item.name
    integral = settings.command is Command.INTEGRAL
    gain, kept = f"{name}_{STATE_GAIN}", f"{name}_{INTEGRAL_GAIN if integral else _REFERENCE}"
    states, closed, step = f"{name}_{_STATES}", f"{name}_{CLOSED}", f"{name}_{_STEP}"
    script = Script(None, (gain, kept, states, closed, step), (item,))
    found = script.temporary("found")
    script.add(f"{found} = {script.call(design, name, **options)}")
    variable = script.use(Variable)
    script.add(f"{gain} = {variable}({gain!r}, {found}.gain)")
    if _needs_states(item.system):
        script.add(f"{states} = {found}.plant_states  # 輸出改成全部的狀態")
    source = f"{found}.{'integral_gain' if integral else 'reference_gain'}"
    lines = [f"{kept} = {variable}({kept!r}, {source})", f"{closed} = {found}.closed_loop"]
    followed = _followed(item.system, settings.tracked)
    if len(followed) == 1:
        output = script.temporary("output")
        path = f"{closed}.channel({followed[0]}, 0)"
        lines.append(f"{output} = {script.call(step_response, path)}")
        lines.append(f"{step} = {variable}({step!r}, {output}.values, time={output}.time)")
    if integral or settings.tracked is not None:
        for line in lines:
            script.add(line)
    else:
        script.add(f"if {source} is None:  # 不能跟隨命令，輸入是加在受控體輸入端的干擾")
        script.add(f"    {closed} = {found}.disturbance")
        script.add("else:")
        for line in lines:
            script.add(f"    {line}")
    script.add(f'print("狀態的增益", {found}.gain)')
    script.add(f'print("閉迴路的極點", {found}.poles)')
    script.add(f'print(*{found}.notes, sep="\\n")')
    return script.text()
