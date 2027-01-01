"""參數掃描：以不同的參數重複模擬同一個模型，並由紀錄取得指標。

每一次都由模型的複本重新編譯，因此和手動修改參數後再模擬的結果相同，原本的模型不變。
不依賴 Qt，可以在背景執行緒執行。
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from enum import Enum
from itertools import product
from typing import Any, NamedTuple

import numpy as np

from labcontrol.analysis.timeresponse import measure_step
from labcontrol.analysis.workspace import Variable, usable_name
from labcontrol.apps.checking import prepare
from labcontrol.apps.levels import Levels
from labcontrol.apps.paramtext import describe_param, format_number
from labcontrol.core.errors import LabControlError
from labcontrol.core.hierarchy import SEPARATOR
from labcontrol.core.model import Model
from labcontrol.core.modelfile import SimulationSettings
from labcontrol.core.signals import SignalKind
from labcontrol.core.spec import ParamKind, ParamSpec, exact_seconds
from labcontrol.core.units import Quantity, conversion
from labcontrol.engine.recording import Record, RecordingLimitWarning, Result, Series
from labcontrol.engine.simulation import Simulation

MAX_CASES = 10_000


class SweepError(LabControlError):
    """掃描的設定不合規定，或紀錄不能求得指標。"""


class Parameter(NamedTuple):
    """要改變的參數。``path`` 是模組的路徑（例如 ``b3/b2``），``name`` 是參數的代號。"""

    path: str
    name: str


class Trace(NamedTuple):
    """一個記錄的訊號：記錄模組的路徑，以及紀錄中的名稱，向量的元素例如 ``狀態(2)``。

    只有一個訊號時可以省略名稱。
    """

    record: str
    signal: str | None = None


class Measure(Enum):
    """由一個訊號求得一個數值的方法。值是代號，``label`` 是顯示的名稱。"""

    FINAL = "final"
    MAXIMUM = "maximum"
    MINIMUM = "minimum"
    MAGNITUDE = "magnitude"
    RANGE = "range"
    MEAN = "mean"
    RMS = "rms"
    RISE_TIME = "rise_time"
    SETTLING_TIME = "settling_time"
    OVERSHOOT = "overshoot"
    STEADY_ERROR = "steady_error"

    @property
    def label(self) -> str:
        return _LABELS[self]

    @property
    def of_step(self) -> bool:
        """是否為步階響應的指標，需要步階的時刻或命令。"""
        return self in _STEP


_LABELS = {
    Measure.FINAL: "最終值",
    Measure.MAXIMUM: "最大值",
    Measure.MINIMUM: "最小值",
    Measure.MAGNITUDE: "絕對值的最大值",
    Measure.RANGE: "最大值減最小值",
    Measure.MEAN: "平均值",
    Measure.RMS: "均方根值",
    Measure.RISE_TIME: "上升時間",
    Measure.SETTLING_TIME: "安定時間",
    Measure.OVERSHOOT: "超越量",
    Measure.STEADY_ERROR: "穩態誤差",
}
_STEP = {Measure.RISE_TIME, Measure.SETTLING_TIME, Measure.OVERSHOOT, Measure.STEADY_ERROR}
# 結果和訊號的單位無關的指標，以及換算前的單位。
_OWN_UNIT = {Measure.RISE_TIME: "s", Measure.SETTLING_TIME: "s", Measure.OVERSHOOT: "1"}


@dataclass(frozen=True)
class Metric:
    """一個指標與它的限制條件。

    ``unit`` 是結果與上下限的單位，省略時是 SI；上升與安定時間是秒，超越量是比例（0.1 是 10%）。
    訊號先換算成 ``unit`` 再計算，因此以 °C 計算的均方根值和以 K 計算的不同。

    ``start`` 與 ``stop`` 是使用的時間範圍（秒），包含兩端。步階響應的指標以 ``start`` 為步階的
    時刻；有 ``command`` 時由它找出時刻，可以省略 ``start``。``band`` 是安定的範圍和變化量的比。
    """

    measure: Measure
    signal: Trace
    unit: str | None = None
    minimum: float | None = None
    maximum: float | None = None
    start: float | None = None
    stop: float | None = None
    command: Trace | None = None
    band: float = 0.02

    def __post_init__(self) -> None:
        for name in ("minimum", "maximum", "start", "stop"):
            value = getattr(self, name)
            if value is not None and not math.isfinite(value):
                raise self._error("的限制或時間不是有限的數值", "改用有限的數值，沒有限制時省略")
        if None not in (self.minimum, self.maximum) and self.minimum > self.maximum:
            raise self._error("的下限大於上限", "對調兩者，或只填其中一個")
        if None not in (self.start, self.stop) and self.start > self.stop:
            raise self._error("開始的時間晚於結束的時間", "對調兩者，或只填其中一個")
        if not self.measure.of_step:
            if self.command is not None:
                raise self._error("不使用命令", "移除 command")
        elif self.command is None:
            if self.measure is Measure.STEADY_ERROR:
                raise self._error("需要命令才能計算", "以 command 指定命令的訊號")
            if self.start is None:
                raise self._error("不知道步階的時刻", "指定 start，或以 command 指定命令的訊號")

    @property
    def limited(self) -> bool:
        return self.minimum is not None or self.maximum is not None

    def accepts(self, value: float) -> bool:
        """是否在上下限之內，包含剛好相等；沒有數值（NaN）時不算符合。"""
        low = -math.inf if self.minimum is None else self.minimum
        high = math.inf if self.maximum is None else self.maximum
        return low <= value <= high

    def _error(self, reason: str, fix: str) -> SweepError:
        return SweepError(f"指標「{self.measure.label}」{reason}", fix=fix)


@dataclass(frozen=True)
class Reading:
    """一次模擬的一個指標。

    不能求得時 ``value`` 是 NaN，原因在 ``error``；沒有上升到或沒有安定時是無限大。
    ``passed`` 表示是否符合限制條件，沒有設定限制時是 None；不能求得時視為不符合。
    """

    value: float
    passed: bool | None
    error: LabControlError | None = None
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class Case:
    """一次模擬。``text`` 說明使用的參數；模擬失敗時原因在 ``error``，所有指標都是 NaN。"""

    values: tuple[Any, ...]
    text: str
    readings: tuple[Reading, ...]
    error: LabControlError | None = None


@dataclass(frozen=True)
class SweepResult:
    """已經完成的各次模擬，順序和設定相同。中斷時只有中斷之前完成的。"""

    parameters: tuple[Parameter, ...]
    metrics: tuple[Metric, ...]
    cases: tuple[Case, ...]
    total: int

    @property
    def interrupted(self) -> bool:
        return len(self.cases) < self.total

    @property
    def failures(self) -> tuple[Case, ...]:
        """沒有完成模擬的各次。"""
        return tuple(case for case in self.cases if case.error is not None)

    def column(self, metric: int) -> np.ndarray:
        """第 ``metric`` 個指標（由 0 起算）在各次模擬的數值。"""
        return np.array([case.readings[metric].value for case in self.cases], dtype=np.float64)


def grid(*values: Iterable[Any]) -> tuple[tuple[Any, ...], ...]:
    """每個參數各一列數值的全部組合，最後一個參數變化最快。"""
    columns = [tuple(column) for column in values]
    check_count(math.prod(map(len, columns)) if columns else 0)
    return tuple(product(*columns))


def run_sweep(
    model: Model,
    settings: SimulationSettings,
    parameters: Sequence[Parameter],
    rows: Iterable[Sequence[Any]],
    metrics: Sequence[Metric],
    *,
    cancelled: Callable[[], bool] | None = None,
    on_case: Callable[[Case, Result | None], None] | None = None,
) -> SweepResult:
    """依序以 ``rows`` 的每一列參數模擬，並取得 ``metrics``；``model`` 不變。

    ``rows`` 的每一列依 ``parameters`` 的順序，寫法和 ``Model.set_params`` 相同；所有的組合用
    ``grid``，成對改變時直接列出。參數、指標或模擬設定有誤，或模型原本就不能模擬時立即丟出錯誤。
    之後某一次失敗（例如數值超出範圍或發散）只記在那一次，並繼續其餘的。

    ``cancelled`` 在每個時間步查詢，回傳 True 時中止，進行到一半的那一次不列入結果。
    ``on_case`` 在每一次結束後呼叫，可以取得完整的紀錄；不能編譯時沒有紀錄。結果本身不保留紀錄。
    """
    cancelled = cancelled or (lambda: False)
    parameters = tuple(Parameter(*p) for p in parameters)
    metrics, rows = tuple(metrics), tuple(tuple(row) for row in rows)
    base = _copy(model)
    specs = parameter_specs(base, parameters)
    _check_rows(rows, parameters)
    _check_metrics(
        metrics, prepare(base, settings).result, float(exact_seconds(settings.stop_time))
    )
    names = {path: name for path, name, _ in base.walk()}
    cases: list[Case] = []
    with warnings.catch_warnings():
        # 紀錄不完整時由各個指標說明。
        warnings.simplefilter("ignore", RecordingLimitWarning)
        for row in rows:
            if cancelled():
                break
            text = "、".join(
                f"「{names[p.path]}」的{spec.label} = {_value_text(spec, value)}"
                for p, spec, value in zip(parameters, specs, row, strict=True)
            )
            simulation, error = None, None
            try:
                simulation = prepare(_changed(base, parameters, row), settings)
                if not _finished(simulation, settings, cancelled):
                    break
            except LabControlError as found:
                error = found
            except Exception as found:  # 自訂程式碼或外掛的例外，不影響其餘的模擬
                error = SweepError(
                    f"模擬時發生例外（{type(found).__name__}：{found}）",
                    fix="以這組參數單獨模擬，找出發生例外的模組",
                )
                error.__cause__ = found
            result = None if simulation is None else simulation.result
            readings = tuple(_read(m, result, error) for m in metrics)
            case = Case(row, text, readings, error)
            cases.append(case)
            if on_case is not None:
                on_case(case, result)
    return SweepResult(parameters, metrics, tuple(cases), len(rows))


# --- 執行 ---


def _copy(model: Model) -> Model:
    """可以修改與執行的複本；原本已經同意的程式碼仍然同意，還沒有同意的由檢查拒絕。"""
    result = model.copy()
    pending = model.pending_code
    result.approve_code({p: c for p, c in result.pending_code.items() if p not in pending})
    return result


def _changed(base: Model, parameters: Sequence[Parameter], row: Sequence[Any]) -> Model:
    model = _copy(base)
    # 同一個模組的參數一起修改，互相限制的參數（例如上下限）才不會在途中被拒絕。
    changes: dict[str, dict[str, Any]] = {}
    for (path, name), value in zip(parameters, row, strict=True):
        changes.setdefault(path, {})[name] = value
    levels = Levels(model)
    for path, values in changes.items():
        *outer, block_id = path.split(SEPARATOR)
        levels.open(tuple(outer))
        levels.model.set_params(block_id, values)
        levels.commit()
    return model


def _finished(
    simulation: Simulation, settings: SimulationSettings, cancelled: Callable[[], bool]
) -> bool:
    """執行到結束時間；中途取消時回傳 False。"""
    stopped = False

    def watch(running: Simulation) -> None:
        nonlocal stopped
        if cancelled():
            stopped = True
            running.close()

    with simulation:
        simulation.run(settings.stop_time, watch)
    return not stopped


# --- 檢查設定 ---


def parameter_specs(model: Model, parameters: Sequence[Parameter]) -> tuple[ParamSpec, ...]:
    """各參數的規格；找不到、重複或不能掃描時丟出錯誤。"""
    if not parameters:
        raise SweepError("沒有要改變的參數", fix="至少指定一個參數")
    if len(set(parameters)) != len(parameters):
        raise SweepError("同一個參數指定了兩次", fix="每個參數只列出一次")
    found = []
    for path, name in parameters:
        node = model.find(path)
        if node.problem is not None:
            raise node.problem
        specs = {spec.name: spec for spec in node.block.spec.params}
        if name not in specs:
            raise SweepError(
                f"沒有參數「{name}」",
                fix=f"可用的參數：{'、'.join(specs) or '（無）'}",
                block=node.name,
            )
        if specs[name].kind is ParamKind.TEXT:
            raise SweepError(
                f"「{specs[name].label}」是文字，不能掃描",
                fix="選擇數值或選項的參數",
                block=node.name,
            )
        found.append(specs[name])
    return tuple(found)


def check_count(count: int) -> None:
    """模擬的次數是否在允許的範圍內。"""
    if not count:
        raise SweepError("沒有要模擬的數值", fix="每個參數至少填入一個數值")
    if count > MAX_CASES:
        raise SweepError(
            f"需要模擬 {count} 次，超過上限 {MAX_CASES} 次", fix="減少參數或數值的個數"
        )


def _check_rows(rows: Sequence[tuple[Any, ...]], parameters: Sequence[Parameter]) -> None:
    check_count(len(rows))
    for number, row in enumerate(rows, 1):
        if len(row) != len(parameters):
            raise SweepError(
                f"第 {number} 次有 {len(row)} 個數值，但有 {len(parameters)} 個參數",
                fix="每一次依參數的順序各填一個數值",
            )


def _check_metrics(metrics: Sequence[Metric], empty: Result, end: float) -> None:
    """以還沒有開始的模擬檢查訊號與單位，才不會算完才發現。"""
    if not metrics:
        raise SweepError("沒有指定指標", fix="至少指定一個指標")
    for metric in metrics:
        for trace in filter(None, (metric.signal, metric.command)):
            _, series, _ = _find(empty, trace)
            if series.kind is SignalKind.ENUM:
                raise SweepError(f"訊號「{series.name}」是列舉，不能計算", fix="改用數值的訊號")
        _, series, _ = _find(empty, metric.signal)
        if metric.unit is not None:
            own = _OWN_UNIT.get(metric.measure)
            if own is None:
                series.to(metric.unit)
            else:
                conversion(own, metric.unit)
        for value in (metric.start, metric.stop):
            if value is not None and not 0 <= value <= end:
                raise SweepError(
                    f"指標「{metric.measure.label}」的時間 {value:g} 秒"
                    f"不在模擬的 0 到 {end:g} 秒之內",
                    fix="修改時間的範圍，或延長模擬的結束時間",
                )


def _find(result: Result, trace: Trace) -> tuple[Record, Series, tuple[str, np.ndarray]]:
    """紀錄、訊號，以及其中一個元素的名稱與數值。"""
    record = next((r for r in result.records if r.block_id == trace.record), None)
    if record is None:
        known = "、".join(f"{r.block_id}（{r.name}）" for r in result.records)
        raise SweepError(
            f"沒有記錄模組「{trace.record}」",
            fix=f"可用的記錄模組：{known or '（無，先加入示波器資料模組）'}",
        )
    found = [(series, item) for series in record.series for item in series.elements()]
    if trace.signal is None and len(found) == 1:
        return record, *found[0]
    for series, item in found:
        if item[0] == trace.signal:
            return record, series, item
    what = "沒有指定訊號" if trace.signal is None else f"沒有訊號「{trace.signal}」"
    names = "、".join(name for _, (name, _) in found[:20]) + (" 等" if len(found) > 20 else "")
    raise SweepError(f"紀錄中{what}", fix=f"可用的訊號：{names}", block=record.name)


# --- 指標 ---


def _read(metric: Metric, result: Result | None, failure: LabControlError | None) -> Reading:
    value, notes = math.nan, ()
    if failure is None:
        assert result is not None
        try:
            value, notes = _measured(metric, result)
        except LabControlError as error:
            failure = error
    return Reading(value, metric.accepts(value) if metric.limited else None, failure, notes)


def _measured(metric: Metric, result: Result) -> tuple[float, tuple[str, ...]]:
    output = _variable(metric, result, metric.signal)
    if metric.measure.of_step:
        return _step_measured(metric, result, output)
    time, values = output.time, output.values
    if metric.measure is Measure.FINAL:
        values, time = values[-1:], time[-1:]
    _check_finite(output.name, values)
    notes = ()
    end = metric.stop
    if end is None:  # 抽樣或離散的紀錄可能比其他紀錄早結束
        end = max(float(record.time[-1]) for record in result.records if len(record.time))
    if metric.measure is Measure.FINAL and end - time[-1] > _room(end):
        notes = (f"使用最後一筆紀錄，時刻是 {time[-1]:.6g} 秒",)
    return _VALUES[metric.measure](time, values), notes


def _step_measured(
    metric: Metric, result: Result, output: Variable
) -> tuple[float, tuple[str, ...]]:
    _check_finite(output.name, output.values)
    command = None
    if metric.command is not None:
        command = _variable(metric, result, metric.command, convert=False)
    found = measure_step(output, command, at=metric.start, stop=metric.stop, band=metric.band)
    value = getattr(found, metric.measure.value)
    if math.isnan(value):
        raise SweepError(
            f"不能計算{metric.measure.label}：{'；'.join(found.notes)}",
            fix="確認命令和訊號是同一種量，且單位相同",
        )
    own = _OWN_UNIT.get(metric.measure)
    if own is not None and metric.unit is not None:
        value = conversion(own, metric.unit).apply(value)
    return float(value), found.notes


def _variable(metric: Metric, result: Result, trace: Trace, *, convert: bool = True) -> Variable:
    """指標使用的時間序列。步階響應的指標還需要步階之前的資料，因此只有其他指標截取時間。"""
    record, series, (name, values) = _find(result, trace)
    _check_complete(metric, record)
    unit = series.unit
    if convert and metric.unit is not None and metric.measure not in _OWN_UNIT:
        if unit is None:  # 掃描的數值沒有寫單位時，推導不出訊號的單位
            raise SweepError(
                f"訊號「{name}」沒有單位，不能換算成 {metric.unit}",
                fix="掃描的數值也寫明單位，和模型中的參數相同",
            )
        values = conversion(unit, metric.unit, series.temperature).apply(values)
        unit = metric.unit
    time = record.time
    if not metric.measure.of_step:
        low = -math.inf if metric.start is None else metric.start - _room(metric.start)
        high = math.inf if metric.stop is None else metric.stop + _room(metric.stop)
        inside = (time >= low) & (time <= high)
        time, values = time[inside], values[inside]
        if not len(time):
            raise SweepError("指定的時間範圍內沒有資料", fix="加大範圍，或縮短抽樣間隔")
    return Variable(usable_name(name), values.astype(np.float64), unit, time, series.temperature)


def _check_complete(metric: Metric, record: Record) -> None:
    """達到筆數上限時，只有使用的範圍仍完整才能計算，否則會得到錯誤的最大值。"""
    if not record.dropped:
        return
    if record.recording.keep == "latest":
        complete = metric.measure is Measure.FINAL or (
            not metric.measure.of_step
            and metric.start is not None
            and metric.start >= record.time[0]
        )
    else:
        complete = metric.stop is not None and metric.stop <= record.time[-1]
    if not complete:
        raise SweepError(
            f"紀錄達到筆數上限，缺少 {record.dropped} 筆，不能計算{metric.measure.label}",
            fix="加大記錄模組的筆數上限或抽樣間隔",
            block=record.name,
        )


def _check_finite(name: str, values: np.ndarray) -> None:
    if not np.isfinite(values).all():
        raise SweepError(f"訊號「{name}」含有無限大或 NaN", fix="檢查模型中的除法與數學函數")


def _mean(time: np.ndarray, values: np.ndarray) -> float:
    """對時間的平均，兩筆之間以直線連接；變步長的間隔不固定，不能直接平均各筆。"""
    if len(time) == 1:
        return float(values[0])
    return float(np.trapezoid(values, time) / (time[-1] - time[0]))


_VALUES: dict[Measure, Callable[[np.ndarray, np.ndarray], float]] = {
    Measure.FINAL: lambda t, y: float(y[-1]),
    Measure.MAXIMUM: lambda t, y: float(y.max()),
    Measure.MINIMUM: lambda t, y: float(y.min()),
    Measure.MAGNITUDE: lambda t, y: float(np.abs(y).max()),
    Measure.RANGE: lambda t, y: float(np.ptp(y)),
    Measure.MEAN: _mean,
    Measure.RMS: lambda t, y: math.sqrt(_mean(t, y**2)),
}


def _room(time: float) -> float:
    """比較時刻時容許的捨入誤差。"""
    return 1e-9 * max(1.0, abs(time))


def _value_text(spec: ParamSpec, value: Any) -> str:
    """使用者填寫的數值與單位；不合規定的值也要能顯示。"""
    if isinstance(value, Quantity):
        if isinstance(value.value, float):  # 抽樣的數值不需要列出全部的位數
            return f"{format_number(value.value)} {value.unit}"
        return str(value)
    try:
        return describe_param(spec, spec.check(value))
    except LabControlError:
        return str(value)
