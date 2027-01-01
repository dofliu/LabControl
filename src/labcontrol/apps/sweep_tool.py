"""參數掃描與公差分析的介面使用的部分：讀取填寫的文字、計算，整理成圖、表格與程式。不依賴 Qt。"""

from __future__ import annotations

import enum
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from labcontrol.analysis.workspace import Variable, usable_name
from labcontrol.apps.checking import prepare
from labcontrol.apps.modelsource import ModelCopy
from labcontrol.apps.paramtext import (
    describe_param,
    format_number,
    normalized,
    parse_number,
    parse_param,
    value_text,
)
from labcontrol.apps.partlibrary import PERCENT, Tolerance, tolerance_ends
from labcontrol.apps.sweep import (
    Case,
    Measure,
    Metric,
    Parameter,
    Trace,
    check_count,
    grid,
    run_sweep,
)
from labcontrol.apps.tolerance import (
    Toleranced,
    ToleranceResult,
    run_corners,
    run_sampling,
)
from labcontrol.apps.workbench import Chart, Outcome, Script, SettingsError, labelled
from labcontrol.apps.workbench import Trace as Curve
from labcontrol.core.errors import LabControlError
from labcontrol.core.signals import SignalKind
from labcontrol.core.spec import ParamKind, ParamSpec
from labcontrol.core.units import Quantity, Temperature, entered_temperature, is_temperature

MOST_ROWS = 1000  # 表格最多列出的次數；全部的數值在工作區的變數中
MOST_CURVES = 6  # 更多時圖例放不下，顏色也不容易分辨
_MOST_NOTES = 3

_NUMBER = r"(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"
_RANGE = re.compile(r"(.+?)\s*(?:到|~)\s*(.+?)(?:\s*,?\s*共\s*(\d+)\s*個?)?")
_EVEN = re.compile(rf"(?:±|\+/?-)?\s*({_NUMBER})\s*(.*)")
_UNEVEN = re.compile(rf"-\s*({_NUMBER})\s*[/,]?\s*\+\s*({_NUMBER})\s*(.*)")
_RANGE_FIX = "例如「1 到 4，共 7 個」，或直接列出「1, 2, 4」"


class Kind(enum.Enum):
    """產生各次參數的方法。"""

    SWEEP = "參數掃描：全部的組合"
    SAMPLING = "公差分析：抽樣"
    CORNERS = "公差分析：上下限的組合"

    @property
    def tolerance(self) -> bool:
        return self is not Kind.SWEEP


@dataclass(frozen=True)
class ParamChoice:
    """可以改變的參數。``text`` 與 ``unit`` 是模型中的值，``value`` 是沒有轉換的值。"""

    parameter: Parameter
    label: str
    spec: ParamSpec
    value: Any
    text: str
    unit: str

    @property
    def listed(self) -> bool:
        """是否由名稱選擇，而不是填入數值。"""
        return self.spec.kind in (ParamKind.CHOICE, ParamKind.BOOLEAN)

    def suits(self, kind: Kind) -> bool:
        """整數與選項沒有公差。"""
        return not kind.tolerance or self.spec.kind in (ParamKind.REAL, ParamKind.ARRAY)


@dataclass(frozen=True)
class TraceChoice:
    """可以計算指標的訊號。"""

    trace: Trace
    label: str
    unit: str | None
    temperature: Temperature | None


class StudySource(ModelCopy):
    """另外列出可以改變的參數與記錄的訊號。沒有記錄任何訊號時丟出錯誤。"""

    def __init__(self, *args: Any, **options: Any) -> None:
        super().__init__(*args, **options)
        records = prepare(self.model, self.settings).result.records
        self.params = tuple(
            _choice(path, name, spec, node.params.get(spec.name, spec.default))
            for path, name, node in self.model.walk()
            for spec in node.block.spec.params
            if _selectable(spec, node.params.get(spec.name, spec.default))
        )
        self.traces = tuple(
            TraceChoice(
                Trace(record.block_id, name),
                name if len(records) == 1 else f"{record.name}／{name}",
                series.unit,
                series.temperature,
            )
            for record in records
            for series in record.series
            if series.kind is not SignalKind.ENUM
            for name, _ in series.elements()
        )
        if not self.traces:
            raise SettingsError(
                "模型沒有記錄任何數值的訊號", fix="加入「示波器資料」模組，並接上要比較的訊號"
            )

    def param(self, parameter: Parameter) -> ParamChoice:
        return next(p for p in self.params if p.parameter == parameter)

    def trace(self, trace: Trace) -> TraceChoice:
        return next(t for t in self.traces if t.trace == trace)


def _selectable(spec: ParamSpec, value: Any) -> bool:
    """文字不能掃描；可以是陣列的參數只處理目前填入單一數值的。"""
    if spec.kind is ParamKind.ARRAY:
        plain = value.value if isinstance(value, Quantity) else value
        return 0 in spec.ndim and np.ndim(plain) == 0
    return spec.kind is not ParamKind.TEXT


def _choice(path: str, name: str, spec: ParamSpec, value: Any) -> ParamChoice:
    if isinstance(value, Quantity):
        text, unit = value_text(value.value), value.unit
    elif spec.kind in (ParamKind.CHOICE, ParamKind.BOOLEAN):
        text, unit = describe_param(spec, value), ""
    else:
        text, unit = value_text(value), spec.unit or ""
    unit = "" if unit == "1" else unit
    return ParamChoice(Parameter(path, spec.name), f"{name}：{spec.label}", spec, value, text, unit)


# --- 填寫的文字 ---


def read_values(choice: ParamChoice, text: str, unit: str) -> tuple[Any, ...]:
    """要掃描的數值：直接列出，或「起點 到 終點，共幾個」。選項可以填名稱或代號。"""
    text = normalized(text)
    if choice.listed:
        return tuple(_option(choice, part.strip()) for part in re.split("[,、;]", text) if part)
    found = _RANGE.fullmatch(text)
    if found:
        numbers = _spaced(choice, *found.groups())
    else:
        numbers = [part for part in re.split(r"[,、;\s]+", text) if part]
    values = tuple(parse_param(choice.spec, part, unit) for part in numbers)
    for value in values:
        if not math.isfinite(value.value if isinstance(value, Quantity) else value):
            raise SettingsError(f"「{choice.label}」的數值不是有限的數字", fix="改用有限的數字")
    if not values:
        raise SettingsError(f"「{choice.label}」沒有填入數值", fix=_RANGE_FIX)
    return values


def _spaced(choice: ParamChoice, first: str, last: str, count: str | None) -> list[str]:
    """平均分布的數值，以文字表示；尾數不會出現 0.30000000000000004。"""
    low, high = (parse_number(x, choice.label) for x in (first, last))
    number = 0 if count is None else int(count)
    if number < 2:
        raise SettingsError(f"「{choice.label}」沒有寫明要幾個數值", fix=_RANGE_FIX)
    check_count(number)
    if not (math.isfinite(low) and math.isfinite(high)):
        raise SettingsError(f"「{choice.label}」的範圍不是有限的數字", fix="改用有限的數字")
    values = [float(f"{x:.12g}") for x in np.linspace(low, high, number)]
    if choice.spec.kind is ParamKind.INTEGER and not all(x.is_integer() for x in values):
        raise SettingsError(
            f"「{choice.label}」只能是整數，但這個範圍平均分成 {number} 個時不是",
            fix="修改個數，或直接列出數值",
        )
    return [value_text(x) for x in values]


def _option(choice: ParamChoice, text: str) -> Any:
    options = option_names(choice.spec)
    for value, label in options.items():
        if text in (label, str(value)):
            return value
    raise SettingsError(
        f"「{choice.label}」沒有「{text}」這個選項", fix=f"填入：{'、'.join(options.values())}"
    )


def option_names(spec: ParamSpec) -> dict[Any, str]:
    return dict(spec.choices) if spec.choices else {True: "真", False: "假"}


def read_tolerance(choice: ParamChoice, text: str) -> Tolerance:
    """公差，例如 ``5%``、``±0.1 ohm`` 或 ``-1/+2 %``；兩側的上下限已經確認符合參數的規格。"""
    text = normalized(text)
    uneven, even = _UNEVEN.fullmatch(text), _EVEN.fullmatch(text)
    if uneven:
        minus, plus, unit = uneven.groups()
    elif even:
        minus, unit = even.groups()
        plus = minus
    else:
        raise SettingsError(
            f"「{choice.label}」的公差「{text}」看不懂", fix="例如 5%、±0.1 V 或 -1/+2 %"
        )
    if not unit and choice.unit:
        raise SettingsError(
            f"「{choice.label}」的公差「{text}」沒有單位",
            fix=f"寫明 {text}% 或 {text} {choice.unit}",
        )
    tolerance = Tolerance(float(minus), float(plus), unit or "1")
    low, high = tolerance_range(choice, tolerance)
    if low == high:
        raise SettingsError(
            f"「{choice.label}」的公差沒有使數值改變",
            fix="填入大於 0 的公差；標稱值是 0 時不能用 %",
        )
    return tolerance


def tolerance_range(choice: ParamChoice, tolerance: Tolerance) -> tuple[float, float]:
    """以模型中的單位表示的下限與上限。"""
    value = choice.value
    if choice.unit and not isinstance(value, Quantity):
        value = Quantity(value, choice.unit)
    low, high = tolerance_ends(choice.spec, value, tolerance)
    return tuple(x.value if isinstance(x, Quantity) else x for x in (low, high))


@dataclass(frozen=True)
class MetricEntry:
    """一個指標填寫的文字。"""

    signal: Trace
    measure: Measure = Measure.FINAL
    unit: str = ""
    minimum: str = ""
    maximum: str = ""
    start: str = ""
    stop: str = ""
    command: Trace | None = None


def usual_unit(measure: Measure, signal: TraceChoice) -> str:
    """還沒有填寫時使用的單位。"""
    if measure is Measure.OVERSHOOT:
        return PERCENT
    if measure in (Measure.RISE_TIME, Measure.SETTLING_TIME):
        return "s"
    return "" if signal.unit in (None, "1") else signal.unit


def read_metric(entry: MetricEntry) -> Metric:
    names = {"minimum": "下限", "maximum": "上限", "start": "開始", "stop": "結束"}
    numbers = {
        name: parse_number(text, label) if (text := getattr(entry, name).strip()) else None
        for name, label in names.items()
    }
    command = entry.command if entry.measure.of_step else None
    if command is None and entry.measure is Measure.STEADY_ERROR:
        raise SettingsError("「穩態誤差」需要命令才能計算", fix="在「命令」選擇命令的訊號")
    if command is None and entry.measure.of_step and numbers["start"] is None:
        raise SettingsError(
            f"「{entry.measure.label}」不知道步階的時刻",
            fix="在「開始」填入步階的時刻（秒），或在「命令」選擇命令的訊號",
        )
    unit = entry.unit.strip() or None
    return Metric(entry.measure, entry.signal, unit, command=command, **numbers)


@dataclass(frozen=True)
class StudySettings:
    """掃描時使用 ``columns``（每個參數與它的各個數值），公差分析時使用 ``items``。"""

    kind: Kind
    metrics: tuple[Metric, ...]
    columns: tuple[tuple[Parameter, tuple[Any, ...]], ...] = ()
    items: tuple[Toleranced, ...] = ()
    count: int = 200
    seed: int = 1

    @property
    def parameters(self) -> tuple[Parameter, ...]:
        if self.kind.tolerance:
            return tuple(item.parameter for item in self.items)
        return tuple(parameter for parameter, _ in self.columns)

    @property
    def total(self) -> int:
        """需要模擬的次數，公差分析包含標稱值的一次。"""
        if self.kind is Kind.SWEEP:
            return math.prod(len(values) for _, values in self.columns)
        return 1 + (self.count if self.kind is Kind.SAMPLING else 2 ** len(self.items))


def check(settings: StudySettings) -> None:
    """開始之前先檢查，指出要填寫的欄位。"""
    if not settings.parameters:
        what = "公差" if settings.kind.tolerance else "數值"
        raise SettingsError(
            "還沒有選擇要改變的參數", fix=f"在參數的表格填入{what}，沒有填寫的參數不改變"
        )
    if not settings.metrics:
        raise SettingsError("還沒有指標", fix="按「加入指標」")
    check_count(settings.total)


# --- 計算 ---


def analyse(
    source: StudySource,
    settings: StudySettings,
    cancelled: Callable[[], bool] | None = None,
    finished: Callable[[], object] | None = None,
) -> Outcome:
    """``finished`` 在每一次模擬結束後呼叫。中途取消時，以已經完成的各次整理結果。"""
    check(settings)
    options = {
        "cancelled": cancelled,
        "on_case": None if finished is None else lambda *_: finished(),
    }
    model, simulation, metrics = source.model, source.settings, settings.metrics
    if settings.kind is Kind.SWEEP:
        rows = grid(*(values for _, values in settings.columns))
        result = run_sweep(model, simulation, settings.parameters, rows, metrics, **options)
        cases, done = result.cases, len(result.cases)
    else:
        if settings.kind is Kind.SAMPLING:
            options |= {"count": settings.count, "seed": settings.seed}
        run = run_sampling if settings.kind is Kind.SAMPLING else run_corners
        result = run(model, simulation, settings.items, metrics, **options)
        cases, done = result.cases, len(result.cases) + (result.nominal is not None)
    if not cases:
        raise SettingsError("已取消，完成的次數不足以整理結果", fix="重新執行")
    notes = []
    if result.interrupted:
        notes.append(f"已取消，只使用完成的 {done} 次（原本是 {settings.total} 次）")
    notes += source.notes
    study = _Study(source, settings, cases)
    if isinstance(result, ToleranceResult):
        return study.tolerance_outcome(result, notes)
    return study.sweep_outcome(notes)


class _Names:
    """各參數與指標的名稱、單位，以及加入工作區時的變數名稱。"""

    def __init__(self, source: StudySource, settings: StudySettings) -> None:
        self.params = [source.param(p) for p in settings.parameters]
        self.signals = [source.trace(m.signal) for m in settings.metrics]
        self.metrics = settings.metrics
        self.titles: list[str] = []
        for metric, signal in zip(self.metrics, self.signals, strict=True):
            base = title = f"{signal.label} {metric.measure.label}"
            number = 2
            while title in self.titles:  # 同一個訊號的指標只有時間不同
                title, number = f"{base} {number}", number + 1
            self.titles.append(title)
        used: set[str] = set()
        self.variables: list[str] = []
        for text in (*(p.label for p in self.params), *self.titles):
            self.variables.append(usable_name(text, used))
            used.add(self.variables[-1])

    @property
    def metric_variables(self) -> list[str]:
        return self.variables[len(self.params) :]

    def unit(self, index: int) -> str | None:
        """第幾個指標的單位；沒有填寫時是 SI。"""
        metric = self.metrics[index]
        if metric.unit is not None:
            return metric.unit
        if metric.measure is Measure.OVERSHOOT:
            return "1"
        if metric.measure in (Measure.RISE_TIME, Measure.SETTLING_TIME):
            return "s"
        return self.signals[index].unit

    def column(self, index: int) -> str:
        return labelled(self.titles[index], self.unit(index))

    def temperature(self, index: int) -> Temperature | None:
        unit = self.unit(index)
        if unit is None or not is_temperature(unit):
            return None
        if self.metrics[index].measure in (Measure.RANGE, Measure.STEADY_ERROR):
            return Temperature.DIFFERENCE
        return self.signals[index].temperature or Temperature.ABSOLUTE


class _Study:
    """一次分析的結果，整理成圖、表格與變數。"""

    def __init__(self, source: StudySource, settings: StudySettings, cases: Sequence[Case]) -> None:
        self.settings, self.cases = settings, cases
        self.names = _Names(source, settings)
        self.values = [
            np.array([case.readings[i].value for case in cases], dtype=np.float64)
            for i in range(len(settings.metrics))
        ]

    # --- 參數掃描 ---

    def sweep_outcome(self, notes: list[str]) -> Outcome:
        names, cases = self.names, self.cases
        failed = sum(case.error is not None for case in cases)
        if failed:
            notes.append(f"{failed} 次沒有完成模擬，原因列在表格的最後一欄")
        limited = [i for i, m in enumerate(self.settings.metrics) if m.limited]
        if limited:
            passed = sum(all(c.readings[i].passed for i in limited) for c in cases)
            notes.append(f"{passed}／{len(cases)} 次符合全部的限制")
        charts, more = self._sweep_charts()
        notes += more
        if any(p.listed for p in names.params):
            notes.append("選項只列在表格，不加入工作區")
        titles = (
            "次",
            "結果",
            *(labelled(p.label, self._unit(j)) for j, p in enumerate(names.params)),
            *(names.column(i) for i in range(len(names.titles))),
            "說明",
        )
        rows = tuple(
            (
                str(number),
                self._verdict(case),
                *(self._plain_text(j, value) for j, value in enumerate(case.values)),
                *(_reading_text(reading.value) for reading in case.readings),
                self._reason(case),
            )
            for number, case in enumerate(cases[:MOST_ROWS], 1)
        )
        if len(cases) > MOST_ROWS:
            notes.append(f"表格只列出前 {MOST_ROWS} 次；全部的數值在工作區的變數中")
        return Outcome(
            self._variables(), charts, titles, rows, (*notes, *self._reading_notes(cases))
        )

    def _unit(self, index: int) -> str | None:
        """掃描時使用的單位；每個參數的各個數值都相同。"""
        value = self.cases[0].values[index]
        return value.unit if isinstance(value, Quantity) else None

    def _plain_text(self, index: int, value: Any, *, unit: bool = False) -> str:
        choice = self.names.params[index]
        if choice.listed:
            return option_names(choice.spec)[value]
        text = format_number(_plain(value))
        return f"{text} {value.unit}" if unit and isinstance(value, Quantity) else text

    def _verdict(self, case: Case) -> str:
        if case.error is not None:
            return "失敗"
        if any(reading.error is not None for reading in case.readings):
            return "不能計算"
        passed = [reading.passed for reading in case.readings if reading.passed is not None]
        return "完成" if not passed else "符合" if all(passed) else "不符合"

    def _reason(self, case: Case) -> str:
        if case.error is not None:
            return case.error.reason
        problems = [r.error.reason for r in case.readings if r.error is not None]
        problems += [
            f"{title}不符合限制"
            for title, reading in zip(self.names.titles, case.readings, strict=True)
            if reading.passed is False and reading.error is None
        ]
        return "；".join(dict.fromkeys(problems))

    def _sweep_charts(self) -> tuple[tuple[Chart, ...], list[str]]:
        """橫軸是數值最多的參數，其他參數的每一種組合各一條線。"""
        cases, names = self.cases, self.names
        sizes = [
            0 if p.listed else len({_plain(case.values[j]) for case in cases})
            for j, p in enumerate(names.params)
        ]
        axis = sizes.index(max(sizes))
        if not sizes[axis]:
            x, x_label, groups = (
                np.arange(1.0, len(cases) + 1),
                "第幾次",
                {(): [*range(len(cases))]},
            )
        else:
            x = np.array([_plain(case.values[axis]) for case in cases], dtype=np.float64)
            x_label = labelled(names.params[axis].label, self._unit(axis))
            groups = {}
            for k, case in enumerate(cases):
                groups.setdefault((*case.values[:axis], *case.values[axis + 1 :]), []).append(k)
        others = [j for j in range(len(names.params)) if j != axis] if sizes[axis] else []
        notes = []
        if others:
            notes.append(f"圖例依序是：{'、'.join(names.params[j].label for j in others)}")
        if len(groups) > MOST_CURVES:
            notes.append(f"圖只畫出 {len(groups)} 組中的前 {MOST_CURVES} 組，其餘在表格中")
        charts = []
        for i, title in enumerate(names.titles):
            curves = []
            for key, members in [*groups.items()][:MOST_CURVES]:
                order = np.array(members)[np.argsort(x[members], kind="stable")]
                y = np.where(np.isfinite(self.values[i][order]), self.values[i][order], np.nan)
                name = "、".join(
                    self._plain_text(j, value, unit=True)
                    for j, value in zip(others, key, strict=True)
                )
                curves += _joined_marks(name or title, x[order], y, line=bool(sizes[axis]))
            curves += self._limit_curves(i, float(x.min()), float(x.max()))
            charts.append(Chart(tuple(curves), x_label, names.column(i), title=title))
        return tuple(charts), notes

    def _limit_curves(self, index: int, low: float, high: float) -> list[Curve]:
        """水平的上下限。"""
        metric = self.settings.metrics[index]
        return [
            Curve(name, np.array([low, high]), np.array([limit, limit]))
            for name, limit in (("下限", metric.minimum), ("上限", metric.maximum))
            if limit is not None
        ]

    # --- 公差分析 ---

    def tolerance_outcome(self, result: ToleranceResult, notes: list[str]) -> Outcome:
        rows: list[tuple[str, ...]] = []
        for i in range(len(self.names.titles)):
            rows += self._tolerance_rows(result, i, notes)
        limited = sum(m.limited for m in self.settings.metrics)
        if limited > 1:
            rows.append(("全部的限制", *_ratio_row(result, None)))
        failed = sum(case.error is not None for case in self.cases)
        if failed:
            first = next(case for case in self.cases if case.error is not None)
            notes.append(f"{failed} 次沒有完成模擬，例如 {first.text}：{first.error.reason}")
        notes.append("假設各參數互不相關；公差由使用者填寫，沒有填寫的參數視為沒有誤差")
        charts = []
        for i in range(len(self.names.titles)):
            sampled = self.settings.kind is Kind.SAMPLING
            charts.append((self._histogram if sampled else self._corner_chart)(result, i, notes))
        every = [*self.cases] if result.nominal is None else [result.nominal, *self.cases]
        return Outcome(
            self._variables(),
            tuple(chart for chart in charts if chart is not None),
            ("指標", "項目", "數值", "說明"),
            tuple(rows),
            (*dict.fromkeys(notes), *self._reading_notes(every)),
        )

    def _tolerance_rows(
        self, result: ToleranceResult, index: int, notes: list[str]
    ) -> list[tuple[str, ...]]:
        title, unit = self.names.titles[index], self.names.unit(index)

        def quantity(value: float, sign: str = "") -> str:
            text = _reading_text(value, sign)
            return text if unit in (None, "1") or not math.isfinite(value) else f"{text} {unit}"

        rows = []
        if result.nominal is not None:
            reading = result.nominal.readings[index]
            state = (
                reading.error.reason
                if reading.error is not None
                else {None: "", True: "符合限制", False: "不符合限制"}[reading.passed]
            )
            rows.append((title, "標稱值", quantity(reading.value), state))
        try:
            found = result.summary(index)
        except LabControlError as error:
            rows.append((title, "範圍", "—", error.reason))
        else:
            rows.append((title, "最小值", quantity(found.minimum), found.lowest.text))
            rows.append((title, "最大值", quantity(found.maximum), found.highest.text))
            if found.mean is not None:
                rows.append((title, "平均值", quantity(found.mean), ""))
            if found.deviation is not None:
                rows.append((title, "標準差", quantity(found.deviation), ""))
            if found.excluded:
                why = "模擬失敗、不能求得，或沒有達到"
                rows.append((title, "沒有計入範圍", f"{found.excluded} 次", why))
            notes += found.notes
        if self.settings.metrics[index].limited:
            rows.append((title, *_ratio_row(result, index)))
        try:
            influences = result.influences(index)
        except LabControlError as error:
            rows.append((title, "參數的影響", "—", f"{error.reason}；{error.fix}"))
            return rows
        for item in influences.items:
            what = f"占變化的 {item.share:.0%}；數值是公差的下限到上限的改變量"
            rows.append((title, f"{item.name}的影響", quantity(item.effect, "+"), what))
        notes += influences.notes
        return rows

    def _histogram(self, result: ToleranceResult, index: int, notes: list[str]) -> Chart | None:
        values = self.values[index][np.isfinite(self.values[index])]
        if not len(values):
            return None
        counts, edges = _histogram(values)
        top = float(counts.max())
        span = float(edges[-1] - edges[0])
        metric = self.settings.metrics[index]
        lines = [("下限", metric.minimum), ("上限", metric.maximum)]
        if result.nominal is not None:
            lines.insert(0, ("標稱值", result.nominal.readings[index].value))
        shown = []
        for name, place in lines:
            if place is None or not math.isfinite(place):
                continue
            if edges[0] - span <= place <= edges[-1] + span:
                shown.append((name, place))
            else:  # 一起畫出時，分布會擠成一條線
                notes.append(f"「{self.names.titles[index]}」的{name}離結果很遠，沒有畫在圖中")
        places = [edges[0], edges[-1], *(place for _, place in shown)]
        margin = 0.05 * (max(places) - min(places))
        ends = min(places) - margin, max(places) + margin
        x = np.concatenate([[ends[0]], np.repeat(edges, 2), [ends[1]]])
        y = np.concatenate([[0, 0], np.repeat(counts, 2), [0, 0]]).astype(np.float64)
        curves = [Curve("次數", x, y)]
        curves += [
            Curve(name, np.array([place, place]), np.array([0.0, 1.05 * top]))
            for name, place in shown
        ]
        title = self.names.titles[index]
        return Chart(tuple(curves), self.names.column(index), "次數", title=title)

    def _corner_chart(self, result: ToleranceResult, index: int, notes: list[str]) -> Chart:
        y = self.values[index]
        x = np.arange(1.0, len(y) + 1)
        title, column = self.names.titles[index], self.names.column(index)
        curves = _joined_marks("各種組合", x, np.where(np.isfinite(y), y, np.nan), line=False)
        ends = np.array([x[0], x[-1]])
        if result.nominal is not None:
            middle = result.nominal.readings[index].value
            if math.isfinite(middle):
                curves.append(Curve("標稱值", ends, np.array([middle, middle])))
        curves += self._limit_curves(index, *ends)
        return Chart(tuple(curves), "第幾種組合", column, title=title)

    # --- 共用 ---

    def _reading_notes(self, cases: Sequence[Case]) -> tuple[str, ...]:
        """計算指標時需要注意的事，相同的只列一次。"""
        found = list(dict.fromkeys(n for c in cases for r in c.readings for n in r.notes))
        rest = len(found) - _MOST_NOTES
        more = [f"另有 {rest} 種類似的提醒"] if rest > 0 else []
        return (*found[:_MOST_NOTES], *more)

    def _variables(self) -> tuple[Variable, ...]:
        names, found = self.names, []
        what = self.settings.kind.value
        for j, choice in enumerate(names.params):
            if choice.listed:
                continue
            unit = self._unit(j)
            values = np.array([_plain(case.values[j]) for case in self.cases], dtype=np.float64)
            note = f"{what}，每一次的參數「{choice.label}」"
            kind = _param_temperature(choice, unit)
            found.append(Variable(names.variables[j], values, unit, None, kind, note=note))
        for i, name in enumerate(names.metric_variables):
            note = f"{what}，每一次的「{names.titles[i]}」"
            kind = names.temperature(i)
            found.append(Variable(name, self.values[i], names.unit(i), None, kind, note=note))
        return tuple(found)


def _histogram(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """每個區間的個數與邊界。"""
    bins = min(40, max(5, math.ceil(math.sqrt(len(values)))))
    low, high = float(values.min()), float(values.max())
    size = max(abs(low), abs(high))
    if high - low > max(1e-12 * size, 1e-300):
        return np.histogram(values, bins)
    # 只差捨入誤差，不能再細分：改用前後 5% 的範圍，區間取奇數個，數值才會全部在正中央。
    half = 0.05 * size if size > 1e-300 else 0.5
    return np.histogram(values, bins | 1, (low - half, high + half))


def _plain(value: Any) -> Any:
    return value.value if isinstance(value, Quantity) else value


def _param_temperature(choice: ParamChoice, unit: str | None) -> Temperature | None:
    if unit is None or not is_temperature(unit):
        return None
    entered = entered_temperature(unit)
    if entered is Temperature.DIFFERENCE:
        return entered
    return choice.spec.temperature_of(unit) or entered or Temperature.ABSOLUTE


def _reading_text(value: float, sign: str = "") -> str:
    if math.isnan(value):
        return "—"
    return "沒有達到" if math.isinf(value) else f"{value:{sign}.6g}"


def _ratio_row(result: ToleranceResult, metric: int | None) -> tuple[str, str, str]:
    ratio = result.ratio(metric)
    count = f"{ratio.passed}／{ratio.total}"
    if ratio.low is None:
        return "符合的組合", count, "只是組合的個數，不能當成良率"
    interval = f"95% 信賴區間 {ratio.low:.1%} 到 {ratio.high:.1%}"
    return "合格的比例", f"{ratio.value:.1%}", f"{count} 次，{interval}"


def _joined_marks(name: str, x: np.ndarray, y: np.ndarray, *, line: bool) -> list[Curve]:
    """各點，需要時另外連成線；沒有數值的地方斷開。"""
    usable = np.isfinite(y)
    if not line:
        return [Curve(name, x[usable], y[usable], marks=True)]
    return [Curve(name, x, y), Curve(name, x[usable], y[usable], marks=True, joined=True)]


# --- 對應的程式 ---


def program(source: StudySource, settings: StudySettings) -> str:
    """和 ``analyse`` 得到相同變數的程式；由存檔的模型開始。"""
    check(settings)
    names = _Names(source, settings)
    script = Script(None, names.variables)
    model, simulation = source.write_loading(script)

    def literal(value: Any) -> str:
        if isinstance(value, Quantity):
            return f"{script.use(Quantity)}({value.value!r}, {value.unit!r})"
        return repr(value)

    metrics = script.temporary("metrics")
    script.add(f"{metrics} = [")
    for metric in settings.metrics:
        given = [script.literal(metric.measure), _trace_code(script, metric.signal)]
        given += [repr(metric.unit)] if metric.unit is not None else []
        for name in ("minimum", "maximum", "start", "stop"):
            if getattr(metric, name) is not None:
                given.append(f"{name}={getattr(metric, name)!r}")
        if metric.command is not None:
            given.append(f"command={_trace_code(script, metric.command)}")
        script.add(f"    {script.use(Metric)}({', '.join(given)}),")
    script.add("]")
    result, case = script.temporary("result"), script.temporary("case")
    if settings.kind is Kind.SWEEP:
        parameters = ", ".join(repr(tuple(p)) for p in settings.parameters)
        rows = script.temporary("rows")
        script.add(f"{rows} = {script.use(grid)}(")
        for _, values in settings.columns:
            script.add(f"    [{', '.join(map(literal, values))}],")
        script.add(")")
        call = script.call(run_sweep, model, simulation, f"[{parameters}]", rows, metrics)
    else:
        items = script.temporary("items")
        script.add(f"{items} = [")
        for item in settings.items:
            t = item.tolerance
            tolerance = f"{script.use(Tolerance)}({t.minus!r}, {t.plus!r}, {t.unit!r})"
            distribution = script.literal(item.distribution)
            script.add(
                f"    {script.use(Toleranced)}({tuple(item.parameter)!r}, "
                f"{tolerance}, {distribution}),"
            )
        script.add("]")
        given = (model, simulation, items, metrics)
        if settings.kind is Kind.SAMPLING:
            call = script.call(run_sampling, *given, count=settings.count, seed=settings.seed)
        else:
            call = script.call(run_corners, *given)
    script.add(f"{result} = {call}")
    _write_variables(script, settings, names, result, case)
    _write_report(script, settings, result, case)
    return script.text()


def _trace_code(script: Script, trace: Trace) -> str:
    return f"{script.use(Trace)}({trace.record!r}, {trace.signal!r})"


def _write_variables(
    script: Script, settings: StudySettings, names: _Names, result: str, case: str
) -> None:
    def add(name: str, values: str, unit: str | None, kind: Temperature | None) -> None:
        given = [repr(name), values]
        given += [repr(unit)] if unit is not None else []
        given += [f"temperature={script.literal(kind)}"] if kind is not None else []
        script.add(f"{name} = {script.use(Variable)}({', '.join(given)})")

    for j, choice in enumerate(names.params):
        if choice.listed:
            continue
        # 公差分析的數值保留模型中的單位；掃描使用填寫的單位。
        unit = choice.unit or None
        if settings.kind is Kind.SWEEP:
            first = settings.columns[j][1][0]
            unit = first.unit if isinstance(first, Quantity) else None
        elif isinstance(choice.value, Quantity):
            unit = choice.value.unit
        part = f"{case}.values[{j}]" + (".value" if unit is not None else "")
        values = f"[{part} for {case} in {result}.cases]"
        add(names.variables[j], values, unit, _param_temperature(choice, unit))
    for i, name in enumerate(names.metric_variables):
        add(name, f"{result}.column({i})", names.unit(i), names.temperature(i))


def _write_report(script: Script, settings: StudySettings, result: str, case: str) -> None:
    if settings.kind is Kind.SWEEP:
        script.add(f"for {case} in {result}.cases:")
        script.add(f"    print({case}.text, [r.value for r in {case}.readings])")
        return
    for i, metric in enumerate(settings.metrics):
        script.add(f"print({result}.summary({i}).minimum, {result}.summary({i}).maximum)")
        if metric.limited:
            script.add(f"print({result}.ratio({i}))")
