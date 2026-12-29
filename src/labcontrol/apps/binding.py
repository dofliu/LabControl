"""把面板元件的值對應到模型的參數與訊號，含單位換算與元素選擇。

``ParamBinding``、``SignalBinding`` 與 ``SignalsBinding`` 是可存檔的設定；模型改變後可能失效，
因此每次載入模型時以 ``link_param``、``link_signal``、``link_signals`` 重新連結，失效時丟出說明
原因的 ``BindingError``。
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any

import numpy as np

from labcontrol.apps.levels import Moves, relocate
from labcontrol.core.errors import LabControlError
from labcontrol.core.expression import is_variable_name
from labcontrol.core.signals import Shape, SignalKind, describe_shape
from labcontrol.core.spec import ParameterError, ParamKind, ParamSpec
from labcontrol.core.units import (
    Conversion,
    Temperature,
    UnitError,
    conversion,
    is_temperature,
)
from labcontrol.engine.compiler import Plan, Signal, Step
from labcontrol.engine.execution import Execution

_NUMERIC = (ParamKind.REAL, ParamKind.INTEGER, ParamKind.ARRAY)
_SAME = 1e-9  # 單位換算後的捨入誤差


class BindingError(LabControlError):
    """綁定的設定有誤，或和目前的模型不符。"""


class ValueKind(Enum):
    """元件提供或接受的值。"""

    NUMBER = "數值"
    BOOLEAN = "真或假"
    TEXT = "文字"


@dataclass(frozen=True)
class ParamBinding:
    """輸入元件對應的參數。

    ``unit`` 是元件使用的單位，None 表示與參數相同（SI）。``element`` 是向量或矩陣中的位置，
    由 1 開始，與示波器的編號相同。``on`` 與 ``off`` 是開關或按鈕為真與為假時的參數值（以
    ``unit`` 表示）；參數本身是布林時不需要。
    """

    block_id: str
    param: str
    unit: str | None = None
    element: tuple[int, ...] = ()
    on: float | str | None = None
    off: float | str | None = None

    @property
    def block_ids(self) -> tuple[str, ...]:
        return (self.block_id,)


@dataclass(frozen=True)
class SignalBinding:
    """顯示元件對應的訊號。``unit`` 與 ``element`` 的意義和 ``ParamBinding`` 相同。"""

    block_id: str
    port: str
    unit: str | None = None
    element: tuple[int, ...] = ()

    @property
    def block_ids(self) -> tuple[str, ...]:
        return (self.block_id,)


@dataclass(frozen=True)
class SignalsBinding:
    """需要多個訊號的元件：變數名稱與對應的訊號，依使用者排列的順序。"""

    signals: tuple[tuple[str, SignalBinding], ...] = ()

    @property
    def block_ids(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(binding.block_id for _, binding in self.signals))


type Binding = ParamBinding | SignalBinding | SignalsBinding


def relocated[T: (ParamBinding, SignalBinding, SignalsBinding)](binding: T, moves: Moves) -> T:
    """模組的路徑改變後的綁定。"""
    if isinstance(binding, SignalsBinding):
        return SignalsBinding(tuple((name, relocated(b, moves)) for name, b in binding.signals))
    return replace(binding, block_id=relocate(binding.block_id, moves))


def link_param(execution: Execution, binding: ParamBinding, given: ValueKind) -> ParamLink:
    """連結參數；``given`` 是元件提供的值。"""
    plan = execution.simulation.plan
    _check_external(plan, binding.block_id, "參數")
    names = {step.block_id: step.block.name for step in plan.steps}
    name = _block_name(names, binding.block_id)
    params = {p.name: p for p in execution.simulation.block(binding.block_id).spec.params}
    spec = params.get(binding.param)
    if spec is None:
        raise BindingError(
            f"沒有參數「{binding.param}」", fix="重新選擇參數，或移除這個元件", block=name
        )
    if not spec.tunable:
        raise BindingError(
            f"參數「{spec.label}」不能在執行中調整", fix="改選可調整的參數", block=name
        )
    where = f"參數「{spec.label}」"
    _check_kinds(where, spec, binding, given, name)
    convert = Conversion(1.0)
    if binding.unit is not None:
        if spec.kind not in (ParamKind.REAL, ParamKind.ARRAY):
            raise BindingError(f"{where}不能換算單位", fix="移除元件的單位", block=name)
    step = next(step for step in plan.steps if step.block_id == binding.block_id)
    unit, temperature = param_quantity(step, spec)
    warning = ""
    if binding.unit is not None:
        kind = temperature or spec.temperature_of(binding.unit)
        convert, warning = _conversion(
            binding.unit, unit, kind, where, name, derived=spec.unit is None
        )
    link = ParamLink(execution, binding, spec, name, convert, unit, temperature, warning)
    if spec.kind is ParamKind.ARRAY or binding.element:
        value = execution.params(binding.block_id)[spec.name]
        _check_element(where, np.shape(value), binding.element, name)
    if given is ValueKind.BOOLEAN and spec.kind is not ParamKind.BOOLEAN:
        for value in (True, False):
            if reason := link.problem(value):
                raise BindingError(
                    f"{'開' if value else '關'}的值不能使用：{reason}", fix="改用其他值", block=name
                )
        if link.convert(True) == link.convert(False):
            raise BindingError("開與關對應相同的值", fix="指定兩個不同的值", block=name)
    return link


def param_quantity(step: Step, spec: ParamSpec) -> tuple[str | None, Temperature | None]:
    """參數的單位與溫度的種類；規格沒有指定時，由使用者輸入的單位得到。"""
    known = step.units.get(spec.name)
    if spec.unit is not None or known is None:
        return spec.unit, spec.temperature if spec.unit is not None else None
    return known.text, known.temperature


def _check_kinds(
    where: str, spec: ParamSpec, binding: ParamBinding, given: ValueKind, name: str
) -> None:
    pair = (binding.on, binding.off)
    if given is ValueKind.BOOLEAN and spec.kind is not ParamKind.BOOLEAN:
        numeric = spec.kind in _NUMERIC
        for value in pair:
            number = isinstance(value, (int, float)) and not isinstance(value, bool)
            if value is None or number != numeric:
                kind = "數值" if numeric else "文字"
                raise BindingError(
                    f"{where}的值是{kind}，還沒有指定開與關各是什麼{kind}",
                    fix=f"把開與關的值都設為{kind}",
                    block=name,
                )
        return
    if pair != (None, None):
        raise BindingError("這個元件不需要開與關的值", fix="移除開與關的值", block=name)
    if spec.kind is ParamKind.BOOLEAN:
        wanted, fix = ValueKind.BOOLEAN, "改用開關或按鈕"
    elif spec.kind in _NUMERIC:
        wanted, fix = ValueKind.NUMBER, "改用滑桿、旋鈕、數值輸入，或值是數值的下拉選單"
    else:
        wanted, fix = ValueKind.TEXT, "改用值是文字的下拉選單"
    if given is not wanted:
        raise BindingError(
            f"{where}需要{wanted.value}，元件提供的是{given.value}", fix=fix, block=name
        )


class ParamLink:
    """已連結的參數。讀寫的值都以元件的單位表示。"""

    def __init__(
        self,
        execution: Execution,
        binding: ParamBinding,
        spec: ParamSpec,
        block_name: str,
        conversion: Conversion,
        unit: str | None,
        temperature: Temperature | None,
        warning: str = "",
    ) -> None:
        self.binding, self.spec, self.block_name = binding, spec, block_name
        self._unit, self.temperature = unit, temperature
        self.warning = warning  # 單位可能有誤，但仍可使用
        self._execution, self._conversion = execution, conversion
        self._index = tuple(i - 1 for i in binding.element)

    @property
    def unit(self) -> str:
        """元件的值使用的單位；沒有單位時是空字串。"""
        return _shown_unit(self.binding.unit, self._unit)

    @property
    def limits(self) -> tuple[float | None, float | None]:
        """參數規格的上下限，以元件的單位表示；沒有限制時是 None。"""
        low, high = (
            None if limit is None else float(self._conversion.invert(limit))
            for limit in (self.spec.minimum, self.spec.maximum)
        )
        return low, high

    def convert(self, value: Any) -> Any:
        """元件的值換算成參數的值（SI）；向量與矩陣是其中一個元素的值。"""
        spec, binding = self.spec, self.binding
        if spec.kind is ParamKind.BOOLEAN:
            return value
        if isinstance(value, bool):
            value = binding.on if value else binding.off
        if spec.kind not in _NUMERIC:
            return value
        if spec.kind is ParamKind.INTEGER:
            if not math.isclose(value, round(value), rel_tol=_SAME):
                raise ParameterError(
                    f"參數「{spec.label}」需要整數", fix="輸入整數", block=self.block_name
                )
            return round(value)
        value = float(self._conversion.apply(value))
        # 元件的端點換算後可能因捨入而略超過上下限。
        for limit in (spec.minimum, spec.maximum):
            if limit is not None and math.isclose(value, limit, rel_tol=1e-12):
                return float(limit)
        return value

    def problem(self, value: Any) -> str:
        """參數規格不接受這個值時的原因與修正方式；可接受時是空字串。"""
        try:
            value = self.convert(value)
            if self.spec.kind is ParamKind.ARRAY:
                value = np.full((1,) * max(self.spec.ndim), value)
            self.spec.check(value)
        except LabControlError as error:
            return f"{error.reason}，{error.fix}"
        return ""

    def read(self) -> Any:
        """參數目前的值，包含等待套用的調整。元件提供真或假，而目前值兩者都不是時為 None。"""
        value = self._current()
        if self.spec.kind is ParamKind.ARRAY:
            value = float(value[self._index])
        if self.binding.on is not None:
            return next((x for x in (True, False) if _same(self.convert(x), value)), None)
        if self.spec.kind in (ParamKind.REAL, ParamKind.ARRAY):
            return float(self._conversion.invert(value))
        return value

    def write(self, value: Any, *, keep: bool = False) -> None:
        """調整參數；不合格時丟出錯誤，參數不變。``keep`` 見 ``Execution.tune``。"""
        name, block_id = self.spec.name, self.binding.block_id
        value = self.convert(value)
        if self._index:
            array = np.array(self._current())
            array[self._index] = value
            value = array
        self._execution.tune(block_id, {name: value}, keep=keep)

    def _current(self) -> Any:
        """參數目前的值（SI）。陣列的大小可能已被其他地方改變，因此每次都檢查元素是否存在。"""
        value = self._execution.params(self.binding.block_id)[self.spec.name]
        if self.spec.kind is ParamKind.ARRAY:
            where = f"參數「{self.spec.label}」"
            _check_element(where, np.shape(value), self.binding.element, self.block_name)
        return value


def link_signal(plan: Plan, binding: SignalBinding) -> SignalLink:
    for position, signal in enumerate(plan.signals):
        if signal.ref == (binding.block_id, binding.port):
            name = signal.block_name
            break
    else:
        _check_external(plan, binding.block_id, "輸出")
        names = {step.block_id: step.block.name for step in plan.steps}
        name = _block_name(names, binding.block_id)
        raise BindingError(
            f"沒有輸出「{binding.port}」", fix="重新選擇訊號，或移除這個元件", block=name
        )
    port = signal.port
    where = f"輸出「{port.label}」"
    convert, warning = Conversion(1.0), ""
    if binding.unit is not None:
        if port.kind is not SignalKind.NUMBER:
            raise BindingError(f"{where}不是數值，不能換算單位", fix="移除元件的單位", block=name)
        convert, warning = _conversion(
            binding.unit, port.unit, port.temperature, where, name, derived=signal.derived
        )
    _check_element(where, signal.shape, binding.element, name)
    return SignalLink(binding, signal, position, name, convert, warning)


class SignalLink:
    """已連結的訊號。"""

    def __init__(
        self,
        binding: SignalBinding,
        signal: Signal,
        position: int,
        block_name: str,
        conversion: Conversion,
        warning: str = "",
    ) -> None:
        self.binding, self.signal, self.block_name = binding, signal, block_name
        self.warning = warning  # 單位可能有誤，但仍可使用
        self._position, self._conversion = position, conversion
        self._index = tuple(i - 1 for i in binding.element)

    @property
    def kind(self) -> ValueKind:
        """``read`` 傳回的值；列舉傳回名稱。"""
        kinds = {SignalKind.NUMBER: ValueKind.NUMBER, SignalKind.BOOLEAN: ValueKind.BOOLEAN}
        return kinds.get(self.signal.port.kind, ValueKind.TEXT)

    @property
    def unit(self) -> str:
        return _shown_unit(self.binding.unit, self.signal.port.unit)

    @property
    def temperature(self) -> Temperature | None:
        return self.signal.port.temperature

    def read(self, values: Sequence[Any]) -> Any:
        """由 ``Execution.latest`` 的訊號取出元件要顯示的值；還沒有資料時是 None。"""
        if not values:
            return None
        value = values[self._position]
        if self._index:
            value = value[self._index]
        port = self.signal.port
        if port.kind is SignalKind.BOOLEAN:
            return bool(value)
        if port.enum is not None:
            return port.enum.members.get(int(value), str(value))
        return float(self._conversion.invert(value))


def link_signals(plan: Plan, binding: SignalsBinding, needed: Iterable[str] = ()) -> SignalsLink:
    """連結一組訊號；``needed`` 是元件用到的變數，缺少時不能使用。"""
    links: dict[str, SignalLink] = {}
    for name, one in binding.signals:
        if not is_variable_name(name):
            raise BindingError(
                f"訊號的名稱「{name}」不能使用",
                fix="以文字開頭，只用文字、數字與底線，例如 x1；不可和 sin、pi 等函數或常數相同",
            )
        if name in links:
            raise BindingError(f"有兩個訊號的名稱都是「{name}」", fix="改用不同的名稱")
        try:
            link = link_signal(plan, one)
            if link.kind is ValueKind.TEXT:
                raise BindingError(
                    "算式不能使用列舉", fix="改選數值或布林的輸出", block=link.block_name
                )
        except BindingError as error:
            raise BindingError(
                f"訊號 {name}：{error.reason}", fix=error.fix, block=error.block
            ) from None
        links[name] = link
    if missing := sorted(set(needed) - links.keys()):
        raise BindingError(
            f"算式用到「{'、'.join(missing)}」，但沒有這個名稱的訊號",
            fix="加入訊號並使用相同的名稱，或修改算式",
        )
    return SignalsLink(binding, links)


class SignalsLink:
    """已連結的一組訊號。"""

    def __init__(self, binding: SignalsBinding, links: dict[str, SignalLink]) -> None:
        self.binding, self.links = binding, links
        found = (f"訊號 {name}：{x.warning}" for name, x in links.items() if x.warning)
        self.warning = next(found, "")

    def read(self, values: Sequence[Any]) -> dict[str, float] | None:
        """同一時刻各變數的值，布林為 1 或 0；還沒有資料時是 None。"""
        if self.links and not values:
            return None
        return {name: float(link.read(values)) for name, link in self.links.items()}


def unit_problem(label: str, unit: str, temperature: Temperature | None = None) -> str:
    """元件上顯示的單位文字與實際使用的單位矛盾時的說明；看不懂的文字（例如「轉／分」）不判斷。"""
    if not label.strip() or label == unit:
        return ""
    try:
        thermal = temperature or Temperature.ABSOLUTE if is_temperature(label) else None
        conversion(label, temperature=thermal)
    except UnitError:
        return ""
    if unit:
        try:
            same = conversion(label, unit, thermal)
            if math.isclose(same.factor, 1.0, rel_tol=_SAME) and same.offset == 0.0:
                return ""
        except UnitError:
            pass
    reason = f"數值的單位是「{unit}」" if unit else "模型沒有指定單位"
    return f"元件標示「{label}」，但{reason}；要換算時，把綁定的單位設為「{label}」"


def _shown_unit(chosen: str | None, original: str | None) -> str:
    unit = chosen if chosen is not None else original
    return "" if unit in (None, "1") else unit


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    return math.isclose(a, b, rel_tol=_SAME)


def _check_external(plan: Plan, block_id: str, what: str) -> None:
    if plan.is_external(block_id):
        fix = "改回由電腦計算後即可使用"
        if what == "參數":
            fix += "；要改變控制板的參數時，修改模型後重新燒錄"
        raise BindingError(f"控制器由控制板計算，子系統內的{what}不能使用", fix=fix)


def _block_name(names: dict[str, str], block_id: str) -> str:
    if block_id not in names:
        raise BindingError(
            f"模型中沒有識別碼為「{block_id}」的模組", fix="重新選擇模組，或移除這個元件"
        )
    return names[block_id]


def _conversion(
    unit: str,
    target: str | None,
    temperature: Temperature | None,
    where: str,
    name: str,
    *,
    derived: bool,
) -> tuple[Conversion, str]:
    """換算的方式，以及單位可能有誤時的說明。"""
    try:
        try:
            return conversion(unit, target, temperature), ""
        except UnitError as error:
            if not derived or target is None:
                raise
            # 推導得到的單位不符只是警告，先前可以使用的面板仍然可以使用。
            warning = f"{where}的單位可能有誤：由模型推導是「{target}」。{error.reason}"
            return conversion(unit, None, None), warning
    except UnitError as error:
        raise BindingError(
            f"{where}的單位有誤：{error.reason}", fix=error.fix, block=name
        ) from None


def _check_element(where: str, shape: Shape, element: tuple[int, ...], name: str) -> None:
    if len(element) == len(shape) and all(1 <= i <= n for i, n in zip(element, shape, strict=True)):
        return
    if not shape:
        fix = "移除元素的編號"
    else:
        ranges = "、".join(f"1 至 {n}" for n in shape)
        fix = f"指定一個元素，{'列與欄' if len(shape) == 2 else '編號'}在 {ranges} 之間"
    given = f"沒有第 ({','.join(map(str, element))}) 個元素" if element else "還沒有選擇元素"
    raise BindingError(f"{where}是{describe_shape(shape)}，{given}", fix=fix, block=name)
