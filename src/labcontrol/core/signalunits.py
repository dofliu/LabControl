"""推導模型中每個訊號的單位。結果只用於檢查與顯示，不影響計算。

訊號的數值一律是 SI，因此這裡的單位也都是 SI。各模組以 ``Block.infer_units`` 說明輸出和輸入、
參數的單位關係，規則由 ``agree``、``total`` 與 ``multiply`` 組成；None 表示不知道，不猜測。
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from labcontrol.core.errors import LabControlError
from labcontrol.core.signals import SignalError
from labcontrol.core.units import (
    Quantity,
    Temperature,
    UnitError,
    coherent_product,
    coherent_unit,
    comparable,
    entered_temperature,
    is_temperature,
)

if TYPE_CHECKING:
    from labcontrol.core.block import Block
    from labcontrol.core.spec import BlockSpec

Port = tuple[str, str]  # （模組識別碼，埠名稱）
_TEMPERATURES = {Temperature.ABSOLUTE: "溫度", Temperature.DIFFERENCE: "溫差"}


@dataclass(frozen=True)
class SignalUnit:
    """一個訊號或參數的 SI 單位。單位是 K 而 ``temperature`` 為 None 時，無法判斷是溫度或溫差。

    ``origin`` 是訊息中的名稱，例如「輸入 2」；``port`` 是輸入埠的名稱，參數則為 None。
    """

    text: str
    temperature: Temperature | None = None
    origin: str = field(default="", compare=False)
    port: str | None = field(default=None, compare=False)

    def __str__(self) -> str:
        kind = _TEMPERATURES.get(self.temperature) if self.temperature else None
        return f"「{self.text}」" + (f"（{kind}）" if kind else "")


Known = SignalUnit | None
SECOND = SignalUnit("s")
UNITLESS = SignalUnit("1")


class UnitMismatch(SignalError):
    """必須相同的單位不同。"""


def clash(a: SignalUnit, b: SignalUnit) -> bool:
    """兩個單位確定不同；溫度或溫差不明時不算。"""
    if None not in (a.temperature, b.temperature) and a.temperature is not b.temperature:
        return True
    return a.text != b.text and not comparable(a.text, b.text)


def agree(*terms: Known) -> Known:
    """各項的單位必須相同，回傳它們的單位；不知道的項不檢查，全部不知道時回傳 None。"""
    merged: Known = None
    for term in terms:
        if term is None:
            continue
        if merged is None:
            merged = term
            continue
        if clash(merged, term):
            raise _mismatch(merged, term)
        if merged.temperature is None and term.temperature is not None:
            merged = replace(merged, temperature=term.temperature)
        elif "rad" in term.text and "rad" not in merged.text:  # rad/s 比 1/s 清楚
            merged = replace(term, temperature=merged.temperature)
    return merged


def levels(block: BlockSpec, p: Mapping[str, Known], *names: str) -> Known:
    """同一個訊號的幾個數值，例如步階的初始值與最終值；單位必須相同。

    其他單位的 0 都相同，溫度則不然：最終值是 25 °C 而初始值只填 0 時，會由 0 K 開始。
    """
    found = agree(*(p[name] for name in names))
    celsius = next((p[x] for x in names if p[x] and _absolute(p[x].temperature)), None)
    plain = [x.label for x in block.params if x.name in names and p[x.name] is None]
    if celsius is not None and plain:
        raise UnitMismatch(
            f"{celsius.origin}是溫度，但參數「{'」「'.join(plain)}」只填數字，會視為 K，"
            "例如 0 是 -273.15 °C",
            fix="同時填寫單位，例如 °C",
            block="",
        )
    return found


def total(*terms: tuple[int, Known]) -> Known:
    """各項乘上正負號（1 或 -1）後相加。兩個溫度相減是溫差，溫度加溫差是溫度。"""
    plain = [None if u is None else replace(u, temperature=None) for _, u in terms]
    result = agree(*plain)
    if result is None or not is_kelvin(result.text):
        return result
    kinds = [None if u is None else u.temperature for _, u in terms]
    if None in kinds:
        return result
    count = sum(sign for (sign, _), kind in zip(terms, kinds, strict=True) if _absolute(kind))
    # 其他情形（例如兩個溫度相加，之後再除以 2）不是溫度也不是溫差。
    found = {0: Temperature.DIFFERENCE, 1: Temperature.ABSOLUTE}.get(count)
    return replace(result, temperature=found)


def multiply(*terms: tuple[Known, float]) -> Known:
    """各項的次方相乘；有任何一項不知道就不知道。"""
    factors = []
    for unit, power in terms:
        if unit is None:
            return None
        if unit.text != "1":
            factors.append((unit, power))
    if not factors:
        return UNITLESS
    if len(factors) == 1 and factors[0][1] == 1:
        only = factors[0][0]
        # 溫度乘上倍率後，零點已經不同；溫差仍是溫差。
        kept = None if _absolute(only.temperature) else only.temperature
        return SignalUnit(only.text, kept)
    try:
        return SignalUnit(coherent_product(tuple((unit.text, power) for unit, power in factors)))
    except UnitError:  # 太複雜的單位視為不知道
        return None


def named(term: Known, origin: str, source: Known = None) -> Known:
    """由計算得到的單位在訊息中的名稱；``source`` 是它所依據的輸入，用來指出位置。"""
    return term and replace(term, origin=origin, port=source.port if source else None)


def unitless(term: Known) -> Known:
    """這一項必須沒有單位，例如指數函數的輸入。弧度也算沒有單位。"""
    if term is not None and clash(UNITLESS, term):
        raise UnitMismatch(
            f"{term.origin}的單位是{term}，但這裡需要沒有單位的數值",
            fix="先除以相同單位的基準值，或檢查來源的單位",
            block="",
            port=term.port,
        )
    return term


def difference(term: Known) -> Known:
    """同一個訊號在不同時刻的差，例如峰對峰值；不論是溫度或溫差，結果都是溫差。"""
    if term is None or not is_kelvin(term.text):
        return term
    return replace(term, temperature=Temperature.DIFFERENCE)


@lru_cache(maxsize=1024)
def is_kelvin(text: str) -> bool:
    return text != "1" and is_temperature(text)


@lru_cache(maxsize=1024)
def param_unit(unit: str) -> SignalUnit:
    """使用者輸入的單位所對應的 SI 單位。°C 是溫度，delta_degC 是溫差，K 無法分辨。"""
    return SignalUnit(coherent_unit(unit), entered_temperature(unit))


def infer_units(
    blocks: Mapping[str, Block],
    params: Mapping[str, Mapping[str, Any]],
    links: Mapping[Port, Port],
    report: Callable[[str, LabControlError], None],
) -> dict[Port, SignalUnit]:
    """``params`` 是使用者輸入的原值；``links`` 是「輸入埠 → 輸出埠」。不符的地方交給 ``report``。

    每一輪都只使用前一輪的結果，得到的單位因此和模組加入的順序無關。單位決定之後不再更換
    （只會補上溫度或溫差），迴路中也一定會停止。同一輪就互相矛盾的模組，輸出視為不知道，
    避免一個錯誤引出一串警告。
    """
    units: dict[Port, SignalUnit] = {}
    consumers: defaultdict[str, dict[str, None]] = defaultdict(dict)
    for target, source in links.items():
        consumers[source[0]][target[0]] = None
    for block_id, block in blocks.items():
        for port in block.output_ports:
            if port.unit is not None:
                units[block_id, port.name] = SignalUnit(port.unit, port.temperature)
    given = {block_id: param_units(b.spec, params[block_id]) for block_id, b in blocks.items()}

    def source_unit(block_id: str, port: str) -> Known:
        source = links.get((block_id, port))
        return None if source is None else units.get(source)

    def derive(block_id: str) -> Mapping[str, Known]:
        block = blocks[block_id]
        inputs: dict[str, Known] = {}
        for port in block.input_ports:
            unit = (
                source_unit(block_id, port.name)
                if port.unit is None
                else SignalUnit(port.unit, port.temperature)
            )
            inputs[port.name] = unit and replace(
                unit, origin=f"輸入「{port.label}」", port=port.name
            )
        return block.infer_units(inputs, given[block_id])

    def accept(ref: Port, found: Known) -> bool:
        """記下新的單位，回傳是否有改變。"""
        if found is None:
            return False
        old = units.get(ref)
        if old is None:
            units[ref] = SignalUnit(found.text, found.temperature)
            return True
        if old.temperature is None and found.temperature is not None and not clash(old, found):
            units[ref] = replace(old, temperature=found.temperature)
            return True
        return False

    active = list(blocks)
    while active:
        results = []
        for block_id in active:
            try:
                results.append((block_id, derive(block_id)))
            except LabControlError:
                continue  # 輸入的單位不會再改變，因此一直矛盾；最後再回報
        following: dict[str, None] = {}
        for block_id, found in results:
            free = [p.name for p in blocks[block_id].output_ports if p.unit is None]
            if any([accept((block_id, name), found.get(name)) for name in free]):
                following.update(consumers[block_id])
        active = list(following)

    for block_id, block in blocks.items():
        try:
            derive(block_id)
        except LabControlError as error:
            error.block = block.name
            report(block_id, error)
        for port in block.input_ports:
            unit = source_unit(block_id, port.name)
            if port.unit is not None:
                unit = SignalUnit(port.unit, port.temperature)
            if unit is not None:
                units[block_id, port.name] = unit
    return units


def _absolute(kind: Temperature | None) -> bool:
    return kind is Temperature.ABSOLUTE


def param_units(block: BlockSpec, params: Mapping[str, Any]) -> dict[str, Known]:
    """每個參數的單位；``params`` 是使用者輸入的原值。規格沒有指定，使用者也只填數字時，不知道單位。"""
    result: dict[str, Known] = {}
    for spec in block.params:
        value = params.get(spec.name)
        unit: Known = None
        if spec.unit is not None:
            unit = SignalUnit(spec.unit, spec.temperature)
        elif isinstance(value, Quantity):
            unit = param_unit(value.unit)
            if spec.temperature is Temperature.DIFFERENCE:
                unit = difference(unit)
        result[spec.name] = unit and replace(unit, origin=f"參數「{spec.label}」")
    return result


def _mismatch(first: SignalUnit, second: SignalUnit) -> UnitMismatch:
    if second.port is None and first.port is not None:
        first, second = second, first  # 指出輸入，比指出參數容易在方塊圖上找到
    return UnitMismatch(
        f"{second.origin}的單位是{second}，但{first.origin}的單位是{first}，兩者必須相同",
        fix="往來源的方向檢查參數的單位；單位都正確時，檢查接線與運算符號",
        block="",
        port=second.port,
    )


def same(terms: Iterable[Known]) -> Known:
    """全部都知道而且相同時才回傳；不同時是 None，不算錯誤。供合併成一個向量時使用。"""
    known = list(terms)
    if not known or None in known:
        return None
    try:
        return agree(*known)
    except UnitMismatch:
        return None
