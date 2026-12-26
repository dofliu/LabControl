"""單位換算。pint 只在編輯與檢查時使用，並延後到第一次換算才載入。

支援倍率換算，以及溫度的零點偏移。分貝等對數單位一律拒絕。
"""

from __future__ import annotations

import math
import re
import sys
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from typing import Any

from labcontrol.core.errors import LabControlError

_ANGLE = re.compile(r"radian|degree(?!_)|turn|revolution|grade|arcminute|arcsecond")
_CYCLE = re.compile(r"hertz")
_MAX_LENGTH = 100
_SUPERSCRIPT = re.compile("[⁺⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+")
# 次方須是最多兩位的整數、小數或分數，且後面不可再接次方。
_POWER = re.compile(
    r"\*\*\s*(\(\s*[-+]?\d{1,2}(\.\d+|\s*/\s*\d{1,2})?\s*\)|[-+]?\d{1,2}(\.\d+)?)"
    r"(?![\d._]|[eE][-+]?\d|\s*\*\*)"
)
_EPSILON = sys.float_info.epsilon


class UnitError(LabControlError):
    """單位無法辨識，或與需要的單位不相容。"""


class Temperature(Enum):
    """以 K 為單位的量是溫度還是溫差，兩者由 °C 換算的方式不同。"""

    ABSOLUTE = "absolute"
    DIFFERENCE = "difference"


@dataclass(frozen=True)
class Quantity:
    """使用者輸入的數值與單位，例如 ``Quantity(100, "rpm")``。"""

    value: Any
    unit: str

    def __str__(self) -> str:
        return f"{self.value} {self.unit}"


@lru_cache(maxsize=1)
def _registry() -> Any:
    import pint

    return pint.UnitRegistry()


def _parse(unit: str) -> Any:
    if not isinstance(unit, str) or not unit.strip():
        raise UnitError("單位是空白的", fix="填入單位；沒有單位時填 1")
    if not _reasonable(unit):
        raise UnitError(
            f"單位「{unit[:_MAX_LENGTH]}」太長或次方太複雜", fix="改用簡單的寫法，例如 m/s**2"
        )
    try:
        # pint 不認得單一字元的 ℃ 與 ℉。
        return _registry().parse_units(unit.replace("℃", "°C").replace("℉", "°F"))
    except Exception as error:  # pint 對不同的錯誤寫法會丟出多種例外，包含 tokenize 的例外
        raise UnitError(
            f"無法辨識單位「{unit}」", fix="確認單位的拼法與大小寫，例如 ms、rad/s、N*m"
        ) from error


def _reasonable(unit: str) -> bool:
    """pint 會實際計算次方；``2**9**9`` 這種單位能讓程式停住，而檔案可能來自別人。"""
    if len(unit) > _MAX_LENGTH:
        return False
    text = _SUPERSCRIPT.sub(lambda m: "**" + unicodedata.normalize("NFKC", m[0]), unit)
    text = text.replace("^", "**").replace("\u2212", "-")
    powers = text.count("**")
    return len(_POWER.findall(text)) == powers and len(re.findall(r"\)\s*\*\*", text)) <= 1


@dataclass(frozen=True)
class Conversion:
    """單位換算：目標值 = 原值 × ``factor`` ＋ ``offset``。"""

    factor: float
    offset: float = 0.0

    def apply(self, value: Any) -> Any:
        """由原單位換算為目標單位；接受純量或 NumPy 陣列。"""
        return self._clean(value * self.factor + self.offset, self.offset)

    def invert(self, value: Any) -> Any:
        """由目標單位換回原單位，供顯示使用。"""
        return self._clean((value - self.offset) / self.factor, self.offset / self.factor)

    @staticmethod
    def _clean(result: Any, offset: float) -> Any:
        # 與偏移量幾乎相消時只剩捨入誤差；不歸零的話，-459.67 °F 可能變成略低於 0 K 而被拒絕。
        if offset == 0.0:
            return result
        return result * (abs(result) > 4 * _EPSILON * abs(offset))


@lru_cache(maxsize=1024)
def conversion(
    unit: str, target: str | None = None, temperature: Temperature | None = None
) -> Conversion:
    """回傳 ``unit`` 換算為 ``target`` 的方式；``target`` 為 None 時換算為 SI 基本單位。

    ``temperature`` 指明換算的量是溫度或溫差。25 °C 的溫度是 298.15 K，溫差則是 25 K。
    沒有指明時，°C 與 °F 一律拒絕，不自行猜測。
    """
    source = _parse(unit)
    destination = None if target is None else _parse(target)
    _reject_frequency_mixup(unit, source, target, destination)
    source_factor, source_offset = _to_base(unit, source, temperature)
    if destination is None:
        return Conversion(source_factor, source_offset)
    if source.dimensionality != destination.dimensionality:
        raise UnitError(
            f"單位「{unit}」不能換算為「{target}」", fix=f"改用與「{target}」同類的單位"
        )
    target_factor, target_offset = _to_base(str(target), destination, temperature)
    return Conversion(
        source_factor / target_factor, (source_offset - target_offset) / target_factor
    )


def _reject_frequency_mixup(unit: str, source: Any, target: str | None, destination: Any) -> None:
    """pint 把弧度視為 1，會讓 1 Hz 變成 1 rad/s（正確為 2π rad/s），因此不自動互換。"""
    if destination is None:
        return
    for a, b in ((source, destination), (destination, source)):
        if _CYCLE.search(str(a)) and _ANGLE.search(str(b)):
            raise UnitError(
                f"「{unit}」與「{target}」不能自動互換：頻率與角速度相差 2π",
                fix=f"自行換算後，以「{target}」輸入",
            )


def _to_base(unit: str, parsed: Any, temperature: Temperature | None) -> tuple[float, float]:
    """回傳換算為 SI 基本單位的倍率與偏移。"""
    ureg = _registry()
    try:
        zero, one = (float(ureg.Quantity(x, parsed).to_base_units().magnitude) for x in (0.0, 1.0))
    except Exception as error:  # 分貝與其他單位相乘時，不同版本的 pint 丟出不同例外
        raise UnitError(
            f"單位「{unit}」不能換算為 SI 單位", fix="改用可直接相乘換算的單位"
        ) from error
    thermal = _is_temperature(parsed)
    if zero == 0.0:
        if thermal and temperature is Temperature.ABSOLUTE and "delta_" in str(parsed):
            raise UnitError(f"「{unit}」是溫差，這裡需要溫度", fix="改用 K、degC 或 degF")
        return one, 0.0
    if not thermal:
        raise UnitError(
            f"不支援對數單位「{unit}」：不能只用倍率換算，且振幅與功率的算法不同",
            fix="改輸入倍率，例如 20 dB 的振幅倍率是 10、功率倍率是 100",
        )
    if temperature is None:
        raise UnitError(
            f"無法判斷「{unit}」是溫度還是溫差", fix="溫度改用 K 輸入，溫差改用 delta_degC 輸入"
        )
    # 倍率取自溫差單位；用兩個溫度相減會損失有效位數。
    factor = float(ureg.Quantity(1.0, f"delta_{parsed}").to_base_units().magnitude)
    return factor, zero if temperature is Temperature.ABSOLUTE else 0.0


def combined_unit(*terms: tuple[str, float]) -> str:
    """各單位的次方相乘後的單位，例如 ``("V", 1), ("ohm", -1)`` 得到 ``V/Ω``。

    只整理寫法，不換算數值，因此 V/A 不會變成 Ω。溫度一律當成溫差，因為溫度的零點不能相乘。
    """
    ureg = _registry()
    result = ureg.Unit("dimensionless")
    for unit, power in terms:
        parsed = _parse(unit)
        if _is_temperature(parsed) and _to_base(unit, parsed, Temperature.ABSOLUTE)[1] != 0.0:
            parsed = ureg.Unit(f"delta_{parsed}")
        result = result * parsed**power
    if result == ureg.Unit("dimensionless"):
        return "1"
    for text in (f"{result:~C}", f"{result:C}"):  # 少數縮寫讀回後不同，改用全名
        try:
            if _parse(text) == result:
                return text
        except UnitError:
            continue
    raise UnitError(
        f"計算後的單位「{f'{result:C}'[:_MAX_LENGTH]}」太複雜", fix="先換算成較簡單的單位再計算"
    )


def dimensions(unit: str) -> dict[str, float]:
    """單位的因次與次方，例如 ``N`` 是質量 1、長度 1、時間 -2；角度沒有因次。"""
    return {str(name): float(power) for name, power in _parse(unit).dimensionality.items()}


def rescaled(units: Iterable[str]) -> list[float]:
    """假設每一種因次都改用另一種大小的基本單位，各單位的數值會變成幾倍。

    用來檢查算式的單位：全部的量都換成另一組單位後，正確的算式兩邊的倍數必定相同。
    """
    kinds: dict[str, float] = {}
    result = []
    for unit in units:
        powers = dimensions(unit)
        for kind in powers:
            kinds.setdefault(kind, 1.1 + 0.07 * len(kinds))
        result.append(math.prod(kinds[kind] ** power for kind, power in powers.items()))
    return result


def is_si(unit: str) -> bool:
    """單位是否不需換算就等於 SI，計算迴圈使用的單位都必須如此。"""
    si = conversion(unit, temperature=Temperature.ABSOLUTE if is_temperature(unit) else None)
    return abs(si.factor - 1.0) < 1e-12 and si.offset == 0.0


def is_temperature(unit: str) -> bool:
    """是否為單純的溫度或溫差單位；K/W 等複合單位不算。"""
    return _is_temperature(_parse(unit))


def _is_temperature(parsed: Any) -> bool:
    return dict(parsed.dimensionality) == {"[temperature]": 1}
