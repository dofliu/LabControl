"""模組的靜態規格：埠、參數、取樣時間。編輯器、檢查與存檔只需要這些資料。"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from numbers import Integral, Real
from types import MappingProxyType
from typing import Any

import numpy as np

from labcontrol.core.errors import LabControlError, SpecError
from labcontrol.core.signals import (
    EnumSpec,
    Shape,
    SignalError,
    SignalKind,
    describe_shape,
)
from labcontrol.core.units import (
    Conversion,
    Quantity,
    Temperature,
    UnitError,
    conversion,
    entered_temperature,
    is_si,
    is_temperature,
)


class ParameterError(LabControlError):
    """使用者輸入的參數不合規格。"""


def _require(condition: bool, reason: str, fix: str, block: str | None = None) -> None:
    if not condition:
        raise SpecError(reason, fix=fix, block=block)


def _check_name(name: str, label: str) -> None:
    _require(
        isinstance(name, str) and re.fullmatch(r"[a-z][a-z0-9_]*", name) is not None,
        f"名稱「{name}」不合規定",
        "使用小寫英文字母開頭，只含小寫英文字母、數字與底線",
    )
    _require(bool(label.strip()), f"「{name}」沒有顯示名稱", "填入 label")


def _check_type(where: str, value: object, wanted: type, block: str | None = None) -> None:
    _require(
        isinstance(value, wanted),
        f"{where}「{value}」型別不符",
        f"改用 {wanted.__name__}",
        block,
    )


@dataclass(frozen=True)
class PortSpec:
    """一個輸入或輸出埠。

    ``shape`` 為 None 時，輸入可接任何維度，輸出則跟隨輸入。``unit`` 為 None 表示未指定，
    與無單位的 ``"1"`` 不同。``feedthrough`` 只對輸入有意義：該輸入是否在同一時刻影響輸出。
    不是必接的輸入，未連接時使用 ``default``。列舉埠須提供 ``enum``，預設值填整數值。
    單位為 K 的埠須以 ``temperature`` 指明是溫度或溫差。
    ``kind`` 為 None 的輸入可接任何型別與單位，只給不使用數值的模組，例如記錄與終端。
    """

    name: str
    label: str
    kind: SignalKind | None = SignalKind.NUMBER
    shape: Shape | None = ()
    unit: str | None = None
    feedthrough: bool = True
    required: bool = True
    default: float | bool | None = None
    enum: EnumSpec | None = None
    temperature: Temperature | None = None

    def __post_init__(self) -> None:
        _check_name(self.name, self.label)
        if self.kind is None:
            _require(
                self.required and self.unit is None,
                f"埠「{self.name}」可接任何型別，不能有單位，也必須是必接",
                "移除 unit、required 與 default，或指定 kind",
            )
        else:
            _check_type(f"埠「{self.name}」的 kind", self.kind, SignalKind)
        _require(
            self.shape is None
            or (
                isinstance(self.shape, tuple)
                and len(self.shape) <= 2
                and all(type(n) is int and n > 0 for n in self.shape)
            ),
            f"埠「{self.name}」的維度「{self.shape}」不合規定",
            "純量用 ()、向量用 (n,)、矩陣用 (m, n)，n 與 m 為正整數",
        )
        _require(
            self.required == (self.default is None),
            f"埠「{self.name}」的必接設定與預設值不一致",
            "必接的埠不設 default；非必接的埠必須設 default",
        )
        _require(
            (self.kind is SignalKind.ENUM) == isinstance(self.enum, EnumSpec),
            f"埠「{self.name}」的列舉設定不合規定",
            "列舉埠必須提供 enum，其他型別不可設定",
        )
        _require(
            self.kind in (None, SignalKind.NUMBER) or self.unit is None,
            f"{self.kind and self.kind.label}埠「{self.name}」不能有單位",
            "移除 unit",
        )
        _check_temperature(f"埠「{self.name}」", self.unit, self.temperature)
        if self.default is not None:
            _require(
                np.ndim(self.default) == 0,
                f"埠「{self.name}」的預設值不是純量",
                "改用單一數值，會套用到所有元素",
            )
            try:
                value = self.check(self.default, ())
            except SignalError as error:
                raise SpecError(
                    f"埠「{self.name}」的預設值不合規格：{error.reason}", fix=error.fix
                ) from error
            _require(
                bool(np.isfinite(value)),
                f"埠「{self.name}」的預設值不是有限的數值",
                "改用有限的數值",
            )

    def check(self, value: Any, shape: Shape | None = None, block: str | None = None) -> Any:
        """把訊號值轉成標準型別並檢查維度；``shape`` 省略時使用埠本身的維度。

        純量回傳 NumPy 純量，向量與矩陣回傳陣列（可能與傳入的陣列共用記憶體）。
        數值允許 NaN 與無限大，因為計算結果可能發散，由引擎另行處理。
        """
        shape = self.shape if shape is None else shape
        try:
            array = np.asarray(value)
        except ValueError:  # 各列長度不同
            raise self._signal_error("的各列長度不同", "讓每一列的元素個數相同", block) from None
        if self.kind is None:
            raise SpecError(
                f"埠「{self.name}」可接任何型別，不能檢查數值", fix="改用來源的埠檢查", block=block
            )
        allowed = {SignalKind.NUMBER: "iuf", SignalKind.BOOLEAN: "b", SignalKind.ENUM: "iu"}
        if array.dtype.kind not in allowed[self.kind]:
            raise self._signal_error(
                f"需要{self.kind.label}，收到的值型別不符",
                self.kind.fix,
                block,
            )
        if shape is not None and array.shape != shape:
            raise self._signal_error(
                f"需要{describe_shape(shape)}，收到{describe_shape(array.shape)}",
                "讓兩端的維度相同",
                block,
            )
        if self.enum is not None:
            unknown = sorted({int(x) for x in array.flat} - set(self.enum.members))
            if unknown:
                raise self._signal_error(
                    f"的列舉「{self.enum.name}」沒有 {'、'.join(map(str, unknown))} 這個值",
                    f"改用其中一項：{self.enum.describe()}",
                    block,
                )
        return array.astype(self.kind.dtype, copy=False)[()]

    def _signal_error(self, reason: str, fix: str, block: str | None) -> SignalError:
        # 沒有指定模組時無法標示埠的位置，改寫在原因裡。
        if block is None:
            return SignalError(f"埠「{self.name}」{reason}", fix=fix)
        return SignalError(f"訊號{reason}", fix=fix, block=block, port=self.name)


def _check_temperature(where: str, unit: str | None, temperature: Temperature | None) -> None:
    """``unit`` 是 None 時只有參數可以指定溫度或溫差，見 ``ParamSpec``。"""
    # 單位是否真的是溫度需要 pint 判斷，由 BlockSpec.check_units 檢查。
    _require(
        temperature is None or (isinstance(temperature, Temperature) and unit is not None),
        f"{where}的 temperature 設定不合規定",
        "使用 Temperature，並把 unit 設為 K；不是溫度時移除 temperature",
    )


class ParamKind(Enum):
    REAL = "real"
    INTEGER = "integer"
    BOOLEAN = "boolean"
    TEXT = "text"
    CHOICE = "choice"
    ARRAY = "array"


_KIND_NAMES = {
    ParamKind.REAL: "數值",
    ParamKind.INTEGER: "整數",
    ParamKind.BOOLEAN: "布林值（True 或 False）",
    ParamKind.TEXT: "文字",
    ParamKind.CHOICE: "選項",
    ParamKind.ARRAY: "數值陣列",
}


@dataclass(frozen=True)
class ParamSpec:
    """一個參數。預設值與上下限都以 ``unit`` 表示，而 ``unit`` 必須是 SI 單位。

    ``choices`` 是「存檔用的值 → 顯示名稱」。``ndim`` 是陣列允許的維度數。
    單位為 K 的參數須以 ``temperature`` 指明是溫度或溫差；溫度沒有設定下限時，下限為 0 K。
    沒有指定單位的參數也可以設定 ``temperature``，表示使用者以 °C 輸入時的意義；沒有設定時，
    例如增益，拒絕 °C。以 delta_degC 輸入的一律是溫差。
    ``multiline`` 表示文字可能有多行，編輯時使用較大的欄位。
    """

    name: str
    label: str
    default: Any
    kind: ParamKind = ParamKind.REAL
    unit: str | None = None
    minimum: float | None = None
    maximum: float | None = None
    exclusive_minimum: bool = False
    exclusive_maximum: bool = False
    choices: Mapping[str, str] | None = None
    ndim: tuple[int, ...] = (1,)
    tunable: bool = False
    description: str = ""
    temperature: Temperature | None = None
    multiline: bool = False

    def __post_init__(self) -> None:
        _check_name(self.name, self.label)
        where = f"參數「{self.name}」"
        _check_type(f"{where}的 kind", self.kind, ParamKind)
        numeric = self.kind in (ParamKind.REAL, ParamKind.INTEGER, ParamKind.ARRAY)
        _check_temperature(where, self.unit or ("K" if numeric else None), self.temperature)
        absolute = self.temperature is Temperature.ABSOLUTE and self.unit is not None
        if absolute and self.minimum is None:
            object.__setattr__(self, "minimum", 0.0)
        limits = [x for x in (self.minimum, self.maximum) if x is not None]
        _require(
            numeric or (self.unit is None and not limits),
            f"{where}不是數值，不能有單位或上下限",
            "移除 unit、minimum 與 maximum",
        )
        _require(
            all(math.isfinite(x) for x in limits) and limits == sorted(limits),
            f"{where}的上下限不合規定",
            "下限不可大於上限；沒有限制時用 None",
        )
        _require(
            (self.kind is ParamKind.CHOICE) == bool(self.choices),
            f"{where}的選項設定不合規定",
            "選項參數必須列出 choices，其他型別不可設定",
        )
        _require(
            not self.multiline or self.kind is ParamKind.TEXT,
            f"{where}不是文字，不能有多行",
            "移除 multiline",
        )
        _require(
            set(self.ndim) <= {0, 1, 2} and bool(self.ndim),
            f"{where}的維度數不合規定",
            "ndim 只能包含 0、1、2",
        )
        if self.choices:
            object.__setattr__(self, "choices", MappingProxyType(dict(self.choices)))
        try:
            object.__setattr__(self, "default", self.check(self.default))
        except LabControlError as error:
            raise SpecError(f"{where}的預設值不合規格：{error.reason}", fix=error.fix) from error

    def check(self, value: Any, block: str | None = None) -> Any:
        """檢查並回傳計算用的值（SI）；不合規格時丟出指出模組與修正方式的錯誤。"""
        shown = str(value)
        convert = Conversion(1.0)
        if isinstance(value, Quantity):
            convert = self._conversion(value.unit, block)
            value = value.value

        if self.kind is ParamKind.BOOLEAN:
            if not isinstance(value, (bool, np.bool_)):
                raise self._type_error(shown, block)
            return bool(value)
        if self.kind is ParamKind.TEXT:
            if not isinstance(value, str):
                raise self._type_error(shown, block)
            return value
        if self.kind is ParamKind.CHOICE:
            assert self.choices is not None
            if not isinstance(value, str) or value not in self.choices:
                options = "、".join(f"{key}（{label}）" for key, label in self.choices.items())
                raise self._error(f"沒有「{shown}」這個選項", f"改用其中一項：{options}", block)
            return value

        array = self._to_array(value, shown, block)
        if self.kind is ParamKind.INTEGER:
            if convert != Conversion(1.0):
                raise self._error(
                    "是整數，不能做單位換算", f"直接以「{self.unit or 1}」輸入", block
                )
            self._check_range(array, shown, block)
            return int(value)
        with np.errstate(over="ignore"):
            array = np.asarray(convert.apply(array))
        if self.unit is None and convert.offset and np.any(array < 0):
            raise self._error(f"的值「{shown}」低於絕對零度", "輸入 -273.15 °C 以上的溫度", block)
        self._check_range(array, shown, block)
        if self.kind is ParamKind.REAL:
            return float(array)
        array = np.array(array, dtype=np.float64)
        array.flags.writeable = False
        return array

    def _to_array(self, value: Any, shown: str, block: str | None) -> np.ndarray:
        if self.kind is not ParamKind.ARRAY:
            wanted = Integral if self.kind is ParamKind.INTEGER else Real
            if isinstance(value, bool) or not isinstance(value, wanted):
                raise self._type_error(shown, block)
            try:
                return np.asarray(float(value))
            except OverflowError:
                raise self._error("的值超出可計算的範圍", "改用較小的數值", block) from None
        try:
            array = np.asarray(value)
            has_bool = any(
                isinstance(x, (bool, np.bool_)) for x in np.asarray(value, dtype=object).flat
            )
        except ValueError:  # 各列長度不同
            raise self._error("的各列長度不同", "讓每一列的元素個數相同", block) from None
        if array.size == 0:
            raise self._error("是空的", "至少填入一個數值", block)
        if array.dtype.kind not in "iuf" or has_bool:
            raise self._type_error(shown, block)
        if array.ndim not in self.ndim:
            allowed = "或".join(("純量", "向量", "矩陣")[n] for n in sorted(self.ndim))
            raise self._error(f"的維度數是 {array.ndim}，不合規格", f"改用{allowed}", block)
        return array.astype(np.float64)

    def _check_range(self, array: np.ndarray, shown: str, block: str | None) -> None:
        if not np.all(np.isfinite(array)):
            raise self._error(f"的值「{shown}」不是有限的數值", "改用有限的數值", block)
        low, high = self.minimum, self.maximum
        too_low = low is not None and np.any(
            array <= low if self.exclusive_minimum else array < low
        )
        too_high = high is not None and np.any(
            array >= high if self.exclusive_maximum else array > high
        )
        if too_low or too_high:
            rules = "，且".join(self.limit_rules())
            raise self._error(f"的值「{shown}」超出範圍", f"輸入{rules}的值", block)

    def limit_rules(self) -> list[str]:
        """上下限的說明，例如「大於 0 s」；沒有限制時是空的。"""
        unit = f" {self.unit}" if self.unit not in (None, "1") else ""
        rules = []
        if self.minimum is not None:
            rule = "大於" if self.exclusive_minimum else "大於或等於"
            rules.append(f"{rule} {self.minimum:.10g}{unit}")
        if self.maximum is not None:
            rule = "小於" if self.exclusive_maximum else "小於或等於"
            rules.append(f"{rule} {self.maximum:.10g}{unit}")
        return rules

    def _conversion(self, unit: str, block: str | None) -> Conversion:
        if self.kind in (ParamKind.BOOLEAN, ParamKind.TEXT, ParamKind.CHOICE):
            raise self._error(f"不能有單位（收到「{unit}」）", "移除單位", block)
        try:
            return conversion(unit, self.unit, self.temperature_of(unit))
        except UnitError as error:
            raise self._error(f"的單位有誤：{error.reason}", error.fix, block) from error

    def temperature_of(self, unit: str) -> Temperature | None:
        """以 ``unit`` 輸入時，數值是溫度或溫差。"""
        if self.unit is None and self.temperature is Temperature.ABSOLUTE:
            return entered_temperature(unit) or self.temperature
        return self.temperature

    def _type_error(self, shown: str, block: str | None) -> ParameterError:
        name = _KIND_NAMES[self.kind]
        return self._error(f"的值「{shown}」型別不符", f"改用{name}", block)

    def _error(self, reason: str, fix: str, block: str | None) -> ParameterError:
        return ParameterError(f"參數「{self.label}」{reason}", fix=fix, block=block)


@dataclass(frozen=True)
class SampleTime:
    """取樣時間。離散的週期與偏移（秒）以有理數儲存，避免長時間累積浮點誤差。

    請用 ``continuous()``、``inherited()``、``discrete()``、``constant()`` 建立。
    常值只給沒有輸入、輸出不隨時間改變的模組使用，下游推導繼承的取樣時間時會忽略它。
    """

    mode: str
    period: Fraction | None = None
    offset: Fraction = Fraction(0)

    def __post_init__(self) -> None:
        if self.mode == "discrete":
            for value in (self.period, self.offset):
                _check_type("取樣時間", value, Fraction)
            valid = self.period is not None and self.period > 0 and 0 <= self.offset < self.period
            fix = "週期須大於 0，偏移須大於或等於 0 且小於週期"
        else:
            valid = (
                self.mode in ("continuous", "inherited", "constant")
                and self.period is None
                and not self.offset
            )
            fix = "連續、繼承與常值不可設定週期或偏移"
        if not valid:
            raise SpecError(
                f"取樣時間不合規定（{self.mode}，週期 {self.period}，偏移 {self.offset}）", fix=fix
            )

    @classmethod
    def continuous(cls) -> SampleTime:
        return cls("continuous")

    @classmethod
    def inherited(cls) -> SampleTime:
        return cls("inherited")

    @classmethod
    def constant(cls) -> SampleTime:
        return cls("constant")

    @classmethod
    def discrete(
        cls, period: str | float | Fraction, offset: str | float | Fraction = 0
    ) -> SampleTime:
        return cls("discrete", exact_seconds(period), exact_seconds(offset))


def exact_seconds(value: str | float | Fraction) -> Fraction:
    """把秒數轉成精確的有理數；時刻都由它計算，不累加浮點數。"""
    if isinstance(value, float):
        # 15 位有效數字能還原使用者輸入的十進位值，並去除單位換算的尾差（9 ms → 0.009）。
        value = format(value, ".15g")
    try:
        if isinstance(value, bool):
            raise TypeError
        return Fraction(value)
    except (ValueError, TypeError, ZeroDivisionError):
        raise SpecError(f"「{value}」不是有效的時間", fix="輸入秒數，例如 0.01") from None


@dataclass(frozen=True)
class BlockSpec:
    """一種模組的完整規格。``type_id`` 寫入模型檔，發布後不可更改。"""

    type_id: str
    label: str
    category: str
    description: str
    inputs: tuple[PortSpec, ...] = ()
    outputs: tuple[PortSpec, ...] = ()
    params: tuple[ParamSpec, ...] = ()
    sample_time: SampleTime = SampleTime("inherited")
    version: int = 1

    def __post_init__(self) -> None:
        part = r"[a-z][a-z0-9_]*"
        _require(
            isinstance(self.type_id, str)
            and re.fullmatch(rf"{part}(\.{part})+", self.type_id) is not None,
            f"類型代號「{self.type_id}」不合規定",
            "使用以點分隔的小寫英文名稱，例如 labcontrol.sources.step",
        )
        for field in ("label", "category", "description"):
            _require(
                bool(getattr(self, field).strip()),
                f"沒有填寫 {field}",
                f"填入 {field}",
                self.type_id,
            )
        _require(
            type(self.version) is int and self.version >= 1,
            "規格版本不合規定",
            "使用從 1 開始的整數",
            self.type_id,
        )
        _check_type("取樣時間", self.sample_time, SampleTime, self.type_id)
        check_ports(self.inputs, self.outputs, self.type_id)
        _check_unique([p.name for p in self.params], "參數", self.type_id)

    def check_units(self) -> None:
        """確認埠與參數都使用 SI 單位。需要載入 pint，因此只在註冊與測試時呼叫。"""
        check_si_units((*self.inputs, *self.outputs, *self.params), self.type_id)


def check_si_units(items: Iterable[PortSpec | ParamSpec], block: str) -> None:
    """確認單位都是 SI，且溫度與溫差有標明。"""
    for item in items:
        if item.unit is None:
            continue
        try:
            valid = is_si(item.unit)
            thermal = is_temperature(item.unit)
        except UnitError as error:
            raise SpecError(
                f"「{item.name}」的單位有誤：{error.reason}", fix=error.fix, block=block
            ) from error
        _require(
            valid,
            f"「{item.name}」的單位「{item.unit}」不是 SI 單位",
            "規格一律使用 SI 單位，使用者輸入的其他單位會自動換算",
            block,
        )
        _require(
            thermal == (item.temperature is not None),
            f"「{item.name}」的單位「{item.unit}」與 temperature 設定不一致",
            "單位是 K 時指明溫度或溫差；其他單位移除 temperature",
            block,
        )


def _check_unique(names: list[str], what: str, block: str) -> None:
    repeated = sorted({n for n in names if names.count(n) > 1})
    _require(not repeated, f"{what}名稱重複：{'、'.join(repeated)}", "改用不同的名稱", block)


def check_ports(inputs: tuple[PortSpec, ...], outputs: tuple[PortSpec, ...], block: str) -> None:
    """輸入與輸出合起來名稱不可重複，錯誤訊息才能只用埠名稱指出位置。"""
    _check_unique([p.name for p in (*inputs, *outputs)], "埠", block)
    for port in outputs:
        _require(port.kind is not None, f"輸出埠「{port.name}」沒有指定型別", "填入 kind", block)
