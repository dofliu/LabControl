"""校正與工程單位換算：把通道的原始值（例如電壓）換算成物理量，並保留校正的依據。

``Calibration`` 是一次校正的紀錄，只由校正點計算換算的方式。``CalibratedDevice`` 把它套用到
裝置的通道；它本身也是裝置，因此安全管理與模型不必修改，安全值、上下限與變化率都使用換算後
的單位。

校正點的範圍以外沒有依據，因此不換算，也不把數值停在端點。直線的校正可以由使用者指定較大的
範圍，此時 ``notes`` 會說明哪一段是外插。
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from enum import Enum
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import numpy as np

from labcontrol.core.errors import LabControlError, visible
from labcontrol.core.units import (
    Temperature,
    coherent_unit,
    conversion,
    entered_temperature,
    is_si,
    is_temperature,
    same_unit,
)
from labcontrol.io.device import (
    ChannelError,
    ChannelKind,
    ChannelSpec,
    Device,
    DeviceDataError,
    DeviceState,
    Direction,
    Fallback,
    Reading,
    SampleBatch,
    is_number,
)
from labcontrol.io.safety import OutputLimit

if TYPE_CHECKING:
    from labcontrol.io.device import AcquisitionSpec, Verification, Watchdog
    from labcontrol.io.protocol import ControllerInfo

LARGE_RESIDUAL = 0.05
"""最大殘差達到參考值變化範圍的這個比例時提醒；這是選定的界線，不是標準的規定。"""


class CalibrationError(LabControlError):
    """校正點不能用來換算，或要換算的值沒有校正的依據。"""


class Method(Enum):
    TWO_POINT = "two_point"
    LINEAR = "linear"
    TABLE = "table"

    @property
    def label(self) -> str:
        return {"two_point": "兩點", "linear": "多點最小平方", "table": "查表"}[self.value]


_LEAST_POINTS = {Method.TWO_POINT: 2, Method.LINEAR: 3, Method.TABLE: 2}


@dataclass(frozen=True)
class _Curve:
    """通過 ``x``、``y`` 的折線；``slopes`` 是各段的斜率。只有一點時是通過該點的直線。"""

    x: tuple[float, ...]
    y: tuple[float, ...]
    slopes: tuple[float, ...]

    def __call__(self, x: float) -> float:
        """由最近的點計算，因此在每一點剛好等於 ``y``。"""
        left = min(max(bisect_right(self.x, x) - 1, 0), len(self.slopes) - 1)
        right = min(left + 1, len(self.x) - 1)
        near = left if x - self.x[left] <= self.x[right] - x else right
        return self.y[near] + (x - self.x[near]) * self.slopes[left]

    def many(self, x: np.ndarray) -> np.ndarray:
        """一次計算許多點，結果和逐點計算相同。"""
        points, y, slopes = map(np.array, (self.x, self.y, self.slopes))
        left = np.clip(np.searchsorted(points, x, side="right") - 1, 0, len(slopes) - 1)
        right = np.minimum(left + 1, len(points) - 1)
        near = np.where(x - points[left] <= points[right] - x, left, right)
        return y[near] + (x - points[near]) * slopes[left]

    def inverse(self) -> _Curve | None:
        """由 ``y`` 求 ``x``；不是嚴格單調時是 None。"""
        x, y, slopes = self.y, self.x, tuple(1 / s if s else 0.0 for s in self.slopes)
        if slopes[0] < 0:
            x, y, slopes = x[::-1], y[::-1], slopes[::-1]
        increasing = all(a < b for a, b in pairwise(x))
        usable = all(s and math.isfinite(s) for s in slopes)
        return _Curve(x, y, slopes) if increasing and usable else None

    def steepness(self, low: float, high: float) -> float:
        """``low`` 到 ``high`` 之間，斜率的絕對值最小的是多少。"""
        first = min(max(bisect_right(self.x, low) - 1, 0), len(self.slopes) - 1)
        last = first
        while last + 1 < len(self.slopes) and self.x[last + 1] < high:
            last += 1
        return min(abs(s) for s in self.slopes[first : last + 1])

    def span(self, low: float, high: float) -> tuple[float, float]:
        """``low`` 到 ``high`` 之間的最小值與最大值。"""
        between = (y for x, y in zip(self.x, self.y, strict=True) if low < x < high)
        values = (self(low), self(high), *between)
        return min(values), max(values)


@dataclass(frozen=True)
class Calibration:
    """一次校正的紀錄。數值與單位都是 SI；以其他單位輸入時使用 ``calibrate``。

    ``raw`` 是通道的原始值：輸入是讀值，輸出是送出的命令。``reference`` 是同一時刻由標準器量得
    的物理量。``day`` 是校正的日期，``basis`` 說明依據，例如標準器的型號，必填。

    ``usable`` 是原始值可以換算的範圍，省略時是校正點的範圍。直線的校正可以指定較大的範圍，
    代表使用者確認外插仍然適用；查表不可以。
    """

    method: Method
    raw: tuple[float, ...]
    reference: tuple[float, ...]
    raw_unit: str
    unit: str
    day: date
    basis: str
    usable: tuple[float, float] | None = None
    _forward: _Curve = field(init=False, repr=False, compare=False)
    _backward: _Curve | None = field(init=False, repr=False, compare=False)
    _range: tuple[float, float] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        def keep(name: str, value: object) -> None:
            object.__setattr__(self, name, value)

        if not isinstance(self.method, Method):
            raise CalibrationError(
                f"沒有校正方法「{self.method!r}」",
                fix="使用 " + "、".join(f"Method.{m.name}（{m.label}）" for m in Method),
            )
        if type(self.day) is not date:
            raise CalibrationError("沒有校正的日期", fix="以 datetime.date 填入 day")
        if not isinstance(self.basis, str) or not self.basis.strip():
            raise CalibrationError("沒有校正的依據", fix="在 basis 填入標準器的名稱、型號或文件")
        for name in ("raw_unit", "unit"):
            unit = getattr(self, name)
            if not is_si(unit):
                raise CalibrationError(
                    f"單位「{unit}」不是 SI 單位", fix="改用 calibrate，它會換算成 SI"
                )
        for name, text in (("raw", "原始值"), ("reference", "參考值")):
            keep(name, _numbers(getattr(self, name), text))
        self._check_points()
        try:
            curve = self._fitted()
        except (OverflowError, ZeroDivisionError):
            raise _overflow() from None
        if not all(map(math.isfinite, (*curve.x, *curve.y, *curve.slopes))):
            raise _overflow()
        keep("_forward", curve)
        keep("_backward", curve.inverse())
        keep("_range", self._checked_range())
        if not all(map(math.isfinite, curve.span(*self._range))):
            raise _overflow()

    def _check_points(self) -> None:
        count, others = len(self.raw), len(self.reference)
        if count != others:
            raise CalibrationError(
                f"原始值有 {count} 筆，參考值有 {others} 筆", fix="每個原始值填入一個對應的參考值"
            )
        least = _LEAST_POINTS[self.method]
        if count < least or self.method is Method.TWO_POINT and count != 2:
            needed = "剛好 2 " if self.method is Method.TWO_POINT else f"至少 {least} "
            raise CalibrationError(
                f"{self.method.label}校正需要{needed}個校正點，目前有 {count} 個",
                fix="增加或減少校正點，或改用其他方法",
            )
        if len(set(self.raw)) == 1:
            raise CalibrationError(
                f"每個校正點的原始值都是 {self.raw[0]:g}，不能決定換算的方式",
                fix="在不同的物理量下記錄；讀值沒有改變時，先檢查感測器與接線",
            )
        if self.method is Method.TABLE and len(set(self.raw)) != count:
            twice = next(x for x in self.raw if self.raw.count(x) > 1)
            raise CalibrationError(
                f"查表的原始值 {twice:g} 重複，不能決定該處的值",
                fix="重複量測的資料先取平均，或改用多點最小平方",
            )

    def _fitted(self) -> _Curve:
        if self.method is Method.LINEAR:
            n = len(self.raw)
            x, y = math.fsum(self.raw) / n, math.fsum(self.reference) / n
            # 先除以最大的偏差，平方時才不會超出浮點數的範圍。
            size = max(abs(a - x) for a in self.raw)
            scaled = [(a - x) / size for a in self.raw]
            product = math.fsum(a * (b - y) for a, b in zip(scaled, self.reference, strict=True))
            curve = _Curve((x,), (y,), (product / math.fsum(a * a for a in scaled) / size,))
        else:
            xs, ys = zip(*sorted(zip(self.raw, self.reference, strict=True)), strict=True)
            curve = _Curve(
                xs, ys, tuple((ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]) for i in range(len(xs) - 1))
            )
        if not any(curve.slopes):
            raise CalibrationError(
                "物理量不隨原始值改變，不能換算", fix="在不同的物理量下記錄，並檢查感測器與接線"
            )
        return curve

    def _checked_range(self) -> tuple[float, float]:
        low, high = self.calibrated
        if self.usable is None:
            return low, high
        values = _numbers(self.usable, "可以使用的範圍")
        if len(values) != 2 or not (values[0] <= low and high <= values[1]):
            raise CalibrationError(
                "可以使用的範圍沒有包含全部的校正點",
                fix=f"填入最小與最大的原始值，包含 {_span(low, high, self.raw_unit)}",
            )
        if self.method is Method.TABLE and values != (low, high):
            raise CalibrationError(
                "查表不能在校正點之外使用", fix="在需要的範圍增加校正點，並移除 usable"
            )
        object.__setattr__(self, "usable", values)
        return values[0], values[1]

    # 結果

    @property
    def calibrated(self) -> tuple[float, float]:
        """校正點的原始值的範圍。"""
        return min(self.raw), max(self.raw)

    @property
    def raw_range(self) -> tuple[float, float]:
        """可以換算的原始值的範圍。"""
        return self._range

    @property
    def value_range(self) -> tuple[float, float]:
        """可以換算的原始值對應的物理量的範圍。"""
        return self._forward.span(*self._range)

    @property
    def gain(self) -> float | None:
        """直線的斜率：物理量 = ``gain`` × 原始值 + ``offset``；查表時是 None。"""
        return None if self.method is Method.TABLE else self._forward.slopes[0]

    @property
    def offset(self) -> float | None:
        """直線的截距；查表時是 None。"""
        return None if self.gain is None else self._forward.y[0] - self.gain * self._forward.x[0]

    @property
    def invertible(self) -> bool:
        """每個物理量是否只對應一個原始值；用於輸出時必須是。"""
        return self._backward is not None

    def to_value(self, raw: float) -> float:
        """原始值換算成物理量；超出可以使用的範圍時丟出 ``CalibrationError``。"""
        low, high = self._range
        if not (is_number(raw) and low <= raw <= high):
            raise CalibrationError(
                f"{_amount(raw, self.raw_unit)} 超出校正可以使用的範圍"
                f" {_span(low, high, self.raw_unit)}，不能換算",
                fix=self._widen(),
            )
        return self._forward(float(raw))

    def to_raw(self, value: float) -> float:
        """物理量換算成原始值；結果一定在可以使用的範圍內。"""
        if self._backward is None:
            raise CalibrationError(
                "同一個物理量對應到不只一個原始值，不能反向換算",
                fix="只使用物理量持續增加或持續減少的一段校正點",
            )
        low, high = self.value_range
        if not (is_number(value) and low <= value <= high):
            raise CalibrationError(
                f"{_amount(value, self.unit)} 超出校正可以使用的範圍"
                f" {_span(low, high, self.unit)}，不能換算",
                fix=self._widen(),
            )
        # 捨入誤差可能使端點略為超出範圍。
        return min(max(self._backward(float(value)), self._range[0]), self._range[1])

    def _widen(self) -> str:
        if self.method is Method.TABLE:
            return "檢查感測器與接線；需要這個範圍時，在那裡增加校正點"
        return "檢查感測器與接線；需要這個範圍時增加校正點，或確認直線仍適用後以 usable 擴大範圍"

    def errors(self, raw: Iterable[float], reference: Iterable[float]) -> tuple[float, ...]:
        """以其他的量測檢查：各點的參考值減去換算的結果。數值都使用 SI。"""
        raw, reference = _numbers(raw, "原始值"), _numbers(reference, "參考值")
        if len(raw) != len(reference):
            raise CalibrationError(
                f"原始值有 {len(raw)} 筆，參考值有 {len(reference)} 筆",
                fix="每個原始值填入一個對應的參考值",
            )
        return tuple(b - self.to_value(a) for a, b in zip(raw, reference, strict=True))

    @property
    def residuals(self) -> tuple[float, ...]:
        """各校正點的參考值減去換算的結果，順序和校正點相同。

        兩點與查表通過每一點，因此都是 0，不代表準確；須以 ``errors`` 檢查另外的點。
        """
        return self.errors(self.raw, self.reference)

    @property
    def deviation(self) -> float | None:
        """殘差的標準差（自由度是點數減 2）；只有多點最小平方有意義，其他是 None。"""
        if self.method is not Method.LINEAR:
            return None
        return math.hypot(*self.residuals) / math.sqrt(len(self.raw) - 2)

    @property
    def notes(self) -> tuple[str, ...]:
        """結果可能不可靠的情形。"""
        found = []
        if self.method is Method.TWO_POINT:
            found.append("只有兩個校正點，無法得知是否為直線；請以另外的點檢查")
        elif self.method is Method.TABLE:
            found.append("查表通過每一個校正點，因此沒有殘差；請以另外的點檢查")
        else:
            worst = max(map(abs, self.residuals))
            size = max(self.reference) - min(self.reference)
            if worst > LARGE_RESIDUAL * size:
                found.append(
                    f"最大的殘差 {_amount(worst, self.unit)} 超過參考值變化範圍的"
                    f" {LARGE_RESIDUAL:.0%}：可能不是直線，或有一點記錄錯誤"
                )
        (low, high), (start, stop) = self.calibrated, self._range
        beyond = [_span(a, b, self.raw_unit) for a, b in ((start, low), (high, stop)) if a < b]
        if beyond:
            found.append(f"{'、'.join(beyond)} 在校正點之外，是外插的結果，沒有量測的依據")
        return tuple(found)

    def describe(self) -> tuple[str, ...]:
        """給操作者核對的說明，一行一項。"""
        lines = [f"方法：{self.method.label}，{len(self.raw)} 個校正點"]
        if self.gain is not None:
            per = (
                self.unit
                if self.raw_unit == "1"
                else "/".join(map(_grouped, (self.unit, self.raw_unit)))
            )
            lines.append(
                f"換算：物理量 = {_amount(self.gain, per)} × 原始值"
                f" {'-' if self.offset < 0 else '+'} {_amount(abs(self.offset), self.unit)}"
            )
        lines.append(
            f"範圍：{_span(*self._range, self.raw_unit)} 對應 {_span(*self.value_range, self.unit)}"
        )
        if self.deviation is not None:
            worst = max(map(abs, self.residuals))
            lines.append(
                f"殘差：最大 {_amount(worst, self.unit)}，標準差 {_amount(self.deviation, self.unit)}"
            )
        lines.append(f"日期：{self.day.isoformat()}")
        lines.append(f"依據：{' '.join(visible(self.basis).split())}")
        return (*lines, *(f"注意：{note}" for note in self.notes))

    # 保存

    def to_dict(self) -> dict[str, Any]:
        """可以存成 JSON 的內容。只有校正點，不含算出的係數，因此兩者不會不一致。"""
        found: dict[str, Any] = {
            "method": self.method.value,
            "raw_unit": self.raw_unit,
            "unit": self.unit,
            "points": [list(pair) for pair in zip(self.raw, self.reference, strict=True)],
            "day": self.day.isoformat(),
            "basis": self.basis,
        }
        if self.usable is not None:
            found["usable"] = list(self.usable)
        return found

    @classmethod
    def from_dict(cls, data: object) -> Calibration:
        """還原 ``to_dict`` 的內容，並重新檢查。"""
        required = {"method", "raw_unit", "unit", "points", "day", "basis"}
        fix = "改回由軟體存出的內容，或重新建立校正"
        if not isinstance(data, Mapping):
            raise CalibrationError("校正的資料不是物件", fix=fix)
        missing, extra = required - data.keys(), data.keys() - required - {"usable"}
        if missing or extra:
            what = (
                f"缺少 {min(missing)}" if missing else f"有不認得的欄位「{min(map(str, extra))}」"
            )
            raise CalibrationError(f"校正的資料{what}", fix=fix)
        try:
            method, day = Method(data["method"]), date.fromisoformat(data["day"])
        except (TypeError, ValueError):
            raise CalibrationError("校正的方法或日期不合規定", fix=fix) from None
        points = data["points"]
        if not isinstance(points, list) or not all(
            isinstance(p, list) and len(p) == 2 for p in points
        ):
            raise CalibrationError("校正點不是「原始值、參考值」的清單", fix=fix)
        usable = data.get("usable")
        return cls(
            method,
            tuple(p[0] for p in points),
            tuple(p[1] for p in points),
            data["raw_unit"],
            data["unit"],
            day,
            data["basis"],
            usable,
        )


def calibrate(
    method: Method,
    raw: Sequence[float],
    reference: Sequence[float],
    *,
    raw_unit: str,
    unit: str,
    day: date,
    basis: str,
    usable: tuple[float, float] | None = None,
) -> Calibration:
    """由校正點建立校正。``raw`` 與 ``usable`` 使用 ``raw_unit``，``reference`` 使用 ``unit``。

    兩個單位可以是 mV、degC、bar 等，結果換算成 SI。``K`` 與 ``degC`` 是溫度，溫差使用
    ``delta_degC``。日期不自動填入，因為校正不一定是今天做的。
    """
    if isinstance(day, datetime):
        day = day.date()
    return Calibration(
        method,
        _to_si(_numbers(raw, "原始值"), raw_unit),
        _to_si(_numbers(reference, "參考值"), unit),
        coherent_unit(raw_unit),
        coherent_unit(unit),
        day,
        basis,
        None if usable is None else _to_si(_numbers(usable, "可以使用的範圍"), raw_unit),
    )


def _to_si(values: tuple[float, ...], unit: str) -> tuple[float, ...]:
    kind = entered_temperature(unit)
    if kind is None and is_temperature(unit):
        kind = Temperature.ABSOLUTE
    # 溫差的單位寫成 K 時，pint 無法和溫度區分，因此以 delta_degC 換算；兩者大小相同。
    target = "delta_degC" if kind is Temperature.DIFFERENCE else coherent_unit(unit)
    change = conversion(unit, target, temperature=kind)
    found = tuple(float(change.apply(v)) for v in values)
    if kind is Temperature.ABSOLUTE and any(v < 0 for v in found):
        raise CalibrationError(
            f"{min(values):g} {unit} 低於絕對零度", fix="確認數值與單位；溫差使用 delta_degC"
        )
    return found


def _numbers(values: object, what: str) -> tuple[float, ...]:
    try:
        found = tuple(values)  # type: ignore[arg-type]
    except TypeError:
        found = (values,)
        values = None
    for value in found:
        if values is None or not _finite(value):
            raise CalibrationError(
                f"{what}「{str(value)[:40]}」不是有限的數值", fix="每一筆填入一個數字"
            )
    return tuple(map(float, found))


def _finite(value: object) -> bool:
    try:
        return is_number(value) and math.isfinite(value)
    except OverflowError:  # 太大的整數
        return False


def _amount(value: object, unit: str) -> str:
    text = f"{float(value):.6g}" if is_number(value) else repr(value)
    return text if unit == "1" else f"{text} {unit}"


def _grouped(unit: str) -> str:
    """複合單位加上括號，例如 (N*m)/V。"""
    return f"({unit})" if "/" in unit or "*" in unit else unit


def _span(low: float, high: float, unit: str) -> str:
    return f"{low:.6g} 到 {_amount(high, unit)}"


def _overflow() -> CalibrationError:
    return CalibrationError("換算的係數超出浮點數的範圍", fix="改用大小較適中的單位或校正點")


@dataclass(frozen=True)
class _Scale:
    """套用到一個通道的校正；``low`` 與 ``high`` 是這個通道可以使用的原始值。"""

    calibration: Calibration
    channel: ChannelSpec  # 換算後的規格
    low: float
    high: float

    def to_raw(self, value: float) -> float:
        return min(max(self.calibration.to_raw(value), self.low), self.high)


class CalibratedDevice(Device):
    """把裝置的部分通道換成校正後的物理量；沒有列出的通道不變。

    換算後的通道保留原本的名稱與腳位，原始值的通道不再出現，因此不會有兩種單位同時輸出。PWM
    換算後是類比通道，須使用數值輸出模組。伺服不能換算：脈寬 0 代表停止，沒有對應的物理量。

    讀值超出校正的範圍時丟出 ``DeviceDataError``，和其他不可使用的資料相同，安全管理會因此停用
    輸出。看門狗、逾時與實機驗證的情形都和原本的裝置相同；看門狗收到的是換算後的安全值。
    """

    def __init__(self, device: Device, calibrations: Mapping[str, Calibration]) -> None:
        self._device = device
        found = {channel.name: channel for channel in device.channels}
        self._scales = {
            name: self._scale(name, found.get(name), calibration)
            for name, calibration in calibrations.items()
        }
        super().__init__(
            device.name,
            (
                self._scales[c.name].channel if c.name in self._scales else c
                for c in device.channels
            ),
            timeout=device.timeout,
        )

    def _scale(self, name: str, channel: ChannelSpec | None, calibration: Calibration) -> _Scale:
        def refuse(reason: str, fix: str) -> ChannelError:
            return ChannelError(reason, fix=fix, device=self._device.name, channel=name)

        if channel is None:
            raise refuse("不存在，不能套用校正", "改用裝置的通道名稱")
        if channel.kind not in (ChannelKind.ANALOG, ChannelKind.PWM):
            raise refuse(f"是{channel.label}，不能套用校正", "只用於類比與 PWM 通道")
        if not same_unit(channel.unit, calibration.raw_unit):
            raise refuse(
                f"的單位是 {channel.unit}，但校正的原始值是 {calibration.raw_unit}",
                "確認校正屬於這個通道，並以通道的單位記錄原始值",
            )
        if channel.direction is Direction.OUTPUT and not calibration.invertible:
            raise refuse(
                "是輸出，但同一個物理量對應到不只一個命令",
                "只使用物理量持續增加或持續減少的一段校正點",
            )
        low = max(channel.minimum - channel.overrange, calibration.raw_range[0])
        high = min(channel.maximum + channel.overrange, calibration.raw_range[1])
        if not low < high:
            raise refuse(
                f"的範圍 {_span(channel.minimum, channel.maximum, channel.unit)} 和校正的"
                f" {_span(*calibration.raw_range, calibration.raw_unit)} 沒有重疊",
                "確認校正屬於這個通道",
            )
        minimum, maximum = calibration._forward.span(low, high)
        if not minimum < maximum:
            raise refuse("在可以使用的範圍內，物理量沒有改變", "在這個範圍增加校正點")
        spec = replace(
            channel,
            kind=ChannelKind.ANALOG,
            minimum=minimum,
            maximum=maximum,
            unit=calibration.unit,
            overrange=0.0,  # 已包含在上下限中
        )
        return _Scale(calibration, spec, low, high)

    @property
    def calibrations(self) -> dict[str, Calibration]:
        """套用的校正，鍵是通道名稱。"""
        return {name: scale.calibration for name, scale in self._scales.items()}

    def raw_channel(self, name: str) -> ChannelSpec:
        """校正前的通道規格。"""
        self._scale_of(name)
        return next(channel for channel in self._device.channels if channel.name == name)

    def to_raw(self, name: str, value: float) -> float:
        """物理量 ``value`` 對應的原始值，和 ``write`` 送到裝置的相同。"""
        return self._scale_of(name).to_raw(value)

    def raw_range(self, name: str) -> tuple[float, float]:
        """校正後的通道實際使用的原始值：校正的範圍和裝置的範圍都允許的部分。"""
        scale = self._scale_of(name)
        return scale.low, scale.high

    def convert_limit(self, name: str, limit: OutputLimit) -> OutputLimit:
        """把以原始值填寫的輸出限制換成物理量，使送到裝置的命令不超過原本的限制。

        省略的上下限維持省略，也就是可以使用的全部範圍。查表各段的斜率不同時，變化率以斜率最小
        的一段計算，因此其他段會比原本的限制慢。
        """
        scale = self._scale_of(name)
        if scale.channel.direction is not Direction.OUTPUT:
            raise self._error(ChannelError, "是輸入，沒有輸出的限制", "改用輸出通道", name)

        def convert(value: float, what: str) -> float:
            if not (is_number(value) and scale.low <= value <= scale.high):
                raise self._error(
                    ChannelError,
                    f"的{what} {_amount(value, scale.calibration.raw_unit)} 超出可以換算的範圍"
                    f" {_span(scale.low, scale.high, scale.calibration.raw_unit)}",
                    "改成範圍以內的值，或擴大校正的範圍",
                    name,
                )
            return scale.calibration.to_value(value)

        safe = convert(limit.safe, "安全值")
        minimum = None if limit.minimum is None else convert(limit.minimum, "下限")
        maximum = None if limit.maximum is None else convert(limit.maximum, "上限")
        curve = scale.calibration._forward
        if curve.slopes[0] < 0:  # 可以反向換算時，各段的方向都相同
            minimum, maximum = maximum, minimum
        rate = limit.rate
        if is_number(rate):  # 不合規定的變化率由安全管理說明
            low = scale.low if limit.minimum is None else limit.minimum
            high = scale.high if limit.maximum is None else limit.maximum
            # 由範圍外的安全值開始時也先到端點，因此只需要考慮上下限之間。
            rate = rate * curve.steepness(low, high)
        return OutputLimit(safe, minimum, maximum, rate)

    def _scale_of(self, name: str) -> _Scale:
        self._find(name, self._available)
        if name not in self._scales:
            raise self._error(ChannelError, "沒有套用校正", "直接使用通道原本的單位", name)
        return self._scales[name]

    # 和原本的裝置相同的性質

    @property
    def simulated(self) -> bool:  # type: ignore[override]
        return self._device.simulated

    @property
    def verification(self) -> Verification | None:  # type: ignore[override]
        return self._device.verification

    @property
    def watchdog(self) -> Watchdog | None:  # type: ignore[override]
        return self._device.watchdog

    @property
    def acquisition(self) -> AcquisitionSpec | None:  # type: ignore[override]
        return self._device.acquisition

    def verification_label(self) -> str:  # type: ignore[override]
        return self._device.verification_label()

    def check_watchdog(self) -> None:
        self._device.check_watchdog()

    def describe_watchdog(self, command_timeout: float | None = None) -> str:
        return self._device.describe_watchdog(command_timeout)

    # 驅動；原本的裝置會再檢查一次換算後的值

    def _raw(self, values: Mapping[str, float | bool]) -> dict[str, float | bool]:
        scales = self._scales
        return {n: scales[n].to_raw(v) if n in scales else v for n, v in values.items()}

    def _open(self, channels: tuple[ChannelSpec, ...], fallback: Fallback | None) -> None:
        if fallback is not None:
            fallback = Fallback(self._raw(fallback.values), fallback.command_timeout)
        self._device.connect(*(c.name for c in channels), fallback=fallback)

    def _read(self, channels: tuple[ChannelSpec, ...]) -> Reading:
        reading = self._device.read(*(c.name for c in channels))
        values = dict(reading.values)
        for name in values.keys() & self._scales.keys():
            try:
                values[name] = self._scales[name].calibration.to_value(values[name])
            except CalibrationError as error:
                raise self._error(
                    DeviceDataError, f"的讀值 {error.reason}", error.fix, name
                ) from error
        return Reading(values, reading.time)

    def _write(self, values: Mapping[str, float | bool]) -> None:
        self._device.write(self._raw(values))

    def _keep_alive(self) -> None:
        self._device.keep_alive()

    def _close(self) -> None:
        if self._device.state is not DeviceState.CLOSED:
            self._device.close()

    def _start_acquisition(self, channels: tuple[ChannelSpec, ...], rate: float) -> float:
        return self._device.start_acquisition(rate, *(c.name for c in channels))

    def _fetch(self, channels: tuple[ChannelSpec, ...]) -> SampleBatch:
        batch = self._device.fetch()
        values, count, problem = dict(batch.values), len(batch), batch.problem
        for name in values.keys() & self._scales.keys():
            calibration = self._scales[name].calibration
            low, high = calibration.raw_range
            raw = values[name]
            wrong = np.flatnonzero((raw[:count] < low) | (raw[:count] > high))
            if len(wrong):  # 只保留到最早有問題的一筆之前
                count = int(wrong[0])
                try:
                    calibration.to_value(float(raw[count]))
                except CalibrationError as error:
                    problem = self._error(
                        DeviceDataError,
                        f"第 {batch.first + count + 1} 筆的讀值 {error.reason}",
                        error.fix,
                        name,
                    )
            values[name] = calibration._forward.many(raw)
        return SampleBatch(batch.first, {n: v[:count] for n, v in values.items()}, problem)

    def _stop_acquisition(self) -> None:
        self._device.stop_acquisition()

    def _controller(self) -> ControllerInfo | None:
        return self._device.controller()

    def _reset_controller(self, id: int) -> None:
        self._device.reset_controller(id)

    def _step_controller(
        self, number: int, inputs: Sequence[float], outputs: int
    ) -> tuple[float, ...]:
        return self._device.step_controller(number, inputs, outputs)
