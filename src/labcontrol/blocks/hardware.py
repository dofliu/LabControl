"""硬體 I/O 模組：類比、數值與數位的輸入／輸出、PWM 輸出、伺服輸出、計數輸入。

模組不接觸裝置，只說明要使用哪個通道。輸入模組在模擬時輸出「模擬值」，連接裝置時由引擎把
「模擬值」換成實際的讀值；輸出模組算出命令，由引擎經過安全管理送出。因此同一個模型不必修改
就能切換，兩種情形的取樣與範圍也相同。
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from labcontrol.blocks.discrete import TIMING, Sampled
from labcontrol.core.block import Block, Signals, Units
from labcontrol.core.errors import SpecError
from labcontrol.core.signals import SignalKind
from labcontrol.core.signalunits import agree, levels
from labcontrol.core.spec import (
    BlockSpec,
    ParameterError,
    ParamKind,
    ParamSpec,
    PortSpec,
    SampleTime,
)
from labcontrol.core.units import (
    Temperature,
    UnitError,
    coherent_unit,
    conversion,
    entered_temperature,
    is_si,
    is_temperature,
)
from labcontrol.io.device import ChannelKind, ChannelSpec, Direction

_CATEGORY = "硬體 I/O"
_RANGE = (
    ParamSpec("minimum", "下限", 0.0, unit="V"),
    ParamSpec("maximum", "上限", 5.0, unit="V"),
)


class HardwareBlock(Sampled):
    """使用裝置通道的模組：一個輸入埠 ``u``、一個輸出埠 ``y``，都是純量。

    ``channel`` 是模型需要的通道。實際使用裝置的哪個通道由執行時的設定決定，不存在模型中。
    """

    channel: ChannelSpec

    def prepare(self) -> None:
        try:
            self.channel = self.define_channel()
        except SpecError as error:
            raise ParameterError(error.reason, fix=error.fix, block=self.name) from error

    def define_channel(self) -> ChannelSpec:
        """由參數決定需要的通道；子類別必須實作。"""
        raise self._not_implemented("define_channel", "使用硬體通道")


class _Digital(HardwareBlock):
    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        return (u[0],)


class _Ranged(HardwareBlock):
    """數值停在通道的上下限。"""

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        value = u[0]
        # 無限大與 NaN 表示計算有問題，照原樣輸出，由安全管理停用輸出，不可變成看似正常的命令。
        if math.isfinite(value):
            value = np.float64(min(max(value, self.channel.minimum), self.channel.maximum))
        return (value,)


def _spec(
    kind: ChannelKind,
    direction: Direction,
    prefix: str,
    description: str,
    unit: str | None,
    limits: tuple[ParamSpec, ...] = (),
    *,
    name: tuple[str, str] | None = None,
) -> BlockSpec:
    """``name`` 是代號與顯示名稱，省略時使用通道的種類。"""
    reads = direction is Direction.INPUT
    signal = SignalKind.BOOLEAN if kind is ChannelKind.DIGITAL else SignalKind.NUMBER
    default = {"required": False, "default": signal.dtype.type(0).item()} if reads else {}
    code, label = name or (kind.value, f"{kind.label}{' ' if kind is ChannelKind.PWM else ''}")
    return BlockSpec(
        f"labcontrol.hardware.{code}_{direction.value}",
        f"{label}{direction.label}",
        _CATEGORY,
        f"{description}（尚未實機驗證）",
        (PortSpec("u", "模擬值" if reads else "命令", signal, unit=unit, **default),),
        (PortSpec("y", "讀值" if reads else "輸出值", signal, unit=unit),),
        (
            ParamSpec(
                "channel",
                "通道",
                f"{prefix}0",
                ParamKind.TEXT,
                description="以英文字母開頭，只含英文字母、數字與底線",
            ),
            *limits,
            *TIMING,
        ),
        SampleTime.discrete("0.1"),
    )


class _Analog(_Ranged):
    direction: Direction

    def define_channel(self) -> ChannelSpec:
        p = self.params
        return ChannelSpec(
            p["channel"], ChannelKind.ANALOG, self.direction, p["minimum"], p["maximum"], "V"
        )


class AnalogInput(_Analog):
    """讀取電壓。"""

    direction = Direction.INPUT
    spec = _spec(
        ChannelKind.ANALOG, direction, "AI", "讀取裝置的電壓；模擬時改用接入的模擬值", "V", _RANGE
    )


class AnalogOutput(_Analog):
    """輸出電壓。"""

    direction = Direction.OUTPUT
    spec = _spec(
        ChannelKind.ANALOG, direction, "AO", "由裝置輸出電壓；模擬時只輸出到其他模組", "V", _RANGE
    )


_QUANTITY = (
    ParamSpec(
        "unit",
        "單位",
        "1",
        ParamKind.TEXT,
        description="SI 單位，例如 K、Pa、rad/s；沒有單位時填 1，溫差填 delta_degC。"
        "上下限可以用其他單位填寫",
    ),
    ParamSpec(
        "minimum",
        "下限",
        0.0,
        temperature=Temperature.ABSOLUTE,
        description="只填數字時使用上面的單位；也可以填 20 degC、2 bar 等",
    ),
    ParamSpec(
        "maximum",
        "上限",
        1.0,
        temperature=Temperature.ABSOLUTE,
        description="只填數字時使用上面的單位；也可以填 80 degC、6 bar 等",
    ),
)


def _signal_unit(text: str) -> tuple[str, Temperature | None]:
    """使用者填寫的單位所代表的訊號單位，以及它是溫度或溫差；須是 SI。

    不接受 °C、bar 等單位：訊號與只填數字的參數都是 SI，否則上限填 10 時看不出是 10 bar 或
    10 Pa，輸出會相差很多倍。
    """
    text = text.strip()
    if text == "1":  # 不必載入 pint
        return text, None
    if entered_temperature(text) is Temperature.DIFFERENCE:
        kind, same = Temperature.DIFFERENCE, conversion(text, "K", Temperature.DIFFERENCE)
        si = abs(same.factor - 1.0) < 1e-12
    else:
        kind, si = Temperature.ABSOLUTE if is_temperature(text) else None, is_si(text)
    if not si:
        wanted = "delta_degC" if kind is Temperature.DIFFERENCE else coherent_unit(text)
        raise UnitError(
            f"「{text}」不是 SI 單位",
            fix=f"改填 {wanted}；上下限仍然可以用「{text}」填寫",
        )
    return ("K" if kind else text), kind


class _Value(_Ranged):
    """以使用者選擇的單位交換數值，用於暫存器、網路節點與已經換算的感測值。"""

    direction: Direction

    def define_channel(self) -> ChannelSpec:
        p = self.params
        try:
            unit, self._temperature = _signal_unit(p["unit"])
        except UnitError as error:
            raise ParameterError(
                f"參數「單位」有誤：{error.reason}", fix=error.fix, block=self.name
            ) from error
        if self._temperature is Temperature.ABSOLUTE and p["minimum"] < 0:
            raise ParameterError(
                f"參數「下限」的值 {p['minimum']:g} K 低於絕對零度",
                fix="填入 0 K 以上的溫度，或以 °C 填寫；溫差的單位填 delta_degC",
                block=self.name,
            )
        return ChannelSpec(
            p["channel"], ChannelKind.ANALOG, self.direction, p["minimum"], p["maximum"], unit
        )

    def _with_unit(self, port: PortSpec) -> PortSpec:
        return replace(port, unit=self.channel.unit, temperature=self._temperature)

    def define_inputs(self) -> tuple[PortSpec, ...]:
        return tuple(map(self._with_unit, self.spec.inputs))

    def define_outputs(self) -> tuple[PortSpec, ...]:
        return tuple(map(self._with_unit, self.spec.outputs))

    def infer_units(self, u: Units, p: Units) -> Units:
        agree(u["u"], p["minimum"], p["maximum"])  # 先指出不是同一種量，再提醒只填數字的溫度
        levels(self.spec, p, "minimum", "maximum")
        return {}


class ValueInput(_Value):
    """讀取已經換算的數值。"""

    direction = Direction.INPUT
    spec = _spec(
        ChannelKind.ANALOG,
        direction,
        "IN",
        "讀取裝置傳回的溫度、壓力、轉速等數值，單位可以選擇；模擬時改用接入的模擬值",
        None,
        _QUANTITY,
        name=("value", "數值"),
    )


class ValueOutput(_Value):
    """輸出設定值等數值。"""

    direction = Direction.OUTPUT
    spec = _spec(
        ChannelKind.ANALOG,
        direction,
        "OUT",
        "由裝置輸出轉速設定值等數值，單位可以選擇；模擬時只輸出到其他模組",
        None,
        _QUANTITY,
        name=("value", "數值"),
    )


class DigitalInput(_Digital):
    """讀取數位訊號。"""

    spec = _spec(
        ChannelKind.DIGITAL,
        Direction.INPUT,
        "DI",
        "讀取裝置的數位訊號；模擬時改用接入的模擬值",
        None,
    )

    def define_channel(self) -> ChannelSpec:
        return ChannelSpec(self.params["channel"], ChannelKind.DIGITAL, Direction.INPUT)


class DigitalOutput(_Digital):
    """輸出數位訊號。"""

    spec = _spec(
        ChannelKind.DIGITAL,
        Direction.OUTPUT,
        "DO",
        "由裝置輸出數位訊號；模擬時只輸出到其他模組",
        None,
    )

    def define_channel(self) -> ChannelSpec:
        return ChannelSpec(self.params["channel"], ChannelKind.DIGITAL, Direction.OUTPUT)


class PwmOutput(_Ranged):
    """輸出占空比。"""

    spec = _spec(
        ChannelKind.PWM,
        Direction.OUTPUT,
        "PWM",
        "由裝置輸出 PWM，命令是 0 到 1 的占空比；模擬時只輸出到其他模組",
        "1",
    )

    def define_channel(self) -> ChannelSpec:
        return ChannelSpec(self.params["channel"], ChannelKind.PWM, Direction.OUTPUT)


class ServoOutput(_Ranged):
    """輸出伺服馬達的脈寬；0 是停止脈波，不會變成下限。"""

    spec = _spec(
        ChannelKind.SERVO,
        Direction.OUTPUT,
        "SERVO",
        "由裝置每 20 ms 輸出一個脈波，命令是脈寬，0 是停止脈波；模擬時只輸出到其他模組",
        "s",
        (
            ParamSpec("minimum", "最短脈寬", 1e-3, unit="s"),
            ParamSpec("maximum", "最長脈寬", 2e-3, unit="s"),
        ),
    )

    def define_channel(self) -> ChannelSpec:
        p = self.params
        return ChannelSpec(
            p["channel"], ChannelKind.SERVO, Direction.OUTPUT, p["minimum"], p["maximum"]
        )

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        return u if self.channel.stops(u[0]) else super().outputs(t, u, xc, xd)


class CounterInput(HardwareBlock):
    """讀取累計的計數；超過範圍時由另一端繼續，和實際的計數器相同。"""

    spec = _spec(
        ChannelKind.COUNTER,
        Direction.INPUT,
        "CNT",
        "讀取編碼器等計數器的累計值，到達位元數的上下限時由另一端繼續；模擬時改用接入的模擬值",
        "1",
        (
            ParamSpec(
                "range",
                "計數的範圍",
                "signed",
                ParamKind.CHOICE,
                choices={"signed": "有正負號的整數", "unsigned": "沒有負數的整數"},
                description="須和裝置的計數器相同",
            ),
            ParamSpec(
                "bits",
                "位元數",
                16,
                ParamKind.INTEGER,
                minimum=8,
                maximum=48,
                description="須和裝置的計數器相同；超出範圍時由另一端繼續",
            ),
        ),
    )

    def define_channel(self) -> ChannelSpec:
        p = self.params
        size = 2 ** p["bits"]
        low = -size // 2 if p["range"] == "signed" else 0
        return ChannelSpec(p["channel"], ChannelKind.COUNTER, Direction.INPUT, low, low + size - 1)

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        value = u[0]
        if math.isfinite(value):  # 其他數值表示計算有問題，照原樣輸出
            value = np.float64(self.channel.wrap(np.floor(value + 0.5)))
        return (value,)


BLOCKS: tuple[type[Block], ...] = (
    AnalogInput,
    AnalogOutput,
    ValueInput,
    ValueOutput,
    DigitalInput,
    DigitalOutput,
    PwmOutput,
    ServoOutput,
    CounterInput,
)
