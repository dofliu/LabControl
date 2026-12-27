"""硬體 I/O 模組：類比輸入／輸出、數位輸入／輸出、PWM 輸出、伺服輸出。

模組不接觸裝置，只說明要使用哪個通道。輸入模組在模擬時輸出「模擬值」，連接裝置時由引擎把
「模擬值」換成實際的讀值；輸出模組算出命令，由引擎經過安全管理送出。因此同一個模型不必修改
就能切換，兩種情形的取樣與範圍也相同。
"""

from __future__ import annotations

import math

import numpy as np

from labcontrol.blocks.discrete import TIMING, Sampled
from labcontrol.core.block import Block, Signals
from labcontrol.core.errors import SpecError
from labcontrol.core.signals import SignalKind
from labcontrol.core.spec import (
    BlockSpec,
    ParameterError,
    ParamKind,
    ParamSpec,
    PortSpec,
    SampleTime,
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
) -> BlockSpec:
    reads = direction is Direction.INPUT
    signal = SignalKind.BOOLEAN if kind is ChannelKind.DIGITAL else SignalKind.NUMBER
    default = {"required": False, "default": signal.dtype.type(0).item()} if reads else {}
    return BlockSpec(
        f"labcontrol.hardware.{kind.value}_{direction.value}",
        f"{kind.label}{' ' if kind is ChannelKind.PWM else ''}{direction.label}",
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


BLOCKS: tuple[type[Block], ...] = (
    AnalogInput,
    AnalogOutput,
    DigitalInput,
    DigitalOutput,
    PwmOutput,
    ServoOutput,
)
