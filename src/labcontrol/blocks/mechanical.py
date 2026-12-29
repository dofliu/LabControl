"""機械元件：質量與慣量。

元件的正負號與連接方式見 docs/ARCHITECTURE.md「物理元件的介面」。質量與慣量是儲存運動的元件，
輸入力或力矩，輸出速度與位置。參數都是一般的物理量，預設值不是特定產品的規格。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import ClassVar

import numpy as np

from labcontrol.blocks.signs import mark, read_symbols
from labcontrol.core.block import Block, BlockState, InitContext, Signals
from labcontrol.core.signals import SignalError
from labcontrol.core.spec import BlockSpec, ParamKind, ParamSpec, PortSpec, SampleTime

_CATEGORY = "機械"
_ADDED = "added"


def _signs(what: str) -> ParamSpec:
    return ParamSpec(
        "signs",
        "正負號",
        "+",
        ParamKind.TEXT,
        tunable=True,
        description=f"每個{what}一個符號，例如 +--；沒有{what}輸入時留空",
    )


def _acceleration(label: str) -> ParamSpec:
    return ParamSpec(
        "acceleration",
        f"輸出{label}",
        False,
        ParamKind.BOOLEAN,
        description=f"{label}在同一時刻受輸入影響，接回輸入會形成代數迴路",
    )


class _Moving(Block):
    """牛頓第二運動定律。狀態依序是位置與速度。

    速度與位置只由狀態決定，因此回授接到這裡不會形成代數迴路；只有選用的加速度有直接饋通。
    """

    outputs_are_readings = True
    effort: ClassVar[PortSpec]  # 力或力矩的埠，依正負號的個數編號
    added: ClassVar[PortSpec]
    rate: ClassVar[PortSpec]  # 加速度的埠
    amount: ClassVar[str]  # 質量或轉動慣量的參數名稱
    symbol: ClassVar[str]  # 折算輸入在方塊圖上的符號
    start: ClassVar[tuple[str, str]]  # 初始位置與初始速度的參數名稱

    def prepare(self) -> None:
        self._signs = read_symbols(self, "signs", "+-", minimum=0)
        self._amount = self.params[self.amount]
        self._weight = self.weight()

    def weight(self) -> float:
        """重力在正方向的分量。"""
        return 0.0

    def define_inputs(self) -> tuple[PortSpec, ...]:
        direct = self.params["acceleration"]
        port = self.effort
        efforts = (
            PortSpec(f"{port.name}{i}", f"{port.label} {i}", unit=port.unit, feedthrough=direct)
            for i in range(1, len(self.params["signs"]) + 1)
        )
        added = self.added
        return (
            *efforts,
            PortSpec(
                added.name,
                added.label,
                unit=added.unit,
                feedthrough=direct,
                required=False,
                default=0.0,
            ),
        )

    def define_outputs(self) -> tuple[PortSpec, ...]:
        return (*self.spec.outputs, self.rate) if self.params["acceleration"] else self.spec.outputs

    def define_dependencies(self) -> Mapping[str, Sequence[str]] | None:
        if not self.params["acceleration"]:
            return None
        speed, position = self.spec.outputs
        # 只有加速度受輸入影響，速度接到阻尼再接回來仍不是代數迴路。
        return {
            speed.name: (),
            position.name: (),
            self.rate.name: tuple(p.name for p in self.define_inputs()),
        }

    def port_mark(self, port: str) -> str:
        if port == self.added.name:
            return self.symbol  # 完整的名稱太長，會擠掉方塊中央的文字
        return mark(self.input_ports, self.params["signs"], port)

    def initialize(self, context: InitContext) -> BlockState:
        return BlockState(np.array([self.params[name] for name in self.start]))

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        position, speed = xc
        if len(self.output_ports) == 2:
            return speed, position
        # 計算速度與位置時，輸入可能還沒有算出來。
        return speed, position, None if u[-1] is None else self._accelerate(u)

    def derivatives(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        return np.array([xc[1], self._accelerate(u)])

    def _accelerate(self, u: Signals) -> np.float64:
        *efforts, added = u
        if added < 0:
            raise SignalError(
                f"{self.added.label}是 {added:g} {self.added.unit}，不可小於 0",
                fix="接上傳動元件的折算輸出，或移除這條連線",
                block=self.name,
                port=self.added.name,
            )
        total = self._weight
        for sign, value in zip(self._signs, efforts, strict=True):
            total = total + value if sign == "+" else total - value
        return np.float64(total / (self._amount + added))


class Mass(_Moving):
    """沿著一條直線移動的質量，可以在斜面上或垂直移動。"""

    effort = PortSpec("f", "力", unit="N")
    added = PortSpec(_ADDED, "折算質量", unit="kg")
    rate = PortSpec("acceleration", "加速度", unit="m/s**2")
    amount = "mass"
    symbol = "m"
    start = ("initial_position", "initial_speed")
    spec = BlockSpec(
        "labcontrol.mechanical.mass",
        "質量",
        _CATEGORY,
        "由力計算直線運動的速度與位置，可以包含重力",
        (
            PortSpec("f1", "力 1", unit="N", feedthrough=False),
            PortSpec(_ADDED, "折算質量", unit="kg", feedthrough=False, required=False, default=0.0),
        ),
        (PortSpec("v", "速度", unit="m/s"), PortSpec("x", "位置", unit="m")),
        (
            ParamSpec(
                "mass", "質量", 1.0, unit="kg", minimum=0.0, exclusive_minimum=True, tunable=True
            ),
            _signs("力"),
            ParamSpec(
                "incline",
                "仰角",
                0.0,
                unit="rad",
                minimum=-math.pi / 2,
                maximum=math.pi / 2,
                tunable=True,
                description="正方向和水平面的夾角：水平是 0，正方向朝上是 90 deg，朝下是 -90 deg",
            ),
            ParamSpec(
                "gravity",
                "重力加速度",
                9.80665,
                unit="m/s**2",
                minimum=0.0,
                tunable=True,
                description="仰角是 0 時沒有影響",
            ),
            ParamSpec("initial_position", "初始位置", 0.0, unit="m"),
            ParamSpec("initial_speed", "初始速度", 0.0, unit="m/s"),
            _acceleration("加速度"),
        ),
        SampleTime.continuous(),
    )

    def weight(self) -> float:
        p = self.params
        # 折算質量來自轉動的零件，不受重力影響。
        return -p["mass"] * p["gravity"] * math.sin(p["incline"])


class Inertia(_Moving):
    """繞固定軸轉動的慣量。"""

    effort = PortSpec("t", "力矩", unit="N*m")
    added = PortSpec(_ADDED, "折算慣量", unit="kg*m**2")
    rate = PortSpec("acceleration", "角加速度", unit="rad/s**2")
    amount = "inertia"
    symbol = "J"
    start = ("initial_angle", "initial_speed")
    spec = BlockSpec(
        "labcontrol.mechanical.inertia",
        "慣量",
        _CATEGORY,
        "由力矩計算轉動的角速度與角度",
        (
            PortSpec("t1", "力矩 1", unit="N*m", feedthrough=False),
            PortSpec(
                _ADDED, "折算慣量", unit="kg*m**2", feedthrough=False, required=False, default=0.0
            ),
        ),
        (PortSpec("w", "角速度", unit="rad/s"), PortSpec("angle", "角度", unit="rad")),
        (
            ParamSpec(
                "inertia",
                "轉動慣量",
                1.0,
                unit="kg*m**2",
                minimum=0.0,
                exclusive_minimum=True,
                tunable=True,
            ),
            _signs("力矩"),
            ParamSpec("initial_angle", "初始角度", 0.0, unit="rad"),
            ParamSpec("initial_speed", "初始角速度", 0.0, unit="rad/s"),
            _acceleration("角加速度"),
        ),
        SampleTime.continuous(),
    )


BLOCKS: tuple[type[Block], ...] = (Mass, Inertia)
