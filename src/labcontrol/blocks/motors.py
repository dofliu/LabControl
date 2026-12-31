"""馬達。輸入端電壓與負載力矩，輸出轉速、角度與電流。

馬達本身就是一個慣量：力矩、折算慣量、摩擦與停住的判斷沿用 motion.py，因此傳動與負載的接法
和「慣量」相同。參數的預設值不是特定產品的規格。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from labcontrol.blocks.electrical import CATEGORY
from labcontrol.blocks.motion import (
    ADDED,
    FRICTION,
    Moving,
    acceleration_param,
    dry_param,
    outside_param,
    signs_param,
    viscous_param,
)
from labcontrol.blocks.signs import mark
from labcontrol.core.block import Block, Signals
from labcontrol.core.spec import BlockSpec, ParamKind, ParamSpec, PortSpec, SampleTime


def _positive(name: str, label: str, default: float, unit: str, description: str = "") -> ParamSpec:
    return ParamSpec(
        name,
        label,
        default,
        unit=unit,
        minimum=0.0,
        exclusive_minimum=True,
        tunable=True,
        description=description,
    )


class DCMotor(Moving):
    """永磁直流馬達。連續狀態依序是角度、角速度與電流。

    ``L di/dt = v − R i − K ω``，``(J + 折算慣量) dω/dt = K i ± 力矩 − 摩擦``。

    電壓放在第一個輸入；其餘的輸入和 Moving 相同，因此呼叫 Moving 的方法時去掉電壓。
    """

    effort = PortSpec("t", "力矩", unit="N*m")
    added = PortSpec(ADDED, "折算慣量", unit="kg*m**2")
    friction = PortSpec(FRICTION, "外加的摩擦力矩", unit="N*m")
    rate = PortSpec("acceleration", "角加速度", unit="rad/s**2")
    heat = PortSpec("power", "發熱功率", unit="W")
    amount = "inertia"
    symbols = ("J", "Tf")
    start = ("initial_angle", "initial_speed", "initial_current")
    spec = BlockSpec(
        "labcontrol.motors.dc_motor",
        "直流馬達",
        CATEGORY,
        "由端電壓與負載力矩計算永磁直流馬達的轉速、角度與電流，可以包含摩擦",
        (
            PortSpec("v", "端電壓", unit="V", feedthrough=False),
            PortSpec("t1", "力矩 1", unit="N*m", feedthrough=False),
            PortSpec(
                ADDED, "折算慣量", unit="kg*m**2", feedthrough=False, required=False, default=0.0
            ),
        ),
        (
            PortSpec("w", "角速度", unit="rad/s"),
            PortSpec("angle", "角度", unit="rad"),
            PortSpec("i", "電流", unit="A"),
        ),
        (
            _positive("resistance", "電樞電阻", 2.0, "ohm", "包含電刷與導線的電阻"),
            _positive("inductance", "電樞電感", 1e-3, "H"),
            _positive(
                "constant",
                "馬達常數",
                0.05,
                "N*m/A",
                "力矩常數；以 V·s/rad 表示的反電動勢常數數值相同，也可以輸入 V/rpm",
            ),
            _positive("inertia", "轉子慣量", 5e-5, "kg*m**2"),
            signs_param("力矩", "-"),
            ParamSpec("initial_angle", "初始角度", 0.0, unit="rad"),
            ParamSpec("initial_speed", "初始角速度", 0.0, unit="rad/s"),
            ParamSpec("initial_current", "初始電流", 0.0, unit="A"),
            acceleration_param("角加速度"),
            viscous_param("N*m*s/rad"),
            dry_param("static", "靜摩擦力矩", "N*m", "開始轉動所需的力矩；不可小於動摩擦力矩"),
            dry_param("kinetic", "動摩擦力矩", "N*m", "轉動時和轉速無關的摩擦力矩"),
            outside_param("外加的摩擦力矩"),
            ParamSpec(
                "heat",
                "輸出發熱功率",
                False,
                ParamKind.BOOLEAN,
                description="開啟後多一個輸出，是電樞電阻轉成熱的功率，不含摩擦",
            ),
        ),
        SampleTime.continuous(),
    )

    def prepare(self) -> None:
        super().prepare()
        p = self.params
        self._resistance, self._inductance = p["resistance"], p["inductance"]
        self._constant = p["constant"]

    def define_inputs(self) -> tuple[PortSpec, ...]:
        return self.spec.inputs[0], *super().define_inputs()

    def define_outputs(self) -> tuple[PortSpec, ...]:
        heat = (self.heat,) if self.params["heat"] else ()
        return *super().define_outputs(), *heat

    def define_dependencies(self) -> Mapping[str, Sequence[str]] | None:
        if not self.params["acceleration"]:
            return None
        # 電壓只改變電流的變化率，不影響同一時刻的加速度。
        torques = tuple(p.name for p in super().define_inputs())
        return {p.name: torques if p.name == self.rate.name else () for p in self.define_outputs()}

    def port_mark(self, port: str) -> str:
        torques = [p for p in self.input_ports if p.name.startswith(self.effort.name)]
        if port in (p.name for p in torques):
            return "T" + mark(torques, self.params["signs"], port)  # 和電壓區分
        return {self.added.name: "J", self.friction.name: "Tf", "v": "V"}.get(port, "")

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        angle, speed, current = xc
        found = [speed, angle, current]
        if self.params["acceleration"]:
            # 計算其他輸出時，力矩可能還沒有算出來。
            found.append(None if u[-1] is None else self._accelerate(u[1:], xc, xd[0]))
        if self.params["heat"]:
            found.append(np.float64(self._resistance * current * current))
        return tuple(found)

    def derivatives(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        _, speed, current = xc
        voltage = u[0] - self._resistance * current - self._constant * speed
        return np.array([speed, self._accelerate(u[1:], xc, xd[0]), voltage / self._inductance])

    def update(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        return super().update(t, u[1:], xc, xd)

    def reset(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        found = super().reset(t, u[1:], xc, xd)
        return xc if found is xc else np.array([*found, xc[2]])

    def zero_crossings(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        return super().zero_crossings(t, u[1:], xc, xd)

    def _push(self, u: Signals, xc: np.ndarray) -> float:
        return super()._push(u, xc) + self._constant * xc[2]


BLOCKS: tuple[type[Block], ...] = (DCMotor,)
