"""單擺，以及在水平軌道上移動的滑車與單擺。

兩者都是儲存運動的元件，停住與滑動的判斷和「質量」「慣量」共用 motion.py。擺角為正時擺往正方向偏，
由垂下或直立的位置起算都使用相同的算式，只有重力的正負號不同。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

from labcontrol.blocks.motion import (
    ADDED,
    CATEGORY,
    FRICTION,
    Moving,
    acceleration_param,
    dry_param,
    outside_param,
    signs_param,
    viscous_param,
)
from labcontrol.blocks.signs import mark, read_symbols
from labcontrol.core.block import Block, Signals
from labcontrol.core.spec import (
    BlockSpec,
    ParamKind,
    ParamSpec,
    PortSpec,
    SampleTime,
)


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


def _swinging(mass: str) -> tuple[ParamSpec, ...]:
    """擺本身的參數；``mass`` 是擺的質量的參數名稱。"""
    return (
        _positive(mass, "擺的質量", 0.2, "kg", "擺錘與擺桿合計"),
        _positive("length", "擺長", 0.3, "m", "轉軸到質心的距離；均勻的桿子是全長的一半"),
        ParamSpec(
            "inertia",
            "對質心的轉動慣量",
            0.0,
            unit="kg*m**2",
            minimum=0.0,
            tunable=True,
            description="質量集中在一點時是 0；均勻的桿子是 質量 × 全長² ÷ 12",
        ),
        ParamSpec(
            "zero",
            "角度的零點",
            "down",
            ParamKind.CHOICE,
            choices={"down": "垂下", "up": "直立"},
            description="吊車與單擺用垂下，倒單擺用直立",
        ),
        ParamSpec("gravity", "重力加速度", 9.80665, unit="m/s**2", minimum=0.0, tunable=True),
    )


class Pendulum(Moving):
    """轉軸固定的擺。和慣量相同，但是重力的力矩隨角度改變。"""

    effort = PortSpec("t", "力矩", unit="N*m")
    added = PortSpec(ADDED, "折算慣量", unit="kg*m**2")
    friction = PortSpec(FRICTION, "外加的摩擦力矩", unit="N*m")
    rate = PortSpec("acceleration", "角加速度", unit="rad/s**2")
    symbols = ("J", "Tf")
    start = ("initial_angle", "initial_speed")
    spec = BlockSpec(
        "labcontrol.mechanical.pendulum",
        "單擺",
        CATEGORY,
        "轉軸固定的擺，由力矩與重力計算角速度與角度，也可以表示單軸的機械手臂",
        (
            PortSpec(
                ADDED, "折算慣量", unit="kg*m**2", feedthrough=False, required=False, default=0.0
            ),
        ),
        (PortSpec("w", "角速度", unit="rad/s"), PortSpec("angle", "角度", unit="rad")),
        (
            *_swinging("mass"),
            signs_param("力矩", ""),
            ParamSpec("initial_angle", "初始角度", 0.0, unit="rad"),
            ParamSpec("initial_speed", "初始角速度", 0.0, unit="rad/s"),
            acceleration_param("角加速度"),
            viscous_param("N*m*s/rad"),
            dry_param("static", "靜摩擦力矩", "N*m", "開始轉動所需的力矩；不可小於動摩擦力矩"),
            dry_param("kinetic", "動摩擦力矩", "N*m", "轉動時和轉速無關的摩擦力矩"),
            outside_param("外加的摩擦力矩"),
        ),
        SampleTime.continuous(),
    )

    def prepare(self) -> None:
        super().prepare()
        p = self.params
        size = p["mass"] * p["gravity"] * p["length"]
        self._gravity = size if p["zero"] == "up" else -size

    def body(self) -> float:
        p = self.params
        return p["inertia"] + p["mass"] * p["length"] ** 2

    def _push(self, u: Signals, xc: np.ndarray) -> float:
        return super()._push(u, xc) + self._gravity * np.sin(xc[0])


class CartPendulum(Moving):
    """在水平軌道上移動的滑車，轉軸裝在滑車上的擺。連續狀態是滑車的位置與速度、擺角與角速度。

    水平方向 ``(M + m) a + m l (α cos θ − ω² sin θ) = F``，轉軸 ``J α + m l a cos θ = T ± m g l sin θ``。
    消去 α 後，滑車仍是牛頓第二運動定律，只是力與質量隨擺角改變，因此滑車的停住與起滑沿用 Moving。
    """

    effort = PortSpec("f", "力", unit="N")
    twist = PortSpec("t", "擺的力矩", unit="N*m")
    added = PortSpec(ADDED, "折算質量", unit="kg")
    friction = PortSpec(FRICTION, "外加的摩擦力", unit="N")
    rates = (
        PortSpec("acceleration", "加速度", unit="m/s**2"),
        PortSpec("angular_acceleration", "角加速度", unit="rad/s**2"),
    )
    amount = "mass"
    symbols = ("m", "Ff")
    start = ("initial_position", "initial_speed", "initial_angle", "initial_angular_speed")
    spec = BlockSpec(
        "labcontrol.mechanical.cart_pendulum",
        "滑車與單擺",
        CATEGORY,
        "水平移動的滑車帶著一支擺，兩者互相影響；可以表示吊車與倒單擺",
        (
            PortSpec("f1", "力 1", unit="N", feedthrough=False),
            PortSpec(ADDED, "折算質量", unit="kg", feedthrough=False, required=False, default=0.0),
        ),
        (
            PortSpec("v", "速度", unit="m/s"),
            PortSpec("x", "位置", unit="m"),
            PortSpec("w", "角速度", unit="rad/s"),
            PortSpec("angle", "擺角", unit="rad"),
        ),
        (
            _positive("mass", "滑車的質量", 0.5, "kg"),
            *_swinging("bob"),
            signs_param("力"),
            ParamSpec(
                "torques",
                "擺的力矩的正負號",
                "",
                ParamKind.TEXT,
                tunable=True,
                description="作用在擺上的力矩，每個一個符號，例如 +-；沒有時留空",
            ),
            ParamSpec("initial_position", "初始位置", 0.0, unit="m"),
            ParamSpec("initial_speed", "初始速度", 0.0, unit="m/s"),
            ParamSpec("initial_angle", "初始擺角", 0.0, unit="rad"),
            ParamSpec("initial_angular_speed", "初始角速度", 0.0, unit="rad/s"),
            acceleration_param("加速度"),
            viscous_param("N*s/m"),
            dry_param("static", "靜摩擦力", "N", "滑車開始移動所需的力；不可小於動摩擦力"),
            dry_param("kinetic", "動摩擦力", "N", "滑車移動時和速度無關的摩擦力"),
            ParamSpec(
                "pivot",
                "轉軸的黏滯係數",
                0.0,
                unit="N*m*s/rad",
                minimum=0.0,
                tunable=True,
                description="和擺的角速度成正比的摩擦力矩",
            ),
            outside_param("外加的摩擦力"),
        ),
        SampleTime.continuous(),
    )

    def prepare(self) -> None:
        super().prepare()
        p = self.params
        self._torques = read_symbols(self, "torques", "+-", minimum=0)
        self._forces = len(self._signs)
        self._count = self._forces + len(self._torques)
        self._moment = p["bob"] * p["length"]
        self._swing = p["inertia"] + self._moment * p["length"]
        size = self._moment * p["gravity"]
        self._gravity = size if p["zero"] == "up" else -size
        self._pivot = p["pivot"]

    def body(self) -> float:
        return self.params["mass"] + self.params["bob"]

    def define_inputs(self) -> tuple[PortSpec, ...]:
        ports = super().define_inputs()
        count = len(self.params["signs"])
        port, direct = self.twist, self.params["acceleration"]
        torques = (
            PortSpec(f"{port.name}{i}", f"{port.label} {i}", unit=port.unit, feedthrough=direct)
            for i in range(1, len(self.params["torques"]) + 1)
        )
        return *ports[:count], *torques, *ports[count:]

    def define_outputs(self) -> tuple[PortSpec, ...]:
        more = self.rates if self.params["acceleration"] else ()
        return *self.spec.outputs, *more

    def define_dependencies(self) -> Mapping[str, Sequence[str]] | None:
        if not self.params["acceleration"]:
            return None
        inputs = tuple(p.name for p in self.define_inputs())
        return {
            **{p.name: () for p in self.spec.outputs},
            **{p.name: inputs for p in self.rates},
        }

    def port_mark(self, port: str) -> str:
        turning = [p for p in self.input_ports if p.unit == self.twist.unit]
        if port in (p.name for p in turning):
            # 加上 T，才不會和滑車的力混淆。
            return "T" + mark(turning, self.params["torques"], port)
        return super().port_mark(port)

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        position, speed, angle, turning = xc
        found = speed, position, turning, angle
        if len(self.output_ports) == len(found):
            return found
        if u[-1] is None:
            return *found, None, None
        rate = self._accelerate(u, xc, xd[0])
        return *found, rate, self._turn(u, xc, rate)

    def derivatives(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        rate = self._accelerate(u, xc, xd[0])
        return np.array([xc[1], rate, xc[3], self._turn(u, xc, rate)])

    def reset(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        found = super().reset(t, u, xc, xd)
        if found is xc:
            return xc
        # 滑車的速度由軌道的摩擦力修正，擺對轉軸的角動量不因此改變。
        change = self._moment * np.cos(xc[2]) * (found[1] - xc[1]) / self._swing
        return np.array([*found, xc[2], xc[3] - change])

    def _turn(self, u: Signals, xc: np.ndarray, rate: float) -> np.float64:
        """滑車的加速度是 ``rate`` 時，擺的角加速度。"""
        _, _, angle, turning = xc
        total = self._gravity * np.sin(angle) - self._pivot * turning
        for sign, value in zip(self._torques, u[self._forces : self._count], strict=True):
            total = total + value if sign == "+" else total - value
        return np.float64((total - self._moment * np.cos(angle) * rate) / self._swing)

    def _total_amount(self, u: Signals, xc: np.ndarray) -> float:
        # 擺可以跟著轉動，因此推動滑車時感受到的質量比合計小，但不會小於滑車的質量。
        return super()._total_amount(u, xc) - (self._moment * np.cos(xc[2])) ** 2 / self._swing

    def _push(self, u: Signals, xc: np.ndarray) -> float:
        """滑車的加速度是 0 時，摩擦以外作用在滑車上的力，包含擺的反作用。"""
        _, _, angle, turning = xc
        total = turning**2 * np.sin(angle) - self._turn(u, xc, 0.0) * np.cos(angle)
        total = self._moment * total
        for sign, value in zip(self._signs, u[: self._forces], strict=True):
            total = total + value if sign == "+" else total - value
        return total


BLOCKS: tuple[type[Block], ...] = (Pendulum, CartPendulum)
