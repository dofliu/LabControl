"""機械元件：質量與慣量，以及連接它們的彈簧、阻尼與擋塊。

元件的正負號與連接方式見 docs/ARCHITECTURE.md「物理元件的介面」。質量與慣量是儲存運動的元件，
輸入力或力矩，輸出速度與位置；彈簧、阻尼與擋塊輸入兩端的位置或速度，輸出由 a 到 b 的力或力矩。
參數都是一般的物理量，預設值不是特定產品的規格。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import ClassVar

import numpy as np

from labcontrol.blocks.signs import mark, read_symbols
from labcontrol.core.block import Block, BlockState, InitContext, Signals
from labcontrol.core.signals import SignalError
from labcontrol.core.spec import (
    BlockSpec,
    ParameterError,
    ParamKind,
    ParamSpec,
    PortSpec,
    SampleTime,
)

_CATEGORY = "機械"
_ADDED = "added"
_FRICTION = "friction"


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


def _damping(unit: str) -> ParamSpec:
    return ParamSpec(
        "viscous",
        "黏滯係數",
        0.0,
        unit=unit,
        minimum=0.0,
        tunable=True,
        description="和速度成正比的摩擦",
    )


def _dry(name: str, label: str, unit: str, description: str = "") -> ParamSpec:
    return ParamSpec(
        name, label, 0.0, unit=unit, minimum=0.0, tunable=True, description=description
    )


def _outside(what: str) -> ParamSpec:
    return ParamSpec(
        "outside",
        f"{what}的輸入",
        False,
        ParamKind.BOOLEAN,
        description="多一個輸入，加上會改變的摩擦，例如傳動的損失與煞車；填大小，不分方向",
    )


_UNDECIDED = 2.0  # 還沒有判斷停住或滑動，例如剛開始


class _Moving(Block):
    """牛頓第二運動定律與摩擦。連續狀態依序是位置與速度。

    速度與位置只由狀態決定，因此回授接到這裡不會形成代數迴路；只有選用的加速度有直接饋通。

    摩擦力在速度反向時跳變，求解器無法跨過，因此以一個離散狀態記住滑動的方向（1、-1），0 是停住，
    在一個時間步內固定，由零交越停在切換的時刻。停住時加速度是 0，不是很小的滑動速度。
    """

    outputs_are_readings = True
    effort: ClassVar[PortSpec]  # 力或力矩的埠，依正負號的個數編號
    added: ClassVar[PortSpec]
    friction: ClassVar[PortSpec]  # 選用的外加摩擦
    rate: ClassVar[PortSpec]  # 加速度的埠
    amount: ClassVar[str]  # 質量或轉動慣量的參數名稱
    symbols: ClassVar[tuple[str, str]]  # 折算與外加摩擦的輸入在方塊圖上的符號
    start: ClassVar[tuple[str, str]]  # 初始位置與初始速度的參數名稱

    def prepare(self) -> None:
        self._signs = read_symbols(self, "signs", "+-", minimum=0)
        self._amount = self.params[self.amount]
        self._weight = self.weight()
        self._viscous = self.params["viscous"]
        self._static, self._kinetic = self.dry_friction()
        self._count = len(self._signs)
        self._outside = self.params["outside"]
        # 外加的摩擦可能隨時由 0 增加，因此有這個輸入時一律當成有乾摩擦。
        self._dry = self._outside or self._static > 0
        if self.params["static"] < self.params["kinetic"]:
            static, kinetic = (
                next(p.label for p in self.spec.params if p.name == name)
                for name in ("static", "kinetic")
            )
            raise ParameterError(
                f"參數「{static}」{self.params['static']:g} 小於「{kinetic}」"
                f"{self.params['kinetic']:g}",
                fix=f"讓{static}大於或等於{kinetic}；只知道一個數值時，兩個填相同的值",
                block=self.name,
            )

    def dry_friction(self) -> tuple[float, float]:
        """不隨速度改變的摩擦：停住時的上限，以及滑動時的大小。"""
        return self.params["static"], self.params["kinetic"]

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
        added, friction = self.added, self.friction
        reflected = PortSpec(
            added.name,
            added.label,
            unit=added.unit,
            feedthrough=direct,
            required=False,
            default=0.0,
        )
        if not self.params["outside"]:
            return *efforts, reflected
        outside = PortSpec(friction.name, friction.label, unit=friction.unit, feedthrough=direct)
        return *efforts, reflected, outside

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
        # 完整的名稱太長，會擠掉方塊中央的文字。
        for found, symbol in zip((self.added, self.friction), self.symbols, strict=True):
            if port == found.name:
                return symbol
        return mark(self.input_ports, self.params["signs"], port)

    def initialize(self, context: InitContext) -> BlockState:
        return BlockState(
            np.array([self.params[name] for name in self.start]), np.array([_UNDECIDED])
        )

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        position, speed = xc
        if len(self.output_ports) == 2:
            return speed, position
        # 計算速度與位置時，輸入可能還沒有算出來。
        return speed, position, None if u[-1] is None else self._accelerate(u, speed, xd[0])

    def derivatives(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        return np.array([xc[1], self._accelerate(u, xc[1], xd[0])])

    def update(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        motion = self._next_motion(u, xc, xd[0]) if self._dry else _UNDECIDED
        return xd if motion == xd[0] else np.array([motion])

    def reset(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        """速度剛越過 0 時，改由 0 開始：停住，或往另一個方向滑動。

        定步長最多晚一步才發現，因此扣除越過 0 之後多算的位移，反向時速度也依新的摩擦方向修正。
        """
        (position, speed), motion = xc, xd[0]
        if not self._dry or motion == _UNDECIDED or speed * motion >= 0:
            return xc
        after = self._next_motion(u, xc, motion)
        before = self._accelerate(u, speed, motion)
        ratio = 0.0
        if after == -motion and before * motion < 0:
            # 兩個加速度的方向相同，摩擦由加速變成阻擋，因此比例在 0 與 1 之間。
            ratio = min(max(self._accelerate(u, speed, after) / before, 0.0), 1.0)
        # 力剛好在這時跳變時，現在的加速度可能很小，不能用來推算經過的時間；以摩擦的減速度為下限。
        rate = max(abs(before), self._friction(u)[1] / self._total_amount(u))
        excess = speed * abs(speed) / (2 * rate) * (1 - ratio) if rate else 0.0
        return np.array([position - excess, speed * ratio])

    def zero_crossings(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        if not self._dry:
            return np.zeros(0)
        motion = xd[0]
        # 正負號使停住時是正、滑動時是負，切換後就在正確的一側，不會多停一次。
        value = -motion * xc[1] if motion else self._friction(u)[0] - abs(self._push(u))
        return np.array([value], dtype=float)

    def _next_motion(self, u: Signals, xc: np.ndarray, motion: float) -> float:
        speed = xc[1]
        if speed and (motion == _UNDECIDED or speed * motion > 0):
            return math.copysign(1.0, speed)
        push, static = self._push(u), self._friction(u)[0]
        if not push and not static:
            return _UNDECIDED  # 沒有力也沒有摩擦：接著往哪個方向動，由之後的力決定
        return math.copysign(1.0, push) if abs(push) >= static else 0.0

    def _friction(self, u: Signals) -> tuple[float, float]:
        """包含外加摩擦的靜摩擦上限與動摩擦。"""
        if not self._outside:
            return self._static, self._kinetic
        outside = u[-1]
        if outside < 0:
            raise SignalError(
                f"{self.friction.label}是 {outside:g} {self.friction.unit}，不可小於 0",
                fix="填摩擦的大小，不分方向；接上傳動元件的摩擦輸出，或先取絕對值",
                block=self.name,
                port=self.friction.name,
            )
        return self._static + outside, self._kinetic + outside

    def _total_amount(self, u: Signals) -> float:
        added = u[self._count]
        if added < 0:
            raise SignalError(
                f"{self.added.label}是 {added:g} {self.added.unit}，不可小於 0",
                fix="接上傳動元件的折算輸出，或移除這條連線",
                block=self.name,
                port=self.added.name,
            )
        return self._amount + added

    def _push(self, u: Signals) -> float:
        """摩擦以外的力，包含重力。"""
        total = self._weight
        for sign, value in zip(self._signs, u[: self._count], strict=True):
            total = total + value if sign == "+" else total - value
        return total

    def _accelerate(self, u: Signals, speed: float, motion: float) -> np.float64:
        amount, total = self._total_amount(u), self._push(u)
        if self._dry:
            if motion == _UNDECIDED:
                motion = self._next_motion(u, (0.0, speed), motion)
            if not motion:
                held = total + self._friction(u)[0]
                return np.float64(held - held)  # 0；力不是有限值時是 NaN，才會停止並說明
            total = total - motion * self._friction(u)[1]
        if self._viscous:
            total = total - self._viscous * speed
        return np.float64(total / amount)


class Mass(_Moving):
    """沿著一條直線移動的質量，可以在斜面上或垂直移動。"""

    effort = PortSpec("f", "力", unit="N")
    added = PortSpec(_ADDED, "折算質量", unit="kg")
    friction = PortSpec(_FRICTION, "外加的摩擦力", unit="N")
    rate = PortSpec("acceleration", "加速度", unit="m/s**2")
    amount = "mass"
    symbols = ("m", "Ff")
    start = ("initial_position", "initial_speed")
    spec = BlockSpec(
        "labcontrol.mechanical.mass",
        "質量",
        _CATEGORY,
        "由力計算直線運動的速度與位置，可以包含重力與摩擦",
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
                description="水平而且沒有摩擦係數時，沒有影響",
            ),
            ParamSpec("initial_position", "初始位置", 0.0, unit="m"),
            ParamSpec("initial_speed", "初始速度", 0.0, unit="m/s"),
            _acceleration("加速度"),
            _damping("N*s/m"),
            _dry("static", "靜摩擦係數", "1", "開始滑動所需的力除以正向力；不可小於動摩擦係數"),
            _dry("kinetic", "動摩擦係數", "1", "滑動時的摩擦力除以正向力"),
            _dry("preload", "固定的摩擦力", "N", "和重量無關的摩擦，例如滑軌的預壓與油封"),
            _outside("外加的摩擦力"),
        ),
        SampleTime.continuous(),
    )

    def weight(self) -> float:
        p = self.params
        # 折算質量來自轉動的零件，不受重力影響。
        return -p["mass"] * p["gravity"] * math.sin(p["incline"])

    def dry_friction(self) -> tuple[float, float]:
        p = self.params
        normal = p["mass"] * p["gravity"] * math.cos(p["incline"])
        return p["static"] * normal + p["preload"], p["kinetic"] * normal + p["preload"]


class Inertia(_Moving):
    """繞固定軸轉動的慣量。"""

    effort = PortSpec("t", "力矩", unit="N*m")
    added = PortSpec(_ADDED, "折算慣量", unit="kg*m**2")
    friction = PortSpec(_FRICTION, "外加的摩擦力矩", unit="N*m")
    rate = PortSpec("acceleration", "角加速度", unit="rad/s**2")
    amount = "inertia"
    symbols = ("J", "Tf")
    start = ("initial_angle", "initial_speed")
    spec = BlockSpec(
        "labcontrol.mechanical.inertia",
        "慣量",
        _CATEGORY,
        "由力矩計算轉動的角速度與角度，可以包含摩擦",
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
            _damping("N*m*s/rad"),
            _dry("static", "靜摩擦力矩", "N*m", "開始轉動所需的力矩；不可小於動摩擦力矩"),
            _dry("kinetic", "動摩擦力矩", "N*m", "轉動時和轉速無關的摩擦力矩"),
            _outside("外加的摩擦力矩"),
        ),
        SampleTime.continuous(),
    )


class _Link(Block):
    """連接元件，沒有狀態。輸出由 a 到 b 的力或力矩：作用在 b 上，a 受到大小相同的反作用。"""

    def port_mark(self, port: str) -> str:
        return port if port in _ENDS else ""


_ENDS = ("a", "b", "va", "vb")


def _end(name: str, what: str, unit: str, *, required: bool = True) -> PortSpec:
    return PortSpec(
        name,
        f"{name[-1]} 的{what}",
        unit=unit,
        required=required,
        default=None if required else 0.0,
    )


def _coefficient(
    name: str, label: str, default: float, unit: str, description: str = "", *, zero: bool = True
) -> ParamSpec:
    return ParamSpec(
        name,
        label,
        default,
        unit=unit,
        minimum=0.0,
        exclusive_minimum=not zero,
        tunable=True,
        description=description,
    )


_FORCE = PortSpec("f", "力", unit="N")
_TORQUE = PortSpec("t", "力矩", unit="N*m")


def _link_spec(
    name: str,
    label: str,
    description: str,
    inputs: tuple[PortSpec, ...],
    output: PortSpec,
    *params: ParamSpec,
) -> BlockSpec:
    return BlockSpec(
        f"labcontrol.mechanical.{name}",
        label,
        _CATEGORY,
        description,
        inputs,
        (output,),
        params,
    )


class _Spring(_Link):
    """線性彈簧。"""

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        p = self.params
        return (np.float64(p["stiffness"] * (u[0] - u[1] - p["rest"])),)


class Spring(_Spring):
    spec = _link_spec(
        "spring",
        "彈簧",
        "由兩端的位置差計算彈簧力；b 不接時固定在原點",
        (_end("a", "位置", "m"), _end("b", "位置", "m", required=False)),
        _FORCE,
        _coefficient("stiffness", "彈簧常數", 100.0, "N/m"),
        ParamSpec(
            "rest",
            "不受力的位置差",
            0.0,
            unit="m",
            tunable=True,
            description="彈簧沒有力時，a 的位置減去 b 的位置",
        ),
    )


class TorsionSpring(_Spring):
    spec = _link_spec(
        "torsion_spring",
        "扭轉彈簧",
        "由兩端的角度差計算力矩，也可以表示有彈性的軸；b 不接時固定在角度 0",
        (_end("a", "角度", "rad"), _end("b", "角度", "rad", required=False)),
        _TORQUE,
        _coefficient("stiffness", "扭轉剛度", 10.0, "N*m/rad"),
        ParamSpec(
            "rest",
            "不受力的角度差",
            0.0,
            unit="rad",
            tunable=True,
            description="彈簧沒有力矩時，a 的角度減去 b 的角度",
        ),
    )


class _Damper(_Link):
    """和速度差成正比的阻尼。"""

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        return (np.float64(self.params["damping"] * (u[0] - u[1])),)


class Damper(_Damper):
    spec = _link_spec(
        "damper",
        "阻尼",
        "由兩端的速度差計算阻尼力；b 不接時固定不動",
        (_end("a", "速度", "m/s"), _end("b", "速度", "m/s", required=False)),
        _FORCE,
        _coefficient("damping", "阻尼係數", 1.0, "N*s/m"),
    )


class RotaryDamper(_Damper):
    spec = _link_spec(
        "rotary_damper",
        "旋轉阻尼",
        "由兩端的角速度差計算阻尼力矩；b 不接時固定不動",
        (_end("a", "角速度", "rad/s"), _end("b", "角速度", "rad/s", required=False)),
        _TORQUE,
        _coefficient("damping", "旋轉阻尼係數", 0.1, "N*m*s/rad"),
    )


def _stop_params(unit: str, stiffness: ParamSpec, damping: ParamSpec) -> tuple[ParamSpec, ...]:
    return (
        ParamSpec(
            "limit",
            "擋塊",
            "both",
            ParamKind.CHOICE,
            choices={"both": "上下限都有", "upper": "只有上限", "lower": "只有下限"},
        ),
        ParamSpec("lower", "下限", -1.0, unit=unit, tunable=True, description="有下限時使用"),
        ParamSpec("upper", "上限", 1.0, unit=unit, tunable=True, description="有上限時使用"),
        stiffness,
        damping,
        ParamSpec(
            "between",
            "接在兩個元件之間",
            False,
            ParamKind.BOOLEAN,
            description="開啟後多出 b 的輸入，上下限是 a 減去 b；關閉時擋塊固定不動",
        ),
    )


class _Stop(_Link):
    """超出上下限時才有力的彈簧與阻尼。

    擋塊只能推，不能拉：離開得比擋塊回彈還快時，力是 0。因此擋塊只會減少能量。

    離散狀態依序是每個擋塊是否接觸，以及是否固定。接觸的瞬間阻尼力由 0 跳到有值，求解器無法跨過
    這種不連續（radau 會找不到解），因此和遲滯模組相同：以連續方式執行時，接觸與否在一個時間步內
    固定，由零交越停在接觸的時刻再切換。
    """

    def prepare(self) -> None:
        p = self.params
        # 每個擋塊是（方向，位置）；方向 1 是上限，-1 是下限。
        self._sides = [
            (sign, p[name])
            for sign, name in ((1, "upper"), (-1, "lower"))
            if p["limit"] in (name, "both")
        ]
        if p["limit"] == "both" and p["lower"] > p["upper"]:
            raise ParameterError(
                f"參數「下限」{p['lower']:g} 大於「上限」{p['upper']:g}",
                fix="讓下限小於或等於上限",
                block=self.name,
            )
        self._stiffness, self._damping = p["stiffness"], p["damping"]

    def define_inputs(self) -> tuple[PortSpec, ...]:
        a, va = self.spec.inputs
        if not self.params["between"]:
            return a, va
        # 兩端都必須連接：漏接 b 的速度時，阻尼的方向會錯，擋塊可能增加能量。
        what, rate = (port.label.removeprefix("a 的") for port in (a, va))
        return a, _end("b", what, a.unit), va, _end("vb", rate, va.unit)

    def initialize(self, context: InitContext) -> BlockState:
        self._held = float(context.period is None)
        # 時刻 0 還沒有固定，因此開始時若已壓在擋塊上，一開始就有力。
        return BlockState(discrete=np.zeros(len(self._sides) + 1))

    def _pushes(self, u: Signals) -> list[tuple[float, float]]:
        """每個擋塊的（壓入的深度，彈簧與阻尼合起來的推力）。"""
        gap, speed = (u[0] - u[1], u[2] - u[3]) if len(u) == 4 else u
        found = []
        for sign, place in self._sides:
            depth = sign * (gap - place)
            found.append((depth, self._stiffness * depth + self._damping * sign * speed))
        return found

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        total = 0.0
        for i, (depth, push) in enumerate(self._pushes(u)):
            if xd[i] if xd[-1] else depth >= 0:
                total += self._sides[i][0] * max(push, 0.0)
        return (np.float64(total),)

    def update(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        # 包含 0：靜止放在擋塊上的物體，接著壓入時就要有力。
        state = np.array([*(depth >= 0 for depth, _ in self._pushes(u)), self._held], float)
        return xd if np.array_equal(state, xd) else state

    def zero_crossings(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        # 推力降到 0 時沒有跳變，不必停下。
        return np.array([depth for depth, _ in self._pushes(u)])


class Stop(_Stop):
    spec = _link_spec(
        "stop",
        "行程擋塊",
        "位置超出上下限時，以彈簧與阻尼推回；可以表示行程終點、地面與間隙",
        (_end("a", "位置", "m"), _end("va", "速度", "m/s")),
        _FORCE,
        *_stop_params(
            "m",
            _coefficient("stiffness", "接觸剛度", 1e4, "N/m", zero=False),
            _coefficient("damping", "接觸阻尼", 10.0, "N*s/m", "愈大時反彈愈小"),
        ),
    )


class AngleStop(_Stop):
    spec = _link_spec(
        "angle_stop",
        "角度擋塊",
        "角度超出上下限時，以彈簧與阻尼推回；可以表示轉動的極限與齒隙",
        (_end("a", "角度", "rad"), _end("va", "角速度", "rad/s")),
        _TORQUE,
        *_stop_params(
            "rad",
            _coefficient("stiffness", "接觸剛度", 1e3, "N*m/rad", zero=False),
            _coefficient("damping", "接觸阻尼", 1.0, "N*m*s/rad", "愈大時反彈愈小"),
        ),
    )


BLOCKS: tuple[type[Block], ...] = (
    Mass,
    Inertia,
    Spring,
    TorsionSpring,
    Damper,
    RotaryDamper,
    Stop,
    AngleStop,
)
