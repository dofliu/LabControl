"""馬達。輸入端電壓（或步數命令）以及負載力矩，輸出轉速與角度。

馬達本身就是一個慣量：力矩、折算慣量、摩擦與停住的判斷沿用 motion.py，因此傳動與負載的接法
和「慣量」相同。參數的預設值不是特定產品的規格。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import ClassVar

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
from labcontrol.core.block import Block, BlockState, InitContext, Signals
from labcontrol.core.signals import SignalError, SignalKind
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


class _Motor(Moving):
    """各種馬達共用的埠。"""

    effort = PortSpec("t", "力矩", unit="N*m")
    added = PortSpec(ADDED, "折算慣量", unit="kg*m**2")
    friction = PortSpec(FRICTION, "外加的摩擦力矩", unit="N*m")
    rate = PortSpec("acceleration", "角加速度", unit="rad/s**2")
    amount = "inertia"
    symbols = ("J", "Tf")

    def port_mark(self, port: str) -> str:
        torques = [p for p in self.input_ports if p.name.startswith(self.effort.name)]
        if port in (p.name for p in torques):
            return "T" + mark(torques, self.params["signs"], port)  # 和電壓、步數區分
        return {self.added.name: "J", self.friction.name: "Tf"}.get(port, "")


class _Winding(_Motor):
    """線圈接受端電壓的馬達。連續狀態依序是角度、角速度與各個電流。

    電壓放在最前面的 ``voltages`` 個輸入，其餘的輸入和 Moving 相同，因此呼叫 Moving 的方法時去掉電壓。
    """

    voltages: ClassVar[int]
    heat = PortSpec("power", "發熱功率", unit="W")

    def torque(self, xc: np.ndarray) -> float:
        """由電流產生的力矩。"""
        raise NotImplementedError

    def heating(self, xc: np.ndarray) -> float:
        """線圈的發熱功率。"""
        raise NotImplementedError

    def current_rates(self, u: Signals, xc: np.ndarray) -> tuple[float, ...]:
        """各個電流的變化率。"""
        raise NotImplementedError

    def define_inputs(self) -> tuple[PortSpec, ...]:
        return *self.spec.inputs[: self.voltages], *super().define_inputs()

    def define_outputs(self) -> tuple[PortSpec, ...]:
        heat = (self.heat,) if self.params["heat"] else ()
        return *super().define_outputs(), *heat

    def define_dependencies(self) -> Mapping[str, Sequence[str]] | None:
        if not self.params["acceleration"]:
            return None
        # 電壓只改變電流的變化率，不影響同一時刻的加速度。
        torques = tuple(p.name for p in super().define_inputs())
        return {p.name: torques if p.name == self.rate.name else () for p in self.define_outputs()}

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        found = [xc[1], xc[0], *xc[2:]]
        if self.params["acceleration"]:
            # 計算其他輸出時，力矩可能還沒有算出來。
            ready = u[-1] is not None
            found.append(self._accelerate(u[self.voltages :], xc, xd[0]) if ready else None)
        if self.params["heat"]:
            found.append(np.float64(self.heating(xc)))
        return tuple(found)

    def derivatives(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        rate = self._accelerate(u[self.voltages :], xc, xd[0])
        return np.array([xc[1], rate, *self.current_rates(u, xc)])

    def update(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        return super().update(t, u[self.voltages :], xc, xd)

    def reset(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        found = super().reset(t, u[self.voltages :], xc, xd)
        return xc if found is xc else np.array([*found, *xc[2:]])

    def zero_crossings(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        return super().zero_crossings(t, u[self.voltages :], xc, xd)

    def _push(self, u: Signals, xc: np.ndarray) -> float:
        return super()._push(u, xc) + self.torque(xc)


class DCMotor(_Winding):
    """永磁直流馬達。連續狀態依序是角度、角速度與電流。

    ``L di/dt = v − R i − K ω``，``(J + 折算慣量) dω/dt = K i ± 力矩 − 摩擦``。
    """

    voltages = 1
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

    def port_mark(self, port: str) -> str:
        return "V" if port == "v" else super().port_mark(port)

    def torque(self, xc: np.ndarray) -> float:
        return self._constant * xc[2]

    def heating(self, xc: np.ndarray) -> float:
        return self._resistance * xc[2] * xc[2]

    def current_rates(self, u: Signals, xc: np.ndarray) -> tuple[float, ...]:
        _, speed, current = xc
        voltage = u[0] - self._resistance * current - self._constant * speed
        return (voltage / self._inductance,)


# 命令超過兩個微步的中點這麼多才換到下一個微步，切換後零交越函數就在正確的一側，不會來回停下。
_MIDPOINT = 0.5 + 1e-9
_MICROSTEPS = ParamSpec(
    "microsteps",
    "每步的微步數",
    1,
    ParamKind.INTEGER,
    minimum=1,
    maximum=1024,
    description="驅動器把一個整步分成幾份；1 是整步，2 是半步",
)
_STEP_ANGLE = ParamSpec(
    "step_angle",
    "步距角",
    math.pi / 100,
    unit="rad",
    minimum=0.0,
    exclusive_minimum=True,
    description="一個整步的角度，例如 1.8 deg；不是微步的角度",
)


def _nearest_microstep(wanted: float, count: float) -> float:
    """命令最接近的微步數；在兩個微步的中點時不變。"""
    return count if abs(wanted - count) < _MIDPOINT else np.round(wanted)


def _checked_ratio(block: Block, ratio: float) -> float:
    if ratio < 0:
        raise SignalError(
            f"電流比例是 {ratio:g}，不可小於 0",
            fix="填驅動器的電流和額定電流的比例，0 是沒有通電；要反轉時改變步數命令的方向",
            block=block.name,
            port="current",
        )
    return ratio


class Stepper(_Motor):
    """兩相步進馬達，由電流固定的驅動器推動。連續狀態依序是角度與角速度。

    ``力矩 = 保持力矩 × 電流比例 × sin(π/2 × (命令 − 角度 / 步距角))``，命令與角度以整步計算，
    因此每 4 個整步重複一次：落後超過 2 步就被拉往另一個平衡位置，這就是失步。

    離散狀態是滑動的方向（見 Moving）與驅動器目前的微步數，在一個時間步內固定。
    步數命令與電流比例放在最前面的兩個輸入，呼叫 Moving 的方法時去掉；磁場的力矩由 ``_state``
    先算好，放在位置與速度之後。
    """

    pull = PortSpec("torque", "磁場的力矩", unit="N*m")
    start = ("initial_angle", "initial_speed")
    spec = BlockSpec(
        "labcontrol.motors.stepper",
        "步進馬達",
        CATEGORY,
        "由步數命令與負載力矩計算兩相步進馬達的轉速與角度，負載太大或加速太快時會失步",
        (
            PortSpec("steps", "步數命令", unit="1", feedthrough=False),
            PortSpec(
                "current", "電流比例", unit="1", feedthrough=False, required=False, default=1.0
            ),
            PortSpec("t1", "力矩 1", unit="N*m", feedthrough=False),
            PortSpec(
                ADDED, "折算慣量", unit="kg*m**2", feedthrough=False, required=False, default=0.0
            ),
        ),
        (
            PortSpec("w", "角速度", unit="rad/s"),
            PortSpec("angle", "角度", unit="rad"),
            PortSpec("lost", "失步數", unit="1"),
        ),
        (
            _STEP_ANGLE,
            _MICROSTEPS,
            _positive("holding", "保持力矩", 0.4, "N*m", "額定電流下，靜止時能承受的最大力矩"),
            _positive("inertia", "轉子慣量", 5.4e-6, "kg*m**2"),
            signs_param("力矩", "-"),
            ParamSpec("initial_angle", "初始角度", 0.0, unit="rad"),
            ParamSpec("initial_speed", "初始角速度", 0.0, unit="rad/s"),
            acceleration_param("角加速度"),
            replace(
                viscous_param("N*m*s/rad"),
                default=1e-3,
                description="和轉速成正比的摩擦；填 0 時每一步的振盪不會衰減",
            ),
            dry_param("static", "靜摩擦力矩", "N*m", "開始轉動所需的力矩；不可小於動摩擦力矩"),
            dry_param("kinetic", "動摩擦力矩", "N*m", "轉動時和轉速無關的摩擦力矩"),
            outside_param("外加的摩擦力矩"),
            ParamSpec(
                "torque",
                "輸出磁場的力矩",
                False,
                ParamKind.BOOLEAN,
                description="開啟後多一個輸出，和保持力矩比較可以知道離失步還有多少",
            ),
        ),
        SampleTime.continuous(),
    )

    def prepare(self) -> None:
        super().prepare()
        p = self.params
        self._step, self._micro, self._holding = (p["step_angle"], p["microsteps"], p["holding"])

    def define_inputs(self) -> tuple[PortSpec, ...]:
        command, current = self.spec.inputs[:2]
        if self.params["acceleration"] or self.params["torque"]:
            current = replace(current, feedthrough=True)
        return command, current, *super().define_inputs()

    def define_outputs(self) -> tuple[PortSpec, ...]:
        pull = (self.pull,) if self.params["torque"] else ()
        return *super().define_outputs(), *pull

    def define_dependencies(self) -> Mapping[str, Sequence[str]] | None:
        if not self.params["acceleration"] and not self.params["torque"]:
            return None
        # 命令在下一個時間步才改變磁場，不影響同一時刻的輸出。
        torques = tuple(p.name for p in super().define_inputs())
        used = {self.rate.name: ("current", *torques), self.pull.name: ("current",)}
        return {p.name: used.get(p.name, ()) for p in self.define_outputs()}

    def port_mark(self, port: str) -> str:
        marks = {self.pull.name: "T", "steps": "步", "current": "I", "lost": "失步"}
        return marks.get(port) or super().port_mark(port)

    def initialize(self, context: InitContext) -> BlockState:
        state = super().initialize(context)
        # 驅動器由最接近轉子的微步開始，第一次 update 才讀取命令。
        count = np.round(state.continuous[0] / self._step * self._micro)
        return BlockState(state.continuous, np.array([*state.discrete, count]))

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        angle, speed = xc
        # 每 4 個整步是一個週期；離轉子最近的平衡位置和命令差幾個週期。
        lag = xd[1] / self._micro - angle / self._step
        found = [speed, angle, np.float64(4 * np.round(lag / 4))]
        # 計算其他輸出時，電流比例與力矩可能還沒有算出來。
        if self.params["acceleration"]:
            ready = u[1] is not None and u[-1] is not None
            found.append(
                self._accelerate(u[2:], self._state(u, xc, xd[1]), xd[0]) if ready else None
            )
        if self.params["torque"]:
            found.append(None if u[1] is None else self._state(u, xc, xd[1])[2])
        return tuple(found)

    def derivatives(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        return super().derivatives(t, u[2:], self._state(u, xc, xd[1]), xd)

    def update(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        count = self._commanded(u, xd[1])
        motion = super().update(t, u[2:], self._state(u, xc, count), xd[:1])
        return np.array([motion[0], count])

    def reset(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        # 和 update 使用相同的磁場，兩者對停住與滑動的判斷才會一致。
        state = self._state(u, xc, self._commanded(u, xd[1]))
        found = super().reset(t, u[2:], state, xd)
        return xc if found is state else found

    def zero_crossings(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        middle = _MIDPOINT - abs(u[0] * self._micro - xd[1])
        return np.array([middle, *super().zero_crossings(t, u[2:], self._state(u, xc, xd[1]), xd)])

    def _commanded(self, u: Signals, count: float) -> float:
        return _nearest_microstep(u[0] * self._micro, count)

    def _state(self, u: Signals, xc: np.ndarray, count: float) -> np.ndarray:
        """位置、速度，以及磁場的力矩。"""
        ratio = _checked_ratio(self, u[1])
        lag = count / self._micro - xc[0] / self._step
        return np.array([*xc, self._holding * ratio * np.sin(math.pi / 2 * lag)])

    def _push(self, u: Signals, xc: np.ndarray) -> float:
        return super()._push(u, xc) + xc[2]


class _TwoWindings(_Winding):
    """兩個電壓與兩個電流的馬達，可以輸出電磁力矩。"""

    voltages = 2
    pull = PortSpec("torque", "電磁力矩", unit="N*m")

    def define_outputs(self) -> tuple[PortSpec, ...]:
        pull = (self.pull,) if self.params["torque"] else ()
        return *super().define_outputs(), *pull

    def port_mark(self, port: str) -> str:
        return "T" if port == self.pull.name else super().port_mark(port)

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        found = super().outputs(t, u, xc, xd)
        return (*found, np.float64(self.torque(xc))) if self.params["torque"] else found


class StepperWinding(_TwoWindings):
    """由兩相端電壓推動的步進馬達。連續狀態依序是角度、角速度、A 相電流與 B 相電流。

    ``N = π/2 / 步距角``，``θe = N × 角度``，角度 0 是只有 A 相通正電流時的平衡位置：

    ``L dia/dt = va − R ia + K ω sin θe``，``L dib/dt = vb − R ib − K ω cos θe``，
    ``力矩 = K (ib cos θe − ia sin θe)``。
    """

    start = ("initial_angle", "initial_speed", "initial_ia", "initial_ib")
    spec = BlockSpec(
        "labcontrol.motors.stepper_winding",
        "步進馬達（線圈）",
        CATEGORY,
        "由兩相線圈的電壓與負載力矩計算步進馬達的轉速、角度與電流，力矩會隨轉速下降",
        (
            PortSpec("va", "A 相電壓", unit="V", feedthrough=False),
            PortSpec("vb", "B 相電壓", unit="V", feedthrough=False),
            PortSpec("t1", "力矩 1", unit="N*m", feedthrough=False),
            PortSpec(
                ADDED, "折算慣量", unit="kg*m**2", feedthrough=False, required=False, default=0.0
            ),
        ),
        (
            PortSpec("w", "角速度", unit="rad/s"),
            PortSpec("angle", "角度", unit="rad"),
            PortSpec("ia", "A 相電流", unit="A"),
            PortSpec("ib", "B 相電流", unit="A"),
        ),
        (
            _STEP_ANGLE,
            _positive("resistance", "相電阻", 1.5, "ohm", "一相線圈的電阻，加上導線與驅動器的開關"),
            _positive("inductance", "相電感", 3e-3, "H", "一相線圈的電感"),
            _positive(
                "constant",
                "馬達常數",
                0.2,
                "N*m/A",
                "只有一相通電時，每安培的保持力矩；兩相都通額定電流的保持力矩要除以 √2",
            ),
            _positive("inertia", "轉子慣量", 5.4e-6, "kg*m**2"),
            signs_param("力矩", "-"),
            ParamSpec("initial_angle", "初始角度", 0.0, unit="rad"),
            ParamSpec("initial_speed", "初始角速度", 0.0, unit="rad/s"),
            ParamSpec("initial_ia", "初始 A 相電流", 0.0, unit="A"),
            ParamSpec("initial_ib", "初始 B 相電流", 0.0, unit="A"),
            acceleration_param("角加速度"),
            replace(
                viscous_param("N*m*s/rad"),
                default=1e-4,
                description="和轉速成正比的摩擦；太小時振盪不易衰減",
            ),
            dry_param("static", "靜摩擦力矩", "N*m", "開始轉動所需的力矩；不可小於動摩擦力矩"),
            dry_param("kinetic", "動摩擦力矩", "N*m", "轉動時和轉速無關的摩擦力矩"),
            outside_param("外加的摩擦力矩"),
            ParamSpec(
                "heat",
                "輸出發熱功率",
                False,
                ParamKind.BOOLEAN,
                description="開啟後多一個輸出，是兩相電阻轉成熱的功率，不含摩擦與鐵損",
            ),
            ParamSpec(
                "torque",
                "輸出電磁力矩",
                False,
                ParamKind.BOOLEAN,
                description="開啟後多一個輸出，是電流產生的力矩，還沒有扣除摩擦",
            ),
        ),
        SampleTime.continuous(),
    )

    def prepare(self) -> None:
        super().prepare()
        p = self.params
        self._resistance, self._inductance = p["resistance"], p["inductance"]
        self._constant, self._teeth = p["constant"], math.pi / 2 / p["step_angle"]

    def port_mark(self, port: str) -> str:
        marks = {"va": "Va", "vb": "Vb", "ia": "ia", "ib": "ib"}
        return marks.get(port) or super().port_mark(port)

    def torque(self, xc: np.ndarray) -> float:
        electrical = self._teeth * xc[0]
        return self._constant * (xc[3] * np.cos(electrical) - xc[2] * np.sin(electrical))

    def heating(self, xc: np.ndarray) -> float:
        return self._resistance * (xc[2] * xc[2] + xc[3] * xc[3])

    def current_rates(self, u: Signals, xc: np.ndarray) -> tuple[float, ...]:
        angle, speed, a, b = xc
        electrical, induced = self._teeth * angle, self._constant * speed
        va = u[0] - self._resistance * a + induced * np.sin(electrical)
        vb = u[1] - self._resistance * b - induced * np.cos(electrical)
        return va / self._inductance, vb / self._inductance


class StepperDriver(Block):
    """微步驅動器的平均值模型：兩相的目標電流是餘弦與正弦，輸出電壓不超過電源電壓。

    ``電壓 = 電阻 × 目標 + 增益 × (目標 − 電流)``，再限制在正負電源電壓之間。電源的功率等於
    輸出到兩相的功率。離散狀態是目前的微步數，在一個時間步內固定（和 Stepper 相同）。
    """

    outputs_are_readings = True
    spec = BlockSpec(
        "labcontrol.motors.stepper_driver",
        "步進馬達驅動器",
        CATEGORY,
        "由步數命令控制兩相線圈的電流，輸出電壓受電源電壓限制；使用平均值，沒有切換的漣波",
        (
            PortSpec("steps", "步數命令", unit="1", feedthrough=False),
            PortSpec("current", "電流比例", unit="1", required=False, default=1.0),
            PortSpec("supply", "電源電壓", unit="V"),
            PortSpec("ia", "A 相電流", unit="A"),
            PortSpec("ib", "B 相電流", unit="A"),
        ),
        (
            PortSpec("va", "A 相電壓", unit="V"),
            PortSpec("vb", "B 相電壓", unit="V"),
            PortSpec("i_supply", "電源電流", unit="A"),
            PortSpec("limited", "電壓受限", SignalKind.BOOLEAN),
        ),
        (
            _MICROSTEPS,
            _positive("peak", "電流峰值", 2.0, "A", "微步弦波的峰值，是有效值的 √2 倍"),
            _positive("gain", "電流控制增益", 100.0, "V/A", "愈大電流跟隨得愈快，步長也要愈小"),
            ParamSpec(
                "resistance",
                "補償的電阻",
                1.5,
                unit="ohm",
                minimum=0.0,
                tunable=True,
                description="和馬達的相電阻相同時，靜止的電流剛好等於目標",
            ),
        ),
        SampleTime.continuous(),
    )

    def prepare(self) -> None:
        p = self.params
        self._micro, self._peak = p["microsteps"], p["peak"]
        self._gain, self._resistance = p["gain"], p["resistance"]

    def port_mark(self, port: str) -> str:
        marks = {"steps": "步", "current": "I", "supply": "Vs", "va": "Va", "vb": "Vb"}
        return {**marks, "i_supply": "Is", "limited": "受限"}.get(port, port)

    def initialize(self, context: InitContext) -> BlockState:
        # 開始時的第一次 update 就會讀取命令，因此只有第一筆輸出使用這個位置。
        return BlockState(np.zeros(0), np.zeros(1))

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        supply, a, b = u[2:]
        wanted = self._wanted(u, xd[0])
        if math.isnan(supply):  # 不可以當成沒有限制，引擎才會指出來源
            wanted = supply, supply
        va, vb = (min(max(v, -supply), supply) for v in wanted)
        drawn = (va * a + vb * b) / supply if supply else 0.0
        limited = max(abs(v) for v in wanted) > supply
        return np.float64(va), np.float64(vb), np.float64(drawn), np.bool_(limited)

    def update(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        count = _nearest_microstep(u[0] * self._micro, xd[0])
        return xd if count == xd[0] else np.array([count])

    def zero_crossings(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        middle = _MIDPOINT - abs(u[0] * self._micro - xd[0])
        # 開始與停止限制電壓時，斜率在此改變。
        edges = [v + side * u[2] for v in self._wanted(u, xd[0]) for side in (-1, 1)]
        return np.array([middle, *edges])

    def _wanted(self, u: Signals, count: float) -> tuple[float, float]:
        """沒有電源限制時，兩相所需的電壓。"""
        _, ratio, supply, a, b = u
        if supply < 0:
            raise SignalError(
                f"電源電壓是 {supply:g} V，不可小於 0",
                fix="檢查電源的正負號；驅動器的電源只能是正電壓，反轉時改變步數命令的方向",
                block=self.name,
                port="supply",
            )
        peak = self._peak * _checked_ratio(self, ratio)
        # 每 4 個整步是一個週期，先取餘數，步數很大時仍然準確。
        phase = math.pi / 2 * (count % (4 * self._micro)) / self._micro
        targets = peak * math.cos(phase), peak * math.sin(phase)
        return tuple(
            self._resistance * target + self._gain * (target - now)
            for target, now in zip(targets, (a, b), strict=True)
        )


class PMSM(_TwoWindings):
    """永磁同步馬達的 d-q 平均值模型。連續狀態依序是角度、角速度、d 軸電流與 q 軸電流。

    d 軸在轉子磁鐵的方向，q 軸超前 90 度（電氣角）；``ωe = 極對數 × ω``，軸上的量等於相的峰值：

    ``Ld did/dt = vd − R id + ωe Lq iq``，``Lq diq/dt = vq − R iq − ωe (Ld id + ψ)``，
    ``力矩 = 1.5 × 極對數 × (ψ iq + (Ld − Lq) id iq)``。
    """

    start = ("initial_angle", "initial_speed", "initial_id", "initial_iq")
    spec = BlockSpec(
        "labcontrol.motors.pmsm",
        "永磁同步馬達",
        CATEGORY,
        "由 d-q 軸的電壓與負載力矩計算永磁同步馬達（含無刷馬達）的轉速、角度與電流",
        (
            PortSpec("vd", "d 軸電壓", unit="V", feedthrough=False),
            PortSpec("vq", "q 軸電壓", unit="V", feedthrough=False),
            PortSpec("t1", "力矩 1", unit="N*m", feedthrough=False),
            PortSpec(
                ADDED, "折算慣量", unit="kg*m**2", feedthrough=False, required=False, default=0.0
            ),
        ),
        (
            PortSpec("w", "角速度", unit="rad/s"),
            PortSpec("angle", "角度", unit="rad"),
            PortSpec("id", "d 軸電流", unit="A"),
            PortSpec("iq", "q 軸電流", unit="A"),
        ),
        (
            _positive("resistance", "相電阻", 0.5, "ohm", "一相的電阻，是兩條線之間的一半"),
            _positive("ld", "d 軸電感", 1e-3, "H", "一相的電感，是兩條線之間的一半"),
            _positive("lq", "q 軸電感", 1e-3, "H", "磁鐵貼在轉子表面的馬達和 d 軸相同"),
            _positive("flux", "磁鏈", 0.01, "Wb", "磁鐵在一相產生的磁通鏈，是峰值"),
            ParamSpec(
                "pole_pairs",
                "極對數",
                4,
                ParamKind.INTEGER,
                minimum=1,
                description="磁極數的一半，例如 8 極是 4",
            ),
            _positive("inertia", "轉子慣量", 3e-5, "kg*m**2"),
            signs_param("力矩", "-"),
            ParamSpec("initial_angle", "初始角度", 0.0, unit="rad", description="機械角度"),
            ParamSpec("initial_speed", "初始角速度", 0.0, unit="rad/s"),
            ParamSpec("initial_id", "初始 d 軸電流", 0.0, unit="A"),
            ParamSpec("initial_iq", "初始 q 軸電流", 0.0, unit="A"),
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
                description="開啟後多一個輸出，是三相線圈的電阻轉成熱的功率，不含摩擦與鐵損",
            ),
            ParamSpec(
                "torque",
                "輸出電磁力矩",
                False,
                ParamKind.BOOLEAN,
                description="開啟後多一個輸出，是電流產生的力矩，還沒有扣除摩擦",
            ),
        ),
        SampleTime.continuous(),
    )

    def prepare(self) -> None:
        super().prepare()
        p = self.params
        self._resistance, self._flux, self._pairs = (p["resistance"], p["flux"], p["pole_pairs"])
        self._ld, self._lq = p["ld"], p["lq"]

    def port_mark(self, port: str) -> str:
        return {"vd": "Vd", "vq": "Vq"}.get(port) or super().port_mark(port)

    def torque(self, xc: np.ndarray) -> float:
        direct, quadrature = xc[2], xc[3]
        linked = self._flux + (self._ld - self._lq) * direct
        return 1.5 * self._pairs * linked * quadrature

    def heating(self, xc: np.ndarray) -> float:
        return 1.5 * self._resistance * (xc[2] * xc[2] + xc[3] * xc[3])

    def current_rates(self, u: Signals, xc: np.ndarray) -> tuple[float, ...]:
        _, speed, direct, quadrature = xc
        electrical = self._pairs * speed
        vd = u[0] - self._resistance * direct + electrical * self._lq * quadrature
        vq = u[1] - self._resistance * quadrature
        vq = vq - electrical * (self._ld * direct + self._flux)
        return vd / self._ld, vq / self._lq


BLOCKS: tuple[type[Block], ...] = (DCMotor, Stepper, StepperWinding, StepperDriver, PMSM)
