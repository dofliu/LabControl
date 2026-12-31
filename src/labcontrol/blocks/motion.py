"""儲存運動的元件共用的計算：牛頓第二運動定律、停住與滑動的判斷，以及共用的參數。

「質量」與「慣量」在 mechanical.py，「單擺」與「滑車與單擺」在 pendulum.py。
單擺的重力與等效慣性隨狀態改變，馬達（motors.py）的力矩隨電流改變，因此計算力與慣性的方法
都取得狀態。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import ClassVar

import numpy as np

from labcontrol.blocks.signs import mark, read_symbols
from labcontrol.core.block import Block, BlockState, InitContext, Signals
from labcontrol.core.signals import SignalError
from labcontrol.core.spec import ParameterError, ParamKind, ParamSpec, PortSpec

CATEGORY = "機械"
ADDED = "added"
FRICTION = "friction"


def signs_param(what: str, default: str = "+") -> ParamSpec:
    return ParamSpec(
        "signs",
        "正負號",
        default,
        ParamKind.TEXT,
        tunable=True,
        description=f"每個{what}一個符號，例如 +--；沒有{what}輸入時留空",
    )


def acceleration_param(label: str) -> ParamSpec:
    return ParamSpec(
        "acceleration",
        f"輸出{label}",
        False,
        ParamKind.BOOLEAN,
        description=f"{label}在同一時刻受輸入影響，接回輸入會形成代數迴路",
    )


def viscous_param(unit: str) -> ParamSpec:
    return ParamSpec(
        "viscous",
        "黏滯係數",
        0.0,
        unit=unit,
        minimum=0.0,
        tunable=True,
        description="和速度成正比的摩擦",
    )


def dry_param(name: str, label: str, unit: str, description: str = "") -> ParamSpec:
    return ParamSpec(
        name, label, 0.0, unit=unit, minimum=0.0, tunable=True, description=description
    )


def outside_param(what: str) -> ParamSpec:
    return ParamSpec(
        "outside",
        f"{what}的輸入",
        False,
        ParamKind.BOOLEAN,
        description="多一個輸入，加上會改變的摩擦，例如傳動的損失與煞車；填大小，不分方向",
    )


_UNDECIDED = 2.0  # 還沒有判斷停住或滑動，例如剛開始


class Moving(Block):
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
    start: ClassVar[tuple[str, ...]]  # 初始狀態的參數名稱，依序是位置與速度

    def prepare(self) -> None:
        self._signs = read_symbols(self, "signs", "+-", minimum=0)
        self._amount = self.body()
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

    def body(self) -> float:
        """不包含折算輸入的質量或轉動慣量。"""
        return self.params[self.amount]

    def weight(self) -> float:
        """不隨位置改變的重力，在正方向的分量。"""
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
        return speed, position, None if u[-1] is None else self._accelerate(u, xc, xd[0])

    def derivatives(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        return np.array([xc[1], self._accelerate(u, xc, xd[0])])

    def update(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        motion = self._next_motion(u, xc, xd[0]) if self._dry else _UNDECIDED
        return xd if motion == xd[0] else np.array([motion])

    def reset(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        """速度剛越過 0 時，改由 0 開始：停住，或往另一個方向滑動。

        定步長最多晚一步才發現，因此扣除越過 0 之後多算的位移，反向時速度也依新的摩擦方向修正。
        """
        position, speed, motion = xc[0], xc[1], xd[0]
        if not self._dry or motion == _UNDECIDED or speed * motion >= 0:
            return xc
        after = self._next_motion(u, xc, motion)
        before = self._accelerate(u, xc, motion)
        ratio = 0.0
        if after == -motion and before * motion < 0:
            # 兩個加速度的方向相同，摩擦由加速變成阻擋，因此比例在 0 與 1 之間。
            ratio = min(max(self._accelerate(u, xc, after) / before, 0.0), 1.0)
        # 力剛好在這時跳變時，現在的加速度可能很小，不能用來推算經過的時間；以摩擦的減速度為下限。
        rate = max(abs(before), self._friction(u)[1] / self._total_amount(u, xc))
        excess = speed * abs(speed) / (2 * rate) * (1 - ratio) if rate else 0.0
        return np.array([position - excess, speed * ratio])

    def zero_crossings(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        if not self._dry:
            return np.zeros(0)
        motion = xd[0]
        # 正負號使停住時是正、滑動時是負，切換後就在正確的一側，不會多停一次。
        value = -motion * xc[1] if motion else self._friction(u)[0] - abs(self._push(u, xc))
        return np.array([value], dtype=float)

    def _next_motion(self, u: Signals, xc: np.ndarray, motion: float) -> float:
        speed = xc[1]
        if speed and (motion == _UNDECIDED or speed * motion > 0):
            return math.copysign(1.0, speed)
        push, static = self._push(u, xc), self._friction(u)[0]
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

    def _total_amount(self, u: Signals, xc: np.ndarray) -> float:
        added = u[self._count]
        if added < 0:
            raise SignalError(
                f"{self.added.label}是 {added:g} {self.added.unit}，不可小於 0",
                fix="接上傳動元件的折算輸出，或移除這條連線",
                block=self.name,
                port=self.added.name,
            )
        return self._amount + added

    def _push(self, u: Signals, xc: np.ndarray) -> float:
        """摩擦以外的力，包含重力。"""
        total = self._weight
        for sign, value in zip(self._signs, u[: self._count], strict=True):
            total = total + value if sign == "+" else total - value
        return total

    def _accelerate(self, u: Signals, xc: np.ndarray, motion: float) -> np.float64:
        amount, total = self._total_amount(u, xc), self._push(u, xc)
        if self._dry:
            if motion == _UNDECIDED:
                motion = self._next_motion(u, xc, motion)
            if not motion:
                held = total + self._friction(u)[0]
                return np.float64(held - held)  # 0；力不是有限值時是 NaN，才會停止並說明
            total = total - motion * self._friction(u)[1]
        if self._viscous:
            total = total - self._viscous * xc[1]
        return np.float64(total / amount)
