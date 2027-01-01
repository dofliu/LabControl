"""致動模組：位置伺服。

參數都是一般的物理量，不包含特定產品的數值。
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from labcontrol.blocks.motion import signs_param
from labcontrol.blocks.signs import mark, read_symbols
from labcontrol.core.block import Block, BlockState, InitContext, Signals
from labcontrol.core.spec import (
    BlockSpec,
    ParameterError,
    ParamSpec,
    PortSpec,
    SampleTime,
    exact_seconds,
)

_CATEGORY = "感測與致動"
# 剩餘的角度小於此值時視為已經到達，避免捨入誤差使它被當成仍在轉動。
_ARRIVED = 1e-9
# 變化剛好等於死區時不動作，不受捨入誤差影響。
_TOLERANCE = 1 + 1e-9
_TINY = np.finfo(np.float64).smallest_subnormal
_TORQUE = PortSpec("t", "力矩", unit="N*m", feedthrough=False)


def _angle(name: str, label: str, default: float, description: str = "", **kw: bool) -> ParamSpec:
    return ParamSpec(name, label, default, unit="rad", description=description, **kw)


class PositionServo(Block):
    """以脈寬設定角度的伺服機；沒有負載時以固定速度轉到目標。

    離散狀態依序是：這一段的起始角度、起始時刻、目標角度、速度，以及下一次更新的編號。
    同一段中的角度直接由公式計算，因此準確度和求解器與步長無關。速度也存在狀態中，
    執行中調整速度時才不會改變已經走過的部分。

    有負載力矩的輸入時，速度隨負載改變，角度改為連續狀態：

    ``角速度 = 速度上限 × (驅動方向 + 負載力矩 / 堵轉力矩)``，負載力矩以角度的正方向為正。

    此時離散狀態依序是：目標角度、驅動方向（1、-1，停在目標時是 0）、被擋在哪一個角度上下限
    （1、-1，沒有時是 0）、這一步的角度下限與上限，以及下一次更新的編號。前五項在一個時間步內固定，
    由零交越停在切換的時刻。
    """

    spec = BlockSpec(
        "labcontrol.actuators.position_servo",
        "位置伺服",
        _CATEGORY,
        "每個更新週期讀取一次脈寬並轉到對應的角度，可以包含負載力矩",
        (PortSpec("u", "脈寬", unit="s", feedthrough=False),),
        (PortSpec("y", "角度", unit="rad"),),
        (
            ParamSpec("pulse_low", "短脈寬", 1e-3, unit="s", minimum=0.0, tunable=True),
            _angle("angle_low", "短脈寬的角度", -math.pi / 4, tunable=True),
            ParamSpec("pulse_high", "長脈寬", 2e-3, unit="s", minimum=0.0, tunable=True),
            _angle("angle_high", "長脈寬的角度", math.pi / 4, tunable=True),
            _angle("lower", "角度下限", -math.pi / 2, "機構或電路能到達的最小角度", tunable=True),
            _angle("upper", "角度上限", math.pi / 2, "機構或電路能到達的最大角度", tunable=True),
            ParamSpec(
                "max_speed",
                "速度上限",
                5.0,
                unit="rad/s",
                minimum=0.0,
                exclusive_minimum=True,
                tunable=True,
                description="沒有負載時的轉速",
            ),
            ParamSpec(
                "dead_band",
                "死區",
                0.0,
                unit="s",
                minimum=0.0,
                tunable=True,
                description="停止時，脈寬的變化超過此值才會轉動",
            ),
            ParamSpec("period", "更新週期", 0.02, unit="s", minimum=1e-6),
            ParamSpec("offset", "更新偏移", 0.0, unit="s", minimum=0.0),
            _angle("initial_angle", "初始角度", 0.0),
            replace(
                signs_param("負載力矩", ""),
                description="每個負載力矩一個符號，例如 -；留空時不受負載影響",
            ),
            ParamSpec(
                "stall_torque",
                "堵轉力矩",
                0.1,
                unit="N*m",
                minimum=0.0,
                exclusive_minimum=True,
                tunable=True,
                description="使它轉不動的力矩，也是停止時能承受的負載；有負載力矩的輸入時才使用",
            ),
        ),
        SampleTime.continuous(),
    )

    def prepare(self) -> None:
        p = self.params
        low, high = p["pulse_low"], p["pulse_high"]
        if low >= high:
            raise ParameterError(
                f"參數「短脈寬」{low:g} s 沒有小於「長脈寬」{high:g} s",
                fix="讓短脈寬小於長脈寬；轉動方向相反時，把兩個角度對調",
                block=self.name,
            )
        self._scale = (p["angle_high"] - p["angle_low"]) / (high - low)
        if self._scale == 0 or not math.isfinite(self._scale):
            raise ParameterError(
                "由參數「短脈寬的角度」與「長脈寬的角度」無法換算角度",
                fix="讓兩個角度不同，且兩個脈寬不要過於接近",
                block=self.name,
            )
        if p["lower"] >= p["upper"]:
            raise ParameterError(
                f"參數「角度下限」{p['lower']:g} rad 沒有小於「角度上限」{p['upper']:g} rad",
                fix="讓下限小於上限",
                block=self.name,
            )
        self._dead_band = abs(self._scale) * p["dead_band"] * _TOLERANCE

        offset, period = exact_seconds(p["offset"]), exact_seconds(p["period"])
        if offset >= period:
            raise ParameterError(
                f"參數「更新偏移」{float(offset):g} s 沒有小於「更新週期」{float(period):g} s",
                fix="讓偏移小於週期",
                block=self.name,
            )
        self._denominator = math.lcm(offset.denominator, period.denominator)
        self._offset = int(offset * self._denominator)
        self._period = int(period * self._denominator)
        self._signs = read_symbols(self, "signs", "+-", minimum=0)
        self._loaded = bool(self._signs)

    def define_inputs(self) -> tuple[PortSpec, ...]:
        torques = (
            replace(_TORQUE, name=f"{_TORQUE.name}{i}", label=f"{_TORQUE.label} {i}")
            for i in range(1, len(self.params["signs"]) + 1)
        )
        return *self.spec.inputs, *torques

    def port_mark(self, port: str) -> str:
        if port == self.spec.inputs[0].name or port not in (p.name for p in self.input_ports):
            return ""
        return "T" + mark(self.input_ports[1:], self.params["signs"], port)

    def initialize(self, context: InitContext) -> BlockState:
        angle = self.params["initial_angle"]
        # 不在 prepare 檢查，否則執行中無法把上下限調到初始角度以內。
        if not self.params["lower"] <= angle <= self.params["upper"]:
            raise ParameterError(
                "參數「初始角度」超出角度上下限", fix="把初始角度改到上下限以內", block=self.name
            )
        if self._loaded:
            lower, upper = self.params["lower"], self.params["upper"]
            return BlockState(np.array([angle]), np.array([angle, 0.0, 0.0, lower, upper, 0.0]))
        return BlockState(discrete=np.array([angle, 0.0, angle, self.params["max_speed"], 0.0]))

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        if not self._loaded:
            return (np.float64(_position(t, xd)),)
        # 定步長到下一步才發現已經到達，因此先不輸出超過目標或上下限的部分。
        angle, goal, drive = xc[0], xd[0], xd[1]
        if (angle - goal) * drive > 0:
            angle = goal
        return (np.float64(min(max(angle, xd[3]), xd[4])),)

    def derivatives(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        if not self._loaded:
            return xc
        pull = self._pull(u)
        if not xd[1] or xd[2]:
            return np.array([pull - pull])  # 0；負載不是有限值時是 NaN，才會停止並說明
        return np.array([self.params["max_speed"] * (xd[1] + pull)])

    def reset(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        angle = self._settle(u, xc, xd)[0]
        return xc if angle == xc[0] else np.array([angle])

    def update(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        if self._loaded:
            return self._update_loaded(t, u, xc, xd)
        goal, speed, count = float(xd[2]), self.params["max_speed"], int(xd[4])
        due = t >= self._update_time(count)
        if not due and speed == xd[3]:
            return xd
        angle = _position(t, xd)
        if due:
            goal = self._goal(float(u[0]), angle, goal)
            count = self._next_count(t)
        return np.array([angle, t, goal, speed, count])

    def zero_crossings(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        if not self._loaded:
            return np.array([_arrival(xd) - t if xd[0] != xd[2] else -1.0])  # 到達時斜率改變
        angle, pull = xc[0], self._pull(u)
        goal, drive, contact, low, high = xd[:5]
        # 正負號使停住時是正、轉動時是負，離開上下限時是正、擋住時是負；切換後就在正確的一側。
        # 負載剛好等於堵轉力矩時仍停住，因此不可以是 0：引擎把 0 當成已經切換，之後就不再停下。
        held = (angle - goal) * drive if drive else 1 - abs(pull) or _TINY
        free = -contact * (drive + pull) if contact else min(high - angle, angle - low)
        return np.array([held, free], dtype=float)

    def next_jump(self, t: float) -> float:
        return self._update_time(self._next_count(t))

    # --- 內部 ---

    def _pull(self, u: Signals) -> float:
        """負載力矩的合計和堵轉力矩的比例，以角度的正方向為正。"""
        total = 0.0
        for sign, value in zip(self._signs, u[1:], strict=True):
            total = total + value if sign == "+" else total - value
        return total / self.params["stall_torque"]

    def _settle(self, u: Signals, xc: np.ndarray, xd: np.ndarray) -> tuple[float, float]:
        """目標不變時，這一刻的角度與驅動方向。定步長多走的部分在此去除。"""
        angle, pull = float(xc[0]), self._pull(u)
        goal, drive, _, low, high = (float(x) for x in xd[:5])
        if (angle - goal) * drive >= 0:  # 停在目標，或剛到達
            passed = angle - goal
            angle = goal
            if passed and pull * drive > 1:
                # 負載推著它越過目標，驅動改為往回；越過之後的部分依變慢後的速度計算。
                angle += passed * (pull - drive) / (pull + drive)
            drive = _holding(pull)
        return _stop(angle, drive, pull, low, high)[0], drive

    def _update_loaded(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        angle, drive = self._settle(u, xc, xd)
        goal, count = float(xd[0]), int(xd[5])
        if t >= self._update_time(count):
            goal = self._goal(float(u[0]), angle, goal)
            count = self._next_count(t)
            drive = math.copysign(1.0, goal - angle) if goal != angle else _holding(self._pull(u))
        # 執行中縮小上下限時，角度可能在範圍以外：只能往回轉，不跳動。
        low, high = min(self.params["lower"], angle), max(self.params["upper"], angle)
        contact = _stop(angle, drive, self._pull(u), low, high)[1]
        new = np.array([goal, drive, contact, low, high, count])
        return xd if np.array_equal(new, xd) else new

    def _goal(self, pulse: float, angle: float, goal: float) -> float:
        """更新時的新目標。沒有脈波（脈寬不大於 0）時停在目前的角度。"""
        if pulse <= 0:
            return angle
        p = self.params
        wanted = p["angle_low"] + self._scale * (pulse - p["pulse_low"])
        if math.isnan(wanted):
            return wanted  # 由引擎指出 NaN 的來源
        wanted = min(max(wanted, p["lower"]), p["upper"])
        moving = abs(goal - angle) > _ARRIVED
        return wanted if moving or abs(wanted - angle) > self._dead_band else angle

    # 整數相除只捨入一次，與引擎計算主要時間步的方式相同。
    def _update_time(self, count: int) -> float:
        return (self._offset + count * self._period) / self._denominator

    def _next_count(self, t: float) -> int:
        """``t`` 之後（不含）第一次更新的編號。"""
        count = max(0, math.floor((t * self._denominator - self._offset) / self._period))
        while count > 0 and self._update_time(count - 1) > t:  # 估計值可能因捨入差一次
            count -= 1
        while self._update_time(count) <= t:
            count += 1
        return count


def _holding(pull: float) -> float:
    """停在目標時的驅動方向：負載超過堵轉力矩就被推離目標，並一直往回驅動；否則停住。"""
    return -math.copysign(1.0, pull) if abs(pull) > 1 else 0.0


def _stop(angle: float, drive: float, pull: float, low: float, high: float) -> tuple[float, float]:
    """限制在上下限以內的角度，以及被哪一個擋住。"""
    speed = drive + pull if drive else 0.0
    if angle >= high:
        return high, float(speed > 0)
    if angle <= low:
        return low, -float(speed < 0)
    return angle, 0.0


def _arrival(xd: np.ndarray) -> float:
    return float(xd[1] + abs(xd[2] - xd[0]) / xd[3])


def _position(t: float, xd: np.ndarray) -> float:
    start, begin, goal, speed = (float(x) for x in xd[:4])
    if t >= _arrival(xd):
        return goal
    return start + math.copysign(speed * (t - begin), goal - start)


BLOCKS: tuple[type[Block], ...] = (PositionServo,)
