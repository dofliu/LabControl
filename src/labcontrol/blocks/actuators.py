"""致動模組：位置伺服。

參數都是一般的物理量，不包含特定產品的數值。
"""

from __future__ import annotations

import math

import numpy as np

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


def _angle(name: str, label: str, default: float, description: str = "", **kw: bool) -> ParamSpec:
    return ParamSpec(name, label, default, unit="rad", description=description, **kw)


class PositionServo(Block):
    """以脈寬設定角度、以固定速度轉到目標的伺服機。

    離散狀態依序是：這一段的起始角度、起始時刻、目標角度、速度，以及下一次更新的編號。
    同一段中的角度直接由公式計算，因此準確度和求解器與步長無關。速度也存在狀態中，
    執行中調整速度時才不會改變已經走過的部分。
    """

    spec = BlockSpec(
        "labcontrol.actuators.position_servo",
        "位置伺服",
        _CATEGORY,
        "每個更新週期讀取一次脈寬，並以固定的速度轉到對應的角度",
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

    def initialize(self, context: InitContext) -> BlockState:
        angle = self.params["initial_angle"]
        # 不在 prepare 檢查，否則執行中無法把上下限調到初始角度以內。
        if not self.params["lower"] <= angle <= self.params["upper"]:
            raise ParameterError(
                "參數「初始角度」超出角度上下限", fix="把初始角度改到上下限以內", block=self.name
            )
        return BlockState(discrete=np.array([angle, 0.0, angle, self.params["max_speed"], 0.0]))

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        return (np.float64(_position(t, xd)),)

    def update(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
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
        return np.array([_arrival(xd) - t if xd[0] != xd[2] else -1.0])  # 到達時斜率改變

    def next_jump(self, t: float) -> float:
        return self._update_time(self._next_count(t))

    # --- 內部 ---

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


def _arrival(xd: np.ndarray) -> float:
    return float(xd[1] + abs(xd[2] - xd[0]) / xd[3])


def _position(t: float, xd: np.ndarray) -> float:
    start, begin, goal, speed = (float(x) for x in xd[:4])
    if t >= _arrival(xd):
        return goal
    return start + math.copysign(speed * (t - begin), goal - start)


BLOCKS: tuple[type[Block], ...] = (PositionServo,)
