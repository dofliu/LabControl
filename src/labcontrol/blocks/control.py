"""控制器模組：PID。"""

from __future__ import annotations

import numpy as np

from labcontrol.core.block import Block, BlockState, InitContext, Signals
from labcontrol.core.signals import SignalKind
from labcontrol.core.spec import (
    BlockSpec,
    ParameterError,
    ParamKind,
    ParamSpec,
    PortSpec,
    SampleTime,
    exact_seconds,
)

# 離散狀態「phase」的值。
_NEW, _AUTO, _MANUAL = 0.0, 1.0, 2.0


class PID(Block):
    """並聯式 PID：P、I、D 三項相加後限制輸出。

    ``x`` 是控制用的狀態 [積分項, 微分濾波器的輸出]，連續執行時是連續狀態，離散執行時是離散狀態。
    離散狀態的開頭固定是 [phase, bias, frozen]：目前在自動或手動、手動輸出相對於手動輸入的差、
    以及積分是否暫停。這三項只在主要時間步改變，因此切換當下的紀錄仍是切換前的輸出，
    之後才由新的方式從同一個值接續；求解器的試算也不會時而積分、時而停止。
    """

    spec = BlockSpec(
        "labcontrol.control.pid",
        "PID",
        "控制器",
        "依設定值與量測值的誤差，以比例、積分與微分計算輸出",
        (
            PortSpec("setpoint", "設定值"),
            PortSpec("measurement", "量測值"),
            PortSpec("auto", "自動", SignalKind.BOOLEAN, required=False, default=True),
            PortSpec("manual", "手動輸入", required=False, default=0.0),
        ),
        (PortSpec("y", "輸出"),),
        (
            ParamSpec("kp", "比例增益", 1.0, tunable=True),
            ParamSpec("ki", "積分增益", 0.0, tunable=True, description="單位是比例增益每秒"),
            ParamSpec("kd", "微分增益", 0.0, tunable=True, description="單位是比例增益乘以秒"),
            ParamSpec("filter_time", "微分濾波時間", 0.01, unit="s", minimum=0.0, tunable=True),
            ParamSpec(
                "derivative_on",
                "微分對象",
                "error",
                ParamKind.CHOICE,
                choices={"error": "誤差", "measurement": "量測值"},
            ),
            ParamSpec("initial_integral", "積分項初始值", 0.0),
            ParamSpec(
                "limit",
                "輸出限制",
                "none",
                ParamKind.CHOICE,
                choices={
                    "none": "沒有限制",
                    "upper": "只有上限",
                    "lower": "只有下限",
                    "both": "上下限都有",
                },
            ),
            ParamSpec("lower", "下限", -1.0, tunable=True, description="限制包含下限時使用"),
            ParamSpec("upper", "上限", 1.0, tunable=True, description="限制包含上限時使用"),
            ParamSpec(
                "anti_windup",
                "抗積分飽和",
                "clamping",
                ParamKind.CHOICE,
                choices={
                    "clamping": "暫停積分",
                    "back_calculation": "反算修正",
                    "none": "不使用",
                },
            ),
            ParamSpec(
                "tracking_time",
                "追蹤時間",
                1.0,
                unit="s",
                minimum=0.0,
                exclusive_minimum=True,
                tunable=True,
                description="反算修正時使用",
            ),
            ParamSpec(
                "manual_start",
                "切到手動時",
                "hold",
                ParamKind.CHOICE,
                choices={"hold": "由目前輸出接續", "direct": "直接使用手動輸入"},
            ),
            ParamSpec(
                "timing",
                "執行方式",
                "continuous",
                ParamKind.CHOICE,
                choices={"continuous": "連續", "discrete": "離散"},
            ),
            ParamSpec(
                "period", "取樣週期", 0.01, unit="s", minimum=1e-9, description="離散執行時使用"
            ),
        ),
        SampleTime.continuous(),
    )

    def prepare(self) -> None:
        p = self.params
        self._kp, self._ki, self._kd = p["kp"], p["ki"], p["kd"]
        self._discrete = p["timing"] == "discrete"
        # 離散執行採後向差分，相當於把連續公式中的濾波時間加上一個週期。
        self._h = p["period"] if self._discrete else 0.0
        self._lag = p["filter_time"] + self._h
        if self._kd and not self._lag:
            raise ParameterError(
                "參數「微分濾波時間」是 0，連續執行時無法計算微分",
                fix="輸入大於 0 的時間，例如微分時間的十分之一；或改用離散執行",
                block=self.name,
            )
        limit = p["limit"]
        self._lower = np.float64(p["lower"] if limit in ("lower", "both") else -np.inf)
        self._upper = np.float64(p["upper"] if limit in ("upper", "both") else np.inf)
        if self._lower >= self._upper:
            raise ParameterError(
                f"參數「下限」{self._lower:g} 沒有小於「上限」{self._upper:g}",
                fix="讓下限小於上限",
                block=self.name,
            )
        self._clamping = p["anti_windup"] == "clamping"
        self._tracking = p["tracking_time"] if p["anti_windup"] == "back_calculation" else None
        self._on_error = p["derivative_on"] == "error"
        self._hold = p["manual_start"] == "hold"

    def define_sample_time(self) -> SampleTime:
        if self.params["timing"] == "discrete":
            return SampleTime.discrete(exact_seconds(self.params["period"]))
        return SampleTime.continuous()

    def initialize(self, context: InitContext) -> BlockState:
        x = [self.params["initial_integral"], 0.0]
        phase = [_NEW, 0.0, 0.0]
        return BlockState(discrete=phase + x) if self._discrete else BlockState(x, phase)

    def fixed_states(self, size: int) -> np.ndarray:
        return np.arange(size) < 3  # phase、bias、frozen

    # --- 計算 ---

    def _state(self, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        return xd[3:] if self._discrete else xc

    def _is_auto(self, u: Signals, xd: np.ndarray) -> bool:
        return bool(u[2]) if xd[0] == _NEW else xd[0] == _AUTO

    def _slope(self, u: Signals, x: np.ndarray, xd: np.ndarray) -> float:
        """濾波後的微分。"""
        if not self._lag or (xd[0] == _NEW and not self._on_error):
            return 0.0  # 開始前視為量測值一直不變
        return (self._target(u) - x[1]) / self._lag

    def _target(self, u: Signals) -> float:
        return u[0] - u[1] if self._on_error else -u[1]

    def _pd(self, u: Signals, x: np.ndarray, xd: np.ndarray) -> float:
        pd = self._kp * (u[0] - u[1])
        return pd + self._kd * self._slope(u, x, xd) if self._kd else pd

    def _raw(self, u: Signals, x: np.ndarray, xd: np.ndarray) -> np.float64:
        """限制之前的輸出。"""
        if self._is_auto(u, xd):
            return self._pd(u, x, xd) + x[0]
        return u[3] + xd[1]

    def _clip(self, value: np.float64) -> np.float64:
        # NaN 不符合任一條件，照樣輸出。
        return self._upper if value > self._upper else self._lower if value < self._lower else value

    def _integral_rate(self, u: Signals, raw: float, frozen: bool) -> float:
        rate = self._ki * (u[0] - u[1])
        if frozen:
            return 0.0
        if self._tracking is not None:
            # 離散執行時一個週期最多修正全部的差，避免追蹤時間太短時來回振盪。
            rate = rate + (self._clip(raw) - raw) / max(self._tracking, self._h)
        return rate

    def _is_frozen(self, u: Signals, raw: float) -> bool:
        """輸出已到上下限，而且繼續積分只會更超出。"""
        rate = self._ki * (u[0] - u[1])
        return self._clamping and bool(
            (raw >= self._upper and rate > 0) or (raw <= self._lower and rate < 0)
        )

    # --- 執行方法 ---

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        return (self._clip(self._raw(u, self._state(xc, xd), xd)),)

    def derivatives(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        slope = self._slope(u, xc, xd) if self._kd else 0.0
        if not self._is_auto(u, xd):
            return np.array([0.0, slope])
        raw = self._pd(u, xc, xd) + xc[0]
        return np.array([self._integral_rate(u, raw, bool(xd[2])), slope])

    def _switched(
        self, u: Signals, xc: np.ndarray, xd: np.ndarray
    ) -> tuple[bool, float, float, float]:
        """這個時刻之後的方式、手動差值、積分項，以及自動時限制之前的輸出。"""
        x = self._state(xc, xd)
        auto, bias, integral = bool(u[2]), xd[1], x[0]
        raw = self._raw(u, x, xd)
        if xd[0] != _NEW and auto != (xd[0] == _AUTO):
            y = self._clip(raw)
            if auto:
                integral, raw = y - self._pd(u, x, xd), y
            else:
                bias = y - u[3] if self._hold else 0.0
        return auto, bias, integral, raw

    def update(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        auto, bias, integral, raw = self._switched(u, xc, xd)
        frozen = auto and self._is_frozen(u, raw)
        state = [_AUTO if auto else _MANUAL, bias, float(frozen)]
        if self._discrete:
            if auto:
                integral = integral + self._h * self._integral_rate(u, raw, frozen)
            old = self._target(u) if self._unsettled(xd) else xd[4]
            state += [integral, old + self._h * (self._target(u) - old) / self._lag]
        return xd if state == xd.tolist() else np.array(state)

    def reset(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        if self._discrete:
            return xc
        _, _, integral, _ = self._switched(u, xc, xd)
        # 不使用微分時不計算濾波器，否則濾波時間比步長短很多時會發散；
        # 仍跟著目前的值，執行中調高微分增益時才不會跳動。
        filtered = self._target(u) if not self._kd or self._unsettled(xd) else xc[1]
        return xc if integral == xc[0] and filtered == xc[1] else np.array([integral, filtered])

    def _unsettled(self, xd: np.ndarray) -> bool:
        return xd[0] == _NEW and not self._on_error

    def zero_crossings(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        """限制之前的輸出到達上下限的時刻。

        積分暫停期間不尋找：輸出可能貼著界限，恢復積分又立刻到達，會不斷停下。
        """
        limits = [x for x in (self._lower, self._upper) if np.isfinite(x)]
        if xd[2]:
            return np.ones(len(limits))
        raw = self._raw(u, xc, xd)
        return np.array([raw - x for x in limits], dtype=np.float64)


BLOCKS: tuple[type[Block], ...] = (PID,)
