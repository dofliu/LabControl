"""控制器模組：PID、狀態回授、狀態估計。

狀態回授與狀態估計的增益由 ``analysis/statefeedback.py`` 與 ``analysis/estimation.py`` 設計，
``add_state_feedback`` 與 ``add_estimator`` 把設計的結果加入模型。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from labcontrol.blocks.linear import (
    check_matrix,
    read_matrices,
    read_vector,
    state_space_params,
)
from labcontrol.core.block import Block, BlockState, InitContext, Signals, Units
from labcontrol.core.model import Model
from labcontrol.core.signals import Shape, SignalKind
from labcontrol.core.signalunits import SECOND, Known, agree, difference, multiply, named
from labcontrol.core.spec import (
    BlockSpec,
    ParameterError,
    ParamKind,
    ParamSpec,
    PortSpec,
    SampleTime,
    exact_seconds,
)

if TYPE_CHECKING:
    from labcontrol.analysis.estimation import Estimator
    from labcontrol.analysis.statefeedback import StateFeedback as StateFeedbackDesign

_LIMIT = ParamSpec(
    "limit",
    "輸出限制",
    "none",
    ParamKind.CHOICE,
    choices={"none": "沒有限制", "upper": "只有上限", "lower": "只有下限", "both": "上下限都有"},
)
_TIMING = (
    ParamSpec(
        "timing",
        "執行方式",
        "continuous",
        ParamKind.CHOICE,
        choices={"continuous": "連續", "discrete": "離散"},
    ),
    ParamSpec("period", "取樣週期", 0.01, unit="s", minimum=1e-9, description="離散執行時使用"),
)

_MARGIN = 1e-9  # 估計的誤差剛好不衰減時，允許的捨入誤差

# PID 的離散狀態「phase」的值。
_NEW, _AUTO, _MANUAL = 0.0, 1.0, 2.0


class _Timed(Block):
    """規格的參數須包含 ``_TIMING``，由使用者選擇連續或離散執行。"""

    def define_sample_time(self) -> SampleTime:
        if self.params["timing"] == "discrete":
            return SampleTime.discrete(exact_seconds(self.params["period"]))
        return SampleTime.continuous()

    def _limit_units(self, p: Units) -> list[Known]:
        """使用中的上下限；沒有使用的不列入。"""
        return [p[x] for x in ("lower", "upper") if self.params["limit"] in (x, "both")]


class PID(_Timed):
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
            _LIMIT,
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
            *_TIMING,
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

    def initialize(self, context: InitContext) -> BlockState:
        x = [self.params["initial_integral"], 0.0]
        phase = [_NEW, 0.0, 0.0]
        return BlockState(discrete=phase + x) if self._discrete else BlockState(x, phase)

    def fixed_states(self, size: int) -> np.ndarray:
        return np.arange(size) < 3  # phase、bias、frozen

    def infer_units(self, u: Units, p: Units) -> Units:
        error = difference(agree(u["setpoint"], u["measurement"]))
        terms = (
            named(multiply((p[gain], 1), (error, 1), (SECOND, power)), f"{label}項", error)
            for gain, label, power in (("kp", "比例", 0), ("ki", "積分", 1), ("kd", "微分", -1))
        )
        y = agree(*terms, p["initial_integral"], *self._limit_units(p), u["manual"])
        return {"y": y}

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


def _port_shape(size: int) -> Shape:
    return () if size == 1 else (size,)


def _narrow(matrix: np.ndarray) -> np.ndarray:
    """只有一行時去掉該維度，``np.dot`` 才能直接乘上純量的訊號。"""
    return matrix[:, 0] if matrix.shape[1] == 1 else matrix


class StateFeedback(_Timed):
    """u = -K x + N r，或 u = -K x + Ki ∫(r - y) dt，之後限制輸出。

    誤差的積分在連續執行時是連續狀態，離散執行時是離散狀態。連續執行的離散狀態記住各個積分
    是否暫停，只在主要時間步改變，求解器的試算才不會時而積分、時而停止。
    """

    spec = BlockSpec(
        "labcontrol.control.state_feedback",
        "狀態回授",
        "控制器",
        "由全部的狀態計算輸出，增益由極點配置或 LQR 求得，可以加上誤差的積分",
        (
            PortSpec("x", "狀態"),
            PortSpec("r", "命令", required=False, default=0.0),
        ),
        (PortSpec("u", "輸出"),),
        (
            ParamSpec(
                "gain",
                "狀態的增益",
                [[1.0]],
                ParamKind.ARRAY,
                ndim=(0, 1, 2),
                tunable=True,
                description="K，每個輸出一列、每個狀態一行",
            ),
            ParamSpec(
                "command",
                "跟隨命令的方式",
                "gain",
                ParamKind.CHOICE,
                choices={"gain": "命令的倍率", "integral": "誤差的積分"},
            ),
            ParamSpec(
                "reference_gain",
                "命令的倍率",
                0.0,
                ParamKind.ARRAY,
                ndim=(0, 1, 2),
                tunable=True,
                description="N，每個輸出一列、每個命令一行；使用命令的倍率時才需要",
            ),
            ParamSpec(
                "integral_gain",
                "積分的增益",
                1.0,
                ParamKind.ARRAY,
                ndim=(0, 1, 2),
                tunable=True,
                description="Ki，每個輸出一列、每個命令一行；使用誤差的積分時才需要",
            ),
            ParamSpec(
                "initial_integral",
                "誤差積分的初始值",
                0.0,
                ParamKind.ARRAY,
                ndim=(0, 1),
                description="還沒有乘上 Ki",
            ),
            _LIMIT,
            ParamSpec(
                "lower",
                "下限",
                -1.0,
                ParamKind.ARRAY,
                ndim=(0, 1),
                tunable=True,
                description="限制包含下限時使用",
            ),
            ParamSpec(
                "upper",
                "上限",
                1.0,
                ParamKind.ARRAY,
                ndim=(0, 1),
                tunable=True,
                description="限制包含上限時使用",
            ),
            *_TIMING,
        ),
        SampleTime.continuous(),
    )

    def prepare(self) -> None:
        p = self.params
        k = np.atleast_2d(p["gain"])  # 一維是一列
        m = len(k)
        self._discrete = p["timing"] == "discrete"
        self._integral = p["command"] == "integral"
        name, label = (
            ("integral_gain", "積分的增益") if self._integral else ("reference_gain", "命令的倍率")
        )
        follow = p[name]
        if follow.ndim == 0 and follow == 0:
            follow = np.zeros((m, 1))  # 純量 0 表示不使用命令
        elif follow.ndim == 1:  # 只有一個輸出時是一列，否則是一行
            follow = follow[None, :] if m == 1 else follow[:, None]
        else:
            follow = np.atleast_2d(follow)
        fix = "每個輸出一列（列數和「狀態的增益」相同）、每個命令一行"
        check_matrix(self, label, follow, (m, follow.shape[1]), fix)
        self._outputs, self._states, self._commands = m, k.shape[1], follow.shape[1]
        self._initial = read_vector(self, "initial_integral", self._commands, "命令")
        limit = p["limit"]
        infinite = np.full(m, np.inf)
        upper = read_vector(self, "upper", m, "輸出")
        lower = read_vector(self, "lower", m, "輸出")
        self._upper = upper if limit in ("upper", "both") else infinite
        self._lower = lower if limit in ("lower", "both") else -infinite
        if np.any(self._lower >= self._upper):
            raise ParameterError(
                "參數「下限」沒有小於「上限」", fix="讓每個輸出的下限小於上限", block=self.name
            )
        self._limited = limit != "none"
        self._k, self._follow = _narrow(k), _narrow(follow)
        self._matrix = follow
        self.gains = k, follow  # 以下三項供產生控制器程式使用，不可修改
        self.limits = self._lower, self._upper
        self.initial_integral = self._initial

    def define_inputs(self) -> tuple[PortSpec, ...]:
        command = _port_shape(self._commands)
        ports = (
            PortSpec("x", "狀態", shape=_port_shape(self._states)),
            PortSpec(
                "r",
                "命令",
                shape=command,
                feedthrough=not self._integral and bool(self._matrix.any()),
                required=False,
                default=0.0,
            ),
        )
        if not self._integral:
            return ports
        return (*ports, PortSpec("y", "量測值", shape=command, feedthrough=False))

    def define_outputs(self) -> tuple[PortSpec, ...]:
        return (PortSpec("u", "輸出", shape=_port_shape(self._outputs)),)

    def initialize(self, context: InitContext) -> BlockState:
        if not self._integral:
            return BlockState()
        if self._discrete:
            return BlockState(discrete=self._initial)
        return BlockState(self._initial, np.zeros(self._commands))

    def infer_units(self, u: Units, p: Units) -> Units:
        """x 含有單位不同的狀態時不知道單位，只檢查其餘各項。"""
        state = named(multiply((p["gain"], 1), (u["x"], 1)), "狀態乘上增益", u["x"])
        if self._integral:
            error = difference(agree(u["r"], u["y"]))
            change = named(multiply((error, 1), (SECOND, 1)), "誤差的積分", error)
            integral = agree(p["initial_integral"], change)
            follow = named(multiply((p["integral_gain"], 1), (integral, 1)), "積分項", error)
        else:
            follow = named(multiply((p["reference_gain"], 1), (u["r"], 1)), "命令項", u["r"])
        return {"u": agree(state, follow, *self._limit_units(p))}

    # --- 計算 ---

    def _raw(self, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        """限制之前的輸出，每個輸出一個元素。"""
        raw = -np.dot(self._k, u[0])
        if self._integral:
            return raw + np.dot(self._matrix, xd if self._discrete else xc)
        # 命令沒有作用時不是直接饋通，收到的是 None
        return raw if u[1] is None else raw + np.dot(self._follow, u[1])

    def _frozen(self, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        """哪些積分須暫停：有輸出已到上下限，而且繼續積分只會使它更超出。"""
        if not self._limited:
            return np.zeros(self._commands, dtype=bool)
        raw = self._raw(u, xc, xd)[:, None]
        push = self._matrix * self._error(u)  # 每個積分使每個輸出改變的方向
        high, low = raw >= self._upper[:, None], raw <= self._lower[:, None]
        return ((high & (push > 0)) | (low & (push < 0))).any(axis=0)

    @staticmethod
    def _error(u: Signals) -> np.ndarray:
        return np.atleast_1d(u[1] - u[2])

    # --- 執行方法 ---

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        y = self._raw(u, xc, xd)
        if self._limited:
            y = np.clip(y, self._lower, self._upper)
        return (y[0] if self._outputs == 1 else y,)

    def derivatives(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        if not xc.size:
            return xc
        return np.where(xd > 0, 0.0, self._error(u))

    def update(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        if not self._integral:
            return xd
        frozen = self._frozen(u, xc, xd)
        if self._discrete:
            return xd + np.where(frozen, 0.0, self.params["period"] * self._error(u))
        return frozen.astype(np.float64)

    def zero_crossings(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        """限制之前的輸出到達上下限的時刻；和 PID 相同，有積分暫停時不尋找。"""
        if not self._limited:
            return np.zeros(0)
        limits = [x for x in (self._lower, self._upper) if np.isfinite(x[0])]
        if xd.any():
            return np.ones(len(limits) * self._outputs)
        raw = self._raw(u, xc, xd)
        return np.concatenate([raw - x for x in limits])


class StateEstimator(_Timed):
    """由受控體的輸入與量測估計全部的狀態，增益固定；公式和 ``analysis/estimation.py`` 相同。

    狀態在離散執行時是取得這一次的量測之前的預測，在連續執行時就是估計值。
    """

    spec = BlockSpec(
        "labcontrol.control.state_estimator",
        "狀態估計",
        "控制器",
        "觀測器或卡爾曼濾波：由受控體的輸入與量測估計全部的狀態",
        (PortSpec("u", "受控體的輸入", feedthrough=False), PortSpec("y", "量測值")),
        (PortSpec("x", "估計的狀態"),),
        (
            *state_space_params(0.0),
            ParamSpec(
                "gain",
                "估計的增益",
                0.5,
                ParamKind.ARRAY,
                ndim=(0, 1, 2),
                tunable=True,
                description="每個狀態一列、每個量測一行；離散執行且使用這一次的量測時是 M，否則是 L",
            ),
            ParamSpec(
                "current",
                "使用這一次的量測",
                True,
                ParamKind.BOOLEAN,
                description="離散執行時使用；否則只使用之前的量測",
            ),
            *_TIMING,
        ),
        SampleTime.continuous(),
    )

    def prepare(self) -> None:
        a, b, c, d = read_matrices(self)
        n, p = len(a), len(c)
        gain = self.params["gain"]
        if gain.ndim == 1:  # 只有一個量測時是一行，否則是一列
            gain = gain[:, None] if p == 1 else gain[None, :]
        gain = np.atleast_2d(gain)
        fix = "每個狀態一列、每個量測一行；離散執行且使用這一次的量測時填 M，否則填 L"
        check_matrix(self, "估計的增益", gain, (n, p), fix)
        self._initial = read_vector(self, "initial_state", n, "狀態")
        self.initial_state = self._initial  # 供產生控制器程式使用，不可修改
        self._discrete = self.params["timing"] == "discrete"
        corrected = self._discrete and self.params["current"]
        with np.errstate(all="ignore"):
            enter = a @ gain if corrected else gain
            matrix = a - enter @ c
        self._check_stable(matrix)
        self._sizes = n, b.shape[1], p
        # 下一個狀態（或微分）= a x + b u + l y，估計值 = x + m (y - C x - D u)
        self._a = matrix
        self._b, self._l = _narrow(b - enter @ d), _narrow(enter)
        self._see = np.eye(n) - gain @ c if corrected else np.eye(n)
        self._corrected = corrected and bool(gain.any())
        self._from_u, self._from_y = _narrow(-gain @ d), _narrow(gain)
        self._direct = self._corrected and bool((gain @ d).any())
        # 輸入依序是 u 與 y 的線性系統，供產生控制器程式使用，不可修改
        through = np.hstack((-gain @ d, gain))
        self.matrices = (
            matrix,
            np.hstack((b - enter @ d, enter)),
            self._see,
            through if self._corrected else np.zeros_like(through),
        )

    def _check_stable(self, matrix: np.ndarray) -> None:
        """誤差會愈來愈大時拒絕，通常是增益填錯。剛好在界線上時允許。"""
        if not np.isfinite(matrix).all():
            raise ParameterError(
                "矩陣和增益相乘的結果太大，無法計算", fix="檢查係數與單位", block=self.name
            )
        poles = np.linalg.eigvals(matrix)
        if self._discrete:
            bad = np.abs(poles).max() > 1 + _MARGIN
        else:
            bad = poles.real.max() > _MARGIN * np.abs(poles).max()
        if bad:
            raise ParameterError(
                "這個增益使估計的誤差愈來愈大",
                fix="檢查增益的正負號，以及 A、B、C、D 是否和執行方式（連續或離散）相同；"
                "離散執行且使用這一次的量測時填 M（update_gain），否則填 L（gain）",
                block=self.name,
            )

    def define_inputs(self) -> tuple[PortSpec, ...]:
        _, inputs, measured = self._sizes
        return (
            PortSpec("u", "受控體的輸入", shape=_port_shape(inputs), feedthrough=self._direct),
            PortSpec("y", "量測值", shape=_port_shape(measured), feedthrough=self._corrected),
        )

    def define_outputs(self) -> tuple[PortSpec, ...]:
        return (PortSpec("x", "估計的狀態", shape=_port_shape(self._sizes[0])),)

    def initialize(self, context: InitContext) -> BlockState:
        if self._discrete:
            return BlockState(discrete=self._initial)
        return BlockState(self._initial)

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        x = xd if self._discrete else xc
        if self._corrected:
            x = np.dot(self._see, x) + np.dot(self._from_y, u[1])
            if self._direct:
                x = x + np.dot(self._from_u, u[0])
        return (x[0] if x.size == 1 else x,)

    def _advance(self, u: Signals, x: np.ndarray) -> np.ndarray:
        return np.dot(self._a, x) + np.dot(self._b, u[0]) + np.dot(self._l, u[1])

    def derivatives(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        return xc if self._discrete else self._advance(u, xc)

    def update(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        return self._advance(u, xd) if self._discrete else xd


# --- 由設計的結果建立 ---


def _execution(sample_time: float | None) -> dict[str, Any]:
    if sample_time is None:
        return {"timing": "continuous"}
    return {"timing": "discrete", "period": sample_time}


def feedback_params(design: StateFeedbackDesign) -> dict[str, Any]:
    """「狀態回授」模組的參數，沒有上下限。"""
    params: dict[str, Any] = {"gain": design.gain, **_execution(design.plant.sample_time)}
    if design.integral_gain is not None:
        params |= {"command": "integral", "integral_gain": design.integral_gain}
    elif design.reference_gain is not None:
        params["reference_gain"] = design.reference_gain
    return params


def add_state_feedback(
    model: Model,
    design: StateFeedbackDesign,
    name: str | None = None,
    *,
    lower: Any = None,
    upper: Any = None,
) -> str:
    """把 ``lqr`` 或 ``place_poles`` 的結果加入模型，回傳模組的識別碼。

    ``lower`` 與 ``upper`` 是輸出的下限與上限（致動器的極限），不填時沒有限制。
    有積分控制時另有輸入 ``y``，依 ``design.tracked`` 的順序接上受控體的輸出。
    """
    params = feedback_params(design)
    limits = {k: v for k, v in (("lower", lower), ("upper", upper)) if v is not None}
    if limits:
        params |= limits
        params["limit"] = "both" if len(limits) == 2 else next(iter(limits))
    return model.add(StateFeedback.spec.type_id, name, params)


def estimator_params(design: Estimator) -> dict[str, Any]:
    """「狀態估計」模組的參數，一開始的估計值是 0。"""
    plant, rows = design.plant, list(design.measured)
    return {
        "a": plant.a,
        "b": plant.b,
        "c": plant.c[rows],
        "d": plant.d[rows],
        "gain": design.gain if design.update_gain is None else design.update_gain,
        "current": design.current,
        **_execution(plant.sample_time),
    }


def add_estimator(
    model: Model, design: Estimator, name: str | None = None, *, initial_state: Any = 0.0
) -> str:
    """把 ``place_observer`` 或 ``kalman`` 的結果加入模型，回傳模組的識別碼。

    輸入 ``u`` 接受控體實際的輸入（限制之後），``y`` 依 ``design.measured`` 的順序接上量測。
    ``initial_state`` 是一開始估計的狀態。
    """
    params = {**estimator_params(design), "initial_state": initial_state}
    return model.add(StateEstimator.spec.type_id, name, params)


BLOCKS: tuple[type[Block], ...] = (PID, StateFeedback, StateEstimator)
