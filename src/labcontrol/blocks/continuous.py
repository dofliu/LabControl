"""連續動態模組：積分、轉移函數、狀態空間。

都以連續方式執行，輸入是離散訊號時，在兩次取樣之間視為保持不變。
"""

from __future__ import annotations

import numpy as np

from labcontrol.blocks.linear import LinearBlock, TransferFunctionBlock
from labcontrol.core.block import Block, BlockState, InitContext, Signals
from labcontrol.core.signals import Shape, SignalError, describe_shape
from labcontrol.core.spec import (
    BlockSpec,
    ParameterError,
    ParamKind,
    ParamSpec,
    PortSpec,
    SampleTime,
)

_CATEGORY = "連續動態"
_LIMITS = {"none": "沒有限制", "upper": "只有上限", "lower": "只有下限", "both": "上下限都有"}


def _spec(
    name: str,
    label: str,
    description: str,
    inputs: tuple[PortSpec, ...],
    outputs: tuple[PortSpec, ...],
    *params: ParamSpec,
) -> BlockSpec:
    return BlockSpec(
        f"labcontrol.continuous.{name}",
        label,
        _CATEGORY,
        description,
        inputs,
        outputs,
        params,
        SampleTime.continuous(),
    )


class Integrator(Block):
    """對時間積分，可限制輸出範圍。

    離散狀態記住每個元素停在哪一端：1 是上限、-1 是下限、0 是都沒有。它在一個時間步內不變，
    因此求解器在步長中間的試算不會時而積分、時而停止。
    """

    spec = _spec(
        "integrator",
        "積分",
        "輸出 = 初始值 + 輸入對時間的積分，可設定上下限",
        (PortSpec("u", "輸入", shape=None, feedthrough=False),),
        (PortSpec("y", "輸出", shape=None),),
        ParamSpec("initial_value", "初始值", 0.0, ParamKind.ARRAY, ndim=(0, 1, 2)),
        ParamSpec("limit", "限制", "none", ParamKind.CHOICE, choices=_LIMITS),
        ParamSpec("lower", "下限", -1.0, tunable=True, description="限制包含下限時使用"),
        ParamSpec("upper", "上限", 1.0, tunable=True, description="限制包含上限時使用"),
    )

    def prepare(self) -> None:
        limit = self.params["limit"]
        self._limited = limit != "none"
        self._lower = self.params["lower"] if limit in ("lower", "both") else -np.inf
        self._upper = self.params["upper"] if limit in ("upper", "both") else np.inf
        if self._lower >= self._upper:
            raise ParameterError(
                f"參數「下限」{self._lower:g} 沒有小於「上限」{self._upper:g}",
                fix="讓下限小於上限",
                block=self.name,
            )

    def output_shapes(self, input_shapes: tuple[Shape, ...]) -> tuple[Shape, ...]:
        initial, (shape,) = self.params["initial_value"].shape, input_shapes
        if () not in (initial, shape) and initial != shape:
            raise SignalError(
                f"輸入是{describe_shape(shape)}，與初始值的{describe_shape(initial)}不同",
                fix="讓初始值與輸入的維度相同，或其中一個改用純量",
                block=self.name,
                port="u",
            )
        return (initial or shape,)

    def initialize(self, context: InitContext) -> BlockState:
        initial = self.params["initial_value"]
        # 不在 prepare 檢查，否則執行中無法把上下限調到初始值以內。
        if np.any(initial < self._lower) or np.any(initial > self._upper):
            raise ParameterError(
                "參數「初始值」超出上下限", fix="把初始值改到上下限以內", block=self.name
            )
        (self._shape,) = self.output_shapes(context.input_shapes)
        x = np.broadcast_to(initial, self._shape).ravel()
        self._size = x.size
        return BlockState(x, np.zeros(x.size if self._limited else 0))

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        x = np.clip(xc, self._lower, self._upper) if self._limited else xc
        return (x.reshape(self._shape)[()],)

    def derivatives(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        rate = self._rate(u)
        if not self._limited:
            return rate
        # 停在上限時只能往下，停在下限時只能往上。
        return np.where(xd > 0, np.minimum(rate, 0), np.where(xd < 0, np.maximum(rate, 0), rate))

    def update(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        if not self._limited:
            return xd
        # 輸入往內時也算停在這一端；derivatives 只擋住往外的部分，離開後的下一步才恢復成 0。
        held = np.subtract(xc >= self._upper, xc <= self._lower, dtype=np.float64)
        return xd if np.array_equal(held, xd) else held

    def reset(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        # 去除超過上下限的部分，否則反向時要先抵消它才會離開。
        if not self._limited or (xc.min() >= self._lower and xc.max() <= self._upper):
            return xc
        return np.clip(xc, self._lower, self._upper)

    def zero_crossings(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        """每個上下限一組：停在該端時是往內的速度，否則是距離。"""
        values = []
        if np.isfinite(self._upper):
            values.append(np.where(xd > 0, -self._rate(u), self._upper - xc))
        if np.isfinite(self._lower):
            values.append(np.where(xd < 0, self._rate(u), xc - self._lower))
        return np.concatenate(values) if values else np.zeros(0)

    def _rate(self, u: Signals) -> np.ndarray:
        rate = np.ravel(u[0])
        return rate if rate.size == self._size else np.broadcast_to(rate, self._size)


class TransferFunction(TransferFunctionBlock):
    """以 s 的多項式表示的單輸入單輸出系統。

    第一個狀態就是輸出（不含直接饋通），因此變步長的容許誤差直接對應輸出，
    執行中調整係數時輸出也保持連續。
    """

    _improper_fix = "讓分母的次數不低於分子；需要微分時加上濾波，例如 s / (0.01 s + 1)"

    spec = _spec(
        "transfer_function",
        "轉移函數",
        "輸出 = 分子(s) / 分母(s) × 輸入，初始狀態為 0",
        (PortSpec("u", "輸入", feedthrough=False),),
        (PortSpec("y", "輸出"),),
        ParamSpec(
            "numerator",
            "分子",
            [1.0],
            ParamKind.ARRAY,
            tunable=True,
            description="係數由最高次排到常數項",
        ),
        ParamSpec(
            "denominator",
            "分母",
            [1.0, 1.0],
            ParamKind.ARRAY,
            tunable=True,
            description="係數由最高次排到常數項",
        ),
    )

    def initialize(self, context: InitContext) -> BlockState:
        return BlockState(np.zeros(len(self._a)))

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        return self._output(u, xc)

    def derivatives(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        return self._advance(u, xc)


class StateSpace(LinearBlock):
    """線性狀態方程式，可有多個輸入與輸出。"""

    spec = _spec(
        "state_space",
        "狀態空間",
        "x' = A x + B u，y = C x + D u",
        (PortSpec("u", "輸入", feedthrough=False),),
        (PortSpec("y", "輸出"),),
        ParamSpec("a", "A", [[-1.0]], ParamKind.ARRAY, ndim=(0, 2), tunable=True),
        ParamSpec("b", "B", [[1.0]], ParamKind.ARRAY, ndim=(0, 1, 2), tunable=True),
        ParamSpec("c", "C", [[1.0]], ParamKind.ARRAY, ndim=(0, 1, 2), tunable=True),
        ParamSpec("d", "D", 0.0, ParamKind.ARRAY, ndim=(0, 2), tunable=True),
        ParamSpec("initial_state", "初始狀態", 0.0, ParamKind.ARRAY, ndim=(0, 1)),
    )

    def prepare(self) -> None:
        a, b, c, d = (self.params[name] for name in "abcd")
        a, c = np.atleast_2d(a), np.atleast_2d(c)  # 一維的 C 是一列
        b = b[:, None] if b.ndim == 1 else np.atleast_2d(b)  # 一維的 B 是一行
        n = len(a)
        self._check("A", a, (n, n))
        self._check("B", b, (n, b.shape[1]))
        self._check("C", c, (len(c), n))
        shape = (len(c), b.shape[1])
        # 純量 0 代表整個矩陣都是 0。
        d = np.zeros(shape) if d.ndim == 0 and d == 0 else np.atleast_2d(d)
        self._check("D", d, shape)
        initial = self.params["initial_state"]
        if initial.shape not in ((), (n,)):
            raise ParameterError(
                f"參數「初始狀態」是{describe_shape(initial.shape)}，但 A 有 {n} 個狀態",
                fix=f"改用長度 {n} 的向量；填純量時套用到所有狀態",
                block=self.name,
            )
        self._set_matrices(a, b, c, d)

    def _check(self, name: str, matrix: np.ndarray, shape: tuple[int, int]) -> None:
        if matrix.shape != shape:
            raise ParameterError(
                f"參數「{name}」是{describe_shape(matrix.shape)}，應為{describe_shape(shape)}",
                fix="A 的列數與行數是狀態個數；B 每個狀態一列、每個輸入一行；"
                "C 每個輸出一列、每個狀態一行；D 每個輸出一列、每個輸入一行",
                block=self.name,
            )

    def initialize(self, context: InitContext) -> BlockState:
        return BlockState(np.broadcast_to(self.params["initial_state"], len(self._a)))

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        return self._output(u, xc)

    def derivatives(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        return self._advance(u, xc)


BLOCKS: tuple[type[Block], ...] = (Integrator, TransferFunction, StateSpace)
