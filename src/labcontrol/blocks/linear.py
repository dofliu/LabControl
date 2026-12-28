"""連續與離散共用的線性系統：矩陣、埠與轉移函數的實現。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from labcontrol.core.block import Block, Signals
from labcontrol.core.model import Model
from labcontrol.core.signals import describe_shape
from labcontrol.core.spec import ParameterError, ParamKind, ParamSpec, PortSpec

if TYPE_CHECKING:
    from labcontrol.analysis.systems import LinearSystem

_SHAPES = (
    "A 的列數與行數是狀態個數；B 每個狀態一列、每個輸入一行；"
    "C 每個輸出一列、每個狀態一行；D 每個輸出一列、每個輸入一行"
)


class LinearBlock(Block):
    """y = C x + D u，A x + B u 由 ``_advance`` 計算；子類別在 ``prepare`` 呼叫 ``_set_matrices``。

    ``_advance`` 在連續模組是狀態的微分，在離散模組是下一個取樣時刻的狀態。
    只有一個輸入或輸出時，對應的埠是純量。
    """

    _order: int | None = None

    def _set_matrices(self, a: Any, b: Any, c: Any, d: Any) -> None:
        """``a``、``b``、``c``、``d`` 都是矩陣，大小已檢查。"""
        if self._order not in (None, len(a)):
            raise ParameterError(
                f"這次調整會讓狀態個數由 {self._order} 變成 {len(a)}",
                fix="停止模擬後再修改",
                block=self.name,
            )
        self._order = len(a)
        outputs, inputs = d.shape
        self._sizes = inputs, outputs
        self._direct = bool(np.any(d))
        self.matrices = a, b, c, d  # 供產生控制器程式使用，不可修改
        # 純量埠去掉該維度；np.dot 對純量、向量與矩陣都適用。
        self._a = a
        self._b = b[:, 0] if inputs == 1 else b
        self._c = c[0] if outputs == 1 else c
        d = d[:, 0] if inputs == 1 else d
        self._d = d[0] if outputs == 1 else d

    def define_inputs(self) -> tuple[PortSpec, ...]:
        n = self._sizes[0]
        return (PortSpec("u", "輸入", shape=() if n == 1 else (n,), feedthrough=self._direct),)

    def define_outputs(self) -> tuple[PortSpec, ...]:
        n = self._sizes[1]
        return (PortSpec("y", "輸出", shape=() if n == 1 else (n,)),)

    def _output(self, u: Signals, x: np.ndarray) -> Signals:
        y = np.dot(self._c, x)
        return (y + np.dot(self._d, u[0]) if self._direct else y,)

    def _advance(self, u: Signals, x: np.ndarray) -> np.ndarray:
        return np.dot(self._a, x) + np.dot(self._b, u[0])


def state_space_params(a: float) -> tuple[ParamSpec, ...]:
    """A、B、C、D 與初始狀態；``a`` 是 A 的預設值。"""
    return (
        ParamSpec("a", "A", [[a]], ParamKind.ARRAY, ndim=(0, 2), tunable=True),
        ParamSpec("b", "B", [[1.0]], ParamKind.ARRAY, ndim=(0, 1, 2), tunable=True),
        ParamSpec("c", "C", [[1.0]], ParamKind.ARRAY, ndim=(0, 1, 2), tunable=True),
        ParamSpec("d", "D", 0.0, ParamKind.ARRAY, ndim=(0, 2), tunable=True),
        ParamSpec("initial_state", "初始狀態", 0.0, ParamKind.ARRAY, ndim=(0, 1)),
    )


def read_matrices(block: Block) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """由參數 ``a``、``b``、``c``、``d`` 取得大小相符的矩陣。"""
    a, b, c, d = (block.params[name] for name in "abcd")
    a, c = np.atleast_2d(a), np.atleast_2d(c)  # 一維的 C 是一列
    b = b[:, None] if b.ndim == 1 else np.atleast_2d(b)  # 一維的 B 是一行
    n = len(a)
    check_matrix(block, "A", a, (n, n))
    check_matrix(block, "B", b, (n, b.shape[1]))
    check_matrix(block, "C", c, (len(c), n))
    shape = (len(c), b.shape[1])
    # 純量 0 代表整個矩陣都是 0。
    d = np.zeros(shape) if d.ndim == 0 and d == 0 else np.atleast_2d(d)
    check_matrix(block, "D", d, shape)
    return a, b, c, d


def check_matrix(
    block: Block, label: str, matrix: np.ndarray, shape: tuple[int, int], fix: str = _SHAPES
) -> None:
    if matrix.shape != shape:
        raise ParameterError(
            f"參數「{label}」是{describe_shape(matrix.shape)}，應為{describe_shape(shape)}",
            fix=fix,
            block=block.name,
        )


def read_vector(block: Block, name: str, size: int, what: str) -> np.ndarray:
    """參數 ``name`` 是純量或長度 ``size`` 的向量；純量套用到全部的元素。"""
    value = block.params[name]
    if value.shape not in ((), (size,)):
        label = next(p.label for p in block.spec.params if p.name == name)
        raise ParameterError(
            f"參數「{label}」是{describe_shape(value.shape)}，但{what}有 {size} 個",
            fix=f"改用長度 {size} 的向量；填純量時套用到全部",
            block=block.name,
        )
    return np.broadcast_to(value, size)


class StateSpaceBlock(LinearBlock):
    """由參數 A、B、C、D 組成的系統；參數須包含 ``state_space_params``。"""

    def prepare(self) -> None:
        a, b, c, d = read_matrices(self)
        self._initial = read_vector(self, "initial_state", len(a), "狀態")
        self.initial_state = self._initial  # 供產生控制器程式使用，不可修改
        self._set_matrices(a, b, c, d)


class TransferFunctionBlock(LinearBlock):
    """由參數 ``numerator`` 與 ``denominator`` 組成的單輸入單輸出系統，初始狀態為 0。

    採可觀測標準型，第一個狀態就是輸出（不含直接饋通）。
    """

    _improper_fix: ClassVar[str]

    def prepare(self) -> None:
        numerator = np.trim_zeros(self.params["numerator"], "f")
        denominator = np.trim_zeros(self.params["denominator"], "f")
        if not denominator.size:
            raise ParameterError(
                "參數「分母」全部是 0", fix="至少填入一個不為 0 的係數", block=self.name
            )
        order = denominator.size - 1
        if numerator.size > denominator.size:
            raise ParameterError(
                f"分子是 {numerator.size - 1} 次，高於分母的 {order} 次，無法實現",
                fix=self._improper_fix,
                block=self.name,
            )
        with np.errstate(all="ignore"):
            a = denominator[1:] / denominator[0]
            b = np.pad(numerator, (denominator.size - numerator.size, 0)) / denominator[0]
            d, b = b[0], b[1:] - b[0] * a
            matrix = np.eye(order, k=1)
            matrix[:, :1] -= a[:, None]
        if not (np.isfinite(d) and np.isfinite(matrix).all() and np.isfinite(b).all()):
            raise ParameterError(
                "分子與分母的係數相差太大，無法計算",
                fix="檢查係數；必要時拆成多個低階的轉移函數串接",
                block=self.name,
            )
        self._set_matrices(matrix, b[:, None], np.eye(1, order), np.array([[d]]))


def add_system(
    model: Model, system: LinearSystem, name: str | None = None, *, initial_state: Any = 0.0
) -> str:
    """把 ``analysis`` 得到的線性系統加入模型，回傳模組的識別碼。

    連續系統使用「狀態空間」，離散系統使用「離散狀態空間」，取樣週期和系統相同。
    """
    if not system.order:
        raise ParameterError("系統沒有狀態，只有固定的倍率", fix="改用增益模組")
    params: dict[str, Any] = {k: getattr(system, k) for k in "abcd"}
    params["initial_state"] = initial_state
    if system.sample_time is None:
        return model.add("labcontrol.continuous.state_space", name, params)
    params["period"] = system.sample_time
    return model.add("labcontrol.discrete.state_space", name, params)
