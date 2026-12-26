"""連續與離散共用的線性系統：矩陣、埠與轉移函數的實現。"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np

from labcontrol.core.block import Block, Signals
from labcontrol.core.spec import ParameterError, PortSpec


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
