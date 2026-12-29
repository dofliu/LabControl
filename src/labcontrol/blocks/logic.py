"""邏輯與路由模組：比較、邏輯、切換開關、合併、分解。

比較、邏輯與切換開關逐元素計算，純量可配合任何維度。邏輯與切換開關不提供零交越：
布林訊號改變的時刻，由產生它的模組負責停下。
"""

from __future__ import annotations

import operator
from collections.abc import Callable
from functools import reduce
from itertools import accumulate, pairwise
from typing import Any

import numpy as np

from labcontrol.core.block import Block, Signals, Units
from labcontrol.core.signals import Shape, SignalError, SignalKind, describe_shape
from labcontrol.core.signalunits import agree, same
from labcontrol.core.spec import BlockSpec, ParameterError, ParamKind, ParamSpec, PortSpec

_CATEGORY = "邏輯與路由"
_MAX_PORTS = 32
_TINY = np.finfo(np.float64).tiny
_BOOLEAN = SignalKind.BOOLEAN


def _port(name: str, label: str, kind: SignalKind = SignalKind.NUMBER) -> PortSpec:
    return PortSpec(name, label, kind, shape=None)


def _numbered(count: int, kind: SignalKind = SignalKind.NUMBER) -> tuple[PortSpec, ...]:
    return tuple(_port(f"u{i}", f"輸入 {i}", kind) for i in range(1, count + 1))


def _spec(
    name: str,
    label: str,
    description: str,
    inputs: tuple[PortSpec, ...],
    outputs: tuple[PortSpec, ...],
    *params: ParamSpec,
) -> BlockSpec:
    return BlockSpec(
        f"labcontrol.logic.{name}", label, _CATEGORY, description, inputs, outputs, params
    )


_KIND = ParamSpec(
    "kind",
    "訊號型別",
    "number",
    ParamKind.CHOICE,
    choices={k.value: k.label for k in (SignalKind.NUMBER, SignalKind.BOOLEAN)},
)

_COMPARISONS: dict[str, tuple[str, Callable[[Any, Any], Any]]] = {
    ">": ("大於", operator.gt),
    ">=": ("大於或等於", operator.ge),
    "<": ("小於", operator.lt),
    "<=": ("小於或等於", operator.le),
    "==": ("等於", operator.eq),
    "!=": ("不等於", operator.ne),
}


class Compare(Block):
    """比較兩個數值，輸出布林。"""

    spec = _spec(
        "compare",
        "比較",
        "逐元素比較兩個輸入，條件成立時輸出真",
        _numbered(2),
        (_port("y", "結果", _BOOLEAN),),
        ParamSpec(
            "operator",
            "運算子",
            ">",
            ParamKind.CHOICE,
            choices={symbol: label for symbol, (label, _) in _COMPARISONS.items()},
            tunable=True,
        ),
    )

    def prepare(self) -> None:
        self._compare = _COMPARISONS[self.params["operator"]][1]

    def infer_units(self, u: Units, p: Units) -> Units:
        agree(*u.values())  # 只檢查；輸出是布林
        return {}

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        return (self._compare(u[0], u[1]),)

    def zero_crossings(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        # 大小是差距，正負號跟隨輸出且不會是 0；求解器停下時，輸出一定已經改變。
        # 直接用差值的話，會停在兩者相等的時刻，而「大於」在該時刻還沒有成立。
        size = np.maximum(np.abs(u[0] - u[1]), _TINY)
        return np.ravel(np.where(self._compare(u[0], u[1]), size, -size))


_OPERATIONS: dict[str, tuple[str, Callable[[Any, Any], Any], bool]] = {
    # 顯示名稱、兩兩合併的運算、最後是否反相
    "and": ("且：全部為真", operator.and_, False),
    "or": ("或：至少一個為真", operator.or_, False),
    "nand": ("反且：不是全部為真", operator.and_, True),
    "nor": ("反或：全部為假", operator.or_, True),
    "xor": ("互斥或：真的個數是奇數", operator.xor, False),
    "xnor": ("反互斥或：真的個數是偶數", operator.xor, True),
    "not": ("反相：只有一個輸入", operator.and_, True),
}


class Logic(Block):
    """布林運算。"""

    spec = _spec(
        "logic",
        "邏輯",
        "對所有布林輸入逐元素做邏輯運算",
        _numbered(2, _BOOLEAN),
        (_port("y", "結果", _BOOLEAN),),
        ParamSpec(
            "operator",
            "運算",
            "and",
            ParamKind.CHOICE,
            choices={name: label for name, (label, _, _) in _OPERATIONS.items()},
            tunable=True,
        ),
        ParamSpec(
            "inputs",
            "輸入個數",
            2,
            ParamKind.INTEGER,
            minimum=2,
            maximum=_MAX_PORTS,
            description="運算是反相時不使用",
        ),
    )

    def prepare(self) -> None:
        _, self._combine, self._invert = _OPERATIONS[self.params["operator"]]

    def define_inputs(self) -> tuple[PortSpec, ...]:
        if self.params["operator"] == "not":
            return (_port("u", "輸入", _BOOLEAN),)
        return _numbered(self.params["inputs"], _BOOLEAN)

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        y = reduce(self._combine, u)
        return (np.logical_not(y) if self._invert else y,)


class Switch(Block):
    """依布林訊號選擇兩個輸入之一。"""

    spec = _spec(
        "switch",
        "切換開關",
        "控制訊號為真時輸出輸入 1，為假時輸出輸入 2",
        (_port("control", "控制", _BOOLEAN), *_numbered(2)),
        (_port("y", "輸出"),),
        _KIND,
    )

    def prepare(self) -> None:
        self._kind = SignalKind(self.params["kind"])

    def define_inputs(self) -> tuple[PortSpec, ...]:
        return (_port("control", "控制", _BOOLEAN), *_numbered(2, self._kind))

    def define_outputs(self) -> tuple[PortSpec, ...]:
        return (_port("y", "輸出", self._kind),)

    def infer_units(self, u: Units, p: Units) -> Units:
        return {"y": agree(u["u1"], u["u2"])}

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        return (np.where(*u)[()],)


class Merge(Block):
    """把多個純量或向量依序接成一個向量。"""

    spec = _spec(
        "merge",
        "合併",
        "把所有輸入依序接成一個向量",
        _numbered(2),
        (_port("y", "輸出"),),
        ParamSpec("inputs", "輸入個數", 2, ParamKind.INTEGER, minimum=1, maximum=_MAX_PORTS),
        _KIND,
    )

    def prepare(self) -> None:
        self._kind = SignalKind(self.params["kind"])

    def define_inputs(self) -> tuple[PortSpec, ...]:
        return _numbered(self.params["inputs"], self._kind)

    def define_outputs(self) -> tuple[PortSpec, ...]:
        return (_port("y", "輸出", self._kind),)

    def output_shapes(self, input_shapes: tuple[Shape, ...]) -> tuple[Shape, ...]:
        for port, shape in zip(self.input_ports, input_shapes, strict=True):
            if len(shape) > 1:
                raise SignalError(
                    f"輸入是{describe_shape(shape)}，不能合併",
                    fix="改接純量或向量",
                    block=self.name,
                    port=port.name,
                )
        return ((sum(shape[0] if shape else 1 for shape in input_shapes),),)

    def infer_units(self, u: Units, p: Units) -> Units:
        return {"y": same(u.values())}  # 一個向量只有一個單位；各元素不同時不指定

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        return (np.hstack(u),)


class Split(Block):
    """把一個向量依序分成多個輸出。"""

    spec = _spec(
        "split",
        "分解",
        "把向量依序分成多個純量或較短的向量",
        (PortSpec("u", "輸入", shape=(2,)),),
        (PortSpec("y1", "輸出 1"), PortSpec("y2", "輸出 2")),
        ParamSpec(
            "sizes",
            "各輸出的長度",
            [1, 1],
            ParamKind.ARRAY,
            minimum=1,
            description="長度 1 的輸出是純量",
        ),
        _KIND,
    )

    def prepare(self) -> None:
        sizes = self.params["sizes"]
        if len(sizes) > _MAX_PORTS or np.any(sizes != np.floor(sizes)):
            raise ParameterError(
                f"參數「各輸出的長度」的值「{sizes.tolist()}」不合規定",
                fix=f"每個輸出填一個正整數，共 1 到 {_MAX_PORTS} 個，例如 [2, 1]",
                block=self.name,
            )
        self._kind = SignalKind(self.params["kind"])
        self._sizes = [int(n) for n in sizes]
        self._parts = [
            start if stop - start == 1 else slice(start, stop)
            for start, stop in pairwise(accumulate(self._sizes, initial=0))
        ]

    def define_inputs(self) -> tuple[PortSpec, ...]:
        return (PortSpec("u", "輸入", self._kind, shape=(sum(self._sizes),)),)

    def define_outputs(self) -> tuple[PortSpec, ...]:
        return tuple(
            PortSpec(f"y{i}", f"輸出 {i}", self._kind, shape=() if n == 1 else (n,))
            for i, n in enumerate(self._sizes, 1)
        )

    def infer_units(self, u: Units, p: Units) -> Units:
        return {port.name: u["u"] for port in self.output_ports}

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        return tuple([u[0][part] for part in self._parts])


BLOCKS: tuple[type[Block], ...] = (Compare, Logic, Switch, Merge, Split)
