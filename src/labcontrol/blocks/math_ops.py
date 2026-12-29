"""數學模組：加減、乘除、增益、絕對值、最大最小、數學函數。

都是逐元素運算，純量可配合任何維度。除以零與超出定義域依 IEEE 754 得到無限大或 NaN，
不會停止模擬；進入積分等狀態時，由引擎停止並指出最先出現的模組。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import reduce
from itertools import combinations
from typing import Any, ClassVar

import numpy as np

from labcontrol.core.block import Block, Signals, Units
from labcontrol.core.signals import Shape, SignalError, describe_shape
from labcontrol.core.signalunits import UNITLESS, Known, agree, multiply, total, unitless
from labcontrol.core.spec import BlockSpec, ParameterError, ParamKind, ParamSpec, PortSpec

_CATEGORY = "數學"
_MAX_INPUTS = 32
_U = PortSpec("u", "輸入", shape=None)
_Y = PortSpec("y", "輸出", shape=None)


def _inputs(*labels: str) -> tuple[PortSpec, ...]:
    return tuple(PortSpec(f"u{i}", label, shape=None) for i, label in enumerate(labels, 1))


def _numbered(count: int) -> tuple[PortSpec, ...]:
    return _inputs(*(f"輸入 {i}" for i in range(1, count + 1)))


def _spec(
    name: str, label: str, description: str, inputs: tuple[PortSpec, ...], *params: ParamSpec
) -> BlockSpec:
    return BlockSpec(
        f"labcontrol.math.{name}", label, _CATEGORY, description, inputs, (_Y,), params
    )


class _Chain(Block):
    """以一串符號決定輸入個數與每個輸入的運算，由左到右計算。"""

    param: ClassVar[str]
    symbols: ClassVar[str]

    def prepare(self) -> None:
        text = self.params[self.param]
        if not 1 <= len(text) <= _MAX_INPUTS or set(text) - set(self.symbols):
            label = next(p.label for p in self.spec.params if p.name == self.param)
            raise ParameterError(
                f"參數「{label}」的值「{text}」不合規定",
                fix=f"每個輸入填一個半形符號 {' 或 '.join(self.symbols)}，"
                f"共 1 到 {_MAX_INPUTS} 個，不可有空格，例如 {self.spec.params[0].default}",
                block=self.name,
            )
        self._first, *self._rest = text

    def define_inputs(self) -> tuple[PortSpec, ...]:
        # 符號不寫進埠的名稱，否則執行中改符號會被當成更換埠。
        return _numbered(len(self.params[self.param]))

    def port_mark(self, port: str) -> str:
        symbols = dict(
            zip((p.name for p in self.input_ports), self.params[self.param], strict=True)
        )
        return {"-": "−", "*": "×", "/": "÷"}.get(symbol := symbols.get(port, ""), symbol)


class Sum(_Chain):
    """多個輸入相加或相減。"""

    param = "signs"
    symbols: ClassVar[str] = "+-"
    spec = _spec(
        "sum",
        "加減",
        "依正負號把所有輸入相加或相減",
        _numbered(2),
        ParamSpec("signs", "正負號", "++", ParamKind.TEXT, tunable=True),
    )

    def infer_units(self, u: Units, p: Units) -> Units:
        signs = (1 if sign == "+" else -1 for sign in self.params["signs"])
        return {"y": total(*zip(signs, u.values(), strict=True))}

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        y = u[0] if self._first == "+" else -u[0]
        for sign, value in zip(self._rest, u[1:], strict=True):
            y = y + value if sign == "+" else y - value
        return (y,)


class Product(_Chain):
    """多個輸入相乘或相除。"""

    param = "operations"
    symbols: ClassVar[str] = "*/"
    spec = _spec(
        "product",
        "乘除",
        "依運算符號把所有輸入逐元素相乘或相除",
        _numbered(2),
        ParamSpec("operations", "運算符號", "**", ParamKind.TEXT, tunable=True),
    )

    def infer_units(self, u: Units, p: Units) -> Units:
        powers = (1 if operation == "*" else -1 for operation in self.params["operations"])
        return {"y": multiply(*zip(u.values(), powers, strict=True))}

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        y = u[0] if self._first == "*" else 1.0 / u[0]
        for operation, value in zip(self._rest, u[1:], strict=True):
            y = y * value if operation == "*" else y / value
        return (y,)


class Gain(Block):
    """乘上固定的倍率。"""

    spec = _spec(
        "gain",
        "增益",
        "輸出 = 增益 × 輸入（逐元素）",
        (_U,),
        ParamSpec("gain", "增益", 1.0, ParamKind.ARRAY, ndim=(0, 1, 2), tunable=True),
    )

    def prepare(self) -> None:
        self._gain = self.params["gain"][()]

    def define_outputs(self) -> tuple[PortSpec, ...]:
        # 增益是陣列時決定了輸出維度；寫在埠上，執行中改變維度的調整才會被拒絕。
        shape = self.params["gain"].shape
        return (PortSpec("y", "輸出", shape=shape or None),)

    def output_shapes(self, input_shapes: tuple[Shape, ...]) -> tuple[Shape, ...]:
        gain, (shape,) = self.params["gain"].shape, input_shapes
        if () not in (gain, shape) and gain != shape:
            raise SignalError(
                f"輸入是{describe_shape(shape)}，與增益的{describe_shape(gain)}不同",
                fix="讓增益與輸入的維度相同，或其中一個改用純量",
                block=self.name,
                port="u",
            )
        return (gain or shape,)

    def infer_units(self, u: Units, p: Units) -> Units:
        return {"y": multiply((p["gain"], 1), (u["u"], 1))}

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        return (self._gain * u[0],)


class Abs(Block):
    """絕對值。"""

    spec = _spec("abs", "絕對值", "輸出 = |輸入|", (_U,))

    def infer_units(self, u: Units, p: Units) -> Units:
        return {"y": u["u"]}

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        return (np.abs(u[0]),)

    def zero_crossings(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        return np.ravel(u[0])  # 斜率在此改變


class MinMax(Block):
    """各輸入之中的最大值或最小值。"""

    spec = _spec(
        "minmax",
        "最大最小",
        "逐元素比較所有輸入，輸出最大值或最小值",
        _numbered(2),
        ParamSpec(
            "function",
            "運算",
            "max",
            ParamKind.CHOICE,
            choices={"max": "最大值", "min": "最小值"},
            tunable=True,
        ),
        ParamSpec("inputs", "輸入個數", 2, ParamKind.INTEGER, minimum=2, maximum=_MAX_INPUTS),
    )

    def prepare(self) -> None:
        self._select = np.maximum if self.params["function"] == "max" else np.minimum
        self._pairs = tuple(combinations(range(self.params["inputs"]), 2))

    def define_inputs(self) -> tuple[PortSpec, ...]:
        return _numbered(self.params["inputs"])

    def infer_units(self, u: Units, p: Units) -> Units:
        return {"y": agree(*u.values())}

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        return (reduce(self._select, u),)

    def zero_crossings(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        # 任兩個輸入交叉時，最大或最小的輸入可能換人。
        return np.concatenate([np.ravel(u[i] - u[j]) for i, j in self._pairs])


def _integer_crossing(x: Any) -> Any:
    """在每個整數剛好為 0 並變號的三角波。不用 sin(πx)，因為它在整數處不會剛好為 0。"""
    r = np.mod(x, 2.0)
    return np.where(r < 0.5, r, np.where(r < 1.5, 1.0 - r, r - 2.0))


def _round(x: Any) -> Any:
    """四捨五入，剛好一半時遠離 0。不用 floor(x + 0.5)，因為相加的捨入會使結果差 1。"""
    whole = np.trunc(x)
    return whole + np.sign(x) * (np.abs(x - whole) >= 0.5)


def _ratio(*u: Known) -> Known:
    """輸入與輸出都沒有單位的函數。"""
    for unit in u:
        unitless(unit)
    return UNITLESS


def _power(base: Known, exponent: Known) -> Known:
    unitless(exponent)
    # 有單位的底數，結果的單位隨指數的數值改變。
    return UNITLESS if base is not None and base.text == "1" else None


@dataclass(frozen=True)
class _Function:
    label: str
    compute: Callable[..., Any]
    # 輸出或斜率不連續處變號的函數。
    crossing: Callable[..., Any] | None = None
    inputs: tuple[PortSpec, ...] = (_U,)
    unit: str | None = None  # 輸出的單位
    infer: Callable[..., Known] = _ratio  # 由輸入的單位推導輸出的單位；``unit`` 有值時只用來檢查


_ANGLE = (PortSpec("u", "角度", shape=None, unit="rad"),)


def _root(u: Known) -> Known:
    return multiply((u, 0.5))


_FUNCTIONS = {
    "sqrt": _Function("平方根", np.sqrt, infer=_root),
    "signed_sqrt": _Function(
        "保留正負號的平方根", lambda u: np.sign(u) * np.sqrt(np.abs(u)), lambda u: u, infer=_root
    ),
    "square": _Function("平方", np.square, infer=lambda u: multiply((u, 2))),
    "pow": _Function("次方", np.power, inputs=_inputs("底數", "指數"), infer=_power),
    "exp": _Function("指數 e^u", np.exp),
    "log": _Function("自然對數", np.log),
    "log10": _Function("常用對數", np.log10),
    "sin": _Function("正弦", np.sin, inputs=_ANGLE),
    "cos": _Function("餘弦", np.cos, inputs=_ANGLE),
    "tan": _Function("正切", np.tan, inputs=_ANGLE),
    "asin": _Function("反正弦", np.arcsin, unit="rad"),
    "acos": _Function("反餘弦", np.arccos, unit="rad"),
    "atan": _Function("反正切", np.arctan, unit="rad"),
    "atan2": _Function(
        "四象限反正切", np.arctan2, lambda y, x: y, _inputs("y 座標", "x 座標"), "rad", agree
    ),
    "sinh": _Function("雙曲正弦", np.sinh),
    "cosh": _Function("雙曲餘弦", np.cosh),
    "tanh": _Function("雙曲正切", np.tanh),
    "hypot": _Function("平方和的平方根", np.hypot, inputs=_numbered(2), infer=agree),
    "mod": _Function(
        "餘數",
        np.mod,
        lambda a, b: _integer_crossing(a / b),
        _inputs("被除數", "除數"),
        infer=agree,
    ),
    "sign": _Function("正負號", np.sign, lambda u: u, infer=lambda u: UNITLESS),
    "round": _Function("四捨五入", _round, lambda u: _integer_crossing(u - 0.5), infer=agree),
    "floor": _Function("無條件捨去（往負方向）", np.floor, _integer_crossing, infer=agree),
    "ceil": _Function("無條件進位（往正方向）", np.ceil, _integer_crossing, infer=agree),
}


class MathFunction(Block):
    """常用的單輸入與雙輸入函數。"""

    spec = _spec(
        "function",
        "數學函數",
        "計算選定的函數；次方、四象限反正切、平方和的平方根與餘數有兩個輸入",
        (_U,),
        # 不能在執行中更換，因為埠與零交越的個數會改變。
        ParamSpec(
            "function",
            "函數",
            "sqrt",
            ParamKind.CHOICE,
            choices={name: f.label for name, f in _FUNCTIONS.items()},
        ),
    )

    def prepare(self) -> None:
        self._function = _FUNCTIONS[self.params["function"]]

    def define_inputs(self) -> tuple[PortSpec, ...]:
        return self._function.inputs

    def define_outputs(self) -> tuple[PortSpec, ...]:
        return (PortSpec("y", "輸出", shape=None, unit=self._function.unit),)

    def infer_units(self, u: Units, p: Units) -> Units:
        return {"y": self._function.infer(*u.values())}

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        return (self._function.compute(*u),)

    def zero_crossings(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> np.ndarray:
        crossing = self._function.crossing
        return np.zeros(0) if crossing is None else np.ravel(crossing(*u))


BLOCKS: tuple[type[Block], ...] = (Sum, Product, Gain, Abs, MinMax, MathFunction)
