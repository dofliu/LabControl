"""數學算式：只允許數字、變數、四則運算與列出的函數。

算式來自檔案或使用者輸入，因此不使用 ``eval``：先由 ``ast`` 解讀語法，再只轉換允許的部分。

直接呼叫時計算一個數值；``Expression.array`` 一次計算整個陣列，``Expression.derivatives``
另外算出對各變數的導數，供擬合等運算使用。
"""

from __future__ import annotations

import ast
import math
import operator
import unicodedata
from collections.abc import Callable, Iterable, Mapping
from types import MappingProxyType
from typing import Any

import numpy as np

from labcontrol.core.errors import LabControlError


def _spread(choose: Callable[..., float]) -> Callable[..., float]:
    """內建的 min 與 max 是否傳回 NaN 和引數的順序有關；改為有任何一個 NaN 就傳回 NaN。"""
    return lambda *values: math.nan if any(map(math.isnan, values)) else choose(values)


FUNCTIONS: Mapping[str, Callable[..., float]] = MappingProxyType(
    {
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "asin": math.asin,
        "acos": math.acos,
        "atan": math.atan,
        "atan2": math.atan2,
        "exp": math.exp,
        "log": math.log,  # 自然對數
        "log10": math.log10,
        "sqrt": math.sqrt,
        "hypot": math.hypot,
        "abs": math.fabs,
        "min": _spread(min),
        "max": _spread(max),
        "radians": math.radians,
        "degrees": math.degrees,
    }
)
CONSTANTS: Mapping[str, float] = MappingProxyType({"pi": math.pi})

# 函數接受的引數個數；None 表示沒有上限。
_COUNTS = {"atan2": (2, 2), "hypot": (2, 2), "min": (2, None), "max": (2, None)}
_LONGEST = 500  # 字數上限，避免過深的結構
_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: math.pow,  # ``**`` 遇到負數的分數次方會得到複數
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}

_ARRAYS: Mapping[str, Callable[..., np.ndarray]] = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "asin": np.arcsin,
    "acos": np.arccos,
    "atan": np.arctan,
    "atan2": np.arctan2,
    "exp": np.exp,
    "log": np.log,
    "log10": np.log10,
    "sqrt": np.sqrt,
    "hypot": np.hypot,
    "abs": np.abs,
    "min": np.minimum,
    "max": np.maximum,
    "radians": np.radians,
    "degrees": np.degrees,
}
# 只有一個引數的函數的導數；``x`` 是引數，``y`` 是函數值。
_SLOPES: Mapping[str, Callable[[np.ndarray, np.ndarray], Any]] = {
    "sin": lambda x, y: np.cos(x),
    "cos": lambda x, y: -np.sin(x),
    "tan": lambda x, y: 1 + y * y,
    "asin": lambda x, y: 1 / np.sqrt((1 - x) * (1 + x)),
    "acos": lambda x, y: -1 / np.sqrt((1 - x) * (1 + x)),
    "atan": lambda x, y: 1 / (1 + x * x),
    "exp": lambda x, y: y,
    "log": lambda x, y: 1 / x,
    "log10": lambda x, y: 1 / (x * math.log(10)),
    "sqrt": lambda x, y: 0.5 / y,
    "abs": lambda x, y: np.sign(x),
    "radians": lambda x, y: math.pi / 180,
    "degrees": lambda x, y: 180 / math.pi,
}

type _Term = Callable[[Mapping[str, float]], float]


class ExpressionError(LabControlError):
    """算式的寫法不合規定。"""


def normalize(text: str) -> str:
    """全形的數字與符號換成半形，並去除前後空白。"""
    text = unicodedata.normalize("NFKC", text)
    return text.replace("−", "-").replace("×", "*").replace("÷", "/").strip()


def is_variable_name(name: str) -> bool:
    """可以在算式中當成變數的名稱，可用中文；函數與常數的名稱除外。"""
    if name in FUNCTIONS or name in CONSTANTS or name != unicodedata.normalize("NFKC", name):
        return False
    try:
        return isinstance(ast.parse(name, mode="eval").body, ast.Name) and name.isidentifier()
    except (SyntaxError, ValueError):
        return False


class Expression:
    """一個算式。``names`` 是用到的變數。"""

    def __init__(self, text: str) -> None:
        self.text = normalize(text)
        self.names: frozenset[str] = frozenset()
        if not self.text:
            raise ExpressionError("算式是空白", fix="填入數字或算式，例如 0.5 或 x + 0.2")
        if len(self.text) > _LONGEST:
            raise ExpressionError(f"算式超過 {_LONGEST} 個字", fix="縮短算式")
        try:
            tree = ast.parse(self.text, mode="eval")
            self._term = self._build(tree.body)
            self._tree = tree.body  # 已確認只含允許的寫法
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            raise self._error("的寫法不正確", "檢查括號與運算符號，例如 2 * (x + 0.5)") from None

    def _error(self, reason: str, fix: str) -> ExpressionError:
        return ExpressionError(f"算式「{self.text}」{reason}", fix=fix)

    def __call__(self, values: Mapping[str, float]) -> float:
        """計算結果；除以 0、超出定義域或太大而無法計算時是 NaN。"""
        try:
            return self._term(values)
        except (ArithmeticError, ValueError):
            return math.nan

    def array(self, values: Mapping[str, Any]) -> np.ndarray:
        """一次計算整個陣列，各變數是純量或大小可以相容的陣列。

        每個元素和直接呼叫時相同：不能計算的元素是 NaN，不影響其他元素。
        """
        return self.derivatives(values, ())[0]

    def derivatives(
        self, values: Mapping[str, Any], names: Iterable[str]
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """計算結果，以及對 ``names`` 中各變數的偏導數。

        導數由微分公式逐步計算，不是有限差分，因此沒有截斷誤差。
        ``abs``、``min`` 與 ``max`` 在轉折點沒有導數，此時取其中一側或 0。
        """
        inputs = {name: np.asarray(values[name], np.float64) for name in self.names}
        shape = np.broadcast_shapes(*(value.shape for value in inputs.values()))
        with np.errstate(all="ignore"):
            work = _ArrayWork(inputs, frozenset(names))
            value, slopes = work.run(self._tree)
            value = np.where(work.failed, np.nan, value)
        zero = np.zeros(shape)
        return np.broadcast_to(value, shape).copy(), {
            name: np.broadcast_to(slopes.get(name, zero), shape).copy() for name in work.wanted
        }

    def _build(self, node: ast.expr) -> _Term:
        match node:
            case ast.Constant(value=int() | float() as value) if not isinstance(value, bool):
                try:
                    number = float(value)
                except OverflowError:
                    number = math.inf
                if not math.isfinite(number):
                    raise self._error("中的數字太大", "改用較小的數字")
                return lambda _: number
            case ast.Name(id=name) if name in CONSTANTS:
                constant = CONSTANTS[name]
                return lambda _: constant
            case ast.Name(id=name) if name in FUNCTIONS:
                raise self._error(f"中的函數 {name} 沒有引數", f"寫成 {name}(…)")
            case ast.Name(id=name):
                self.names |= {name}
                return lambda values: values[name]
            case ast.UnaryOp(op=op, operand=operand) if type(op) in _UNARY:
                apply, term = _UNARY[type(op)], self._build(operand)
                return lambda values: apply(term(values))
            case ast.BinOp(left=left, op=op, right=right) if type(op) in _BINARY:
                combine, a, b = _BINARY[type(op)], self._build(left), self._build(right)
                return lambda values: combine(a(values), b(values))
            case ast.Call(func=ast.Name(id=name), args=args, keywords=[]) if name in FUNCTIONS:
                least, most = _COUNTS.get(name, (1, 1))
                if len(args) < least or (most is not None and len(args) > most):
                    count = f"{least} 個" if most else f"至少 {least} 個"
                    raise self._error(f"中的函數 {name} 引數個數不對", f"填入{count}引數")
                function, terms = FUNCTIONS[name], [self._build(arg) for arg in args]
                return lambda values: function(*(term(values) for term in terms))
            case ast.Call(func=ast.Name(id=name)):
                raise self._error(f"中沒有函數 {name} 可用", f"可用的函數：{'、'.join(FUNCTIONS)}")
        raise self._error(
            "使用了不支援的寫法", "只使用數字、訊號名稱、+ - * / **、括號與 sin 等函數"
        )


type _Slopes = dict[str, np.ndarray]


class _ArrayWork:
    """以陣列計算一次算式，同時以連鎖律累積導數。沒有出現的變數，導數是 0，不放進 ``_Slopes``。

    ``failed`` 標示哪些元素在計算途中除以 0、超出定義域或太大。須另外記住，
    因為後面的計算可能得到看似正常的數值，例如 NaN 的 0 次方是 1。
    """

    def __init__(self, inputs: Mapping[str, np.ndarray], wanted: frozenset[str]) -> None:
        self.inputs, self.wanted = inputs, wanted
        self.failed: Any = False

    def run(self, node: ast.expr) -> tuple[np.ndarray, _Slopes]:
        match node:
            case ast.Constant(value=int() | float() as number):
                return np.float64(number), {}
            case ast.Name(id=name) if name in CONSTANTS:
                return np.float64(CONSTANTS[name]), {}
            case ast.Name(id=name):
                value = self.inputs[name]
                return value, {name: np.ones(value.shape)} if name in self.wanted else {}
            case ast.UnaryOp(op=op, operand=operand):
                value, slopes = self.run(operand)
                if isinstance(op, ast.UAdd):
                    return value, slopes
                return -value, {name: -slope for name, slope in slopes.items()}
            case ast.BinOp(left=left, op=op, right=right):
                return self._binary(op, *self.run(left), *self.run(right))
            case ast.Call(func=ast.Name(id=name), args=args):
                terms = [self.run(arg) for arg in args]
                if len(terms) == 1:
                    return self._single(name, *terms[0])
                result = terms[0]
                for term in terms[1:]:
                    result = self._pair(name, *result, *term)
                return result
        raise AssertionError(ast.dump(node))  # _build 已經拒絕其他寫法

    def _binary(
        self, op: ast.operator, a: np.ndarray, da: _Slopes, b: np.ndarray, db: _Slopes
    ) -> tuple[np.ndarray, _Slopes]:
        match op:
            case ast.Add():
                return a + b, _combined(da, 1.0, db, 1.0)
            case ast.Sub():
                return a - b, _combined(da, 1.0, db, -1.0)
            case ast.Mult():
                return a * b, _combined(da, b, db, a)
            case ast.Div():
                self.failed = self.failed | (b == 0)
                value = a / b
                return value, _combined(da, 1 / b, db, -value / b)
        value = self._checked(np.power(a, b), a, b)
        # 次方是 0 或底數是 0 時，公式會出現 0 乘以無限大，須直接使用極限值。
        by_a = np.where(b == 0, 0.0, b * np.power(a, b - 1)) if da else 0.0
        by_b = np.where((a == 0) & (b > 0), 0.0, value * np.log(a)) if db else 0.0
        return value, _combined(da, by_a, db, by_b)

    def _single(self, name: str, x: np.ndarray, dx: _Slopes) -> tuple[np.ndarray, _Slopes]:
        value = _ARRAYS[name](x)
        if name not in ("radians", "degrees"):  # 只是乘以常數，太大時和乘法相同，是無限大
            value = self._checked(value, x)
        slope = _SLOPES[name](x, value) if dx else 0.0
        return value, {key: slope * d for key, d in dx.items()}

    def _pair(
        self, name: str, a: np.ndarray, da: _Slopes, b: np.ndarray, db: _Slopes
    ) -> tuple[np.ndarray, _Slopes]:
        value = _ARRAYS[name](a, b)
        match name:
            case "min" | "max":
                first = a <= b if name == "min" else a >= b
                return value, _combined(da, first * 1.0, db, ~first * 1.0)
            case "hypot":
                value = self._checked(value, a, b)
                return value, _combined(da, a / value, db, b / value)
        size = np.hypot(a, b)  # atan2；分兩次相除，避免平方後溢位
        return value, _combined(da, b / size / size, db, -a / size / size)

    def _checked(self, value: np.ndarray, *args: np.ndarray) -> np.ndarray:
        """標示 ``math`` 會丟出例外的元素：由正常的引數得到 NaN 或無限大。"""
        nan, infinite = np.False_, np.False_
        for arg in args:
            nan, infinite = nan | np.isnan(arg), infinite | np.isinf(arg)
        self.failed = self.failed | (np.isnan(value) & ~nan) | (np.isinf(value) & ~nan & ~infinite)
        return value


def _combined(da: _Slopes, by_a: Any, db: _Slopes, by_b: Any) -> _Slopes:
    result = {name: by_a * d for name, d in da.items()}
    for name, d in db.items():
        result[name] = result[name] + by_b * d if name in result else by_b * d
    return result
