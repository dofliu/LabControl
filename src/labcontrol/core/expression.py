"""數學算式：只允許數字、變數、四則運算與列出的函數。

算式來自檔案或使用者輸入，因此不使用 ``eval``：先由 ``ast`` 解讀語法，再只轉換允許的部分。
"""

from __future__ import annotations

import ast
import math
import operator
import unicodedata
from collections.abc import Callable, Mapping
from types import MappingProxyType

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
