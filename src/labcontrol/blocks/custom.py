"""自訂模組：以使用者寫的 Python 函數計算輸出。

程式碼沒有隔離保護，擁有與本軟體相同的權限。因此建立、檢查與載入模型時只編譯，不執行；
真正執行只發生在 ``initialize``，而引擎只編譯使用者已同意執行的模型（``Model.approve_code``）。
"""

from __future__ import annotations

import math
import re
import warnings
from collections.abc import Callable, Mapping
from types import CodeType, TracebackType
from typing import Any

import numpy as np

from labcontrol.core.block import Block, BlockState, InitContext, Signals
from labcontrol.core.errors import LabControlError
from labcontrol.core.signals import Shape, describe_shape
from labcontrol.core.spec import BlockSpec, ParameterError, ParamKind, ParamSpec, PortSpec

_MAX_PORTS = 32
_FILENAME = "<自訂程式碼>"
_FUNCTION = "outputs"
_SIGNATURE = f"def {_FUNCTION}(t, u, p):"
_DEFAULT = f"""\
{_SIGNATURE}
    return p[0] * u[0]
"""


class CodeError(LabControlError):
    """自訂程式碼執行失敗。``line`` 是程式碼的行號；無法判斷時為 None。"""

    def __init__(self, reason: str, *, fix: str, block: str, line: int | None = None) -> None:
        super().__init__(reason, fix=fix, block=block)
        self.line = line


class PythonFunction(Block):
    """每次計算輸出時呼叫使用者定義的 ``outputs(t, u, p)``；沒有狀態。"""

    spec = BlockSpec(
        "labcontrol.custom.python_function",
        "Python 函數",
        "自訂",
        "以自行撰寫的 Python 函數由時間、輸入與參數計算輸出",
        (PortSpec("u1", "輸入 1", shape=None),),
        (PortSpec("y1", "輸出 1"),),
        (
            ParamSpec(
                "code",
                "程式碼",
                _DEFAULT,
                ParamKind.TEXT,
                description=f"須定義函數 {_FUNCTION}(t, u, p)",
                multiline=True,
            ),
            ParamSpec("inputs", "輸入個數", 1, ParamKind.INTEGER, minimum=0, maximum=_MAX_PORTS),
            ParamSpec(
                "sizes",
                "各輸出的長度",
                [1],
                ParamKind.ARRAY,
                minimum=0,
                description="1 是純量，2 以上是向量，0 是與輸入的維度相同",
            ),
            ParamSpec(
                "values",
                "參數值",
                [1.0],
                ParamKind.ARRAY,
                tunable=True,
                description="程式碼中的 p，由 p[0] 開始",
            ),
        ),
    )

    _source: str | None = None
    _function: Callable[..., Any] | None = None

    def prepare(self) -> None:
        sizes = self.params["sizes"]
        if len(sizes) > _MAX_PORTS or np.any(sizes != np.floor(sizes)):
            raise ParameterError(
                f"參數「各輸出的長度」的值「{sizes.tolist()}」不合規定",
                fix=f"每個輸出填一個不小於 0 的整數，共 1 到 {_MAX_PORTS} 個，例如 [1, 3]",
                block=self.name,
            )
        self._sizes = [int(n) for n in sizes]
        if self.params["code"] != self._source:  # 執行中調整參數值時不必重新編譯
            self._compiled = self._compile(self.params["code"])
            self._source = self.params["code"]

    def custom_code(self) -> str:
        return self.params["code"]

    def define_inputs(self) -> tuple[PortSpec, ...]:
        count = self.params["inputs"]
        return tuple(PortSpec(f"u{i}", f"輸入 {i}", shape=None) for i in range(1, count + 1))

    def define_outputs(self) -> tuple[PortSpec, ...]:
        shapes: dict[int, Shape | None] = {0: None, 1: ()}
        return tuple(
            PortSpec(f"y{i}", f"輸出 {i}", shape=shapes.get(n, (n,)))
            for i, n in enumerate(self._sizes, 1)
        )

    def output_shapes(self, input_shapes: tuple[Shape, ...]) -> tuple[Shape, ...]:
        if 0 in self._sizes:
            return super().output_shapes(input_shapes)
        return tuple(port.shape for port in self.output_ports)  # 各輸入的維度可以不同

    def tune(self, changes: Mapping[str, Any]) -> None:
        checked = self._check_params(changes)
        old, new = self.params["values"], checked.get("values")
        if new is not None and new.shape != old.shape:
            raise ParameterError(
                f"參數「參數值」有 {len(old)} 個，執行中不能改成 {len(new)} 個",
                fix="維持相同的個數，或停止模擬後再修改",
                block=self.name,
            )
        super().tune(changes)

    def initialize(self, context: InitContext) -> BlockState:
        self._shapes = self.output_shapes(context.input_shapes)
        # 每次開始模擬都重新執行一次，前一次留下的全域變數不會影響結果。
        namespace: dict[str, Any] = {"__name__": "labcontrol_custom", "np": np, "math": math}
        self._call(exec, self._compiled, namespace)
        function = namespace.get(_FUNCTION)
        if not callable(function):
            raise CodeError(
                f"程式碼沒有定義函數 {_FUNCTION}",
                fix=f"加入以「{_SIGNATURE}」開頭的函數",
                block=self.name,
            )
        self._function = function
        return BlockState()

    def outputs(self, t: float, u: Signals, xc: np.ndarray, xd: np.ndarray) -> Signals:
        assert self._function is not None  # 引擎一定先呼叫 initialize
        result = self._call(
            self._function, t, tuple([_read_only(x) for x in u]), self.params["values"]
        )
        count = len(self._shapes)
        if count == 1:
            return (self._check_output(result, 0),)
        if not isinstance(result, (tuple, list)) or len(result) != count:
            found = f"{len(result)} 個值" if isinstance(result, (tuple, list)) else _kind(result)
            raise CodeError(
                f"有 {count} 個輸出，但函數 {_FUNCTION} 回傳{found}",
                fix=f"依序回傳 {count} 個值，例如 return a, b",
                block=self.name,
            )
        return tuple([self._check_output(value, i) for i, value in enumerate(result)])

    def terminate(self) -> None:
        self._function = None  # 釋放程式碼持有的資料

    # --- 內部 ---

    def _compile(self, source: str) -> CodeType:
        """只檢查語法並編譯，不執行。"""
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # 例如字串中的 \d，不影響執行
                return compile(source, _FILENAME, "exec", dont_inherit=True)
        except SyntaxError as error:
            where = f"第 {error.lineno} 行" if error.lineno else ""
            raise ParameterError(
                f"參數「程式碼」{where}語法錯誤：{error.msg}{_quote(source, error.lineno)}",
                fix="修正這一行；括號或引號沒有成對時，錯誤可能在前面幾行",
                block=self.name,
            ) from error
        except (ValueError, MemoryError, RecursionError, OverflowError) as error:
            raise ParameterError(
                "參數「程式碼」含有無法處理的字元，或結構過深",
                fix="移除不可見的特殊字元，並簡化過長的算式",
                block=self.name,
            ) from error

    def _call(self, function: Callable[..., Any], *args: Any) -> Any:
        try:
            return function(*args)
        except (Exception, SystemExit) as error:  # exit() 不可關閉整個程式
            line = _last_line(error.__traceback__)
            if line is None:  # 還沒有進入使用者的程式碼，通常是函數的引數個數不符
                where, fix = "", f"確認函數以「{_SIGNATURE}」開頭"
            else:
                where, fix = f"第 {line} 行", "修正這一行，或檢查它使用的輸入與參數值"
            raise CodeError(
                f"自訂程式碼{where}發生例外（{_describe(error)}）"
                f"{_quote(self.params['code'], line)}",
                fix=fix,
                block=self.name,
                line=line,
            ) from error

    def _check_output(self, value: Any, index: int) -> Any:
        """轉成標準型別。一律複製，程式碼之後改動自己的陣列時不影響已輸出的訊號。"""
        shape = self._shapes[index]
        try:
            array = np.asarray(value)
        except ValueError:  # 各列長度不同
            array = np.asarray(None)
        if array.dtype.kind in "iuf" and array.shape == shape:
            return np.array(array, dtype=np.float64)[()]
        if array.dtype.kind not in "iuf":
            found, fix = _kind(value), "回傳數值或數值陣列；布林可用 float(...) 換成 0 或 1"
        else:
            found = describe_shape(array.shape)
            fix = "修改程式碼的回傳值，或參數「各輸出的長度」"
        raise CodeError(
            f"輸出「{self.output_ports[index].name}」需要{describe_shape(shape)}，"
            f"但函數 {_FUNCTION} 回傳{found}",
            fix=fix,
            block=self.name,
        )


def _read_only(value: Any) -> Any:
    """陣列改成唯讀，程式碼才不會改到其他模組的訊號。"""
    if not isinstance(value, np.ndarray):
        return value
    view = value.view()
    view.flags.writeable = False
    return view


def _kind(value: Any) -> str:
    if value is None:
        return " None（可能漏寫 return）"
    return f"型別 {type(value).__name__} 的值，不是數值"


def _describe(error: BaseException) -> str:
    try:
        text = " ".join(str(error).split())
    except Exception:  # 使用者自訂的例外可能連文字都無法產生
        text = ""
    text = text if len(text) <= 200 else f"{text[:200]}…"
    return f"{type(error).__name__}：{text}" if text else type(error).__name__


def _last_line(trace: TracebackType | None) -> int | None:
    """例外經過的最後一行自訂程式碼；錯誤發生在它呼叫的套件裡時，指出呼叫的那一行。"""
    line = None
    while trace is not None:
        if trace.tb_frame.f_code.co_filename == _FILENAME:
            line = trace.tb_lineno
        trace = trace.tb_next
    return line


def _quote(source: str, line: int | None) -> str:
    lines = re.split(r"\r\n|\r|\n", source)
    if line is None or not 1 <= line <= len(lines) or not lines[line - 1].strip():
        return ""
    return f"。這一行是：{lines[line - 1].strip()[:100]}"


BLOCKS: tuple[type[Block], ...] = (PythonFunction,)
