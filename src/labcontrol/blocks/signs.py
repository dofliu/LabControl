"""以一串符號決定輸入個數與每個輸入的運算，供加減、乘除與物理元件共用。"""

from __future__ import annotations

from collections.abc import Iterable

from labcontrol.core.block import Block
from labcontrol.core.spec import ParameterError, PortSpec

MAX_INPUTS = 32
_MARKS = {"-": "−", "*": "×", "/": "÷"}


def read_symbols(block: Block, param: str, allowed: str, *, minimum: int = 1) -> str:
    """檢查並回傳參數 ``param`` 的符號，每個輸入一個。"""
    text = block.params[param]
    if not minimum <= len(text) <= MAX_INPUTS or set(text) - set(allowed):
        spec = next(p for p in block.spec.params if p.name == param)
        raise ParameterError(
            f"參數「{spec.label}」的值「{text}」不合規定",
            fix=f"每個輸入填一個半形符號 {' 或 '.join(allowed)}，"
            f"共 {minimum} 到 {MAX_INPUTS} 個，不可有空格，例如 {spec.default or allowed[0]}",
            block=block.name,
        )
    return text


def mark(ports: Iterable[PortSpec], symbols: str, port: str) -> str:
    """方塊圖上 ``port`` 的符號；符號依序對應最前面的埠，其餘的埠是空字串。"""
    symbol = dict(zip((p.name for p in ports), symbols, strict=False)).get(port, "")
    return _MARKS.get(symbol, symbol)
