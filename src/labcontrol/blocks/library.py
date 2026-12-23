"""內建模組清單，以及包含外掛的完整模組庫。"""

from __future__ import annotations

from labcontrol.core.block import Block
from labcontrol.core.registry import BlockRegistry

# 只列已達到完成定義的模組。首批模組於 M1 加入。
BUILTIN_BLOCKS: tuple[type[Block], ...] = ()


def load_library() -> BlockRegistry:
    """建立模組庫。外掛有問題時仍會回傳，原因在 ``problems``；內建模組有問題則直接丟出錯誤。"""
    registry = BlockRegistry()
    registry.register(BUILTIN_BLOCKS)
    registry.load_plugins()
    return registry
