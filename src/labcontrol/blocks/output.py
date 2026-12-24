"""輸出模組：示波器資料、終端、記錄到工作區。

模組只說明要記錄什麼；實際的記錄由引擎在主要時間步進行，結果由 ``Simulation.result`` 取得。
"""

from __future__ import annotations

from keyword import iskeyword

from labcontrol.core.block import Block, Recording
from labcontrol.core.spec import BlockSpec, ParameterError, ParamKind, ParamSpec, PortSpec

_CATEGORY = "輸出與顯示"
_MAX_PORTS = 32


def _any(name: str, label: str) -> PortSpec:
    return PortSpec(name, label, kind=None, shape=None)


_STORAGE = (
    ParamSpec(
        "every",
        "抽樣間隔",
        1,
        ParamKind.INTEGER,
        minimum=1,
        description="每幾個取樣時刻記錄一筆",
    ),
    ParamSpec(
        "limit",
        "筆數上限",
        1_000_000,
        ParamKind.INTEGER,
        minimum=1,
        maximum=100_000_000,
    ),
    ParamSpec(
        "keep",
        "達上限時",
        "latest",
        ParamKind.CHOICE,
        choices={"latest": "保留最新的資料", "first": "保留最早的資料"},
    ),
)


def _spec(
    name: str, label: str, description: str, inputs: tuple[PortSpec, ...], *params: ParamSpec
) -> BlockSpec:
    return BlockSpec(
        f"labcontrol.output.{name}", label, _CATEGORY, description, inputs, params=params
    )


class Scope(Block):
    """把多個訊號記錄在同一個時間軸上，供畫圖使用。"""

    spec = _spec(
        "scope",
        "示波器資料",
        "記錄一到多個訊號，供畫圖與分析使用",
        (_any("u1", "輸入 1"),),
        ParamSpec("inputs", "輸入個數", 1, ParamKind.INTEGER, minimum=1, maximum=_MAX_PORTS),
        *_STORAGE,
    )

    def define_inputs(self) -> tuple[PortSpec, ...]:
        return tuple(_any(f"u{i}", f"輸入 {i}") for i in range(1, self.params["inputs"] + 1))

    def define_recording(self) -> Recording:
        p = self.params
        return Recording(p["limit"], p["keep"], p["every"])


class ToWorkspace(Block):
    """以變數名稱記錄一個訊號。"""

    spec = _spec(
        "to_workspace",
        "記錄到工作區",
        "以指定的變數名稱記錄一個訊號",
        (_any("u", "輸入"),),
        ParamSpec("variable", "變數名稱", "data", ParamKind.TEXT),
        *_STORAGE,
    )

    def prepare(self) -> None:
        name = self.params["variable"]
        if not name.isidentifier() or iskeyword(name):
            raise ParameterError(
                f"參數「變數名稱」的值「{name}」不能當成變數名稱",
                fix="只用文字、數字與底線，不可以數字開頭、含空白，或使用 Python 保留字",
                block=self.name,
            )

    def define_recording(self) -> Recording:
        p = self.params
        return Recording(p["limit"], p["keep"], p["every"], p["variable"])


class Terminator(Block):
    """接收不使用的訊號，不做任何事。"""

    spec = _spec(
        "terminator", "終端", "接收不使用的訊號，消除輸出沒有使用的警告", (_any("u", "輸入"),)
    )


BLOCKS: tuple[type[Block], ...] = (Scope, Terminator, ToWorkspace)
