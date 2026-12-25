"""模型的復原與重做：每次編輯後記下整個模型的內容與模擬設定，不依賴介面。"""

from __future__ import annotations

from types import MappingProxyType
from typing import NamedTuple

from labcontrol.apps.levels import Moves, reversed_moves
from labcontrol.core.model import Model, ModelState
from labcontrol.core.modelfile import SimulationSettings

LIMIT = 100  # 可以復原的步數
_STILL: Moves = MappingProxyType({})


class _Step(NamedTuple):
    label: str  # 這一步做了什麼；最早的內容沒有上一步，是空白
    state: ModelState
    settings: SimulationSettings
    level: tuple[str, ...] | None = None  # 在哪一層編輯；和模型的內容無關時是 None
    moves: Moves = _STILL  # 這一步改變了哪些模組的路徑

    def same_content(self, other: _Step) -> bool:
        """位置以外的內容是否相同。"""
        return self.state.same_content(other.state) and self.settings == other.settings


class ModelHistory:
    """一個模型的編輯紀錄。建立時的內容是最早可以回到的樣子。

    編輯之後呼叫 ``record``。用整個模型的內容而不是逐一定義反向操作，新增編輯功能時才不會漏掉復原。
    ``settings`` 是目前的模擬設定，和模型存在同一個檔案，因此共用紀錄；修改後同樣呼叫 ``record``。
    """

    def __init__(self, model: Model, settings: SimulationSettings | None = None) -> None:
        self._model = model
        self.settings = settings or SimulationSettings()
        self._steps = [_Step("", model.state(), self.settings)]
        self._now = 0
        self._open = False  # 最後一步可以和下一次相同的操作合併

    def record(
        self,
        label: str,
        *,
        merge: bool = False,
        level: tuple[str, ...] | None = None,
        moves: Moves = _STILL,
    ) -> bool:
        """把目前的內容記為一步；沒有改變時不記，回傳 False。

        ``merge`` 表示延續上一次相同的操作，例如按住方向鍵，合併成一步。
        ``level`` 是編輯的子系統的路徑，最上層是空的；復原時才能回到那一層。
        ``moves`` 是因此改變的路徑，使用路徑的其他資料（例如面板的綁定）才能跟著復原。
        """
        step = _Step(label, self._model.state(), self.settings, level, moves)
        now = self._steps[self._now]
        if step.state.same_as(now.state) and step.settings == now.settings:
            return False
        keep = self._now + 1
        if merge and self._open and (now.label, now.level) == (label, level):
            keep -= 1
        self._steps = [*self._steps[:keep], step][-LIMIT - 1 :]
        self._now = len(self._steps) - 1
        self._open = True
        return True

    @property
    def undo_label(self) -> str | None:
        """下一次復原會取消的操作；不能復原時為 None。"""
        return self._steps[self._now].label if self._now > 0 else None

    @property
    def redo_label(self) -> str | None:
        step = self._peek(1)
        return None if step is None else step.label

    def level(self, offset: int) -> tuple[str, ...] | None:
        """下一次復原（-1）或重做（1）的操作是在哪一層進行的；不屬於任何一層時為 None。"""
        step = self._steps[self._now] if offset < 0 else self._peek(1)
        return None if step is None else step.level

    def moves(self, offset: int) -> Moves:
        """下一次復原（-1）或重做（1）會改變的路徑。"""
        step = self._steps[self._now] if offset < 0 else self._peek(1)
        if step is None:
            return _STILL
        return reversed_moves(step.moves) if offset < 0 else step.moves

    def rewires(self, offset: int) -> bool:
        """復原（-1）或重做（1）是否會改變位置以外的內容，包含模擬設定。不能進行時為 False。"""
        step = self._peek(offset)
        return step is not None and not step.same_content(self._steps[self._now])

    def go(self, offset: int) -> bool:
        """復原（-1）或重做（1）一步；不能進行時回傳 False。"""
        step = self._peek(offset)
        if step is None:
            return False
        self._model.reset(step.state)
        self.settings = step.settings
        self._now += offset
        self._open = False
        return True

    def _peek(self, offset: int) -> _Step | None:
        index = self._now + offset
        return self._steps[index] if 0 <= index < len(self._steps) else None
