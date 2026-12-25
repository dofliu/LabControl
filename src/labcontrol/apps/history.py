"""模型的復原與重做：每次編輯後記下整個模型的內容，不依賴介面。"""

from __future__ import annotations

from typing import NamedTuple

from labcontrol.core.model import Model, ModelState

LIMIT = 100  # 可以復原的步數


class _Step(NamedTuple):
    label: str  # 這一步做了什麼；最早的內容沒有上一步，是空白
    state: ModelState


class ModelHistory:
    """一個模型的編輯紀錄。建立時的內容是最早可以回到的樣子。

    編輯之後呼叫 ``record``。用整個模型的內容而不是逐一定義反向操作，新增編輯功能時才不會漏掉復原。
    """

    def __init__(self, model: Model) -> None:
        self._model = model
        self._steps = [_Step("", model.state())]
        self._now = 0
        self._open = False  # 最後一步可以和下一次相同的操作合併

    def record(self, label: str, *, merge: bool = False) -> bool:
        """把目前的內容記為一步；沒有改變時不記，回傳 False。

        ``merge`` 表示延續上一次相同的操作，例如按住方向鍵，合併成一步。
        """
        state = self._model.state()
        if state.same_as(self._steps[self._now].state):
            return False
        keep = self._now + 1
        if merge and self._open and self._steps[self._now].label == label:
            keep -= 1
        self._steps = [*self._steps[:keep], _Step(label, state)][-LIMIT - 1 :]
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

    def rewires(self, offset: int) -> bool:
        """復原（-1）或重做（1）是否會改變模組或連線，而不只是位置。不能進行時為 False。"""
        step = self._peek(offset)
        return step is not None and not step.state.same_content(self._steps[self._now].state)

    def go(self, offset: int) -> bool:
        """復原（-1）或重做（1）一步；不能進行時回傳 False。"""
        step = self._peek(offset)
        if step is None:
            return False
        self._model.reset(step.state)
        self._now += offset
        self._open = False
        return True

    def _peek(self, offset: int) -> _Step | None:
        index = self._now + offset
        return self._steps[index] if 0 <= index < len(self._steps) else None
