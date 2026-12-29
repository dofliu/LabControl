"""選擇和輸出一起記錄的命令或輸入。時域分析、PID 整定與系統識別共用。"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from PySide6.QtWidgets import QComboBox

from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.time_response_tool import commands_for, usual_command
from labcontrol.apps.workbench import Pick, SettingsError, element, picks
from labcontrol.core.errors import visible


class CommandBox(QComboBox):
    """``together`` 是在工作區一起選取的變數，優先當成命令。

    ``what`` 是錯誤說明中的稱呼，``nothing`` 是不選擇時的文字。``usual`` 由輸出、可以選擇的變數與
    ``together`` 決定一開始的選擇。
    """

    def __init__(
        self,
        every: Sequence[Variable | NamedSystem],
        together: Sequence[Variable],
        what: str,
        nothing: str,
        usual: Callable[[Variable, list[Pick], Sequence[Variable]], int | None] = usual_command,
    ) -> None:
        super().__init__()
        self._every = picks([v for v in every if isinstance(v, Variable)])
        self._together = tuple(together)
        self._what, self._nothing, self._usual = what, nothing, usual

    def list_for(self, output: Variable) -> None:
        """列出可以搭配 ``output`` 的命令；目前的選擇仍可使用時保留。不送出訊號。"""
        before: Pick | None = self.currentData()
        found = commands_for(output, self._every)
        self.blockSignals(True)
        self.clear()
        for pick in found:
            self.addItem(visible(pick.value.name), pick)
        self.addItem(self._nothing, None)
        kept = [i for i, pick in enumerate(found) if pick is before]
        index = kept[0] if kept else self._usual(output, found, self._together)
        self.setCurrentIndex(len(found) if index is None else index)
        self.blockSignals(False)

    def chosen(self, output: Variable, place: tuple[int, ...]) -> Pick | None:
        """選取的命令；和輸出是同一個元素時丟出錯誤。"""
        command: Pick | None = self.currentData()
        if command is not None and command.variable is output and command.index == place:
            name = element(output, place).name
            raise SettingsError(f"輸出與{self._what}都是「{name}」", fix=f"選擇另一個{self._what}")
        return command
