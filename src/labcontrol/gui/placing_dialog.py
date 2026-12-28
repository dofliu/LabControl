"""可以把設計的結果加入方塊圖的分析對話框。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from PySide6.QtWidgets import QDialogButtonBox, QWidget

from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.workbench import Outcome
from labcontrol.core.errors import LabControlError
from labcontrol.gui.analysis_dialog import AnalysisDialog


class PlacingDialog(AnalysisDialog):
    """``place`` 把模組加入方塊圖並回傳要顯示的說明，無法加入時丟出錯誤；省略時沒有這個按鈕。

    加入的模組是 ``Outcome.block``。需要另外說明時，改寫 ``_placed_note``。
    """

    def __init__(
        self,
        title: str,
        every: Sequence[Variable | NamedSystem],
        chosen: Variable | NamedSystem | None = None,
        parent: QWidget | None = None,
        place: Callable[[str, dict[str, Any]], str] | None = None,
    ) -> None:
        self._place = place
        super().__init__(title, every, chosen, parent)

    def _build(self, every: Sequence[Variable | NamedSystem]) -> None:
        super()._build(every)
        self.place_button = self.buttons.addButton(
            "加入方塊圖", QDialogButtonBox.ButtonRole.ActionRole
        )
        self.place_button.setToolTip("在主視窗的方塊圖加入相同設定的模組，須自行連接")
        self.place_button.setAutoDefault(False)
        self.place_button.setVisible(self._place is not None)
        self.place_button.clicked.connect(self.place_block)

    def _placed_note(self) -> str:
        """加入之後，接在說明後面的文字。"""
        return ""

    def refresh(self) -> None:
        self.place_button.setEnabled(False)
        super().refresh()

    def _show(self, outcome: Outcome) -> None:
        super()._show(outcome)
        self.place_button.setEnabled(outcome.block is not None)

    def place_block(self) -> None:
        if self._outcome is None or self._outcome.block is None or self._place is None:
            return
        try:
            text = self._place(*self._outcome.block)
        except LabControlError as error:
            self.message.show_text(str(error), problem=True)
            return
        note = self._placed_note()
        self.message.show_text(f"{text}\n{note}" if note else text)
