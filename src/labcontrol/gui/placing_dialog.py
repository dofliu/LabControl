"""可以把設計的結果加入方塊圖，或填入已有模組的分析對話框。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

from PySide6.QtWidgets import (
    QComboBox,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.redesign import Target
from labcontrol.apps.workbench import Outcome
from labcontrol.core.errors import LabControlError, visible
from labcontrol.gui.analysis_dialog import AnalysisDialog


class ExistingBlocks(NamedTuple):
    """方塊圖中已有的模組。

    ``find`` 由類型代號列出可以更新的模組。``update`` 接受路徑、類型代號與參數，更新後回傳要顯示的
    說明，不能更新時丟出錯誤。
    """

    find: Callable[[str], Sequence[Target]]
    update: Callable[[str, str, dict[str, Any]], str]


class PlacingDialog(AnalysisDialog):
    """``place`` 把模組加入方塊圖並回傳要顯示的說明，無法加入時丟出錯誤；省略時沒有這個按鈕。

    加入的模組是 ``Outcome.block``。需要另外說明時，改寫 ``_placed_note``。
    子類別以 ``updates`` 指定類型代號與名稱時，也可以更新 ``existing`` 中同一種模組的參數。
    """

    updates: tuple[str, str] | None = None

    def __init__(
        self,
        title: str,
        every: Sequence[Variable | NamedSystem],
        chosen: Variable | NamedSystem | None = None,
        parent: QWidget | None = None,
        place: Callable[[str, dict[str, Any]], str] | None = None,
        existing: ExistingBlocks | None = None,
    ) -> None:
        self._place, self._existing = place, existing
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

        self.target = QComboBox()
        self.target.setToolTip("方塊圖各層中相同種類的模組；子系統內的模組列出各層的名稱")
        self.target.currentIndexChanged.connect(self._show_update)
        self.update_button = QPushButton("更新參數")
        self.update_button.setToolTip("把增益與執行方式填入選取的模組；連線、上下限與其他設定不變")
        self.update_button.setAutoDefault(False)
        self.update_button.clicked.connect(self.update_block)
        self.update_row = QWidget()
        row = QHBoxLayout(self.update_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel("方塊圖中的模組"))
        row.addWidget(self.target, 1)
        row.addWidget(self.update_button)
        self.update_row.setVisible(self._existing is not None and self.updates is not None)
        layout = self.layout()
        assert isinstance(layout, QVBoxLayout)
        layout.insertWidget(1, self.update_row)
        self._list_targets()

    def _list_targets(self) -> None:
        """重新列出模組並保留選擇。只有一個時直接選取，不只一個時由使用者選擇，避免改錯模組。"""
        if self._existing is None or self.updates is None:
            return
        kind, label = self.updates
        found, chosen = self._existing.find(kind), self.target.currentData()
        self.target.blockSignals(True)
        self.target.clear()
        for item in found:
            self.target.addItem(visible(item.name), item.path)
        self.target.setPlaceholderText(
            "選擇要更新的模組" if found else f"沒有可以更新的「{label}」模組，可以加入新的"
        )
        only = 0 if len(found) == 1 else -1
        self.target.setCurrentIndex(only if chosen is None else self.target.findData(chosen))
        self.target.blockSignals(False)
        self.target.setEnabled(bool(found))
        self._show_update()

    def _show_update(self) -> None:
        ready = self._outcome is not None and self._outcome.block is not None
        self.update_button.setEnabled(ready and self.target.currentIndex() >= 0)

    def _placed_note(self) -> str:
        """加入之後，接在說明後面的文字。"""
        return ""

    def refresh(self) -> None:
        self.place_button.setEnabled(False)
        self.update_button.setEnabled(False)
        super().refresh()

    def _show(self, outcome: Outcome) -> None:
        super()._show(outcome)
        self.place_button.setEnabled(outcome.block is not None)
        self._show_update()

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
        self._list_targets()

    def update_block(self) -> None:
        path = self.target.currentData()
        if self._outcome is None or self._outcome.block is None or path is None:
            return
        assert self._existing is not None
        try:
            text = self._existing.update(path, *self._outcome.block)
        except LabControlError as error:
            self.message.show_text(str(error), problem=True)
            return
        self.message.show_text(text)
