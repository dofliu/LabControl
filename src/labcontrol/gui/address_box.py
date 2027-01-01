"""選擇或輸入裝置的位置，例如連接埠。"""

from __future__ import annotations

from collections.abc import Iterable

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QComboBox

from labcontrol.core.errors import visible
from labcontrol.io.drivers import Target


class AddressBox(QComboBox):
    def __init__(self, label: str) -> None:
        super().__init__()
        self.setAccessibleName(label)
        self.setEditable(True)
        self.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.setCompleter(None)  # 自動補完可能把 COM1 變成 COM10
        self.lineEdit().setPlaceholderText(f"選擇或輸入{label}")
        self.setMinimumWidth(260)

    @property
    def place(self) -> str:
        """目前的位置。清單中的項目含有說明，因此須換回位置。"""
        text = self.currentText()
        index = self.findText(text, Qt.MatchFlag.MatchExactly)
        return text.strip() if index < 0 else self.itemData(index)

    def show_targets(self, targets: Iterable[Target]) -> None:
        """換成新的清單，保留目前的位置。"""
        address = self.place
        with QSignalBlocker(self):
            self.clear()
            for target in targets:
                text = "：".join(filter(None, (target.address, target.description)))
                self.addItem(visible(text), target.address)
            index = self.findData(address) if address else -1
            self.setCurrentIndex(index)
            if index < 0:
                self.setEditText(address)
