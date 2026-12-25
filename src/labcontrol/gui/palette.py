"""模組面板：依類別列出模組庫與使用者模組庫，可搜尋，並以拖放、按兩下或 Enter 加入方塊圖。"""

from __future__ import annotations

import html

from PySide6.QtCore import QMimeData, Qt, Signal
from PySide6.QtGui import QDrag, QKeyEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QLineEdit,
    QPlainTextEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from labcontrol.apps.catalog import USER_CATEGORY, catalog, matches, search, user_entries
from labcontrol.apps.userlibrary import UserLibrary
from labcontrol.core.errors import visible
from labcontrol.core.registry import BlockRegistry

BLOCK_MIME = "application/x-labcontrol-block"  # 內容是類型代號，或 ``user_key`` 產生的文字
_TYPE, _DETAILS = Qt.ItemDataRole.UserRole, Qt.ItemDataRole.UserRole + 1
_ENTER = (Qt.Key.Key_Return, Qt.Key.Key_Enter)
_DETAIL_LINES = 6


class _Tree(QTreeWidget):
    chosen = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.setHeaderHidden(True)
        self.setIndentation(14)
        self.setDragEnabled(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DragOnly)
        self.setAccessibleName("模組庫")
        # 不用 itemActivated：有些桌面環境按一下就會觸發。
        self.itemDoubleClicked.connect(lambda item, _: self.choose(item))

    def choose(self, item: QTreeWidgetItem | None) -> None:
        """要求加入模組；類別與停用的外掛沒有類型代號，不處理。"""
        if item is not None and item.data(0, _TYPE):
            self.chosen.emit(item.data(0, _TYPE))

    def startDrag(self, actions: Qt.DropAction) -> None:
        item = self.currentItem()
        if item is None or not item.data(0, _TYPE):
            return
        data = QMimeData()
        data.setData(BLOCK_MIME, item.data(0, _TYPE).encode())
        drag = QDrag(self)  # 不附圖片，放下的位置由畫布畫出
        drag.setMimeData(data)
        drag.exec(Qt.DropAction.CopyAction)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in _ENTER:
            if not event.isAutoRepeat():
                self.choose(self.currentItem())
        else:
            super().keyPressEvent(event)


class BlockPalette(QWidget):
    chosen = Signal(str)  # 要加入的模組，和 ``BLOCK_MIME`` 的內容相同

    def __init__(
        self,
        registry: BlockRegistry,
        library: UserLibrary | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText("搜尋模組")
        self.search_box.setClearButtonEnabled(True)
        self.search_box.setAccessibleName("搜尋模組")
        self.tree = _Tree()
        self.details = QPlainTextEdit()  # 只顯示純文字，外掛的內容不會被當成 HTML
        self.details.setReadOnly(True)
        self.details.setAccessibleName("模組說明")
        self.details.setFixedHeight(self.details.fontMetrics().lineSpacing() * _DETAIL_LINES + 12)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.search_box)
        layout.addWidget(self.tree, 1)
        layout.addWidget(self.details)

        self._entries = []
        self._items: dict[str, QTreeWidgetItem] = {}
        for category, entries in catalog(registry).items():
            group = self._add(self.tree, category)
            for entry in entries:
                self._entries.append(entry)
                item = self._add(group, entry.label, entry.details)
                item.setData(0, _TYPE, entry.type_id)
                self._items[entry.type_id] = item
        self._fixed = list(self._entries)  # 不會改變的部分；其餘是使用者模組
        self._user_group = self._add(self.tree, USER_CATEGORY)
        self._broken_group = self._add(self.tree, "")
        self._broken: list[tuple[QTreeWidgetItem, str]] = []  # 無法使用的模組檔與原因
        self._problems = [str(problem) for problem in registry.problems]
        self._disabled: list[QTreeWidgetItem] = []
        if self._problems:
            group = self._add(self.tree, f"停用的外掛（{len(self._problems)}）")
            self._disabled = [
                self._add(group, problem.plugin, str(problem)) for problem in registry.problems
            ]
        self.tree.expandAll()
        self._collapsed: list[QTreeWidgetItem] | None = None  # 搜尋前收起的類別；沒有搜尋時是 None

        self.tree.chosen.connect(self.chosen)
        self.tree.currentItemChanged.connect(self._show_details)
        self.search_box.textChanged.connect(self._search)
        self.search_box.returnPressed.connect(lambda: self.tree.choose(self.tree.currentItem()))
        self.show_library(library)

    def show_library(self, library: UserLibrary | None) -> None:
        """重新列出使用者模組庫；搜尋的文字與選取的模組不變。"""
        current = self.tree.currentItem()
        chosen = current.data(0, _TYPE) if current is not None else None
        for entry in self._entries[len(self._fixed) :]:
            del self._items[entry.type_id]
        self._user_group.takeChildren()
        self._broken_group.takeChildren()
        entries = [] if library is None else user_entries(library)
        problems = () if library is None else library.problems
        self._entries = [*self._fixed, *entries]
        for entry in entries:
            item = self._add(self._user_group, entry.label, entry.details)
            item.setData(0, _TYPE, entry.type_id)
            self._items[entry.type_id] = item
        self._broken_group.setText(0, f"無法使用的模組檔（{len(problems)}）")
        self._broken = [
            (self._add(self._broken_group, problem.reason, str(problem)), str(problem))
            for problem in problems
        ]
        self._search(self.search_box.text())
        if chosen in self._items and not self._items[chosen].isHidden():
            self.tree.setCurrentItem(self._items[chosen])

    def _add(self, parent, text: str, details: str = "") -> QTreeWidgetItem:
        item = QTreeWidgetItem(parent, [visible(text)])
        if details:
            item.setData(0, _DETAILS, visible(details))
            item.setToolTip(0, html.escape(visible(details)).replace("\n", "<br>"))
        else:  # 類別只用來分組
            item.setFlags(Qt.ItemFlag.ItemIsEnabled)
        return item

    @property
    def _groups(self) -> list[QTreeWidgetItem]:
        return [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]

    @property
    def shown(self) -> list[str]:
        """目前列出的模組的類型代號。"""
        return [type_id for type_id, item in self._items.items() if not item.isHidden()]

    def _search(self, query: str) -> None:
        searching = bool(query.strip())
        if searching and self._collapsed is None:
            self._collapsed = [group for group in self._groups if not group.isExpanded()]
        found = search(query, self._entries)
        kept = {entry.type_id for entry in found}
        for type_id, item in self._items.items():
            item.setHidden(type_id not in kept)
        for item, problem in (*zip(self._disabled, self._problems, strict=True), *self._broken):
            item.setHidden(not matches(query, problem))
        for group in self._groups:
            group.setHidden(all(group.child(i).isHidden() for i in range(group.childCount())))
        if searching:
            self.tree.expandAll()
        elif self._collapsed is not None:
            for group in self._collapsed:
                group.setExpanded(False)
            self._collapsed = None
        # 選取最符合的一項，按 Enter 就能加入。
        first = self._items[found[0].type_id] if searching and found else None
        self.tree.setCurrentItem(first)
        if first is not None:
            self.tree.scrollToItem(first)
        self._show_details()

    def _show_details(self, *_: object) -> None:
        item = self.tree.currentItem()
        text = item.data(0, _DETAILS) if item is not None else None
        if not text:
            text = "拖曳到右側的方塊圖，或按兩下加入。"
            if self.search_box.text().strip() and not self.shown:
                text = "沒有符合的模組。"
            if self._problems:
                text += f"\n有 {len(self._problems)} 個外掛停用，原因列在清單的最後。"
            if self._broken:
                text += f"\n有 {len(self._broken)} 個模組檔無法使用，原因列在清單的後面。"
        self.details.setPlainText(text)
