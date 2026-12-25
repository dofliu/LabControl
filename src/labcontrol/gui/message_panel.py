"""視窗下方的訊息：集中列出問題，並可跳到有問題的模組。不認識模型，只發出模組的路徑。"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QAction, QGuiApplication, QKeySequence, QMouseEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QStyle,
    QVBoxLayout,
    QWidget,
)

from labcontrol.apps.checking import Notice
from labcontrol.core.model import Severity
from labcontrol.gui.labels import plain_label

_ICONS = {
    Severity.ERROR: QStyle.StandardPixmap.SP_MessageBoxCritical,
    Severity.WARNING: QStyle.StandardPixmap.SP_MessageBoxWarning,
    Severity.HINT: QStyle.StandardPixmap.SP_MessageBoxInformation,
}
_ORDER = {severity: i for i, severity in enumerate(_ICONS)}
_CLEAR = "檢查完成，沒有發現問題"


class _List(QListWidget):
    """指到可以跳到模組的訊息時，改變游標的形狀。"""

    def __init__(self) -> None:
        super().__init__()
        self.setMouseTracking(True)
        self.setWordWrap(True)  # 寬度改變時會重新換行
        self.setTextElideMode(Qt.TextElideMode.ElideNone)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.setAccessibleName("檢查結果與訊息")

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        super().mouseMoveEvent(event)
        item = self.itemAt(event.position().toPoint())
        if item is not None and item.data(Qt.ItemDataRole.UserRole).blocks:
            self.viewport().setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            self.viewport().unsetCursor()


class MessagePanel(QWidget):
    located = Signal(object)  # 要跳到的模組的路徑（tuple）

    def __init__(self) -> None:
        super().__init__()
        self._notices: tuple[Notice, ...] = ()
        # 目前這一項消失後（通常是修正了），下一項由這個位置開始找。
        self._gap = 0
        self.summary = plain_label(_CLEAR)
        self.previous_button = QPushButton("上一個問題")
        self.previous_button.setToolTip("跳到上一個有問題的模組（Shift+F8）")
        self.previous_button.clicked.connect(self.go_back)
        self.next_button = QPushButton("下一個問題")
        self.next_button.setToolTip("跳到下一個有問題的模組（F8）")
        self.next_button.clicked.connect(self.go_on)
        self.list = _List()
        self.list.itemClicked.connect(self._jump)
        self.list.itemActivated.connect(self._jump)
        self.list.customContextMenuRequested.connect(self._open_menu)
        self.copy_action = QAction("複製這一項", self.list)
        self.copy_action.setShortcut(QKeySequence(QKeySequence.StandardKey.Copy))
        self.copy_action.setShortcutContext(Qt.ShortcutContext.WidgetShortcut)
        self.copy_action.triggered.connect(self._copy)
        self.list.addAction(self.copy_action)
        self.copy_all_action = QAction("複製全部", self.list)
        self.copy_all_action.triggered.connect(self._copy_all)
        bar = QHBoxLayout()
        bar.addWidget(self.summary, 1)
        for button in (self.previous_button, self.next_button):
            button.setFocusPolicy(Qt.FocusPolicy.TabFocus)  # 按下後仍可在畫布上用鍵盤操作
            bar.addWidget(button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(bar)
        layout.addWidget(self.list, 1)
        self._show_buttons()

    @property
    def notices(self) -> tuple[Notice, ...]:
        """列出的順序：錯誤、警告、提示，同一種依原本的先後。"""
        return self._notices

    @property
    def text(self) -> str:
        """全部的內容，包含最上方的摘要。"""
        return "\n".join([self.summary.text(), *map(str, self._notices)])

    def show_notices(self, notices: Sequence[Notice], conclusion: str = "") -> None:
        """換成新的訊息；目前選取的一項還在時維持選取。``conclusion`` 接在個數之後。"""
        ordered = tuple(sorted(notices, key=lambda notice: _ORDER[notice.severity]))
        self.summary.setText(_count(ordered) + (f"；{conclusion}" if conclusion else ""))
        if ordered == self._notices:
            return  # 不重建，才不會改變捲動的位置
        row = self.list.currentRow()
        current = self._notices[row] if row >= 0 else None
        if current is not None:
            self._gap = row
        self._notices = ordered
        self.list.clear()
        for notice in ordered:
            item = QListWidgetItem(self.style().standardIcon(_ICONS[notice.severity]), str(notice))
            item.setData(Qt.ItemDataRole.UserRole, notice)
            if notice.blocks:
                item.setToolTip("按一下跳到方塊圖中的模組")
            self.list.addItem(item)
        if current in ordered:
            self.list.setCurrentRow(ordered.index(current))
        self._show_buttons()

    def go_on(self) -> None:
        """跳到下一個有模組可跳的問題，到底後由另一端繼續。"""
        self._go(1)

    def go_back(self) -> None:
        self._go(-1)

    def _go(self, offset: int) -> None:
        rows = [i for i, notice in enumerate(self._notices) if notice.blocks]
        if not rows:
            return
        at = self.list.currentRow()
        if offset > 0:
            first = at + 1 if at >= 0 else self._gap
            row = next((i for i in rows if i >= first), rows[0])
        else:
            last = at if at >= 0 else self._gap
            row = next((i for i in reversed(rows) if i < last), rows[-1])
        self.list.setCurrentRow(row)
        self.located.emit(self._notices[row].blocks)

    def _jump(self, item: QListWidgetItem) -> None:
        blocks = item.data(Qt.ItemDataRole.UserRole).blocks
        if blocks:
            self.located.emit(blocks)

    def _show_buttons(self) -> None:
        found = any(notice.blocks for notice in self._notices)
        self.previous_button.setEnabled(found)
        self.next_button.setEnabled(found)

    def _copy(self) -> None:
        item = self.list.currentItem()
        if item is not None:
            QGuiApplication.clipboard().setText(item.text())

    def _copy_all(self) -> None:
        QGuiApplication.clipboard().setText(self.text)

    def context_menu(self, at: QPoint) -> QMenu:
        menu = QMenu(self)
        if self.list.itemAt(at) is not None:  # 按右鍵時已選取這一項
            menu.addAction(self.copy_action)
        menu.addAction(self.copy_all_action)
        return menu

    def _open_menu(self, at: QPoint) -> None:
        menu = self.context_menu(at)
        menu.exec(self.list.viewport().mapToGlobal(at))
        menu.deleteLater()


def _count(notices: Sequence[Notice]) -> str:
    counts = Counter(notice.severity for notice in notices)
    return "、".join(f"{counts[s]} 個{s.label}" for s in _ORDER if counts[s]) or _CLEAR
