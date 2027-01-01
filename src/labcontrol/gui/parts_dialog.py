"""元件規格庫的對話框：搜尋元件、查看數值的來源，並填入方塊圖中的模組。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from html import escape
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from labcontrol.apps.paramtext import describe_param
from labcontrol.apps.partlibrary import (
    NO_DATA,
    Part,
    PartLibrary,
    Row,
    compare,
    entered_text,
    evidence,
    new_values,
    tolerance_text,
)
from labcontrol.core.errors import LabControlError, visible
from labcontrol.core.model import Model
from labcontrol.core.registry import BlockRegistry
from labcontrol.gui.display_base import themed_color
from labcontrol.gui.labels import Hint, plain_label

_EVIDENCE_LINES = 8
_HEADERS = ["參數", "模型中的值", "元件的值", "公差", "依據", "套用後"]


@dataclass(frozen=True)
class PartTarget:
    """要套用的模組。``adjusted`` 是操作面板目前調整成的值，套用後不再使用。"""

    model: Model
    path: str
    adjusted: Mapping[str, Any]

    @property
    def name(self) -> str:
        return self.model.find(self.path).name

    @property
    def type_id(self) -> str:
        return self.model.find(self.path).type_id


class PartsDialog(QDialog):
    """按「套用」時才修改模型；``apply`` 丟出錯誤時顯示原因，對話框保持開啟。

    ``reason`` 說明為什麼現在不能套用，可以套用時是空白。
    """

    def __init__(
        self,
        library: PartLibrary,
        registry: BlockRegistry,
        target: PartTarget | None,
        apply: Callable[[Part], object],
        reason: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("元件規格庫")
        self.resize(1040, 620)
        self._library, self._registry = library, registry
        self._target, self._apply, self._reason = target, apply, reason
        self._shown: tuple[Part, ...] = ()
        self._rows: tuple[Row, ...] = ()

        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText("搜尋名稱、製造商、說明或模組")
        self.search_box.setAccessibleName("搜尋元件")
        self.search_box.setClearButtonEnabled(True)
        self.fitting_box = QCheckBox()
        self.reload_button = QPushButton("重新讀取")
        self.reload_button.setToolTip("重新讀取規格檔；可能由其他程式改過")
        self.reload_button.setAutoDefault(False)
        top = QHBoxLayout()
        top.addWidget(self.search_box, 1)
        top.addWidget(self.fitting_box)
        top.addWidget(self.reload_button)

        self.list = _table(["元件", "來自"], "元件")
        self.about = plain_label()
        self.values = _table(_HEADERS, "元件的參數")
        self.evidence = QPlainTextEdit()
        self.evidence.setReadOnly(True)
        self.evidence.setTabChangesFocus(True)
        self.evidence.setAccessibleName("參數的依據與來源")
        lines = self.evidence.fontMetrics().lineSpacing() * _EVIDENCE_LINES
        self.evidence.setFixedHeight(lines + 12)
        details = QWidget()
        column = QVBoxLayout(details)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.about)
        column.addWidget(self.values, 1)
        column.addWidget(self.evidence)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.list)
        splitter.addWidget(details)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([250, 790])
        splitter.setChildrenCollapsible(False)

        self.problems = Hint()  # 無法使用的規格檔
        self.message = Hint()
        buttons = QDialogButtonBox()
        name = "" if target is None else f"到「{_short(target.name)}」"
        # 名稱可能來自別人的檔案；「&」會被當成快速鍵的記號。
        self.apply_button = buttons.addButton(
            visible(f"套用{name}").replace("&", "&&"), QDialogButtonBox.ButtonRole.ActionRole
        )
        self.close_button = buttons.addButton("關閉", QDialogButtonBox.ButtonRole.RejectRole)
        for button in (self.apply_button, self.close_button):
            # 在搜尋欄按 Enter 時不可直接套用；AcceptRole 的按鈕會被 Qt 自動設為預設。
            button.setAutoDefault(False)
        self.apply_button.clicked.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(splitter, 1)
        layout.addWidget(self.problems)
        layout.addWidget(self.message)
        layout.addWidget(plain_label(f"自己的元件：{library.folder}"))
        layout.addWidget(buttons)

        if target is None:
            self.fitting_box.hide()
        else:
            label = self._label(target.type_id)
            self.fitting_box.setText(f"只列出「{label}」的元件".replace("&", "&&"))
            self.fitting_box.setChecked(True)
        self.search_box.textChanged.connect(self._search)
        self.fitting_box.toggled.connect(self._search)
        self.reload_button.clicked.connect(self.reload)
        self.list.currentItemChanged.connect(self._show_part)
        self.values.currentItemChanged.connect(self._show_evidence)
        self.reload()
        self.search_box.setFocus()

    @property
    def part(self) -> Part | None:
        """選取的元件。"""
        index = self.list.indexOfTopLevelItem(self.list.currentItem()) if self._shown else -1
        return None if index < 0 else self._shown[index]

    def _label(self, type_id: str) -> str:
        try:
            return self._registry.get(type_id).spec.label
        except LabControlError:  # 子系統，或缺少外掛的模組
            node = self._target.model.find(self._target.path)
            return type_id if node.problem is not None else node.block.spec.label

    def reload(self) -> None:
        self._library.reload()
        self.problems.show_text("\n".join(map(str, self._library.problems)), problem=True)
        self._search()

    def _search(self) -> None:
        """依搜尋的文字重新列出；原本選取的元件還在時保留選取。"""
        kept = None if self.part is None else self.part.id
        only = self._target.type_id if self._target and self.fitting_box.isChecked() else None
        found = self._library.search(self.search_box.text(), only)
        self.list.blockSignals(True)
        self.list.clear()
        self._shown = found
        for part in found:
            origin = "內建" if part.builtin else "自己"
            item = QTreeWidgetItem(self.list, [visible(part.name), origin])
            item.setToolTip(0, _plain_tip(part.name))
        ids = [part.id for part in found]
        if found:
            row = ids.index(kept) if kept in ids else 0
            self.list.setCurrentItem(self.list.topLevelItem(row))
        self.list.blockSignals(False)
        self._show_part()

    def _show_part(self, *_: object) -> None:
        part, self._rows = self.part, ()
        self.values.clear()
        if part is None:
            self.about.setText(self._nothing())
        else:
            spec = self._registry.get(part.type_id).spec
            facts = [f"{part.name}（{spec.label}）", part.manufacturer, part.description]
            self.about.setText(visible("\n".join(fact for fact in facts if fact)))
            fits = self._target is not None and self._target.type_id == part.type_id
            if fits:
                self._rows = compare(self._target.model, self._target.path, part)
            else:
                self._rows = tuple(
                    Row(param, None, part.values.get(param.name)) for param in spec.params
                )
            for row in self._rows:
                self._add_row(part, row, fits)
            self.values.setCurrentItem(self.values.topLevelItem(0))
        self._show_evidence()
        self._show_state()

    def _nothing(self) -> str:
        if not self._library.parts:
            return "規格庫沒有元件。"
        if self._target is not None and self.fitting_box.isChecked():
            label = self._label(self._target.type_id)
            return visible(
                f"沒有符合的元件。規格庫不一定有「{label}」的資料；"
                "取消上方的勾選可以查看其他模組的元件。"
            )
        return "沒有符合的元件。"

    def _add_row(self, part: Part, row: Row, fits: bool) -> None:
        param, item = row.param, row.item
        adjusted = fits and param.name in self._target.adjusted
        if item is None:
            value, tolerance, basis = NO_DATA, "", ""
        else:
            value, tolerance = entered_text(param, item.value), tolerance_text(param, item)
            basis = item.basis.label + ("，沒有來源" if item.source is None else "")
        if not fits:
            current, after = "—", "—"
        else:
            current = row.current_text
            after = "不變" if item is None else "改變" if row.changed else "相同"
            if adjusted:
                shown = describe_param(param, self._target.adjusted[param.name])
                current += f"，面板調整為 {shown}"
                if item is not None:
                    after = "改變"
        texts = [param.label, current, value, tolerance, basis, after]
        line = QTreeWidgetItem(self.values, [visible(text) for text in texts])
        for column, text in enumerate(texts):
            line.setToolTip(column, _plain_tip(text))
        palette = self.values.palette()
        if item is None:
            muted = palette.color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text)
            line.setForeground(2, muted)
        elif item.source is None:
            line.setForeground(4, themed_color("red", palette))
        if after == "改變":
            font = line.font(5)
            font.setBold(True)
            for column in (2, 5):
                line.setFont(column, font)

    def _show_evidence(self, *_: object) -> None:
        index = self.values.indexOfTopLevelItem(self.values.currentItem()) if self._rows else -1
        text = "" if index < 0 else evidence(self.part, self._rows[index].param)
        self.evidence.setPlainText(visible(text))

    def _show_state(self) -> None:
        """說明能否套用，以及套用後會改變什麼。"""
        part, text, ready = self.part, self._reason, False
        if part is not None and not text:
            if self._target.type_id != part.type_id:
                wanted = self._registry.get(part.type_id).spec.label
                text = f"「{self._target.name}」不是「{wanted}」，不能套用這個元件。"
            else:
                listed = [row for row in self._rows if row.item is not None]
                adjusted = [r for r in listed if r.param.name in self._target.adjusted]
                changed = [r for r in listed if r.changed or r in adjusted]
                ready = bool(changed or new_values(self._rows))
                text = (
                    f"套用後改變 {len(changed)} 個參數"
                    if changed
                    else "數值都和模型使用的相同，套用後會寫入模型"
                    if ready
                    else "列出的參數都和模型相同"
                )
                missing = len(self._rows) - len(listed)
                if missing:
                    text += f"；{missing} 個沒有資料，保留模型中的值，請確認是否適合"
                if adjusted:
                    names = "、".join(row.param.label for row in adjusted)
                    text += f"；不再使用操作面板對「{names}」的調整"
                text += "。"
        self.message.show_text(text)
        self.apply_button.setEnabled(ready)

    def accept(self) -> None:
        if not self.apply_button.isEnabled():
            return
        try:
            self._apply(self.part)
        except LabControlError as error:
            self.message.show_text(str(error), problem=True)
            return
        super().accept()


def _table(headers: list[str], name: str) -> QTreeWidget:
    table = QTreeWidget()
    table.setRootIsDecorated(False)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.setAccessibleName(name)
    table.setHeaderLabels(headers)
    header = table.header()
    header.setStretchLastSection(False)
    header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    header.setSectionResizeMode(0 if len(headers) == 2 else 1, QHeaderView.ResizeMode.Stretch)
    return table


def _short(name: str) -> str:
    return name if len(name) <= 20 else f"{name[:20]}…"


def _plain_tip(text: str) -> str:
    """提示文字；內容可能來自別人的檔案，不可被當成 HTML。"""
    return f"<span>{escape(visible(text))}</span>" if text else ""
