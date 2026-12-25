"""使用者模組庫的對話框：把子系統存入模組庫，以及更新模型中的使用者模組。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHeaderView,
    QLineEdit,
    QPlainTextEdit,
    QRadioButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from labcontrol.apps.userlibrary import Status, Use, explain
from labcontrol.core.errors import LabControlError, visible
from labcontrol.gui.labels import Hint, plain_label

_CHECKED, _UNCHECKED = Qt.CheckState.Checked, Qt.CheckState.Unchecked
_DESCRIPTION_LINES = 4
_BRIEF = {
    Status.OUTDATED: "模組庫較新",
    Status.AHEAD: "模組庫較舊",
    Status.CONFLICT: "編號相同但內容不同",
    Status.MISSING: "模組庫中沒有",
}


class StoreDialog(QDialog):
    """存成新的模組，或原有模組的新版本。

    ``use`` 是子系統和模組庫的關係，不是取自模組庫時為 None。
    ``save`` 的參數依序是是否為新的模組、名稱與說明；失敗時丟出錯誤，對話框保持開啟。
    """

    def __init__(
        self,
        name: str,
        use: Use | None,
        folder: Path,
        save: Callable[[bool, str, str], object],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("存入模組庫")
        self.resize(480, 340)
        self._save = save
        module = None if use is None else use.module
        self._defaults = {
            True: (name, "" if module is None else module.description),
            False: (name, "") if module is None else (module.name, module.description),
        }
        self.new_button = QRadioButton("存成新的模組")
        self.revise_button = QRadioButton()
        self.reason = Hint()  # 不能存成新版的原因
        layout = QVBoxLayout(self)
        if module is not None:
            # 名稱可能來自別人的檔案；「&」會被當成快速鍵的記號。
            text = visible(f"存成「{module.name}」的第 {module.revision + 1} 版，取代原有的檔案")
            self.revise_button.setText(text.replace("&", "&&"))
            layout.addWidget(self.revise_button)
            layout.addWidget(self.new_button)
        else:
            self.revise_button.setParent(self)
            self.revise_button.hide()
        layout.addWidget(self.reason)
        revisable = module is not None and use.status is Status.CURRENT
        self.revise_button.setEnabled(revisable)
        (self.revise_button if revisable else self.new_button).setChecked(True)
        reason = ""
        if module is None and use is not None:
            reason = "模組庫中沒有原本的模組，因此只能存成新的模組。"
        elif use is not None and not revisable:
            reason = (
                f"不能存成新版：{use.status.value}（模型使用第 {use.ref.revision} 版，"
                f"模組庫是第 {module.revision} 版）。先更新再修改，或存成新的模組。"
            )
        self.reason.show_text(reason)

        self.name_edit = QLineEdit()
        self.description_edit = QPlainTextEdit()
        self.description_edit.setTabChangesFocus(True)
        lines = self.description_edit.fontMetrics().lineSpacing() * _DESCRIPTION_LINES
        self.description_edit.setFixedHeight(lines + 12)
        form = QFormLayout()
        form.addRow("名稱", self.name_edit)
        form.addRow("說明", self.description_edit)
        layout.addLayout(form)
        layout.addWidget(plain_label(f"資料夾：{folder}"))
        self.message = Hint()
        self.message.show_text("")
        layout.addWidget(self.message)
        layout.addStretch(1)
        buttons = QDialogButtonBox()
        self.save_button = buttons.addButton("存入", QDialogButtonBox.ButtonRole.AcceptRole)
        self.save_button.setDefault(True)
        buttons.addButton("取消", QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._fill(self.new_button.isChecked())
        self.new_button.toggled.connect(self._switch)
        self.name_edit.setFocus()
        self.name_edit.selectAll()

    @property
    def _values(self) -> tuple[str, str]:
        return self.name_edit.text(), self.description_edit.toPlainText()

    def _fill(self, new: bool) -> None:
        name, description = self._defaults[new]
        self.name_edit.setText(name)
        self.description_edit.setPlainText(description)

    def _switch(self, new: bool) -> None:
        """換成另一種存法時改用它的預設內容；使用者已經輸入時保留。"""
        self.message.show_text("")
        if self._values == self._defaults[not new]:
            self._fill(new)

    def accept(self) -> None:
        try:
            self._save(self.new_button.isChecked(), *self._values)
        except LabControlError as error:
            self.message.show_text(str(error), problem=True)
            return
        super().accept()


class UpdateDialog(QDialog):
    """列出模型中的使用者模組，勾選後換成模組庫的版本。

    會失去模型中內容的項目預設不勾選；``apply`` 接受勾選的項目，失敗時丟出錯誤。
    """

    def __init__(
        self,
        found: Sequence[Use],
        folder: Path,
        apply: Callable[[Sequence[Use]], object],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("更新使用者模組")
        self.resize(640, 400)
        self._uses, self._apply = tuple(found), apply
        self.tree = QTreeWidget()
        self.tree.setRootIsDecorated(False)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.tree.setAccessibleName("模型中的使用者模組")
        self.tree.setHeaderLabels(["模型中的模組", "模型的版本", "模組庫的版本", "狀態"])
        self.tree.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        header = self.tree.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for use in self._uses:
            latest = "—" if use.module is None else f"第 {use.module.revision} 版"
            brief = [_BRIEF[use.status]] if use.status in _BRIEF else []
            brief += ["在模型中修改過"] * use.modified
            texts = [use.name, f"第 {use.ref.revision} 版", latest, "，".join(brief) or "相同"]
            item = QTreeWidgetItem(self.tree, [visible(text) for text in texts])
            if use.replaceable:
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(0, _CHECKED if use.safe else _UNCHECKED)
        self.about = plain_label()  # 選取的模組的說明
        self.warning = Hint()
        self.message = Hint()
        self.message.show_text("")
        buttons = QDialogButtonBox()
        self.update_button = buttons.addButton(
            "更新勾選的模組", QDialogButtonBox.ButtonRole.AcceptRole
        )
        buttons.addButton("關閉", QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(self.tree, 1)
        layout.addWidget(self.about)
        layout.addWidget(self.warning)
        layout.addWidget(self.message)
        layout.addWidget(plain_label(f"模組庫：{folder}"))
        layout.addWidget(buttons)
        self.tree.currentItemChanged.connect(self._explain)
        self.tree.itemChanged.connect(self._show_chosen)
        if self._uses:
            self.tree.setCurrentItem(self.tree.topLevelItem(0))
        self._explain()
        self._show_chosen()

    @property
    def chosen(self) -> list[Use]:
        return [
            use
            for index, use in enumerate(self._uses)
            if use.replaceable and self.tree.topLevelItem(index).checkState(0) == _CHECKED
        ]

    def _explain(self, *_: object) -> None:
        index = self.tree.indexOfTopLevelItem(self.tree.currentItem()) if self._uses else -1
        if index < 0:
            text = "這個模型沒有使用模組庫的模組。" * (not self._uses)
        else:
            use = self._uses[index]
            text = f"「{use.name}」：{explain(use)}。"
        self.about.setText(visible(text))

    def _show_chosen(self, *_: object) -> None:
        chosen = self.chosen
        self.update_button.setEnabled(bool(chosen))
        losing = sum(not use.safe for use in chosen)
        text = f"勾選的項目中有 {losing} 個會失去模型中的內容；更新後可以復原。" if losing else ""
        self.warning.show_text(text, problem=True)

    def accept(self) -> None:
        chosen = self.chosen
        if not chosen:
            return
        try:
            self._apply(chosen)
        except LabControlError as error:
            self.message.show_text(str(error), problem=True)
            return
        super().accept()
