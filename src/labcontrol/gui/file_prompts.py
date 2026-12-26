"""主視窗與工作區視窗共用的詢問：存檔的位置、未儲存的改變、檔案已被改過與錯誤。"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QMessageBox

from labcontrol.core.errors import LabControlError, visible
from labcontrol.core.files import fingerprint


class FilePrompts:
    """和 ``QWidget`` 的子類別一起繼承，對話框屬於該視窗。"""

    def _may_replace(self, path: Path, digest: str | None) -> bool:
        """檔案在開啟或上次存檔後被其他程式改過時，先詢問；已被刪除時沒有東西可以取代。"""
        return fingerprint(path) in (None, digest) or self._ask_to_replace(path.name)

    def _choose_path(self, title: str, suggested: Path, filters: str, suffix: str) -> Path | None:
        """詢問存檔的位置。檔案已存在時，對話框會先詢問是否取代。"""
        while True:
            dialog = QFileDialog(self, title, str(suggested.parent), filters)
            dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
            dialog.setDefaultSuffix(suffix.removeprefix("."))
            dialog.selectFile(suggested.name)
            accepted = dialog.exec() == QFileDialog.DialogCode.Accepted
            path = Path(dialog.selectedFiles()[0]) if accepted else None
            dialog.deleteLater()
            if path is None or path.suffix.lower() == suffix:
                return path
            # 「馬達.v2」的「.v2」會被當成副檔名而沒有補上。補上後的檔案如果已存在，
            # 對話框還沒有詢問過是否取代，因此以新的名稱再問一次。
            path = path.with_name(path.name + suffix)
            if not path.exists():
                return path
            suggested = path

    def _ask_to_save(self, what: str) -> int:
        buttons = QMessageBox.StandardButton
        labels = {buttons.Save: "儲存", buttons.Discard: "不儲存", buttons.Cancel: "取消"}
        return self._ask("儲存", f"{what}有未儲存的改變，要先儲存嗎？", labels)

    def _ask_to_replace(self, name: str) -> bool:
        buttons = QMessageBox.StandardButton
        text = (
            f"「{name}」在開啟或上次存檔之後，已被其他程式改過；現在儲存會取代那些改變。\n"
            "要保留兩份時，先取消，再以「另存」存成其他名稱。"
        )
        labels = {buttons.Cancel: "取消", buttons.Yes: "取代"}
        return self._ask("檔案已被改過", visible(text), labels) == buttons.Yes

    def _ask(self, title: str, text: str, labels: dict[QMessageBox.StandardButton, str]) -> int:
        """顯示問題；第一個按鈕是預設，按 Esc 等於取消。"""
        box = QMessageBox(QMessageBox.Icon.Question, title, text, parent=self)
        box.setTextFormat(Qt.TextFormat.PlainText)  # 檔名不可被當成 HTML
        for button, label in labels.items():
            box.addButton(button).setText(label)
        box.setDefaultButton(next(iter(labels)))
        box.setEscapeButton(QMessageBox.StandardButton.Cancel)
        return box.exec()

    def _show_error(self, title: str, error: LabControlError) -> None:
        box = QMessageBox(QMessageBox.Icon.Warning, title, visible(str(error)), parent=self)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.exec()
