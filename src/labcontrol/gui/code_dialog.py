"""執行自訂程式碼之前，顯示全文並取得同意。"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)

from labcontrol.apps.checking import code_listing
from labcontrol.core.model import Model

WARNING = (
    "這個模型含有自訂程式碼。程式碼沒有隔離保護，執行後擁有與 LabControl 相同的權限，"
    "可以讀寫檔案或使用網路。\n請看過下方全文，確認來源可信後再同意；不清楚用途時請取消。"
)


class CodeDialog(QDialog):
    """顯示 ``model`` 尚未同意的程式碼。預設按鈕是取消，避免誤按 Enter 就同意。"""

    def __init__(self, model: Model, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("檢視自訂程式碼")
        self.resize(720, 480)

        warning = QLabel(WARNING)
        warning.setWordWrap(True)

        self.code = QPlainTextEdit(code_listing(model))
        self.code.setReadOnly(True)
        self.code.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.code.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        # 很長的行會超出畫面，隨時顯示捲軸才不會漏看。
        self.code.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)

        buttons = QDialogButtonBox()
        self.accept_button = buttons.addButton("同意並執行", QDialogButtonBox.ButtonRole.AcceptRole)
        self.cancel_button = buttons.addButton("取消", QDialogButtonBox.ButtonRole.RejectRole)
        self.accept_button.setAutoDefault(False)
        self.cancel_button.setDefault(True)
        self.cancel_button.setFocus()
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(warning)
        layout.addWidget(self.code)
        layout.addWidget(buttons)
