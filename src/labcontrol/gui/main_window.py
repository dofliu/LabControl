"""主視窗骨架。只放已經能用的功能，未完成的功能不出現在介面上。"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QLabel, QMainWindow, QMessageBox

from labcontrol import __version__


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"LabControl {__version__}")
        self.resize(960, 600)

        label = QLabel(
            "LabControl 開發中\n\n圖形介面還不能建立或執行模型。\n"
            "目前請使用 Python 或命令列，做法見 docs/USER_GUIDE.md。"
        )
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setWordWrap(True)
        self.setCentralWidget(label)

        self.quit_action = QAction("結束", self)
        self.quit_action.setShortcut(QKeySequence("Ctrl+Q"))
        self.quit_action.triggered.connect(self.close)
        self.menuBar().addMenu("檔案").addAction(self.quit_action)

        self.about_action = QAction("關於 LabControl", self)
        self.about_action.triggered.connect(self.show_about)
        self.menuBar().addMenu("說明").addAction(self.about_action)

        self.statusBar().showMessage(f"版本 {__version__}")

    def show_about(self) -> None:
        QMessageBox.about(
            self,
            "關於 LabControl",
            f"LabControl {__version__}\n科學運算、模型建立、控制設計與計算模擬",
        )
