"""建立 Qt 應用程式並開啟主視窗。"""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from labcontrol.gui.main_window import MainWindow


def run(model: str | None = None) -> int:
    """開啟主視窗，直到使用者關閉。``model`` 是要直接載入的模型檔。"""
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("LabControl")
    window = MainWindow()
    window.show()
    if model is not None:
        window.open_file(model)
    return app.exec()
