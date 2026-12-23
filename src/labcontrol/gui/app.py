"""建立 Qt 應用程式並開啟主視窗。"""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from labcontrol.gui.main_window import MainWindow


def run() -> int:
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("LabControl")
    window = MainWindow()
    window.show()
    return app.exec()
