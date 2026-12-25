"""建立 Qt 應用程式並開啟主視窗。"""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QStandardPaths
from PySide6.QtWidgets import QApplication

from labcontrol.gui.main_window import MainWindow


def recovery_folder() -> Path:
    """自動復原檔的資料夾：每個使用者各自的本機資料夾，不會跟著帳號同步到其他電腦。"""
    kind = QStandardPaths.StandardLocation.AppLocalDataLocation
    return Path(QStandardPaths.writableLocation(kind)) / "recovery"


def run(model: str | None = None) -> int:
    """開啟主視窗，直到使用者關閉。``model`` 是要直接載入的模型檔。"""
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("LabControl")
    window = MainWindow(recovery_folder())
    window.show()
    window.start(model)
    return app.exec()
