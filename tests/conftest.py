import os

import pytest

# 必須在載入 Qt 之前設定；已指定平台時尊重使用者設定。
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True)
def never_ask_to_save(monkeypatch):
    """關閉視窗時，詢問是否儲存的對話框會一直等待使用者；預設回答「不儲存」。"""
    try:
        from PySide6.QtWidgets import QMessageBox

        from labcontrol.gui.main_window import MainWindow
    except ImportError:  # 沒有安裝圖形介面套件
        return
    monkeypatch.setattr(MainWindow, "_ask_to_save", lambda self, what: QMessageBox.StandardButton.Discard)
