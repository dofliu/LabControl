import os

import pytest

# 必須在載入 Qt 之前設定；已指定平台時尊重使用者設定。
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True)
def own_user_library(monkeypatch, tmp_path_factory):
    """測試不可讀寫使用者自己的模組庫、元件與裝置設定；還沒有建立的資料夾等於空的。"""
    folder = tmp_path_factory.getbasetemp() / "沒有模組庫"
    monkeypatch.setenv("LABCONTROL_LIBRARY", str(folder))
    monkeypatch.setenv("LABCONTROL_PARTS", str(folder / "沒有元件"))
    monkeypatch.setenv("LABCONTROL_DEVICES", str(folder / "沒有裝置"))


@pytest.fixture(autouse=True)
def never_ask_to_save(monkeypatch):
    """關閉視窗時，詢問是否儲存的對話框會一直等待使用者；預設回答「不儲存」。"""
    try:
        from PySide6.QtWidgets import QMessageBox

        from labcontrol.gui.file_prompts import FilePrompts
    except ImportError:  # 沒有安裝圖形介面套件
        return
    monkeypatch.setattr(FilePrompts, "_ask_to_save", lambda self, what: QMessageBox.StandardButton.Discard)
