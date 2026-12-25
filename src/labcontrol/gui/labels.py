"""對話框共用的文字標籤：說明與錯誤。"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QLabel

from labcontrol.core.errors import visible
from labcontrol.gui.display_base import themed_color


def plain_label(text: str = "") -> QLabel:
    """會換行的純文字；內容可能來自別人的檔案，不可被當成 HTML。"""
    label = QLabel(visible(text))
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    return label


def set_color(label: QLabel, *, problem: bool) -> None:
    palette = label.parentWidget().palette() if label.parentWidget() else label.palette()
    text = palette.color(QPalette.ColorRole.WindowText)
    palette.setColor(
        QPalette.ColorRole.WindowText, themed_color("red", palette) if problem else text
    )
    label.setPalette(palette)


class Hint(QLabel):
    """欄位下方的說明或錯誤；沒有內容時不占空間。"""

    def __init__(self) -> None:
        super().__init__()
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setWordWrap(True)

    def show_text(self, text: str, *, problem: bool = False) -> None:
        self.setText(visible(text))
        set_color(self, problem=problem)
        self.setVisible(bool(text))
