"""操作面板元件的共同部分：屬性、標題與單行文字。"""

from __future__ import annotations

import math
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, ClassVar

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette, QResizeEvent
from PySide6.QtWidgets import QLabel, QSizePolicy, QVBoxLayout, QWidget

from labcontrol.core.errors import visible
from labcontrol.core.spec import ParameterError, ParamKind, ParamSpec

UNIT_TEXT = "只用於顯示；空白時使用綁定的單位"


def format_number(value: float) -> str:
    return format(value, ".10g")


def exact_number(value: float) -> str:
    """供編輯的文字；讀回時和原本的值完全相同。"""
    text = format_number(value)
    return text if float(text) == value else repr(float(value))


def round_up(value: float) -> float:
    """不小於 ``value`` 的 1、2、5 乘以 10 的次方。"""
    exponent = math.floor(math.log10(value))
    for digit in (1, 2, 5):
        rounded = float(f"{digit}e{exponent}")
        if rounded >= value * (1 - 1e-9):
            return rounded
    return float(f"1e{exponent + 1}")


def is_dark(palette: QPalette) -> bool:
    return palette.color(QPalette.ColorRole.Window).lightness() < 128


class Text(QLabel):
    """單行純文字；放不下時以刪節號表示，全文在提示中。"""

    def __init__(self, text: str = "") -> None:
        super().__init__()
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.full = ""
        self.show_text(text)

    def show_text(self, text: str) -> None:
        self.full = visible(text).replace("\n", " ")
        self._fit()

    def show_message(self, text: str, *, problem: bool = False) -> None:
        """顯示說明；``problem`` 為真時以警示色表示。"""
        palette = QPalette()
        if problem:
            color = QColor("#ff8a80" if is_dark(palette) else "#b3261e")
            palette.setColor(QPalette.ColorRole.WindowText, color)
        self.setPalette(palette)
        self.show_text(text)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._fit()

    def _fit(self) -> None:
        mode = Qt.TextElideMode.ElideRight
        text = self.fontMetrics().elidedText(self.full, mode, self.width())
        if text != self.text():
            self.setText(text)
        tip = self.full if text != self.full else ""
        # 提示會自動判斷是否為 HTML，因此先跳脫。
        self.setToolTip(tip.replace("&", "&amp;").replace("<", "&lt;"))


class PanelItem(QWidget):
    """面板元件。

    ``specs`` 列出可設定的屬性，和模組參數使用相同的規格，供屬性編輯與存檔使用。
    """

    type_id: ClassVar[str]
    label: ClassVar[str]
    first_size: ClassVar[tuple[int, int]] = (200, 170)  # 加入時的寬與高（點）；內容更大時加大
    specs: ClassVar[tuple[ParamSpec, ...]] = (ParamSpec("title", "標題", "", kind=ParamKind.TEXT),)

    def __init__(
        self, properties: Mapping[str, Any] | None = None, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        given = dict(properties or {})
        values = {}
        for spec in self.specs:
            values[spec.name] = spec.check(given.pop(spec.name, spec.default))
        if given:
            raise ParameterError(
                f"{self.label}沒有屬性「{'、'.join(map(str, given))}」",
                fix=f"可用的屬性：{'、'.join(values)}",
            )
        self.properties: Mapping[str, Any] = MappingProxyType(values)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(4, 4, 4, 4)
        self._layout.setSpacing(4)
        self._layout.addStretch(1)  # 空間較大時集中在中央，標題與說明才不會分散
        self.title_label = Text(values["title"])
        self.title_label.setVisible(bool(values["title"]))
        self._layout.addWidget(self.title_label)

    def _name(self, *widgets: QWidget) -> None:
        for widget in widgets:
            widget.setAccessibleName(visible(self.properties["title"]) or self.label)
