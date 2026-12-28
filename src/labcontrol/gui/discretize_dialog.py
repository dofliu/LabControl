"""離散化的對話框：填入取樣週期與方法，比較前後的頻率響應。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial

from PySide6.QtWidgets import QFormLayout, QHeaderView, QLineEdit, QWidget

from labcontrol.analysis.discretization import Method
from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.apps.discretize_tool import (
    DiscretizeSettings,
    analyse,
    program,
    read_number,
    suggested_period,
)
from labcontrol.apps.frequency_tool import place_label, places
from labcontrol.apps.workbench import Outcome
from labcontrol.gui.analysis_dialog import AnalysisDialog, options


class DiscretizeDialog(AnalysisDialog):
    source_title = "連續系統"
    element_title = "比較的路徑"
    element_tip = "有多個輸入或輸出時，比較其中一組；匹配極零點只換算這一組"

    def __init__(
        self,
        every: Sequence[NamedSystem],
        chosen: NamedSystem | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__("離散化", every, chosen, parent)
        header = self.table.horizontalHeader()  # 複數比較長，平均分配時顯示不完
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)

    def _build_settings(self, form: QFormLayout) -> None:
        self.period = QLineEdit()
        self.period.setToolTip("空白時依最快的極點選擇，每個週期至少取樣 20 次")
        self.method = options(Method, Method.HOLD)
        self.method.setToolTip(
            "零階保持：受控體，由控制器輸出固定的值直到下一次取樣\n"
            "雙線性：控制器與濾波器，可以指定一個頻率完全相同\n"
            "匹配極零點：控制器與濾波器，只能有一個輸入與一個輸出"
        )
        self.match = QLineEdit()
        self.match.setPlaceholderText("可以空白")
        self.match.setToolTip("在這個頻率，離散化前後的倍率與相位完全相同，例如交越頻率")
        form.addRow("取樣週期 (s)", self.period)
        form.addRow("方法", self.method)
        form.addRow("對準的頻率 (rad/s)", self.match)
        self._watch(self.period, self.method, self.match)

    def _show_fields(self) -> None:
        self.form.setRowVisible(self.match, self.method.currentData() is Method.BILINEAR)

    def _places(self, item: NamedSystem) -> tuple[tuple[int, ...], ...]:
        return places(item)

    def _place_text(self, place: tuple[int, ...]) -> str:
        return place_label(place)

    def settings(self) -> DiscretizeSettings:
        method, matched = self.method.currentData(), None
        if method is Method.BILINEAR:  # 沒有顯示的欄位即使填錯，也不影響目前的結果
            matched = read_number("對準的頻率", self.match.text(), "rad/s", "6")
        period = read_number("取樣週期", self.period.text(), "秒", "0.05")
        if period is None:
            period = suggested_period(self.source.currentData().system)
        return DiscretizeSettings(period, method, matched, self.element.currentData())

    def _task(self, item: NamedSystem) -> tuple[Callable[[], Outcome], str]:
        shown = f"自動：{suggested_period(item.system):g}" if item.system.continuous else ""
        self.period.setPlaceholderText(shown)
        settings = self.settings()
        return partial(analyse, item, settings), program(item, settings)
