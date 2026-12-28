"""組合系統的對話框：串聯、並聯與回授，並可移除相消的部分。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from labcontrol.analysis.namedsystem import NamedSystem
from labcontrol.analysis.workspace import Variable
from labcontrol.apps.compose_tool import ComposeSettings, Part, Sign, Way, analyse, program
from labcontrol.apps.workbench import Outcome, SettingsError
from labcontrol.core.errors import visible
from labcontrol.gui.analysis_dialog import AnalysisDialog, number, options
from labcontrol.gui.term_table import EditTable

_SYSTEM, _GAIN = range(2)
_ONLY_GAIN = "（只有倍率）"
_GAIN_TIP = (
    "乘在系統的輸出；要相減時，並聯的倍率填負數\n"
    "多個輸出時可以填矩陣，每個輸出一列，以分號分隔，例如 1 0; 0 2"
)
_HEADINGS = {
    Way.SERIES: "由上到下是訊號經過的順序",
    Way.PARALLEL: "各列的輸出相加",
    Way.FEEDBACK: "前向路徑：由上到下，例如控制器、受控體",
}


class ComposeDialog(AnalysisDialog):
    """``together`` 是一開始列出的系統，沒有時列出 ``chosen``；``name`` 是結果的名稱。"""

    settings_width = 400

    def __init__(
        self,
        every: Sequence[NamedSystem],
        chosen: NamedSystem | None = None,
        parent: QWidget | None = None,
        together: Sequence[NamedSystem] = (),
        name: str = "S",
    ) -> None:
        self._systems = tuple(every)
        self._first = tuple(together) or ((chosen or self._systems[0]),)
        self._name = name
        super().__init__("組合系統", (), None, parent)

    def _build_settings(self, form: QFormLayout) -> None:
        self.name = QLineEdit(self._name)
        self.name.setToolTip("加入工作區時使用的名稱")
        self.way = options(Way, Way.SERIES)
        self.heading = QLabel()
        self.parts = PartsEditor(self._systems, self._first)
        self.sign = QComboBox()
        self.sign.addItem("負回授", Sign.NEGATIVE)
        self.sign.addItem("正回授", Sign.POSITIVE)
        self.back_heading = QLabel("回授路徑：例如感測器，沒有列出時直接接回")
        self.back = PartsEditor(self._systems, ())
        self.parts.other, self.back.other = self.back, self.parts
        self.reduce = QCheckBox("移除相消的部分")
        self.reduce.setToolTip(
            "移除不能由輸入控制，或由輸出看不到的部分，使狀態最少\n"
            "狀態會重新組合，不再對應原本的物理量"
        )
        self.tolerance = QLineEdit()
        self.tolerance.setPlaceholderText("只移除相消的部分")
        self.tolerance.setToolTip(
            "填入時，頻率響應的改變在這個百分比以內就移除，例如 1\n"
            "不會自行衰減的部分只是接近相消時，一律保留"
        )
        form.addRow("名稱", self.name)
        form.addRow("方式", self.way)
        form.addRow("接回", self.sign)
        for widget in (self.heading, self.parts, self.back_heading, self.back):
            form.addRow(widget)
        form.addRow(self.reduce)
        form.addRow("允許的改變 (%)", self.tolerance)
        self._watch(self.name, self.way, self.sign, self.reduce, self.tolerance)
        self.parts.edited.connect(self.refresh)
        self.back.edited.connect(self.refresh)

    def _show_fields(self) -> None:
        way = self.way.currentData()
        self.heading.setText(_HEADINGS[way])
        for field in (self.sign, self.back_heading, self.back):
            self.form.setRowVisible(field, way is Way.FEEDBACK)
        self.form.setRowVisible(self.tolerance, self.reduce.isChecked())

    def _source_changed(self) -> None:
        for box in (self.source, self.element):  # 系統在表格中選擇
            self.form.setRowVisible(box, False)
        self.refresh()

    def settings(self) -> ComposeSettings:
        reduce = self.reduce.isChecked()
        # 沒有顯示的欄位即使填錯，也不影響目前的結果；回授路徑只在接成回授時使用。
        return ComposeSettings(
            self.name.text(),
            self.way.currentData(),
            self.parts.given(),
            self.back.given(),
            self.sign.currentData(),
            reduce,
            self._tolerance() if reduce else None,
        )

    def _tolerance(self) -> float | None:
        value = number("允許的改變", self.tolerance.text(), "%")
        if value is not None and not 1e-4 <= value < 100:
            raise SettingsError(
                f"允許的改變「{self.tolerance.text().strip()}」不合規定",
                fix="填入 0.0001 以上、小於 100 的百分比，或空白",
            )
        return None if value is None else value / 100

    def _task(self, variable: Variable | None) -> tuple[Callable[[], Outcome], str]:
        settings = self.settings()
        return partial(analyse, settings), program(settings)


class PartsEditor(QWidget):
    """每列選擇一個系統並填寫倍率，可以加入、移除與改變順序；內容改變時發出 ``edited``。

    ``other`` 是另一條路徑；加入一列時，先選擇兩條路徑都還沒有用到的系統。
    """

    edited = Signal()
    other: PartsEditor | None = None

    def __init__(self, systems: Sequence[NamedSystem], first: Sequence[NamedSystem]) -> None:
        super().__init__()
        self._systems = systems
        self.table = EditTable(("系統", "倍率"), 120)
        # 按鈕依目前的列移動，因此須看得出是哪一列。
        self.table.setSelectionMode(EditTable.SelectionMode.SingleSelection)
        self.table.setSelectionBehavior(EditTable.SelectionBehavior.SelectRows)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(_SYSTEM, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(_GAIN, 110)
        self.table.horizontalHeaderItem(_GAIN).setToolTip(_GAIN_TIP)
        bar = QHBoxLayout()
        self.add_button = self._button(bar, "加入一列", self._add)
        self.remove_button = self._button(bar, "移除", self._remove)
        self.up_button = self._button(bar, "上移", partial(self._move, -1))
        self.down_button = self._button(bar, "下移", partial(self._move, 1))
        bar.addStretch(1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.table)
        layout.addLayout(bar)
        self._fill([Part(item) for item in first], 0)
        self.table.itemChanged.connect(lambda _: self.edited.emit())
        self.table.currentCellChanged.connect(lambda *_: self._enable())

    def _button(self, bar: QHBoxLayout, text: str, press: Callable[[], None]) -> QPushButton:
        button = QPushButton(text)
        button.setAutoDefault(False)
        button.clicked.connect(lambda: press())
        bar.addWidget(button)
        return button

    def _fill(self, parts: Sequence[Part], current: int) -> None:
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        for row, part in enumerate(parts):
            self.table.insertRow(row)
            box = QComboBox()
            for item in self._systems:
                box.addItem(visible(item.name), item)
            box.addItem(_ONLY_GAIN, None)
            box.setCurrentIndex(
                next((i for i, s in enumerate(self._systems) if s is part.item), len(self._systems))
            )
            box.currentIndexChanged.connect(lambda _: self.edited.emit())
            self.table.setItem(row, _SYSTEM, _fixed())
            self.table.setCellWidget(row, _SYSTEM, box)
            gain = QTableWidgetItem(part.gain)
            gain.setToolTip(_GAIN_TIP)
            self.table.setItem(row, _GAIN, gain)
        if parts:
            self.table.setCurrentCell(min(max(current, 0), len(parts) - 1), _SYSTEM)
        self.table.blockSignals(False)
        self._enable()

    def _enable(self) -> None:
        row, count = self.table.currentRow(), self.table.rowCount()
        self.remove_button.setEnabled(row >= 0)
        self.up_button.setEnabled(row > 0)
        self.down_button.setEnabled(0 <= row < count - 1)

    def given(self) -> tuple[Part, ...]:
        return tuple(
            Part(
                self.table.cellWidget(row, _SYSTEM).currentData(),
                self.table.item(row, _GAIN).text(),
            )
            for row in range(self.table.rowCount())
        )

    def _change(self, parts: Sequence[Part], current: int) -> None:
        self._fill(parts, current)
        self.edited.emit()

    def _add(self) -> None:
        """加在最後；都用過時是只有倍率。"""
        parts = self.given()
        used = [p.item for p in (*parts, *(self.other.given() if self.other else ()))]
        fresh = next((s for s in self._systems if not any(s is u for u in used)), None)
        self._change((*parts, Part(fresh)), len(parts))

    def _remove(self) -> None:
        parts, row = list(self.given()), self.table.currentRow()
        if row >= 0:
            del parts[row]
            self._change(parts, row)

    def _move(self, step: int) -> None:
        parts, row = list(self.given()), self.table.currentRow()
        if 0 <= row and 0 <= row + step < len(parts):
            parts.insert(row + step, parts.pop(row))
            self._change(parts, row + step)


def _fixed() -> QTableWidgetItem:
    """下拉選單下方的格，不能填寫。"""
    item = QTableWidgetItem()
    item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
    return item
